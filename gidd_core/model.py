import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import compute_interaction, initialize_weights

_SPARSE_KWARGS = {"check_invariants": False}


def _sparse_adjacency(indices, values, size):
    global _SPARSE_KWARGS
    try:
        return torch.sparse_coo_tensor(indices, values, size, **_SPARSE_KWARGS).coalesce()
    except TypeError:
        _SPARSE_KWARGS = {}
        return torch.sparse_coo_tensor(indices, values, size).coalesce()


class SemanticEncoder(nn.Module):
    def __init__(self, llm_stu_emb, student_num, latent_dim):
        super().__init__()
        if llm_stu_emb is None:
            self.projection = None
            self.student_emb = nn.Embedding(student_num, latent_dim)
        else:
            self.register_buffer("llm_emb", torch.as_tensor(llm_stu_emb, dtype=torch.get_default_dtype()))
            self.projection = nn.Linear(self.llm_emb.size(1), latent_dim)

    def forward(self):
        if self.projection is None:
            return self.student_emb.weight
        return self.projection(self.llm_emb)


class Denoiser(nn.Module):
    def __init__(self, latent_out_dim, hidden_dim=256, time_dim=64):
        super().__init__()
        self.time_dim = time_dim
        self.time_embedding = nn.Sequential(nn.Linear(1, time_dim), nn.Tanh(), nn.Linear(time_dim, time_dim))
        self.net = nn.Sequential(nn.Linear(3 * latent_out_dim + time_dim, hidden_dim), nn.Tanh(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                                 nn.Linear(hidden_dim, latent_out_dim))

    def forward(self, x_t, t_index, guide, cond):
        t_index = torch.as_tensor(t_index, device=x_t.device).to(x_t.dtype).reshape(-1, 1)
        time_emb = self.time_embedding(t_index)
        if time_emb.size(0) == 1 and x_t.size(0) != 1:
            time_emb = time_emb.expand(x_t.size(0), -1)
        return self.net(torch.cat([x_t, guide, cond, time_emb], dim=-1))


class GIDD(nn.Module):
    def __init__(self, student_num: int, exercise_num: int, knowledge_num: int, q_matrix, inter_func,
                 backbone: str = "ncdm", llm_stu_emb=None, latent_dim: int = 32, gcn_layers: int = 3,

                 diffusion_steps=100, eta=0.1, gamma_max=0.5, warmup_iters=2000, ema_decay=0.999,

                 ig_steps=5, denoiser_hidden=256, time_dim=64,

                 beta_struct=1e-3, beta_semantic=1e-3, gamma_decor=1e-3, temperature=0.07):
        super().__init__()
        if int(time_dim) <= 0:
            raise ValueError("time_dim must be a positive integer; got {}".format(time_dim))
        self.student_num = student_num
        self.exercise_num = exercise_num
        self.knowledge_num = knowledge_num
        self.backbone = backbone
        self.inter_func = inter_func
        self.latent_dim = int(latent_dim)
        self.latent_out_dim = 2 * self.latent_dim
        self.gcn_layers = gcn_layers
        self.gamma_max = gamma_max
        self.eta = eta
        self.diffusion_steps = int(diffusion_steps)
        self.ig_steps = int(ig_steps)
        self.warmup_iters = int(warmup_iters)
        self.ema_decay = ema_decay
        self.beta_struct = beta_struct
        self.beta_semantic = beta_semantic
        self.gamma_decor = gamma_decor
        self.temperature = temperature


        self.node_emb = nn.Embedding(student_num + exercise_num, self.latent_dim)
        self.beh_student = nn.Sequential(nn.Linear(self.latent_out_dim, self.latent_dim), nn.Tanh(),
                                         nn.Linear(self.latent_dim, self.latent_dim))
        self.beh_exercise = nn.Sequential(nn.Linear(self.latent_out_dim, self.latent_dim), nn.Tanh(),
                                          nn.Linear(self.latent_dim, self.latent_dim))


        self.semantic = SemanticEncoder(llm_stu_emb, student_num, self.latent_dim)


        self.enc_struct = nn.Sequential(nn.Linear(self.latent_out_dim, self.latent_dim), nn.Tanh())
        self.enc_semantic = nn.Sequential(nn.Linear(self.latent_out_dim, self.latent_dim), nn.Tanh())
        self.gsae_decoder = nn.Sequential(nn.Linear(self.latent_out_dim, self.latent_out_dim), nn.Tanh(),
                                          nn.Linear(self.latent_out_dim, self.latent_out_dim))


        self.denoiser = Denoiser(self.latent_out_dim, denoiser_hidden, time_dim)
        betas = torch.linspace(1e-4, 0.02, self.diffusion_steps, dtype=torch.float64)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        sigma = betas.sqrt()
        sigma[0] = 0.0

        self.register_buffer("betas", betas.float())
        self.register_buffer("sqrt_alpha_bar", alpha_bars.sqrt().float())
        self.register_buffer("sqrt_one_minus_alpha_bar", (1.0 - alpha_bars).sqrt().float())
        self.register_buffer("eps_coef", ((1.0 - alphas) / (1.0 - alpha_bars).sqrt()).float())
        self.register_buffer("inv_sqrt_alpha", alphas.rsqrt().float())
        self.register_buffer("sigma", sigma.float())


        self.transfer_student = nn.Linear(self.latent_out_dim, inter_func.student_dim)
        self.disc_emb = nn.Embedding(exercise_num, 1)
        self.knowledge_impact_emb = nn.Embedding(exercise_num, self.latent_dim) if backbone == "cdmfkc" else None
        self.register_buffer("q_matrix", torch.as_tensor(q_matrix, dtype=torch.get_default_dtype()))

        self.apply(initialize_weights)

        self.denoiser_ema = copy.deepcopy(self.denoiser)
        for param in self.denoiser_ema.parameters():
            param.requires_grad_(False)

        self.train_stu = self.train_exer = self.train_label = None
        self.all_responses = None
        self.adj_correct = self.adj_incorrect = None


    def set_response(self, student_id, exercise_id, label):
        device = self.betas.device
        self.train_stu = torch.as_tensor(student_id, dtype=torch.long, device=device)
        self.train_exer = torch.as_tensor(exercise_id, dtype=torch.long, device=device)
        self.train_label = torch.as_tensor(label, dtype=self.betas.dtype, device=device)
        self.build_graphs(self.train_label)

    def build_graphs(self, label):
        self.adj_correct, self.adj_incorrect = self._make_graphs(label)

    def perturb(self, flip_ratio):
        if not 0.0 < flip_ratio < 1.0:
            self.build_graphs(self.train_label)
            return torch.empty(0, dtype=torch.long, device=self.train_stu.device)
        mask = torch.rand(self.train_label.shape, device=self.train_label.device) < flip_ratio
        flip_index = torch.nonzero(mask).view(-1)
        perturbed = self.train_label.clone()
        perturbed[flip_index] = 1.0 - perturbed[flip_index]
        self.build_graphs(perturbed)
        return flip_index

    def _make_graphs(self, label):
        n_nodes = self.student_num + self.exercise_num
        src = torch.cat([self.train_stu, self.student_num + self.train_exer])
        dst = torch.cat([self.student_num + self.train_exer, self.train_stu])
        label = torch.cat([label, label])
        graphs = []
        for value in (1, 0):
            mask = label == value
            row, col = src[mask], dst[mask]
            degree = torch.bincount(row, minlength=n_nodes).clamp(min=1).to(self.betas.dtype)
            weight = (degree[row] * degree[col]).rsqrt()
            graphs.append(_sparse_adjacency(torch.stack([row, col]), weight, (n_nodes, n_nodes)))
        return graphs


    def extract(self, student_id, exercise_id, step=0, train=True, generator=None):
        z_student, z_exercise = self._behavioral()
        semantic = self.semantic()
        zero = torch.zeros((), device=z_student.device, dtype=z_student.dtype)
        unique_id, inverse = torch.unique(student_id, return_inverse=True)
        inverse = inverse.view(-1)
        fused = torch.cat([z_student[unique_id], semantic[unique_id]], dim=-1)
        x0, l_gsae = self._gsae(fused)
        exercise_rep = z_exercise[exercise_id]

        attrib = self._integrated_gradients(x0[inverse].detach(), exercise_rep.detach(), exercise_id)
        count = torch.bincount(inverse, minlength=unique_id.numel()).clamp(min=1).unsqueeze(-1)
        attrib = torch.zeros_like(x0).index_add_(0, inverse, attrib) / count
        guide = torch.softmax(torch.sigmoid(attrib), dim=-1)
        suppress = self._suppression(guide)
        guide_scaled = guide * self.latent_out_dim

        l_align = l_diff = zero
        if train:
            l_align = self._alignment_loss(z_student, semantic, unique_id)
            t_index = torch.randint(self.diffusion_steps, (unique_id.numel(),), device=x0.device)
            noise = torch.randn_like(x0)
            x_t = (self._coef(self.sqrt_alpha_bar, t_index) * x0
                   + self._coef(self.sqrt_one_minus_alpha_bar, t_index) * noise)
            cond = self._slow_flow(x0, x_t, t_index, guide_scaled, step)
            l_diff = F.mse_loss(self._predict_eps(x_t, t_index, guide_scaled, cond), noise)
        else:
            cond = x0

        x_hat0 = self._reverse_diffusion(self._randn_like(x0, generator), guide_scaled, cond, suppress, generator)
        mastery_ts = self.transfer_student(x_hat0)
        pred = compute_interaction(self.inter_func, mastery_ts[inverse], exercise_rep,
                                   self.disc_emb, self.q_matrix, exercise_id, self.knowledge_impact_emb)
        return {"pred": pred, "student_id": unique_id, "mastery_ts": mastery_ts,
                "l_align": l_align, "l_gsae": l_gsae, "l_diff": l_diff}

    def _behavioral(self):
        if self.adj_correct is None:
            raise RuntimeError("Call set_response() with the training responses first.")
        h_correct = self._lightgcn(self.adj_correct)
        h_incorrect = self._lightgcn(self.adj_incorrect)
        n = self.student_num
        z_student = self.beh_student(torch.cat([h_correct[:n], h_incorrect[:n]], dim=-1))
        z_exercise = self.beh_exercise(torch.cat([h_correct[n:], h_incorrect[n:]], dim=-1))
        return z_student, z_exercise

    def _lightgcn(self, adj):
        emb = self.node_emb.weight
        layers = [emb]
        for _ in range(self.gcn_layers):
            emb = torch.sparse.mm(adj, emb)
            layers.append(emb)
        return torch.stack(layers, dim=1).mean(dim=1)

    def _alignment_loss(self, z_student, semantic, student_id):
        logit_b2m = F.normalize(z_student[student_id], dim=-1) @ F.normalize(semantic, dim=-1).T
        logit_m2b = F.normalize(semantic[student_id], dim=-1) @ F.normalize(z_student, dim=-1).T
        return 0.5 * (F.cross_entropy(logit_b2m / self.temperature, student_id)
                      + F.cross_entropy(logit_m2b / self.temperature, student_id))

    def _gsae(self, fused):
        z_struct = self.enc_struct(fused)
        z_semantic = self.enc_semantic(fused)
        reconstructed = self.gsae_decoder(torch.cat([z_struct, z_semantic], dim=-1))
        recon = F.mse_loss(reconstructed, fused, reduction="none").sum(dim=-1).mean()
        sparsity = self.beta_struct * z_struct.abs().sum() + self.beta_semantic * z_semantic.abs().sum()
        cross_covariance = z_struct.T @ z_semantic / fused.size(0)
        decorrelation = (cross_covariance ** 2).sum()
        return torch.cat([z_struct, z_semantic], dim=-1), recon + sparsity + self.gamma_decor * decorrelation

    def _diagnose(self, student_ts, exercise_rep, exercise_id):
        return compute_interaction(self.inter_func, self.transfer_student(student_ts),
                                   exercise_rep, self.disc_emb, self.q_matrix, exercise_id,
                                   self.knowledge_impact_emb)

    def _integrated_gradients(self, x0, exercise_rep, exercise_id):
        dim = self.latent_dim
        was_training = self.inter_func.training
        self.inter_func.eval()
        grads = torch.zeros_like(x0)
        for step in range(1, self.ig_steps + 1):
            for channel in (0, 1):
                interpolated = ((step / self.ig_steps) * x0[:, channel * dim:(channel + 1) * dim]) \
                    .detach().requires_grad_(True)
                pieces = [x0[:, :dim], x0[:, dim:]]
                pieces[channel] = interpolated
                with torch.enable_grad():
                    score = self._diagnose(torch.cat(pieces, dim=-1), exercise_rep, exercise_id).sum()
                    grads[:, channel * dim:(channel + 1) * dim] += torch.autograd.grad(score, interpolated)[0]
        if was_training:
            self.inter_func.train()
        return grads * x0 / self.ig_steps

    @staticmethod
    def _suppression(guide):
        guide_max = guide.max(dim=-1, keepdim=True).values
        guide_min = guide.min(dim=-1, keepdim=True).values
        return (guide_max - guide) / (guide_max - guide_min + 1e-8)

    def _slow_flow(self, x0, x_t, t_index, guide_scaled, step):
        gamma = self.gamma_max * min(1.0, step / max(self.warmup_iters, 1))
        with torch.no_grad():
            x0_slow = self.denoiser_ema(x_t, t_index, guide_scaled, x0)
        return (1.0 - gamma) * x0 + gamma * x0_slow

    def _predict_eps(self, x_t, t_index, guide_scaled, cond):
        return (x_t - self._coef(self.sqrt_alpha_bar, t_index) * self.denoiser(x_t, t_index, guide_scaled, cond)) \
            / self._coef(self.sqrt_one_minus_alpha_bar, t_index)

    def _reverse_diffusion(self, x_t, guide_scaled, cond, suppress, generator=None):
        x = x_t
        for t in range(self.diffusion_steps, 0, -1):
            zeta = self._randn_like(x, generator) if t > 1 else torch.zeros_like(x)
            x = self._reverse_step(x, t - 1, guide_scaled, cond, suppress, zeta)
        return x

    def _reverse_step(self, x, t_index, guide_scaled, cond, suppress, zeta):
        eps = self._predict_eps(x, t_index, guide_scaled, cond)
        return ((x - self._coef(self.eps_coef, t_index) * eps) * self._coef(self.inv_sqrt_alpha, t_index)
                + self._coef(self.sigma, t_index) * zeta - self.eta * suppress * x)

    @staticmethod
    def _randn_like(tensor, generator=None):
        return torch.randn(tensor.shape, device=tensor.device, dtype=tensor.dtype, generator=generator)

    @staticmethod
    def _coef(buffer, t_index):
        value = buffer[t_index]
        return value.view(1, 1) if value.dim() == 0 else value.view(-1, 1)


    def trainable_parameters(self):
        return [param for param in self.parameters() if param.requires_grad]

    def monotonicity(self):
        self.inter_func.monotonicity()

    @torch.no_grad()
    def update_ema(self):
        for ema_param, param in zip(self.denoiser_ema.parameters(), self.denoiser.parameters()):
            ema_param.mul_(self.ema_decay).add_(param.detach(), alpha=1.0 - self.ema_decay)
