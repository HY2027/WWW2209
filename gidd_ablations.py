"""Paired inference comparisons for an unmodified gidd_core model."""

import numpy as np
import torch

import gidd_core as core


def student_batches(students, limit):
    """Keep a student's queries together and retain their original row indices."""
    order = np.argsort(students, kind="stable")
    start = end = 0
    for count in np.unique(students, return_counts=True)[1]:
        if end > start and end - start + count > limit:
            yield order[start:end]
            start = end
        end += int(count)
    yield order[start:end]


@torch.no_grad()
def predict(model, pairs, ablation, batch_size, seed):
    """Use only student and exercise IDs. Scores are computed by the caller."""
    if ablation not in {"none", "guidance", "representation", "both"}:
        raise ValueError("Unknown ablation")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or batch_size < 1:
        raise ValueError("Expected nonempty [student, exercise] pairs and a positive batch size")
    model.eval()
    device = model.betas.device
    ids = torch.as_tensor(pairs, device=device, dtype=torch.long)
    batches = list(student_batches(pairs[:, 0], batch_size))
    guidance = ablation in ("guidance", "both")
    representation = ablation in ("representation", "both")
    predictions = {"student_specific_after": np.empty(len(pairs))}
    if guidance:
        predictions["shared_after"] = np.empty(len(pairs))
    if representation:
        predictions["before"] = np.empty(len(pairs))

    # Inspect the actual conditioning inputs on the first reverse step of each
    # evaluation batch. In GIDD.extract(train=False), cond=x0 and guide=D*g.
    # No parameters, activations or model source files are modified.
    native_rng = torch.Generator(device=device).manual_seed(seed)
    saved = []
    for rows in batches:
        students, exercises = ids[torch.as_tensor(rows, device=device)].T
        if ablation == "none":
            out = model.extract(students, exercises, train=False, generator=native_rng)
        else:
            inputs = []

            def capture_first_step(module, args):
                if not inputs:
                    inputs.append((args[2], args[3]))

            hook = model.denoiser.register_forward_pre_hook(capture_first_step)
            try:
                out = model.extract(students, exercises, train=False, generator=native_rng)
            finally:
                hook.remove()
            if not inputs:
                raise RuntimeError("The reference prediction bypassed the denoiser")
            scaled_guide, x0 = inputs[0]
            saved.append((scaled_guide, x0))
        predictions["student_specific_after"][rows] = out["pred"].cpu().numpy()

    if guidance:
        # One vector across the entire evaluation cohort. Give each student
        # one vote even if their exercise counts and batch sizes differ.
        scaled = torch.cat([g for g, _ in saved])
        if len(scaled) != len(np.unique(pairs[:, 0])):
            raise RuntimeError("Student split across evaluation batches")
        shared = (scaled / model.latent_out_dim).mean(dim=0, keepdim=True)
        alt_rng = torch.Generator(device=device).manual_seed(seed)

    if saved:
        _, exercise_table = model._behavioral()
        for rows, (_, x0) in zip(batches, saved):
            students, exercises = ids[torch.as_tensor(rows, device=device)].T
            _, inverse = torch.unique(students, return_inverse=True)
            features = exercise_table[exercises]

            def readout(x):
                return core.compute_interaction(
                    model.inter_func, model.transfer_student(x)[inverse], features,
                    model.disc_emb, model.q_matrix, exercises, model.knowledge_impact_emb
                ).cpu().numpy()

            if representation:
                predictions["before"][rows] = readout(x0)
            if guidance:
                g = shared.expand_as(x0)
                initial = model._randn_like(x0, alt_rng)
                x_hat = model._reverse_diffusion(
                    initial, g * model.latent_out_dim, x0, model._suppression(g), alt_rng
                )
                predictions["shared_after"][rows] = readout(x_hat)
    if guidance and not torch.equal(native_rng.get_state(), alt_rng.get_state()):
        raise RuntimeError("The paired diffusion runs consumed different random streams")
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise FloatingPointError("Non-finite predictions")
    return predictions
