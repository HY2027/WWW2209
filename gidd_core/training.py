from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .backbones import BACKBONES, CONCEPT_AWARE, build_interaction, default_embedding_dim
from .model import GIDD


def build_gidd(data, backbone="ncdm", llm_stu_emb=None, **hyperparameters):
    if backbone not in BACKBONES:
        raise ValueError("Unsupported backbone: {} (choose from {})".format(backbone, BACKBONES))
    latent_dim = hyperparameters.pop("latent_dim", None)
    if latent_dim is None:
        latent_dim = default_embedding_dim(backbone, data.knowledge_num)
    elif backbone in CONCEPT_AWARE and int(latent_dim) != data.knowledge_num:
        raise ValueError("{} takes one input per knowledge concept, so latent_dim must be {}; got {}"
                         .format(backbone, data.knowledge_num, latent_dim))
    if llm_stu_emb is not None:
        llm_stu_emb = np.asarray(llm_stu_emb, dtype=float)
        if llm_stu_emb.ndim != 2 or llm_stu_emb.shape[0] != data.student_num:
            raise ValueError("llm_stu_emb must have shape [{}, D]; got {}".format(data.student_num, llm_stu_emb.shape))
    if llm_stu_emb is None:
        print("warning: no student profile embeddings given; the semantic branch uses a learnable embedding "
              "instead of the LLM profiles", flush=True)
    inter_func = build_interaction(backbone, latent_dim, latent_dim, data.knowledge_num)
    model = GIDD(data.student_num, data.exercise_num, data.knowledge_num, data.q_matrix, inter_func,
                 backbone=backbone, llm_stu_emb=llm_stu_emb, latent_dim=latent_dim, **hyperparameters)
    model.all_responses = getattr(data, "response", None)
    return model


def train(model, responses, epochs, batch_size=4096, lr=0.04, weight_decay=0.0, flip_ratio=0.1,
          lambda_aux=5e-4, grad_clip=0.0):
    responses = np.asarray(responses)
    if responses.ndim != 2 or responses.shape[1] != 3 or responses.shape[0] == 0:
        raise ValueError("responses must be a non-empty N x 3 array of [student, exercise, score]")
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    student_id = torch.as_tensor(np.ascontiguousarray(responses[:, 0]).astype(np.int64), dtype=torch.long,
                                 device=device)
    exercise_id = torch.as_tensor(np.ascontiguousarray(responses[:, 1]).astype(np.int64), dtype=torch.long,
                                  device=device)
    label = torch.as_tensor(responses[:, 2], dtype=dtype, device=device)
    model.set_response(student_id, exercise_id, responses[:, 2])

    parameters = model.trainable_parameters()
    optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    n_train = label.numel()
    batch_size = max(1, min(int(batch_size), n_train))

    history = []
    step = 0
    for _ in range(int(epochs)):
        model.train()
        totals = defaultdict(float)
        permutation = torch.randperm(n_train, device=device)
        n_batch = 0
        for begin in range(0, n_train, batch_size):
            index = permutation[begin:begin + batch_size]
            optimizer.zero_grad()
            flip_index = model.perturb(flip_ratio)
            n_rer = min(batch_size, flip_index.numel())
            rer_index = flip_index[torch.randperm(flip_index.numel(), device=device)[:n_rer]]
            n_main = index.numel()
            out = model.extract(torch.cat([student_id[index], student_id[rer_index]]),
                                torch.cat([exercise_id[index], exercise_id[rer_index]]), step=step)
            l_cls = F.binary_cross_entropy(out["pred"][:n_main], label[index])
            l_rer = (F.binary_cross_entropy(out["pred"][n_main:], label[rer_index]) if n_rer > 0
                     else torch.zeros((), device=device, dtype=dtype))
            loss = l_cls + lambda_aux * (out["l_align"] + l_rer + out["l_gsae"] + out["l_diff"])
            for key, value in (("cls", l_cls), ("align", out["l_align"]), ("rer", l_rer),
                               ("gsae", out["l_gsae"]), ("diff", out["l_diff"])):
                totals[key] += float(value.detach())
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
            optimizer.step()
            model.monotonicity()
            model.update_ema()
            step += 1
            n_batch += 1
        losses = OrderedDict((key, value / n_batch) for key, value in totals.items())
        history.append(losses)
        print("epoch {} | ".format(len(history))
              + " ".join("{} {:.4f}".format(key, value) for key, value in losses.items()), flush=True)
    model.build_graphs(model.train_label)        # label flips are for training only
    return history


@torch.no_grad()
def evaluate(model, rows, batch_size, metrics, doa_top_k=10, doa_count_rows=None, seed=0):
    rows = np.asarray(rows, dtype=float)
    if len(rows) == 0:                   # e.g. no validation split: nothing to measure
        reported = [metric for metric in metrics if metric != "doa" or model.backbone in CONCEPT_AWARE]
        return OrderedDict((metric, float("nan")) for metric in reported)
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    if model.train_label is not None:
        model.build_graphs(model.train_label)
    generator = (torch.Generator(device=device).manual_seed(seed)
                 if seed is not None and device.type in ("cpu", "cuda") else None)
    dtype = next(model.parameters()).dtype
    student_id = torch.as_tensor(np.ascontiguousarray(rows[:, 0]).astype(np.int64), dtype=torch.long, device=device)
    exercise_id = torch.as_tensor(np.ascontiguousarray(rows[:, 1]).astype(np.int64), dtype=torch.long, device=device)
    mastery_sum = torch.zeros(model.student_num, model.inter_func.student_dim, dtype=dtype, device=device)
    mastery_count = torch.zeros(model.student_num, dtype=dtype, device=device)
    preds = []
    for begin in range(0, len(rows), batch_size):
        out = model.extract(student_id[begin:begin + batch_size], exercise_id[begin:begin + batch_size],
                            train=False, generator=generator)
        preds.append(out["pred"])
        mastery_sum.index_add_(0, out["student_id"], out["mastery_ts"])
        mastery_count.index_add_(0, out["student_id"], torch.ones_like(out["student_id"], dtype=mastery_sum.dtype))
    if was_training:
        model.train()

    pred = torch.cat(preds).float().cpu().numpy()
    label = rows[:, 2]
    results = OrderedDict()
    if "acc" in metrics:
        results["acc"] = accuracy_score(label, pred >= 0.5)
    if "auc" in metrics:
        results["auc"] = roc_auc_score(label, pred) if len(np.unique(label)) > 1 else float("nan")
    if "f1" in metrics:
        results["f1"] = f1_score(label, pred >= 0.5, zero_division=0)
    if "doa" in metrics and model.backbone in CONCEPT_AWARE:
        mastery = (mastery_sum / mastery_count.clamp(min=1).unsqueeze(-1)).sigmoid().cpu().numpy()
        if doa_count_rows is None:
            doa_count_rows = model.all_responses
        results["doa"] = degree_of_agreement(mastery, model.q_matrix.cpu().numpy(), rows, doa_top_k, doa_count_rows)
    return results


def degree_of_agreement(mastery, q_matrix, rows, top_k=10, count_rows=None):
    knowledge_num = q_matrix.shape[1]
    exercise_ids = rows[:, 1].astype(np.int64)
    if knowledge_num > 30:
        if count_rows is None:
            raise ValueError("count_rows, the response records of the whole dataset, is needed to pick the top-{} "
                             "concepts when there are more than 30 concepts".format(top_k))
        concepts = np.argsort(q_matrix[count_rows[:, 1].astype(np.int64)].sum(axis=0))
        concepts = concepts[::-1][:top_k]
    else:
        concepts = range(knowledge_num)
    order = np.argsort(exercise_ids, kind="stable")
    exercise_ids, student_ids, scores = exercise_ids[order], rows[:, 0][order].astype(np.int64), rows[:, 2][order]
    unique_exercise, first = np.unique(exercise_ids, return_index=True)

    records = {int(exercise): (student_ids[begin:end], scores[begin:end])
               for exercise, begin, end in zip(unique_exercise, first, list(first[1:]) + [len(exercise_ids)])}

    doa_list = []
    for concept in concepts:
        concordant = discordant = 0
        value = mastery[:, concept]
        for exercise_id in np.flatnonzero(q_matrix[:, concept] != 0):
            if exercise_id not in records:
                continue
            student, outcome = records[int(exercise_id)]
            correct = value[student[outcome == 1]]
            wrong = np.sort(value[student[outcome == 0]])
            if len(correct) == 0 or len(wrong) == 0:
                continue
            lower = np.searchsorted(wrong, correct, side="left")
            higher = len(wrong) - np.searchsorted(wrong, correct, side="right")
            concordant += int(lower.sum())
            discordant += int(higher.sum())
        if concordant > 0:
            doa_list.append(concordant / (concordant + discordant))
    return float(np.mean(doa_list)) if doa_list else float("nan")
