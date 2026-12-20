from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = ("irt", "mirt", "ncdm", "cdmfkc")
CONCEPT_AWARE = ("ncdm", "cdmfkc")
DEFAULT_DROPOUT = {"irt": 0.0, "mirt": 0.0, "ncdm": 0.0, "cdmfkc": 0.5}


def default_embedding_dim(backbone, knowledge_num):
    return 32 if backbone in ("irt", "mirt") else knowledge_num


def initialize_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.xavier_normal_(module.weight)


def compute_interaction(inter_func, student_ts, exercise_rep, disc_emb, q_matrix, exercise_id,
                        knowledge_impact_emb=None):
    kwargs = {}
    if knowledge_impact_emb is not None:
        kwargs["knowledge_impact"] = knowledge_impact_emb(exercise_id)
    return inter_func.compute(student_ts, exercise_rep, disc_emb(exercise_id), q_matrix[exercise_id], **kwargs)


def _monotone_mlp(in_dim, hidden_dims, dropout):
    hidden_dims = tuple(hidden_dims)
    if not hidden_dims:
        raise ValueError("hidden_dims must contain at least one hidden layer")
    layers = OrderedDict()
    for idx, hidden_dim in enumerate(hidden_dims):
        if idx == 0:
            layers.update({"linear0": nn.Linear(in_dim, hidden_dim), "activation0": nn.Tanh()})
        else:
            layers.update({"dropout{}".format(idx): nn.Dropout(p=dropout),
                           "linear{}".format(idx): nn.Linear(hidden_dims[idx - 1], hidden_dim),
                           "activation{}".format(idx): nn.Tanh()})
    layers.update({"dropout{}".format(len(hidden_dims)): nn.Dropout(p=dropout),
                   "linear{}".format(len(hidden_dims)): nn.Linear(hidden_dims[-1], 1),
                   "activation{}".format(len(hidden_dims)): nn.Sigmoid()})
    return nn.Sequential(layers)


class _InteractionFunction(nn.Module):
    student_dim = None
    exercise_dim = None

    def monotonicity(self):
        ...


class IRT_IF(_InteractionFunction):
    def __init__(self, student_dim, exercise_dim):
        super().__init__()
        self.student_dim = student_dim
        self.exercise_dim = exercise_dim
        self.transform_student = nn.Linear(student_dim, 1)
        self.transform_exercise = nn.Linear(exercise_dim, 1)

    def compute(self, student_ts, diff_ts, disc_ts, q_mask, **kwargs):
        return torch.sigmoid(self.transform_student(student_ts) - self.transform_exercise(diff_ts)).view(-1)


class MIRT_IF(_InteractionFunction):
    def __init__(self, latent_dim):
        super().__init__()
        self.student_dim = latent_dim
        self.exercise_dim = latent_dim

    def compute(self, student_ts, diff_ts, disc_ts, q_mask, **kwargs):
        return torch.sigmoid(torch.sum(F.softplus(diff_ts) * student_ts, dim=-1) - disc_ts.view(-1))


class NCD_IF(_InteractionFunction):
    def __init__(self, knowledge_num, hidden_dims=(512, 256), dropout=0.0):
        super().__init__()
        self.student_dim = knowledge_num
        self.exercise_dim = knowledge_num
        self.mlp = _monotone_mlp(knowledge_num, hidden_dims, dropout)

    def compute(self, student_ts, diff_ts, disc_ts, q_mask, **kwargs):
        input_x = torch.sigmoid(disc_ts) * (torch.sigmoid(student_ts) - torch.sigmoid(diff_ts)) * q_mask
        return self.mlp(input_x).view(-1)

    def monotonicity(self):
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                layer.weight.data.clamp_(min=0)


class CDMFKC_IF(_InteractionFunction):
    def __init__(self, knowledge_num, exercise_dim, hidden_dims=(512, 256), dropout=0.5):
        super().__init__()
        self.student_dim = knowledge_num
        self.exercise_dim = exercise_dim
        self.g_impact_a = 0.5
        self.g_impact_b = 0.5
        self.transform_impact = nn.Linear(exercise_dim, knowledge_num)
        self.mlp = _monotone_mlp(knowledge_num, hidden_dims, dropout)

    def compute(self, student_ts, diff_ts, disc_ts, q_mask, knowledge_impact=None, **kwargs):
        h_impact = self.transform_impact(torch.sigmoid(knowledge_impact))
        g_impact = torch.sigmoid(self.g_impact_a * h_impact +
                                 self.g_impact_b * torch.sigmoid(diff_ts) * torch.sigmoid(disc_ts))
        input_x = torch.sigmoid(disc_ts) * (torch.sigmoid(student_ts) + g_impact - torch.sigmoid(diff_ts)) * q_mask
        return self.mlp(input_x).view(-1)

    def monotonicity(self):
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                layer.weight.data.clamp_(min=0)


def build_interaction(backbone, student_dim, exercise_dim, knowledge_num, hidden_dims=(512, 256), dropout=None):
    if backbone == "irt":
        return IRT_IF(student_dim, exercise_dim)
    if backbone == "mirt":
        return MIRT_IF(student_dim)
    if backbone == "ncdm":
        return NCD_IF(knowledge_num, hidden_dims, DEFAULT_DROPOUT[backbone] if dropout is None else dropout)
    if backbone == "cdmfkc":
        return CDMFKC_IF(knowledge_num, exercise_dim, hidden_dims, DEFAULT_DROPOUT[backbone] if dropout is None else dropout)
    raise ValueError("Unsupported backbone: {} (choose from {})".format(backbone, BACKBONES))
