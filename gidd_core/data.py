import ast
import json
import os

import numpy as np
import pandas as pd


def _read_table(data_dir, file_name):
    path = os.path.join(data_dir, file_name)
    if not os.path.isfile(path):
        raise FileNotFoundError("Data file not found: {}".format(path))
    if file_name.endswith(".npy"):
        return np.load(path).astype(dtype=float)
    try:
        return pd.read_csv(path, header=None).to_numpy(dtype=float)
    except pd.errors.EmptyDataError:
        raise ValueError("Data file is empty: {}".format(path)) from None


class ResponseData:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        config_path = os.path.join(data_dir, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError("Dataset config file not found: {}".format(config_path))
        with open(config_path, encoding="utf-8") as file:
            self.config = json.load(file)
        self.response = _read_table(data_dir, self.config["files"]["response"])
        self.q_matrix = _read_table(data_dir, self.config["files"]["q_matrix"])
        self.student_num = int(self.config["info"]["student_num"])
        self.exercise_num = int(self.config["info"]["exercise_num"])
        self.knowledge_num = int(self.config["info"]["knowledge_num"])
        self._check()

    def _check(self):
        if self.response.ndim != 2 or self.response.shape[1] != 3:
            raise ValueError("response must be an N x 3 array of [student, exercise, score]; got shape {}".format(self.response.shape))
        if self.response.shape[0] == 0:
            raise ValueError("response must contain at least one record")
        if self.q_matrix.shape != (self.exercise_num, self.knowledge_num):
            raise ValueError("q_matrix must have shape ({}, {}); got {}"
                             .format(self.exercise_num, self.knowledge_num, self.q_matrix.shape))
        if not np.isfinite(self.q_matrix).all():
            raise ValueError("q_matrix must contain only finite values")
        for column, bound, name in ((0, self.student_num, "student"), (1, self.exercise_num, "exercise")):
            if self.response[:, column].min() < 0 or self.response[:, column].max() >= bound:
                raise ValueError("{} id must lie in [0, {})".format(name, bound))
        if not np.isin(self.response[:, 2], (0.0, 1.0)).all():
            raise ValueError("scores must be 0 or 1")

    def __len__(self):
        return self.response.shape[0]


def load_llm_embeddings(path, student_num):
    if path.endswith(".npy"):
        embedding = np.load(path).astype(dtype=float)
    else:
        rows = []
        with open(path, encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                rows.append(ast.literal_eval(line) if line.startswith("[")
                            else np.asarray(line.replace(",", " ").split(), dtype=float))
        embedding = np.asarray(rows, dtype=float)
    if embedding.ndim != 2 or embedding.shape[0] != student_num:
        raise ValueError("Student profile embeddings {} must have shape [{}, D]; got {}".format(path, student_num, embedding.shape))
    return embedding


def find_llm_embeddings(data_dir, student_num, name="stu_emb"):
    for file_name in (name + ".npy", name):
        path = os.path.join(data_dir, file_name)
        if os.path.isfile(path):
            return load_llm_embeddings(path, student_num)
    return None
