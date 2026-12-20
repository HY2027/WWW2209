"""GIDD training and paired evaluation. Run python exp_GIDD.py --help."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

import gidd_core as core
from gidd_ablations import predict


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--method", default="GIDD", type=str.upper, choices=["GIDD"])
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--demo", action="store_true", help="Generate a synthetic CPU-ready example")
    data.add_argument("--train", type=Path, help="Training rows (CSV or NPY)")
    data.add_argument("--data_type", help="Dataset directory under datasets/ with config.json")
    p.add_argument("--test", type=Path, help="Held-out rows, used with --train")
    p.add_argument("--q", type=Path, help="Exercise-by-concept matrix, used with --train")
    p.add_argument("--profiles", type=Path, help="Training-only student embeddings (CSV or NPY)")
    p.add_argument("--test_size", type=float, default=0.2, help="Fraction for --data_type split")
    p.add_argument("--exp_type", default="cdm", choices=["cdm"], help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, default=2209, help="Split, perturbation and training seed")
    p.add_argument("--eval-seed", type=int, default=678, help="Paired reverse diffusion seed")
    p.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    p.add_argument("--noise-ratio", "--noise_ratio", type=float, default=0.0,
                   help="Fixed fraction of training labels flipped within each class")
    p.add_argument("--out", type=Path, help="New directory for metrics and per-row probabilities")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--epochs", "--epoch", type=int, help="Fresh training epochs (10 for real data)")
    mode.add_argument("--checkpoint", type=Path, help="Load a checkpoint saved by this entry point")
    p.add_argument("--ablation", choices=["none", "guidance", "representation", "both"],
                   default="none", help="Run a paired inference comparison at fixed weights")
    p.add_argument("--eval-batch-size", type=int, default=4096, help="Target rows per evaluation batch")
    p.add_argument("--backbone", "--if_type", choices=(*core.BACKBONES, "ncd"), type=str.lower)
    p.add_argument("--gcn_layers", type=int)
    p.add_argument("--latent_dim", type=int)
    p.add_argument("--diffusion-steps", type=int)
    p.add_argument("--ig-steps", type=int)
    p.add_argument("--eta", type=float)
    p.add_argument("--batch-size", "--batch_size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight_decay", type=float)
    p.add_argument("--flip-ratio", "--flip_ratio", type=float, help="Auxiliary label recovery in training")
    p.add_argument("--lambda-aux", type=float)
    return p


def matrix(path):
    x = (np.load(path, allow_pickle=False) if path.suffix == ".npy"
         else np.loadtxt(path, delimiter=",", ndmin=2))
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite nonempty matrix in {path}")
    return x


def demo():
    students, exercises, concepts = 8, 12, 6
    q = np.eye(concepts)[np.arange(exercises) % concepts]
    q[np.arange(exercises), (np.arange(exercises) * 3 + 1) % concepts] = 1
    rows = np.array([(s, j, (s + j + j // 3 + s * j) % 2)
                     for j in range(exercises) for s in range(students)])
    profiles = np.random.default_rng(2209).normal(size=(students, 10))
    return rows[:64], rows[64:], q, profiles


def load_inputs(args):
    if args.train is None and (args.test or args.q):
        raise ValueError("--test and --q require --train")
    if args.demo:
        if args.profiles:
            raise ValueError("--demo supplies its own synthetic profiles")
        train, test, q, profiles = demo()
    elif args.train:
        if not (args.test and args.q and args.profiles):
            raise ValueError("--train requires --test, --q and --profiles")
        train, test, q, profiles = map(matrix, (args.train, args.test, args.q, args.profiles))
    else:
        directory = Path("datasets") / args.data_type
        data = core.ResponseData(directory)
        train, test = train_test_split(data.response, random_state=args.seed,
                                       train_size=int((1 - args.test_size) * len(data)))
        q = data.q_matrix
        profiles = (matrix(args.profiles) if args.profiles else
                    core.find_llm_embeddings(directory, data.student_num))
        if profiles is None or len(profiles) != data.student_num:
            raise ValueError("Supply matching student profiles via --profiles or stu_emb.npy")
    if not np.isin(q, [0, 1]).all() or not np.isfinite(profiles).all() or not profiles.size:
        raise ValueError("Expected a binary Q matrix and finite student embeddings")
    for x in (train, test):
        if (x.shape[1] != 3 or not np.all(x == np.floor(x)) or
                not np.isin(x[:, 2], [0, 1]).all() or (x[:, :2] < 0).any() or
                x[:, 0].max() >= len(profiles) or x[:, 1].max() >= len(q)):
            raise ValueError("Expected [student ID, exercise ID, binary score] with valid zero-based IDs")
    return train.astype(np.int64), test.astype(np.int64), q, profiles


def inject_noise(train, ratio, seed):
    """Sample without replacement within each original label class."""
    rng = np.random.default_rng(seed)
    selected = []
    for label in (0, 1):
        idx = np.flatnonzero(train[:, 2] == label)
        selected.append(rng.choice(idx, int(len(idx) * ratio), replace=False))
    flipped = np.sort(np.concatenate(selected))
    train[flipped, 2] = 1 - train[flipped, 2]
    return flipped


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def metrics(probabilities, labels):
    result = {}
    reference = probabilities["student_specific_after"]
    for name, p in probabilities.items():
        decisions = p >= 0.5
        result[name] = {
            "accuracy_pct": float(100 * np.mean(decisions == labels)),
            "auc": float(roc_auc_score(labels, p)) if len(np.unique(labels)) > 1 else None,
            "f1": float(f1_score(labels, decisions, zero_division=0)),
        }
        if name != "student_specific_after":
            result[name].update(
                reference_minus_alternative_pp=result["student_specific_after"]["accuracy_pct"]
                                               - result[name]["accuracy_pct"],
                mean_abs_probability_change=float(np.abs(reference - p).mean()),
                max_abs_probability_change=float(np.abs(reference - p).max()),
                probability_changes_above_1e_6=int((np.abs(reference - p) > 1e-6).sum()),
                changed_decisions=int(((reference >= 0.5) != decisions).sum()),
            )
    return result


def run(args):
    if Path(core.__file__).resolve().parent != Path(__file__).resolve().parent / "gidd_core":
        raise RuntimeError("Expected the gidd_core package alongside exp_GIDD.py")
    if args.out and args.out.exists():
        raise ValueError("Choose a new --out directory to avoid replacing an existing run")
    if not (0 <= args.seed < 2**32 and 0 <= args.noise_ratio <= 1 and 0 < args.test_size < 1):
        raise ValueError("Check --seed, --noise-ratio and --test_size")
    if args.flip_ratio is not None and not 0 <= args.flip_ratio < 1:
        raise ValueError("--flip-ratio must be in [0, 1)")
    for name in ("epochs", "batch_size", "eval_batch_size", "diffusion_steps", "ig_steps", "latent_dim"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.gcn_layers is not None and args.gcn_layers < 0:
        raise ValueError("gcn_layers must be nonnegative")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, test, q, profiles = load_inputs(args)
    flipped = inject_noise(train, args.noise_ratio, args.seed)
    data = argparse.Namespace(student_num=len(profiles), exercise_num=len(q),
                              knowledge_num=q.shape[1], q_matrix=q)
    model_keys = ("latent_dim", "gcn_layers", "diffusion_steps", "ig_steps", "eta")
    train_keys = ("batch_size", "lr", "weight_decay", "flip_ratio", "lambda_aux")
    model_options = {k: vars(args)[k] for k in model_keys if vars(args)[k] is not None}
    train_options = {k: vars(args)[k] for k in train_keys if vars(args)[k] is not None}
    graph_hash = signature(train)
    backbone = "ncdm" if args.backbone == "ncd" else args.backbone
    if args.checkpoint:
        if model_options or train_options:
            raise ValueError("Checkpoint mode restores model and training options. Omit overrides.")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if ckpt["train_sha256"] != graph_hash:
            raise ValueError("Training graph mismatch. Check the training rows, split seed and noise ratio.")
        if backbone and backbone != ckpt["backbone"]:
            raise ValueError("Backbone differs from checkpoint")
        backbone, model_options = ckpt["backbone"], ckpt["model_options"]
        train_options, epochs = ckpt["train_options"], ckpt["epochs"]
    else:
        backbone = backbone or "ncdm"
        epochs = args.epochs or (0 if args.demo else 10)
        defaults = inspect.signature(core.train).parameters
        train_options = {k: train_options.get(k, defaults[k].default) for k in train_keys}

    model = core.build_gidd(data, backbone=backbone, llm_stu_emb=profiles, **model_options)
    if type(model) is not core.GIDD:
        raise RuntimeError("Expected gidd_core.GIDD")
    model_options = {key: getattr(model, key) for key in model_keys}
    print(f"Model: {type(model).__module__}.{type(model).__name__} / {backbone}")
    if args.checkpoint:
        for name in ("q_matrix", "semantic.llm_emb"):
            if not torch.equal(ckpt["state"][name], model.state_dict()[name]):
                raise ValueError(f"Input differs from checkpoint for {name}")
        model.load_state_dict(ckpt["state"], strict=True)
        del ckpt
    model.to(args.device)
    if not args.checkpoint and epochs:
        core.train(model, train, epochs=epochs, **train_options)

    # The training adjacency is not stored in the PyTorch state dictionary.
    model.set_response(*train.T)
    probabilities = predict(model, test[:, :2], args.ablation, args.eval_batch_size, args.eval_seed)
    settings = dict(backbone=backbone, model_options=model_options, train_options=train_options,
                    epochs=epochs, train_sha256=graph_hash)
    train_pairs = train[:, 0] * len(q) + train[:, 1]
    test_pairs = test[:, 0] * len(q) + test[:, 1]
    pair_overlap = int(len(np.intersect1d(train_pairs, test_pairs)))
    summary = dict(**settings, implementation=type(model).__module__, synthetic=args.demo,
                   checkpoint_loaded=bool(args.checkpoint), seed=args.seed, eval_seed=args.eval_seed,
                   ablation=args.ablation, eval_batch_size=args.eval_batch_size, device=args.device,
                   overlapping_student_exercise_pairs=pair_overlap, torch_version=str(torch.__version__),
                   profile_sha256=signature(profiles), q_sha256=signature(q),
                   noise_ratio=args.noise_ratio, flipped_rows=len(flipped),
                   train_rows=len(train), test_rows=len(test), test_sha256=signature(test),
                   results=metrics(probabilities, test[:, 2]))
    report = json.dumps(summary, indent=2, allow_nan=False)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        if not args.checkpoint:
            torch.save(dict(**settings, state=model.state_dict()), args.out / "checkpoint.pt")
        np.savez_compressed(args.out / "probabilities.npz", **probabilities)
        np.save(args.out / "flipped_indices.npy", flipped)
        (args.out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    # Keep earlier commands for other methods separate from the GIDD imports.
    dispatch = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    dispatch.add_argument("--method", default="GIDD")
    method = dispatch.parse_known_args()[0].method.upper()
    if "GIDD" not in method:
        runpy.run_path(str(Path(__file__).with_name("exp_baselines.py")), run_name="__main__")
    else:
        cli = parser()
        try:
            run(cli.parse_args())
        except (ValueError, FileNotFoundError) as error:
            cli.error(str(error))
