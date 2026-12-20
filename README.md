# GIDD for cognitive diagnosis

Run [`exp_GIDD.py`](exp_GIDD.py) from the repository root. It uses the local [`gidd_core`](gidd_core/) package introduced in [aae7086](https://github.com/HY2027/WWW2209/commit/aae7086c5fae9431b8846f768f3b1a81ed47129b). With the default NCDM backbone, the first model line reads **`Model: gidd_core.model.GIDD / ncdm`**.

Earlier versions of the entry point imported the GIDD implementation in `inscd`. That code remains for reference. The commands below use the standalone implementation and do not require Weights & Biases. Explicit requests for other methods go to [`exp_baselines.py`](exp_baselines.py).

## Quick check on CPU

Use Python 3.12 in a fresh environment. The following commands install the tested CPU dependencies and run both comparisons without downloading a dataset.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements-gidd.txt
python exp_GIDD.py --demo --ablation both
```

The demo uses random initialization, eight synthetic students, 64 training graph observations and 32 held-out responses. Look at `max_abs_probability_change` and `changed_decisions` separately. Probabilities can change without crossing the 0.5 threshold. The demo checks the prediction path only.

To exercise training, save one checkpoint and run the two checks separately, use fresh output directories.

```bash
python exp_GIDD.py --demo --epochs 1 --out runs/demo-fit
python exp_GIDD.py --demo --checkpoint runs/demo-fit/checkpoint.pt --ablation guidance --out runs/demo-r1
python exp_GIDD.py --demo --checkpoint runs/demo-fit/checkpoint.pt --ablation representation --out runs/demo-r2
```

## What the ablations measure

Both comparisons hold the trained parameters fixed. The reference always calls [`GIDD.extract`](gidd_core/model.py) with `train=False`. [`gidd_ablations.py`](gidd_ablations.py) evaluates the alternatives using the same student projection, exercise representations, Q matrix and diagnosis head.

| Option | Output | Intervention at inference |
|---|---|---|
| `--ablation none` (default) | `student_specific_after` | Predict from the output of student-specific reverse diffusion. |
| `--ablation guidance` (R1) | Reference and `shared_after` | Replace the individual guidance vectors with one mean vector. Both arms use denoised representations. |
| `--ablation representation` (R2) | Reference and `before` | Supply the pre-diffusion G-SAE output to the same prediction head. |
| `--ablation both` | All three outputs | Reuse one reference for R1 and R2. |

**R1.** The model computes integrated gradients of predicted response probabilities in the structural and semantic channels. It averages attributions over each student's exercises within the batch before computing the guidance vector. The runner keeps each student's evaluation queries together. It averages the resulting vectors over all distinct evaluation students, giving each student one vote. This shared vector depends on the query cohort and uses no held-out labels. Both the noise predictor and the suppression term receive the shared guidance. The two arms use identical Gaussian draws.

**R2.** The reference passes the reconstructed representation to the student projection. The comparison passes the original G-SAE representation to that projection, bypassing reverse diffusion. No parameters are updated between predictions.

These are paired inference checks. They do not train a separate shared-guidance model. The scripts support new runs with supplied data and settings. The repository does not include the benchmark data, original run logs or historical checkpoints.

## Run on prepared data

Use headerless numeric CSV or two-dimensional NumPy `.npy` files with consistent zero-based IDs. Supply profiles computed from training records only. The runner requires explicit profiles for real data to avoid silently replacing semantic inputs with trainable embeddings.

| Argument | File contents |
|---|---|
| `--train` | One training response per row, with student ID, exercise ID and binary label |
| `--test` | Held-out responses in the same column order |
| `--q` | Binary exercise-by-concept matrix |
| `--profiles` | Student-by-feature matrix of profile embeddings |

For example, place the four files under `datasets/Assist0910/`. This example trains once and runs both comparisons. The seed and epoch count are examples.

```bash
python exp_GIDD.py --train datasets/Assist0910/train.csv --test datasets/Assist0910/test.csv \
  --q datasets/Assist0910/q.npy --profiles datasets/Assist0910/profiles.npy \
  --backbone ncdm --epochs 10 --seed 1 --eval-seed 0 --ablation both --out runs/assist-s1
```

To run just R1 from that checkpoint, use the same inputs and replace `--epochs` with `--checkpoint`. For R2, change `guidance` to `representation` and choose a different output directory.

```bash
python exp_GIDD.py --train datasets/Assist0910/train.csv --test datasets/Assist0910/test.csv \
  --q datasets/Assist0910/q.npy --profiles datasets/Assist0910/profiles.npy \
  --checkpoint runs/assist-s1/checkpoint.pt --seed 1 --eval-seed 0 \
  --ablation guidance --out runs/assist-s1-r1
```

Checkpoints saved by this runner store the model configuration, parameters and a training-row fingerprint. Reloading reconstructs the graph from the supplied rows and checks the training fingerprint, profile embeddings and Q matrix. Use the same split, noise ratio, seed, batch settings and device for paired runs. Load only checkpoints you trust.

### Five seeds and four training-label noise levels

This Bash example uses one prepared split and fixed profiles across seeds and noise levels. Adjust the input directory for Junyi1808 or Eedi50. If the protocol regenerates profiles for each run, pass the matching file inside the loop.

```bash
data=datasets/Assist0910
for seed in 1 2 3 4 5; do
  for noise in 0 0.05 0.10 0.15; do
    python exp_GIDD.py --train "$data/train.csv" --test "$data/test.csv" \
      --q "$data/q.npy" --profiles "$data/profiles.npy" --epochs 10 \
      --seed "$seed" --eval-seed 0 --noise-ratio "$noise" --ablation both \
      --out "runs/Assist0910/seed-$seed/noise-$noise"
  done
done
```

- `--noise-ratio` flips a fixed subset of training labels once. For each original class, the runner samples the floor of the requested fraction times the class size, without replacement. Held-out labels are unchanged. Leave this at zero for already perturbed inputs.
- `--flip-ratio` controls the separate training-time recovery task in [`gidd_core.training.train`](gidd_core/training.py). Its default is 0.1, including at zero external noise.
- Use the arithmetic mean of the five per-seed accuracies for each noise level. Compare arms within the same seed.

### Existing dataset directories

The entry point also accepts the earlier `--method GIDD`, `--data_type`, `--test_size`, `--if_type`, `--epoch`, `--batch_size` and `--noise_ratio` spellings. For `--data_type junyi`, put `config.json`, the response matrix, the Q matrix and `stu_emb.npy` in `datasets/junyi/`. The minimal example below describes an eight-student dataset. Use your own counts and filenames.

```json
{
  "files": {"response": "responses.csv", "q_matrix": "q.npy"},
  "info": {"student_num": 8, "exercise_num": 12, "knowledge_num": 6}
}
```

```bash
python exp_GIDD.py --method GIDD --data_type junyi --test_size 0.2 --seed 1 \
  --if_type ncd --epoch 10 --ablation both --out runs/junyi-s1
```

This mode uses a seeded row split with scikit-learn's `train_test_split` and a training size of `int((1 - test_size) * n_rows)`. Supply profiles for that exact training split. Prefer explicit train/test files when the split is already available. The supported GIDD backbones are `ncdm` (also `ncd`), `cdmfkc`, `irt` and `mirt`. Use `--device cuda:0` with a compatible CUDA build of PyTorch.

## Outputs and tests

Each run prints a JSON summary after the model and training messages. With `--out`, the runner writes the following files into a new directory.

- `summary.json` records settings, data fingerprints, accuracy in percent, AUC, F1 and reference-minus-alternative differences in percentage points. Check `overlapping_student_exercise_pairs` against your split protocol.
- `probabilities.npz` contains one probability array per arm in the original test-row order.
- `flipped_indices.npy` holds the zero-based positions flipped in the supplied training split.
- `checkpoint.pt` is saved when the model was created in this run. It includes student embeddings and the Q matrix. Keep it and row-level outputs private.

```bash
python exp_GIDD.py --help
python -m unittest -v test_gidd
```
