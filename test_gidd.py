"""CPU regression tests for the public entry point and paired comparisons."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import exp_GIDD as experiment
import gidd_core as core
from gidd_ablations import predict


class GIDDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def launch(self, name, *argv):
        target = self.root / name
        opts = experiment.parser().parse_args([*argv, "--out", str(target)])
        with contextlib.redirect_stdout(io.StringIO()):
            experiment.run(opts)
        summary = json.loads((target / "summary.json").read_text())
        self.assertEqual(summary["implementation"], "gidd_core.model")
        with np.load(target / "probabilities.npz") as arrays:
            return {k: arrays[k] for k in arrays.files}

    def test_same_checkpoint_separate_and_joint(self):
        opts = ["--demo", "--eval-batch-size", "10", "--noise-ratio", "0.15"]
        reference = self.launch("fit", *opts, "--epochs", "1", "--diffusion-steps", "4")
        self.assertNotIn("inscd", sys.modules)
        opts += ["--checkpoint", str(self.root / "fit/checkpoint.pt")]
        both = self.launch("both", *opts, "--ablation", "both")
        np.testing.assert_array_equal(reference["student_specific_after"], both["student_specific_after"])
        for mode, alt in (("guidance", "shared_after"), ("representation", "before")):
            single = self.launch(mode, *opts, "--ablation", mode)
            self.assertEqual(set(single), {"student_specific_after", alt})
            for key in single:
                np.testing.assert_array_equal(single[key], both[key])
        with self.assertRaisesRegex(ValueError, "Training graph mismatch"):
            self.launch("bad", *opts, "--noise-ratio", "0")

    @torch.no_grad()
    def test_cohort_mean_and_pre_denoising_readout(self):
        torch.manual_seed(2209)
        train, test, q, profiles = experiment.demo()
        data = type("Data", (), dict(student_num=8, exercise_num=12, knowledge_num=6, q_matrix=q))
        m = core.build_gidd(data, llm_stu_emb=profiles, diffusion_steps=5)
        m.set_response(*train.T)
        # Ragged query counts and unequal batch sizes distinguish the
        # student mean from both the row mean and a mean of batch means.
        pairs = test[:-5, :2]
        observed = []

        def capture(module, args):
            if len(observed) == 0 or args[1] == m.diffusion_steps - 1:
                observed.append(args[2].clone())

        handle = m.denoiser.register_forward_pre_hook(capture)
        try:
            results = predict(m, pairs, "both", batch_size=12, seed=678)
        finally:
            handle.remove()
        self.assertEqual(len(observed), 6)
        mean = torch.cat(observed[:3], 0).mean(0)
        for g in observed[3:]:
            torch.testing.assert_close(g, mean.expand_as(g), atol=1e-6, rtol=1e-6)
        student, exercise = map(torch.as_tensor, pairs.T)
        zs, ze = m._behavioral()
        x0, _ = m._gsae(torch.cat([zs, m.semantic()], dim=-1))
        direct = m._diagnose(x0[student], ze[exercise], exercise)
        np.testing.assert_allclose(results["before"], direct.numpy(), atol=1e-6)
        self.assertGreater(np.max(abs(results["student_specific_after"] - results["before"])), 1e-6)
        self.assertGreater(np.max(abs(results["student_specific_after"] - results["shared_after"])), 1e-6)
        self.assertEqual(len(m.denoiser._forward_pre_hooks), 0)

    def test_inputs_and_held_out_labels(self):
        train, test, q, profiles = experiment.demo()
        np.savetxt(self.root / "train.csv", train, delimiter=",")
        np.save(self.root / "q.npy", q)
        np.save(self.root / "profiles.npy", profiles)
        opts = ["--train", str(self.root / "train.csv"), "--test", str(self.root / "test.npy"),
                "--profiles", str(self.root / "profiles.npy"), "--q", str(self.root / "q.npy"),
                "--ablation", "both"]
        np.save(self.root / "test.npy", test)
        original = self.launch("run", *opts, "--epoch", "1", "--diffusion-steps", "4")
        test[:, 2] = 1 - test[:, 2]
        np.save(self.root / "test.npy", test)
        flipped = self.launch("reload", *opts, "--checkpoint", str(self.root / "run/checkpoint.pt"))
        for k in original:
            np.testing.assert_array_equal(original[k], flipped[k])

    def test_noise_is_stratified_and_fixed(self):
        train, _, _, _ = experiment.demo()
        copy = train.copy()
        idx = experiment.inject_noise(copy, .15, 7)
        np.testing.assert_array_equal(idx, np.flatnonzero(copy[:, 2] != train[:, 2]))
        np.testing.assert_array_equal(idx, experiment.inject_noise(train.copy(), .15, 7))
        for label in (0, 1):
            self.assertEqual(int((train[idx, 2] == label).sum()), int(.15 * (train[:, 2] == label).sum()))


if __name__ == "__main__":
    unittest.main()
