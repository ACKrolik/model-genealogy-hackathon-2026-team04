"""Meaningful offline checks for calibration, moments, folds and cached inputs."""

import copy
import hashlib
import math
import unittest

from make_prior_submission import ROOT, fit_predict, load_data, read_json, validate_submission
from score_local import evaluate, metrics


class PriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.architectures, cls.keys = load_data()

    def test_cache_integrity_and_complete_coverage(self):
        provenance = read_json(ROOT / "data/provenance.json")
        for name, metadata in provenance["files"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), metadata["sha256"])
        self.assertEqual(len(self.keys), 9)
        self.assertEqual(len(self.manifest["students"]), 43)
        for filename, amounts in [("submission_prior.json", False), ("submission_architecture.json", False),
                                  ("submission_amounts_experimental.json", True)]:
            output = read_json(ROOT / filename)
            validate_submission(output, self.manifest, amounts=amounts)
            self.assertEqual(sum(len(cells) for row in output.values() for cells in row.values()), 1548)

    def test_known_posterior_means_and_unconditional_moments(self):
        output = fit_predict(self.manifest, self.architectures, self.keys)
        sid = next(iter(output))
        self.assertAlmostEqual(output[sid]["agentic"]["large"], 0.55)
        self.assertAlmostEqual(output[sid]["math"]["large"], 0.45)
        self.assertAlmostEqual(output[sid]["IF"]["nemotron"], 0.05)
        moments = fit_predict(self.manifest, self.architectures, self.keys, amounts=True)
        cell = moments[sid]["IF"]["maverick"]
        self.assertAlmostEqual(cell["mean"], 200/9)
        self.assertAlmostEqual(cell["variance"], 20000/9-(200/9)**2)

    def test_architecture_shrinkage_and_unseen_fallback(self):
        global_prior = fit_predict(self.manifest, self.architectures, self.keys)
        conditioned = fit_predict(self.manifest, self.architectures, self.keys, method="architecture")
        for sid, family in self.architectures.items():
            if family == "gpt-oss-20b":
                self.assertAlmostEqual(conditioned[sid]["IF"]["ergo"], (2+4*0.25)/6)
            if family in ("Apertus 1.5 8B", "unknown (weights-only)"):
                self.assertEqual(conditioned[sid], global_prior[sid])

    def test_held_out_labels_cannot_affect_the_fold(self):
        sid = "henryac/fc7a68f0c333419bad1899a077b74179"
        training = {s: k for s,k in self.keys.items() if s != sid}
        prediction = fit_predict(self.manifest, self.architectures, training, [sid])
        # Large/reasoning occurs once among the other eight, not twice among nine.
        self.assertAlmostEqual(prediction[sid]["reasoning"]["large"], 1.5/9)
        foreign = copy.deepcopy(training)
        private = next(s for s,v in self.manifest["students"].items() if v["split"] == "private")
        foreign[private] = self.keys[sid]
        with self.assertRaises(ValueError):
            fit_predict(self.manifest, self.architectures, foreign)

    def test_metric_anchors_and_recipe_group_isolation(self):
        sid, key = next(iter(self.keys.items()))
        perfect = {c: {t: float(y) for t,y in row.items()} for c,row in key["ground_truth"].items()}
        self.assertEqual(metrics(perfect, key, self.manifest, sid)["brier"], 0.0)
        constant = {c: {t: 0.5 for t in row} for c,row in key["ground_truth"].items()}
        actual = metrics(constant, key, self.manifest, sid)
        self.assertEqual(actual["brier"], 0.25)
        self.assertAlmostEqual(actual["log_loss_nats_clipped_1e-15"], math.log(2))
        grouped = evaluate(self.manifest, self.architectures, self.keys, group_duplicates=True)
        sid = "henryac/397bf05a05d141c2a3460640ebe2f226"
        training = {s:k for s,k in self.keys.items() if k != self.keys[sid]}
        self.assertEqual(len(training), 7)
        self.assertTrue(all(k["ground_truth"]["IF"]["ergo"] == 0 for k in training.values()))
        manual = metrics(fit_predict(self.manifest, self.architectures, training, [sid])[sid], self.keys[sid], self.manifest, sid)
        self.assertEqual(manual, grouped["per_student"][sid])


if __name__ == "__main__":
    unittest.main()
