import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from star_ovcd import cli
from star_ovcd.data import PACKAGE_ROOT, manifest
from star_ovcd.threshold import regularized_spec


class IntegrityTests(unittest.TestCase):
    def test_paper_full_cohort_thresholds(self):
        fixtures = json.loads(
            Path(__file__).with_name("histogram_fixtures.json").read_text()
        )
        for name, v in fixtures.items():
            with self.subTest(query=name):
                actual = regularized_spec(np.array(v["histogram"], np.int64), 10.0)[
                    "low_u8"
                ]
                self.assertEqual(actual, v["cutoff"])

    def test_incomplete_predictions_rejected_before_labels(self):
        spec = manifest("levir")
        spec["records"] = spec["records"][:1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cli.save_json(
                out / "protocol.json",
                dict(
                    dataset="levir",
                    ids=[spec["records"][0]["id"]],
                    split_sha256=cli.digest(PACKAGE_ROOT / "splits/levir.json"),
                ),
            )
            cli.save_json(
                out / "prediction_freeze.json",
                dict(protocol_sha256=cli.digest(out / "protocol.json"), predictions={}),
            )
            args = SimpleNamespace(dataset="levir", output=tmp, data_root=tmp)
            with patch.object(cli, "manifest", return_value=spec), patch.object(
                cli, "truth", side_effect=AssertionError("Labels must not be read")
            ):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    cli.evaluate(args)


if __name__ == "__main__":
    unittest.main()
