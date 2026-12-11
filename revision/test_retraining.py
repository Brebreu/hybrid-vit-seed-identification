import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

import run_retraining as runner


class LocalProbe(nn.Linear):
    def cuda(self):
        return self


class RetrainingTests(unittest.TestCase):
    def test_split_holds_out_a_whole_date(self):
        manifest = runner.read_json(runner.MANIFEST)
        classes, split = runner.split_images(manifest)
        self.assertEqual(len(classes), 10)
        self.assertEqual([len(rows) for rows in split.values()], [620, 155, 208])
        june2 = {row["id"] for row in manifest["images"] if row["capture_datetime_exif"].startswith("2021:06:02")}
        self.assertEqual({row["id"] for row in split["heldout_date"]}, june2)
        for species in classes:
            train = [row["capture_datetime_exif"] for row in split["training"] if row["species"] == species]
            validation = [row["capture_datetime_exif"] for row in split["internal_validation"] if row["species"] == species]
            self.assertLessEqual(max(train), min(validation))

    def test_overlap_in_heldout_data_is_rejected(self):
        manifest = copy.deepcopy(runner.read_json(runner.MANIFEST))
        train = next(row for row in manifest["images"] if row["role"] == "training")
        heldout = next(row for row in manifest["images"] if row["role"] == "selection_validation")
        heldout["sha256"] = train["sha256"]
        with self.assertRaisesRegex(ValueError, "Overlap"):
            runner.split_images(manifest)

    def test_resume_continues_after_last_committed_epoch(self):
        config = {"id": "probe", "family": "probe", "label": "Probe", "initialization": {"path": None}}
        expected = [(0.5, 0.9), (0.7, 0.8), (0.7, 0.9), (0.6, 1.0)]

        def train_probe(model, _, optimizer):
            optimizer.zero_grad()
            model(torch.ones(2, 1)).square().mean().backward()
            optimizer.step()
            return 1.0, 0.5

        def scores(data):
            return [({"macro": {"f1": f1}, "loss": loss, "accuracy": f1}, []) for f1, loss in data]

        with TemporaryDirectory(prefix="between-date-resume-") as tmp:
            folder = Path(tmp)
            with patch.dict(runner.SETTINGS, max_epochs=4, patience=3), \
                    patch.object(runner, "data_loader"), \
                    patch.object(runner, "build_model", side_effect=lambda *_: LocalProbe(1, 2)):
                with patch.object(runner, "training_epoch", side_effect=[(1.0, 0.5), RuntimeError("interrupted")]), \
                        patch.object(runner, "score", side_effect=scores(expected[:1])):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        runner.fit_condition(config, folder, None, None, ["A", "B"])
                with patch.object(runner, "training_epoch", side_effect=train_probe) as trainer, \
                        patch.object(runner, "score", side_effect=scores(expected[1:])):
                    history = runner.fit_condition(config, folder, None, None, ["A", "B"])
                    self.assertEqual(trainer.call_count, 3)
                    self.assertEqual([row["epoch"] for row in history], [1, 2, 3, 4])
                best = torch.load(folder / "best_model.pth", weights_only=True)
                self.assertEqual(best["epoch"], 2)
                with patch.object(runner, "training_epoch") as trainer:
                    self.assertEqual(runner.fit_condition(config, folder, None, None, ["A", "B"]), history)
                    trainer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
