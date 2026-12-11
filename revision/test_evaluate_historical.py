import json
from pathlib import Path
import unittest

from evaluate_historical import classification_metrics, validation_inputs


class HistoricalEvaluationTests(unittest.TestCase):
    def test_class_mapping_preserves_historical_indices(self):
        manifest_path = Path(__file__).with_name("historical_manifest.json")
        classes, rows = validation_inputs(json.loads(manifest_path.read_text(encoding="utf-8")))
        self.assertEqual(len(rows), 208)
        self.assertEqual(classes[1], "Eggplant")
        self.assertEqual(classes[2], "Beetroot")
        self.assertEqual(
            {row["historical_index_candidate"] for row in rows if row["species"] == "Beetroot"},
            {2},
        )

    def test_metrics_share_the_same_confusion_matrix(self):
        predictions = [
            {"id": "a", "true_index": 0, "predicted_index": 0},
            {"id": "b", "true_index": 0, "predicted_index": 1},
            {"id": "c", "true_index": 1, "predicted_index": 1},
        ]
        result = classification_metrics(predictions, ["A", "B"], {"A": 2, "B": 1})
        self.assertEqual(result["confusion_counts_true_by_predicted"], [[1, 1], [0, 1]])
        self.assertEqual(result["confusion_normalized_by_true_class"], [[0.5, 0.5], [0.0, 1.0]])
        self.assertEqual(result["accuracy"], result["weighted"]["recall"])
        self.assertAlmostEqual(result["weighted"]["precision"], 5 / 6)
        self.assertAlmostEqual(result["weighted"]["f1"], 2 / 3)

    def test_duplicate_image_is_rejected(self):
        prediction = {"id": "a", "true_index": 0, "predicted_index": 0}
        with self.assertRaisesRegex(ValueError, "more than one prediction"):
            classification_metrics([prediction, prediction], ["A"], {"A": 2})


if __name__ == "__main__":
    unittest.main()
