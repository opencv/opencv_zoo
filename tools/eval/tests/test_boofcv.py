import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from datasets.boofcv import BoofCV


class TestBoofCV(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.square = np.array([[10, 10], [30, 10], [30, 30], [10, 30]], dtype=float)
        self.add_image("nominal", "image001", [self.square])
        self.dataset = BoofCV(self.root)

    def add_image(self, category, name, corners):
        directory = self.root / category
        directory.mkdir(exist_ok=True)
        image = directory / (name + ".png")
        self.assertTrue(cv.imwrite(str(image), np.zeros((80, 80), dtype=np.uint8)))
        annotation = "# list of hand selected 2D points\nSETS\n"
        for quadrangle in corners:
            annotation += " ".join(map(str, quadrangle.ravel())) + "\n"
        image.with_suffix(".txt").write_text(annotation, encoding="utf-8")

    def test_load_label(self):
        self.assertEqual(len(self.dataset.val_label), 1)
        category, _, gold = self.dataset.val_label[0]
        self.assertEqual(category, "nominal")
        np.testing.assert_array_equal(gold, self.square[None])

    def test_reorders_corners(self):
        gold = self.square[None]
        for order in (self.square, self.square[::-1]):
            for shift in range(4):
                corners = [np.roll(order, shift, axis=0)]
                self.assertEqual(self.dataset._evaluate_image(gold, ["x"], corners), (1, 1))

    def test_strict_threshold(self):
        gold = self.square[None]
        # Four x coordinate differences of 10 yield an L2 error of 20.
        at_threshold = self.square + [10, 0]
        self.assertEqual(self.dataset._evaluate_image(gold, ["x"], [at_threshold]), (0, 0))
        just_inside = self.square + [9.9, 0]
        self.assertEqual(self.dataset._evaluate_image(gold, ["x"], [just_inside]), (1, 1))

    def test_empty_decoded_payload(self):
        self.assertEqual(self.dataset._evaluate_image(
            self.square[None], [""], [self.square]), (1, 0))

    def test_missing_prediction(self):
        for corners in (None, []):
            self.assertEqual(self.dataset._evaluate_image(self.square[None], [], corners), (0, 0))

    def test_duplicate_predictions_and_false_positive(self):
        gold = np.array([self.square, self.square + 100])
        predictions = [self.square, self.square, self.square + 200]
        self.assertEqual(self.dataset._evaluate_image(gold, ["a", "a", "b"], predictions), (1, 1))

    def test_multiple_codes_and_nearest_ground_truth(self):
        gold = np.array([self.square, self.square + 3])
        self.assertEqual(self.dataset._evaluate_image(gold, ["a"], [self.square]), (2, 1))
        self.assertEqual(self.dataset._evaluate_image(gold, ["a", "b"], gold), (2, 2))

    def test_missing_or_malformed_annotation(self):
        label = self.root / "nominal" / "image001.txt"
        label.write_text("1 2 3", encoding="utf-8")
        with self.assertRaises(ValueError):
            BoofCV(self.root)
        label.unlink()
        with self.assertRaises(FileNotFoundError):
            BoofCV(self.root)

    def test_empty_dataset(self):
        with self.assertRaises(ValueError):
            BoofCV(self.root / "nominal")

    def test_category_aggregation(self):
        self.add_image("blurred", "image002", [self.square, self.square + 100])
        dataset = BoofCV(self.root)
        square = self.square

        class Model:
            name = "Stub"
            def infer(self, image):
                return ("example",), [square]

        dataset.eval(Model())
        result = dataset.get_result()
        self.assertEqual(result["categories"]["blurred"], dict(total=2, detected=1, decoded=1))
        self.assertEqual(result["categories"]["nominal"], dict(total=1, detected=1, decoded=1))
        self.assertEqual(result["overall"], dict(total=3, detected=2, decoded=2))


if __name__ == "__main__":
    unittest.main()
