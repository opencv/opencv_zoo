from pathlib import Path

import cv2 as cv
import numpy as np
from tqdm import tqdm


class BoofCV:
    """Evaluate QR detection and non-empty decoding on BoofCV's detection set."""

    def __init__(self, root, accuracy_threshold=20.0):
        self.root = Path(root)
        self.accuracy_threshold = float(accuracy_threshold)
        if not np.isfinite(self.accuracy_threshold) or self.accuracy_threshold <= 0:
            raise ValueError("accuracy_threshold must be finite and positive")
        self.val_label = self.load_label(self.root)
        self.result = None

    @property
    def name(self):
        return self.__class__.__name__

    @staticmethod
    def _read_corners(path):
        values = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line == "SETS":
                continue
            values.extend(float(value) for value in line.split())
        if len(values) % 8 or not np.isfinite(values).all():
            raise ValueError("Invalid QR corner annotation: {}".format(path))
        return np.asarray(values, dtype=np.float64).reshape(-1, 4, 2)

    def load_label(self, root):
        root = Path(root)
        if not root.is_dir():
            raise ValueError("BoofCV detection directory not found: {}".format(root))
        labels = []
        for category in sorted(root.iterdir()):
            if not category.is_dir():
                continue
            for image_path in sorted(category.iterdir()):
                if image_path.suffix.lower() not in (".jpg", ".png"):
                    continue
                label_path = image_path.with_suffix(".txt")
                labels.append((category.name, image_path, self._read_corners(label_path)))
        if not labels or not any(len(corners) for _, _, corners in labels):
            raise ValueError("No annotated QR codes found in {}".format(root))
        return labels

    @staticmethod
    def _corner_distances(gold, predicted):
        # Match the OpenCV QR benchmark's L2 distance over all eight
        # corner coordinates, allowing cyclic shifts and reversed winding.
        distances = np.full((len(gold), len(predicted)), np.inf)
        for order in (predicted, predicted[:, ::-1, :]):
            for shift in range(4):
                aligned = np.roll(order, shift, axis=1)
                delta = gold[:, None, :, :] - aligned[None, :, :, :]
                distances = np.minimum(distances, np.sqrt(np.sum(delta ** 2, axis=(2, 3))))
        return distances

    def _evaluate_image(self, gold, decoded, corners):
        if not len(gold) or corners is None or not len(corners):
            return 0, 0
        predicted = np.asarray(corners, dtype=np.float64).reshape(-1, 4, 2)
        if len(decoded) != len(predicted) or not np.isfinite(predicted).all():
            raise ValueError("Invalid QR prediction: expected one decoded string per quadrangle")

        distances = self._corner_distances(gold, predicted)

        # As in opencv_benchmarks, each ground-truth QR is detected if a
        # prediction falls strictly within the threshold. A non-empty decode
        # is attributed to its nearest ground truth. Count each labelled QR
        # at most once, even when more than one prediction decodes it.
        detected = np.count_nonzero(np.min(distances, axis=1) < self.accuracy_threshold)
        nearest = np.argmin(distances, axis=0)
        decoded_matches = {
            index for j, index in enumerate(nearest)
            if decoded[j] and distances[index, j] < self.accuracy_threshold
        }
        return int(detected), len(decoded_matches)

    def eval(self, model):
        counts = {}
        for category, image_path, gold in tqdm(
                self.val_label, desc="Evaluating {} with {}".format(model.name, self.name)):
            # The reference benchmark disables EXIF orientation so its
            # manually annotated corner coordinates match the image pixels.
            image = cv.imread(str(image_path), cv.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError("Unable to read image: {}".format(image_path))
            decoded, corners = model.infer(image)
            detected, decoded_count = self._evaluate_image(gold, decoded, corners)
            entry = counts.setdefault(category, dict(total=0, detected=0, decoded=0))
            entry["total"] += len(gold)
            entry["detected"] += detected
            entry["decoded"] += decoded_count

        total = {key: sum(entry[key] for entry in counts.values())
                 for key in ("total", "detected", "decoded")}
        self.result = dict(categories=counts, overall=total)

    def get_result(self):
        return self.result

    def print_result(self):
        if self.result is None:
            raise RuntimeError("Run eval() before printing the result")
        print("{:<20} {:>9} {:>10} {:>10} {:>12} {:>12}".format(
            "Category", "QR codes", "Detected", "Decoded", "Detection %", "Decoding %"))
        rows = list(self.result["categories"].items()) + [("Overall", self.result["overall"])]
        for category, counts in rows:
            total = counts["total"]
            detected_rate = 100 * counts["detected"] / max(1, total)
            decoded_rate = 100 * counts["decoded"] / max(1, total)
            print("{:<20} {:>9} {:>10} {:>10} {:>11.2f}% {:>11.2f}%".format(
                category, total, counts["detected"], counts["decoded"], detected_rate, decoded_rate))
