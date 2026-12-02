import unittest

import numpy as np

from backend.recognition import SignClassifier, hand_features
from training.train import randomized_group_split


class RecordedSequenceTests(unittest.TestCase):
    def make_classifier(self, frame_labels):
        classifier = SignClassifier.__new__(SignClassifier)
        classifier.labels = ["A", "B", "C"]

        class FakeModel:
            classes_ = np.array(["A", "B", "C"])

            def predict_proba(self, features):
                probabilities = []
                for label in frame_labels:
                    row = np.full(3, 0.05, dtype=np.float32)
                    if label is None:
                        row[:] = (0.3, 0.25, 0.2)
                    else:
                        row[list(self.classes_).index(label)] = 0.9
                    probabilities.append(row)
                return np.asarray(probabilities, dtype=np.float32)

        classifier.model = FakeModel()
        return classifier

    @staticmethod
    def frames(count):
        return [{"hands": [{"landmarks": []}]} for _ in range(count)]

    @staticmethod
    def framed_sequence(count, paused_at=()):
        landmarks = [[0.0, 0.0, 0.0] for _ in range(21)]
        return [
            {"hands": []}
            if index in paused_at
            else {"hands": [{"handedness": "Right", "landmarks": landmarks}]}
            for index in range(count)
        ]

    def test_keeps_repeated_letter_when_hand_pause_separates_it(self):
        classifier = self.make_classifier([
            "A", "A", "A", "A", "A", "A", "B", "B", "B",
        ])
        result = classifier.identify_sequence(self.framed_sequence(11, paused_at={3, 4}))
        self.assertEqual(result["sequence"], ["A", "A", "B"])

    def test_fills_single_frame_miss_but_discards_one_frame_noise(self):
        classifier = self.make_classifier([
            "A", "A", "A", "A", "C", "C", "B", "B",
        ])
        result = classifier.identify_sequence(self.framed_sequence(9, paused_at={2}))
        self.assertEqual(result["sequence"], ["A"])

    def test_returns_empty_sequence_without_hands(self):
        classifier = self.make_classifier([])
        result = classifier.identify_sequence([{"hands": []}, {"hands": []}])
        self.assertEqual(result["sequence"], [])
        self.assertEqual(result["frames_used"], 0)

    def test_aspect_correction_matches_pixel_space(self):
        """MediaPipe's per-axis normalisation must be undone before features.

        The dataset decoder measured dots in 640x480 pixels. Feeding the same
        hand as MediaPipe-normalised landmarks WITH the frame's aspect ratio has
        to land on the identical feature vector; without it the hand is squashed.
        """
        pixels_xy = np.array(
            [
                [320, 470],
                [300, 430], [290, 400], [283, 380], [278, 365],
                [315, 420], [315, 380], [315, 355], [315, 340],
                [340, 425], [342, 380], [344, 352], [345, 336],
                [365, 432], [370, 392], [374, 366], [377, 352],
                [388, 442], [398, 410], [404, 388], [409, 374],
            ],
            dtype=np.float32,
        )
        pixels = np.hstack([pixels_xy, np.zeros((21, 1), dtype=np.float32)])
        normalized = pixels / np.array([640.0, 480.0, 1.0], dtype=np.float32)

        from_pixels = hand_features(pixels.tolist(), aspect=1.0)
        from_mediapipe = hand_features(normalized.tolist(), aspect=640.0 / 480.0)
        self.assertLess(float(np.max(np.abs(from_pixels - from_mediapipe))), 1e-4)

        uncorrected = hand_features(normalized.tolist(), aspect=1.0)
        self.assertGreater(float(np.max(np.abs(from_pixels - uncorrected))), 0.05)

    def test_randomized_holdout_is_reproducible_and_keeps_groups_intact(self):
        labels = ["A", "A", "A", "A", "B", "B", "B", "B"]
        groups = ["A0", "A0", "A1", "A1", "B0", "B0", "B1", "B1"]
        train, test = randomized_group_split(
            np.array(labels, dtype=object),
            np.array(groups, dtype=object),
            0.5,
            seed=17,
        )
        train_again, test_again = randomized_group_split(
            np.array(labels, dtype=object),
            np.array(groups, dtype=object),
            0.5,
            seed=17,
        )
        self.assertTrue(np.array_equal(train, train_again))
        self.assertTrue(np.array_equal(test, test_again))
        self.assertTrue(set(groups[i] for i in train).isdisjoint(groups[i] for i in test))
        self.assertEqual(set(labels[i] for i in train), {"A", "B"})
        self.assertEqual(set(labels[i] for i in test), {"A", "B"})


if __name__ == "__main__":
    unittest.main()
