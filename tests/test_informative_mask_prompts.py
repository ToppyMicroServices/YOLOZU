import unittest
from unittest.mock import Mock, patch

import numpy as np

from yolozu.informative_mask_prompts import PointLabel, refine_mask, sam2_segmenter, select_points


class InformativeMaskPromptsTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((100, 120, 3), dtype=np.uint8)
        self.image[30:65, 30:48] = (200, 120, 30)
        self.image[35:70, 70:90] = (20, 180, 200)
        self.box = (15, 15, 105, 85)

    def test_deterministic_bounded_full_image_coordinates(self):
        for fusion in ("mult", "msm"):
            with self.subTest(fusion=fusion):
                first = select_points(self.image, self.box, fusion=fusion)
                self.assertEqual(first, select_points(self.image, self.box, fusion=fusion))
                self.assertLessEqual(len(first), 5)
                self.assertEqual(len(set(first)), len(first))
                for x, y in first:
                    self.assertTrue(15 < x < 104 and 15 < y < 84)
        # Multiplicative mode must actually select a point on this fixture.
        self.assertTrue(select_points(self.image, self.box))

    def test_flat_tiny_and_bad_boxes(self):
        flat = np.zeros_like(self.image)
        self.assertEqual(select_points(flat, self.box), ())
        self.assertEqual(select_points(self.image, (0, 0, 2, 2)), ())
        for box in ((-1, 0, 5, 5), (0, 0, 121, 5), (5, 0, 5, 10)):
            with self.assertRaises(ValueError):
                select_points(self.image, box)
        with self.assertRaises(ValueError):
            select_points(self.image, self.box, budget=33)

    def test_no_candidates_does_not_call_models(self):
        verifier, segmenter = Mock(), Mock()
        result = refine_mask(np.zeros_like(self.image), self.box, "part",
                             verifier=verifier, segmenter=segmenter)
        self.assertEqual(result.reason, "no_candidates")
        self.assertIsNone(result.mask)
        verifier.assert_not_called()
        segmenter.assert_not_called()

    @patch("yolozu.informative_mask_prompts.select_points",
           return_value=((40, 40), (80, 40), (50, 50)))
    def test_verified_positive_negative_and_low_confidence(self, _):
        verifier = Mock(return_value=[PointLabel(2, 1, .5), PointLabel(1, 0, .9),
                                      PointLabel(0, 1, .7)])
        mask = np.zeros(self.image.shape[:2], dtype=bool)
        mask[30:65, 30:48] = True
        segmenter = Mock(return_value=mask)
        result = refine_mask(self.image, self.box, "first part",
                             verifier=verifier, segmenter=segmenter)
        self.assertEqual(result.status, "generated")
        self.assertEqual(result.retained, ((40, 40), (80, 40)))
        self.assertEqual(result.labels, (1, 0))
        self.assertEqual(verifier.call_count, 1)
        self.assertEqual(segmenter.call_count, 1)
        self.assertEqual(segmenter.call_args.args[2:], (result.retained, result.labels))
        np.testing.assert_array_equal(result.mask, mask)
        self.assertIsNot(result.mask, mask)

    @patch("yolozu.informative_mask_prompts.select_points", return_value=((40, 40),))
    def test_abstain_not_false_negative(self, _):
        segmenter = Mock()
        for label in (PointLabel(0, 1, .69), PointLabel(0, 0, .99)):
            result = refine_mask(self.image, self.box, "part",
                                 verifier=Mock(return_value=[label]), segmenter=segmenter)
            self.assertEqual(result.reason, "no_verified_positive")
            self.assertIsNone(result.mask)
        segmenter.assert_not_called()

    @patch("yolozu.informative_mask_prompts.select_points", return_value=((40, 40),))
    def test_malformed_verifier_and_masks(self, _):
        segmenter = Mock()
        for items in ([], [PointLabel(1, 1, .9)], [PointLabel(0, 1, float("nan"))],
                      [PointLabel(0, 1, .9), PointLabel(0, 0, .9)]):
            with self.assertRaises(ValueError):
                refine_mask(self.image, self.box, "part",
                            verifier=Mock(return_value=items), segmenter=segmenter)
        segmenter.assert_not_called()
        verifier = Mock(return_value=[PointLabel(0, 1, .9)])
        with self.assertRaises(ValueError):
            refine_mask(self.image, self.box, "part", verifier=verifier,
                        segmenter=Mock(return_value=np.ones((3, 3), dtype=bool)))
        result = refine_mask(self.image, self.box, "part", verifier=verifier,
                             segmenter=Mock(return_value=np.zeros(self.image.shape[:2], dtype=bool)))
        self.assertEqual(result.reason, "inconsistent_mask")
        self.assertIsNone(result.mask)

    def test_sam2_adapter_box_only_and_points(self):
        predictor = Mock()
        mask = np.zeros(self.image.shape[:2], dtype=bool)
        predictor.predict.return_value = (mask[None], None, None)
        run = sam2_segmenter(predictor)
        np.testing.assert_array_equal(run(self.image, self.box, (), ()), mask)
        self.assertIsNone(predictor.predict.call_args.kwargs["point_coords"])
        run(self.image, self.box, ((40, 40), (80, 40)), (1, 0))
        kwargs = predictor.predict.call_args.kwargs
        np.testing.assert_array_equal(kwargs["point_coords"], [[40, 40], [80, 40]])
        np.testing.assert_array_equal(kwargs["point_labels"], [1, 0])
        self.assertFalse(kwargs["multimask_output"])


if __name__ == "__main__":
    unittest.main()
