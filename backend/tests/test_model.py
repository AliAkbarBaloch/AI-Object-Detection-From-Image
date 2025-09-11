import unittest
import os
from models.model import count_objects
from models.db import client

# NOTE:
# These tests call the real model pipeline and can be heavy.
# They remain skipped on CI via the env flag, same as before.

@unittest.skipIf(os.getenv("CI") == "true", "Skip heavy model pipeline test in CI environment")
class ModelPipelineTestCase(unittest.TestCase):
    def setUp(self):
        # Use the sample image you already ship in uploads/
        self.test_image_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'uploads', 'image.png')
        )
        assert os.path.exists(self.test_image_path), f"Test image not found at {self.test_image_path}"

    def _assert_basic_result_shape(self, result: dict):
        self.assertIn('count', result)
        self.assertIn('labels', result)
        self.assertIn('segments', result)
        self.assertIsInstance(result['count'], int)
        self.assertIsInstance(result['labels'], list)
        self.assertIsInstance(result['segments'], int)

    def test_count_objects_basic(self):
        result = count_objects(self.test_image_path, 'car')
        self._assert_basic_result_shape(result)

    def test_count_objects_advanced_params(self):
        """Runs with Advanced SAM knobs to ensure the new signature works end-to-end."""
        sam_params = {
            'points_per_side': 16,
            'pred_iou_thresh': 0.7,
            'stability_score_thresh': 0.85,
            'min_mask_region_area': 300,
            'max_masks': 5,
        }
        result = count_objects(
            self.test_image_path,
            'car',
            mode='advanced',
            sam_params=sam_params
        )
        self._assert_basic_result_shape(result)

    def test_count_objects_with_fewshot_profile_fallback(self):
        """
        Use a non-existent few_shot_profile to confirm the pipeline gracefully
        falls back to the zero-shot/base classifier path.
        """
        result = count_objects(
            self.test_image_path,
            'car',
            mode='advanced',
            sam_params={'max_masks': 5},
            few_shot_profile='this_profile_does_not_exist'
        )
        self._assert_basic_result_shape(result)


if __name__ == '__main__':
    unittest.main()
    if client is not None:
        client.close()
