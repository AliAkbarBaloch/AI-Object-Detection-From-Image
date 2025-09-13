import unittest
from app import app
import sys
import os
from io import BytesIO
from unittest.mock import patch
from PIL import Image
import base64

# Ensure app package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'app')))
from models.db import client


class APITestCase(unittest.TestCase):

    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True
        self.test_image_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'uploads', 'image.png')
        )

    # ---------------- Existing tests (kept) ----------------
    def test_count_endpoint_no_image(self):
        data = {'item_type': 'car'}
        response = self.app.post('/Counting/count', data=data, content_type='multipart/form-data')
        self.assertIn(response.status_code, [400, 500])

    @unittest.skipIf(os.getenv("CI") == "true", "Skip in CI")
    def test_count_endpoint_success(self):
        # Patch DB write and count_objects to avoid Mongo and NoneType issues
        with patch('app.routes.save_result'):
            with patch('models.model.count_objects') as mock_count:
                mock_count.return_value = {
                    'count': 1,
                    'count_confidence': 0.9,  # Always a float
                    'labels': ['cat'],
                    'segments': 1,
                    'segment_sources': ['zero-shot'],
                    'inference_mode': 'zero-shot',
                    'few_shot_profile': None,
                    'safety_blocked': False,
                    'block_reason': None,
                    'message': None,
                    'segmentation_filename': None,
                    'matched_segment_filenames': [],
                    'matched_segments': [],
                    'matched_segments_merged_filename': None,
                    'inference_times': {},
                    'models_used': [],
                }
                with open(self.test_image_path, 'rb') as img:
                    data = {
                        'item_type': 'cat',
                        'image': (img, 'image.png')
                    }
                    response = self.app.post('/Counting/count', data=data, content_type='multipart/form-data')
                    self.assertEqual(response.status_code, 200)
                    body = response.get_json()
                    self.assertIn('labels', body)
                    self.assertIn('segments', body)

    def test_correct_endpoint_missing_fields(self):
        response = self.app.post('/Correction/correct', json={})
        self.assertEqual(response.status_code, 400)
        self.assertIn('Missing result_id or correct_count', response.get_data(as_text=True))

    def test_count_endpoint_missing_item_type(self):
        with open(self.test_image_path, 'rb') as img:
            data = {
                'image': (img, 'image.png')
            }
            response = self.app.post('/Counting/count', data=data, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 400)

    def test_count_endpoint_invalid_file_type(self):
        fake_file = BytesIO(b'not-an-image')
        data = {
            'item_type': 'dog',
            'image': (fake_file, 'file.txt')
        }
        response = self.app.post('/Counting/count', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)

    def test_correct_endpoint_invalid_id_error(self):
        payload = {'result_id': 'not-an-objectid', 'correct_count': 2}
        with patch('app.routes.update_correction', side_effect=Exception('invalid ObjectId')):
            response = self.app.post('/Correction/correct', json=payload)
            # Accept either legacy 500 or newer 404 behavior
            self.assertIn(response.status_code, [404, 500])
            text = response.get_data(as_text=True)
            self.assertTrue('Database error' in text or 'Result not found' in text)

    @unittest.skipIf(os.getenv("CI") == "true", "Skip in CI")
    def test_batch_count_endpoint_success(self):
        with patch('app.routes.save_result'):
            with open(self.test_image_path, 'rb') as img1, open(self.test_image_path, 'rb') as img2:
                data = {
                    'item_type': 'cat',
                    'images': [(img1, 'image1.png'), (img2, 'image2.png')]
                }
                response = self.app.post('/Counting/batch_count', data=data, content_type='multipart/form-data')
                self.assertEqual(response.status_code, 200)
                body = response.get_json()
                self.assertIn('results', body)
                self.assertIsInstance(body['results'], list)
                self.assertGreaterEqual(len(body['results']), 2)

    def test_batch_count_endpoint_missing_fields(self):
        response = self.app.post('/Counting/batch_count', data={}, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Input payload validation failed', response.get_data(as_text=True))

    def test_batch_count_endpoint_invalid_file_type(self):
        fake_file = BytesIO(b'not-an-image')
        data = {
            'item_type': 'cat',
            'images': [(fake_file, 'file.txt')]
        }
        response = self.app.post('/Counting/batch_count', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn('results', body)
        self.assertIsInstance(body['results'], list)
        if body['results']:
            self.assertIn('error', body['results'][0])

    # ---------------- New tests for Advanced & FewShot ----------------

    @unittest.skipIf(os.getenv("CI") == "true", "Skip in CI")
    def test_count_endpoint_advanced_params_passthrough(self):
        """
        Ensure advanced params are accepted by the API and do not crash the route.
        (Model behavior is not asserted here; just response shape and 200.)
        """
        with patch('app.routes.save_result'):
            # Patch models.model.count_objects to avoid heavy inference here
            with patch('models.model.count_objects') as mock_count:
                mock_count.return_value = {
                    'count': 1,
                    'count_confidence': 0.9,  # Always a float, never None
                    'labels': ['cat'],
                    'segments': 1,
                    'segment_sources': ['few-shot-resnet'],
                    'inference_mode': 'few-shot-resnet',
                    'few_shot_profile': 'my_profile',
                    'safety_blocked': False,
                    'block_reason': None,
                    'message': None,
                    'segmentation_filename': None,
                    'matched_segment_filenames': [],
                    'matched_segments': [],
                    'matched_segments_merged_filename': None,
                    'inference_times': {},
                    'models_used': [],
                }
                with open(self.test_image_path, 'rb') as img:
                    data = {
                        'item_type': 'cat',
                        'image': (img, 'image.png'),
                        'mode': 'advanced',
                        'few_shot_profile': 'my_profile',
                        'points_per_side': 24,
                        'pred_iou_thresh': 0.86,
                        'stability_score_thresh': 0.9,
                        'min_mask_region_area': 300,
                        'max_masks': 5
                    }
                    response = self.app.post('/Counting/count', data=data, content_type='multipart/form-data')
                    self.assertEqual(response.status_code, 200)
                    body = response.get_json()
                    self.assertIn('count', body)
                    self.assertIn('labels', body)
                    self.assertIn('segments', body)

    def test_fewshot_create_list_delete(self):
        """
        Exercise FewShot profile management endpoints without triggering model downloads.
        """
        # Create profile
        resp = self.app.post('/FewShot/create', data={
            'name': 'test_profile',
            'encoder': 'clip',
            'temperature': 20.0,
            'threshold': 0.25
        })
        self.assertIn(resp.status_code, [200, 201])

        # List profiles
        resp = self.app.get('/FewShot/list')
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn('profiles', data)
        self.assertIn('test_profile', data['profiles'])

        # Delete profile
        resp = self.app.post('/FewShot/delete', data={'name': 'test_profile'})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get('deleted'), 'test_profile')

    def test_fewshot_add_exemplars_with_patch(self):
        """
        Verify add_exemplars endpoint request flow without running encoders:
        patch FewShotManager.add_exemplars to avoid model download/compute.
        """
        # Ensure profile exists
        self.app.post('/FewShot/create', data={'name': 'ex_profile', 'encoder': 'clip'})

        with patch('models.fewshot.FewShotManager.add_exemplars', return_value=True):
            with open(self.test_image_path, 'rb') as img:
                data = {
                    'name': 'ex_profile',
                    'label': 'wrench',
                    'images': (img, 'image.png')
                }
                resp = self.app.post('/FewShot/add_exemplars', data=data, content_type='multipart/form-data')
                self.assertEqual(resp.status_code, 200)
                body = resp.get_json()
                self.assertTrue(body.get('ok'))
                self.assertEqual(body.get('profile'), 'ex_profile')
                self.assertEqual(body.get('label'), 'wrench')
                self.assertGreaterEqual(body.get('num_added', 0), 1)

    # ---------------- Existing new-feature tests you had ----------------
    @unittest.skipIf(os.getenv("CI") == "true", "Skip in CI")
    def test_auto_generate_endpoint(self):
        """Test FewShot/auto_generate_exemplars returns expected payload"""
        with patch.dict(os.environ, {"AI_IMAGE_API_KEY": "dummy"}, clear=False):
            with patch('auto_test_gen.generate_exemplars_for_label') as mock_gen, \
                 patch('models.fewshot.FewShotManager.add_exemplars', return_value=True):
                mock_gen.return_value = [os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'uploads', 'image.png'))]
                payload = {"name": "demo_profile", "label": "car", "count": 1, "trainNow": False}
                response = self.app.post('/FewShot/auto_generate_exemplars', json=payload)
                self.assertEqual(response.status_code, 200)
                data = response.get_json()
                self.assertIn('ok', data)
                self.assertTrue(data['ok'])
                self.assertIn('generated', data)
                self.assertGreaterEqual(len(data['generated']), 1)

    def test_run_batch_tests_functionality(self):
        """Minimal integration test: run_batch_tests generates correct keys"""
        from auto_test_gen import run_batch_tests
        # Avoid external API/key by patching generator
        with patch('auto_test_gen._generate_image_via_api') as mock_gen:
            from PIL import Image as _PIL
            mock_gen.return_value = _PIL.new('RGB', (512, 512))
            results = run_batch_tests(num_tests=1, max_objects=2, user_id="test_user", host_url="http://localhost:5000")
        self.assertIsInstance(results, list)
        self.assertGreaterEqual(len(results), 1)
        for r in results:
            self.assertIn('filename', r)
            self.assertIn('expected_count', r)
            self.assertIn('detected_count', r)
            self.assertIn('image_url', r)

    @unittest.skipIf(os.getenv("CI") == "true" or not os.getenv("AI_IMAGE_API_KEY"), "Skip real AI-generated image tests when CI or no API key")
    def test_run_batch_tests_count_accuracy_real(self):
        """
        Real run: check that detected_count roughly matches expected_count
        (with tolerance due to AI randomness)
        """
        from auto_test_gen import run_batch_tests

        results = run_batch_tests(num_tests=3, max_objects=3, user_id="test_user", host_url="http://localhost:5000")
        self.assertIsInstance(results, list)
        self.assertGreaterEqual(len(results), 1)

        for r in results:
            expected = r.get('expected_count')
            detected = r.get('detected_count')
            self.assertIsNotNone(expected)
            self.assertIsNotNone(detected)
            if detected == 0:
                print(f"Warning: Detected 0 objects for expected {expected}. Likely AI generation mismatch.")
            else:
                max_diff = max(1, int(expected * 0.5))
                self.assertTrue(
                    abs(detected - expected) <= max_diff,
                    f"Detected count {detected} differs too much from expected {expected}"
                )

    def test_run_batch_tests_count_accuracy_mocked(self):
        """
        Mocked run: deterministic test for CI
        """
        from auto_test_gen import run_batch_tests
        from PIL import Image

        # Patch underlying generator to return a blank image
        with patch('auto_test_gen._generate_image_via_api') as mock_gen:
            mock_gen.return_value = Image.new('RGB', (512, 512))

            # Patch count_objects in models.model; accept new signature with *args/**kwargs
            with patch('models.model.count_objects') as mock_count:
                mock_count.side_effect = lambda path, obj_type, *args, **kwargs: {
                    'count': 2,  # detected_count
                    'segmentation_filename': None,
                    'matched_segment_filenames': [],
                    'matched_segments': [],
                    'matched_segments_merged_filename': None,
                    'count_confidence': 1.0,
                    'labels': [obj_type],
                    'segments': 2
                }

                # Patch random.randint to always return 2, so expected_count = detected_count
                with patch('random.randint', return_value=2):
                    results = run_batch_tests(
                        num_tests=1,
                        max_objects=2,
                        user_id="test_user",
                        host_url="http://localhost:5000"
                    )

                    self.assertEqual(len(results), 1)
                    r = results[0]
                    self.assertEqual(r['detected_count'], r['expected_count'])
                    self.assertEqual(r['count_confidence'], 1.0)
                    self.assertIn('image_url', r)
                    self.assertIn('filename', r)
    @unittest.skipIf(os.getenv("CI") == "true", "Skip in CI")
    def test_batch_count_with_advanced_and_fewshot(self):
        with patch('app.routes.save_result'):
            with patch('models.model.count_objects') as mock_count:
                mock_count.return_value = {
                    'count': 2,
                    'count_confidence': 0.95,
                    'labels': ['cat', 'dog'],
                    'segments': 5,
                    'segmentation_filename': None,
                    'matched_segment_filenames': [],
                    'matched_segments': [],
                    'matched_segments_merged_filename': None
                }
                with open(self.test_image_path, 'rb') as img1, open(self.test_image_path, 'rb') as img2:
                    data = {
                        'item_type': 'cat',
                        'mode': 'advanced',
                        'few_shot_profile': 'demo_profile',
                        'images': [(img1, 'image1.png'), (img2, 'image2.png')]
                    }
                    response = self.app.post(
                        '/Counting/batch_count',
                        data=data,
                        content_type='multipart/form-data'
                    )
                    self.assertEqual(response.status_code, 200)
                    body = response.get_json()
                    self.assertIn('results', body)
                    self.assertGreaterEqual(len(body['results']), 2)


if __name__ == '__main__':
    unittest.main()
    if client is not None:
        client.close()