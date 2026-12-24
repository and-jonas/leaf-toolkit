import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from leaf.inference import Predictor
from leaf.model_registry import get_model_urls_for_config
from leaf.models import DirectFocusSegmentation


class FocusScores(torch.nn.Module):
    def forward(self, image):
        red = image[:, :1]
        return torch.cat((-red, red), dim=1)


class InvalidFocusScores(torch.nn.Module):
    def forward(self, image):
        return image[:, :1]


class FocusMethodsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model_path = self.root / 'focus.torchscript'
        torch.jit.trace(FocusScores(), torch.zeros(1, 3, 2, 2)).save(str(self.model_path))

    def test_direct_predictor_writes_binary_mask_at_image_resolution(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[:, 2:, 2] = 255  # OpenCV writes BGR
        image_path = self.root / 'image.png'
        self.assertTrue(cv2.imwrite(str(image_path), image))
        predictor = Predictor(
            config_name='canopy_landscape',
            module_params={'symptoms_det': False, 'symptoms_seg': False, 'organs': False, 'focus': True},
            focus_params={
                'method': 'direct', 'model_name': str(self.model_path),
                'patch_sz': [4, 4], 'input_scaling': 0.5, 'use_gpu': False,
            },
        )
        with patch('leaf.models.psutil.cpu_count', return_value=1):
            predictor.predict(str(image_path), str(self.root / 'export'))
        mask = cv2.imread(str(self.root / 'export/focus/pred/image.png'), cv2.IMREAD_UNCHANGED)
        expected = np.zeros((4, 4), dtype=np.uint8)
        expected[:, 2:] = 1
        np.testing.assert_array_equal(mask, expected)

    def test_depth_is_default_and_invalid_method_is_rejected(self):
        predictor = Predictor(
            config_name='canopy_landscape',
            module_params={'symptoms_det': False, 'symptoms_seg': False, 'organs': False, 'focus': True},
        )
        predictor.focus_params.pop('method')
        with patch('leaf.inference.FocusSegmentation') as depth:
            predictor.predict(str(self.root / 'missing'), str(self.root / 'export'))
        depth.assert_called_once()
        self.assertNotIn('method', depth.call_args.kwargs)

        predictor.focus_params['method'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'Unknown focus method'):
            predictor.predict(str(self.root / 'missing'), str(self.root / 'export'))

    def test_invalid_direct_model_and_output_are_rejected(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Direct focus TorchScript model not found'):
            DirectFocusSegmentation(model_name=str(self.root / 'missing.torchscript'))

        torch.jit.trace(InvalidFocusScores(), torch.zeros(1, 3, 2, 2)).save(str(self.model_path))
        with patch('leaf.models.psutil.cpu_count', return_value=1):
            model = DirectFocusSegmentation(model_name=str(self.model_path), patch_sz=4, input_scaling=0.5)
        with self.assertRaisesRegex(ValueError, r'\[1, 2, height, width\]'):
            model.infer_image(model.rgb_image2input(np.zeros((4, 4, 3), dtype=np.uint8)))

    def test_direct_model_is_not_downloaded(self):
        config = {
            'module_params': {'focus': True},
            'focus_params': {'method': 'direct', 'model_name': str(self.model_path)},
        }
        with patch('leaf.model_registry.get_config', return_value=config):
            self.assertEqual(get_model_urls_for_config(), {})
            config['focus_params']['model_name'] = str(self.root / 'missing.torchscript')
            with self.assertRaises(FileNotFoundError):
                get_model_urls_for_config()


if __name__ == '__main__':
    unittest.main()
