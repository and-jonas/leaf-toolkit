import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from leaf.inference import Predictor


class PredictorSamplingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / 'images'
        self.images.mkdir()
        for index in range(9):
            (self.images / f'image_{index:02}.png').touch()

    def _processed_images(self, sample_step=1):
        predictor = Predictor(
            config_name='canopy_landscape',
            module_params={
                'symptoms_det': True,
                'symptoms_seg': False,
                'organs': False,
                'focus': False,
            },
        )
        with (
            patch('leaf.inference.SymptomsDetection') as model_class,
            patch('leaf.inference.cv2.imread', return_value=np.zeros((1, 1, 3), dtype=np.uint8)),
            patch('leaf.inference.cv2.cvtColor', side_effect=lambda image, _: image),
        ):
            model = model_class.return_value
            model.should_process_image.return_value = True
            predictor.predict(
                images_src=str(self.images),
                export_dst=str(self.root / 'export'),
                sample_step=sample_step,
            )

        return [call.args[1].name for call in model.predict_from_array.call_args_list]

    def test_sample_step_matches_visualizer_stride(self):
        self.assertEqual(self._processed_images(sample_step=2), [
            'image_04.png', 'image_06.png', 'image_08.png',
        ])

    def test_default_sample_step_processes_every_image(self):
        self.assertEqual(self._processed_images(), [
            f'image_{index:02}.png' for index in range(9)
        ])


if __name__ == '__main__':
    unittest.main()
