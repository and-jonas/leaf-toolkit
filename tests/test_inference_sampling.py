import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from leaf.inference import Predictor
from leaf.visualization import Visualizer


class PredictorSamplingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / 'images'
        self.images.mkdir()
        for index in range(9):
            (self.images / f'image_{index:02}.png').touch()

    def _processed_images(self, sample_step=1, sample_random=False):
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
                sample_random=sample_random,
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

    def test_random_sample_selects_one_from_each_batch_including_remainder(self):
        for index in range(9, 32):
            (self.images / f'image_{index:02}.png').touch()
        with patch('leaf.inference.random.choice', side_effect=lambda batch: batch[-1]) as choose:
            self.assertEqual(self._processed_images(sample_step=15, sample_random=True), [
                'image_14.png', 'image_29.png', 'image_31.png',
            ])
        self.assertEqual([len(call.args[0]) for call in choose.call_args_list], [15, 15, 2])

    def test_random_sample_rejects_invalid_batch_size(self):
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            self._processed_images(sample_step=0, sample_random=True)

    def test_random_prediction_outputs_map_to_original_images(self):
        for index in range(9, 30):
            (self.images / f'image_{index:02}.png').touch()
        predictor = Predictor(
            config_name='canopy_landscape',
            module_params={
                'symptoms_det': True,
                'symptoms_seg': False,
                'organs': False,
                'focus': False,
            },
        )
        output = self.root / 'export' / 'symptoms_det' / 'pred'
        output.mkdir(parents=True)
        with (
            patch('leaf.inference.random.choice', side_effect=lambda batch: batch[-1]),
            patch('leaf.inference.SymptomsDetection') as model_class,
            patch('leaf.inference.cv2.imread', return_value=np.zeros((1, 1, 3), dtype=np.uint8)),
            patch('leaf.inference.cv2.cvtColor', side_effect=lambda image, _: image),
        ):
            model = model_class.return_value
            model.should_process_image.return_value = True
            model.predict_from_array.side_effect = lambda image, file, **kwargs: (output / file.name).touch()
            predictor.predict(str(self.images), str(self.root / 'export'), sample_step=15, sample_random=True)

        visualizer = Visualizer(
            src_root=self.root / 'export', rgb_root=self.images,
            vis_all=False, vis_symptoms=False, vis_organs=False, vis_focus=False,
            vis_symptoms_det=True, vis_symptoms_seg=False, match_predictions=True,
        )
        self.assertEqual(
            [entry['rgb'].name for entry in visualizer.map_data()],
            ['image_14.png', 'image_29.png'],
        )


if __name__ == '__main__':
    unittest.main()
