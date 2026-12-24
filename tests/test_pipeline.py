import json
import tempfile
import unittest
from pathlib import Path

from cricket_cv.pipeline.run import REQUIRED_OUTPUTS, cached_summary, input_videos


class PipelineTests(unittest.TestCase):
    def test_input_selection_and_output_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'input'
            folder.mkdir()
            (folder / 'a.mp4').touch()
            (folder / 'b.MOV').touch()
            (folder / 'other.txt').touch()
            self.assertEqual(len(input_videos(folder, root / 'output', None)), 2)
            self.assertEqual(len(input_videos(folder, root / 'output', 1)), 1)
            with self.assertRaises(ValueError):
                input_videos(folder, folder / 'output', None)

    def test_cache_marker_and_required_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sig = {'input_sha256': 'example'}
            for name in REQUIRED_OUTPUTS:
                (root / name).write_text('{}')
            (root / 'summary.json').write_text(json.dumps({'activity': 'normal'}))
            (root / 'completed.json').write_text(json.dumps(sig))
            self.assertEqual(cached_summary(root, sig)['activity'], 'normal')
            self.assertIsNone(cached_summary(root, {'input_sha256': 'changed'}))
            self.assertIsNone(cached_summary(root, sig, force=True))
            (root / 'frames.csv').unlink()
            self.assertIsNone(cached_summary(root, sig))
