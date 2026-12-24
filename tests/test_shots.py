import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV not installed')
class CutTests(unittest.TestCase):
    def test_hard_cut(self):
        from cricket_cv.detect.shots import CameraCuts

        cuts = CameraCuts()
        for _ in range(8):
            self.assertFalse(cuts.update(np.full((72, 128, 3), (0, 255, 0), np.uint8)))
        self.assertTrue(cuts.update(np.full((72, 128, 3), (0, 0, 255), np.uint8)))
