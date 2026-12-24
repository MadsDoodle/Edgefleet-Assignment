import unittest

from cricket_cv.detect.observations import Observation
from cricket_cv.detect.shot_roles import assign_shot_roles
from cricket_cv.evaluation.tracking import count_end_flips


def scene(reverse=False):
    if reverse:
        players = [(1, (40, 170, 65, 260), 'batter'), (2, (70, 35, 90, 95), 'batter'),
                   (3, (60, 20, 80, 83), 'umpire'), (4, (40, 180, 65, 280), 'wicketkeeper')]
    else:
        players = [(1, (40, 35, 65, 95), 'batter'), (2, (70, 170, 90, 260), 'batter'),
                   (3, (60, 185, 80, 285), 'umpire'), (4, (40, 20, 65, 83), 'wicketkeeper')]
    return [[Observation(t, box, label, .95) for t, box, label in players] for _ in range(30)]


class ShotRoleTests(unittest.TestCase):
    def test_both_camera_directions(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                frames = scene(reverse)
                assign_shot_roles(frames, [], 25.)
                self.assertTrue(all(f[0].role == 'striker' for f in frames))
                self.assertTrue(all(f[1].role == 'non_striker' for f in frames))

    def test_flip_counter_resets_on_cuts(self):
        rows = [[(1, 'striker')], [(1, 'non_striker')], [(1, 'striker')]]
        self.assertEqual(count_end_flips(rows, []), 2)
        self.assertEqual(count_end_flips(rows, [1]), 1)

    def test_empty_shot(self):
        frames = [[], []]
        assign_shot_roles(frames, [], 25.)
        self.assertEqual(frames, [[], []])


if __name__ == '__main__':
    unittest.main()
