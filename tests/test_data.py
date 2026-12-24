import tempfile
import unittest
from pathlib import Path

from cricket_cv.data.manifest import grouped_folds
from cricket_cv.data.yolo import convert_labels


class DatasetTests(unittest.TestCase):
    def test_forced_group_and_fold_disjointness(self):
        labels = ['normal', 'wide', 'four', 'six']
        rows = [{'clip_id': f'c{i}', 'match_id': f'm{i // 2}', 'label': labels[i % 4],
                 'force_test': int(i == 0)} for i in range(20)]
        splits = grouped_folds(rows)
        group = splits.assign(match_id=[r['match_id'] for r in rows])
        self.assertTrue(group.groupby('match_id').fold.nunique().eq(1).all())
        self.assertEqual(splits.iloc[0].fold, 0)
        self.assertEqual(splits.iloc[1].fold, 0)
        self.assertEqual(grouped_folds(rows).to_dict(), splits.to_dict())

    def test_label_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            label = Path(temp) / 'labels.txt'
            label.write_text('0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n2 0.5 0.5 0.1 0.1')
            result = convert_labels(label, ['batsman', 'bowler', 'ball'],
                                    {'batsman': 'batter', 'bowler': 'other'},
                                    {'batter': 0, 'other': 3})
            self.assertEqual([c for c, _ in result], [0, 3])
            self.assertAlmostEqual(result[1][1][2], .4)
            self.assertEqual(convert_labels(Path(temp) / 'missing.txt', [], {}, {}), [])
