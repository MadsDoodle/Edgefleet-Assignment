"""Validate comparison alignment and rejection of mismatched ground truth."""
import csv
import random
import tempfile
import unittest
from pathlib import Path

from scripts.compare_variants import CLASSES, VARIANTS, compare


class ComparisonTests(unittest.TestCase):
    def test_reordered_predictions_and_label_mismatch(self):
        # Synthetic rows check the comparison contract, not model performance.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / 'outputs/metrics/activity'
            rows = []
            for label, n in zip(CLASSES, (103, 13, 45, 27)):
                for i in range(n):
                    row = {'clip_id': f'{label}_{i}', 'label': label}
                    row.update({'p_' + c: float(c == label) for c in CLASSES})
                    rows.append(row)

            def write(relative, data):
                path = base / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(data)

            for i, relative in enumerate(VARIANTS.values()):
                records = list(rows)
                random.Random(i).shuffle(records)
                write(relative, records)
            results = compare(root)
            self.assertEqual(len(results), 4)
            self.assertTrue(all(r['correct'] == 188 for r in results))

            corrupted = [dict(r) for r in rows]
            corrupted[0]['label'] = 'wide'
            write(VARIANTS['scene_only'], corrupted)
            with self.assertRaisesRegex(ValueError, 'ground truth differs'):
                compare(root)
