import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.combine_refpath_knowledge import merge_split


class CombineKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.raw = [dict(image_id='7.jpg', bbox_id=i, image='refpath_image/7.jpg',
                         bbox=[2, 3, 12, 23], width=32, height=32,
                         expression=[f'Original query {i}.']) for i in [1, 2]]
        self.extracted = copy.deepcopy(self.raw)
        for i, row in enumerate(self.extracted):
            row['expression'] = [f'Knowledge {i + 1}/{j}.' for j in [1, 2, 3]]

    def test_matches_annotation_ids_not_order_or_box_alone(self):
        rows, provenance = merge_split(self.raw, self.extracted[::-1], 'train')
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], ('refpath_image/7.jpg', 'UNKNOWN.pth', [2, 3, 10, 20],
                                  'Original query 1.', [],
                                  ['Knowledge 1/1.', 'Knowledge 1/2.', 'Knowledge 1/3.']))
        self.assertEqual(rows[1][3], 'Original query 2.')
        self.assertEqual(rows[1][5][0], 'Knowledge 2/1.')
        self.assertEqual(provenance[0]['bbox_id'], 1)

    def test_rejects_missing_extra_or_duplicate_extracted_annotations(self):
        extra = copy.deepcopy(self.extracted[0])
        extra['bbox_id'] = 99
        for rows in [self.extracted[:1], self.extracted + [extra],
                     self.extracted + [self.extracted[0]]]:
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                merge_split(self.raw, rows, 'train')

    def test_rejects_coordinate_or_dimensions_mismatch(self):
        for key, value in [('bbox', [1, 3, 12, 23]), ('width', 64), ('height', 64)]:
            extracted = copy.deepcopy(self.extracted)
            extracted[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                merge_split(self.raw, extracted, 'train')

    def test_rejects_missing_or_empty_descriptions(self):
        for descriptions in [['one'], ['one', 'two', '']]:
            extracted = copy.deepcopy(self.extracted)
            extracted[0]['expression'] = descriptions
            with self.subTest(descriptions=descriptions), self.assertRaises(ValueError):
                merge_split(self.raw, extracted, 'train')

    def test_cli_refuses_existing_output_without_changing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'existing'
            output.mkdir()
            sentinel = output / 'sentinel'
            sentinel.write_text('keep this')
            script = Path(__file__).resolve().parents[1] / 'tools/combine_refpath_knowledge.py'
            result = subprocess.run([sys.executable, '-B', str(script),
                                     '--output-root', str(output)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Output already exists', result.stderr)
            self.assertEqual(sentinel.read_text(), 'keep this')
            self.assertEqual(list(output.iterdir()), [sentinel])


if __name__ == '__main__':
    unittest.main()
