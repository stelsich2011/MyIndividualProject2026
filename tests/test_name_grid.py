import unittest
from unittest.mock import patch

import numpy as np

from oge_checker.grid import personal_grid_crops


class NameGridTests(unittest.TestCase):
    def test_rectification_preserves_ink_and_source_image(self):
        image = np.full((2800, 2000, 3), 255, np.uint8)
        for y in (800, 872, 943):
            image[y:y+15, 400:415] = 0
        original = image.copy()
        left = [(760,822), (832,894), (903,965)]
        right = [(750,812), (822,884), (893,955)]
        with patch('oge_checker.grid.grid_rows', side_effect=[left, right]):
            result = personal_grid_crops(image)
        self.assertEqual(set(result), {'surname','first_name','patronymic'})
        for item in result.values():
            self.assertGreater(np.count_nonzero(item['image'] < 128), 0)
            self.assertEqual(len(item['quadrilateral']), 4)
        self.assertTrue(np.array_equal(image, original))

    def test_missing_grid_and_inconsistent_slopes_use_original_crops(self):
        image = np.full((2800, 2000, 3), 255, np.uint8)
        self.assertEqual(personal_grid_crops(image[:300, :500]), {})
        with patch('oge_checker.grid.grid_rows', side_effect=[[(760,822)]*3, []]):
            self.assertEqual(personal_grid_crops(image), {})
        with patch('oge_checker.grid.grid_rows', side_effect=[[(760,822)]*3, [(700,762)]*3]):
            self.assertEqual(personal_grid_crops(image), {})


if __name__ == '__main__':
    unittest.main()
