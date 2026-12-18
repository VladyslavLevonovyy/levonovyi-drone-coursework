import unittest

from uav_coursework.core.smoothing import smooth_path


class SmoothingTests(unittest.TestCase):
    def test_removes_collinear_cells(self):
        path = ((0, 0), (1, 1), (2, 2), (3, 3))
        self.assertEqual(smooth_path(path), ((0, 0), (3, 3)))

    def test_preserves_turns(self):
        path = ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2))
        result = smooth_path(path)
        self.assertEqual(result[0], (0, 0))
        self.assertEqual(result[-1], (2, 2))
        self.assertIn((2, 0), result)

    def test_short_paths(self):
        self.assertEqual(smooth_path(()), ())
        self.assertEqual(smooth_path(((1, 1),)), ((1, 1),))
        self.assertEqual(smooth_path(((1, 1), (2, 2))), ((1, 1), (2, 2)))

    def test_rejects_non_adjacent_cells(self):
        path = ((0, 0), (2, 2), (3, 3))
        with self.assertRaises(ValueError):
            smooth_path(path)


if __name__ == "__main__":
    unittest.main()
