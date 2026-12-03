"""Analytic and saved-model checks for Sobol' sensitivity analysis."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from utilities.sensitivity import sobol_indices, sliced_sobol_indices


class TestSensitivity(unittest.TestCase):
    def test_analytic_interactions(self):
        # 5 + 2 phi1(y1) + 3 phi1(y2) + 4 phi1(y1)phi1(y2)
        idx = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        result = sobol_indices([5., 2., 3., 4.], idx)
        self.assertEqual(result['mean'], 5.)
        self.assertEqual(result['variance'], 29.)
        np.testing.assert_allclose(result['first_order'], [4/29, 9/29])
        np.testing.assert_allclose(result['total_order'], [20/29, 25/29])

    def test_slice_aggregates_before_squaring(self):
        # u = phi1(y1) + phi1(y1)phi1(y2) + 2 phi1(y3).
        # Fix y2=t: reduced y1 coefficient is 1+sqrt(3)*t.
        idx = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
        values = np.array([-1., 0., 1.])
        result = sliced_sobol_indices([1., 1., 2.], idx, 1, values)
        energy = (1 + np.sqrt(3)*values)**2
        np.testing.assert_allclose(result['variance'], energy+4)
        np.testing.assert_allclose(result['total_order'][:, 0], energy/(energy+4))
        np.testing.assert_allclose(result['total_order'][:, 1], 4/(energy+4))
        np.testing.assert_array_equal(result['remaining_dimensions'], [0, 2])
        # Check the reduced expansion's moments against exact Gaussian quadrature.
        from utilities import design_matrix
        points, weights = np.polynomial.legendre.leggauss(4)
        a, b = np.meshgrid(points, points)
        w = np.outer(weights, weights).ravel()/4
        for i, t in enumerate(values):
            y = np.column_stack([a.ravel(), np.full(a.size, t), b.ravel()])
            outputs = design_matrix(y, idx) @ np.array([1., 1., 2.])
            mean = w @ outputs
            self.assertAlmostEqual(mean, result['mean'][i])
            self.assertAlmostEqual(w @ (outputs-mean)**2, result['variance'][i])

    def test_constant_and_zero_variance_slice(self):
        constant = sobol_indices([7.], [[0, 0]])
        self.assertEqual(constant['variance'], 0.)
        self.assertTrue(np.isnan(constant['total_order']).all())
        sliced = sliced_sobol_indices([1.], [[1, 1]], 0, [0., 1.])
        self.assertEqual(sliced['variance'][0], 0.)
        self.assertTrue(np.isnan(sliced['total_order'][0]).all())
        self.assertAlmostEqual(sliced['total_order'][1, 0], 1.)
        with self.assertRaises(ValueError):
            sobol_indices([1., 2.], [[1, 0], [1, 0]])

    def test_saved_model_outputs(self):
        from sensitivity_analysis import analyze_model
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'example.npz'
            np.savez(path, coefficients=[1., 2., 3.], indices=[[0, 0], [1, 0], [0, 1]],
                     basis='orthonormal_legendre_uniform_minus1_1')
            analyze_model(path, root / 'plots', slice_dim=1, slice_points=5)
            for name in ('global_sobol.csv', 'global_sobol.png', 'sliced_y1.csv', 'sliced_y1.png'):
                self.assertTrue((root / 'plots/example' / name).is_file())
