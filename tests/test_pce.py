"""Run with `python -m unittest discover -s tests -v` from project root."""
import math
import json
import unittest
import tempfile
from pathlib import Path
import numpy as np
from utilities import total_degree_indices, orthonormal_legendre, design_matrix, pce_moments, least_squares_fit


class TestPCE(unittest.TestCase):
    def test_ls_config_validation(self):
        from main import load_ls_sample_sizes
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / 'sizes.json'
            config_path.write_text(json.dumps({'sample_sizes': [5, 3]}))
            self.assertEqual(load_ls_sample_sizes(config_path, 8), [3, 5])
            for invalid in ([], [0], [-1], [True], [2.5], ['3'], [3, 3], [9], 3):
                with self.subTest(sample_sizes=invalid):
                    config_path.write_text(json.dumps({'sample_sizes': invalid}))
                    with self.assertRaises(ValueError):
                        load_ls_sample_sizes(config_path, 8)
            for invalid in ({'sizes': [3]}, [], {'sample_sizes': [3], 'typo': 1}):
                config_path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    load_ls_sample_sizes(config_path, 8)
            config_path.write_text('{')
            with self.assertRaises(ValueError):
                load_ls_sample_sizes(config_path, 8)

    def test_run_fits_configured_ls_sample_sizes(self):
        from unittest.mock import patch
        from main import run
        y = np.random.default_rng(2026).uniform(-1., 1., size=(8, 20))
        u = 2. + y[:, 0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / 'sizes.json'
            config_path.write_text(json.dumps({'sample_sizes': [3, 5]}))
            with patch('main.load_samples', return_value=(y, u)):
                rows = run(random_reps=0, output_dir=root / 'results', ls_config=config_path)
            self.assertEqual([row['n'] for row in rows], [3, 5])
            self.assertEqual({path.name for path in (root / 'results/models').glob('*.npz')},
                             {'pce_ls_first_N3.npz', 'pce_ls_first_N5.npz'})

    def test_basis_count(self):
        idx = total_degree_indices(20, 3)
        self.assertEqual(idx.shape, (1771, 20))
        self.assertTrue(np.all(idx.sum(axis=1) <= 3))
        self.assertTrue(np.all(idx[0] == 0))
        self.assertEqual(len({tuple(row) for row in idx}), math.comb(23, 3))

    def test_order_matches_matlab(self):
        # MATLAB nD_polynomial_array(3, 2) after its column reversal.
        expected = np.array([
            [0,0,0],
            [1,0,0], [0,1,0], [0,0,1],
            [2,0,0], [1,1,0], [0,2,0], [1,0,1], [0,1,1], [0,0,2]
        ])
        np.testing.assert_array_equal(total_degree_indices(3, 2), expected)

    def test_legendre_normalization(self):
        points = np.array([0, 1, -1])
        p = orthonormal_legendre(3, points)
        np.testing.assert_allclose(p[0], np.ones(3))
        np.testing.assert_allclose(p[1], np.sqrt(3) * points)
        np.testing.assert_allclose(p[2], np.sqrt(5) * (3*points**2-1)/2)

    def test_overdetermined_least_squares_recovers_coefficients(self):
        # Corresponds to Lecture 7 slide 66, Psi c ~= u with N > M.
        psi = np.array([[1.,0.], [1.,1.], [1.,-1.], [1.,2.]])
        truth = np.array([0.25, -1.5])
        c, rank = least_squares_fit(psi, psi @ truth)
        self.assertEqual(rank, 2)
        np.testing.assert_allclose(c, truth, rtol=0, atol=1e-12)

    def test_underdetermined_fit_is_minimum_norm_not_unique(self):
        # With N < M, rank=N and the minimum-norm solution is only one
        # of infinitely many coefficients that fit the same data.
        psi = np.array([[1., 1., 0.], [0., 1., 1.]])
        u = np.array([1., 2.])
        c, rank = least_squares_fit(psi, u)
        self.assertEqual(rank, 2)
        np.testing.assert_allclose(psi @ c, u, atol=1e-12)
        np.testing.assert_allclose(c, np.linalg.pinv(psi) @ u, atol=1e-12)
        null_vec = np.array([1., -1., 1.])
        np.testing.assert_allclose(psi @ (c + null_vec), u, atol=1e-12)
        self.assertLess(np.linalg.norm(c), np.linalg.norm(c + null_vec))

    def test_random_trial_envelope(self):
        # Pointwise ranges are minima/maxima, not mean-to-maximum bands.
        from main import random_trial_envelope
        rows = [
            dict(selection='random', replicate=2026, n=10, mean=1.0),
            dict(selection='random', replicate=2027, n=10, mean=3.0),
            dict(selection='random', replicate=2026, n=20, mean=4.0),
            dict(selection='random', replicate=2027, n=20, mean=6.0),
            dict(selection='first', replicate=-1, n=10, mean=200.0),
        ]
        avg, low, high, count = random_trial_envelope(rows, 'mean', [10, 20])
        self.assertEqual(count, 2)
        np.testing.assert_allclose(avg, [2.0, 5.0])
        np.testing.assert_allclose(low, [1.0, 4.0])
        np.testing.assert_allclose(high, [3.0, 6.0])

    def test_saved_first_n_model_predicts_after_reload(self):
        from main import one_curve
        y = np.array([[-1.], [0.], [1.], [0.5]])
        idx = total_degree_indices(1, 1)
        u = design_matrix(y, idx) @ np.array([2., 3.])
        u[-1] = 1000.  # This row must not enter the first-three fit.
        with tempfile.TemporaryDirectory() as directory:
            one_curve(y, u, idx, [3], 'ls', 'first', models_dir=directory)
            with np.load(Path(directory) / 'pce_ls_first_N3.npz',
                         allow_pickle=False) as model:
                predicted = design_matrix(y[:3], model['indices']) @ model['coefficients']
                np.testing.assert_allclose(predicted, u[:3], atol=1e-12)
                self.assertEqual(int(model['n']), 3)
                self.assertEqual(str(model['selection']), 'first')

    def test_evaluate_saved_models_uses_common_holdout(self):
        from scipy.io import savemat
        from evaluate_models import evaluate
        from main import one_curve
        y = np.linspace(-1., 1., 8).reshape(-1, 1)
        idx = total_degree_indices(1, 1)
        u = design_matrix(y, idx) @ np.array([2., 3.])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / 'data'
            data_dir.mkdir()
            savemat(data_dir / 'y_samples.mat', {'y_samples': y})
            savemat(data_dir / 'u_samples.mat', {'u_samples': u})
            one_curve(y, u, idx, [3, 5], 'ls', 'first', models_dir=root / 'models')
            rows = evaluate(root / 'models', data_dir, root / 'evaluation', batch_size=2)
            for row in rows:
                self.assertEqual(row['holdout_start_index'], 5)
                self.assertEqual(row['holdout_count'], 3)
                self.assertAlmostEqual(row['mean'], 2.)
                self.assertAlmostEqual(row['variance'], 9.)
                self.assertLess(row['rmse'], 1e-12)
                self.assertAlmostEqual(row['r2'], 1.)
            for name in ('evaluation.csv', 'ls_convergence.png', 'holdout_errors.png',
                         'pce_ls_first_N3_predictions.png', 'pce_ls_first_N5_predictions.png'):
                self.assertTrue((root / 'evaluation' / name).is_file())

    def test_part2_comparison_uses_same_first_n(self):
        from main import part2_comparison_table
        rows = [
            dict(method='ls', selection='first', n=5, mean=0.1, variance=1.),
            dict(method='ls', selection='first', n=10, mean=0.2, variance=2.),
            dict(method='ls', selection='random', n=5, mean=99., variance=99.),
            dict(method='cs', selection='first', n=5, mean=0.11, variance=1.1, solver='lasso'),
            dict(method='cs', selection='first', n=10, mean=0.21, variance=2.1, solver='lasso'),
        ]
        compared = part2_comparison_table(rows, m=20, ref_var=2.)
        self.assertEqual([r['N'] for r in compared], [5, 10])
        np.testing.assert_allclose([r['ls_mean'] for r in compared], [0.1, 0.2])
        np.testing.assert_allclose([r['cs_variance'] for r in compared], [1.1, 2.1])
        self.assertEqual(compared[0]['ls_variance_error_pct'], -50.)
        with self.assertRaises(ValueError):
            part2_comparison_table([r for r in rows if not (
                r['method']=='ls' and r['selection']=='first' and r['n']==5)], 20, 2.)

    def test_design_and_moments(self):
        y = np.array([[0.0, 0.5], [0.25, -0.25]])
        idx = total_degree_indices(2, 1)
        psi = design_matrix(y, idx)
        self.assertEqual(psi.shape, (2, 3))
        np.testing.assert_allclose(psi[:, 0], 1)
        np.testing.assert_allclose(psi[:, 1:], np.sqrt(3)*y)
        self.assertEqual(pce_moments(np.array([2.0, 3.0, 4.0])), (2.0, 25.0))


if __name__ == '__main__':
    unittest.main()
