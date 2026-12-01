""" Unit tests for the adaptive minimax risk classifiers """

import unittest

import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Import the dataset
from MRCpy import AMRC
from MRCpy.datasets import load_iris, load_usenet2
from MRCpy.phi import BasePhi


def _load(loader):
    X, y = loader(with_info=False)
    X = MinMaxScaler().fit_transform(X)
    if loader is load_iris:
        # iris is sorted by class
        perm = np.random.RandomState(0).permutation(len(y))
        X, y = X[perm], y[perm]
    return X, y


class TestAMRC(unittest.TestCase):

    def setUp(self):
        # Get the sample data for testing.
        self.X, self.y = _load(load_usenet2)

    def AMRC_training_check(self, phi, loss):

        # Simple functional check.
        r = np.unique(self.y).shape[0]
        n = self.X.shape[0]

        n = 200
        Y_pred = np.zeros(n - 1)

        clf = AMRC(n_classes=r, phi=phi, loss=loss)

        print('Number of classes: ', r)
        mistakes = 0
        for i in range(n - 1):
            clf.fit(self.X[i, :], self.y[i])
            Y_pred[i] = clf.predict(self.X[i + 1, :])

            upper = clf.get_upper_bound()
            upper_accumulated = clf.get_upper_bound_accumulated()

            if Y_pred[i] != self.y[i + 1]:
                mistakes += 1

            accumulated_mistakes = mistakes / (i + 1)

            self.assertTrue(hasattr(clf, 'is_fitted_'))
            self.assertTrue(clf.is_fitted_)
            self.assertTrue(0 <= upper <= 1)

            # Predict the probabilities for each class for the given instances.
            self.assertTrue(accumulated_mistakes <= upper_accumulated)

    # Without using cvxpy
    # Training test for AMRC.
    def test_AMRC(self):
        self.AMRC_training_check(phi='linear', loss='0-1')
        self.AMRC_training_check(phi='fourier', loss='0-1')

    def _stream(self, loader, phi, unidimensional, n=20):
        X, y = _load(loader)
        K = len(np.unique(y))
        kwargs = {'n_components': 10} if phi == 'fourier' else {}
        clf = AMRC(n_classes=K, phi=phi, unidimensional=unidimensional,
                   random_state=0, N=10, max_iters=100, **kwargs)
        for i in range(n):
            clf.fit(X[i, :], y[i])
        return clf, X[n, :]

    def test_compact_matches_full_mapping(self):
        # The compact rows and probabilities agree with the ones computed
        # from the one-hot feature mapping Phi(x, y).
        for loader in [load_usenet2, load_iris]:
            clf, x = self._stream(loader, 'linear', False)
            K = clf.n_classes
            # Linear one-hot mapping, without intercept as in clf
            phi = BasePhi(n_classes=K, fit_intercept=False, one_hot=True)
            phi.fit(x.reshape((1, -1)))
            Psi = clf.params_['Psi']
            F_full = np.zeros((len(clf.params_['F_inst']), len(clf.mu)))
            for r, (i, mask) in enumerate(zip(clf.params_['F_inst'],
                                              clf.params_['F_mask'])):
                M = phi.eval_xy(np.tile(Psi[[i]], (K, 1)), np.arange(K))
                F_full[r] = M[mask].sum(axis=0) / mask.sum()
            h = -1 / clf.params_['F_mask'].sum(axis=1)
            np.testing.assert_allclose(clf._varphi_rows(clf.mu),
                                       (F_full @ clf.mu)[:, 0] + h)

            M = phi.eval_xy(np.tile(x, (K, 1)), np.arange(K))
            c = np.maximum((M @ clf.mu)[:, 0] - clf.varphi, 0)
            proba = c / c.sum() if c.sum() > 0 else np.full(K, 1 / K)
            np.testing.assert_allclose(clf.predict_proba(x), proba)

    def test_one_hot_ignored(self):
        # AMRC does not use the one-hot mapping: one_hot has no effect.
        X, y = _load(load_usenet2)
        clfs = [AMRC(n_classes=2, one_hot=one_hot, N=10, max_iters=50)
                for one_hot in [True, False]]
        for clf in clfs:
            for i in range(10):
                clf.fit(X[i, :], y[i])
        np.testing.assert_array_equal(clfs[0].mu, clfs[1].mu)
        self.assertEqual(clfs[0].mu.shape, (2 * X.shape[1], 1))
        self.assertEqual(clfs[0].get_upper_bound(),
                         clfs[1].get_upper_bound())

    def test_upper_bound_at_mu(self):
        # The upper bound and varphi correspond to the returned mu.
        for loader in [load_usenet2, load_iris]:
            for unidimensional in [False, True]:
                clf, _ = self._stream(loader, 'linear', unidimensional)
                mu = clf.mu
                varphi = np.max(clf._varphi_rows(mu))
                R_Ut = 1 - (clf.tau_.T @ mu)[0, 0] + varphi + \
                    np.sum(clf.lambda_ * np.abs(mu))
                self.assertAlmostEqual(clf.varphi, varphi)
                self.assertAlmostEqual(clf.get_upper_bound(), R_Ut)

    def test_tracking_observes_only_label_block(self):
        # With a sample of label 0, only the block of label 0 is observed:
        # the noise variance R of the other blocks is not updated.
        X, y = _load(load_iris)
        i = np.where(y == 0)[0][0]
        clf = AMRC(n_classes=3, N=10, max_iters=10)
        clf.fit(X[i, :], 0)
        R = clf.params_['R'].reshape(3, -1)
        self.assertTrue(np.all(R[0] != 0.001))
        np.testing.assert_array_equal(R[1:], 0.001)

    def test_rows_pruned(self):
        # The local approximation of varphi keeps at most N rows plus the
        # rows that attained the maximum in the last iterations.
        clf, _ = self._stream(load_iris, 'linear', False, n=30)
        self.assertLessEqual(len(clf.params_['F_inst']), 2 * clf.N)
        self.assertEqual(clf.params_['F_mask'].shape,
                         (len(clf.params_['F_inst']), 3))
        self.assertEqual(clf.params_['Psi'].shape[0],
                         len(np.unique(clf.params_['F_inst'])))

    def test_reference_values(self):
        # Upper bounds and probabilities on fixed streams.
        expected = {
            # (dataset, phi, unidimensional): (upper bound, accumulated
            # upper bound, probabilities of the next instance)
            ('usenet2', 'linear', False): (0.50456294, 1.02943546,
                                           [0.49901946, 0.50098054]),
            ('usenet2', 'linear', True): (0.50000000, 1.04733283,
                                          [0.50000000, 0.50000000]),
            ('usenet2', 'fourier', False): (0.50193463, 1.02737345,
                                            [0.49948143, 0.50051857]),
            ('usenet2', 'fourier', True): (0.50000000, 1.04733283,
                                           [0.50000000, 0.50000000]),
            ('iris', 'linear', False): (0.66759033, 1.17427470,
                                        [0.33279334, 0.33390152,
                                         0.33330515]),
            ('iris', 'linear', True): (0.53596665, 1.16548173,
                                       [0.15720486, 0.67274924,
                                        0.17004590]),
            ('iris', 'fourier', False): (0.66921659, 1.17780322,
                                         [0.33326023, 0.33401405,
                                          0.33272572]),
            ('iris', 'fourier', True): (0.65985692, 1.20973147,
                                        [0.41824000, 0.42647200,
                                         0.15528800]),
        }
        for (name, phi, unidimensional), (ub, acc, proba) in \
                expected.items():
            loader = {'usenet2': load_usenet2, 'iris': load_iris}[name]
            clf, x = self._stream(loader, phi, unidimensional)
            self.assertAlmostEqual(clf.get_upper_bound(), ub, places=6)
            self.assertAlmostEqual(clf.get_upper_bound_accumulated(), acc,
                                   places=6)
            np.testing.assert_allclose(clf.predict_proba(x), proba,
                                       atol=1e-6)
