"""Tests of the representations and covariance identities."""

import numpy as np
import pytest

from src import representations as r


@pytest.fixture(scope="module")
def models(synthetic_shocks: np.ndarray) -> r.FittedModels:
    return r.fit_models(synthetic_shocks[:300], max_iter=300)


def test_exposure_weight_emphasizes_target_directions() -> None:
    weight = r.exposure_weight()
    eigenvalues = np.linalg.eigvalsh(weight)
    assert eigenvalues.min() == pytest.approx(1.0)
    assert np.trace(weight) == pytest.approx(10 + 3.0)


def test_weighted_pca_minimizes_the_weighted_error(synthetic_shocks: np.ndarray) -> None:
    x = synthetic_shocks - synthetic_shocks.mean(axis=0)
    weight = r.exposure_weight()

    def loss(matrix: np.ndarray) -> float:
        error = x - x @ matrix
        return float(np.sum((error @ weight) * error))

    assert loss(r.projection_matrix(x, weight)) <= loss(r.projection_matrix(x, None))


def test_autoencoder_gradient_matches_finite_differences(synthetic_shocks: np.ndarray) -> None:
    x = synthetic_shocks[:40] / 10
    network = r.Autoencoder()
    params = network.initial_parameters(3)
    weight = r.exposure_weight()
    _, gradient = network.loss_and_gradient(params, x, weight)
    direction = np.random.default_rng(0).standard_normal(params.size)
    step = 1e-6
    numeric = (
        network.loss_and_gradient(params + step * direction, x, weight)[0]
        - network.loss_and_gradient(params - step * direction, x, weight)[0]
    ) / (2 * step)
    assert gradient @ direction == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("name", [r.PCA, r.WPCA, r.AE, r.RAE])
def test_full_recovery_under_training_orthogonality(models: r.FittedModels, name: str) -> None:
    covariances = r.candidate_covariances(models.train, models.reconstruct(models.train, name))
    full = r.sample_covariance(models.train)
    np.testing.assert_allclose(covariances["K"], 0.0, atol=1e-8)
    np.testing.assert_allclose(covariances["res"], full, atol=1e-8)


def test_refit_does_not_increase_training_loss(models: r.FittedModels) -> None:
    x = (models.train - models.center) / models.scale
    for name, fit in models.networks.items():
        weight = r.exposure_weight() if name == r.RAE else np.eye(10)
        errors = [fit.reconstruct(x, refit) - x for refit in (True, False)]
        losses = [np.sum((e @ weight) * e) for e in errors]
        assert losses[0] <= losses[1] + 1e-9
        norms = r.output_gradient_norms(fit.hidden(x), x, fit.reconstruct(x, True), weight)
        assert max(norms) < 1e-10


def test_reconstruction_does_not_depend_on_later_rows(models: r.FittedModels, synthetic_shocks: np.ndarray) -> None:
    alone = models.reconstruct(synthetic_shocks[300:310], r.AE)
    together = models.reconstruct(synthetic_shocks[300:400], r.AE)[:10]
    np.testing.assert_allclose(alone, together)


def test_shrinkage_is_between_sample_and_identity(synthetic_shocks: np.ndarray) -> None:
    n = len(synthetic_shocks)
    shrink = r.shrinkage_covariance(synthetic_shocks)
    sample = r.sample_covariance(synthetic_shocks) * (n - 1) / n
    assert np.trace(shrink) == pytest.approx(np.trace(sample))
    off = ~np.eye(10, dtype=bool)
    assert np.abs(shrink[off]).sum() <= np.abs(sample[off]).sum()
