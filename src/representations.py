"""Rank-three representations and covariance estimators (Section 3.2).

PCA, exposure-weighted PCA (W-PCA), the 10-12-3-12-10 autoencoder (AE), its
exposure-weighted version (R-AE) and the affine least-squares output refit.
Autoencoders follow the paper's specification; the parameter layout follows the
authors' ``design_and_benchmarks/backtest.py``.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, lstsq
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from src import config
from src.hedging import target_sensitivity

PCA, WPCA, AE, RAE, AE_JOINT, RAE_JOINT = "PCA", "W-PCA", "AE", "R-AE", "AE joint", "R-AE joint"
FULL, SHRINK = "Full", "Shrink"
FOUR = (PCA, WPCA, AE, RAE)
REPRESENTATIONS = (PCA, WPCA, AE_JOINT, RAE_JOINT, AE, RAE)


def exposure_weight(strength: float = config.EXPOSURE_LAMBDA) -> np.ndarray:
    """W = I + (lambda/3) sum_k u_k u_k' with u_k = s_k/||s_k|| (equation 2)."""
    directions = target_sensitivity()
    directions = directions / np.linalg.norm(directions, axis=0)
    size, count = directions.shape
    return np.eye(size) + strength / count * directions @ directions.T


def projection_matrix(x: np.ndarray, weight: np.ndarray | None, rank: int = config.RANK) -> np.ndarray:
    """M such that x_hat = x @ M for rank-``rank`` (weighted) PCA of centred rows ``x``.

    With W = L L', ordinary PCA of x L is mapped back by L^{-1}.
    """
    size = x.shape[1]
    factor = np.eye(size) if weight is None else cholesky(weight, lower=True)
    basis = np.linalg.svd(x @ factor, full_matrices=False)[2][:rank].T
    return factor @ basis @ basis.T @ np.linalg.inv(factor)


class Autoencoder:
    """10-12-3-12-10 network with tanh 12-unit layers and affine other layers."""

    def __init__(self, dimension: int = 10, width: int = config.HIDDEN_UNITS, rank: int = config.RANK):
        sizes = (dimension, width, rank, width, dimension)
        self.sizes = sizes
        self.shapes = [(n + 1, m) for n, m in zip(sizes[:-1], sizes[1:])]
        self.offsets = np.cumsum([0] + [a * b for a, b in self.shapes])

    def initial_parameters(self, seed: int) -> np.ndarray:
        """Glorot-uniform weights and zero biases."""
        rng = np.random.default_rng(seed)
        blocks = []
        for n, m in zip(self.sizes[:-1], self.sizes[1:]):
            bound = np.sqrt(6 / (n + m))
            blocks.append(np.vstack((rng.uniform(-bound, bound, (n, m)), np.zeros((1, m)))))
        return np.concatenate([block.ravel() for block in blocks])

    def forward(self, x: np.ndarray, params: np.ndarray) -> list[np.ndarray]:
        """Activations of all layers; element 3 holds the last hidden features."""
        activations = [x]
        for index, (start, end, shape) in enumerate(zip(self.offsets[:-1], self.offsets[1:], self.shapes)):
            block = params[start:end].reshape(shape)
            value = activations[-1] @ block[:-1] + block[-1]
            activations.append(np.tanh(value) if index in (0, 2) else value)
        return activations

    def loss_and_gradient(
        self, params: np.ndarray, x: np.ndarray, weight: np.ndarray | None
    ) -> tuple[float, np.ndarray]:
        """L = sum_i e_i' W e_i / (n tr W) and its gradient (equation 2).

        ``weight`` must already be divided by its mean diagonal (None means identity).
        """
        activations = self.forward(x, params)
        error = activations[-1] - x
        weighted = error if weight is None else error @ weight
        delta = 2 * weighted / x.size
        gradients = []
        for index in reversed(range(len(self.shapes))):
            if index in (0, 2):
                delta = delta * (1 - activations[index + 1] ** 2)
            gradients.append(np.vstack((activations[index].T @ delta, delta.sum(axis=0))))
            start, end = self.offsets[index], self.offsets[index + 1]
            delta = delta @ params[start:end].reshape(self.shapes[index])[:-1].T
        flat = np.concatenate([block.ravel() for block in reversed(gradients)])
        return float(np.mean(error * weighted)), flat

    def output_layer(self, params: np.ndarray) -> np.ndarray:
        """Output-layer block [B; b] of shape (width + 1, dimension)."""
        return params[self.offsets[-2]:].reshape(self.shapes[-1])


@dataclass
class AutoencoderFit:
    """Trained network with its joint and refitted affine outputs."""

    network: Autoencoder
    params: np.ndarray
    refit_output: np.ndarray
    loss: float
    iterations: int
    success: bool
    stopped_on_function: bool

    def hidden(self, x: np.ndarray) -> np.ndarray:
        """Final hidden features v_i."""
        return self.network.forward(x, self.params)[3]

    def reconstruct(self, x: np.ndarray, refit: bool) -> np.ndarray:
        """z_hat = B v + b with the joint or the least-squares output layer."""
        output = self.refit_output if refit else self.network.output_layer(self.params)
        return self.hidden(x) @ output[:-1] + output[-1]


def refit_output(features: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Least squares of x on [features, 1] by singular value decomposition (Section 3.2)."""
    design = np.column_stack((features, np.ones(len(features))))
    cutoff = max(design.shape) * np.finfo(float).eps
    return lstsq(design, x, cond=cutoff, lapack_driver="gelsd")[0]


def train_autoencoder(
    x: np.ndarray,
    weight: np.ndarray | None = None,
    seed: int = config.NETWORK_SEED,
    max_iter: int = config.MAX_ITER,
) -> AutoencoderFit:
    """Train on standardized rows with L-BFGS-B and refit the output layer.

    Args:
        x: standardized training shocks, shape (n, d).
        weight: loss matrix W of equation (2), or None for the ordinary loss.
        seed: seed of the initialization.
        max_iter: L-BFGS-B iteration limit.
    """
    network = Autoencoder(x.shape[1])
    matrix = None if weight is None else weight / np.diag(weight).mean()
    result = minimize(
        network.loss_and_gradient,
        network.initial_parameters(seed),
        args=(x, matrix),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": config.FTOL, "gtol": config.GTOL},
    )
    # Status 0 is convergence, 1 the iteration or evaluation limit.
    if result.status not in (0, 1) or not np.isfinite(result.fun):
        raise RuntimeError(f"Autoencoder optimization failed: {result.message}")
    features = network.forward(x, result.x)[3]
    return AutoencoderFit(
        network=network,
        params=result.x,
        refit_output=refit_output(features, x),
        loss=float(result.fun),
        iterations=int(result.nit),
        success=bool(result.success),
        stopped_on_function="REDUCTION" in str(result.message).upper(),
    )


def output_gradient_norms(
    features: np.ndarray, x: np.ndarray, x_hat: np.ndarray, weight: np.ndarray | None
) -> tuple[float, float]:
    """(||grad_B L||_F, ||grad_b L||_2) of equation (2) at fixed hidden features."""
    size = x.shape[1]
    matrix = np.eye(size) if weight is None else weight
    weighted = (x - x_hat) @ matrix
    factor = -2 / (len(x) * np.trace(matrix))
    return (
        float(np.linalg.norm(factor * features.T @ weighted)),
        float(np.linalg.norm(factor * weighted.sum(axis=0))),
    )


@dataclass
class FittedModels:
    """Representations of one training window, mapping shocks in bp to reconstructions."""

    center: np.ndarray
    scale: float
    projections: dict[str, np.ndarray]
    networks: dict[str, AutoencoderFit]
    train: np.ndarray

    def reconstruct(self, shocks: np.ndarray, name: str) -> np.ndarray:
        """x_hat = x_bar + sigma * z_hat for representation ``name``."""
        z = (shocks - self.center) / self.scale
        if name in self.projections:
            z_hat = z @ self.projections[name]
        else:
            network = self.networks[RAE if name in (RAE, RAE_JOINT) else AE]
            z_hat = network.reconstruct(z, refit=name in (AE, RAE))
        return self.center + self.scale * z_hat


def fit_models(
    train: np.ndarray,
    seed: int = config.NETWORK_SEED,
    max_iter: int = config.MAX_ITER,
    networks: tuple[str, ...] = (AE, RAE),
) -> FittedModels:
    """Fit PCA, W-PCA and the requested networks on one window of shocks in bp."""
    center = train.mean(axis=0)
    scale = float(np.sqrt(np.mean((train - center) ** 2)))
    x = (train - center) / scale
    weight = exposure_weight()
    projections = {PCA: projection_matrix(x, None), WPCA: projection_matrix(x, weight)}
    fits = {
        name: train_autoencoder(x, weight if name == RAE else None, seed, max_iter)
        for name in networks
    }
    return FittedModels(center, scale, projections, fits, train)


def sample_covariance(x: np.ndarray) -> np.ndarray:
    """Covariance with divisor n - 1."""
    return np.cov(x, rowvar=False)


def shrinkage_covariance(x: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrinkage towards the scaled identity (sklearn LedoitWolf, divisor n)."""
    return LedoitWolf().fit(x).covariance_


def candidate_covariances(train: np.ndarray, fitted: np.ndarray) -> dict[str, np.ndarray]:
    """C_rec, C_diag, C_res and K = Cov(x_hat, epsilon) on the training sample."""
    residual = train - fitted
    size = train.shape[1]
    joint = np.cov(np.hstack((fitted, residual)), rowvar=False)
    c_rec, cross, c_eps = joint[:size, :size], joint[:size, size:], joint[size:, size:]
    return {
        "rec": c_rec,
        "diag": c_rec + np.diag(np.diag(c_eps)),
        "res": c_rec + c_eps,
        "K": cross,
    }


def fitted_covariances(models: FittedModels) -> dict[str, np.ndarray]:
    """Reconstruction-only covariances of all fitted representations plus Full and Shrink."""
    names = list(models.projections)
    for network in models.networks:
        names += [network, AE_JOINT if network == AE else RAE_JOINT]
    covariances = {
        name: sample_covariance(models.reconstruct(models.train, name)) for name in names
    }
    covariances[FULL] = sample_covariance(models.train)
    covariances[SHRINK] = shrinkage_covariance(models.train)
    return covariances
