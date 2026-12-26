"""Gaussian process regression: compare three kernels on validation data.

The script simulates a smooth curve with additive Gaussian noise and then
evaluates three Gaussian process models with different kernels:

    1. RBF (squared exponential) + white noise
    2. Matern (nu = 1.5) + white noise
    3. Rational quadratic (alpha = 0.5 fixed) + white noise

The observations are split 80/20 into a training set and a validation set.
Each kernel is treated the way a machine learning model would be treated:

    * a baseline fit whose hyperparameters come from maximising the
      log marginal likelihood (the standard GP approach), and
    * a grid search over the kernel hyperparameters (amplitude, length scale
      and noise level), keeping the combination with the lowest validation
      NLPD -- i.e. the best each kernel can do on the validation data.

NLPD (negative log predictive density) is used as the selection criterion
because it is a proper scoring rule for a predictive distribution: it rewards
an accurate mean and an honest uncertainty. Selecting on RMSE alone drives the
noise variance to its lower bound, which interpolates the training data but
produces badly overconfident prediction bands.

Both versions are scored on the validation set with RMSE, MAE, R^2, the
coverage of the 95% predictive band and the negative log predictive density.
The final figure shows the data split and, for each tuned kernel, the
posterior mean and band against the training and validation observations.
"""

from __future__ import annotations

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern,
    RBF,
    RationalQuadratic,
    WhiteKernel,
)

SEED = 2026
N_OBS = 60
NOISE_SD = 0.25
X_LOW, X_HIGH = 0.0, 15.0
VAL_FRACTION = 0.20

KERNEL_LABELS = {
    "RBF": "RBF (squared exponential)",
    "Matern": "Matern (nu = 1.5)",
    "RationalQuadratic": "Rational quadratic (alpha = 0.5 fixed)",
}

# Hyperparameter grid searched per kernel. length_scale is in the units of x,
# amplitude and noise_level are in the units of the standardised response
# (normalize_y=True turns them into multipliers and variances of y / sd(y)).
PARAM_GRID = {
    "amplitude": [0.5, 1.0, 2.0, 3.0, 4.0],
    "length_scale": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    "noise_level": [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1],
}


def true_curve(x: np.ndarray) -> np.ndarray:
    """Smooth underlying signal used to generate the observations."""
    return 0.8 * np.sin(1.4 * x) + 0.25 * x + 0.6


def simulate_data(
    rng: np.random.Generator, n: int = N_OBS
) -> tuple[np.ndarray, np.ndarray]:
    """Draw n noisy observations of the true curve on [X_LOW, X_HIGH]."""
    x = np.sort(rng.uniform(X_LOW, X_HIGH, size=n))
    y = true_curve(x) + rng.normal(0.0, NOISE_SD, size=n)
    return x.reshape(-1, 1), y


def split_train_validation(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    val_fraction: float = VAL_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Random hold-out split of the observations (80% train / 20% validation)."""
    n_val = int(round(len(y) * val_fraction))
    perm = rng.permutation(len(y))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def build_kernel(family: str, amplitude: float, length_scale: float, noise_level: float):
    """Build the kernel of a family for one hyperparameter combination."""
    if family == "RBF":
        base = RBF(length_scale=length_scale)
    elif family == "Matern":
        base = Matern(length_scale=length_scale, nu=1.5)
    elif family == "RationalQuadratic":
        # alpha is held fixed: if it is optimised freely it drifts to its
        # upper bound and the kernel degenerates into the RBF kernel.
        base = RationalQuadratic(
            length_scale=length_scale, alpha=0.5, alpha_bounds="fixed"
        )
    else:
        raise ValueError(f"Unknown kernel family: {family}")
    return ConstantKernel(amplitude) * base + WhiteKernel(noise_level=noise_level)


def marginal_likelihood_kernel(family: str):
    """Kernel with hyperparameters left free, fitted by maximising the LML."""
    noise = WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0))
    if family == "RBF":
        signal = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(1.0, (1e-2, 1e2))
    elif family == "Matern":
        signal = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(1.0, (1e-2, 1e2), nu=1.5)
    elif family == "RationalQuadratic":
        signal = ConstantKernel(1.0, (1e-2, 1e3)) * RationalQuadratic(
            length_scale=1.0,
            alpha=0.5,
            alpha_bounds="fixed",
        )
    else:
        raise ValueError(f"Unknown kernel family: {family}")
    return signal + noise


def regression_metrics(y_true: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> dict:
    """Point prediction metrics and predictive distribution diagnostics."""
    residual = y_true - mean
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - np.sum(residual**2) / np.sum((y_true - y_true.mean()) ** 2)),
        "coverage95": float(np.mean(np.abs(residual) <= 1.959964 * sd)),
        "nlpd": float(
            np.mean(0.5 * np.log(2.0 * np.pi * sd**2) + 0.5 * (residual / sd) ** 2)
        ),
    }


def tune_hyperparameters(
    family: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> dict:
    """Grid search over the kernel hyperparameters, scored on the validation set.

    Every combination is fitted on the training data with its hyperparameters
    held fixed (optimizer=None) and scored on the validation data. The
    combination with the lowest validation NLPD is kept, which balances point
    accuracy against the honesty of the predictive band.
    """
    best: dict | None = None
    n_configs = 0
    for amplitude, length_scale, noise_level in product(
        PARAM_GRID["amplitude"],
        PARAM_GRID["length_scale"],
        PARAM_GRID["noise_level"],
    ):
        n_configs += 1
        gp = GaussianProcessRegressor(
            kernel=build_kernel(family, amplitude, length_scale, noise_level),
            optimizer=None,
            normalize_y=True,
            random_state=SEED,
        )
        gp.fit(x_train, y_train)
        mean, sd = gp.predict(x_val, return_std=True)
        metrics = regression_metrics(y_val, mean, sd)
        if best is None or metrics["nlpd"] < best["metrics"]["nlpd"]:
            best = {
                "gp": gp,
                "kernel": gp.kernel_,
                "params": {
                    "amplitude": amplitude,
                    "length_scale": length_scale,
                    "noise_level": noise_level,
                },
                "metrics": metrics,
            }
    assert best is not None
    best["n_configs"] = n_configs
    return best


def print_summary_table(rows: list[dict]) -> None:
    header = (
        f"{'Method':<40} {'Hyperparams':<12} {'Val RMSE':>9} {'Val MAE':>8} "
        f"{'Val R2':>8} {'Cov 95%':>8} {'NLPD':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['label']:<40} {row['variant']:<12} {row['rmse']:>9.4f} "
            f"{row['mae']:>8.4f} {row['r2']:>8.3f} {row['coverage95']:>7.1%} "
            f"{row['nlpd']:>8.3f}"
        )


def main() -> None:
    rng = np.random.default_rng(SEED)
    x, y = simulate_data(rng)
    x_train, y_train, x_val, y_val = split_train_validation(x, y, rng=rng)
    print(
        f"Simulated {len(y)} observations: {len(y_train)} training / "
        f"{len(y_val)} validation"
    )

    x_grid = np.linspace(X_LOW, X_HIGH, 500).reshape(-1, 1)
    y_true = true_curve(x_grid.ravel())

    summary_rows: list[dict] = []
    tuned: dict[str, dict] = {}

    for family, label in KERNEL_LABELS.items():
        # Baseline: hyperparameters from the log marginal likelihood.
        gp_lml = GaussianProcessRegressor(
            kernel=marginal_likelihood_kernel(family),
            n_restarts_optimizer=5,
            normalize_y=True,
            random_state=SEED,
        )
        gp_lml.fit(x_train, y_train)
        mean_lml, sd_lml = gp_lml.predict(x_val, return_std=True)
        metrics_lml = regression_metrics(y_val, mean_lml, sd_lml)
        summary_rows.append({"label": label, "variant": "ML-II", **metrics_lml})

        # Machine learning approach: grid search scored on the validation set.
        best = tune_hyperparameters(family, x_train, y_train, x_val, y_val)
        tuned[family] = best
        summary_rows.append({"label": label, "variant": "tuned", **best["metrics"]})

        mean_grid, sd_grid = best["gp"].predict(x_grid, return_std=True)
        best["mean_grid"] = mean_grid
        best["sd_grid"] = sd_grid
        best["val_mean"] = best["gp"].predict(x_val)

        print(f"\n{label}")
        print(f"  ML-II kernel   : {gp_lml.kernel_}")
        print(
            f"  ML-II val RMSE : {metrics_lml['rmse']:.4f} "
            f"(R2 {metrics_lml['r2']:.3f})"
        )
        print(
            f"  tuned kernel   : {best['kernel']} "
            f"[best of {best['n_configs']} configurations]"
        )
        print(
            f"  tuned val RMSE : {best['metrics']['rmse']:.4f} "
            f"(R2 {best['metrics']['r2']:.3f})"
        )

    print("\nValidation performance")
    print_summary_table(summary_rows)

    plot_results(x_train, y_train, x_val, y_val, x_grid.ravel(), y_true, tuned)


def plot_results(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_grid: np.ndarray,
    y_true: np.ndarray,
    tuned: dict[str, dict],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharex=True, sharey=True)
    axes = axes.ravel()

    # Panel 1: the data split and the curve that generated the observations.
    ax = axes[0]
    ax.plot(x_grid, y_true, color="black", linewidth=1.5, label="True curve")
    ax.scatter(
        x_train,
        y_train,
        color="tab:blue",
        s=28,
        zorder=3,
        label="Training data (80%)",
    )
    ax.scatter(
        x_val,
        y_val,
        color="tab:orange",
        s=46,
        zorder=4,
        marker="D",
        label="Validation data (20%)",
    )
    ax.set_title("Simulated data: train / validation split")
    ax.legend(loc="upper left", fontsize=8)

    # Panels 2-4: one tuned kernel per panel, predictions against both sets.
    for ax, (family, res) in zip(axes[1:], tuned.items()):
        mean = np.asarray(res["mean_grid"])
        sd = np.asarray(res["sd_grid"])
        params = res["params"]
        metrics = res["metrics"]

        ax.fill_between(
            x_grid,
            mean - 1.959964 * sd,
            mean + 1.959964 * sd,
            color="tab:green",
            alpha=0.18,
            label="95% predictive band",
        )
        ax.plot(x_grid, mean, color="tab:green", linewidth=1.8, label="Posterior mean")
        ax.plot(
            x_grid,
            y_true,
            color="black",
            linewidth=1.0,
            linestyle="--",
            label="True curve",
        )
        ax.scatter(x_train, y_train, color="tab:blue", s=22, zorder=3)
        ax.scatter(x_val, y_val, color="tab:orange", s=40, zorder=4, marker="D")
        # Validation residuals: vertical segment from observation to prediction.
        ax.vlines(
            x_val.ravel(),
            y_val,
            res["val_mean"],
            color="tab:orange",
            linewidth=1.0,
            alpha=0.7,
        )

        ax.set_title(
            f"{KERNEL_LABELS[family]}\n"
            f"val RMSE = {metrics['rmse']:.3f} | val R2 = {metrics['r2']:.3f} | "
            f"95% coverage = {metrics['coverage95']:.0%}\n"
            f"NLPD = {metrics['nlpd']:.3f} | best: amplitude = "
            f"{params['amplitude']:.2f}, length scale = "
            f"{params['length_scale']:.2f}, noise = {params['noise_level']:.3f}",
            fontsize=9.5,
        )

    for ax in axes:
        ax.set_xlabel("x")
    for ax in (axes[0], axes[2]):
        ax.set_ylabel("y")
    axes[1].legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "Gaussian process regression: predictions vs training and validation data",
        fontsize=14,
    )
    fig.tight_layout()

    out_path = "gp_kernel_comparison.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nFigure saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
