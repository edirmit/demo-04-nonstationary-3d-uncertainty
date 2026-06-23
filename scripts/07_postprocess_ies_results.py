"""
07_postprocess_ies_results.py

Demo-04 | Faz 1

Bu script:
1. PESTPP-IES çıktılarını okur.
2. En son iterasyonu otomatik bulur.
3. Prior ve posterior observation ensemble dosyalarını karşılaştırır.
4. Calibration observation fit sonuçlarını hesaplar.
5. Prediction uncertainty özetlerini üretir.
6. Phi gelişim grafiği, observed-vs-simulated grafikleri ve prediction uncertainty grafikleri üretir.

Girdi dosyaları:
- pest/ies/demo04_ies.0.obs.csv
- pest/ies/demo04_ies.<last>.obs.csv
- pest/ies/demo04_ies.phi.actual.csv
- pest/ies/obs_and_prediction_definition.csv

Çıktılar:
- data/processed/ies_observation_fit_summary.csv
- data/processed/ies_prediction_uncertainty_summary.csv
- data/processed/ies_run_summary.json
- model/figures/ies_phi_progress.png
- model/figures/ies_obs_fit_prior.png
- model/figures/ies_obs_fit_posterior.png
- model/figures/ies_prediction_uncertainty_intervals.png
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_ies_dir(project_root: Path) -> Path:
    ies_dir = project_root / "pest" / "ies"

    if not ies_dir.exists():
        raise FileNotFoundError(f"IES klasoru bulunamadi: {ies_dir}")

    return ies_dir


def find_available_iterations(ies_dir: Path) -> list[int]:
    pattern = re.compile(r"demo04_ies\.(\d+)\.obs\.csv$", re.IGNORECASE)

    iterations = []

    for path in ies_dir.glob("demo04_ies.*.obs.csv"):
        match = pattern.search(path.name)

        if match:
            iterations.append(int(match.group(1)))

    iterations = sorted(set(iterations))

    if not iterations:
        raise FileNotFoundError(
            f"IES observation ensemble dosyasi bulunamadi: {ies_dir / 'demo04_ies.*.obs.csv'}"
        )

    return iterations


def read_ensemble_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # PEST++ genellikle ilk kolonda realization ismi yazar.
    first_col = df.columns[0]

    if first_col.lower() in ["real_name", "realization", "name", "index", "unnamed: 0"]:
        df = df.set_index(first_col)
    else:
        # İlk kolon observation gibi görünmüyorsa yine index olarak kullanmayı dene.
        if not first_col.lower().startswith(("h_", "p_", "pit")):
            df = df.set_index(first_col)

    df.columns = [str(c).lower() for c in df.columns]

    return df


def read_obs_definition(ies_dir: Path) -> pd.DataFrame:
    obs_def_path = ies_dir / "obs_and_prediction_definition.csv"

    if not obs_def_path.exists():
        raise FileNotFoundError(f"Observation definition bulunamadi: {obs_def_path}")

    obs_def = pd.read_csv(obs_def_path)
    obs_def["obsnme"] = obs_def["obsnme"].astype(str).str.lower()
    obs_def["obgnme"] = obs_def["obgnme"].astype(str).str.lower()

    return obs_def


def summarize_observation_fit(
    obs_def: pd.DataFrame,
    prior_obs: pd.DataFrame,
    posterior_obs: pd.DataFrame,
) -> pd.DataFrame:
    calibration = obs_def[obs_def["weight"] > 0.0].copy()

    records = []

    for _, row in calibration.iterrows():
        name = str(row["obsnme"])

        if name not in prior_obs.columns or name not in posterior_obs.columns:
            continue

        obsval = float(row["obsval"])

        prior_values = prior_obs[name].astype(float).to_numpy()
        post_values = posterior_obs[name].astype(float).to_numpy()

        prior_mean = float(np.nanmean(prior_values))
        post_mean = float(np.nanmean(post_values))

        records.append(
            {
                "obsnme": name,
                "obgnme": row["obgnme"],
                "obsval": obsval,
                "weight": float(row["weight"]),
                "prior_mean": prior_mean,
                "posterior_mean": post_mean,
                "prior_residual": prior_mean - obsval,
                "posterior_residual": post_mean - obsval,
                "prior_abs_residual": abs(prior_mean - obsval),
                "posterior_abs_residual": abs(post_mean - obsval),
                "prior_std": float(np.nanstd(prior_values, ddof=1)),
                "posterior_std": float(np.nanstd(post_values, ddof=1)),
                "prior_p05": float(np.nanpercentile(prior_values, 5)),
                "prior_p95": float(np.nanpercentile(prior_values, 95)),
                "posterior_p05": float(np.nanpercentile(post_values, 5)),
                "posterior_p95": float(np.nanpercentile(post_values, 95)),
            }
        )

    return pd.DataFrame(records)


def summarize_prediction_uncertainty(
    obs_def: pd.DataFrame,
    prior_obs: pd.DataFrame,
    posterior_obs: pd.DataFrame,
) -> pd.DataFrame:
    predictions = obs_def[obs_def["weight"] == 0.0].copy()

    records = []

    for _, row in predictions.iterrows():
        name = str(row["obsnme"])

        if name not in prior_obs.columns or name not in posterior_obs.columns:
            continue

        truth_value = float(row["obsval"])

        prior_values = prior_obs[name].astype(float).to_numpy()
        post_values = posterior_obs[name].astype(float).to_numpy()

        prior_std = float(np.nanstd(prior_values, ddof=1))
        post_std = float(np.nanstd(post_values, ddof=1))

        if prior_std > 0.0:
            uncertainty_reduction_pct = 100.0 * (1.0 - post_std / prior_std)
        else:
            uncertainty_reduction_pct = np.nan

        records.append(
            {
                "prediction": name,
                "source": row["source"],
                "truth_value": truth_value,
                "prior_mean": float(np.nanmean(prior_values)),
                "posterior_mean": float(np.nanmean(post_values)),
                "prior_std": prior_std,
                "posterior_std": post_std,
                "uncertainty_reduction_pct": float(uncertainty_reduction_pct),
                "prior_min": float(np.nanmin(prior_values)),
                "prior_p05": float(np.nanpercentile(prior_values, 5)),
                "prior_p50": float(np.nanpercentile(prior_values, 50)),
                "prior_p95": float(np.nanpercentile(prior_values, 95)),
                "prior_max": float(np.nanmax(prior_values)),
                "posterior_min": float(np.nanmin(post_values)),
                "posterior_p05": float(np.nanpercentile(post_values, 5)),
                "posterior_p50": float(np.nanpercentile(post_values, 50)),
                "posterior_p95": float(np.nanpercentile(post_values, 95)),
                "posterior_max": float(np.nanmax(post_values)),
            }
        )

    return pd.DataFrame(records)


def calculate_global_fit_metrics(fit_df: pd.DataFrame) -> dict:
    if fit_df.empty:
        return {}

    metrics = {}

    for label, col in [
        ("prior", "prior_residual"),
        ("posterior", "posterior_residual"),
    ]:
        residuals = fit_df[col].astype(float).to_numpy()

        metrics[f"{label}_rmse"] = float(np.sqrt(np.nanmean(residuals**2)))
        metrics[f"{label}_mae"] = float(np.nanmean(np.abs(residuals)))
        metrics[f"{label}_bias"] = float(np.nanmean(residuals))

    prior_rmse = metrics["prior_rmse"]
    post_rmse = metrics["posterior_rmse"]

    if prior_rmse > 0.0:
        metrics["rmse_reduction_pct"] = float(100.0 * (1.0 - post_rmse / prior_rmse))
    else:
        metrics["rmse_reduction_pct"] = np.nan

    return metrics


def plot_phi_progress(project_root: Path, ies_dir: Path) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    phi_path = ies_dir / "demo04_ies.phi.actual.csv"

    if not phi_path.exists():
        return

    phi = pd.read_csv(phi_path)

    plt.figure(figsize=(8, 5))

    # PEST++ sürümlerine göre kolon isimleri değişebildiği için esnek çizim.
    numeric_cols = [
        c for c in phi.columns
        if c.lower() not in ["iteration", "iter", "real_name", "name"]
        and pd.api.types.is_numeric_dtype(phi[c])
    ]

    x = np.arange(len(phi))

    if "mean" in [c.lower() for c in phi.columns]:
        mean_col = [c for c in phi.columns if c.lower() == "mean"][0]
        plt.plot(x, phi[mean_col], marker="o", label="Mean phi")
    else:
        # Eğer her realization ayrı kolon ise satır ortalamasını çiz.
        phi_mean = phi[numeric_cols].mean(axis=1)
        plt.plot(x, phi_mean, marker="o", label="Mean phi")

    plt.yscale("log")
    plt.xlabel("IES iteration")
    plt.ylabel("Actual phi")
    plt.title("PESTPP-IES Phi Progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ies_phi_progress.png", dpi=200)
    plt.close()


def plot_observed_vs_simulated(
    project_root: Path,
    fit_df: pd.DataFrame,
    which: str,
) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if fit_df.empty:
        return

    if which == "prior":
        sim_col = "prior_mean"
        out_name = "ies_obs_fit_prior.png"
        title = "Prior Ensemble Mean vs Observed"
    else:
        sim_col = "posterior_mean"
        out_name = "ies_obs_fit_posterior.png"
        title = "Posterior Ensemble Mean vs Observed"

    x = fit_df["obsval"].astype(float).to_numpy()
    y = fit_df[sim_col].astype(float).to_numpy()

    lim_min = min(np.nanmin(x), np.nanmin(y))
    lim_max = max(np.nanmax(x), np.nanmax(y))

    pad = 0.05 * (lim_max - lim_min)
    lim_min -= pad
    lim_max += pad

    plt.figure(figsize=(6, 6))
    plt.scatter(x, y)
    plt.plot([lim_min, lim_max], [lim_min, lim_max], linestyle="--")
    plt.xlabel("Observed value")
    plt.ylabel("Simulated ensemble mean")
    plt.title(title)
    plt.xlim(lim_min, lim_max)
    plt.ylim(lim_min, lim_max)
    plt.tight_layout()
    plt.savefig(fig_dir / out_name, dpi=200)
    plt.close()


def plot_prediction_uncertainty_intervals(
    project_root: Path,
    pred_df: pd.DataFrame,
) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if pred_df.empty:
        return

    df = pred_df.copy().reset_index(drop=True)
    y = np.arange(len(df))

    plt.figure(figsize=(9, 6))

    # Prior 5-95 aralığı
    prior_xerr = np.vstack(
        [
            df["prior_mean"] - df["prior_p05"],
            df["prior_p95"] - df["prior_mean"],
        ]
    )

    post_xerr = np.vstack(
        [
            df["posterior_mean"] - df["posterior_p05"],
            df["posterior_p95"] - df["posterior_mean"],
        ]
    )

    plt.errorbar(
        df["prior_mean"],
        y + 0.12,
        xerr=prior_xerr,
        fmt="o",
        capsize=3,
        label="Prior P05-P95",
    )

    plt.errorbar(
        df["posterior_mean"],
        y - 0.12,
        xerr=post_xerr,
        fmt="o",
        capsize=3,
        label="Posterior P05-P95",
    )

    plt.scatter(df["truth_value"], y, marker="x", label="Truth value")

    plt.yticks(y, df["prediction"])
    plt.xlabel("Predicted head value (m)")
    plt.ylabel("Prediction")
    plt.title("Prior vs Posterior Prediction Uncertainty")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ies_prediction_uncertainty_intervals.png", dpi=200)
    plt.close()


def plot_prediction_histograms(
    project_root: Path,
    pred_df: pd.DataFrame,
    prior_obs: pd.DataFrame,
    posterior_obs: pd.DataFrame,
) -> None:
    fig_dir = project_root / "model" / "figures" / "prediction_histograms"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for _, row in pred_df.iterrows():
        name = str(row["prediction"])

        if name not in prior_obs.columns or name not in posterior_obs.columns:
            continue

        truth_value = float(row["truth_value"])

        plt.figure(figsize=(8, 5))
        plt.hist(prior_obs[name].astype(float).to_numpy(), bins=20, alpha=0.6, label="Prior")
        plt.hist(posterior_obs[name].astype(float).to_numpy(), bins=20, alpha=0.6, label="Posterior")
        plt.axvline(truth_value, linestyle="--", label="Truth")
        plt.xlabel("Predicted head (m)")
        plt.ylabel("Frequency")
        plt.title(f"Prediction uncertainty: {name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / f"{name}_hist.png", dpi=200)
        plt.close()


def write_outputs(
    project_root: Path,
    fit_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    run_summary: dict,
) -> None:
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    fit_df.to_csv(processed_dir / "ies_observation_fit_summary.csv", index=False)
    pred_df.to_csv(processed_dir / "ies_prediction_uncertainty_summary.csv", index=False)

    with open(processed_dir / "ies_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    with open(processed_dir / "ies_run_summary.txt", "w", encoding="utf-8") as f:
        f.write("Demo-04 PESTPP-IES Run Summary\n")
        f.write("=" * 40 + "\n\n")

        for key, value in run_summary.items():
            f.write(f"{key}: {value}\n")


def main() -> None:
    project_root = get_project_root()
    ies_dir = get_ies_dir(project_root)

    print("\nDemo-04 | Step 07: Post-processing PESTPP-IES results")
    print(f"Project root: {project_root}")

    iterations = find_available_iterations(ies_dir)
    prior_iter = 0
    last_iter = max(iterations)

    prior_obs_path = ies_dir / f"demo04_ies.{prior_iter}.obs.csv"
    posterior_obs_path = ies_dir / f"demo04_ies.{last_iter}.obs.csv"

    if not prior_obs_path.exists():
        raise FileNotFoundError(f"Prior obs ensemble bulunamadi: {prior_obs_path}")

    if not posterior_obs_path.exists():
        raise FileNotFoundError(f"Posterior obs ensemble bulunamadi: {posterior_obs_path}")

    obs_def = read_obs_definition(ies_dir)
    prior_obs = read_ensemble_csv(prior_obs_path)
    posterior_obs = read_ensemble_csv(posterior_obs_path)

    fit_df = summarize_observation_fit(
        obs_def=obs_def,
        prior_obs=prior_obs,
        posterior_obs=posterior_obs,
    )

    pred_df = summarize_prediction_uncertainty(
        obs_def=obs_def,
        prior_obs=prior_obs,
        posterior_obs=posterior_obs,
    )

    fit_metrics = calculate_global_fit_metrics(fit_df)

    mean_unc_reduction = (
        float(pred_df["uncertainty_reduction_pct"].mean())
        if not pred_df.empty
        else np.nan
    )

    run_summary = {
        "available_iterations": iterations,
        "last_iteration": int(last_iter),
        "n_prior_realizations": int(len(prior_obs)),
        "n_posterior_realizations": int(len(posterior_obs)),
        "n_calibration_observations": int(len(fit_df)),
        "n_predictions": int(len(pred_df)),
        "prior_rmse": fit_metrics.get("prior_rmse", np.nan),
        "posterior_rmse": fit_metrics.get("posterior_rmse", np.nan),
        "rmse_reduction_pct": fit_metrics.get("rmse_reduction_pct", np.nan),
        "mean_prediction_uncertainty_reduction_pct": mean_unc_reduction,
    }

    plot_phi_progress(project_root, ies_dir)
    plot_observed_vs_simulated(project_root, fit_df, which="prior")
    plot_observed_vs_simulated(project_root, fit_df, which="posterior")
    plot_prediction_uncertainty_intervals(project_root, pred_df)
    plot_prediction_histograms(project_root, pred_df, prior_obs, posterior_obs)

    write_outputs(project_root, fit_df, pred_df, run_summary)

    print("\nIES post-process tamamlandi.")
    print(f"  Available iterations : {iterations}")
    print(f"  Last iteration       : {last_iter}")
    print(f"  Calibration obs      : {len(fit_df)}")
    print(f"  Predictions          : {len(pred_df)}")

    print("\nFit ozeti:")
    print(f"  Prior RMSE           : {run_summary['prior_rmse']:.4f}")
    print(f"  Posterior RMSE       : {run_summary['posterior_rmse']:.4f}")
    print(f"  RMSE reduction       : {run_summary['rmse_reduction_pct']:.2f} %")

    print("\nPrediction uncertainty:")
    print(f"  Mean uncertainty reduction: {mean_unc_reduction:.2f} %")

    print("\nCikti dosyalari:")
    print("  data/processed/ies_observation_fit_summary.csv")
    print("  data/processed/ies_prediction_uncertainty_summary.csv")
    print("  data/processed/ies_run_summary.json")
    print("  model/figures/ies_phi_progress.png")
    print("  model/figures/ies_obs_fit_prior.png")
    print("  model/figures/ies_obs_fit_posterior.png")
    print("  model/figures/ies_prediction_uncertainty_intervals.png")


if __name__ == "__main__":
    main()