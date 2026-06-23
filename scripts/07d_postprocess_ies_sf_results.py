"""
07d_postprocess_ies_sf_results.py

Demo-04 | Faz 3 Structure-Following IES Postprocess

Bu script:
1. pest/ies_sf içindeki PESTPP-IES sonuçlarını okur.
2. Prior ve posterior observation ensemble dosyalarını karşılaştırır.
3. Head/flow fit metriklerini ayrı hesaplar.
4. Prediction uncertainty özetini çıkarır.
5. Faz-1, Faz-2 SVA ve Faz-3 SF sonuçlarını karşılaştırır.
6. Faz-3 final grafiklerini üretir.

Çıktılar:
- data/processed/ies_sf_fit_by_group_summary.csv
- data/processed/ies_sf_prediction_uncertainty_summary.csv
- data/processed/ies_sf_run_summary.json
- data/processed/phase1_phase2_phase3_comparison.csv
- model/figures/phase3_structure_following/ies_sf_phi_progress.png
- model/figures/phase3_structure_following/ies_sf_prediction_uncertainty_intervals.png
- model/figures/phase3_structure_following/phase1_phase2_phase3_metric_comparison.png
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


def read_ensemble_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Ensemble dosyasi bulunamadi: {path}")

    df = pd.read_csv(path)
    first_col = df.columns[0]

    if first_col.lower() in ["real_name", "realization", "name", "index", "unnamed: 0"]:
        df = df.set_index(first_col)
    else:
        if not first_col.lower().startswith(("h_", "p_", "pit")):
            df = df.set_index(first_col)

    df.columns = [str(c).lower() for c in df.columns]

    return df


def find_available_iterations(ies_dir: Path, prefix: str) -> list[int]:
    pattern = re.compile(rf"{prefix}\.(\d+)\.obs\.csv$", re.IGNORECASE)

    iterations = []

    for path in ies_dir.glob(f"{prefix}.*.obs.csv"):
        match = pattern.search(path.name)

        if match:
            iterations.append(int(match.group(1)))

    iterations = sorted(set(iterations))

    if not iterations:
        raise FileNotFoundError(
            f"Observation ensemble dosyasi bulunamadi: {ies_dir / (prefix + '.*.obs.csv')}"
        )

    return iterations


def read_obs_definition(ies_dir: Path) -> pd.DataFrame:
    obs_def_path = ies_dir / "obs_and_prediction_definition.csv"

    if not obs_def_path.exists():
        raise FileNotFoundError(f"Observation definition bulunamadi: {obs_def_path}")

    obs_def = pd.read_csv(obs_def_path)
    obs_def["obsnme"] = obs_def["obsnme"].astype(str).str.lower()
    obs_def["obgnme"] = obs_def["obgnme"].astype(str).str.lower()

    return obs_def


def calc_metrics(residuals: np.ndarray) -> dict:
    residuals = np.asarray(residuals, dtype=float)

    return {
        "rmse": float(np.sqrt(np.nanmean(residuals**2))),
        "mae": float(np.nanmean(np.abs(residuals))),
        "bias": float(np.nanmean(residuals)),
        "min_residual": float(np.nanmin(residuals)),
        "max_residual": float(np.nanmax(residuals)),
    }


def summarize_fit_by_group(
    obs_def: pd.DataFrame,
    prior_obs: pd.DataFrame,
    posterior_obs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    calibration = obs_def[obs_def["weight"] > 0.0].copy()

    detailed_records = []

    for _, row in calibration.iterrows():
        name = str(row["obsnme"])

        if name not in prior_obs.columns or name not in posterior_obs.columns:
            continue

        obsval = float(row["obsval"])

        prior_values = prior_obs[name].astype(float).to_numpy()
        post_values = posterior_obs[name].astype(float).to_numpy()

        prior_mean = float(np.nanmean(prior_values))
        post_mean = float(np.nanmean(post_values))

        detailed_records.append(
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

    detailed_df = pd.DataFrame(detailed_records)

    group_records = []

    for group_name, group_df in detailed_df.groupby("obgnme"):
        prior_metrics = calc_metrics(group_df["prior_residual"].to_numpy())
        post_metrics = calc_metrics(group_df["posterior_residual"].to_numpy())

        if prior_metrics["rmse"] > 0.0:
            rmse_reduction = 100.0 * (1.0 - post_metrics["rmse"] / prior_metrics["rmse"])
        else:
            rmse_reduction = np.nan

        group_records.append(
            {
                "obgnme": group_name,
                "n": int(len(group_df)),
                "prior_rmse": prior_metrics["rmse"],
                "posterior_rmse": post_metrics["rmse"],
                "rmse_reduction_pct": float(rmse_reduction),
                "prior_mae": prior_metrics["mae"],
                "posterior_mae": post_metrics["mae"],
                "prior_bias": prior_metrics["bias"],
                "posterior_bias": post_metrics["bias"],
                "posterior_min_residual": post_metrics["min_residual"],
                "posterior_max_residual": post_metrics["max_residual"],
            }
        )

    group_df = pd.DataFrame(group_records)

    return detailed_df, group_df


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
                "prior_p05": float(np.nanpercentile(prior_values, 5)),
                "prior_p50": float(np.nanpercentile(prior_values, 50)),
                "prior_p95": float(np.nanpercentile(prior_values, 95)),
                "posterior_p05": float(np.nanpercentile(post_values, 5)),
                "posterior_p50": float(np.nanpercentile(post_values, 50)),
                "posterior_p95": float(np.nanpercentile(post_values, 95)),
            }
        )

    return pd.DataFrame(records)


def extract_phi_summary(ies_dir: Path, prefix: str) -> dict:
    phi_path = ies_dir / f"{prefix}.phi.actual.csv"

    if not phi_path.exists():
        return {}

    phi = pd.read_csv(phi_path)

    numeric_cols = [
        c for c in phi.columns
        if c.lower() not in ["iteration", "iter", "real_name", "name"]
        and pd.api.types.is_numeric_dtype(phi[c])
    ]

    if phi.empty:
        return {}

    if "mean" in [c.lower() for c in phi.columns]:
        mean_col = [c for c in phi.columns if c.lower() == "mean"][0]
        best_mean_sequence = phi[mean_col].astype(float).tolist()
    elif numeric_cols:
        best_mean_sequence = phi[numeric_cols].mean(axis=1).astype(float).tolist()
    else:
        best_mean_sequence = []

    if best_mean_sequence:
        final_phi_mean = float(best_mean_sequence[-1])
        initial_phi_mean = float(best_mean_sequence[0])
    else:
        final_phi_mean = np.nan
        initial_phi_mean = np.nan

    return {
        "initial_phi_mean_from_csv": initial_phi_mean,
        "final_phi_mean_from_csv": final_phi_mean,
        "phi_mean_sequence_from_csv": best_mean_sequence,
    }


def get_group_row(fit_df: pd.DataFrame, group: str) -> pd.Series:
    match = fit_df[fit_df["obgnme"].astype(str) == group]

    if match.empty:
        raise ValueError(f"{group} grubu bulunamadi.")

    return match.iloc[0]


def make_phase_metrics(
    phase_name: str,
    fit_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> dict:
    head = get_group_row(fit_df, "head_obs")
    flow = get_group_row(fit_df, "flow_obs")

    return {
        "phase": phase_name,
        "head_prior_rmse_m": float(head["prior_rmse"]),
        "head_posterior_rmse_m": float(head["posterior_rmse"]),
        "head_reduction_pct": float(head["rmse_reduction_pct"]),
        "flow_prior_error_m3d": float(flow["prior_rmse"]),
        "flow_posterior_error_m3d": float(flow["posterior_rmse"]),
        "flow_reduction_pct": float(flow["rmse_reduction_pct"]),
        "prediction_prior_mean_std_m": float(pred_df["prior_std"].mean()),
        "prediction_posterior_mean_std_m": float(pred_df["posterior_std"].mean()),
        "prediction_uncertainty_reduction_pct": float(
            pred_df["uncertainty_reduction_pct"].mean()
        ),
    }


def create_phase_comparison(
    project_root: Path,
    sf_fit: pd.DataFrame,
    sf_pred: pd.DataFrame,
) -> pd.DataFrame:
    processed = project_root / "data" / "processed"

    phase_rows = []

    phase1_fit_path = processed / "ies_fit_by_group_summary.csv"
    phase1_pred_path = processed / "ies_prediction_uncertainty_summary.csv"

    phase2_fit_path = processed / "ies_sva_fit_by_group_summary.csv"
    phase2_pred_path = processed / "ies_sva_prediction_uncertainty_summary.csv"

    if phase1_fit_path.exists() and phase1_pred_path.exists():
        phase1_fit = pd.read_csv(phase1_fit_path)
        phase1_pred = pd.read_csv(phase1_pred_path)
        phase_rows.append(make_phase_metrics("phase1_independent_prior", phase1_fit, phase1_pred))

    if phase2_fit_path.exists() and phase2_pred_path.exists():
        phase2_fit = pd.read_csv(phase2_fit_path)
        phase2_pred = pd.read_csv(phase2_pred_path)
        phase_rows.append(make_phase_metrics("phase2_sva_prior", phase2_fit, phase2_pred))

    phase_rows.append(make_phase_metrics("phase3_structure_following_prior", sf_fit, sf_pred))

    comparison = pd.DataFrame(phase_rows)

    return comparison


def plot_phi_progress(project_root: Path, ies_dir: Path, prefix: str) -> None:
    fig_dir = project_root / "model" / "figures" / "phase3_structure_following"
    fig_dir.mkdir(parents=True, exist_ok=True)

    phi_path = ies_dir / f"{prefix}.phi.actual.csv"

    if not phi_path.exists():
        return

    phi = pd.read_csv(phi_path)

    numeric_cols = [
        c for c in phi.columns
        if c.lower() not in ["iteration", "iter", "real_name", "name"]
        and pd.api.types.is_numeric_dtype(phi[c])
    ]

    x = np.arange(len(phi))

    plt.figure(figsize=(8, 5))

    if "mean" in [c.lower() for c in phi.columns]:
        mean_col = [c for c in phi.columns if c.lower() == "mean"][0]
        plt.plot(x, phi[mean_col], marker="o", label="Mean phi")
    elif numeric_cols:
        phi_mean = phi[numeric_cols].mean(axis=1)
        plt.plot(x, phi_mean, marker="o", label="Mean phi")

    plt.yscale("log")
    plt.xlabel("IES iteration")
    plt.ylabel("Actual phi")
    plt.title("Structure-Following PESTPP-IES Phi Progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ies_sf_phi_progress.png", dpi=220)
    plt.close()


def plot_prediction_uncertainty_intervals(
    project_root: Path,
    pred_df: pd.DataFrame,
) -> None:
    fig_dir = project_root / "model" / "figures" / "phase3_structure_following"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if pred_df.empty:
        return

    df = pred_df.copy().reset_index(drop=True)
    y = np.arange(len(df))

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

    plt.figure(figsize=(9, 6))

    plt.errorbar(
        df["prior_mean"],
        y + 0.12,
        xerr=prior_xerr,
        fmt="o",
        capsize=3,
        label="SF prior P05-P95",
    )

    plt.errorbar(
        df["posterior_mean"],
        y - 0.12,
        xerr=post_xerr,
        fmt="o",
        capsize=3,
        label="SF posterior P05-P95",
    )

    plt.scatter(df["truth_value"], y, marker="x", label="Truth value")

    plt.yticks(y, df["prediction"])
    plt.xlabel("Predicted head value (m)")
    plt.ylabel("Prediction")
    plt.title("Structure-Following Prior vs Posterior Prediction Uncertainty")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ies_sf_prediction_uncertainty_intervals.png", dpi=220)
    plt.close()


def plot_phase_comparison(
    project_root: Path,
    comparison: pd.DataFrame,
) -> None:
    fig_dir = project_root / "model" / "figures" / "phase3_structure_following"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_metrics = [
        "head_posterior_rmse_m",
        "flow_posterior_error_m3d",
        "prediction_posterior_mean_std_m",
        "prediction_uncertainty_reduction_pct",
    ]

    for metric in plot_metrics:
        plt.figure(figsize=(9, 5))
        plt.bar(comparison["phase"], comparison[metric])
        plt.xticks(rotation=20, ha="right")
        plt.ylabel(metric)
        plt.title(f"Phase Comparison - {metric}")
        plt.tight_layout()
        plt.savefig(fig_dir / f"phase123_{metric}.png", dpi=220)
        plt.close()

    # Tek özet grafik: normalize edilmiş kıyas
    norm_df = comparison.copy()

    metrics_for_norm = [
        "head_posterior_rmse_m",
        "flow_posterior_error_m3d",
        "prediction_posterior_mean_std_m",
    ]

    records = []

    for _, row in norm_df.iterrows():
        for metric in metrics_for_norm:
            max_val = float(norm_df[metric].max())
            value = float(row[metric])

            if max_val > 0:
                normalized = value / max_val
            else:
                normalized = np.nan

            records.append(
                {
                    "phase": row["phase"],
                    "metric": metric,
                    "normalized_value": normalized,
                }
            )

    long_df = pd.DataFrame(records)

    pivot = long_df.pivot(index="phase", columns="metric", values="normalized_value")

    x = np.arange(len(pivot.index))
    width = 0.25

    plt.figure(figsize=(10, 5))

    for idx, metric in enumerate(pivot.columns):
        plt.bar(x + (idx - 1) * width, pivot[metric], width=width, label=metric)

    plt.xticks(x, pivot.index, rotation=20, ha="right")
    plt.ylabel("Normalized value; lower is better")
    plt.title("Phase 1 vs Phase 2 vs Phase 3 | Posterior Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "phase1_phase2_phase3_metric_comparison.png", dpi=220)
    plt.close()


def write_outputs(
    project_root: Path,
    detailed_fit: pd.DataFrame,
    group_fit: pd.DataFrame,
    pred_df: pd.DataFrame,
    comparison: pd.DataFrame,
    run_summary: dict,
) -> None:
    processed = project_root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    detailed_fit.to_csv(processed / "ies_sf_observation_fit_detail.csv", index=False)
    group_fit.to_csv(processed / "ies_sf_fit_by_group_summary.csv", index=False)
    pred_df.to_csv(processed / "ies_sf_prediction_uncertainty_summary.csv", index=False)
    comparison.to_csv(processed / "phase1_phase2_phase3_comparison.csv", index=False)

    with open(processed / "ies_sf_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    with open(processed / "ies_sf_run_summary.txt", "w", encoding="utf-8") as f:
        f.write("Demo-04 Phase 3 Structure-Following IES Run Summary\n")
        f.write("=" * 60 + "\n\n")

        for key, value in run_summary.items():
            f.write(f"{key}: {value}\n")


def main() -> None:
    project_root = get_project_root()
    ies_dir = project_root / "pest" / "ies_sf"

    prefix = "demo04_ies_sf"

    if not ies_dir.exists():
        raise FileNotFoundError(f"IES-SF klasoru bulunamadi: {ies_dir}")

    print("\nDemo-04 | Phase 3: Post-processing structure-following IES results")
    print(f"Project root: {project_root}")
    print(f"IES-SF dir  : {ies_dir}")

    iterations = find_available_iterations(ies_dir, prefix)
    last_iter = max(iterations)

    prior_obs_path = ies_dir / f"{prefix}.0.obs.csv"
    posterior_obs_path = ies_dir / f"{prefix}.{last_iter}.obs.csv"

    obs_def = read_obs_definition(ies_dir)
    prior_obs = read_ensemble_csv(prior_obs_path)
    posterior_obs = read_ensemble_csv(posterior_obs_path)

    detailed_fit, group_fit = summarize_fit_by_group(
        obs_def=obs_def,
        prior_obs=prior_obs,
        posterior_obs=posterior_obs,
    )

    pred_df = summarize_prediction_uncertainty(
        obs_def=obs_def,
        prior_obs=prior_obs,
        posterior_obs=posterior_obs,
    )

    comparison = create_phase_comparison(
        project_root=project_root,
        sf_fit=group_fit,
        sf_pred=pred_df,
    )

    phi_summary = extract_phi_summary(ies_dir, prefix)

    run_summary = {
        "available_iterations": iterations,
        "last_iteration": int(last_iter),
        "n_prior_realizations": int(len(prior_obs)),
        "n_posterior_realizations": int(len(posterior_obs)),
        "n_calibration_observations": int(len(detailed_fit)),
        "n_predictions": int(len(pred_df)),
        "head_obs_posterior_rmse": float(
            group_fit.loc[group_fit["obgnme"] == "head_obs", "posterior_rmse"].iloc[0]
        ),
        "head_obs_rmse_reduction_pct": float(
            group_fit.loc[group_fit["obgnme"] == "head_obs", "rmse_reduction_pct"].iloc[0]
        ),
        "flow_obs_posterior_rmse": float(
            group_fit.loc[group_fit["obgnme"] == "flow_obs", "posterior_rmse"].iloc[0]
        ),
        "flow_obs_rmse_reduction_pct": float(
            group_fit.loc[group_fit["obgnme"] == "flow_obs", "rmse_reduction_pct"].iloc[0]
        ),
        "mean_prediction_prior_std": float(pred_df["prior_std"].mean()),
        "mean_prediction_posterior_std": float(pred_df["posterior_std"].mean()),
        "mean_prediction_uncertainty_reduction_pct": float(
            pred_df["uncertainty_reduction_pct"].mean()
        ),
        **phi_summary,
    }

    plot_phi_progress(project_root, ies_dir, prefix)
    plot_prediction_uncertainty_intervals(project_root, pred_df)
    plot_phase_comparison(project_root, comparison)

    write_outputs(
        project_root=project_root,
        detailed_fit=detailed_fit,
        group_fit=group_fit,
        pred_df=pred_df,
        comparison=comparison,
        run_summary=run_summary,
    )

    print("\nSF-IES post-process tamamlandi.")

    print("\nFit by group:")
    print(group_fit.to_string(index=False))

    print("\nPrediction uncertainty:")
    print(f"  mean prior std      : {pred_df['prior_std'].mean():.4f} m")
    print(f"  mean posterior std  : {pred_df['posterior_std'].mean():.4f} m")
    print(f"  mean reduction      : {pred_df['uncertainty_reduction_pct'].mean():.2f} %")

    print("\nPhase 1 vs Phase 2 vs Phase 3:")
    print(comparison.to_string(index=False))

    print("\nCikti dosyalari:")
    print("  data/processed/ies_sf_fit_by_group_summary.csv")
    print("  data/processed/ies_sf_prediction_uncertainty_summary.csv")
    print("  data/processed/ies_sf_run_summary.json")
    print("  data/processed/phase1_phase2_phase3_comparison.csv")
    print("  model/figures/phase3_structure_following/ies_sf_phi_progress.png")
    print("  model/figures/phase3_structure_following/ies_sf_prediction_uncertainty_intervals.png")
    print("  model/figures/phase3_structure_following/phase1_phase2_phase3_metric_comparison.png")


if __name__ == "__main__":
    main()