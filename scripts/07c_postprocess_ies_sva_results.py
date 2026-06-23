"""
07c_postprocess_ies_sva_results.py

Demo-04 | Faz 2 SVA-IES Postprocess

Bu script:
1. pest/ies_sva içindeki PESTPP-IES sonuçlarını okur.
2. Prior ve posterior observation ensemble dosyalarını karşılaştırır.
3. Head/flow fit metriklerini ayrı ayrı hesaplar.
4. Prediction uncertainty özetini çıkarır.
5. Faz-1 ve Faz-2 temel sonuçlarını karşılaştırır.
6. Faz-2 final grafiklerini üretir.

Çıktılar:
- data/processed/ies_sva_fit_by_group_summary.csv
- data/processed/ies_sva_prediction_uncertainty_summary.csv
- data/processed/ies_sva_run_summary.json
- data/processed/phase1_vs_phase2_comparison.csv
- model/figures/phase2_sva/ies_sva_phi_progress.png
- model/figures/phase2_sva/ies_sva_prediction_uncertainty_intervals.png
- model/figures/phase2_sva/phase1_vs_phase2_reduction_comparison.png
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


def get_ies_sva_dir(project_root: Path) -> Path:
    ies_dir = project_root / "pest" / "ies_sva"

    if not ies_dir.exists():
        raise FileNotFoundError(f"IES-SVA klasoru bulunamadi: {ies_dir}")

    return ies_dir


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
            f"IES-SVA observation ensemble dosyasi bulunamadi: {ies_dir / (prefix + '.*.obs.csv')}"
        )

    return iterations


def read_ensemble_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    first_col = df.columns[0]

    if first_col.lower() in ["real_name", "realization", "name", "index", "unnamed: 0"]:
        df = df.set_index(first_col)
    else:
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


def plot_phi_progress(project_root: Path, ies_dir: Path, prefix: str) -> None:
    fig_dir = project_root / "model" / "figures" / "phase2_sva"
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
    plt.title("SVA PESTPP-IES Phi Progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ies_sva_phi_progress.png", dpi=220)
    plt.close()


def plot_prediction_uncertainty_intervals(project_root: Path, pred_df: pd.DataFrame) -> None:
    fig_dir = project_root / "model" / "figures" / "phase2_sva"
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
        label="SVA prior P05-P95",
    )

    plt.errorbar(
        df["posterior_mean"],
        y - 0.12,
        xerr=post_xerr,
        fmt="o",
        capsize=3,
        label="SVA posterior P05-P95",
    )

    plt.scatter(df["truth_value"], y, marker="x", label="Truth value")

    plt.yticks(y, df["prediction"])
    plt.xlabel("Predicted head value (m)")
    plt.ylabel("Prediction")
    plt.title("SVA Prior vs Posterior Prediction Uncertainty")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ies_sva_prediction_uncertainty_intervals.png", dpi=220)
    plt.close()


def create_phase1_vs_phase2_comparison(project_root: Path, sva_group: pd.DataFrame, sva_pred: pd.DataFrame) -> pd.DataFrame:
    processed = project_root / "data" / "processed"

    phase1_group_path = processed / "ies_fit_by_group_summary.csv"
    phase1_pred_path = processed / "ies_prediction_uncertainty_summary.csv"

    records = []

    for _, row in sva_group.iterrows():
        group = str(row["obgnme"])

        phase1_row = None

        if phase1_group_path.exists():
            phase1_group = pd.read_csv(phase1_group_path)
            match = phase1_group[phase1_group["obgnme"] == group]
            if not match.empty:
                phase1_row = match.iloc[0]

        records.append(
            {
                "metric_group": group,
                "metric": "rmse_reduction_pct",
                "phase1_value": float(phase1_row["rmse_reduction_pct"]) if phase1_row is not None else np.nan,
                "phase2_sva_value": float(row["rmse_reduction_pct"]),
                "phase2_minus_phase1": (
                    float(row["rmse_reduction_pct"]) - float(phase1_row["rmse_reduction_pct"])
                    if phase1_row is not None
                    else np.nan
                ),
            }
        )

    phase1_pred_mean = np.nan

    if phase1_pred_path.exists():
        phase1_pred = pd.read_csv(phase1_pred_path)
        phase1_pred_mean = float(phase1_pred["uncertainty_reduction_pct"].mean())

    sva_pred_mean = float(sva_pred["uncertainty_reduction_pct"].mean()) if not sva_pred.empty else np.nan

    records.append(
        {
            "metric_group": "prediction_head",
            "metric": "mean_uncertainty_reduction_pct",
            "phase1_value": phase1_pred_mean,
            "phase2_sva_value": sva_pred_mean,
            "phase2_minus_phase1": sva_pred_mean - phase1_pred_mean,
        }
    )

    comparison = pd.DataFrame(records)

    out_path = processed / "phase1_vs_phase2_comparison.csv"
    comparison.to_csv(out_path, index=False)

    return comparison


def plot_phase_comparison(project_root: Path, comparison: pd.DataFrame) -> None:
    fig_dir = project_root / "model" / "figures" / "phase2_sva"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = comparison.copy()

    x = np.arange(len(df))
    width = 0.38

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, df["phase1_value"], width=width, label="Phase 1")
    plt.bar(x + width / 2, df["phase2_sva_value"], width=width, label="Phase 2 SVA")
    plt.xticks(x, df["metric_group"], rotation=20, ha="right")
    plt.ylabel("Reduction (%)")
    plt.title("Phase 1 vs Phase 2 SVA Reduction Comparison")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "phase1_vs_phase2_reduction_comparison.png", dpi=220)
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

    detailed_fit.to_csv(processed / "ies_sva_observation_fit_detail.csv", index=False)
    group_fit.to_csv(processed / "ies_sva_fit_by_group_summary.csv", index=False)
    pred_df.to_csv(processed / "ies_sva_prediction_uncertainty_summary.csv", index=False)
    comparison.to_csv(processed / "phase1_vs_phase2_comparison.csv", index=False)

    with open(processed / "ies_sva_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    with open(processed / "ies_sva_run_summary.txt", "w", encoding="utf-8") as f:
        f.write("Demo-04 Phase 2 SVA-IES Run Summary\n")
        f.write("=" * 45 + "\n\n")

        for key, value in run_summary.items():
            f.write(f"{key}: {value}\n")


def main() -> None:
    project_root = get_project_root()
    ies_dir = get_ies_sva_dir(project_root)

    prefix = "demo04_ies_sva"

    print("\nDemo-04 | Phase 2: Post-processing SVA PESTPP-IES results")
    print(f"Project root: {project_root}")
    print(f"IES-SVA dir : {ies_dir}")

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

    comparison = create_phase1_vs_phase2_comparison(
        project_root=project_root,
        sva_group=group_fit,
        sva_pred=pred_df,
    )

    plot_phi_progress(project_root, ies_dir, prefix)
    plot_prediction_uncertainty_intervals(project_root, pred_df)
    plot_phase_comparison(project_root, comparison)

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
        "mean_prediction_uncertainty_reduction_pct": float(
            pred_df["uncertainty_reduction_pct"].mean()
        ),
    }

    write_outputs(
        project_root=project_root,
        detailed_fit=detailed_fit,
        group_fit=group_fit,
        pred_df=pred_df,
        comparison=comparison,
        run_summary=run_summary,
    )

    print("\nSVA-IES post-process tamamlandi.")

    print("\nFit by group:")
    print(group_fit.to_string(index=False))

    print("\nPrediction uncertainty:")
    print(f"  mean prior std      : {pred_df['prior_std'].mean():.4f} m")
    print(f"  mean posterior std  : {pred_df['posterior_std'].mean():.4f} m")
    print(f"  mean reduction      : {pred_df['uncertainty_reduction_pct'].mean():.2f} %")

    print("\nPhase 1 vs Phase 2:")
    print(comparison.to_string(index=False))

    print("\nCikti dosyalari:")
    print("  data/processed/ies_sva_fit_by_group_summary.csv")
    print("  data/processed/ies_sva_prediction_uncertainty_summary.csv")
    print("  data/processed/phase1_vs_phase2_comparison.csv")
    print("  model/figures/phase2_sva/ies_sva_phi_progress.png")
    print("  model/figures/phase2_sva/ies_sva_prediction_uncertainty_intervals.png")
    print("  model/figures/phase2_sva/phase1_vs_phase2_reduction_comparison.png")


if __name__ == "__main__":
    main()