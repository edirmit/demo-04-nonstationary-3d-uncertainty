"""
07b_check_ies_fit_by_group.py

Demo-04 | Ek kontrol

Bu script Step 07 sonucunu daha doğru yorumlamak için calibration fit metriklerini
observation group bazında ayırır.

Özellikle:
- head_obs için RMSE, MAE, bias ayrı hesaplanır.
- flow_obs için mutlak hata ve göreli hata ayrı raporlanır.

Böylece metre cinsinden head gözlemleri ile m3/day cinsinden flow gözlemi
aynı RMSE hesabına karıştırılmaz.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def calc_metrics(residuals: np.ndarray) -> dict:
    residuals = np.asarray(residuals, dtype=float)

    return {
        "rmse": float(np.sqrt(np.nanmean(residuals**2))),
        "mae": float(np.nanmean(np.abs(residuals))),
        "bias": float(np.nanmean(residuals)),
        "min_residual": float(np.nanmin(residuals)),
        "max_residual": float(np.nanmax(residuals)),
    }


def main() -> None:
    project_root = get_project_root()

    fit_path = project_root / "data" / "processed" / "ies_observation_fit_summary.csv"
    pred_path = project_root / "data" / "processed" / "ies_prediction_uncertainty_summary.csv"

    if not fit_path.exists():
        raise FileNotFoundError(
            f"{fit_path} bulunamadi. Once scripts/07_postprocess_ies_results.py calistir."
        )

    fit_df = pd.read_csv(fit_path)
    pred_df = pd.read_csv(pred_path) if pred_path.exists() else pd.DataFrame()

    group_summaries = []

    for group_name, group_df in fit_df.groupby("obgnme"):
        prior_metrics = calc_metrics(group_df["prior_residual"].to_numpy())
        post_metrics = calc_metrics(group_df["posterior_residual"].to_numpy())

        if prior_metrics["rmse"] > 0:
            rmse_reduction = 100.0 * (1.0 - post_metrics["rmse"] / prior_metrics["rmse"])
        else:
            rmse_reduction = np.nan

        group_summaries.append(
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

    group_summary_df = pd.DataFrame(group_summaries)

    processed_dir = project_root / "data" / "processed"
    out_csv = processed_dir / "ies_fit_by_group_summary.csv"
    out_json = processed_dir / "ies_fit_by_group_summary.json"
    out_txt = processed_dir / "ies_fit_by_group_summary.txt"

    group_summary_df.to_csv(out_csv, index=False)

    summary = {
        "fit_by_group": group_summary_df.to_dict(orient="records"),
        "prediction_uncertainty": {},
    }

    if not pred_df.empty:
        summary["prediction_uncertainty"] = {
            "n_predictions": int(len(pred_df)),
            "mean_prior_std": float(pred_df["prior_std"].mean()),
            "mean_posterior_std": float(pred_df["posterior_std"].mean()),
            "mean_uncertainty_reduction_pct": float(
                pred_df["uncertainty_reduction_pct"].mean()
            ),
            "min_uncertainty_reduction_pct": float(
                pred_df["uncertainty_reduction_pct"].min()
            ),
            "max_uncertainty_reduction_pct": float(
                pred_df["uncertainty_reduction_pct"].max()
            ),
        }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Demo-04 IES Fit by Group Summary\n")
        f.write("=" * 40 + "\n\n")

        for _, row in group_summary_df.iterrows():
            f.write(f"Group: {row['obgnme']}\n")
            f.write(f"  n: {int(row['n'])}\n")
            f.write(f"  prior_rmse: {row['prior_rmse']:.4f}\n")
            f.write(f"  posterior_rmse: {row['posterior_rmse']:.4f}\n")
            f.write(f"  rmse_reduction_pct: {row['rmse_reduction_pct']:.2f}\n")
            f.write(f"  prior_mae: {row['prior_mae']:.4f}\n")
            f.write(f"  posterior_mae: {row['posterior_mae']:.4f}\n")
            f.write(f"  prior_bias: {row['prior_bias']:.4f}\n")
            f.write(f"  posterior_bias: {row['posterior_bias']:.4f}\n\n")

        if summary["prediction_uncertainty"]:
            pu = summary["prediction_uncertainty"]
            f.write("Prediction uncertainty:\n")
            f.write(f"  n_predictions: {pu['n_predictions']}\n")
            f.write(f"  mean_prior_std: {pu['mean_prior_std']:.4f}\n")
            f.write(f"  mean_posterior_std: {pu['mean_posterior_std']:.4f}\n")
            f.write(
                f"  mean_uncertainty_reduction_pct: "
                f"{pu['mean_uncertainty_reduction_pct']:.2f}\n"
            )

    print("\nDemo-04 | Step 07b tamamlandi.")
    print("\nFit by group:")
    print(group_summary_df.to_string(index=False))

    if summary["prediction_uncertainty"]:
        print("\nPrediction uncertainty:")
        for key, value in summary["prediction_uncertainty"].items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

    print("\nCikti dosyalari:")
    print(f"  {out_csv}")
    print(f"  {out_txt}")


if __name__ == "__main__":
    main()