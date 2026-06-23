"""
08b_create_phase2_sva_report.py

Demo-04 | Phase 2 SVA Technical Report

Bu script:
1. Phase 1 ve Phase 2 sonuçlarını okur.
2. SVA conceptual prior yaklaşımını teknik olarak özetler.
3. Phase 1 vs Phase 2 karşılaştırma tablosu üretir.
4. Markdown teknik rapor üretir.
5. Kıyaslama grafiklerini üretir.

Çıktılar:
- report/demo04_phase2_sva_technical_summary.md
- report/demo04_phase1_vs_phase2_key_comparison.csv
- report/figures/demo04_phase1_vs_phase2_fit_rmse.png
- report/figures/demo04_phase1_vs_phase2_prediction_std.png
- report/figures/demo04_phase1_vs_phase2_reduction_pct.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Gerekli dosya bulunamadi: {path}")

    return pd.read_csv(path)


def load_inputs(project_root: Path) -> dict:
    processed = project_root / "data" / "processed"

    data = {
        "phase1_fit": read_csv_required(processed / "ies_fit_by_group_summary.csv"),
        "phase1_pred": read_csv_required(processed / "ies_prediction_uncertainty_summary.csv"),
        "phase2_fit": read_csv_required(processed / "ies_sva_fit_by_group_summary.csv"),
        "phase2_pred": read_csv_required(processed / "ies_sva_prediction_uncertainty_summary.csv"),
        "phase_comparison": read_csv_required(processed / "phase1_vs_phase2_comparison.csv"),
    }

    phase1_run_path = processed / "ies_run_summary.json"
    phase2_run_path = processed / "ies_sva_run_summary.json"

    data["phase1_run"] = {}
    data["phase2_run"] = {}

    if phase1_run_path.exists():
        with open(phase1_run_path, "r", encoding="utf-8") as f:
            data["phase1_run"] = json.load(f)

    if phase2_run_path.exists():
        with open(phase2_run_path, "r", encoding="utf-8") as f:
            data["phase2_run"] = json.load(f)

    return data


def get_group_row(df: pd.DataFrame, group: str) -> pd.Series:
    match = df[df["obgnme"].astype(str) == group]

    if match.empty:
        raise ValueError(f"{group} grubu bulunamadi.")

    return match.iloc[0]


def build_key_comparison(data: dict) -> pd.DataFrame:
    p1_fit = data["phase1_fit"]
    p2_fit = data["phase2_fit"]
    p1_pred = data["phase1_pred"]
    p2_pred = data["phase2_pred"]

    p1_head = get_group_row(p1_fit, "head_obs")
    p2_head = get_group_row(p2_fit, "head_obs")

    p1_flow = get_group_row(p1_fit, "flow_obs")
    p2_flow = get_group_row(p2_fit, "flow_obs")

    records = [
        {
            "metric": "head_prior_rmse",
            "unit": "m",
            "phase1": float(p1_head["prior_rmse"]),
            "phase2_sva": float(p2_head["prior_rmse"]),
            "interpretation": "SVA prior starts closer to synthetic truth for heads.",
        },
        {
            "metric": "head_posterior_rmse",
            "unit": "m",
            "phase1": float(p1_head["posterior_rmse"]),
            "phase2_sva": float(p2_head["posterior_rmse"]),
            "interpretation": "SVA posterior improves head fit.",
        },
        {
            "metric": "head_rmse_reduction_pct",
            "unit": "%",
            "phase1": float(p1_head["rmse_reduction_pct"]),
            "phase2_sva": float(p2_head["rmse_reduction_pct"]),
            "interpretation": "Percentage reduction is lower because SVA prior is already better constrained.",
        },
        {
            "metric": "flow_prior_error",
            "unit": "m3/day",
            "phase1": float(p1_flow["prior_rmse"]),
            "phase2_sva": float(p2_flow["prior_rmse"]),
            "interpretation": "SVA prior substantially improves drain/pit flow prior estimate.",
        },
        {
            "metric": "flow_posterior_error",
            "unit": "m3/day",
            "phase1": float(p1_flow["posterior_rmse"]),
            "phase2_sva": float(p2_flow["posterior_rmse"]),
            "interpretation": "SVA posterior gives a much better flow match.",
        },
        {
            "metric": "flow_error_reduction_pct",
            "unit": "%",
            "phase1": float(p1_flow["rmse_reduction_pct"]),
            "phase2_sva": float(p2_flow["rmse_reduction_pct"]),
            "interpretation": "SVA improves both prior and posterior flow behavior.",
        },
        {
            "metric": "prediction_prior_mean_std",
            "unit": "m",
            "phase1": float(p1_pred["prior_std"].mean()),
            "phase2_sva": float(p2_pred["prior_std"].mean()),
            "interpretation": "SVA prior prediction spread is narrower because conceptual information constrains the prior.",
        },
        {
            "metric": "prediction_posterior_mean_std",
            "unit": "m",
            "phase1": float(p1_pred["posterior_std"].mean()),
            "phase2_sva": float(p2_pred["posterior_std"].mean()),
            "interpretation": "Posterior prediction uncertainty is similar between approaches.",
        },
        {
            "metric": "prediction_uncertainty_reduction_pct",
            "unit": "%",
            "phase1": float(p1_pred["uncertainty_reduction_pct"].mean()),
            "phase2_sva": float(p2_pred["uncertainty_reduction_pct"].mean()),
            "interpretation": "Lower reduction percentage in SVA reflects a more informed prior, not poorer performance.",
        },
    ]

    comparison = pd.DataFrame(records)
    comparison["phase2_minus_phase1"] = comparison["phase2_sva"] - comparison["phase1"]

    return comparison


def plot_fit_rmse(project_root: Path, comparison: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    items = comparison[
        comparison["metric"].isin(
            [
                "head_prior_rmse",
                "head_posterior_rmse",
                "flow_prior_error",
                "flow_posterior_error",
            ]
        )
    ].copy()

    labels = items["metric"].tolist()
    x = np.arange(len(items))
    width = 0.38

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, items["phase1"], width=width, label="Phase 1")
    plt.bar(x + width / 2, items["phase2_sva"], width=width, label="Phase 2 SVA")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("RMSE / Error")
    plt.title("Phase 1 vs Phase 2 SVA | Fit Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase1_vs_phase2_fit_rmse.png", dpi=220)
    plt.close()


def plot_prediction_std(project_root: Path, comparison: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    items = comparison[
        comparison["metric"].isin(
            [
                "prediction_prior_mean_std",
                "prediction_posterior_mean_std",
            ]
        )
    ].copy()

    labels = ["Prior std", "Posterior std"]
    x = np.arange(len(items))
    width = 0.38

    plt.figure(figsize=(7, 5))
    plt.bar(x - width / 2, items["phase1"], width=width, label="Phase 1")
    plt.bar(x + width / 2, items["phase2_sva"], width=width, label="Phase 2 SVA")
    plt.xticks(x, labels)
    plt.ylabel("Mean prediction std (m)")
    plt.title("Phase 1 vs Phase 2 SVA | Prediction Uncertainty")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase1_vs_phase2_prediction_std.png", dpi=220)
    plt.close()


def plot_reduction_pct(project_root: Path, comparison: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    items = comparison[
        comparison["metric"].isin(
            [
                "head_rmse_reduction_pct",
                "flow_error_reduction_pct",
                "prediction_uncertainty_reduction_pct",
            ]
        )
    ].copy()

    labels = ["Head fit", "Flow fit", "Prediction uncertainty"]
    x = np.arange(len(items))
    width = 0.38

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, items["phase1"], width=width, label="Phase 1")
    plt.bar(x + width / 2, items["phase2_sva"], width=width, label="Phase 2 SVA")
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel("Reduction (%)")
    plt.ylim(0, 105)
    plt.title("Phase 1 vs Phase 2 SVA | Reduction Percentages")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase1_vs_phase2_reduction_pct.png", dpi=220)
    plt.close()


def write_markdown_report(project_root: Path, comparison: pd.DataFrame, data: dict) -> None:
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    p1_head_post = comparison.loc[
        comparison["metric"] == "head_posterior_rmse", "phase1"
    ].iloc[0]

    p2_head_post = comparison.loc[
        comparison["metric"] == "head_posterior_rmse", "phase2_sva"
    ].iloc[0]

    p1_flow_post = comparison.loc[
        comparison["metric"] == "flow_posterior_error", "phase1"
    ].iloc[0]

    p2_flow_post = comparison.loc[
        comparison["metric"] == "flow_posterior_error", "phase2_sva"
    ].iloc[0]

    p1_pred_prior = comparison.loc[
        comparison["metric"] == "prediction_prior_mean_std", "phase1"
    ].iloc[0]

    p2_pred_prior = comparison.loc[
        comparison["metric"] == "prediction_prior_mean_std", "phase2_sva"
    ].iloc[0]

    p1_pred_post = comparison.loc[
        comparison["metric"] == "prediction_posterior_mean_std", "phase1"
    ].iloc[0]

    p2_pred_post = comparison.loc[
        comparison["metric"] == "prediction_posterior_mean_std", "phase2_sva"
    ].iloc[0]

    p1_pred_red = comparison.loc[
        comparison["metric"] == "prediction_uncertainty_reduction_pct", "phase1"
    ].iloc[0]

    p2_pred_red = comparison.loc[
        comparison["metric"] == "prediction_uncertainty_reduction_pct", "phase2_sva"
    ].iloc[0]

    lines = []

    lines.append("# Demo-04 Phase 2 SVA Technical Summary")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "Phase 2 extends the Phase 1 pilot-point uncertainty workflow by introducing "
        "conceptual-point based spatially variable prior statistics and simplified "
        "non-stationary geostatistical realizations."
    )
    lines.append("")
    lines.append("The key conceptual chain is:")
    lines.append("")
    lines.append("```text")
    lines.append("Conceptual points")
    lines.append("→ spatially variable mean / standard deviation / correlation scale fields")
    lines.append("→ non-stationary Kh and Kvmul realizations")
    lines.append("→ pilot-point log10 multiplier ensemble")
    lines.append("→ PESTPP-IES posterior ensemble")
    lines.append("```")
    lines.append("")
    lines.append("## Main Interpretation")
    lines.append("")
    lines.append(
        "The SVA prior is more informed than the Phase 1 independent prior. "
        "Therefore, some percentage reductions are smaller in Phase 2 because the "
        "starting uncertainty is already reduced before history matching."
    )
    lines.append("")
    lines.append("This should not be interpreted as poorer performance. The relevant comparison is:")
    lines.append("")
    lines.append("- Whether the prior is geologically more credible")
    lines.append("- Whether posterior calibration fit improves")
    lines.append("- Whether posterior prediction uncertainty remains acceptably low")
    lines.append("")
    lines.append("## Key Results")
    lines.append("")
    lines.append("| Metric | Phase 1 | Phase 2 SVA | Comment |")
    lines.append("|---|---:|---:|---|")
    lines.append(
        f"| Head posterior RMSE | {p1_head_post:.4f} m | {p2_head_post:.4f} m | "
        "SVA improves head fit |"
    )
    lines.append(
        f"| Flow posterior error | {p1_flow_post:.2f} m3/day | {p2_flow_post:.2f} m3/day | "
        "SVA strongly improves flow fit |"
    )
    lines.append(
        f"| Prediction prior mean std | {p1_pred_prior:.4f} m | {p2_pred_prior:.4f} m | "
        "SVA prior is narrower / more informed |"
    )
    lines.append(
        f"| Prediction posterior mean std | {p1_pred_post:.4f} m | {p2_pred_post:.4f} m | "
        "Posterior prediction uncertainty is similar |"
    )
    lines.append(
        f"| Prediction uncertainty reduction | {p1_pred_red:.2f}% | {p2_pred_red:.2f}% | "
        "Lower percentage due to narrower SVA prior |"
    )
    lines.append("")
    lines.append("## Technical Conclusion")
    lines.append("")
    lines.append(
        "Phase 2 demonstrates that conceptual geological information can be translated "
        "into spatially variable prior statistics and used to build a more structured "
        "prior parameter ensemble. Compared with Phase 1, the SVA prior starts closer "
        "to the synthetic truth, especially for flow behavior, and produces an improved "
        "posterior calibration fit."
    )
    lines.append("")
    lines.append(
        "The posterior prediction standard deviation remains close to the Phase 1 result. "
        "However, Phase 2 reaches this result from a more defensible prior model, because "
        "the uncertainty is conditioned by conceptual hydrogeological regions, expected "
        "hydraulic properties, and non-stationary correlation scales."
    )
    lines.append("")
    lines.append("## Recommended Figures")
    lines.append("")
    lines.append("- `report/figures/demo04_phase1_vs_phase2_fit_rmse.png`")
    lines.append("- `report/figures/demo04_phase1_vs_phase2_prediction_std.png`")
    lines.append("- `report/figures/demo04_phase1_vs_phase2_reduction_pct.png`")
    lines.append("- `model/figures/phase2_sva/ies_sva_phi_progress.png`")
    lines.append("- `model/figures/phase2_sva/ies_sva_prediction_uncertainty_intervals.png`")
    lines.append("")
    lines.append("## Next Development Step")
    lines.append("")
    lines.append(
        "The next phase should improve the non-stationary geostatistical treatment by "
        "making structural anisotropy more explicitly geometry-following. This includes "
        "structure-parallel bearing, local dip/rake handling, and potentially a cleaner "
        "separation between host-rock, regolith and structural-zone covariance models."
    )
    lines.append("")

    out_path = report_dir / "demo04_phase2_sva_technical_summary.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    project_root = get_project_root()

    print("\nDemo-04 | Step 08b: Phase 2 SVA technical report")
    print(f"Project root: {project_root}")

    data = load_inputs(project_root)
    comparison = build_key_comparison(data)

    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = report_dir / "demo04_phase1_vs_phase2_key_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    plot_fit_rmse(project_root, comparison)
    plot_prediction_std(project_root, comparison)
    plot_reduction_pct(project_root, comparison)
    write_markdown_report(project_root, comparison, data)

    print("\nPhase 2 raporu olusturuldu.")

    print("\nAna karsilastirma:")
    print(comparison.to_string(index=False))

    print("\nCikti dosyalari:")
    print("  report/demo04_phase2_sva_technical_summary.md")
    print("  report/demo04_phase1_vs_phase2_key_comparison.csv")
    print("  report/figures/demo04_phase1_vs_phase2_fit_rmse.png")
    print("  report/figures/demo04_phase1_vs_phase2_prediction_std.png")
    print("  report/figures/demo04_phase1_vs_phase2_reduction_pct.png")


if __name__ == "__main__":
    main()