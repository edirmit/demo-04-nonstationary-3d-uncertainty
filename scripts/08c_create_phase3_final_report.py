"""
08c_create_phase3_final_report.py

Demo-04 | Phase 3 Final Technical Report

Bu script:
1. Phase 1, Phase 2 SVA ve Phase 3 structure-following sonuçlarını okur.
2. Üç yaklaşımı teknik olarak karşılaştırır.
3. Final markdown raporu üretir.
4. Final comparison CSV dosyası üretir.
5. Rapor için temiz özet grafikler üretir.

Çıktılar:
- report/demo04_phase3_final_technical_summary.md
- report/demo04_phase123_final_key_metrics.csv
- report/figures/demo04_phase123_head_rmse.png
- report/figures/demo04_phase123_flow_error.png
- report/figures/demo04_phase123_prediction_std.png
- report/figures/demo04_phase123_reduction_percentages.png
"""

from __future__ import annotations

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
        "phase3_fit": read_csv_required(processed / "ies_sf_fit_by_group_summary.csv"),
        "phase3_pred": read_csv_required(processed / "ies_sf_prediction_uncertainty_summary.csv"),
        "phase123": read_csv_required(processed / "phase1_phase2_phase3_comparison.csv"),
    }

    return data


def get_group_row(fit_df: pd.DataFrame, group: str) -> pd.Series:
    match = fit_df[fit_df["obgnme"].astype(str) == group]

    if match.empty:
        raise ValueError(f"{group} grubu bulunamadi.")

    return match.iloc[0]


def build_final_metrics(data: dict) -> pd.DataFrame:
    records = []

    phase_info = [
        (
            "Phase 1",
            "Independent pilot-point prior",
            data["phase1_fit"],
            data["phase1_pred"],
            "Broad independent prior. High flexibility, high starting uncertainty.",
        ),
        (
            "Phase 2",
            "Conceptual-point SVA prior",
            data["phase2_fit"],
            data["phase2_pred"],
            "Spatially variable prior statistics from conceptual points.",
        ),
        (
            "Phase 3",
            "Structure-following prior",
            data["phase3_fit"],
            data["phase3_pred"],
            "Structure-oriented anisotropy and component-based structural control.",
        ),
    ]

    for phase, method, fit_df, pred_df, note in phase_info:
        head = get_group_row(fit_df, "head_obs")
        flow = get_group_row(fit_df, "flow_obs")

        records.append(
            {
                "phase": phase,
                "method": method,
                "head_prior_rmse_m": float(head["prior_rmse"]),
                "head_posterior_rmse_m": float(head["posterior_rmse"]),
                "head_rmse_reduction_pct": float(head["rmse_reduction_pct"]),
                "flow_prior_error_m3d": float(flow["prior_rmse"]),
                "flow_posterior_error_m3d": float(flow["posterior_rmse"]),
                "flow_error_reduction_pct": float(flow["rmse_reduction_pct"]),
                "prediction_prior_mean_std_m": float(pred_df["prior_std"].mean()),
                "prediction_posterior_mean_std_m": float(pred_df["posterior_std"].mean()),
                "prediction_uncertainty_reduction_pct": float(
                    pred_df["uncertainty_reduction_pct"].mean()
                ),
                "note": note,
            }
        )

    return pd.DataFrame(records)


def plot_head_rmse(project_root: Path, metrics: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(metrics))
    width = 0.38

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, metrics["head_prior_rmse_m"], width=width, label="Prior")
    plt.bar(x + width / 2, metrics["head_posterior_rmse_m"], width=width, label="Posterior")
    plt.xticks(x, metrics["phase"])
    plt.ylabel("Head RMSE (m)")
    plt.title("Head Observation Fit | Prior vs Posterior")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase123_head_rmse.png", dpi=220)
    plt.close()


def plot_flow_error(project_root: Path, metrics: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(metrics))
    width = 0.38

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, metrics["flow_prior_error_m3d"], width=width, label="Prior")
    plt.bar(x + width / 2, metrics["flow_posterior_error_m3d"], width=width, label="Posterior")
    plt.xticks(x, metrics["phase"])
    plt.ylabel("Flow error (m3/day)")
    plt.title("Drain / Pit Flow Fit | Prior vs Posterior")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase123_flow_error.png", dpi=220)
    plt.close()


def plot_prediction_std(project_root: Path, metrics: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(metrics))
    width = 0.38

    plt.figure(figsize=(8, 5))
    plt.bar(
        x - width / 2,
        metrics["prediction_prior_mean_std_m"],
        width=width,
        label="Prior",
    )
    plt.bar(
        x + width / 2,
        metrics["prediction_posterior_mean_std_m"],
        width=width,
        label="Posterior",
    )
    plt.xticks(x, metrics["phase"])
    plt.ylabel("Mean prediction std (m)")
    plt.title("Prediction Uncertainty | Prior vs Posterior")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase123_prediction_std.png", dpi=220)
    plt.close()


def plot_reduction_percentages(project_root: Path, metrics: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(metrics))
    width = 0.25

    plt.figure(figsize=(10, 5))
    plt.bar(
        x - width,
        metrics["head_rmse_reduction_pct"],
        width=width,
        label="Head RMSE reduction",
    )
    plt.bar(
        x,
        metrics["flow_error_reduction_pct"],
        width=width,
        label="Flow error reduction",
    )
    plt.bar(
        x + width,
        metrics["prediction_uncertainty_reduction_pct"],
        width=width,
        label="Prediction uncertainty reduction",
    )
    plt.xticks(x, metrics["phase"])
    plt.ylabel("Reduction (%)")
    plt.ylim(0, 105)
    plt.title("Reduction Percentages by Phase")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase123_reduction_percentages.png", dpi=220)
    plt.close()


def write_markdown_report(project_root: Path, metrics: pd.DataFrame) -> None:
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    p1 = metrics[metrics["phase"] == "Phase 1"].iloc[0]
    p2 = metrics[metrics["phase"] == "Phase 2"].iloc[0]
    p3 = metrics[metrics["phase"] == "Phase 3"].iloc[0]

    # Basit karar metrikleri
    best_head_prior = metrics.loc[metrics["head_prior_rmse_m"].idxmin()]
    best_head_post = metrics.loc[metrics["head_posterior_rmse_m"].idxmin()]
    best_flow_post = metrics.loc[metrics["flow_posterior_error_m3d"].idxmin()]
    best_pred_post = metrics.loc[metrics["prediction_posterior_mean_std_m"].idxmin()]

    lines = []

    lines.append("# Demo-04 Final Technical Summary")
    lines.append("")
    lines.append("## Title")
    lines.append("")
    lines.append(
        "MODFLOW 6 + FloPy + PESTPP-IES demonstration of uncertainty analysis, "
        "conceptual-point based prior construction and structure-following anisotropy."
    )
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append(
        "This demo was developed to show how a groundwater model uncertainty workflow "
        "can evolve from a simple independent pilot-point prior toward a more "
        "hydrogeologically informed prior structure."
    )
    lines.append("")
    lines.append("The workflow was implemented in three phases:")
    lines.append("")
    lines.append("1. **Phase 1:** independent pilot-point prior ensemble.")
    lines.append("2. **Phase 2:** conceptual-point based spatially variable prior statistics.")
    lines.append("3. **Phase 3:** structure-following anisotropy and component-based structural control.")
    lines.append("")
    lines.append("## Conceptual Development")
    lines.append("")
    lines.append("### Phase 1")
    lines.append("")
    lines.append(
        "Phase 1 used a broad pilot-point multiplier ensemble. This provided high "
        "flexibility and strong uncertainty reduction, but the prior was relatively "
        "generic and weakly tied to conceptual hydrogeology."
    )
    lines.append("")
    lines.append("### Phase 2")
    lines.append("")
    lines.append(
        "Phase 2 introduced conceptual points. These points defined expected Kh, "
        "expected Kvmul, standard deviations and correlation scales for regolith, "
        "host rock and structural zones. These conceptual values were interpolated "
        "to the full 3D grid to create spatially variable prior statistics."
    )
    lines.append("")
    lines.append("### Phase 3")
    lines.append("")
    lines.append(
        "Phase 3 added structure-following anisotropy. Structural cells were grouped "
        "into components, and each component was assigned a local bearing based on "
        "its geometry. This allowed the prior covariance structure to align with "
        "the interpreted structural zones rather than using only generic regional "
        "anisotropy."
    )
    lines.append("")
    lines.append("## Key Numerical Results")
    lines.append("")
    lines.append("| Metric | Phase 1 | Phase 2 SVA | Phase 3 Structure-following |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Head prior RMSE | {p1['head_prior_rmse_m']:.4f} m | "
        f"{p2['head_prior_rmse_m']:.4f} m | "
        f"{p3['head_prior_rmse_m']:.4f} m |"
    )
    lines.append(
        f"| Head posterior RMSE | {p1['head_posterior_rmse_m']:.4f} m | "
        f"{p2['head_posterior_rmse_m']:.4f} m | "
        f"{p3['head_posterior_rmse_m']:.4f} m |"
    )
    lines.append(
        f"| Flow prior error | {p1['flow_prior_error_m3d']:.2f} m3/day | "
        f"{p2['flow_prior_error_m3d']:.2f} m3/day | "
        f"{p3['flow_prior_error_m3d']:.2f} m3/day |"
    )
    lines.append(
        f"| Flow posterior error | {p1['flow_posterior_error_m3d']:.2f} m3/day | "
        f"{p2['flow_posterior_error_m3d']:.2f} m3/day | "
        f"{p3['flow_posterior_error_m3d']:.2f} m3/day |"
    )
    lines.append(
        f"| Prediction prior mean std | {p1['prediction_prior_mean_std_m']:.4f} m | "
        f"{p2['prediction_prior_mean_std_m']:.4f} m | "
        f"{p3['prediction_prior_mean_std_m']:.4f} m |"
    )
    lines.append(
        f"| Prediction posterior mean std | {p1['prediction_posterior_mean_std_m']:.4f} m | "
        f"{p2['prediction_posterior_mean_std_m']:.4f} m | "
        f"{p3['prediction_posterior_mean_std_m']:.4f} m |"
    )
    lines.append(
        f"| Prediction uncertainty reduction | "
        f"{p1['prediction_uncertainty_reduction_pct']:.2f}% | "
        f"{p2['prediction_uncertainty_reduction_pct']:.2f}% | "
        f"{p3['prediction_uncertainty_reduction_pct']:.2f}% |"
    )
    lines.append("")
    lines.append("## Main Findings")
    lines.append("")
    lines.append(
        f"- The best head prior fit was obtained by **{best_head_prior['phase']}**, "
        f"with prior head RMSE of {best_head_prior['head_prior_rmse_m']:.4f} m."
    )
    lines.append(
        f"- The best posterior head fit was obtained by **{best_head_post['phase']}**, "
        f"with posterior head RMSE of {best_head_post['head_posterior_rmse_m']:.4f} m."
    )
    lines.append(
        f"- The best posterior flow fit was obtained by **{best_flow_post['phase']}**, "
        f"with posterior flow error of {best_flow_post['flow_posterior_error_m3d']:.2f} m3/day."
    )
    lines.append(
        f"- The lowest posterior prediction spread was obtained by **{best_pred_post['phase']}**, "
        f"with mean posterior prediction std of {best_pred_post['prediction_posterior_mean_std_m']:.4f} m."
    )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "Phase 1 produced strong uncertainty reduction because it started from a broad "
        "and relatively unconstrained prior. This makes the percentage reduction large, "
        "but the prior itself is less hydrogeologically informed."
    )
    lines.append("")
    lines.append(
        "Phase 2 produced the best overall numerical behavior in this synthetic case. "
        "It strongly improved the flow fit and kept posterior prediction uncertainty low. "
        "This indicates that conceptual-point based spatially variable prior statistics "
        "are a robust and practical step beyond independent pilot-point uncertainty."
    )
    lines.append("")
    lines.append(
        "Phase 3 produced the most geologically structured prior. The structure-following "
        "prior started with the best head prior RMSE, showing that structural orientation "
        "helped the initial head field. However, the posterior flow fit and prediction "
        "spread were slightly worse than Phase 2. This suggests that the current "
        "structure-following covariance model is hydrogeologically meaningful but needs "
        "further tuning."
    )
    lines.append("")
    lines.append("## Practical Conclusion")
    lines.append("")
    lines.append(
        "For this demo, the most balanced workflow is Phase 2 SVA. It provides a clear "
        "conceptual link between hydrogeological interpretation and prior uncertainty, "
        "while retaining enough flexibility for PESTPP-IES to achieve strong calibration "
        "and prediction performance."
    )
    lines.append("")
    lines.append(
        "Phase 3 should not be discarded. It is a more advanced and defensible framework "
        "for structurally controlled aquifers, but it requires tuning of correlation "
        "lengths, influence decay, structural-zone variance and possibly component "
        "connectivity across layers."
    )
    lines.append("")
    lines.append("## Recommended Next Improvements")
    lines.append("")
    lines.append("1. Tune structure influence decay distance.")
    lines.append("2. Test alternative structure-parallel `ahmax` and structure-normal `ahmin` values.")
    lines.append("3. Connect structural components vertically where they represent the same interpreted fault or fracture zone.")
    lines.append("4. Compare prediction distributions, not only posterior RMSE.")
    lines.append("5. Add DSI or PEST_HP as advanced uncertainty workflows.")
    lines.append("")
    lines.append("## Recommended Figures")
    lines.append("")
    lines.append("- `report/figures/demo04_phase123_head_rmse.png`")
    lines.append("- `report/figures/demo04_phase123_flow_error.png`")
    lines.append("- `report/figures/demo04_phase123_prediction_std.png`")
    lines.append("- `report/figures/demo04_phase123_reduction_percentages.png`")
    lines.append("- `model/figures/phase3_structure_following/phase1_phase2_phase3_metric_comparison.png`")
    lines.append("")

    out_path = report_dir / "demo04_phase3_final_technical_summary.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    project_root = get_project_root()

    print("\nDemo-04 | Step 08c: Phase 3 final technical report")
    print(f"Project root: {project_root}")

    data = load_inputs(project_root)
    metrics = build_final_metrics(data)

    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = report_dir / "demo04_phase123_final_key_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    plot_head_rmse(project_root, metrics)
    plot_flow_error(project_root, metrics)
    plot_prediction_std(project_root, metrics)
    plot_reduction_percentages(project_root, metrics)

    write_markdown_report(project_root, metrics)

    print("\nPhase 3 final raporu olusturuldu.")

    print("\nFinal key metrics:")
    print(metrics.to_string(index=False))

    print("\nCikti dosyalari:")
    print("  report/demo04_phase3_final_technical_summary.md")
    print("  report/demo04_phase123_final_key_metrics.csv")
    print("  report/figures/demo04_phase123_head_rmse.png")
    print("  report/figures/demo04_phase123_flow_error.png")
    print("  report/figures/demo04_phase123_prediction_std.png")
    print("  report/figures/demo04_phase123_reduction_percentages.png")


if __name__ == "__main__":
    main()