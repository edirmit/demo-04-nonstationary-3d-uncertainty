"""
09_finalize_demo04_package.py

Demo-04 | Final Package / README / Closeout

Bu script:
1. Final Phase 1-2-3 metriklerini okur.
2. README.md dosyası üretir.
3. Final closeout markdown dosyası üretir.
4. Proje çıktı envanteri üretir.
5. Sunum/LinkedIn/rapor için önerilen figür listesini yazar.

Çıktılar:
- README.md
- report/demo04_v1_closeout_summary.md
- report/demo04_v1_output_inventory.csv
- report/demo04_recommended_figures.txt
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Gerekli dosya bulunamadi: {path}")

    return pd.read_csv(path)


def collect_inventory(project_root: Path) -> pd.DataFrame:
    include_dirs = [
        project_root / "config",
        project_root / "data" / "processed",
        project_root / "model" / "figures",
        project_root / "pest" / "ies",
        project_root / "pest" / "ies_sva",
        project_root / "pest" / "ies_sf",
        project_root / "report",
        project_root / "scripts",
    ]

    records = []

    for base_dir in include_dirs:
        if not base_dir.exists():
            continue

        for path in base_dir.rglob("*"):
            if path.is_file():
                rel = path.relative_to(project_root)

                records.append(
                    {
                        "relative_path": str(rel).replace("\\", "/"),
                        "file_name": path.name,
                        "extension": path.suffix.lower(),
                        "size_kb": round(path.stat().st_size / 1024.0, 2),
                    }
                )

    return pd.DataFrame(records).sort_values("relative_path")


def get_phase_row(metrics: pd.DataFrame, phase: str) -> pd.Series:
    match = metrics[metrics["phase"] == phase]

    if match.empty:
        raise ValueError(f"{phase} bulunamadi.")

    return match.iloc[0]



def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Tabulate paketine ihtiyaç duymadan basit markdown tablo üretir."""

    df2 = df.copy()

    for col in df2.columns:
        if pd.api.types.is_float_dtype(df2[col]):
            df2[col] = df2[col].map(lambda x: f"{x:.6g}" if pd.notna(x) else "")
        else:
            df2[col] = df2[col].astype(str)

    headers = list(df2.columns)
    rows = df2.values.tolist()

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")

    return "\n".join(lines)

def write_readme(project_root: Path, metrics: pd.DataFrame) -> None:
    p1 = get_phase_row(metrics, "Phase 1")
    p2 = get_phase_row(metrics, "Phase 2")
    p3 = get_phase_row(metrics, "Phase 3")

    lines = []

    lines.append("# Demo-04 — Non-Stationary 3D Uncertainty Workflow")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append(
        "This project is a synthetic MODFLOW 6 + FloPy + PESTPP-IES demonstration "
        "for groundwater model history matching and prediction uncertainty analysis."
    )
    lines.append("")
    lines.append("The workflow was developed in three phases:")
    lines.append("")
    lines.append("1. **Phase 1:** independent pilot-point prior ensemble.")
    lines.append("2. **Phase 2:** conceptual-point based spatially variable prior statistics.")
    lines.append("3. **Phase 3:** structure-following anisotropy and component-based structural control.")
    lines.append("")
    lines.append("## Technical Scope")
    lines.append("")
    lines.append("- Synthetic 3D MODFLOW 6 groundwater flow model")
    lines.append("- FloPy-based model construction")
    lines.append("- Pilot-point parameterization")
    lines.append("- Prior ensemble generation")
    lines.append("- PESTPP-IES ensemble smoother history matching")
    lines.append("- Prediction uncertainty analysis")
    lines.append("- Conceptual-point based spatially variable prior fields")
    lines.append("- Structure-following anisotropy fields")
    lines.append("")
    lines.append("## Final Key Results")
    lines.append("")
    lines.append("| Metric | Phase 1 | Phase 2 SVA | Phase 3 Structure-following |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Head prior RMSE (m) | {p1['head_prior_rmse_m']:.4f} | "
        f"{p2['head_prior_rmse_m']:.4f} | {p3['head_prior_rmse_m']:.4f} |"
    )
    lines.append(
        f"| Head posterior RMSE (m) | {p1['head_posterior_rmse_m']:.4f} | "
        f"{p2['head_posterior_rmse_m']:.4f} | {p3['head_posterior_rmse_m']:.4f} |"
    )
    lines.append(
        f"| Flow prior error (m3/day) | {p1['flow_prior_error_m3d']:.2f} | "
        f"{p2['flow_prior_error_m3d']:.2f} | {p3['flow_prior_error_m3d']:.2f} |"
    )
    lines.append(
        f"| Flow posterior error (m3/day) | {p1['flow_posterior_error_m3d']:.2f} | "
        f"{p2['flow_posterior_error_m3d']:.2f} | {p3['flow_posterior_error_m3d']:.2f} |"
    )
    lines.append(
        f"| Prediction prior mean std (m) | {p1['prediction_prior_mean_std_m']:.4f} | "
        f"{p2['prediction_prior_mean_std_m']:.4f} | {p3['prediction_prior_mean_std_m']:.4f} |"
    )
    lines.append(
        f"| Prediction posterior mean std (m) | {p1['prediction_posterior_mean_std_m']:.4f} | "
        f"{p2['prediction_posterior_mean_std_m']:.4f} | {p3['prediction_posterior_mean_std_m']:.4f} |"
    )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "Phase 2 produced the most balanced numerical performance in this synthetic case. "
        "It strongly improved flow fit and maintained low posterior prediction uncertainty."
    )
    lines.append("")
    lines.append(
        "Phase 3 produced the most geologically structured prior. It improved prior head fit "
        "and added explicit structure-following anisotropy, but it requires further tuning "
        "of structural correlation scales and influence distance."
    )
    lines.append("")
    lines.append("## Main Reports")
    lines.append("")
    lines.append("- `report/demo04_phase1_technical_summary.md`")
    lines.append("- `report/demo04_phase2_sva_technical_summary.md`")
    lines.append("- `report/demo04_phase3_final_technical_summary.md`")
    lines.append("- `report/demo04_v1_closeout_summary.md`")
    lines.append("")
    lines.append("## Recommended Figures")
    lines.append("")
    lines.append("- `report/figures/demo04_phase123_head_rmse.png`")
    lines.append("- `report/figures/demo04_phase123_flow_error.png`")
    lines.append("- `report/figures/demo04_phase123_prediction_std.png`")
    lines.append("- `report/figures/demo04_phase123_reduction_percentages.png`")
    lines.append("- `model/figures/phase2_sva/ies_sva_phi_progress.png`")
    lines.append("- `model/figures/phase3_structure_following/ies_sf_phi_progress.png`")
    lines.append("")
    lines.append("## Status")
    lines.append("")
    lines.append("**Demo-04 v1.0 is technically complete.**")
    lines.append("")

    (project_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_closeout(project_root: Path, metrics: pd.DataFrame) -> None:
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    lines = []

    lines.append("# Demo-04 v1.0 Closeout Summary")
    lines.append("")
    lines.append("## Completed Work")
    lines.append("")
    lines.append("- MODFLOW 6 synthetic 3D model established.")
    lines.append("- Synthetic observation and prediction datasets generated.")
    lines.append("- Pilot-point parameterization created.")
    lines.append("- Phase 1 independent prior IES completed.")
    lines.append("- Phase 2 conceptual-point SVA prior IES completed.")
    lines.append("- Phase 3 structure-following prior IES completed.")
    lines.append("- Final Phase 1-2-3 comparison completed.")
    lines.append("")
    lines.append("## Final Conclusion")
    lines.append("")
    lines.append(
        "The demo successfully demonstrates a progression from a simple independent "
        "pilot-point prior toward conceptual and structurally informed prior ensembles. "
        "Phase 2 SVA provides the best balanced result for this synthetic example, while "
        "Phase 3 provides a stronger geological framework for future development."
    )
    lines.append("")
    lines.append("## Recommended Next Step")
    lines.append("")
    lines.append(
        "The next step should be communication-oriented: convert the technical results "
        "into a clean README, LinkedIn article, and/or presentation deck."
    )
    lines.append("")
    lines.append("## Final Metrics")
    lines.append("")
    lines.append(dataframe_to_markdown(metrics))
    lines.append("")

    (report_dir / "demo04_v1_closeout_summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_recommended_figures(project_root: Path) -> None:
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    figures = [
        "report/figures/demo04_phase123_head_rmse.png",
        "report/figures/demo04_phase123_flow_error.png",
        "report/figures/demo04_phase123_prediction_std.png",
        "report/figures/demo04_phase123_reduction_percentages.png",
        "model/figures/phase2_sva/ies_sva_phi_progress.png",
        "model/figures/phase2_sva/ies_sva_prediction_uncertainty_intervals.png",
        "model/figures/phase3_structure_following/ies_sf_phi_progress.png",
        "model/figures/phase3_structure_following/ies_sf_prediction_uncertainty_intervals.png",
        "model/figures/phase3_structure_following/phase3_sf_real_001_kh_layer_04.png",
    ]

    lines = []
    lines.append("Demo-04 Recommended Figures")
    lines.append("=" * 35)
    lines.append("")

    for idx, fig in enumerate(figures, start=1):
        lines.append(f"{idx}. {fig}")

    lines.append("")

    (report_dir / "demo04_recommended_figures.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    project_root = get_project_root()
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = report_dir / "demo04_phase123_final_key_metrics.csv"

    metrics = read_required_csv(metrics_path)

    inventory = collect_inventory(project_root)
    inventory.to_csv(report_dir / "demo04_v1_output_inventory.csv", index=False)

    write_readme(project_root, metrics)
    write_closeout(project_root, metrics)
    write_recommended_figures(project_root)

    print("\nDemo-04 v1.0 paketleme tamamlandi.")
    print("")
    print("Olusan dosyalar:")
    print("  README.md")
    print("  report/demo04_v1_closeout_summary.md")
    print("  report/demo04_v1_output_inventory.csv")
    print("  report/demo04_recommended_figures.txt")
    print("")
    print("Sonraki adim onerisi:")
    print("  1) LinkedIn teknik makalesi")
    print("  2) PowerPoint sunum")
    print("  3) GitHub README temizleme")
    print("  4) Kisa demo videosu akisi")


if __name__ == "__main__":
    main()