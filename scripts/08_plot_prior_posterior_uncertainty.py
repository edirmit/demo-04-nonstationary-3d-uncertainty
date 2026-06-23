"""
08_plot_prior_posterior_uncertainty.py

Demo-04 | Faz 1 Final Özet

Bu script:
1. Step 07 ve Step 07b çıktılarını okur.
2. Head fit, flow fit ve prediction uncertainty sonuçlarını özetler.
3. Prior/posterior prediction belirsizliği için final grafikler üretir.
4. Posterior parameter ensemble dağılımlarını prior ile karşılaştırır.
5. Teknik özet markdown dosyası üretir.

Çıktılar:
- report/demo04_phase1_technical_summary.md
- report/demo04_phase1_key_results.csv
- report/figures/demo04_phase1_dashboard.png
- report/figures/demo04_fit_improvement_head_obs.png
- report/figures/demo04_fit_improvement_flow_obs.png
- report/figures/demo04_prediction_uncertainty_reduction.png
- report/figures/demo04_prediction_uncertainty_reduction_pct.png
- report/figures/demo04_prior_posterior_parameter_distribution.png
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


def find_last_iteration(ies_dir: Path) -> int:
    pattern = re.compile(r"demo04_ies\.(\d+)\.par\.csv$", re.IGNORECASE)

    iterations = []

    for path in ies_dir.glob("demo04_ies.*.par.csv"):
        match = pattern.search(path.name)

        if match:
            iterations.append(int(match.group(1)))

    if not iterations:
        raise FileNotFoundError(
            "Posterior parameter ensemble dosyalari bulunamadi: "
            "pest/ies/demo04_ies.<iter>.par.csv"
        )

    return max(iterations)


def read_ensemble(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    first_col = df.columns[0]

    if first_col.lower() in ["real_name", "realization", "name", "index", "unnamed: 0"]:
        df = df.set_index(first_col)
    else:
        if not first_col.lower().startswith(("kh", "kv")):
            df = df.set_index(first_col)

    df.columns = [str(c).lower() for c in df.columns]

    return df


def load_inputs(project_root: Path) -> dict:
    processed = project_root / "data" / "processed"
    ies_dir = project_root / "pest" / "ies"

    fit_by_group_path = processed / "ies_fit_by_group_summary.csv"
    pred_unc_path = processed / "ies_prediction_uncertainty_summary.csv"
    run_summary_path = processed / "ies_run_summary.json"
    par_bounds_path = processed / "pilot_point_parameter_bounds.csv"

    prior_par_path = ies_dir / "demo04_ies.0.par.csv"

    if not prior_par_path.exists():
        prior_par_path = project_root / "pest" / "prior_ensemble" / "demo04_prior_par_ensemble.csv"

    required = [
        fit_by_group_path,
        pred_unc_path,
        par_bounds_path,
        prior_par_path,
    ]

    missing = [p for p in required if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Gerekli dosyalar bulunamadi:\n"
            + "\n".join(str(p) for p in missing)
            + "\nOnce Step 07 ve Step 07b scriptlerini calistir."
        )

    last_iter = find_last_iteration(ies_dir)
    posterior_par_path = ies_dir / f"demo04_ies.{last_iter}.par.csv"

    if not posterior_par_path.exists():
        raise FileNotFoundError(f"Posterior ensemble bulunamadi: {posterior_par_path}")

    data = {
        "fit_by_group": pd.read_csv(fit_by_group_path),
        "prediction_uncertainty": pd.read_csv(pred_unc_path),
        "parameter_bounds": pd.read_csv(par_bounds_path),
        "prior_par": read_ensemble(prior_par_path),
        "posterior_par": read_ensemble(posterior_par_path),
        "last_iter": last_iter,
        "run_summary": {},
    }

    if run_summary_path.exists():
        with open(run_summary_path, "r", encoding="utf-8") as f:
            data["run_summary"] = json.load(f)

    return data


def make_key_results_table(data: dict) -> pd.DataFrame:
    fit = data["fit_by_group"]
    pred = data["prediction_uncertainty"]

    records = []

    for _, row in fit.iterrows():
        group_name = str(row["obgnme"])

        if group_name == "head_obs":
            unit = "m"
        elif group_name == "flow_obs":
            unit = "m3/day"
        else:
            unit = "-"

        records.append(
            {
                "metric_group": group_name,
                "metric": "RMSE",
                "prior": float(row["prior_rmse"]),
                "posterior": float(row["posterior_rmse"]),
                "reduction_pct": float(row["rmse_reduction_pct"]),
                "unit": unit,
            }
        )

    records.append(
        {
            "metric_group": "prediction_head",
            "metric": "mean_std",
            "prior": float(pred["prior_std"].mean()),
            "posterior": float(pred["posterior_std"].mean()),
            "reduction_pct": float(pred["uncertainty_reduction_pct"].mean()),
            "unit": "m",
        }
    )

    return pd.DataFrame(records)


def plot_dashboard(project_root: Path, key_results: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    labels = key_results["metric_group"].astype(str).tolist()
    reductions = key_results["reduction_pct"].astype(float).tolist()

    plt.figure(figsize=(9, 5))
    plt.bar(labels, reductions)
    plt.ylabel("Reduction (%)")
    plt.title("Demo-04 Phase 1 | History Matching and Prediction Uncertainty Reduction")
    plt.ylim(0, 100)

    for idx, value in enumerate(reductions):
        plt.text(idx, value + 1.5, f"{value:.1f}%", ha="center")

    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_phase1_dashboard.png", dpi=220)
    plt.close()


def plot_fit_improvement(project_root: Path, fit: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for _, row in fit.iterrows():
        group = str(row["obgnme"])
        prior = float(row["prior_rmse"])
        posterior = float(row["posterior_rmse"])

        if group == "head_obs":
            ylabel = "RMSE (m)"
        elif group == "flow_obs":
            ylabel = "Error / RMSE (m3/day)"
        else:
            ylabel = "RMSE"

        plt.figure(figsize=(6, 5))
        plt.bar(["Prior", "Posterior"], [prior, posterior])
        plt.ylabel(ylabel)
        plt.title(f"Fit Improvement - {group}")

        for idx, value in enumerate([prior, posterior]):
            plt.text(idx, value, f"{value:.3g}", ha="center", va="bottom")

        plt.tight_layout()
        plt.savefig(fig_dir / f"demo04_fit_improvement_{group}.png", dpi=220)
        plt.close()


def plot_prediction_uncertainty(project_root: Path, pred: pd.DataFrame) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pred.copy()
    df = df.sort_values("prediction")

    x = np.arange(len(df))
    width = 0.38

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, df["prior_std"], width=width, label="Prior std")
    plt.bar(x + width / 2, df["posterior_std"], width=width, label="Posterior std")
    plt.xticks(x, df["prediction"], rotation=45, ha="right")
    plt.ylabel("Prediction standard deviation (m)")
    plt.title("Prediction Uncertainty Reduction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_prediction_uncertainty_reduction.png", dpi=220)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(df["prediction"], df["uncertainty_reduction_pct"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Uncertainty reduction (%)")
    plt.title("Prediction-Specific Uncertainty Reduction")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(fig_dir / "demo04_prediction_uncertainty_reduction_pct.png", dpi=220)
    plt.close()


def plot_parameter_distributions(project_root: Path, data: dict) -> None:
    fig_dir = project_root / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    par_info = data["parameter_bounds"].copy()
    par_info["parnme"] = par_info["parnme"].astype(str).str.lower()

    prior = data["prior_par"]
    posterior = data["posterior_par"]

    common_cols = [c for c in prior.columns if c in posterior.columns]

    kh_names = set(
        par_info.loc[
            par_info["parameter_type"] == "kh_log10_multiplier",
            "parnme",
        ].astype(str)
    )

    kv_names = set(
        par_info.loc[
            par_info["parameter_type"] == "kvmul_log10_multiplier",
            "parnme",
        ].astype(str)
    )

    kh_cols = [c for c in common_cols if c in kh_names]
    kv_cols = [c for c in common_cols if c in kv_names]

    for cols, label, out_name in [
        (
            kh_cols,
            "Kh log10 multiplier",
            "demo04_prior_posterior_kh_parameter_distribution.png",
        ),
        (
            kv_cols,
            "Kvmul log10 multiplier",
            "demo04_prior_posterior_kvmul_parameter_distribution.png",
        ),
    ]:
        if not cols:
            continue

        prior_values = prior[cols].to_numpy(dtype=float).ravel()
        post_values = posterior[cols].to_numpy(dtype=float).ravel()

        prior_values = prior_values[np.isfinite(prior_values)]
        post_values = post_values[np.isfinite(post_values)]

        plt.figure(figsize=(8, 5))
        plt.hist(prior_values, bins=45, alpha=0.6, label="Prior")
        plt.hist(post_values, bins=45, alpha=0.6, label="Posterior")
        plt.xlabel(label)
        plt.ylabel("Frequency")
        plt.title(f"Prior vs Posterior Parameter Distribution - {label}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / out_name, dpi=220)
        plt.close()

    if common_cols:
        all_prior = prior[common_cols].to_numpy(dtype=float).ravel()
        all_post = posterior[common_cols].to_numpy(dtype=float).ravel()

        all_prior = all_prior[np.isfinite(all_prior)]
        all_post = all_post[np.isfinite(all_post)]

        plt.figure(figsize=(8, 5))
        plt.hist(all_prior, bins=50, alpha=0.6, label="Prior")
        plt.hist(all_post, bins=50, alpha=0.6, label="Posterior")
        plt.xlabel("Log10 multiplier parameter value")
        plt.ylabel("Frequency")
        plt.title("Prior vs Posterior Parameter Distribution")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "demo04_prior_posterior_parameter_distribution.png", dpi=220)
        plt.close()


def write_markdown_report(project_root: Path, data: dict, key_results: pd.DataFrame) -> None:
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    fit = data["fit_by_group"]
    pred = data["prediction_uncertainty"]
    par_info = data["parameter_bounds"]
    last_iter = data["last_iter"]

    head_row = fit[fit["obgnme"] == "head_obs"].iloc[0]
    flow_row = fit[fit["obgnme"] == "flow_obs"].iloc[0]

    n_kh = int((par_info["parameter_type"] == "kh_log10_multiplier").sum())
    n_kvmul = int((par_info["parameter_type"] == "kvmul_log10_multiplier").sum())
    n_par = int(len(par_info))

    if "pp_id" in par_info.columns:
        n_pp = int(par_info["pp_id"].nunique())
    else:
        n_pp = int(n_par / 2)

    mean_prior_std = float(pred["prior_std"].mean())
    mean_post_std = float(pred["posterior_std"].mean())
    mean_unc_red = float(pred["uncertainty_reduction_pct"].mean())
    min_unc_red = float(pred["uncertainty_reduction_pct"].min())
    max_unc_red = float(pred["uncertainty_reduction_pct"].max())

    lines = []

    lines.append("# Demo-04 Phase 1 Technical Summary")
    lines.append("")
    lines.append("## Project")
    lines.append("")
    lines.append("**Title:** Non-stationary 3D uncertainty concept demo using MODFLOW 6, FloPy and PESTPP-IES")
    lines.append("")
    lines.append(
        "This phase demonstrates a simplified but reproducible workflow for "
        "ensemble-based history matching and prediction uncertainty analysis "
        "in a structurally controlled 3D groundwater model."
    )
    lines.append("")
    lines.append("## Model Concept")
    lines.append("")
    lines.append("The synthetic model represents a 3D hydrogeological system with:")
    lines.append("")
    lines.append("- Host rock background hydraulic conductivity")
    lines.append("- Regolith / weathered upper layer")
    lines.append("- Two structural high-conductivity zones")
    lines.append("- Recharge")
    lines.append("- Constant-head regional boundaries")
    lines.append("- Pumping wells")
    lines.append("- Drain cells representing pit or gallery inflow")
    lines.append("")
    lines.append(
        "The model is intentionally synthetic. Its purpose is not site calibration, "
        "but workflow demonstration."
    )
    lines.append("")
    lines.append("## Parameterization")
    lines.append("")
    lines.append("The adjustable parameters are pilot-point based log10 multipliers:")
    lines.append("")
    lines.append("```text")
    lines.append("Kh_new    = Kh_base * 10 ** kh_log10_multiplier")
    lines.append("Kvmul_new = Kvmul_base * 10 ** kvmul_log10_multiplier")
    lines.append("Kv_new    = Kh_new * Kvmul_new")
    lines.append("```")
    lines.append("")
    lines.append("Total pilot points and parameters:")
    lines.append("")
    lines.append(f"- Pilot points: {n_pp}")
    lines.append(f"- Kh parameters: {n_kh}")
    lines.append(f"- Kvmul parameters: {n_kvmul}")
    lines.append(f"- Total adjustable parameters: {n_par}")
    lines.append("")
    lines.append("## PESTPP-IES Run")
    lines.append("")
    lines.append(f"- Final IES iteration: {last_iter}")
    lines.append(f"- Calibration observations: {int(fit['n'].sum())}")
    lines.append(f"- Prediction outputs: {len(pred)}")
    lines.append("")
    lines.append("## Calibration Fit Results")
    lines.append("")
    lines.append("### Head observations")
    lines.append("")
    lines.append("| Metric | Prior | Posterior | Reduction |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| RMSE | {float(head_row['prior_rmse']):.4f} m | "
        f"{float(head_row['posterior_rmse']):.4f} m | "
        f"{float(head_row['rmse_reduction_pct']):.2f}% |"
    )
    lines.append(
        f"| MAE | {float(head_row['prior_mae']):.4f} m | "
        f"{float(head_row['posterior_mae']):.4f} m | - |"
    )
    lines.append(
        f"| Bias | {float(head_row['prior_bias']):.4f} m | "
        f"{float(head_row['posterior_bias']):.4f} m | - |"
    )
    lines.append("")
    lines.append("### Drain / pit inflow observation")
    lines.append("")
    lines.append("| Metric | Prior | Posterior | Reduction |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| RMSE / absolute error | {float(flow_row['prior_rmse']):.2f} m3/day | "
        f"{float(flow_row['posterior_rmse']):.2f} m3/day | "
        f"{float(flow_row['rmse_reduction_pct']):.2f}% |"
    )
    lines.append("")
    lines.append("## Prediction Uncertainty Results")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Mean prior prediction std | {mean_prior_std:.4f} m |")
    lines.append(f"| Mean posterior prediction std | {mean_post_std:.4f} m |")
    lines.append(f"| Mean uncertainty reduction | {mean_unc_red:.2f}% |")
    lines.append(f"| Minimum prediction-specific reduction | {min_unc_red:.2f}% |")
    lines.append(f"| Maximum prediction-specific reduction | {max_unc_red:.2f}% |")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        f"The ensemble smoother substantially reduced both calibration mismatch and "
        f"prediction uncertainty. Head observation RMSE decreased from approximately "
        f"{float(head_row['prior_rmse']):.3f} m to "
        f"{float(head_row['posterior_rmse']):.3f} m."
    )
    lines.append("")
    lines.append(
        f"Mean prediction standard deviation decreased from "
        f"{mean_prior_std:.3f} m to {mean_post_std:.3f} m."
    )
    lines.append("")
    lines.append("This confirms that the workflow is functioning as intended:")
    lines.append("")
    lines.append("1. Prior parameter uncertainty is propagated through the MODFLOW 6 model.")
    lines.append("2. Synthetic observations constrain the ensemble.")
    lines.append("3. PESTPP-IES updates the parameter ensemble.")
    lines.append("4. Posterior prediction uncertainty is lower than prior prediction uncertainty.")
    lines.append("5. Prediction points retain zero weight and are therefore evaluated as true predictions.")
    lines.append("")
    lines.append("## Main Figures")
    lines.append("")
    lines.append("Generated figures are available under:")
    lines.append("")
    lines.append("```text")
    lines.append("report/figures/")
    lines.append("```")
    lines.append("")
    lines.append("Recommended figures for presentation:")
    lines.append("")
    lines.append("1. demo04_phase1_dashboard.png")
    lines.append("2. demo04_fit_improvement_head_obs.png")
    lines.append("3. demo04_prediction_uncertainty_reduction.png")
    lines.append("4. demo04_prediction_uncertainty_reduction_pct.png")
    lines.append("5. demo04_prior_posterior_parameter_distribution.png")
    lines.append("")
    lines.append("## Next Phase")
    lines.append("")
    lines.append(
        "The next development phase should move from this simplified pilot-point "
        "multiplier structure toward the intended GMDSI-style conceptual workflow:"
    )
    lines.append("")
    lines.append("- Conceptual points")
    lines.append("- Spatially variable prior statistics")
    lines.append("- Non-stationary correlation lengths")
    lines.append("- Structure-following anisotropy")
    lines.append("- Alternative prediction-space workflows such as DSI")
    lines.append("")

    md = "\n".join(lines)

    out_md = report_dir / "demo04_phase1_technical_summary.md"
    out_md.write_text(md, encoding="utf-8")

    key_results.to_csv(report_dir / "demo04_phase1_key_results.csv", index=False)


def main() -> None:
    project_root = get_project_root()

    print("\nDemo-04 | Step 08: Final figures and technical summary")
    print(f"Project root: {project_root}")

    data = load_inputs(project_root)
    key_results = make_key_results_table(data)

    plot_dashboard(project_root, key_results)
    plot_fit_improvement(project_root, data["fit_by_group"])
    plot_prediction_uncertainty(project_root, data["prediction_uncertainty"])
    plot_parameter_distributions(project_root, data)
    write_markdown_report(project_root, data, key_results)

    print("\nStep 08 tamamlandi.")

    print("\nAna sonuc tablosu:")
    print(key_results.to_string(index=False))

    print("\nOlusan rapor dosyalari:")
    print("  report/demo04_phase1_technical_summary.md")
    print("  report/demo04_phase1_key_results.csv")

    print("\nOlusan final figurler:")
    print("  report/figures/demo04_phase1_dashboard.png")
    print("  report/figures/demo04_fit_improvement_head_obs.png")
    print("  report/figures/demo04_fit_improvement_flow_obs.png")
    print("  report/figures/demo04_prediction_uncertainty_reduction.png")
    print("  report/figures/demo04_prediction_uncertainty_reduction_pct.png")
    print("  report/figures/demo04_prior_posterior_parameter_distribution.png")


if __name__ == "__main__":
    main()