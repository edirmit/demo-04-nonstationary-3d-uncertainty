"""
05b_build_sva_prior_ensemble.py

Demo-04 | Faz 2

SVA tabanli prior ensemble uretimi.

Bu script:
1. Step 02'de uretilen conceptual-point tabanli SVA field dosyalarini okur.
2. Pilot point lokasyonlarinda SVA Kh ve Kvmul realization degerlerini ornekler.
3. Bu degerleri mevcut Step 06 forward modelinin bekledigi log10 multiplier parametrelerine cevirir.
4. PESTPP-IES icin yeni bir SVA prior parameter ensemble dosyasi yazar.
5. SVA prior ensemble'i pest/ies_sva klasorune hazirlar.
6. Mevcut PESTPP-IES kurulumunu kopyalayarak SVA prior ile calisacak yeni bir IES klasoru olusturur.

Cikti:
- pest/prior_ensemble/demo04_sva_prior_par_ensemble.csv
- pest/ies_sva/demo04_sva_prior_par_ensemble.csv
- pest/ies_sva/demo04_ies_sva.pst
- pest/ies_sva/run_ies_sva.bat
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter, rotate


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(project_root: Path) -> dict:
    config_path = project_root / "config" / "demo04_config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config dosyasi bulunamadi: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_base_arrays(project_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr_dir = project_root / "model" / "input_arrays"

    kh_path = arr_dir / "kh_initial.npy"
    kv_path = arr_dir / "kv_initial.npy"
    zone_path = arr_dir / "zone_id.npy"

    missing = [p for p in [kh_path, kv_path, zone_path] if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Base array dosyalari bulunamadi:\n"
            + "\n".join(str(p) for p in missing)
            + "\nOnce scripts/01_build_mf6_model.py scriptini calistir."
        )

    kh_base = np.load(kh_path)
    kv_base = np.load(kv_path)
    zone_id = np.load(zone_path)

    return kh_base, kv_base, zone_id


def load_sva_fields(project_root: Path) -> dict[str, np.ndarray]:
    sva_dir = project_root / "data" / "processed" / "sva_fields"

    required_names = [
        "mean_log10_kh",
        "mean_log10_kvmul",
        "sd_logkh",
        "sd_logkvmul",
        "ahmax",
        "ahmin",
        "avert",
        "bearing",
        "expected_kh",
        "expected_kvmul",
    ]

    fields = {}

    for name in required_names:
        path = sva_dir / f"{name}.npy"

        if not path.exists():
            raise FileNotFoundError(
                f"SVA field bulunamadi: {path}\n"
                "Once scripts/02_create_truth_k_fields.py scriptini calistir."
            )

        fields[name] = np.load(path)

    return fields


def load_pilot_point_tables(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pp_path = project_root / "data" / "processed" / "pilot_points.csv"
    par_path = project_root / "data" / "processed" / "pilot_point_parameter_bounds.csv"

    missing = [p for p in [pp_path, par_path] if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Pilot point dosyalari bulunamadi:\n"
            + "\n".join(str(p) for p in missing)
            + "\nOnce scripts/04_create_pilot_points.py scriptini calistir."
        )

    pilot_points = pd.read_csv(pp_path)
    parameter_table = pd.read_csv(par_path)

    pilot_points["kh_par"] = pilot_points["kh_par"].astype(str).str.lower()
    pilot_points["kvmul_par"] = pilot_points["kvmul_par"].astype(str).str.lower()
    parameter_table["parnme"] = parameter_table["parnme"].astype(str).str.lower()

    return pilot_points, parameter_table


def anisotropic_smooth_2d(
    noise: np.ndarray,
    bearing_deg: float,
    sigma_major: float,
    sigma_minor: float,
) -> np.ndarray:
    sigma_major = max(float(sigma_major), 0.5)
    sigma_minor = max(float(sigma_minor), 0.5)

    rotated = rotate(
        noise,
        angle=float(bearing_deg),
        reshape=False,
        order=1,
        mode="reflect",
    )

    smoothed_rotated = gaussian_filter(
        rotated,
        sigma=(sigma_minor, sigma_major),
        mode="reflect",
    )

    smoothed = rotate(
        smoothed_rotated,
        angle=-float(bearing_deg),
        reshape=False,
        order=1,
        mode="reflect",
    )

    return smoothed


def normalize_by_zone(field: np.ndarray, zone_id: np.ndarray) -> np.ndarray:
    out = field.copy()

    for zid in sorted(np.unique(zone_id)):
        mask = zone_id == zid
        values = out[mask]

        mean = float(np.nanmean(values))
        std = float(np.nanstd(values))

        if std <= 1.0e-12:
            out[mask] = 0.0
        else:
            out[mask] = (values - mean) / std

    return out


def vertical_blend_by_zone(
    field: np.ndarray,
    zone_id: np.ndarray,
    sigma_z_by_zone: dict[int, float],
) -> np.ndarray:
    out = field.copy()

    for zid in sorted(np.unique(zone_id)):
        mask = zone_id == zid
        sigma_z = max(float(sigma_z_by_zone.get(int(zid), 0.5)), 0.1)

        weighted = np.where(mask, out, 0.0)
        weights = mask.astype(float)

        smooth_weighted = gaussian_filter(
            weighted,
            sigma=(sigma_z, 0.0, 0.0),
            mode="nearest",
        )

        smooth_weights = gaussian_filter(
            weights,
            sigma=(sigma_z, 0.0, 0.0),
            mode="nearest",
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            blended = np.where(
                smooth_weights > 1.0e-12,
                smooth_weighted / smooth_weights,
                out,
            )

        out[mask] = blended[mask]

    return out


def generate_nonstationary_standard_field(
    cfg: dict,
    zone_id: np.ndarray,
    fields: dict[str, np.ndarray],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    mcfg = cfg["model"]

    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])

    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])
    layer_thickness = float(mcfg["layer_thickness"])

    out = np.zeros((nlay, nrow, ncol), dtype=float)

    for k in range(nlay):
        for zid in sorted(np.unique(zone_id[k])):
            zid_int = int(zid)
            mask2d = zone_id[k] == zid_int

            if not np.any(mask2d):
                continue

            ahmax_m = float(np.nanmedian(fields["ahmax"][k][mask2d]))
            ahmin_m = float(np.nanmedian(fields["ahmin"][k][mask2d]))
            bearing = float(np.nanmedian(fields["bearing"][k][mask2d]))

            sigma_major = max(ahmax_m / delr / 3.0, 0.5)
            sigma_minor = max(ahmin_m / delc / 3.0, 0.5)

            noise2d = rng.normal(0.0, 1.0, size=(nrow, ncol))

            smoothed2d = anisotropic_smooth_2d(
                noise=noise2d,
                bearing_deg=bearing,
                sigma_major=sigma_major,
                sigma_minor=sigma_minor,
            )

            out[k][mask2d] = smoothed2d[mask2d]

    sigma_z_by_zone = {}

    for zid in sorted(np.unique(zone_id)):
        mask = zone_id == zid
        avert_m = float(np.nanmedian(fields["avert"][mask]))
        sigma_z_by_zone[int(zid)] = max(avert_m / layer_thickness / 3.0, 0.25)

    out = vertical_blend_by_zone(out, zone_id, sigma_z_by_zone)
    out = normalize_by_zone(out, zone_id)

    return out


def get_parameter_bounds(parameter_table: pd.DataFrame) -> dict[str, tuple[float, float]]:
    bounds = {}

    for _, row in parameter_table.iterrows():
        parnme = str(row["parnme"]).lower()
        lb = float(row["parlbnd"])
        ub = float(row["parubnd"])
        bounds[parnme] = (lb, ub)

    return bounds


def build_sva_prior_parameter_ensemble(
    cfg: dict,
    pilot_points: pd.DataFrame,
    parameter_table: pd.DataFrame,
    kh_base: np.ndarray,
    kv_base: np.ndarray,
    zone_id: np.ndarray,
    fields: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nreal = int(cfg["ies"]["n_realizations"])

    bounds = get_parameter_bounds(parameter_table)

    par_names = parameter_table["parnme"].astype(str).str.lower().tolist()

    ensemble = pd.DataFrame(
        index=[f"real_{i + 1:03d}" for i in range(nreal)],
        columns=par_names,
        dtype=float,
    )

    realization_summary = []

    with np.errstate(divide="ignore", invalid="ignore"):
        kvmul_base = np.where(kh_base > 0.0, kv_base / kh_base, 0.1)

    for ireal in range(nreal):
        real_name = f"real_{ireal + 1:03d}"

        kh_std_field = generate_nonstationary_standard_field(
            cfg=cfg,
            zone_id=zone_id,
            fields=fields,
            seed=11000 + ireal * 31,
        )

        kvmul_std_field = generate_nonstationary_standard_field(
            cfg=cfg,
            zone_id=zone_id,
            fields=fields,
            seed=21000 + ireal * 31,
        )

        log10_kh = fields["mean_log10_kh"] + fields["sd_logkh"] * kh_std_field
        log10_kvmul = fields["mean_log10_kvmul"] + fields["sd_logkvmul"] * kvmul_std_field

        kh_sva = np.power(10.0, log10_kh)
        kvmul_sva = np.power(10.0, log10_kvmul)

        # Faz-2 için biraz daha kontrollü sınırlar.
        # Faz-2 conceptual SVA etkisini korurken aşırı uçları azaltır.
        kh_sva = np.clip(kh_sva, 0.002, 50.0)
        kvmul_sva = np.clip(kvmul_sva, 0.005, 5.0)

        kv_sva = np.clip(kh_sva * kvmul_sva, 0.0005, 50.0)

        values = {}

        for _, pp in pilot_points.iterrows():
            k = int(pp["k"])
            i = int(pp["i"])
            j = int(pp["j"])

            kh_par = str(pp["kh_par"]).lower()
            kvmul_par = str(pp["kvmul_par"]).lower()

            base_kh_value = float(kh_base[k, i, j])
            base_kvmul_value = float(kvmul_base[k, i, j])

            sva_kh_value = float(kh_sva[k, i, j])
            sva_kvmul_value = float(kvmul_sva[k, i, j])

            kh_log10_mult = np.log10(sva_kh_value / base_kh_value)
            kvmul_log10_mult = np.log10(sva_kvmul_value / base_kvmul_value)

            kh_lb, kh_ub = bounds[kh_par]
            kv_lb, kv_ub = bounds[kvmul_par]

            values[kh_par] = float(np.clip(kh_log10_mult, kh_lb, kh_ub))
            values[kvmul_par] = float(np.clip(kvmul_log10_mult, kv_lb, kv_ub))

        for par in par_names:
            ensemble.loc[real_name, par] = values.get(par, 0.0)

        realization_summary.append(
            {
                "real_name": real_name,
                "kh_min": float(np.nanmin(kh_sva)),
                "kh_mean": float(np.nanmean(kh_sva)),
                "kh_max": float(np.nanmax(kh_sva)),
                "kvmul_min": float(np.nanmin(kvmul_sva)),
                "kvmul_mean": float(np.nanmean(kvmul_sva)),
                "kvmul_max": float(np.nanmax(kvmul_sva)),
                "kv_min": float(np.nanmin(kv_sva)),
                "kv_mean": float(np.nanmean(kv_sva)),
                "kv_max": float(np.nanmax(kv_sva)),
            }
        )

    summary_df = pd.DataFrame(realization_summary)

    return ensemble, summary_df


def summarize_parameter_ensemble(
    ensemble: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    parameter_table = parameter_table.copy()
    parameter_table["parnme"] = parameter_table["parnme"].astype(str).str.lower()

    for par in ensemble.columns:
        row = parameter_table[parameter_table["parnme"] == par].iloc[0]
        values = ensemble[par].to_numpy(dtype=float)

        records.append(
            {
                "parnme": par,
                "pargp": row["pargp"],
                "parameter_type": row["parameter_type"],
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)),
                "min": float(np.nanmin(values)),
                "p05": float(np.nanpercentile(values, 5)),
                "p50": float(np.nanpercentile(values, 50)),
                "p95": float(np.nanpercentile(values, 95)),
                "max": float(np.nanmax(values)),
                "parlbnd": float(row["parlbnd"]),
                "parubnd": float(row["parubnd"]),
            }
        )

    return pd.DataFrame(records)


def write_sva_prior_outputs(
    project_root: Path,
    ensemble: pd.DataFrame,
    parameter_summary: pd.DataFrame,
    realization_summary: pd.DataFrame,
) -> Path:
    prior_dir = project_root / "pest" / "prior_ensemble"
    processed_dir = project_root / "data" / "processed"

    prior_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    ensemble_path = prior_dir / "demo04_sva_prior_par_ensemble.csv"
    ensemble.to_csv(ensemble_path, index_label="real_name")

    parameter_summary.to_csv(
        processed_dir / "sva_prior_ensemble_parameter_summary.csv",
        index=False,
    )

    realization_summary.to_csv(
        processed_dir / "sva_prior_realization_summary.csv",
        index=False,
    )

    metadata = {
        "n_realizations": int(len(ensemble)),
        "n_parameters": int(len(ensemble.columns)),
        "ensemble_file": str(ensemble_path),
        "description": "SVA conceptual-point based prior parameter ensemble for PESTPP-IES",
    }

    with open(processed_dir / "sva_prior_ensemble_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return ensemble_path


def plot_sva_prior_ensemble(
    project_root: Path,
    ensemble: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> None:
    fig_dir = project_root / "model" / "figures" / "phase2_sva"
    fig_dir.mkdir(parents=True, exist_ok=True)

    parameter_table = parameter_table.copy()
    parameter_table["parnme"] = parameter_table["parnme"].astype(str).str.lower()

    kh_params = parameter_table.loc[
        parameter_table["parameter_type"] == "kh_log10_multiplier",
        "parnme",
    ].tolist()

    kv_params = parameter_table.loc[
        parameter_table["parameter_type"] == "kvmul_log10_multiplier",
        "parnme",
    ].tolist()

    kh_params = [p for p in kh_params if p in ensemble.columns]
    kv_params = [p for p in kv_params if p in ensemble.columns]

    if kh_params:
        kh_values = ensemble[kh_params].to_numpy(dtype=float).ravel()

        plt.figure(figsize=(8, 5))
        plt.hist(kh_values, bins=45)
        plt.xlabel("Kh log10 multiplier")
        plt.ylabel("Frequency")
        plt.title("SVA Prior Ensemble - Kh Multipliers")
        plt.tight_layout()
        plt.savefig(fig_dir / "sva_prior_hist_kh_log10_multipliers.png", dpi=220)
        plt.close()

    if kv_params:
        kv_values = ensemble[kv_params].to_numpy(dtype=float).ravel()

        plt.figure(figsize=(8, 5))
        plt.hist(kv_values, bins=45)
        plt.xlabel("Kvmul log10 multiplier")
        plt.ylabel("Frequency")
        plt.title("SVA Prior Ensemble - Kvmul Multipliers")
        plt.tight_layout()
        plt.savefig(fig_dir / "sva_prior_hist_kvmul_log10_multipliers.png", dpi=220)
        plt.close()


def fix_model_io_block(lines: list[str]) -> list[str]:
    out_lines = []
    i = 0

    while i < len(lines):
        line = lines[i]
        out_lines.append(line)

        if line.strip().lower().startswith("* model input/output"):
            i += 1

            while i < len(lines) and not lines[i].strip().startswith("*"):
                i += 1

            out_lines.append("pilot_point_parameters.csv.tpl pilot_point_parameters.csv")
            out_lines.append("model_outputs.dat.ins model_outputs.dat")

            continue

        i += 1

    return out_lines


def make_sva_pst(
    src_pst: Path,
    dst_pst: Path,
    ensemble_filename: str,
) -> None:
    if not src_pst.exists():
        raise FileNotFoundError(
            f"Kaynak PST bulunamadi: {src_pst}\n"
            "Once scripts/06_setup_pestpp_ies.py scriptini calistir."
        )

    lines = src_pst.read_text(encoding="utf-8", errors="ignore").splitlines()
    lines = fix_model_io_block(lines)

    new_lines = []

    for line in lines:
        stripped = line.strip().lower()

        # Eski prior ensemble optionlarini kaldiriyoruz.
        if stripped.startswith("++ies_par_en"):
            continue

        new_lines.append(line)

    new_lines.append(f"++ies_par_en({ensemble_filename})")
    new_lines.append("++ies_include_base(true)")

    dst_pst.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def prepare_ies_sva_workspace(
    project_root: Path,
    sva_ensemble_path: Path,
) -> Path:
    src_ies = project_root / "pest" / "ies"
    dst_ies = project_root / "pest" / "ies_sva"

    if not src_ies.exists():
        raise FileNotFoundError(
            f"Kaynak IES klasoru bulunamadi: {src_ies}\n"
            "Once scripts/06_setup_pestpp_ies.py scriptini calistir."
        )

    if dst_ies.exists():
        shutil.rmtree(dst_ies)

    dst_ies.mkdir(parents=True, exist_ok=True)

    files_to_copy = [
        "model_forward.py",
        "pilot_point_parameters.csv",
        "pilot_point_parameters.csv.tpl",
        "model_outputs.dat.ins",
        "obs_and_prediction_definition.csv",
    ]

    for filename in files_to_copy:
        src = src_ies / filename
        dst = dst_ies / filename

        if not src.exists():
            raise FileNotFoundError(f"Gerekli IES dosyasi bulunamadi: {src}")

        shutil.copy2(src, dst)

    ensemble_dst = dst_ies / sva_ensemble_path.name
    shutil.copy2(sva_ensemble_path, ensemble_dst)

    src_pst = src_ies / "demo04_ies.pst"
    dst_pst = dst_ies / "demo04_ies_sva.pst"

    make_sva_pst(
        src_pst=src_pst,
        dst_pst=dst_pst,
        ensemble_filename=sva_ensemble_path.name,
    )

    run_bat = dst_ies / "run_ies_sva.bat"

    with open(run_bat, "w", encoding="utf-8") as f:
        f.write("@echo off\n")
        f.write("cd /d %~dp0\n")
        f.write("..\\..\\bin\\pestpp-ies.exe demo04_ies_sva.pst\n")

    test_bat = dst_ies / "test_forward_sva.bat"

    with open(test_bat, "w", encoding="utf-8") as f:
        f.write("@echo off\n")
        f.write("cd /d %~dp0\n")
        f.write("python model_forward.py\n")
        f.write("type model_outputs.dat\n")

    return dst_ies


def run_forward_test(ies_sva_dir: Path) -> None:
    result = subprocess.run(
        [sys.executable, "model_forward.py"],
        cwd=ies_sva_dir,
        text=True,
        capture_output=True,
    )

    if result.returncode != 0:
        print("Forward model test basarisiz.")
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)
        raise RuntimeError("ies_sva forward model test failed.")

    output_path = ies_sva_dir / "model_outputs.dat"

    if not output_path.exists():
        raise FileNotFoundError(f"model_outputs.dat bulunamadi: {output_path}")


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    print("\nDemo-04 | Phase 2: Building SVA prior ensemble for PESTPP-IES")
    print(f"Project root: {project_root}")

    kh_base, kv_base, zone_id = load_base_arrays(project_root)
    fields = load_sva_fields(project_root)
    pilot_points, parameter_table = load_pilot_point_tables(project_root)

    ensemble, realization_summary = build_sva_prior_parameter_ensemble(
        cfg=cfg,
        pilot_points=pilot_points,
        parameter_table=parameter_table,
        kh_base=kh_base,
        kv_base=kv_base,
        zone_id=zone_id,
        fields=fields,
    )

    parameter_summary = summarize_parameter_ensemble(
        ensemble=ensemble,
        parameter_table=parameter_table,
    )

    sva_ensemble_path = write_sva_prior_outputs(
        project_root=project_root,
        ensemble=ensemble,
        parameter_summary=parameter_summary,
        realization_summary=realization_summary,
    )

    plot_sva_prior_ensemble(
        project_root=project_root,
        ensemble=ensemble,
        parameter_table=parameter_table,
    )

    ies_sva_dir = prepare_ies_sva_workspace(
        project_root=project_root,
        sva_ensemble_path=sva_ensemble_path,
    )

    print("\nIES-SVA forward model testi calistiriliyor...")
    run_forward_test(ies_sva_dir)
    print("IES-SVA forward model testi basarili.")

    print("\nSVA prior ensemble hazirlandi.")
    print(f"  Ensemble dosyasi : {sva_ensemble_path}")
    print(f"  IES-SVA klasoru  : {ies_sva_dir}")
    print(f"  PST dosyasi      : {ies_sva_dir / 'demo04_ies_sva.pst'}")

    print("\nOzet:")
    print(f"  Realization sayisi : {len(ensemble)}")
    print(f"  Parametre sayisi   : {len(ensemble.columns)}")
    print(f"  Min parameter      : {ensemble.min().min():.4f}")
    print(f"  Max parameter      : {ensemble.max().max():.4f}")

    print("\nSVA realization ozeti:")
    print(realization_summary.head().to_string(index=False))

    print("\nCalistirma komutu:")
    print(
        'cd "C:\\Users\\Emrah Asus\\Documents\\modflow_project\\demo_04_nonstationary_3d_uncertainty\\pest\\ies_sva"'
    )
    print("..\\..\\bin\\pestpp-ies.exe demo04_ies_sva.pst")


if __name__ == "__main__":
    main()
    