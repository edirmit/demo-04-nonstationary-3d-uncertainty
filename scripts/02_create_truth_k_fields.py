"""
02_create_truth_k_fields.py

Demo-04 | Faz 2

Conceptual Points + Non-Stationary Geostatistics Mantigi

Bu script:
1. data/conceptual_points.csv dosyasini okur.
2. Conceptual point bilgilerini 3D model gridine yayar.
3. Spatially variable prior mean, standard deviation ve correlation scale alanlari uretir.
4. Non-stationary stochastic Kh / Kvmul / Kv realization ornekleri uretir.
5. Faz-2 icin kontrol haritalari ve ozet dosyalari olusturur.

Not:
Bu script henuz PESTPP-IES kontrol dosyasini degistirmez.
Once conceptual SVA mantigini ayri olarak kuruyoruz.
Sonraki adimda bu SVA prior alanlarini IES prior ensemble sistemine baglayacagiz.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter, rotate
from scipy.spatial import cKDTree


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
            "Gerekli base array dosyalari bulunamadi:\n"
            + "\n".join(str(p) for p in missing)
            + "\nOnce scripts/01_build_mf6_model.py scriptini calistir."
        )

    kh_base = np.load(kh_path)
    kv_base = np.load(kv_path)
    zone_id = np.load(zone_path)

    return kh_base, kv_base, zone_id


def create_default_conceptual_points(project_root: Path) -> pd.DataFrame:
    cp_path = project_root / "data" / "conceptual_points.csv"
    cp_path.parent.mkdir(parents=True, exist_ok=True)

    records = [
        ["CP_REG_01", 250, 250, 990, "regolith", 3.0, 0.3, 0.20, 0.10, 200, 200, 40, 0, 0, 0],
        ["CP_REG_02", 1000, 250, 990, "regolith", 3.0, 0.3, 0.20, 0.10, 200, 200, 40, 0, 0, 0],
        ["CP_REG_03", 1750, 250, 990, "regolith", 3.0, 0.3, 0.20, 0.10, 200, 200, 40, 0, 0, 0],
        ["CP_HOST_01", 250, 750, 930, "host_rock", 0.5, 0.2, 0.30, 0.10, 300, 150, 40, 60, 3, 0],
        ["CP_HOST_02", 1000, 750, 930, "host_rock", 0.5, 0.2, 0.30, 0.10, 300, 150, 40, 60, 3, 0],
        ["CP_HOST_03", 1750, 750, 930, "host_rock", 0.5, 0.2, 0.30, 0.10, 300, 150, 40, 60, 3, 0],
        ["CP_STR_01", 950, 300, 920, "structure", 5.0, 1.0, 0.40, 0.20, 20, 400, 150, 90, 15, 0],
        ["CP_STR_02", 950, 700, 920, "structure", 5.0, 1.0, 0.40, 0.20, 20, 400, 150, 90, 15, 0],
        ["CP_STR_03", 1200, 300, 880, "structure", 5.0, 1.0, 0.40, 0.20, 20, 400, 150, 90, 15, 0],
        ["CP_STR_04", 1200, 700, 880, "structure", 5.0, 1.0, 0.40, 0.20, 20, 400, 150, 90, 15, 0],
    ]

    columns = [
        "point_id",
        "x",
        "y",
        "z",
        "region",
        "expected_kh",
        "expected_kvmul",
        "sd_logkh",
        "sd_logkvmul",
        "ahmax",
        "ahmin",
        "avert",
        "bearing",
        "dip",
        "rake",
    ]

    df = pd.DataFrame(records, columns=columns)
    df.to_csv(cp_path, index=False)

    return df


def load_conceptual_points(project_root: Path) -> pd.DataFrame:
    cp_path = project_root / "data" / "conceptual_points.csv"

    if not cp_path.exists():
        df = create_default_conceptual_points(project_root)
    else:
        df = pd.read_csv(cp_path)

    required = [
        "point_id",
        "x",
        "y",
        "z",
        "region",
        "expected_kh",
        "expected_kvmul",
        "sd_logkh",
        "sd_logkvmul",
        "ahmax",
        "ahmin",
        "avert",
        "bearing",
        "dip",
        "rake",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            "conceptual_points.csv icinde eksik kolonlar var:\n"
            + "\n".join(missing)
        )

    df["region"] = df["region"].astype(str).str.lower()

    return df


def zone_id_to_region(zid: int) -> str:
    if zid == 2:
        return "regolith"
    if zid == 3:
        return "structure"
    return "host_rock"


def make_grid_coordinates(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mcfg = cfg["model"]

    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])

    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])
    top = float(mcfg["top"])
    layer_thickness = float(mcfg["layer_thickness"])

    x_centers = (np.arange(ncol) + 0.5) * delr
    y_centers = (np.arange(nrow) + 0.5) * delc
    z_centers = top - layer_thickness * (np.arange(nlay) + 0.5)

    xx2d, yy2d = np.meshgrid(x_centers, y_centers)

    xx = np.zeros((nlay, nrow, ncol), dtype=float)
    yy = np.zeros((nlay, nrow, ncol), dtype=float)
    zz = np.zeros((nlay, nrow, ncol), dtype=float)

    for k in range(nlay):
        xx[k] = xx2d
        yy[k] = yy2d
        zz[k] = z_centers[k]

    return xx, yy, zz


def idw_interpolate_3d(
    source_xyz: np.ndarray,
    source_values: np.ndarray,
    target_xyz: np.ndarray,
    n_neighbors: int = 4,
    power: float = 2.0,
) -> np.ndarray:
    if len(source_xyz) == 0:
        raise ValueError("IDW icin source point yok.")

    k = min(n_neighbors, len(source_xyz))
    tree = cKDTree(source_xyz)

    distances, indices = tree.query(target_xyz, k=k)

    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    distances = np.asarray(distances, dtype=float)
    indices = np.asarray(indices, dtype=int)

    exact = distances <= 1.0e-12

    weights = 1.0 / np.maximum(distances, 1.0e-12) ** power
    weights_sum = np.sum(weights, axis=1)

    values = np.sum(weights * source_values[indices], axis=1) / weights_sum

    exact_rows = np.where(np.any(exact, axis=1))[0]

    for r in exact_rows:
        first_exact = np.where(exact[r])[0][0]
        values[r] = source_values[indices[r, first_exact]]

    return values


def build_sva_property_arrays(
    cfg: dict,
    zone_id: np.ndarray,
    conceptual_points: pd.DataFrame,
) -> dict[str, np.ndarray]:
    xx, yy, zz = make_grid_coordinates(cfg)

    shape = zone_id.shape

    fields = {
        "expected_kh": np.full(shape, np.nan, dtype=float),
        "expected_kvmul": np.full(shape, np.nan, dtype=float),
        "sd_logkh": np.full(shape, np.nan, dtype=float),
        "sd_logkvmul": np.full(shape, np.nan, dtype=float),
        "ahmax": np.full(shape, np.nan, dtype=float),
        "ahmin": np.full(shape, np.nan, dtype=float),
        "avert": np.full(shape, np.nan, dtype=float),
        "bearing": np.full(shape, np.nan, dtype=float),
        "dip": np.full(shape, np.nan, dtype=float),
        "rake": np.full(shape, np.nan, dtype=float),
    }

    vertical_exaggeration = 5.0

    for zid in sorted(np.unique(zone_id)):
        region = zone_id_to_region(int(zid))
        mask = zone_id == zid

        cp_region = conceptual_points[conceptual_points["region"] == region].copy()

        if cp_region.empty:
            cp_region = conceptual_points.copy()

        source_xyz = cp_region[["x", "y", "z"]].to_numpy(dtype=float)
        source_xyz[:, 2] = source_xyz[:, 2] * vertical_exaggeration

        target_xyz = np.column_stack(
            [
                xx[mask].ravel(),
                yy[mask].ravel(),
                zz[mask].ravel() * vertical_exaggeration,
            ]
        )

        for field_name in fields:
            source_values = cp_region[field_name].to_numpy(dtype=float)

            interp_values = idw_interpolate_3d(
                source_xyz=source_xyz,
                source_values=source_values,
                target_xyz=target_xyz,
                n_neighbors=4,
                power=2.0,
            )

            arr = fields[field_name]
            arr[mask] = interp_values
            fields[field_name] = arr

    fields["expected_kh"] = np.clip(fields["expected_kh"], 0.001, 100.0)
    fields["expected_kvmul"] = np.clip(fields["expected_kvmul"], 0.001, 10.0)
    fields["sd_logkh"] = np.clip(fields["sd_logkh"], 0.01, 2.0)
    fields["sd_logkvmul"] = np.clip(fields["sd_logkvmul"], 0.01, 2.0)
    fields["ahmax"] = np.clip(fields["ahmax"], 5.0, 2000.0)
    fields["ahmin"] = np.clip(fields["ahmin"], 5.0, 2000.0)
    fields["avert"] = np.clip(fields["avert"], 1.0, 500.0)

    fields["mean_log10_kh"] = np.log10(fields["expected_kh"])
    fields["mean_log10_kvmul"] = np.log10(fields["expected_kvmul"])
    fields["expected_kv"] = fields["expected_kh"] * fields["expected_kvmul"]

    return fields


def anisotropic_smooth_2d(
    noise: np.ndarray,
    bearing_deg: float,
    sigma_major: float,
    sigma_minor: float,
) -> np.ndarray:
    sigma_major = max(float(sigma_major), 0.5)
    sigma_minor = max(float(sigma_minor), 0.5)

    angle = float(bearing_deg)

    rotated = rotate(
        noise,
        angle=angle,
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
        angle=-angle,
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
            blended = np.where(smooth_weights > 1.0e-12, smooth_weighted / smooth_weights, out)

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


def generate_sva_realizations(
    cfg: dict,
    zone_id: np.ndarray,
    fields: dict[str, np.ndarray],
    project_root: Path,
    nreal: int = 20,
    nsave_arrays: int = 5,
) -> pd.DataFrame:
    out_dir = project_root / "data" / "processed" / "sva_realizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_records = []

    for ireal in range(nreal):
        real_name = f"sva_real_{ireal + 1:03d}"

        kh_std_field = generate_nonstationary_standard_field(
            cfg=cfg,
            zone_id=zone_id,
            fields=fields,
            seed=7000 + ireal * 17,
        )

        kvmul_std_field = generate_nonstationary_standard_field(
            cfg=cfg,
            zone_id=zone_id,
            fields=fields,
            seed=9000 + ireal * 17,
        )

        log10_kh = fields["mean_log10_kh"] + fields["sd_logkh"] * kh_std_field
        log10_kvmul = fields["mean_log10_kvmul"] + fields["sd_logkvmul"] * kvmul_std_field

        kh = np.power(10.0, log10_kh)
        kvmul = np.power(10.0, log10_kvmul)
        kv = kh * kvmul

        kh = np.clip(kh, 0.001, 100.0)
        kvmul = np.clip(kvmul, 0.001, 10.0)
        kv = np.clip(kv, 0.0001, 100.0)

        summary_records.append(
            {
                "real_name": real_name,
                "kh_min": float(np.nanmin(kh)),
                "kh_mean": float(np.nanmean(kh)),
                "kh_max": float(np.nanmax(kh)),
                "kvmul_min": float(np.nanmin(kvmul)),
                "kvmul_mean": float(np.nanmean(kvmul)),
                "kvmul_max": float(np.nanmax(kvmul)),
                "kv_min": float(np.nanmin(kv)),
                "kv_mean": float(np.nanmean(kv)),
                "kv_max": float(np.nanmax(kv)),
            }
        )

        if ireal < nsave_arrays:
            np.save(out_dir / f"{real_name}_kh.npy", kh)
            np.save(out_dir / f"{real_name}_kvmul.npy", kvmul)
            np.save(out_dir / f"{real_name}_kv.npy", kv)
            np.save(out_dir / f"{real_name}_kh_std_field.npy", kh_std_field)
            np.save(out_dir / f"{real_name}_kvmul_std_field.npy", kvmul_std_field)

    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(out_dir / "sva_realization_summary.csv", index=False)

    return summary_df


def write_sva_arrays(
    project_root: Path,
    fields: dict[str, np.ndarray],
    zone_id: np.ndarray,
) -> None:
    out_dir = project_root / "data" / "processed" / "sva_fields"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, arr in fields.items():
        np.save(out_dir / f"{name}.npy", arr)

    np.save(out_dir / "zone_id.npy", zone_id)


def plot_sva_fields(
    project_root: Path,
    cfg: dict,
    zone_id: np.ndarray,
    fields: dict[str, np.ndarray],
) -> None:
    fig_dir = project_root / "model" / "figures" / "phase2_sva"
    fig_dir.mkdir(parents=True, exist_ok=True)

    nlay = zone_id.shape[0]
    plot_layer = min(3, nlay - 1)

    plot_items = [
        ("expected_kh", "Expected Kh (m/day)", False),
        ("expected_kv", "Expected Kv (m/day)", False),
        ("sd_logkh", "SD log10 Kh", False),
        ("sd_logkvmul", "SD log10 Kvmul", False),
        ("ahmax", "Major horizontal correlation length ahmax (m)", False),
        ("ahmin", "Minor horizontal correlation length ahmin (m)", False),
        ("avert", "Vertical correlation length avert (m)", False),
        ("bearing", "Bearing (degree)", False),
        ("dip", "Dip (degree)", False),
    ]

    for field_name, title, use_log in plot_items:
        arr = fields[field_name][plot_layer]

        if use_log:
            arr_plot = np.log10(arr)
        else:
            arr_plot = arr

        plt.figure(figsize=(8, 5))
        plt.imshow(arr_plot)
        plt.colorbar(label=title)
        plt.title(f"Phase 2 SVA Field - {title} - Layer {plot_layer + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"sva_{field_name}_layer_{plot_layer + 1:02d}.png", dpi=220)
        plt.close()

    plt.figure(figsize=(8, 5))
    plt.imshow(zone_id[plot_layer])
    plt.colorbar(label="Zone ID")
    plt.title(f"Hydrogeological Zones - Layer {plot_layer + 1}")
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.tight_layout()
    plt.savefig(fig_dir / f"sva_zone_id_layer_{plot_layer + 1:02d}.png", dpi=220)
    plt.close()


def plot_sample_realization(
    project_root: Path,
    zone_id: np.ndarray,
) -> None:
    fig_dir = project_root / "model" / "figures" / "phase2_sva"
    fig_dir.mkdir(parents=True, exist_ok=True)

    real_dir = project_root / "data" / "processed" / "sva_realizations"

    kh_path = real_dir / "sva_real_001_kh.npy"
    kvmul_path = real_dir / "sva_real_001_kvmul.npy"
    kv_path = real_dir / "sva_real_001_kv.npy"

    if not kh_path.exists():
        return

    kh = np.load(kh_path)
    kvmul = np.load(kvmul_path)
    kv = np.load(kv_path)

    plot_layer = min(3, kh.shape[0] - 1)

    for arr, name, title in [
        (kh, "kh", "Kh (m/day)"),
        (kvmul, "kvmul", "Kvmul (-)"),
        (kv, "kv", "Kv (m/day)"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.imshow(np.log10(arr[plot_layer]))
        plt.colorbar(label=f"log10 {title}")
        plt.title(f"Sample SVA Realization 001 - {title} - Layer {plot_layer + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"sva_real_001_{name}_layer_{plot_layer + 1:02d}.png", dpi=220)
        plt.close()


def write_phase2_summary(
    project_root: Path,
    conceptual_points: pd.DataFrame,
    fields: dict[str, np.ndarray],
    realization_summary: pd.DataFrame,
) -> None:
    out_dir = project_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "n_conceptual_points": int(len(conceptual_points)),
        "regions": {
            str(k): int(v)
            for k, v in conceptual_points["region"].value_counts().to_dict().items()
        },
        "expected_kh_min": float(np.nanmin(fields["expected_kh"])),
        "expected_kh_mean": float(np.nanmean(fields["expected_kh"])),
        "expected_kh_max": float(np.nanmax(fields["expected_kh"])),
        "sd_logkh_min": float(np.nanmin(fields["sd_logkh"])),
        "sd_logkh_mean": float(np.nanmean(fields["sd_logkh"])),
        "sd_logkh_max": float(np.nanmax(fields["sd_logkh"])),
        "ahmax_min": float(np.nanmin(fields["ahmax"])),
        "ahmax_mean": float(np.nanmean(fields["ahmax"])),
        "ahmax_max": float(np.nanmax(fields["ahmax"])),
        "n_sva_realizations": int(len(realization_summary)),
        "sva_kh_mean_min": float(realization_summary["kh_mean"].min()),
        "sva_kh_mean_mean": float(realization_summary["kh_mean"].mean()),
        "sva_kh_mean_max": float(realization_summary["kh_mean"].max()),
    }

    with open(out_dir / "phase2_sva_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "phase2_sva_summary.txt", "w", encoding="utf-8") as f:
        f.write("Demo-04 Phase 2 SVA Summary\n")
        f.write("=" * 40 + "\n\n")

        f.write(f"Conceptual point sayisi: {summary['n_conceptual_points']}\n")
        f.write("Conceptual point region dagilimi:\n")

        for key, value in summary["regions"].items():
            f.write(f"  {key}: {value}\n")

        f.write("\nSpatially variable expected Kh:\n")
        f.write(f"  min : {summary['expected_kh_min']:.4g} m/day\n")
        f.write(f"  mean: {summary['expected_kh_mean']:.4g} m/day\n")
        f.write(f"  max : {summary['expected_kh_max']:.4g} m/day\n")

        f.write("\nSpatially variable sd_logkh:\n")
        f.write(f"  min : {summary['sd_logkh_min']:.4g}\n")
        f.write(f"  mean: {summary['sd_logkh_mean']:.4g}\n")
        f.write(f"  max : {summary['sd_logkh_max']:.4g}\n")

        f.write("\nSpatially variable ahmax:\n")
        f.write(f"  min : {summary['ahmax_min']:.4g} m\n")
        f.write(f"  mean: {summary['ahmax_mean']:.4g} m\n")
        f.write(f"  max : {summary['ahmax_max']:.4g} m\n")

        f.write("\nSVA realization summary:\n")
        f.write(f"  n_realizations: {summary['n_sva_realizations']}\n")
        f.write(f"  kh_mean_min   : {summary['sva_kh_mean_min']:.4g} m/day\n")
        f.write(f"  kh_mean_mean  : {summary['sva_kh_mean_mean']:.4g} m/day\n")
        f.write(f"  kh_mean_max   : {summary['sva_kh_mean_max']:.4g} m/day\n")


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    print("\nDemo-04 | Phase 2: Conceptual Points + Non-Stationary Geostatistics")
    print(f"Project root: {project_root}")

    _, _, zone_id = load_base_arrays(project_root)
    conceptual_points = load_conceptual_points(project_root)

    print("\nConceptual points:")
    print(conceptual_points[["point_id", "region", "expected_kh", "expected_kvmul", "ahmax", "ahmin", "avert", "bearing"]].to_string(index=False))

    fields = build_sva_property_arrays(
        cfg=cfg,
        zone_id=zone_id,
        conceptual_points=conceptual_points,
    )

    write_sva_arrays(project_root, fields, zone_id)

    nreal = min(20, int(cfg["ies"]["n_realizations"]))

    realization_summary = generate_sva_realizations(
        cfg=cfg,
        zone_id=zone_id,
        fields=fields,
        project_root=project_root,
        nreal=nreal,
        nsave_arrays=5,
    )

    plot_sva_fields(project_root, cfg, zone_id, fields)
    plot_sample_realization(project_root, zone_id)

    write_phase2_summary(
        project_root=project_root,
        conceptual_points=conceptual_points,
        fields=fields,
        realization_summary=realization_summary,
    )

    print("\nPhase 2 SVA tamamlandi.")

    print("\nAna ciktilar:")
    print("  data/processed/sva_fields/")
    print("  data/processed/sva_realizations/")
    print("  data/processed/phase2_sva_summary.txt")
    print("  model/figures/phase2_sva/")

    print("\nSVA realization ozeti:")
    print(realization_summary.head().to_string(index=False))

    print("\nSonraki adim:")
    print("  Bu SVA prior alanlarini Step 05 prior ensemble sistemine baglayacagiz.")


if __name__ == "__main__":
    main()