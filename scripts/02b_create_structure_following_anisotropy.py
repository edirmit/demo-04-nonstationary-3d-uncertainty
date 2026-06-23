"""
02b_create_structure_following_anisotropy.py

Demo-04 | Faz 3A

Structure-following anisotropy fields.

Bu script:
1. zone_id array dosyasini okur.
2. Structure zone hucrelerini otomatik component'lere ayirir.
3. Her structural component icin yerel bearing hesaplar.
4. Tum grid icin en yakin structure distance / influence alanlari uretir.
5. Structure-following ahmax, ahmin, avert, bearing alanlari uretir.
6. Structure-following non-stationary Kh / Kvmul / Kv realization ornekleri uretir.
7. Faz-3 kontrol figurleri ve ozet dosyalari olusturur.

Not:
Bu adim henuz PESTPP-IES'i calistirmaz.
Sonraki adimda bu structure-following prior alanlarini yeni bir prior ensemble'a baglayacagiz.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter, label, rotate
from scipy.spatial import cKDTree


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(project_root: Path) -> dict:
    config_path = project_root / "config" / "demo04_config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config dosyasi bulunamadi: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_zone_id(project_root: Path) -> np.ndarray:
    zone_path = project_root / "model" / "input_arrays" / "zone_id.npy"

    if not zone_path.exists():
        raise FileNotFoundError(
            f"zone_id.npy bulunamadi: {zone_path}\n"
            "Once scripts/01_build_mf6_model.py scriptini calistir."
        )

    return np.load(zone_path)


def load_sva_fields(project_root: Path) -> dict[str, np.ndarray]:
    sva_dir = project_root / "data" / "processed" / "sva_fields"

    required = [
        "expected_kh",
        "expected_kvmul",
        "expected_kv",
        "mean_log10_kh",
        "mean_log10_kvmul",
        "sd_logkh",
        "sd_logkvmul",
        "ahmax",
        "ahmin",
        "avert",
        "bearing",
        "dip",
        "rake",
    ]

    fields = {}

    for name in required:
        path = sva_dir / f"{name}.npy"

        if not path.exists():
            raise FileNotFoundError(
                f"SVA field bulunamadi: {path}\n"
                "Once scripts/02_create_truth_k_fields.py scriptini calistir."
            )

        fields[name] = np.load(path)

    return fields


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


def calculate_component_bearing(x: np.ndarray, y: np.ndarray) -> float:
    """
    PCA tabanli major-axis bearing hesaplar.

    Bearing eksenel yorumlanir:
    - 0 derece: kuzey-guney yonelimi
    - 90 derece: dogu-bati yonelimi
    """

    if len(x) < 3:
        return 90.0

    coords = np.column_stack([x, y])
    coords = coords - coords.mean(axis=0)

    cov = np.cov(coords.T)

    if not np.all(np.isfinite(cov)):
        return 90.0

    eigvals, eigvecs = np.linalg.eigh(cov)
    major_vec = eigvecs[:, int(np.argmax(eigvals))]

    dx = float(major_vec[0])
    dy = float(major_vec[1])

    bearing = np.degrees(np.arctan2(dx, dy))
    bearing = bearing % 180.0

    return float(bearing)


def identify_structure_components(
    zone_id: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Her layer icinde structure zone hucrelerini connected component'lere ayirir.
    """

    nlay = zone_id.shape[0]
    component_id = np.zeros_like(zone_id, dtype=int)

    records = []
    current_component = 1

    structure_2d = np.ones((3, 3), dtype=int)

    for k in range(nlay):
        structure_mask = zone_id[k] == 3

        if not np.any(structure_mask):
            continue

        labeled, ncomp = label(structure_mask, structure=structure_2d)

        for local_id in range(1, ncomp + 1):
            mask = labeled == local_id

            if not np.any(mask):
                continue

            component_id[k][mask] = current_component

            x = xx[k][mask]
            y = yy[k][mask]

            bearing = calculate_component_bearing(x, y)

            records.append(
                {
                    "component_id": current_component,
                    "layer": int(k),
                    "layer_one_based": int(k + 1),
                    "n_cells": int(mask.sum()),
                    "x_mean": float(np.mean(x)),
                    "y_mean": float(np.mean(y)),
                    "bearing": float(bearing),
                    "x_min": float(np.min(x)),
                    "x_max": float(np.max(x)),
                    "y_min": float(np.min(y)),
                    "y_max": float(np.max(y)),
                }
            )

            current_component += 1

    components = pd.DataFrame(records)

    if components.empty:
        raise ValueError("Structure zone bulunamadi. zone_id == 3 hucre yok.")

    return component_id, components


def build_nearest_structure_fields(
    zone_id: np.ndarray,
    component_id: np.ndarray,
    components: pd.DataFrame,
    xx: np.ndarray,
    yy: np.ndarray,
    zz: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Tum grid icin en yakin structure cell, distance, nearest component ve bearing alanlarini uretir.
    """

    vertical_scale = 3.0

    structure_mask = component_id > 0

    source_xyz = np.column_stack(
        [
            xx[structure_mask].ravel(),
            yy[structure_mask].ravel(),
            zz[structure_mask].ravel() * vertical_scale,
        ]
    )

    source_component = component_id[structure_mask].ravel()

    target_xyz = np.column_stack(
        [
            xx.ravel(),
            yy.ravel(),
            zz.ravel() * vertical_scale,
        ]
    )

    tree = cKDTree(source_xyz)
    distance, nearest_index = tree.query(target_xyz, k=1)

    nearest_component = source_component[nearest_index].reshape(zone_id.shape)
    distance_3d = distance.reshape(zone_id.shape)

    comp_to_bearing = {
        int(row["component_id"]): float(row["bearing"])
        for _, row in components.iterrows()
    }

    nearest_bearing = np.zeros_like(distance_3d, dtype=float)

    for comp_id, bearing in comp_to_bearing.items():
        nearest_bearing[nearest_component == comp_id] = bearing

    influence_decay = 175.0
    influence = np.exp(-((distance_3d / influence_decay) ** 2))
    influence[structure_mask] = 1.0

    return {
        "structure_distance": distance_3d,
        "structure_influence": influence,
        "nearest_structure_component": nearest_component.astype(int),
        "nearest_structure_bearing": nearest_bearing,
    }


def mix_structure_following_fields(
    sva_fields: dict[str, np.ndarray],
    nearest_fields: dict[str, np.ndarray],
    zone_id: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Faz-2 SVA alanlarini structure-following alanlarla karistirir.
    """

    influence = nearest_fields["structure_influence"]
    nearest_bearing = nearest_fields["nearest_structure_bearing"]

    structure_mask = zone_id == 3

    target_ahmax = np.full_like(influence, 500.0, dtype=float)
    target_ahmin = np.full_like(influence, 25.0, dtype=float)
    target_avert = np.full_like(influence, 150.0, dtype=float)
    target_sd_logkh = np.full_like(influence, 0.45, dtype=float)
    target_sd_logkvmul = np.full_like(influence, 0.22, dtype=float)

    sf_bearing = sva_fields["bearing"].copy()
    sf_bearing[influence > 0.05] = nearest_bearing[influence > 0.05]

    sf_ahmax = (1.0 - influence) * sva_fields["ahmax"] + influence * target_ahmax
    sf_ahmin = (1.0 - influence) * sva_fields["ahmin"] + influence * target_ahmin
    sf_avert = (1.0 - influence) * sva_fields["avert"] + influence * target_avert

    sf_sd_logkh = (1.0 - influence) * sva_fields["sd_logkh"] + influence * target_sd_logkh
    sf_sd_logkvmul = (1.0 - influence) * sva_fields["sd_logkvmul"] + influence * target_sd_logkvmul

    sf_ahmax[structure_mask] = 500.0
    sf_ahmin[structure_mask] = 25.0
    sf_avert[structure_mask] = 150.0
    sf_sd_logkh[structure_mask] = 0.45
    sf_sd_logkvmul[structure_mask] = 0.22
    sf_bearing[structure_mask] = nearest_bearing[structure_mask]

    fields = {
        "expected_kh": sva_fields["expected_kh"],
        "expected_kvmul": sva_fields["expected_kvmul"],
        "expected_kv": sva_fields["expected_kv"],
        "mean_log10_kh": sva_fields["mean_log10_kh"],
        "mean_log10_kvmul": sva_fields["mean_log10_kvmul"],
        "sf_sd_logkh": np.clip(sf_sd_logkh, 0.01, 1.5),
        "sf_sd_logkvmul": np.clip(sf_sd_logkvmul, 0.01, 1.5),
        "sf_ahmax": np.clip(sf_ahmax, 5.0, 2000.0),
        "sf_ahmin": np.clip(sf_ahmin, 5.0, 2000.0),
        "sf_avert": np.clip(sf_avert, 1.0, 500.0),
        "sf_bearing": sf_bearing,
        "dip": sva_fields["dip"],
        "rake": sva_fields["rake"],
        "structure_distance": nearest_fields["structure_distance"],
        "structure_influence": nearest_fields["structure_influence"],
        "nearest_structure_component": nearest_fields["nearest_structure_component"],
        "nearest_structure_bearing": nearest_fields["nearest_structure_bearing"],
    }

    return fields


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
    sf_fields: dict[str, np.ndarray],
    layer_thickness: float,
) -> np.ndarray:
    out = field.copy()

    for zid in sorted(np.unique(zone_id)):
        mask = zone_id == zid
        sigma_z = float(np.nanmedian(sf_fields["sf_avert"][mask])) / layer_thickness / 3.0
        sigma_z = max(sigma_z, 0.25)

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


def generate_structure_following_standard_field(
    cfg: dict,
    zone_id: np.ndarray,
    component_id: np.ndarray,
    sf_fields: dict[str, np.ndarray],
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

            if zid_int == 3:
                continue

            mask2d = zone_id[k] == zid_int

            if not np.any(mask2d):
                continue

            ahmax_m = float(np.nanmedian(sf_fields["sf_ahmax"][k][mask2d]))
            ahmin_m = float(np.nanmedian(sf_fields["sf_ahmin"][k][mask2d]))
            bearing = float(np.nanmedian(sf_fields["sf_bearing"][k][mask2d]))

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

        comp_ids = sorted([int(c) for c in np.unique(component_id[k]) if int(c) > 0])

        for comp in comp_ids:
            mask2d = component_id[k] == comp

            if not np.any(mask2d):
                continue

            ahmax_m = float(np.nanmedian(sf_fields["sf_ahmax"][k][mask2d]))
            ahmin_m = float(np.nanmedian(sf_fields["sf_ahmin"][k][mask2d]))
            bearing = float(np.nanmedian(sf_fields["sf_bearing"][k][mask2d]))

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

    out = vertical_blend_by_zone(out, zone_id, sf_fields, layer_thickness)
    out = normalize_by_zone(out, zone_id)

    return out


def generate_sample_realizations(
    project_root: Path,
    cfg: dict,
    zone_id: np.ndarray,
    component_id: np.ndarray,
    sf_fields: dict[str, np.ndarray],
    nreal: int = 12,
    nsave: int = 5,
) -> pd.DataFrame:
    out_dir = project_root / "data" / "processed" / "phase3_structure_following" / "realizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for ireal in range(nreal):
        real_name = f"sf_real_{ireal + 1:03d}"

        kh_std = generate_structure_following_standard_field(
            cfg=cfg,
            zone_id=zone_id,
            component_id=component_id,
            sf_fields=sf_fields,
            seed=31000 + ireal * 19,
        )

        kvmul_std = generate_structure_following_standard_field(
            cfg=cfg,
            zone_id=zone_id,
            component_id=component_id,
            sf_fields=sf_fields,
            seed=41000 + ireal * 19,
        )

        log10_kh = sf_fields["mean_log10_kh"] + sf_fields["sf_sd_logkh"] * kh_std
        log10_kvmul = sf_fields["mean_log10_kvmul"] + sf_fields["sf_sd_logkvmul"] * kvmul_std

        kh = np.power(10.0, log10_kh)
        kvmul = np.power(10.0, log10_kvmul)
        kv = kh * kvmul

        kh = np.clip(kh, 0.002, 50.0)
        kvmul = np.clip(kvmul, 0.005, 5.0)
        kv = np.clip(kv, 0.0005, 50.0)

        records.append(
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

        if ireal < nsave:
            np.save(out_dir / f"{real_name}_kh.npy", kh)
            np.save(out_dir / f"{real_name}_kvmul.npy", kvmul)
            np.save(out_dir / f"{real_name}_kv.npy", kv)
            np.save(out_dir / f"{real_name}_kh_std_field.npy", kh_std)
            np.save(out_dir / f"{real_name}_kvmul_std_field.npy", kvmul_std)

    summary = pd.DataFrame(records)
    summary.to_csv(out_dir / "structure_following_realization_summary.csv", index=False)

    return summary


def write_outputs(
    project_root: Path,
    component_id: np.ndarray,
    components: pd.DataFrame,
    sf_fields: dict[str, np.ndarray],
    realization_summary: pd.DataFrame,
) -> None:
    out_dir = project_root / "data" / "processed" / "phase3_structure_following"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "structure_component_id.npy", component_id)
    components.to_csv(out_dir / "structure_components.csv", index=False)

    for name, arr in sf_fields.items():
        np.save(out_dir / f"{name}.npy", arr)

    summary = {
        "n_components": int(len(components)),
        "n_realizations": int(len(realization_summary)),
        "mean_structure_influence": float(np.nanmean(sf_fields["structure_influence"])),
        "max_structure_distance": float(np.nanmax(sf_fields["structure_distance"])),
        "sf_ahmax_mean": float(np.nanmean(sf_fields["sf_ahmax"])),
        "sf_ahmin_mean": float(np.nanmean(sf_fields["sf_ahmin"])),
        "sf_avert_mean": float(np.nanmean(sf_fields["sf_avert"])),
        "sf_sd_logkh_mean": float(np.nanmean(sf_fields["sf_sd_logkh"])),
        "sf_sd_logkvmul_mean": float(np.nanmean(sf_fields["sf_sd_logkvmul"])),
    }

    with open(out_dir / "phase3_structure_following_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "phase3_structure_following_summary.txt", "w", encoding="utf-8") as f:
        f.write("Demo-04 Phase 3A Structure-Following Anisotropy Summary\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Structure component sayisi: {summary['n_components']}\n")
        f.write(f"Realization sayisi        : {summary['n_realizations']}\n\n")
        f.write(f"Mean structure influence  : {summary['mean_structure_influence']:.4f}\n")
        f.write(f"Max structure distance    : {summary['max_structure_distance']:.2f} m\n")
        f.write(f"Mean sf_ahmax             : {summary['sf_ahmax_mean']:.2f} m\n")
        f.write(f"Mean sf_ahmin             : {summary['sf_ahmin_mean']:.2f} m\n")
        f.write(f"Mean sf_avert             : {summary['sf_avert_mean']:.2f} m\n")
        f.write(f"Mean sf_sd_logkh          : {summary['sf_sd_logkh_mean']:.4f}\n")
        f.write(f"Mean sf_sd_logkvmul       : {summary['sf_sd_logkvmul_mean']:.4f}\n\n")
        f.write("Structure components:\n")
        f.write(components.to_string(index=False))
        f.write("\n\nRealization summary head:\n")
        f.write(realization_summary.head().to_string(index=False))


def plot_fields(
    project_root: Path,
    zone_id: np.ndarray,
    component_id: np.ndarray,
    sf_fields: dict[str, np.ndarray],
) -> None:
    fig_dir = project_root / "model" / "figures" / "phase3_structure_following"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_layer = min(3, zone_id.shape[0] - 1)

    plot_items = [
        ("structure_distance", "Distance to nearest structure (m)"),
        ("structure_influence", "Structure influence (-)"),
        ("nearest_structure_component", "Nearest structure component"),
        ("sf_bearing", "Structure-following bearing (degree)"),
        ("sf_ahmax", "Structure-following ahmax (m)"),
        ("sf_ahmin", "Structure-following ahmin (m)"),
        ("sf_avert", "Structure-following avert (m)"),
        ("sf_sd_logkh", "Structure-following sd log10 Kh"),
        ("sf_sd_logkvmul", "Structure-following sd log10 Kvmul"),
    ]

    for name, title in plot_items:
        arr = sf_fields[name][plot_layer]

        plt.figure(figsize=(8, 5))
        plt.imshow(arr)
        plt.colorbar(label=title)
        plt.title(f"Phase 3A - {title} - Layer {plot_layer + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"phase3_{name}_layer_{plot_layer + 1:02d}.png", dpi=220)
        plt.close()

    plt.figure(figsize=(8, 5))
    plt.imshow(component_id[plot_layer])
    plt.colorbar(label="Structure component ID")
    plt.title(f"Structure Components - Layer {plot_layer + 1}")
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.tight_layout()
    plt.savefig(fig_dir / f"phase3_structure_components_layer_{plot_layer + 1:02d}.png", dpi=220)
    plt.close()


def plot_sample_realization(project_root: Path, zone_id: np.ndarray) -> None:
    fig_dir = project_root / "model" / "figures" / "phase3_structure_following"
    fig_dir.mkdir(parents=True, exist_ok=True)

    real_dir = project_root / "data" / "processed" / "phase3_structure_following" / "realizations"

    kh_path = real_dir / "sf_real_001_kh.npy"
    kvmul_path = real_dir / "sf_real_001_kvmul.npy"
    kv_path = real_dir / "sf_real_001_kv.npy"

    if not kh_path.exists():
        return

    kh = np.load(kh_path)
    kvmul = np.load(kvmul_path)
    kv = np.load(kv_path)

    plot_layer = min(3, zone_id.shape[0] - 1)

    for arr, name, title in [
        (kh, "kh", "Kh"),
        (kvmul, "kvmul", "Kvmul"),
        (kv, "kv", "Kv"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.imshow(np.log10(arr[plot_layer]))
        plt.colorbar(label=f"log10 {title}")
        plt.title(f"Structure-Following Realization 001 - {title} - Layer {plot_layer + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"phase3_sf_real_001_{name}_layer_{plot_layer + 1:02d}.png", dpi=220)
        plt.close()


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    print("\nDemo-04 | Phase 3A: Structure-following anisotropy")
    print(f"Project root: {project_root}")

    zone_id = load_zone_id(project_root)
    sva_fields = load_sva_fields(project_root)
    xx, yy, zz = make_grid_coordinates(cfg)

    component_id, components = identify_structure_components(
        zone_id=zone_id,
        xx=xx,
        yy=yy,
    )

    nearest_fields = build_nearest_structure_fields(
        zone_id=zone_id,
        component_id=component_id,
        components=components,
        xx=xx,
        yy=yy,
        zz=zz,
    )

    sf_fields = mix_structure_following_fields(
        sva_fields=sva_fields,
        nearest_fields=nearest_fields,
        zone_id=zone_id,
    )

    realization_summary = generate_sample_realizations(
        project_root=project_root,
        cfg=cfg,
        zone_id=zone_id,
        component_id=component_id,
        sf_fields=sf_fields,
        nreal=12,
        nsave=5,
    )

    write_outputs(
        project_root=project_root,
        component_id=component_id,
        components=components,
        sf_fields=sf_fields,
        realization_summary=realization_summary,
    )

    plot_fields(
        project_root=project_root,
        zone_id=zone_id,
        component_id=component_id,
        sf_fields=sf_fields,
    )

    plot_sample_realization(project_root, zone_id)

    print("\nPhase 3A tamamlandi.")

    print("\nStructure components:")
    print(components.to_string(index=False))

    print("\nRealization summary:")
    print(realization_summary.head().to_string(index=False))

    print("\nAna ciktilar:")
    print("  data/processed/phase3_structure_following/")
    print("  model/figures/phase3_structure_following/")

    print("\nSonraki adim:")
    print("  Structure-following prior ensemble'i PESTPP-IES'e baglayacagiz.")


if __name__ == "__main__":
    main()