"""
05_build_prior_ensemble.py

Demo-04 | Faz 1

Bu script:
1. Step 04'te oluşturulan pilot point parametre tablosunu okur.
2. Kh ve Kvmul log10 multiplier parametreleri için prior ensemble üretir.
3. Prior ensemble değerlerini parametre bounds içinde tutar.
4. Örnek birkaç realization için Kh/Kv alanlarını üretir.
5. Prior ensemble istatistiklerini ve kontrol grafiklerini yazar.

Bu aşamada MODFLOW çalıştırılmaz.
Bir sonraki adımda bu prior ensemble PESTPP-IES kurulumunda kullanılacak.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(project_root: Path) -> dict:
    config_path = project_root / "config" / "demo04_config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config dosyasi bulunamadi: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_arrays(project_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr_dir = project_root / "model" / "input_arrays"

    kh_path = arr_dir / "kh_initial.npy"
    kv_path = arr_dir / "kv_initial.npy"
    zone_path = arr_dir / "zone_id.npy"

    missing = [p for p in [kh_path, kv_path, zone_path] if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Gerekli array dosyalari bulunamadi:\n"
            + "\n".join(str(p) for p in missing)
            + "\nOnce scripts/01_build_mf6_model.py scriptini calistir."
        )

    kh = np.load(kh_path)
    kv = np.load(kv_path)
    zone_id = np.load(zone_path)

    return kh, kv, zone_id


def load_pilot_point_files(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    return pilot_points, parameter_table


def create_prior_parameter_ensemble(
    cfg: dict,
    parameter_table: pd.DataFrame,
    seed: int = 202606,
) -> pd.DataFrame:
    """
    Parametre prior ensemble üretir.

    Her parametre için:
        par ~ Normal(prior_mean, prior_std)

    Sonra parlbnd/parubnd sınırlarına kırpılır.

    Parametreler log10 multiplier olarak tanımlıdır:
        Kh_new    = Kh_base * 10 ** kh_log10_multiplier
        Kvmul_new = Kvmul_base * 10 ** kvmul_log10_multiplier
    """

    nreal = int(cfg["ies"]["n_realizations"])
    rng = np.random.default_rng(seed)

    par_names = parameter_table["parnme"].astype(str).tolist()
    ensemble = pd.DataFrame(
        index=[f"real_{i + 1:03d}" for i in range(nreal)],
        columns=par_names,
        dtype=float,
    )

    for _, row in parameter_table.iterrows():
        parnme = str(row["parnme"])
        mean = float(row["prior_mean"])
        std = float(row["prior_std"])
        lb = float(row["parlbnd"])
        ub = float(row["parubnd"])

        values = rng.normal(loc=mean, scale=std, size=nreal)
        values = np.clip(values, lb, ub)

        ensemble[parnme] = values

    return ensemble


def inverse_distance_interpolate(
    source_xy: np.ndarray,
    source_values: np.ndarray,
    target_xy: np.ndarray,
    n_neighbors: int = 8,
    power: float = 2.0,
) -> np.ndarray:
    """
    Basit IDW interpolasyon.

    Aynı layer içindeki pilot point değerlerini hücre merkezlerine taşır.
    """

    if len(source_xy) == 0:
        raise ValueError("IDW icin source point yok.")

    tree = cKDTree(source_xy)

    k = min(n_neighbors, len(source_xy))
    distances, indices = tree.query(target_xy, k=k)

    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    distances = np.asarray(distances, dtype=float)
    indices = np.asarray(indices, dtype=int)

    exact = distances <= 1.0e-12

    weights = 1.0 / np.maximum(distances, 1.0e-12) ** power
    weights_sum = np.sum(weights, axis=1)

    interpolated = np.sum(weights * source_values[indices], axis=1) / weights_sum

    # Hedef nokta doğrudan pilot point üzerine denk gelirse tam değeri kullan.
    exact_rows = np.where(np.any(exact, axis=1))[0]

    for r in exact_rows:
        first_exact = np.where(exact[r])[0][0]
        interpolated[r] = source_values[indices[r, first_exact]]

    return interpolated


def build_multiplier_grids_for_realization(
    cfg: dict,
    pilot_points: pd.DataFrame,
    realization: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bir prior realization için Kh ve Kvmul log10 multiplier gridlerini üretir.
    """

    mcfg = cfg["model"]

    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])

    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])

    x_centers = (np.arange(ncol) + 0.5) * delr
    y_centers = (np.arange(nrow) + 0.5) * delc
    xx, yy = np.meshgrid(x_centers, y_centers)
    target_xy = np.column_stack([xx.ravel(), yy.ravel()])

    kh_mult_grid = np.zeros((nlay, nrow, ncol), dtype=float)
    kvmul_mult_grid = np.zeros((nlay, nrow, ncol), dtype=float)

    for k in range(nlay):
        pp_layer = pilot_points[pilot_points["k"] == k].copy()

        if pp_layer.empty:
            raise RuntimeError(f"Layer {k + 1} icin pilot point bulunamadi.")

        source_xy = pp_layer[["x", "y"]].to_numpy(dtype=float)

        kh_values = np.array(
            [float(realization[str(par)]) for par in pp_layer["kh_par"]],
            dtype=float,
        )

        kvmul_values = np.array(
            [float(realization[str(par)]) for par in pp_layer["kvmul_par"]],
            dtype=float,
        )

        kh_interp = inverse_distance_interpolate(
            source_xy=source_xy,
            source_values=kh_values,
            target_xy=target_xy,
            n_neighbors=8,
            power=2.0,
        )

        kvmul_interp = inverse_distance_interpolate(
            source_xy=source_xy,
            source_values=kvmul_values,
            target_xy=target_xy,
            n_neighbors=8,
            power=2.0,
        )

        kh_mult_grid[k] = kh_interp.reshape((nrow, ncol))
        kvmul_mult_grid[k] = kvmul_interp.reshape((nrow, ncol))

    return kh_mult_grid, kvmul_mult_grid


def build_k_fields_from_realization(
    cfg: dict,
    pilot_points: pd.DataFrame,
    realization: pd.Series,
    kh_base: np.ndarray,
    kv_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prior realization parametrelerinden Kh, Kvmul ve Kv alanları üretir.
    """

    kh_mult_grid, kvmul_mult_grid = build_multiplier_grids_for_realization(
        cfg=cfg,
        pilot_points=pilot_points,
        realization=realization,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        kvmul_base = np.where(kh_base > 0.0, kv_base / kh_base, 0.1)

    kh_real = kh_base * np.power(10.0, kh_mult_grid)
    kvmul_real = kvmul_base * np.power(10.0, kvmul_mult_grid)

    # Aşırı değerleri önlemek için güvenlik kırpması.
    kh_real = np.clip(kh_real, 0.005, 50.0)
    kvmul_real = np.clip(kvmul_real, 0.01, 5.0)

    kv_real = kh_real * kvmul_real
    kv_real = np.clip(kv_real, 0.0005, 50.0)

    return kh_real, kv_real, kh_mult_grid, kvmul_mult_grid


def write_prior_ensemble_outputs(
    project_root: Path,
    prior_ensemble: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> None:
    prior_dir = project_root / "pest" / "prior_ensemble"
    processed_dir = project_root / "data" / "processed"

    prior_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    ensemble_out = prior_dir / "demo04_prior_par_ensemble.csv"
    prior_ensemble.to_csv(ensemble_out, index_label="real_name")

    stats = []

    for parnme in prior_ensemble.columns:
        values = prior_ensemble[parnme].to_numpy(dtype=float)
        par_info = parameter_table[parameter_table["parnme"] == parnme].iloc[0]

        stats.append(
            {
                "parnme": parnme,
                "pargp": par_info["pargp"],
                "parameter_type": par_info["parameter_type"],
                "prior_mean_target": float(par_info["prior_mean"]),
                "prior_std_target": float(par_info["prior_std"]),
                "ensemble_mean": float(np.mean(values)),
                "ensemble_std": float(np.std(values, ddof=1)),
                "ensemble_min": float(np.min(values)),
                "ensemble_max": float(np.max(values)),
                "parlbnd": float(par_info["parlbnd"]),
                "parubnd": float(par_info["parubnd"]),
            }
        )

    stats_df = pd.DataFrame(stats)
    stats_out = processed_dir / "prior_ensemble_parameter_summary.csv"
    stats_df.to_csv(stats_out, index=False)


def plot_prior_parameter_histograms(
    project_root: Path,
    prior_ensemble: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    kh_params = parameter_table.loc[
        parameter_table["parameter_type"] == "kh_log10_multiplier", "parnme"
    ].astype(str).tolist()

    kv_params = parameter_table.loc[
        parameter_table["parameter_type"] == "kvmul_log10_multiplier", "parnme"
    ].astype(str).tolist()

    kh_values = prior_ensemble[kh_params].to_numpy(dtype=float).ravel()
    kv_values = prior_ensemble[kv_params].to_numpy(dtype=float).ravel()

    plt.figure(figsize=(8, 5))
    plt.hist(kh_values, bins=40)
    plt.xlabel("Kh log10 multiplier")
    plt.ylabel("Frequency")
    plt.title("Prior Ensemble Distribution - Kh Multipliers")
    plt.tight_layout()
    plt.savefig(fig_dir / "prior_hist_kh_log10_multipliers.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(kv_values, bins=40)
    plt.xlabel("Kvmul log10 multiplier")
    plt.ylabel("Frequency")
    plt.title("Prior Ensemble Distribution - Kvmul Multipliers")
    plt.tight_layout()
    plt.savefig(fig_dir / "prior_hist_kvmul_log10_multipliers.png", dpi=200)
    plt.close()


def plot_sample_prior_realizations(
    project_root: Path,
    cfg: dict,
    pilot_points: pd.DataFrame,
    prior_ensemble: pd.DataFrame,
    kh_base: np.ndarray,
    kv_base: np.ndarray,
    zone_id: np.ndarray,
) -> None:
    fig_dir = project_root / "model" / "figures"
    sample_dir = project_root / "pest" / "prior_ensemble" / "sample_fields"

    fig_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    nlay = kh_base.shape[0]
    plot_layer = min(3, nlay - 1)

    sample_realizations = list(prior_ensemble.index[:3])

    sample_summary = []

    for real_name in sample_realizations:
        realization = prior_ensemble.loc[real_name]

        kh_real, kv_real, kh_mult, kvmul_mult = build_k_fields_from_realization(
            cfg=cfg,
            pilot_points=pilot_points,
            realization=realization,
            kh_base=kh_base,
            kv_base=kv_base,
        )

        np.save(sample_dir / f"{real_name}_kh.npy", kh_real)
        np.save(sample_dir / f"{real_name}_kv.npy", kv_real)
        np.save(sample_dir / f"{real_name}_kh_log10_mult.npy", kh_mult)
        np.save(sample_dir / f"{real_name}_kvmul_log10_mult.npy", kvmul_mult)

        sample_summary.append(
            {
                "real_name": real_name,
                "kh_min": float(np.min(kh_real)),
                "kh_mean": float(np.mean(kh_real)),
                "kh_max": float(np.max(kh_real)),
                "kv_min": float(np.min(kv_real)),
                "kv_mean": float(np.mean(kv_real)),
                "kv_max": float(np.max(kv_real)),
            }
        )

        plt.figure(figsize=(8, 5))
        plt.imshow(kh_real[plot_layer])
        plt.colorbar(label="Kh (m/day)")
        plt.title(f"Prior Realization {real_name} - Kh Layer {plot_layer + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"prior_{real_name}_kh_layer_{plot_layer + 1:02d}.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.imshow(kv_real[plot_layer])
        plt.colorbar(label="Kv (m/day)")
        plt.title(f"Prior Realization {real_name} - Kv Layer {plot_layer + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"prior_{real_name}_kv_layer_{plot_layer + 1:02d}.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.imshow(kh_mult[plot_layer])
        plt.colorbar(label="Kh log10 multiplier")
        plt.title(f"Prior Realization {real_name} - Kh Multiplier Layer {plot_layer + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"prior_{real_name}_kh_multiplier_layer_{plot_layer + 1:02d}.png", dpi=200)
        plt.close()

    summary_df = pd.DataFrame(sample_summary)
    summary_df.to_csv(sample_dir / "sample_prior_field_summary.csv", index=False)

    # Base field ile zone karşılaştırma kontrolü
    plt.figure(figsize=(8, 5))
    plt.imshow(zone_id[plot_layer])
    plt.colorbar(label="Zone ID")
    plt.title(f"Zone ID - Layer {plot_layer + 1}")
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.tight_layout()
    plt.savefig(fig_dir / f"prior_reference_zone_layer_{plot_layer + 1:02d}.png", dpi=200)
    plt.close()


def write_metadata(
    project_root: Path,
    cfg: dict,
    prior_ensemble: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> None:
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "n_realizations": int(len(prior_ensemble)),
        "n_parameters": int(len(prior_ensemble.columns)),
        "n_kh_parameters": int(
            (parameter_table["parameter_type"] == "kh_log10_multiplier").sum()
        ),
        "n_kvmul_parameters": int(
            (parameter_table["parameter_type"] == "kvmul_log10_multiplier").sum()
        ),
        "random_seed": 202606,
        "parameterization": {
            "kh": "Kh_new = Kh_base * 10 ** kh_log10_multiplier",
            "kvmul": "Kvmul_new = Kvmul_base * 10 ** kvmul_log10_multiplier",
            "kv": "Kv_new = Kh_new * Kvmul_new",
        },
        "ies_settings_from_config": cfg["ies"],
    }

    with open(processed_dir / "prior_ensemble_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(processed_dir / "prior_ensemble_metadata.txt", "w", encoding="utf-8") as f:
        f.write("Demo-04 Prior Ensemble Metadata\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Number of realizations: {metadata['n_realizations']}\n")
        f.write(f"Number of parameters: {metadata['n_parameters']}\n")
        f.write(f"Kh parameters: {metadata['n_kh_parameters']}\n")
        f.write(f"Kvmul parameters: {metadata['n_kvmul_parameters']}\n")
        f.write(f"Random seed: {metadata['random_seed']}\n\n")
        f.write("Parameterization:\n")
        for key, value in metadata["parameterization"].items():
            f.write(f"  {key}: {value}\n")


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    print("\nDemo-04 | Step 05: Building prior parameter ensemble")
    print(f"Project root: {project_root}")

    kh_base, kv_base, zone_id = load_model_arrays(project_root)
    pilot_points, parameter_table = load_pilot_point_files(project_root)

    prior_ensemble = create_prior_parameter_ensemble(
        cfg=cfg,
        parameter_table=parameter_table,
        seed=202606,
    )

    write_prior_ensemble_outputs(
        project_root=project_root,
        prior_ensemble=prior_ensemble,
        parameter_table=parameter_table,
    )

    plot_prior_parameter_histograms(
        project_root=project_root,
        prior_ensemble=prior_ensemble,
        parameter_table=parameter_table,
    )

    plot_sample_prior_realizations(
        project_root=project_root,
        cfg=cfg,
        pilot_points=pilot_points,
        prior_ensemble=prior_ensemble,
        kh_base=kh_base,
        kv_base=kv_base,
        zone_id=zone_id,
    )

    write_metadata(
        project_root=project_root,
        cfg=cfg,
        prior_ensemble=prior_ensemble,
        parameter_table=parameter_table,
    )

    ensemble_out = project_root / "pest" / "prior_ensemble" / "demo04_prior_par_ensemble.csv"
    stats_out = project_root / "data" / "processed" / "prior_ensemble_parameter_summary.csv"

    print("\nPrior ensemble dosyalari yazildi:")
    print(f"  {ensemble_out}")
    print(f"  {stats_out}")

    print("\nOzet:")
    print(f"  Realization sayisi : {len(prior_ensemble)}")
    print(f"  Parametre sayisi   : {len(prior_ensemble.columns)}")
    print(f"  Minimum parameter  : {prior_ensemble.min().min():.4f}")
    print(f"  Maximum parameter  : {prior_ensemble.max().max():.4f}")

    print("\nOlusan kontrol figurleri:")
    print("  model/figures/prior_hist_kh_log10_multipliers.png")
    print("  model/figures/prior_hist_kvmul_log10_multipliers.png")
    print("  model/figures/prior_real_001_kh_layer_04.png")
    print("  model/figures/prior_real_001_kv_layer_04.png")

    print("\nStep 05 tamamlandi.")


if __name__ == "__main__":
    main()