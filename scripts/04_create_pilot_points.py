"""
04_create_pilot_points.py

Demo-04 | Faz 1

Bu script:
1. Model gridine göre düzenli 3D pilot point ağı oluşturur.
2. Her pilot point için konum, layer, row, col, zone ve başlangıç Kh/Kv bilgisini yazar.
3. Kh ve Kv/Kv-multiplier için parametre isimleri üretir.
4. PESTPP-IES için kullanılacak pilot point parametre tablosu ve bounds dosyası hazırlar.
5. Pilot point dağılım haritalarını üretir.

Bu aşamada model çalıştırılmaz.
Bir sonraki adımda bu pilot point ağı kullanılarak prior ensemble üretilecek.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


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
            "Gerekli input array dosyalari bulunamadi:\n"
            + "\n".join(str(p) for p in missing)
            + "\nOnce scripts/01_build_mf6_model.py scriptini calistir."
        )

    kh = np.load(kh_path)
    kv = np.load(kv_path)
    zone_id = np.load(zone_path)

    return kh, kv, zone_id


def zone_name_from_id(zone_id_value: int) -> str:
    if zone_id_value == 2:
        return "regolith"
    if zone_id_value == 3:
        return "structure"
    return "host_rock"


def prior_std_by_zone(zone_name: str) -> tuple[float, float]:
    """
    log10 multiplier standart sapmaları.

    Bunlar conceptual point mantığındaki heterojenlik seviyesine benzer
    şekilde seçildi.

    return:
        sd_log10_kh_multiplier
        sd_log10_kvmul_multiplier
    """

    if zone_name == "regolith":
        return 0.20, 0.10

    if zone_name == "structure":
        return 0.40, 0.20

    return 0.30, 0.10


def create_pilot_points(
    cfg: dict,
    kh: np.ndarray,
    kv: np.ndarray,
    zone_id: np.ndarray,
) -> pd.DataFrame:
    mcfg = cfg["model"]

    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])

    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])
    top = float(mcfg["top"])
    layer_thickness = float(mcfg["layer_thickness"])

    # Faz 1 için düzenli pilot point ağı.
    # Çok sık seçersek PESTPP-IES yavaşlar.
    # Çok seyrek seçersek heterojenlik yeterince temsil edilmez.
    row_spacing = 8
    col_spacing = 8
    layer_spacing = 1

    rows = list(range(row_spacing // 2, nrow, row_spacing))
    cols = list(range(col_spacing // 2, ncol, col_spacing))
    layers = list(range(0, nlay, layer_spacing))

    records = []

    pp_counter = 1

    for k in layers:
        for i in rows:
            for j in cols:
                x = (j + 0.5) * delr
                y = (i + 0.5) * delc
                z = top - layer_thickness * (k + 0.5)

                zid = int(zone_id[k, i, j])
                zname = zone_name_from_id(zid)

                sd_kh, sd_kvmul = prior_std_by_zone(zname)

                kh0 = float(kh[k, i, j])
                kv0 = float(kv[k, i, j])

                if kh0 <= 0.0:
                    kvmul0 = np.nan
                else:
                    kvmul0 = kv0 / kh0

                pp_id = f"PP_{pp_counter:04d}"

                # Kısa PEST parametre isimleri.
                # PEST++ uzun isimleri destekler; yine de sade tutuyoruz.
                kh_par = f"kh{pp_counter:04d}"
                kvmul_par = f"kv{pp_counter:04d}"

                records.append(
                    {
                        "pp_id": pp_id,
                        "pp_index": pp_counter,
                        "k": k,
                        "i": i,
                        "j": j,
                        "layer": k + 1,
                        "row": i + 1,
                        "col": j + 1,
                        "x": x,
                        "y": y,
                        "z": z,
                        "zone_id": zid,
                        "zone_name": zname,
                        "kh_initial_mday": kh0,
                        "kv_initial_mday": kv0,
                        "kvmul_initial": kvmul0,
                        "kh_par": kh_par,
                        "kvmul_par": kvmul_par,
                        "kh_log10_mult_initial": 0.0,
                        "kvmul_log10_mult_initial": 0.0,
                        "sd_log10_kh": sd_kh,
                        "sd_log10_kvmul": sd_kvmul,
                    }
                )

                pp_counter += 1

    return pd.DataFrame(records)


def create_parameter_table(pilot_points: pd.DataFrame) -> pd.DataFrame:
    """
    PEST/PESTPP-IES için parametre başlangıç ve sınır tablosu üretir.

    Parametreler log10 multiplier olarak tanımlıdır:
        Kh_new = Kh_base * 10 ** kh_log10_mult
        Kvmul_new = Kvmul_base * 10 ** kvmul_log10_mult

    Örneğin:
        kh_log10_mult = 0.3 yaklaşık 2 kat artış
        kh_log10_mult = -0.3 yaklaşık yarı değer
    """

    records = []

    for _, row in pilot_points.iterrows():
        zone_name = str(row["zone_name"])

        kh_std = float(row["sd_log10_kh"])
        kvmul_std = float(row["sd_log10_kvmul"])

        # Bounds değerleri geniş tutuldu.
        # Prior ensemble üretiminde std kullanılacak.
        # Bounds PEST kontrol dosyasında güvenlik için kullanılacak.
        if zone_name == "structure":
            kh_lb, kh_ub = -1.50, 1.50
            kv_lb, kv_ub = -1.20, 1.20
        elif zone_name == "regolith":
            kh_lb, kh_ub = -1.00, 1.00
            kv_lb, kv_ub = -0.80, 0.80
        else:
            kh_lb, kh_ub = -1.20, 1.20
            kv_lb, kv_ub = -0.90, 0.90

        records.append(
            {
                "parnme": row["kh_par"],
                "parval1": 0.0,
                "parlbnd": kh_lb,
                "parubnd": kh_ub,
                "pargp": f"kh_{zone_name}",
                "scale": 1.0,
                "offset": 0.0,
                "prior_mean": 0.0,
                "prior_std": kh_std,
                "transform": "none",
                "parameter_type": "kh_log10_multiplier",
                "pp_id": row["pp_id"],
            }
        )

        records.append(
            {
                "parnme": row["kvmul_par"],
                "parval1": 0.0,
                "parlbnd": kv_lb,
                "parubnd": kv_ub,
                "pargp": f"kvmul_{zone_name}",
                "scale": 1.0,
                "offset": 0.0,
                "prior_mean": 0.0,
                "prior_std": kvmul_std,
                "transform": "none",
                "parameter_type": "kvmul_log10_multiplier",
                "pp_id": row["pp_id"],
            }
        )

    return pd.DataFrame(records)


def create_pilot_parameter_base_file(pilot_points: pd.DataFrame) -> pd.DataFrame:
    """
    İleride model preprocessor tarafından okunacak temel pilot point parametre dosyası.
    """

    df = pilot_points[
        [
            "pp_id",
            "kh_par",
            "kvmul_par",
            "kh_log10_mult_initial",
            "kvmul_log10_mult_initial",
        ]
    ].copy()

    df = df.rename(
        columns={
            "kh_log10_mult_initial": "kh_log10_mult",
            "kvmul_log10_mult_initial": "kvmul_log10_mult",
        }
    )

    return df


def plot_pilot_points(
    project_root: Path,
    pilot_points: pd.DataFrame,
    zone_id: np.ndarray,
) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    nlay = zone_id.shape[0]

    for k in range(nlay):
        pp_layer = pilot_points[pilot_points["k"] == k]

        plt.figure(figsize=(8, 5))
        plt.imshow(zone_id[k], origin="upper")
        plt.scatter(
            pp_layer["j"],
            pp_layer["i"],
            s=14,
            marker="o",
            facecolors="none",
            edgecolors="black",
            linewidths=0.7,
            label="Pilot points",
        )

        plt.title(f"Pilot Points and Hydrogeological Zones - Layer {k + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.colorbar(label="Zone ID")
        plt.legend(loc="upper right")
        plt.tight_layout()

        out_png = fig_dir / f"pilot_points_layer_{k + 1:02d}.png"
        plt.savefig(out_png, dpi=200)
        plt.close()

    # Tüm pilot pointlerin plan görünümü
    plt.figure(figsize=(8, 6))

    for zone_name, group in pilot_points.groupby("zone_name"):
        plt.scatter(group["x"], group["y"], s=18, label=zone_name)

    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Demo-04 Pilot Point Locations by Zone")
    plt.legend()
    plt.tight_layout()

    plt.savefig(fig_dir / "pilot_points_all_layers_plan.png", dpi=200)
    plt.close()


def write_summary(
    project_root: Path,
    pilot_points: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> None:
    summary = {
        "n_pilot_points": int(len(pilot_points)),
        "n_parameters": int(len(parameter_table)),
        "n_kh_parameters": int((parameter_table["parameter_type"] == "kh_log10_multiplier").sum()),
        "n_kvmul_parameters": int((parameter_table["parameter_type"] == "kvmul_log10_multiplier").sum()),
        "pilot_points_by_zone": {
            str(k): int(v)
            for k, v in pilot_points["zone_name"].value_counts().to_dict().items()
        },
        "parameters_by_group": {
            str(k): int(v)
            for k, v in parameter_table["pargp"].value_counts().to_dict().items()
        },
    }

    out_json = project_root / "data" / "processed" / "pilot_point_summary.json"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    out_txt = project_root / "data" / "processed" / "pilot_point_summary.txt"

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Demo-04 Pilot Point Summary\n")
        f.write("=" * 35 + "\n\n")
        f.write(f"Number of pilot points: {summary['n_pilot_points']}\n")
        f.write(f"Number of parameters: {summary['n_parameters']}\n")
        f.write(f"Kh parameters: {summary['n_kh_parameters']}\n")
        f.write(f"Kvmul parameters: {summary['n_kvmul_parameters']}\n\n")

        f.write("Pilot points by zone:\n")
        for key, value in summary["pilot_points_by_zone"].items():
            f.write(f"  {key}: {value}\n")

        f.write("\nParameters by group:\n")
        for key, value in summary["parameters_by_group"].items():
            f.write(f"  {key}: {value}\n")


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    print("\nDemo-04 | Step 04: Creating pilot point parameter system")
    print(f"Project root: {project_root}")

    kh, kv, zone_id = load_model_arrays(project_root)

    pilot_points = create_pilot_points(cfg, kh, kv, zone_id)
    parameter_table = create_parameter_table(pilot_points)
    pilot_parameter_base = create_pilot_parameter_base_file(pilot_points)

    processed_dir = project_root / "data" / "processed"
    templates_dir = project_root / "pest" / "templates"

    processed_dir.mkdir(parents=True, exist_ok=True)
    templates_dir.mkdir(parents=True, exist_ok=True)

    pilot_points_out = processed_dir / "pilot_points.csv"
    parameter_table_out = processed_dir / "pilot_point_parameter_bounds.csv"
    pilot_parameter_base_out = templates_dir / "pilot_point_parameters_base.csv"

    pilot_points.to_csv(pilot_points_out, index=False)
    parameter_table.to_csv(parameter_table_out, index=False)
    pilot_parameter_base.to_csv(pilot_parameter_base_out, index=False)

    plot_pilot_points(project_root, pilot_points, zone_id)
    write_summary(project_root, pilot_points, parameter_table)

    print("\nPilot point dosyalari yazildi:")
    print(f"  {pilot_points_out}")
    print(f"  {parameter_table_out}")
    print(f"  {pilot_parameter_base_out}")

    print("\nOzet:")
    print(f"  Pilot point sayisi : {len(pilot_points)}")
    print(f"  Parametre sayisi   : {len(parameter_table)}")
    print(f"  Kh parametreleri   : {(parameter_table['parameter_type'] == 'kh_log10_multiplier').sum()}")
    print(f"  Kvmul parametreleri: {(parameter_table['parameter_type'] == 'kvmul_log10_multiplier').sum()}")

    print("\nPilot point zone dagilimi:")
    print(pilot_points["zone_name"].value_counts().to_string())

    print("\nStep 04 tamamlandi.")


if __name__ == "__main__":
    main()