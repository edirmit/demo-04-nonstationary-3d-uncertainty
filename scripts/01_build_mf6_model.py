"""
01_build_mf6_model.py

Demo-04 | Faz 1

Bu script:
1. Küçük ve kontrollü bir 3D MODFLOW 6 modeli kurar.
2. Host rock, regolith ve structural high-K zone içeren başlangıç Kh/Kv alanları üretir.
3. Constant head boundary, recharge, pumping wells ve drain zone tanımlar.
4. MODFLOW 6 input dosyalarını yazar.
5. mf6 executable bulunursa modeli çalıştırır.
6. Kontrol amaçlı Kh/Kv haritaları ve model özet dosyası üretir.

Bu model şimdilik base/truth-like modeldir.
Bir sonraki adımda bu modelden sentetik gözlemler ve prediction değerleri üretilecek.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import flopy
import matplotlib.pyplot as plt
import numpy as np
import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(project_root: Path) -> dict:
    config_path = project_root / "config" / "demo04_config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config dosyasi bulunamadi: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_mf6_executable(project_root: Path) -> str:
    """
    Önce proje/bin içinde mf6.exe arar.
    Sonra sistem PATH içinde mf6 arar.
    Bulamazsa yine 'mf6' döndürür.
    """

    local_candidates = [
        project_root / "bin" / "mf6.exe",
        project_root / "bin" / "mf6",
    ]

    for candidate in local_candidates:
        if candidate.exists():
            return str(candidate)

    system_mf6 = shutil.which("mf6")
    if system_mf6:
        return system_mf6

    return "mf6"


def build_k_fields(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Başlangıç Kh, Kv ve zone_id alanlarını üretir.

    zone_id:
    1 = host rock
    2 = regolith
    3 = structural high-K zone
    """

    mcfg = cfg["model"]
    hcfg = cfg["hydraulic_properties"]

    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])
    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])

    host_kh = float(hcfg["host_kh"])
    regolith_kh = float(hcfg["regolith_kh"])
    structure_kh = float(hcfg["structure_kh"])

    host_kv_ratio = float(hcfg["host_kv_ratio"])
    regolith_kv_ratio = float(hcfg["regolith_kv_ratio"])
    structure_kv_ratio = float(hcfg["structure_kv_ratio"])

    kh = np.full((nlay, nrow, ncol), host_kh, dtype=float)
    kv_ratio = np.full((nlay, nrow, ncol), host_kv_ratio, dtype=float)
    zone_id = np.ones((nlay, nrow, ncol), dtype=int)

    # Layer 1: regolith / weathered zone
    kh[0, :, :] = regolith_kh
    kv_ratio[0, :, :] = regolith_kv_ratio
    zone_id[0, :, :] = 2

    x = (np.arange(ncol) + 0.5) * delr
    y = (np.arange(nrow) + 0.5) * delc
    xx, yy = np.meshgrid(x, y)

    # Structural Zone A:
    # Kuzey-güney uzanımlı, hafif eğimli, yüksek geçirgenlikli zon.
    for k in range(1, nlay):
        center_x = 900.0 + 18.0 * k
        width = 60.0

        mask = (
            (np.abs(xx - center_x) <= width)
            & (yy >= 150.0)
            & (yy <= 1350.0)
        )

        kh[k, mask] = structure_kh
        kv_ratio[k, mask] = structure_kv_ratio
        zone_id[k, mask] = 3

    # Structural Zone B:
    # İkinci, daha dar ve süreksiz yüksek-K zon.
    for k in range(2, nlay):
        center_x = 1250.0 - 12.0 * k
        width = 45.0

        mask = (
            (np.abs(xx - center_x) <= width)
            & (yy >= 300.0)
            & (yy <= 1150.0)
        )

        kh[k, mask] = structure_kh * 0.75
        kv_ratio[k, mask] = structure_kv_ratio
        zone_id[k, mask] = 3

    kv = kh * kv_ratio

    return kh, kv, zone_id


def write_array_files(
    project_root: Path,
    kh: np.ndarray,
    kv: np.ndarray,
    zone_id: np.ndarray,
) -> None:
    arr_dir = project_root / "model" / "input_arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)

    np.save(arr_dir / "kh_initial.npy", kh)
    np.save(arr_dir / "kv_initial.npy", kv)
    np.save(arr_dir / "zone_id.npy", zone_id)

    for k in range(kh.shape[0]):
        np.savetxt(arr_dir / f"kh_layer_{k + 1:02d}.txt", kh[k], fmt="%.6e")
        np.savetxt(arr_dir / f"kv_layer_{k + 1:02d}.txt", kv[k], fmt="%.6e")
        np.savetxt(arr_dir / f"zone_layer_{k + 1:02d}.txt", zone_id[k], fmt="%d")


def plot_k_fields(
    project_root: Path,
    kh: np.ndarray,
    kv: np.ndarray,
    zone_id: np.ndarray,
) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    layers_to_plot = [0, kh.shape[0] // 2, kh.shape[0] - 1]

    for k in layers_to_plot:
        plt.figure(figsize=(8, 5))
        plt.imshow(kh[k])
        plt.colorbar(label="Kh (m/day)")
        plt.title(f"Initial Kh - Layer {k + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"initial_kh_layer_{k + 1:02d}.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.imshow(kv[k])
        plt.colorbar(label="Kv (m/day)")
        plt.title(f"Initial Kv - Layer {k + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"initial_kv_layer_{k + 1:02d}.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.imshow(zone_id[k])
        plt.colorbar(label="Zone ID")
        plt.title(f"Hydrogeological Zones - Layer {k + 1}")
        plt.xlabel("Column")
        plt.ylabel("Row")
        plt.tight_layout()
        plt.savefig(fig_dir / f"zone_id_layer_{k + 1:02d}.png", dpi=200)
        plt.close()


def build_mf6_model(
    project_root: Path,
    cfg: dict,
    kh: np.ndarray,
    kv: np.ndarray,
) -> flopy.mf6.MFSimulation:
    mcfg = cfg["model"]
    scfg = cfg["stresses"]

    model_name = str(mcfg["name"])

    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])

    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])
    top = float(mcfg["top"])
    layer_thickness = float(mcfg["layer_thickness"])

    mf6_ws = project_root / "model" / "mf6"
    mf6_ws.mkdir(parents=True, exist_ok=True)

    exe_name = find_mf6_executable(project_root)

    sim = flopy.mf6.MFSimulation(
        sim_name=model_name,
        version="mf6",
        exe_name=exe_name,
        sim_ws=str(mf6_ws),
    )

    flopy.mf6.ModflowTdis(
        sim,
        time_units="DAYS",
        nper=1,
        perioddata=[(1.0, 1, 1.0)],
    )

    flopy.mf6.ModflowIms(
        sim,
        print_option="SUMMARY",
        complexity="SIMPLE",
        outer_dvclose=1.0e-5,
        outer_maximum=100,
        inner_maximum=100,
        inner_dvclose=1.0e-6,
        rcloserecord=1.0e-6,
        linear_acceleration="BICGSTAB",
    )

    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=model_name,
        save_flows=True,
        print_flows=True,
    )

    botm = [top - layer_thickness * (k + 1) for k in range(nlay)]
    idomain = np.ones((nlay, nrow, ncol), dtype=int)

    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=idomain,
    )

    # Başlangıç yükü: batıdan doğuya hidrolik gradyan
    west_head = top - 8.0
    east_head = top - 28.0

    strt_2d = np.linspace(west_head, east_head, ncol)
    strt = np.tile(strt_2d, (nlay, nrow, 1))

    flopy.mf6.ModflowGwfic(gwf, strt=strt)

    flopy.mf6.ModflowGwfnpf(
        gwf,
        icelltype=0,
        k=kh,
        k33=kv,
        save_specific_discharge=True,
        save_saturation=True,
    )

    # Recharge
    recharge = float(scfg["recharge_m_per_day"])

    flopy.mf6.ModflowGwfrcha(
        gwf,
        recharge=recharge,
    )

    # Constant head boundaries: batı ve doğu sınırı
    chd_spd = []

    for k in range(nlay):
        for i in range(nrow):
            chd_spd.append(((k, i, 0), west_head))
            chd_spd.append(((k, i, ncol - 1), east_head))

    flopy.mf6.ModflowGwfchd(
        gwf,
        stress_period_data={0: chd_spd},
        save_flows=True,
    )

    # Pumping wells
    pumping_rate = float(scfg["pumping_rate_m3d"])

    wel_spd = [
        ((3, int(nrow * 0.45), int(ncol * 0.52)), pumping_rate),
        ((3, int(nrow * 0.60), int(ncol * 0.62)), pumping_rate * 0.65),
    ]

    flopy.mf6.ModflowGwfwel(
        gwf,
        stress_period_data={0: wel_spd},
        save_flows=True,
    )

    # Açık ocak / drenaj zonu temsili
    # Drain elevation her layer içinde kalacak şekilde verildi.
    drn_spd = []

    pit_rows = range(int(nrow * 0.42), int(nrow * 0.58))
    pit_cols = range(int(ncol * 0.48), int(ncol * 0.62))

    for k in [0, 1, 2]:
        drain_elevation = top - 10.0 - layer_thickness * k
        conductance = 150.0

        for i in pit_rows:
            for j in pit_cols:
                drn_spd.append(((k, i, j), drain_elevation, conductance))

    flopy.mf6.ModflowGwfdrn(
        gwf,
        stress_period_data={0: drn_spd},
        save_flows=True,
    )

    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{model_name}.hds",
        budget_filerecord=f"{model_name}.cbc",
        saverecord=[
            ("HEAD", "ALL"),
            ("BUDGET", "ALL"),
        ],
        printrecord=[
            ("HEAD", "LAST"),
            ("BUDGET", "LAST"),
        ],
    )

    return sim


def write_summary(
    project_root: Path,
    cfg: dict,
    kh: np.ndarray,
    kv: np.ndarray,
    zone_id: np.ndarray,
) -> None:
    summary = {
        "project": cfg["project"]["name"],
        "model": cfg["model"],
        "kh_min": float(np.nanmin(kh)),
        "kh_max": float(np.nanmax(kh)),
        "kh_mean": float(np.nanmean(kh)),
        "kv_min": float(np.nanmin(kv)),
        "kv_max": float(np.nanmax(kv)),
        "kv_mean": float(np.nanmean(kv)),
        "zone_counts": {
            "host_rock": int(np.sum(zone_id == 1)),
            "regolith": int(np.sum(zone_id == 2)),
            "structure": int(np.sum(zone_id == 3)),
        },
    }

    out_path = project_root / "model" / "model_setup_summary.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    txt_path = project_root / "model" / "model_setup_summary.txt"

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Demo-04 MODFLOW 6 Model Setup Summary\n")
        f.write("=" * 45 + "\n\n")
        f.write(f"Model name: {cfg['model']['name']}\n")
        f.write(
            f"Grid: {cfg['model']['nlay']} layers x "
            f"{cfg['model']['nrow']} rows x "
            f"{cfg['model']['ncol']} cols\n"
        )
        f.write(f"Cell size: {cfg['model']['delr']} m x {cfg['model']['delc']} m\n")
        f.write(f"Top elevation: {cfg['model']['top']} m\n")
        f.write(f"Layer thickness: {cfg['model']['layer_thickness']} m\n\n")

        f.write(
            f"Kh min / mean / max: "
            f"{summary['kh_min']:.4g} / "
            f"{summary['kh_mean']:.4g} / "
            f"{summary['kh_max']:.4g} m/day\n"
        )
        f.write(
            f"Kv min / mean / max: "
            f"{summary['kv_min']:.4g} / "
            f"{summary['kv_mean']:.4g} / "
            f"{summary['kv_max']:.4g} m/day\n\n"
        )

        f.write("Zone counts:\n")
        for key, value in summary["zone_counts"].items():
            f.write(f"  {key}: {value}\n")


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    print("\nDemo-04 | Step 01: Building base 3D MODFLOW 6 model")
    print(f"Project root: {project_root}")

    kh, kv, zone_id = build_k_fields(cfg)

    write_array_files(project_root, kh, kv, zone_id)
    plot_k_fields(project_root, kh, kv, zone_id)

    sim = build_mf6_model(project_root, cfg, kh, kv)
    sim.write_simulation()

    write_summary(project_root, cfg, kh, kv, zone_id)

    print("\nMODFLOW 6 input dosyalari yazildi.")
    print(f"Model workspace: {project_root / 'model' / 'mf6'}")
    print(f"Kh/Kv arrays: {project_root / 'model' / 'input_arrays'}")
    print(f"Figures: {project_root / 'model' / 'figures'}")

    print("\nMODFLOW 6 calistiriliyor...")

    try:
        success, _ = sim.run_simulation(silent=False)

        if success:
            print("\nMODFLOW 6 basariyla tamamlandi.")
            print(
                f"Head file: "
                f"{project_root / 'model' / 'mf6' / (cfg['model']['name'] + '.hds')}"
            )
            print(
                f"Budget file: "
                f"{project_root / 'model' / 'mf6' / (cfg['model']['name'] + '.cbc')}"
            )
        else:
            print("\nMODFLOW 6 calismasi basarisiz oldu.")
            print("Liste dosyasini kontrol et:")
            print(project_root / "model" / "mf6" / f"{cfg['model']['name']}.lst")

    except Exception as err:
        print("\nMODFLOW 6 calistirilamadi.")
        print("Muhtemel neden: mf6 executable PATH icinde degil veya proje/bin klasorunde yok.")
        print("Hata mesaji:")
        print(err)
        print("\nBu sorun kritik degil; model input dosyalari yazildi.")
        print("mf6.exe dosyasini proje icindeki bin klasorune koyup scripti tekrar calistirabilirsin.")


if __name__ == "__main__":
    main()