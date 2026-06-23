from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import flopy
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree


def get_paths() -> tuple[Path, Path, Path]:
    ies_dir = Path(__file__).resolve().parent
    project_root = ies_dir.parents[1]
    run_dir = ies_dir / "mf6_run"

    return ies_dir, project_root, run_dir


def load_config(project_root: Path) -> dict:
    config_path = project_root / "config" / "demo04_config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_mf6_executable(project_root: Path) -> str:
    local_candidates = [
        project_root / "bin" / "mf6.exe",
        project_root / "bin" / "mf6",
    ]

    for candidate in local_candidates:
        if candidate.exists():
            return str(candidate)

    found = shutil.which("mf6")
    if found:
        return found

    return "mf6"


def load_base_arrays(project_root: Path) -> tuple[np.ndarray, np.ndarray]:
    arr_dir = project_root / "model" / "input_arrays"

    kh_base = np.load(arr_dir / "kh_initial.npy")
    kv_base = np.load(arr_dir / "kv_initial.npy")

    return kh_base, kv_base


def inverse_distance_interpolate(
    source_xy: np.ndarray,
    source_values: np.ndarray,
    target_xy: np.ndarray,
    n_neighbors: int = 8,
    power: float = 2.0,
) -> np.ndarray:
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

    exact_rows = np.where(np.any(exact, axis=1))[0]

    for r in exact_rows:
        first_exact = np.where(exact[r])[0][0]
        interpolated[r] = source_values[indices[r, first_exact]]

    return interpolated


def build_multiplier_grids(
    cfg: dict,
    pilot_points: pd.DataFrame,
    pp_params: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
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

    merged = pilot_points.merge(
        pp_params[["pp_id", "kh_log10_mult", "kvmul_log10_mult"]],
        on="pp_id",
        how="left",
    )

    if merged["kh_log10_mult"].isna().any() or merged["kvmul_log10_mult"].isna().any():
        raise RuntimeError("Pilot point parameter dosyasinda eksik deger var.")

    for k in range(nlay):
        pp_layer = merged[merged["k"] == k].copy()

        source_xy = pp_layer[["x", "y"]].to_numpy(dtype=float)

        kh_values = pp_layer["kh_log10_mult"].to_numpy(dtype=float)
        kvmul_values = pp_layer["kvmul_log10_mult"].to_numpy(dtype=float)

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


def build_k_fields(
    cfg: dict,
    pilot_points: pd.DataFrame,
    pp_params: pd.DataFrame,
    kh_base: np.ndarray,
    kv_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    kh_mult_grid, kvmul_mult_grid = build_multiplier_grids(
        cfg=cfg,
        pilot_points=pilot_points,
        pp_params=pp_params,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        kvmul_base = np.where(kh_base > 0.0, kv_base / kh_base, 0.1)

    kh = kh_base * np.power(10.0, kh_mult_grid)
    kvmul = kvmul_base * np.power(10.0, kvmul_mult_grid)

    kh = np.clip(kh, 0.005, 50.0)
    kvmul = np.clip(kvmul, 0.01, 5.0)

    kv = kh * kvmul
    kv = np.clip(kv, 0.0005, 50.0)

    return kh, kv


def build_and_run_mf6(
    ies_dir: Path,
    project_root: Path,
    run_dir: Path,
    cfg: dict,
    kh: np.ndarray,
    kv: np.ndarray,
) -> tuple[Path, Path]:
    if run_dir.exists():
        shutil.rmtree(run_dir)

    run_dir.mkdir(parents=True, exist_ok=True)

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

    exe_name = find_mf6_executable(project_root)

    sim = flopy.mf6.MFSimulation(
        sim_name=model_name,
        version="mf6",
        exe_name=exe_name,
        sim_ws=str(run_dir),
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
        print_flows=False,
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

    flopy.mf6.ModflowGwfrcha(
        gwf,
        recharge=float(scfg["recharge_m_per_day"]),
    )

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
            ("BUDGET", "LAST"),
        ],
    )

    sim.write_simulation(silent=True)

    success, buff = sim.run_simulation(silent=True)

    if not success:
        with open(ies_dir / "forward_model_failed.txt", "w", encoding="utf-8") as f:
            f.write("MODFLOW 6 run failed.\n")
            f.write("\n".join(buff))
        raise RuntimeError("MODFLOW 6 run failed. forward_model_failed.txt dosyasini kontrol et.")

    hds_path = run_dir / f"{model_name}.hds"
    cbc_path = run_dir / f"{model_name}.cbc"

    return hds_path, cbc_path


def calculate_drain_outflow(cbc_path: Path) -> float:
    cbc = flopy.utils.CellBudgetFile(str(cbc_path), precision="double")

    available_records = [
        txt.decode("utf-8").strip() if isinstance(txt, bytes) else str(txt).strip()
        for txt in cbc.get_unique_record_names()
    ]

    drain_record = None

    for candidate in ["DRN", "DRAIN", "DRAINS"]:
        if candidate in available_records:
            drain_record = candidate
            break

    if drain_record is None:
        return np.nan

    drn_data = cbc.get_data(text=drain_record)[-1]

    if hasattr(drn_data, "dtype") and drn_data.dtype.names is not None:
        if "q" in drn_data.dtype.names:
            q = drn_data["q"]
        elif "flow" in drn_data.dtype.names:
            q = drn_data["flow"]
        else:
            numeric_fields = [
                name for name in drn_data.dtype.names
                if np.issubdtype(drn_data[name].dtype, np.number)
            ]
            q = drn_data[numeric_fields[-1]]
    else:
        q = np.asarray(drn_data).ravel()

    raw_sum = float(np.nansum(q))
    outflow = float(max(0.0, -raw_sum))

    return outflow


def sample_heads(head: np.ndarray, wells: pd.DataFrame, prefix: str) -> list[dict]:
    records = []

    for _, row in wells.iterrows():
        well_id = str(row["well_id"])
        k = int(row["k"])
        i = int(row["i"])
        j = int(row["j"])

        obsnme = f"{prefix}_{well_id.lower()}"

        records.append(
            {
                "obsnme": obsnme,
                "simval": float(head[k, i, j]),
            }
        )

    return records


def main() -> None:
    ies_dir, project_root, run_dir = get_paths()

    cfg = load_config(project_root)

    pilot_points = pd.read_csv(project_root / "data" / "processed" / "pilot_points.csv")
    pp_params = pd.read_csv(ies_dir / "pilot_point_parameters.csv")

    obs_wells = pd.read_csv(project_root / "data" / "observations" / "synthetic_head_observations.csv")
    pred_wells = pd.read_csv(project_root / "data" / "predictions" / "synthetic_prediction_heads.csv")

    kh_base, kv_base = load_base_arrays(project_root)

    kh, kv = build_k_fields(
        cfg=cfg,
        pilot_points=pilot_points,
        pp_params=pp_params,
        kh_base=kh_base,
        kv_base=kv_base,
    )

    hds_path, cbc_path = build_and_run_mf6(
        ies_dir=ies_dir,
        project_root=project_root,
        run_dir=run_dir,
        cfg=cfg,
        kh=kh,
        kv=kv,
    )

    hds = flopy.utils.HeadFile(str(hds_path))
    times = hds.get_times()
    head = hds.get_data(totim=times[-1])

    output_records = []

    output_records.extend(sample_heads(head, obs_wells, prefix="h"))

    pit_outflow = calculate_drain_outflow(cbc_path)
    output_records.append(
        {
            "obsnme": "pit_drain_outflow",
            "simval": pit_outflow,
        }
    )

    output_records.extend(sample_heads(head, pred_wells, prefix="p"))

    out_df = pd.DataFrame(output_records)
    out_path = ies_dir / "model_outputs.dat"

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("obsnme simval\n")

        for _, row in out_df.iterrows():
            f.write(f"{row['obsnme']} {float(row['simval']):.10e}\n")

    summary = {
        "n_outputs": int(len(out_df)),
        "head_min": float(np.nanmin(head)),
        "head_max": float(np.nanmax(head)),
        "pit_drain_outflow_m3d": pit_outflow,
    }

    with open(ies_dir / "last_forward_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
