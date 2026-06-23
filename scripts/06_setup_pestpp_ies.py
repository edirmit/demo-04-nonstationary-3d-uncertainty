"""
06_setup_pestpp_ies.py

Demo-04 | Faz 1

Bu script:
1. PESTPP-IES çalışma klasörünü hazırlar.
2. Pilot point template ve model input dosyasını üretir.
3. Forward model runner dosyasını yazar.
4. Observation instruction dosyasını üretir.
5. Prior parameter ensemble dosyasını PEST klasörüne kopyalar.
6. pyEMU ile PEST control file oluşturur.
7. Tek bir forward model testi yapar.
8. run_ies.bat dosyasını üretir.

Sonraki adım:
    cd pest/ies
    pestpp-ies demo04_ies.pst
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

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


def prepare_ies_directory(project_root: Path) -> Path:
    ies_dir = project_root / "pest" / "ies"
    ies_dir.mkdir(parents=True, exist_ok=True)

    return ies_dir


def load_required_tables(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pilot_points_path = project_root / "data" / "processed" / "pilot_points.csv"
    parameter_table_path = project_root / "data" / "processed" / "pilot_point_parameter_bounds.csv"
    obs_path = project_root / "data" / "observations" / "synthetic_head_observations.csv"
    pred_path = project_root / "data" / "predictions" / "synthetic_prediction_heads.csv"
    drain_path = project_root / "data" / "predictions" / "pit_drain_prediction.csv"

    missing = [
        p for p in [
            pilot_points_path,
            parameter_table_path,
            obs_path,
            pred_path,
            drain_path,
        ]
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Gerekli dosyalar bulunamadi:\n"
            + "\n".join(str(p) for p in missing)
            + "\nOnce Step 03, Step 04 ve Step 05 scriptlerini calistir."
        )

    pilot_points = pd.read_csv(pilot_points_path)
    parameter_table = pd.read_csv(parameter_table_path)
    obs_df = pd.read_csv(obs_path)
    pred_df = pd.read_csv(pred_path)
    drain_df = pd.read_csv(drain_path)

    return pilot_points, parameter_table, obs_df, pred_df, drain_df


def write_pilot_parameter_input_and_template(
    ies_dir: Path,
    pilot_points: pd.DataFrame,
) -> tuple[Path, Path]:
    input_path = ies_dir / "pilot_point_parameters.csv"
    tpl_path = ies_dir / "pilot_point_parameters.csv.tpl"

    with open(input_path, "w", encoding="utf-8") as f:
        f.write("pp_id,kh_par,kvmul_par,kh_log10_mult,kvmul_log10_mult\n")

        for _, row in pilot_points.iterrows():
            f.write(
                f"{row['pp_id']},{row['kh_par']},{row['kvmul_par']},"
                f"0.0,0.0\n"
            )

    with open(tpl_path, "w", encoding="utf-8") as f:
        f.write("ptf ~\n")
        f.write("pp_id,kh_par,kvmul_par,kh_log10_mult,kvmul_log10_mult\n")

        for _, row in pilot_points.iterrows():
            kh_par = str(row["kh_par"])
            kv_par = str(row["kvmul_par"])

            f.write(
                f"{row['pp_id']},{kh_par},{kv_par},"
                f"~   {kh_par}    ~,"
                f"~   {kv_par}    ~\n"
            )

    return input_path, tpl_path


def build_observation_definition(
    obs_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    drain_df: pd.DataFrame,
) -> pd.DataFrame:
    records = []

    for _, row in obs_df.iterrows():
        well_id = str(row["well_id"])
        obsnme = f"h_{well_id.lower()}"

        records.append(
            {
                "obsnme": obsnme,
                "obsval": float(row["obs_head_m"]),
                "weight": 1.0 / 0.15,
                "obgnme": "head_obs",
                "source": well_id,
                "type": "calibration_head",
            }
        )

    if "pit_drain_outflow_m3d" in drain_df.columns:
        pit_val = float(drain_df["pit_drain_outflow_m3d"].iloc[0])

        records.append(
            {
                "obsnme": "pit_drain_outflow",
                "obsval": pit_val,
                "weight": 1.0 / 100.0,
                "obgnme": "flow_obs",
                "source": "DRN_budget",
                "type": "calibration_flow",
            }
        )

    for _, row in pred_df.iterrows():
        well_id = str(row["well_id"])
        obsnme = f"p_{well_id.lower()}"

        records.append(
            {
                "obsnme": obsnme,
                "obsval": float(row["sim_head_m"]),
                "weight": 0.0,
                "obgnme": "prediction_head",
                "source": well_id,
                "type": "prediction_head",
            }
        )

    obs_def = pd.DataFrame(records)

    # PEST isimlerini güvenli hale getir.
    obs_def["obsnme"] = obs_def["obsnme"].str.lower()
    obs_def["obgnme"] = obs_def["obgnme"].str.lower()

    return obs_def


def write_instruction_file(ies_dir: Path, obs_def: pd.DataFrame) -> Path:
    ins_path = ies_dir / "model_outputs.dat.ins"

    with open(ins_path, "w", encoding="utf-8") as f:
        f.write("pif ~\n")
        f.write("l1\n")

        for _, row in obs_def.iterrows():
            obsnme = str(row["obsnme"])
            f.write(f"l1 w !{obsnme}!\n")

    return ins_path


def write_forward_model_script(ies_dir: Path) -> Path:
    forward_path = ies_dir / "model_forward.py"

    code = r'''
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
'''

    with open(forward_path, "w", encoding="utf-8") as f:
        f.write(code.lstrip())

    return forward_path


def copy_prior_ensemble(project_root: Path, ies_dir: Path) -> Path:
    src = project_root / "pest" / "prior_ensemble" / "demo04_prior_par_ensemble.csv"
    dst = ies_dir / "demo04_prior_par_ensemble.csv"

    if not src.exists():
        raise FileNotFoundError(
            f"Prior ensemble bulunamadi: {src}\n"
            "Once scripts/05_build_prior_ensemble.py scriptini calistir."
        )

    shutil.copy2(src, dst)

    return dst


def run_forward_model_test(ies_dir: Path) -> None:
    cmd = [sys.executable, "model_forward.py"]

    result = subprocess.run(
        cmd,
        cwd=ies_dir,
        text=True,
        capture_output=True,
    )

    if result.returncode != 0:
        print("\nForward model test basarisiz oldu.")
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)

        raise RuntimeError("Forward model test failed.")

    output_path = ies_dir / "model_outputs.dat"

    if not output_path.exists():
        raise FileNotFoundError(f"Forward model output bulunamadi: {output_path}")


def create_pest_control_file(
    ies_dir: Path,
    cfg: dict,
    parameter_table: pd.DataFrame,
    obs_def: pd.DataFrame,
    tpl_path: Path,
    input_path: Path,
    ins_path: Path,
    output_path: Path,
    prior_ensemble_path: Path,
) -> Path:
    try:
        import pyemu
    except ImportError as err:
        raise ImportError(
            "pyemu yuklu degil. Once terminalde su komutu calistir:\n"
            "python -m pip install pyemu"
        ) from err

    pst_path = ies_dir / "demo04_ies.pst"

    pst = pyemu.Pst.from_io_files(
        tpl_files=[str(tpl_path)],
        in_files=[str(input_path)],
        ins_files=[str(ins_path)],
        out_files=[str(output_path)],
        pst_path=str(pst_path),
    )

    par = pst.parameter_data

    parameter_table = parameter_table.copy()
    parameter_table["parnme"] = parameter_table["parnme"].astype(str).str.lower()

    for _, row in parameter_table.iterrows():
        parnme = str(row["parnme"])

        if parnme not in par.index:
            continue

        par.loc[parnme, "parval1"] = float(row["parval1"])
        par.loc[parnme, "parlbnd"] = float(row["parlbnd"])
        par.loc[parnme, "parubnd"] = float(row["parubnd"])
        par.loc[parnme, "pargp"] = str(row["pargp"]).lower()
        par.loc[parnme, "partrans"] = "none"
        par.loc[parnme, "parchglim"] = "relative"
        par.loc[parnme, "scale"] = 1.0
        par.loc[parnme, "offset"] = 0.0

    obs = pst.observation_data

    obs_def = obs_def.copy()
    obs_def["obsnme"] = obs_def["obsnme"].astype(str).str.lower()

    for _, row in obs_def.iterrows():
        obsnme = str(row["obsnme"])

        if obsnme not in obs.index:
            continue

        obs.loc[obsnme, "obsval"] = float(row["obsval"])
        obs.loc[obsnme, "weight"] = float(row["weight"])
        obs.loc[obsnme, "obgnme"] = str(row["obgnme"]).lower()

    pst.control_data.noptmax = int(cfg["ies"]["n_iterations"])
    pst.model_command = ["python model_forward.py"]

    pst.pestpp_options["ies_num_reals"] = int(cfg["ies"]["n_realizations"])
    pst.pestpp_options["ies_par_en"] = prior_ensemble_path.name
    pst.pestpp_options["ies_include_base"] = True
    pst.pestpp_options["ies_save_binary"] = False
    pst.pestpp_options["ies_lambda_mults"] = "0.1,1.0,10.0"
    pst.pestpp_options["ies_bad_phi"] = 1.0e30

    pst.write(str(pst_path))

    return pst_path


def write_run_files(ies_dir: Path) -> None:
    run_bat = ies_dir / "run_ies.bat"

    with open(run_bat, "w", encoding="utf-8") as f:
        f.write("@echo off\n")
        f.write("cd /d %~dp0\n")
        f.write("pestpp-ies demo04_ies.pst\n")

    test_bat = ies_dir / "test_forward.bat"

    with open(test_bat, "w", encoding="utf-8") as f:
        f.write("@echo off\n")
        f.write("cd /d %~dp0\n")
        f.write("python model_forward.py\n")
        f.write("type model_outputs.dat\n")


def write_setup_summary(
    ies_dir: Path,
    pst_path: Path,
    obs_def: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> None:
    summary = {
        "pst_file": str(pst_path),
        "n_parameters": int(len(parameter_table)),
        "n_observations_total": int(len(obs_def)),
        "n_nonzero_weight_observations": int((obs_def["weight"] > 0.0).sum()),
        "n_zero_weight_predictions": int((obs_def["weight"] == 0.0).sum()),
        "observation_groups": {
            str(k): int(v)
            for k, v in obs_def["obgnme"].value_counts().to_dict().items()
        },
    }

    with open(ies_dir / "ies_setup_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(ies_dir / "ies_setup_summary.txt", "w", encoding="utf-8") as f:
        f.write("Demo-04 PESTPP-IES Setup Summary\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"PST file: {pst_path.name}\n")
        f.write(f"Number of parameters: {summary['n_parameters']}\n")
        f.write(f"Total observations/predictions: {summary['n_observations_total']}\n")
        f.write(f"Nonzero-weight observations: {summary['n_nonzero_weight_observations']}\n")
        f.write(f"Zero-weight predictions: {summary['n_zero_weight_predictions']}\n\n")
        f.write("Observation groups:\n")

        for key, value in summary["observation_groups"].items():
            f.write(f"  {key}: {value}\n")


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    print("\nDemo-04 | Step 06: Setting up PESTPP-IES")
    print(f"Project root: {project_root}")

    ies_dir = prepare_ies_directory(project_root)

    pilot_points, parameter_table, obs_df, pred_df, drain_df = load_required_tables(project_root)

    input_path, tpl_path = write_pilot_parameter_input_and_template(
        ies_dir=ies_dir,
        pilot_points=pilot_points,
    )

    obs_def = build_observation_definition(
        obs_df=obs_df,
        pred_df=pred_df,
        drain_df=drain_df,
    )

    obs_def_path = ies_dir / "obs_and_prediction_definition.csv"
    obs_def.to_csv(obs_def_path, index=False)

    ins_path = write_instruction_file(
        ies_dir=ies_dir,
        obs_def=obs_def,
    )

    forward_path = write_forward_model_script(ies_dir)

    prior_ensemble_path = copy_prior_ensemble(project_root, ies_dir)

    print("\nTek forward model testi calistiriliyor...")
    run_forward_model_test(ies_dir)
    print("Forward model testi basarili.")

    output_path = ies_dir / "model_outputs.dat"

    pst_path = create_pest_control_file(
        ies_dir=ies_dir,
        cfg=cfg,
        parameter_table=parameter_table,
        obs_def=obs_def,
        tpl_path=tpl_path,
        input_path=input_path,
        ins_path=ins_path,
        output_path=output_path,
        prior_ensemble_path=prior_ensemble_path,
    )

    write_run_files(ies_dir)
    write_setup_summary(
        ies_dir=ies_dir,
        pst_path=pst_path,
        obs_def=obs_def,
        parameter_table=parameter_table,
    )

    print("\nPESTPP-IES setup tamamlandi.")
    print(f"  IES klasoru     : {ies_dir}")
    print(f"  Forward model   : {forward_path}")
    print(f"  Template file   : {tpl_path}")
    print(f"  Instruction file: {ins_path}")
    print(f"  Prior ensemble  : {prior_ensemble_path}")
    print(f"  PEST control    : {pst_path}")

    print("\nOzet:")
    print(f"  Parametre sayisi             : {len(parameter_table)}")
    print(f"  Toplam obs/prediction sayisi : {len(obs_def)}")
    print(f"  Nonzero-weight obs sayisi    : {(obs_def['weight'] > 0.0).sum()}")
    print(f"  Zero-weight prediction sayisi: {(obs_def['weight'] == 0.0).sum()}")

    print("\nSonraki kontrol komutlari:")
    print('  cd "C:\\Users\\Emrah Asus\\Documents\\modflow_project\\demo_04_nonstationary_3d_uncertainty\\pest\\ies"')
    print("  python model_forward.py")
    print("  type model_outputs.dat")
    print("  where pestpp-ies")


if __name__ == "__main__":
    main()