"""
03_generate_synthetic_observations.py

Demo-04 | Faz 1

Bu script:
1. Step 01'de çalışan MODFLOW 6 modelinin head ve budget çıktısını okur.
2. Observation well ve prediction well noktalarında model head değerlerini örnekler.
3. Observation head değerlerine küçük ölçüm hatası ekleyerek sentetik gözlem üretir.
4. Prediction noktalarını ayrı yazar.
5. Drain budget üzerinden pit/gali drenaj su gelişini hesaplar.
6. PEST/PESTPP-IES için kullanılacak sade observation table dosyalarını hazırlar.

Çıktılar:
- data/observations/synthetic_head_observations.csv
- data/predictions/synthetic_prediction_heads.csv
- data/predictions/pit_drain_prediction.csv
- data/processed/demo04_truth_observations_for_pest.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import flopy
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


def load_head_array(project_root: Path, model_name: str) -> np.ndarray:
    hds_path = project_root / "model" / "mf6" / f"{model_name}.hds"

    if not hds_path.exists():
        raise FileNotFoundError(
            f"Head file bulunamadi: {hds_path}\n"
            "Once scripts/01_build_mf6_model.py scriptini basariyla calistir."
        )

    hds = flopy.utils.HeadFile(str(hds_path))
    times = hds.get_times()

    if not times:
        raise RuntimeError(f"Head file icinde zaman kaydi bulunamadi: {hds_path}")

    head = hds.get_data(totim=times[-1])

    return head


def xy_to_row_col(x: float, y: float, delr: float, delc: float, nrow: int, ncol: int) -> tuple[int, int]:
    """
    Model koordinatları local kabul edilir:
    x = doğu yönü
    y = kuzey yönü

    FloPy/MODFLOW row index'i y yönünde aşağı doğru artar gibi düşünülebilir.
    Bu demo için basit local grid yaklaşımı kullanıyoruz:
    row = y / delc
    col = x / delr
    """

    col = int(np.floor(x / delr))
    row = int(np.floor(y / delc))

    row = max(0, min(nrow - 1, row))
    col = max(0, min(ncol - 1, col))

    return row, col


def sample_heads_at_wells(
    wells: pd.DataFrame,
    head: np.ndarray,
    cfg: dict,
    add_noise: bool,
    seed: int = 202604,
) -> pd.DataFrame:
    mcfg = cfg["model"]
    ocfg = cfg["observations"]

    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])
    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])

    noise_std = float(ocfg["head_noise_std_m"])
    rng = np.random.default_rng(seed)

    records = []

    for _, row in wells.iterrows():
        well_id = str(row["well_id"])
        x = float(row["x"])
        y = float(row["y"])
        screen_layer = int(row["screen_layer"])

        # CSV'deki layer 1-based, numpy index 0-based
        k = max(0, min(nlay - 1, screen_layer - 1))
        i, j = xy_to_row_col(x, y, delr, delc, nrow, ncol)

        sim_head = float(head[k, i, j])

        noise = float(rng.normal(0.0, noise_std)) if add_noise else 0.0
        obs_head = sim_head + noise

        records.append(
            {
                "well_id": well_id,
                "x": x,
                "y": y,
                "screen_layer": screen_layer,
                "k": k,
                "i": i,
                "j": j,
                "sim_head_m": sim_head,
                "noise_m": noise,
                "obs_head_m": obs_head,
            }
        )

    return pd.DataFrame(records)


def generate_default_observation_wells(project_root: Path, cfg: dict) -> pd.DataFrame:
    """
    İlk şablonda az sayıda gözlem kuyusu varsa otomatik olarak 30 kuyu üretir.
    Bu, PESTPP-IES için daha anlamlı bir veri seti sağlar.
    """

    mcfg = cfg["model"]
    ocfg = cfg["observations"]

    nobs = int(ocfg["n_head_obs"])
    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])
    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])

    rng = np.random.default_rng(202604)

    records = []

    # Sınır hücrelerinden ve drenaj merkezinden uzak, içeride kalan noktalar seçiyoruz.
    for idx in range(nobs):
        x = rng.uniform(0.12 * ncol * delr, 0.88 * ncol * delr)
        y = rng.uniform(0.12 * nrow * delc, 0.88 * nrow * delc)
        screen_layer = int(rng.integers(2, nlay + 1))

        records.append(
            {
                "well_id": f"OW_{idx + 1:03d}",
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "screen_layer": screen_layer,
                "use": "observation",
            }
        )

    df = pd.DataFrame(records)

    out_path = project_root / "data" / "observations" / "observation_wells.csv"
    df.to_csv(out_path, index=False)

    return df


def generate_default_prediction_wells(project_root: Path, cfg: dict) -> pd.DataFrame:
    mcfg = cfg["model"]
    ocfg = cfg["observations"]

    npred = int(ocfg["n_prediction_wells"])
    nlay = int(mcfg["nlay"])
    nrow = int(mcfg["nrow"])
    ncol = int(mcfg["ncol"])
    delr = float(mcfg["delr"])
    delc = float(mcfg["delc"])

    # Prediction noktalarını yapısal zon ve drenaj zonu çevresine koyuyoruz.
    candidate_xy = [
        (0.35 * ncol * delr, 0.35 * nrow * delc),
        (0.45 * ncol * delr, 0.45 * nrow * delc),
        (0.50 * ncol * delr, 0.50 * nrow * delc),
        (0.55 * ncol * delr, 0.55 * nrow * delc),
        (0.62 * ncol * delr, 0.42 * nrow * delc),
        (0.68 * ncol * delr, 0.60 * nrow * delc),
        (0.75 * ncol * delr, 0.35 * nrow * delc),
        (0.80 * ncol * delr, 0.70 * nrow * delc),
    ]

    records = []

    for idx, (x, y) in enumerate(candidate_xy[:npred]):
        screen_layer = min(nlay, 4)

        records.append(
            {
                "well_id": f"PW_{idx + 1:03d}",
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "screen_layer": screen_layer,
                "use": "prediction",
            }
        )

    df = pd.DataFrame(records)

    out_path = project_root / "data" / "predictions" / "prediction_wells.csv"
    df.to_csv(out_path, index=False)

    return df


def read_or_create_wells(project_root: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs_path = project_root / "data" / "observations" / "observation_wells.csv"
    pred_path = project_root / "data" / "predictions" / "prediction_wells.csv"

    if obs_path.exists():
        obs_wells = pd.read_csv(obs_path)
    else:
        obs_wells = generate_default_observation_wells(project_root, cfg)

    if pred_path.exists():
        pred_wells = pd.read_csv(pred_path)
    else:
        pred_wells = generate_default_prediction_wells(project_root, cfg)

    # İlk şablondaki 8 kuyu PESTPP-IES için az kalırsa otomatik 30'a tamamlıyoruz.
    target_nobs = int(cfg["observations"]["n_head_obs"])
    if len(obs_wells) < target_nobs:
        obs_wells = generate_default_observation_wells(project_root, cfg)

    target_npred = int(cfg["observations"]["n_prediction_wells"])
    if len(pred_wells) < target_npred:
        pred_wells = generate_default_prediction_wells(project_root, cfg)

    return obs_wells, pred_wells


def calculate_drain_prediction(project_root: Path, model_name: str) -> dict:
    """
    Cell budget dosyasından DRN akımlarını okur.

    MODFLOW budget işaret konvansiyonunda drain genellikle akiferden çıkan suyu
    negatif değer olarak verir. Burada pit_drain_outflow_m3d pozitif raporlanır.
    """

    cbc_path = project_root / "model" / "mf6" / f"{model_name}.cbc"

    if not cbc_path.exists():
        raise FileNotFoundError(f"Budget file bulunamadi: {cbc_path}")

    cbc = flopy.utils.CellBudgetFile(str(cbc_path), precision="double")

    available_records = [txt.decode("utf-8").strip() if isinstance(txt, bytes) else str(txt).strip()
                         for txt in cbc.get_unique_record_names()]

    drain_text_candidates = ["DRN", "DRAIN", "DRAINS"]
    drain_record = None

    for candidate in drain_text_candidates:
        if candidate in available_records:
            drain_record = candidate
            break

    if drain_record is None:
        return {
            "prediction_name": "pit_drain_outflow_m3d",
            "budget_record": None,
            "raw_drain_sum_m3d": np.nan,
            "pit_drain_outflow_m3d": np.nan,
            "available_budget_records": available_records,
        }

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

    return {
        "prediction_name": "pit_drain_outflow_m3d",
        "budget_record": drain_record,
        "raw_drain_sum_m3d": raw_sum,
        "pit_drain_outflow_m3d": outflow,
        "available_budget_records": available_records,
    }


def build_pest_observation_table(obs_df: pd.DataFrame, drain_info: dict) -> pd.DataFrame:
    records = []

    for _, row in obs_df.iterrows():
        obs_name = f"h_{str(row['well_id']).lower()}"

        records.append(
            {
                "obsnme": obs_name,
                "obsval": float(row["obs_head_m"]),
                "weight": 1.0 / 0.15,
                "obgnme": "head_obs",
                "source": str(row["well_id"]),
                "type": "head",
            }
        )

    if np.isfinite(drain_info["pit_drain_outflow_m3d"]):
        records.append(
            {
                "obsnme": "pit_drain_outflow",
                "obsval": float(drain_info["pit_drain_outflow_m3d"]),
                "weight": 1.0 / 100.0,
                "obgnme": "flow_obs",
                "source": "DRN budget",
                "type": "flow",
            }
        )

    return pd.DataFrame(records)


def plot_observation_locations(
    project_root: Path,
    obs_wells: pd.DataFrame,
    pred_wells: pd.DataFrame,
) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))

    plt.scatter(obs_wells["x"], obs_wells["y"], label="Observation wells")
    plt.scatter(pred_wells["x"], pred_wells["y"], marker="x", label="Prediction wells")

    for _, row in obs_wells.iterrows():
        plt.text(row["x"], row["y"], str(row["well_id"]), fontsize=7)

    for _, row in pred_wells.iterrows():
        plt.text(row["x"], row["y"], str(row["well_id"]), fontsize=8)

    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Demo-04 Observation and Prediction Well Locations")
    plt.legend()
    plt.tight_layout()

    plt.savefig(fig_dir / "observation_prediction_well_locations.png", dpi=200)
    plt.close()


def plot_observed_heads(project_root: Path, obs_df: pd.DataFrame) -> None:
    fig_dir = project_root / "model" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.scatter(obs_df["sim_head_m"], obs_df["obs_head_m"])
    plt.xlabel("Truth model head without noise (m)")
    plt.ylabel("Synthetic observed head with noise (m)")
    plt.title("Synthetic Head Observations")
    plt.tight_layout()
    plt.savefig(fig_dir / "synthetic_observed_vs_truth_heads.png", dpi=200)
    plt.close()


def main() -> None:
    project_root = get_project_root()
    cfg = load_config(project_root)

    model_name = str(cfg["model"]["name"])

    print("\nDemo-04 | Step 03: Generating synthetic observations and predictions")
    print(f"Project root: {project_root}")

    head = load_head_array(project_root, model_name)

    obs_wells, pred_wells = read_or_create_wells(project_root, cfg)

    obs_df = sample_heads_at_wells(
        wells=obs_wells,
        head=head,
        cfg=cfg,
        add_noise=True,
        seed=202604,
    )

    pred_df = sample_heads_at_wells(
        wells=pred_wells,
        head=head,
        cfg=cfg,
        add_noise=False,
        seed=202605,
    )

    drain_info = calculate_drain_prediction(project_root, model_name)
    pest_obs_df = build_pest_observation_table(obs_df, drain_info)

    obs_out = project_root / "data" / "observations" / "synthetic_head_observations.csv"
    pred_out = project_root / "data" / "predictions" / "synthetic_prediction_heads.csv"
    drain_out = project_root / "data" / "predictions" / "pit_drain_prediction.csv"
    pest_obs_out = project_root / "data" / "processed" / "demo04_truth_observations_for_pest.csv"

    obs_out.parent.mkdir(parents=True, exist_ok=True)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    drain_out.parent.mkdir(parents=True, exist_ok=True)
    pest_obs_out.parent.mkdir(parents=True, exist_ok=True)

    obs_df.to_csv(obs_out, index=False)
    pred_df.to_csv(pred_out, index=False)
    pd.DataFrame([drain_info]).to_csv(drain_out, index=False)
    pest_obs_df.to_csv(pest_obs_out, index=False)

    summary = {
        "n_observation_wells": int(len(obs_df)),
        "n_prediction_wells": int(len(pred_df)),
        "head_obs_min_m": float(obs_df["obs_head_m"].min()),
        "head_obs_max_m": float(obs_df["obs_head_m"].max()),
        "prediction_head_min_m": float(pred_df["sim_head_m"].min()),
        "prediction_head_max_m": float(pred_df["sim_head_m"].max()),
        "pit_drain_outflow_m3d": drain_info["pit_drain_outflow_m3d"],
    }

    summary_out = project_root / "data" / "processed" / "synthetic_observation_summary.json"

    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_observation_locations(project_root, obs_wells, pred_wells)
    plot_observed_heads(project_root, obs_df)

    print("\nSentetik gozlem ve prediction dosyalari yazildi:")
    print(f"  {obs_out}")
    print(f"  {pred_out}")
    print(f"  {drain_out}")
    print(f"  {pest_obs_out}")

    print("\nOzet:")
    print(json.dumps(summary, indent=2))

    print("\nStep 03 tamamlandi.")


if __name__ == "__main__":
    main()