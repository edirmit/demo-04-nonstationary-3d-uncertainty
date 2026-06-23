#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
20_export_visualization_qc.py

MODFLOW 6 visualization QC export script.

Bu sürüm PEST Groundwater Utility programlarını uzun Windows path'leriyle değil,
kısa dosya adlarıyla çalıştırır. Bunun için *.grb ve *.hds dosyalarını önce
postprocessing/visualization_qc/work klasörüne kopyalar.

Önerilen konum:
    project_root/scripts/20_export_visualization_qc.py

Çalıştırma:
    python scripts/20_export_visualization_qc.py --model-dir "model\\mf6" --layers 1 2 3

Çıktılar:
    postprocessing/visualization_qc/gis
    postprocessing/visualization_qc/vtk
    postprocessing/visualization_qc/tables
    postprocessing/visualization_qc/logs
    postprocessing/visualization_qc/work
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def get_project_root() -> Path:
    here = Path(__file__).resolve()
    if here.parent.name.lower() == "scripts":
        return here.parent.parent
    return Path.cwd().resolve()


def make_dirs(project_root: Path) -> dict[str, Path]:
    base = project_root / "postprocessing" / "visualization_qc"

    dirs = {
        "base": base,
        "tables": base / "tables",
        "gis": base / "gis",
        "vtk": base / "vtk",
        "qgis": base / "qgis",
        "paraview": base / "paraview",
        "figures": base / "figures",
        "logs": base / "logs",
        "work": base / "work",
    }

    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)

    return dirs


def find_first(folder: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(folder.glob(pat))
        if hits:
            return hits[0].resolve()
    return None


def find_exe(project_root: Path, name: str) -> Path | None:
    local = project_root / "tools" / "pest_groundwater_utils"

    candidates = [
        local / f"{name}.exe",
        local / name,
    ]

    for c in candidates:
        if c.exists():
            return c.resolve()

    found = shutil.which(name) or shutil.which(f"{name}.exe")
    if found:
        return Path(found).resolve()

    return None


def clean_work_folder(work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)

    for item in work_dir.iterdir():
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def copy_to_work(src: Path | None, dst_name: str, work_dir: Path) -> Path | None:
    if src is None:
        return None

    dst = work_dir / dst_name
    shutil.copy2(src, dst)
    return dst


def move_if_exists(work_file: Path, out_dir: Path) -> Path | None:
    if not work_file.exists():
        return None

    out = out_dir / work_file.name

    if out.exists():
        out.unlink()

    shutil.move(str(work_file), str(out))
    return out


def move_by_patterns(work_dir: Path, patterns: list[str], out_dir: Path) -> list[Path]:
    moved = []

    for pat in patterns:
        for f in sorted(work_dir.glob(pat)):
            if f.is_file():
                out = out_dir / f.name

                if out.exists():
                    out.unlink()

                shutil.move(str(f), str(out))
                moved.append(out)

    return moved


def run_tool(
    exe: Path,
    inputs: list[object],
    cwd: Path,
    log_file: Path,
    title: str,
    dry_run: bool = False,
) -> bool:
    stdin_text = "\n".join(str(x) for x in inputs) + "\n"

    log_text = []
    log_text.append("=" * 90)
    log_text.append(title)
    log_text.append("=" * 90)
    log_text.append(f"Executable : {exe}")
    log_text.append(f"Working dir: {cwd}")
    log_text.append("")
    log_text.append("Input sent:")
    log_text.append(stdin_text)

    if dry_run:
        log_text.append("DRY RUN: command was not executed.")
        log_file.write_text("\n".join(log_text), encoding="utf-8")
        print(f"[DRY RUN] {title}")
        return True

    proc = subprocess.run(
        [str(exe)],
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=str(cwd),
        check=False,
    )

    log_text.append("\n--- STDOUT ---")
    log_text.append(proc.stdout or "")
    log_text.append("\n--- STDERR ---")
    log_text.append(proc.stderr or "")
    log_text.append(f"\n--- RETURN CODE: {proc.returncode} ---")

    log_file.write_text("\n".join(log_text), encoding="utf-8", errors="replace")

    if proc.returncode == 0:
        print(f"[OK] {title}")
        return True

    print(f"[WARN] {title} returned code {proc.returncode}. Check log: {log_file}")
    return False


def export_gis_layers(
    exe: Path | None,
    layers: list[int],
    dirs: dict[str, Path],
    dry_run: bool,
) -> None:
    if exe is None:
        print("[SKIP] MF62GIS not found.")
        return

    work = dirs["work"]

    for layer in layers:
        base = f"layer{layer:02d}_grid"

        inputs = [
            "model.grb",
            layer,
            f"{base}.bln",
            base,
            "",
        ]

        ok = run_tool(
            exe=exe,
            inputs=inputs,
            cwd=work,
            log_file=dirs["logs"] / f"mf62gis_layer{layer:02d}.log",
            title=f"MF62GIS 2D grid export - layer {layer}",
            dry_run=dry_run,
        )

        if ok and not dry_run:
            move_by_patterns(
                work,
                [f"{base}.bln", f"{base}.mif", f"{base}.mid"],
                dirs["gis"],
            )


def export_vtk_grid(
    exe: Path | None,
    dirs: dict[str, Path],
    dry_run: bool,
) -> None:
    if exe is None:
        print("[SKIP] MF62VTK not found.")
        return

    inputs = [
        "model.grb",
        "model_grid.vtk",
        "n",
    ]

    ok = run_tool(
        exe=exe,
        inputs=inputs,
        cwd=dirs["work"],
        log_file=dirs["logs"] / "mf62vtk_grid.log",
        title="MF62VTK 3D grid export",
        dry_run=dry_run,
    )

    if ok and not dry_run:
        move_if_exists(dirs["work"] / "model_grid.vtk", dirs["vtk"])


def export_heads_csv(
    exe: Path | None,
    hds_exists: bool,
    dirs: dict[str, Path],
    dry_run: bool,
) -> Path | None:
    if not hds_exists:
        print("[SKIP] No usable *.hds file found.")
        return None

    if exe is None:
        print("[SKIP] MF6DEP2CSV not found.")
        return None

    inputs = [
        "model.grb",
        "model.hds",
        "heads_all_layers.csv",
        "a",
        "a",
    ]

    ok = run_tool(
        exe=exe,
        inputs=inputs,
        cwd=dirs["work"],
        log_file=dirs["logs"] / "mf6dep2csv_heads.log",
        title="MF6DEP2CSV head export - all layers/all times",
        dry_run=dry_run,
    )

    if ok and not dry_run:
        return move_if_exists(dirs["work"] / "heads_all_layers.csv", dirs["tables"])

    if dry_run:
        return dirs["work"] / "heads_all_layers.csv"

    return None


def export_heads_vtk(
    exe: Path | None,
    heads_csv: Path | None,
    dirs: dict[str, Path],
    dry_run: bool,
) -> None:
    if heads_csv is None:
        print("[SKIP] Head VTK export skipped because head CSV is unavailable.")
        return

    if exe is None:
        print("[SKIP] MF62VTK2 not found.")
        return

    if not dry_run:
        shutil.copy2(heads_csv, dirs["work"] / "heads_all_layers.csv")

    inputs = [
        "model.grb",
        "heads_all_layers.csv",
        "model_heads.vtk",
    ]

    ok = run_tool(
        exe=exe,
        inputs=inputs,
        cwd=dirs["work"],
        log_file=dirs["logs"] / "mf62vtk2_heads.log",
        title="MF62VTK2 head VTK export",
        dry_run=dry_run,
    )

    if ok and not dry_run:
        move_if_exists(dirs["work"] / "model_heads.vtk", dirs["vtk"])


def export_boundaries(
    exe: Path | None,
    model_dir: Path,
    dirs: dict[str, Path],
    dry_run: bool,
) -> None:
    if exe is None:
        print("[SKIP] MF62VTK1A not found.")
        return

    packages = {
        "drn": {
            "patterns": ["*.drn"],
            "short": "model.drn",
            "vtk": "model_drn.vtk",
            "ncols": 4,
            "labels": ["drn_elev", "drn_cond"],
        },
        "ghb": {
            "patterns": ["*.ghb"],
            "short": "model.ghb",
            "vtk": "model_ghb.vtk",
            "ncols": 4,
            "labels": ["ghb_head", "ghb_cond"],
        },
        "chd": {
            "patterns": ["*.chd"],
            "short": "model.chd",
            "vtk": "model_chd.vtk",
            "ncols": 3,
            "labels": ["chd_head"],
        },
        "wel": {
            "patterns": ["*.wel"],
            "short": "model.wel",
            "vtk": "model_wel.vtk",
            "ncols": 3,
            "labels": ["wel_rate"],
        },
    }

    for pkg, cfg in packages.items():
        package_file = find_first(model_dir, cfg["patterns"])

        if package_file is None:
            print(f"[SKIP] {pkg.upper()} package file not found.")
            continue

        if not dry_run:
            shutil.copy2(package_file, dirs["work"] / cfg["short"])

        inputs: list[object] = [
            "model.grb",
            cfg["vtk"],
            "y",
            cfg["short"],
            "begin period",
            "end period",
            cfg["ncols"],
            1,
        ]

        for label in cfg["labels"]:
            inputs.extend(
                [
                    label,
                    "r",
                    "-999",
                    "r",
                ]
            )

        inputs.append("")

        ok = run_tool(
            exe=exe,
            inputs=inputs,
            cwd=dirs["work"],
            log_file=dirs["logs"] / f"mf62vtk1a_{pkg}.log",
            title=f"MF62VTK1A {pkg.upper()} boundary export",
            dry_run=dry_run,
        )

        if ok and not dry_run:
            move_if_exists(dirs["work"] / cfg["vtk"], dirs["vtk"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export MODFLOW 6 visualization QC files."
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root. Default: parent of scripts folder.",
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("model"),
        help="Model directory. Default: model",
    )

    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[1],
        help="Layers for 2D GIS export. Default: 1",
    )

    parser.add_argument(
        "--grb",
        type=Path,
        default=None,
        help="Explicit MODFLOW 6 binary grid file (*.grb).",
    )

    parser.add_argument(
        "--hds",
        type=Path,
        default=None,
        help="Explicit MODFLOW 6 head file (*.hds).",
    )

    parser.add_argument(
        "--skip-gis",
        action="store_true",
        help="Skip 2D GIS export.",
    )

    parser.add_argument(
        "--skip-vtk-grid",
        action="store_true",
        help="Skip 3D grid VTK export.",
    )

    parser.add_argument(
        "--skip-heads",
        action="store_true",
        help="Skip head CSV/VTK export.",
    )

    parser.add_argument(
        "--skip-boundaries",
        action="store_true",
        help="Skip boundary VTK export.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Create folders/logs without executing utilities.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project_root = args.project_root.resolve() if args.project_root else get_project_root()

    model_dir = args.model_dir

    if not model_dir.is_absolute():
        model_dir = project_root / model_dir

    model_dir = model_dir.resolve()

    dirs = make_dirs(project_root)

    print("\nMODFLOW 6 Visualization QC Export")
    print("-" * 70)
    print(f"Project root : {project_root}")
    print(f"Model dir    : {model_dir}")
    print(f"Output dir   : {dirs['base']}")
    print(f"Work dir     : {dirs['work']}")
    print(f"Layers       : {args.layers}")
    print(f"Dry run      : {args.dry_run}")
    print("-" * 70)

    if not model_dir.exists():
        print(f"[ERROR] Model directory does not exist: {model_dir}")
        return 2

    grb = args.grb.resolve() if args.grb else find_first(
        model_dir,
        ["*.dis.grb", "*.disv.grb", "*.grb"],
    )

    hds = args.hds.resolve() if args.hds else find_first(
        model_dir,
        ["*.hds", "*.hed", "*.head"],
    )

    if grb is None:
        print("[ERROR] No MODFLOW 6 binary grid file (*.grb) found.")
        return 2

    if hds is not None and hds.stat().st_size == 0:
        print(f"[WARN] HDS file is zero byte and will be ignored: {hds}")
        hds = None

    print(f"GRB file     : {grb}")
    print(f"HDS file     : {hds if hds else 'not found or zero byte'}")

    mf62gis = find_exe(project_root, "mf62gis")
    mf62vtk = find_exe(project_root, "mf62vtk")
    mf62vtk1a = find_exe(project_root, "mf62vtk1a")
    mf62vtk2 = find_exe(project_root, "mf62vtk2")
    mf6dep2csv = find_exe(project_root, "mf6dep2csv")

    print("\nExecutable check")
    print(f"  mf62gis   : {mf62gis if mf62gis else 'NOT FOUND'}")
    print(f"  mf62vtk   : {mf62vtk if mf62vtk else 'NOT FOUND'}")
    print(f"  mf62vtk1a : {mf62vtk1a if mf62vtk1a else 'NOT FOUND'}")
    print(f"  mf62vtk2  : {mf62vtk2 if mf62vtk2 else 'NOT FOUND'}")
    print(f"  mf6dep2csv: {mf6dep2csv if mf6dep2csv else 'NOT FOUND'}")
    print("")

    if not args.dry_run:
        clean_work_folder(dirs["work"])
        copy_to_work(grb, "model.grb", dirs["work"])
        copy_to_work(hds, "model.hds", dirs["work"])
    else:
        dirs["work"].mkdir(parents=True, exist_ok=True)

    if not args.skip_gis:
        export_gis_layers(mf62gis, args.layers, dirs, args.dry_run)

    if not args.skip_vtk_grid:
        export_vtk_grid(mf62vtk, dirs, args.dry_run)

    heads_csv = None

    if not args.skip_heads:
        heads_csv = export_heads_csv(
            mf6dep2csv,
            hds is not None,
            dirs,
            args.dry_run,
        )

        export_heads_vtk(
            mf62vtk2,
            heads_csv,
            dirs,
            args.dry_run,
        )

    if not args.skip_boundaries:
        export_boundaries(
            mf62vtk1a,
            model_dir,
            dirs,
            args.dry_run,
        )

    (dirs["base"] / "last_run.txt").write_text(
        "MODFLOW 6 Visualization QC Export\n"
        f"Timestamp    : {datetime.now().isoformat(timespec='seconds')}\n"
        f"Project root : {project_root}\n"
        f"Model dir    : {model_dir}\n"
        f"Work dir     : {dirs['work']}\n"
        f"GRB file     : {grb}\n"
        f"HDS file     : {hds if hds else 'not found or zero byte'}\n"
        f"Layers       : {args.layers}\n",
        encoding="utf-8",
    )

    print("\nFinished.")
    print(f"GIS outputs : {dirs['gis']}")
    print(f"VTK outputs : {dirs['vtk']}")
    print(f"Tables      : {dirs['tables']}")
    print(f"Logs        : {dirs['logs']}")
    print(f"Work        : {dirs['work']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())