#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build dual training dataset variants (traj_local + body_local) from one base dataset root.

Each variant root shares heavy assets via symlink:
  - images/
  - depth_images/
  - raw_meta/

Then rebuild meta/index/stats with selected delta frame.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List


FRAME_TO_SUFFIX = {
    "trajectory_local": "traj_local",
    "body_local": "body_local",
    "global": "global",
}


def ensure_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and os.path.realpath(dst) == str(src.resolve()):
            return
        raise RuntimeError(f"Target already exists and is not expected symlink: {dst}")
    dst.symlink_to(src, target_is_directory=True)


def build_variant_root(
    base_root: Path,
    output_parent: Path,
    frame: str,
) -> Path:
    suffix = FRAME_TO_SUFFIX.get(frame, frame)
    variant_root = output_parent / f"{base_root.name}_{suffix}"
    variant_root.mkdir(parents=True, exist_ok=True)

    for d in ("images", "depth_images", "raw_meta"):
        src = base_root / d
        if not src.exists():
            raise FileNotFoundError(f"Missing required source dir: {src}")
        ensure_symlink(src, variant_root / d)
    return variant_root


def run_rebuild(
    rebuild_script: Path,
    dataset_root: Path,
    csv_root: Path,
    delta_frame: str,
    max_trajs: int,
) -> None:
    cmd: List[str] = [
        sys.executable,
        str(rebuild_script),
        "--dataset-root",
        str(dataset_root),
        "--csv-root",
        str(csv_root),
        "--delta-frame",
        delta_frame,
    ]
    if max_trajs > 0:
        cmd.extend(["--max-trajs", str(max_trajs)])
    print(f"[dual-build] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build dual delta-frame dataset variants")
    p.add_argument("--base-dataset-root", type=str, required=True, help="Base root containing images/depth_images/raw_meta")
    p.add_argument("--csv-root", type=str, required=True, help="CSV root with <traj>/data.csv")
    p.add_argument("--output-parent", type=str, default="", help="Parent dir for variants (default: base parent)")
    p.add_argument(
        "--frames",
        type=str,
        default="trajectory_local,body_local",
        help="Comma-separated frames, e.g. trajectory_local,body_local",
    )
    p.add_argument("--max-trajs", type=int, default=0, help="Debug cap for rebuild")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_root = Path(args.base_dataset_root).expanduser().resolve()
    csv_root = Path(args.csv_root).expanduser().resolve()
    output_parent = Path(args.output_parent).expanduser().resolve() if args.output_parent else base_root.parent
    output_parent.mkdir(parents=True, exist_ok=True)

    rebuild_script = Path(__file__).resolve().parent / "rebuild_training_meta_from_csv.py"
    if not rebuild_script.exists():
        raise FileNotFoundError(f"rebuild script missing: {rebuild_script}")
    if not base_root.exists():
        raise FileNotFoundError(f"base dataset root missing: {base_root}")
    if not csv_root.exists():
        raise FileNotFoundError(f"csv root missing: {csv_root}")

    frames = [s.strip() for s in args.frames.split(",") if s.strip()]
    for frame in frames:
        if frame not in FRAME_TO_SUFFIX:
            raise ValueError(f"Unsupported frame in --frames: {frame}")

    manifest: Dict[str, object] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "base_dataset_root": str(base_root),
        "csv_root": str(csv_root),
        "variants": [],
    }

    for frame in frames:
        variant_root = build_variant_root(base_root=base_root, output_parent=output_parent, frame=frame)
        run_rebuild(
            rebuild_script=rebuild_script,
            dataset_root=variant_root,
            csv_root=csv_root,
            delta_frame=frame,
            max_trajs=args.max_trajs,
        )
        manifest["variants"].append(
            {
                "delta_frame": frame,
                "dataset_root": str(variant_root),
                "images_link": str(variant_root / "images"),
                "depth_images_link": str(variant_root / "depth_images"),
                "raw_meta_link": str(variant_root / "raw_meta"),
                "meta_20hz": str(variant_root / "meta_20hz"),
                "meta_10hz": str(variant_root / "meta_10hz"),
                "stats_20hz": str(variant_root / "stats_20hz.json"),
                "stats_10hz": str(variant_root / "stats_10hz.json"),
            }
        )

    out = output_parent / f"dual_delta_build_manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dual-build] done. manifest: {out}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

