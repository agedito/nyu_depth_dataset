"""
Prepare NYU Depth v2 test split (654 images).

Downloads nyu_depth_v2_labeled.mat (~2.8 GB HDF5) and splits.mat, then
extracts the standard test images and depth maps to PNG + NPY files.

CLI usage
---------
    python prepare_nyu.py --out /data/nyu_test
    python prepare_nyu.py --mat /path/to/nyu_depth_v2_labeled.mat --out /data/nyu_test

Library usage
-------------
    from prepare_nyu import prepare
    prepare(out_dir=Path("/data/nyu_test"), progress_cb=my_callback)

    # progress_cb receives dicts:
    #   {"phase": "download_mat",    "pct": 45.2, "msg": "..."}
    #   {"phase": "download_splits", "pct": 10.0, "msg": "..."}
    #   {"phase": "extract",         "pct": 30.0, "msg": "120 / 654"}
    #   {"phase": "done",            "pct": 100,  "msg": "Done!"}
    #   {"phase": "error",           "pct": 0,    "msg": "Error: ..."}

Output layout
-------------
    <out>/
        rgb/    0000.png … 0653.png   (640×480 uint8 BGR)
        depth/  0000.npy … 0653.npy   (640×480 float32 metres)

Requirements
------------
    pip install h5py scipy numpy opencv-python-headless
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

NYU_MAT_URL    = "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
NYU_SPLITS_URL = "http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat"


# ── Download ──────────────────────────────────────────────────────────────────

def _download(url: str, dest: Path, phase: str, progress_cb: Callable | None) -> None:
    last_pct = -1.0

    def _hook(count: int, block_size: int, total: int) -> None:
        nonlocal last_pct
        if total > 0 and progress_cb:
            done = min(count * block_size, total)
            pct  = round(done / total * 100, 1)
            if pct - last_pct >= 0.5 or pct >= 100:   # emit every 0.5%
                last_pct = pct
                progress_cb({
                    "phase": phase,
                    "pct":   pct,
                    "msg":   f"{done / 1_048_576:.0f} / {total / 1_048_576:.0f} MB",
                })

    urllib.request.urlretrieve(url, str(dest), reporthook=_hook)
    if progress_cb:
        progress_cb({"phase": phase, "pct": 100.0, "msg": "Download complete"})


# ── Extract ───────────────────────────────────────────────────────────────────

def _extract(mat_path: Path, splits_path: Path, out_dir: Path, progress_cb: Callable | None) -> int:
    try:
        import h5py
        import scipy.io
        import cv2
    except ImportError as e:
        raise RuntimeError(
            f"Missing dependency: {e}\n"
            "Install with: pip install h5py scipy opencv-python-headless"
        )

    if progress_cb:
        progress_cb({"phase": "extract", "pct": 0, "msg": "Reading splits.mat…"})

    splits    = scipy.io.loadmat(str(splits_path))
    test_idxs = splits["testNdxs"].flatten() - 1   # MATLAB 1-indexed → 0-based
    n         = len(test_idxs)

    rgb_dir   = out_dir / "rgb"
    depth_dir = out_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(mat_path), "r") as f:
        images_ds = f["images"]   # (N, 3, H, W) uint8
        depths_ds = f["depths"]   # (N, H, W)    float32 metres

        for i, idx in enumerate(test_idxs):
            img   = images_ds[idx]   # (3, 480, 640)
            depth = depths_ds[idx]   # (480, 640)

            # HDF5 stores as (C, H, W) RGB → convert to (H, W, C) BGR, then rotate 90° CW
            img_bgr = np.transpose(img, (1, 2, 0))[:, :, ::-1]
            img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
            depth   = cv2.rotate(depth.astype(np.float32), cv2.ROTATE_90_CLOCKWISE)

            stem = f"{i:04d}"
            cv2.imwrite(str(rgb_dir   / f"{stem}.png"), img_bgr)
            np.save(    str(depth_dir / f"{stem}.npy"), depth)

            if progress_cb and (i % 10 == 0 or i == n - 1):
                progress_cb({
                    "phase": "extract",
                    "pct":   round((i + 1) / n * 100, 1),
                    "msg":   f"{i + 1} / {n} images",
                })

    return n


# ── Depth PNG generation ──────────────────────────────────────────────────────

def _generate_depth_png(out_dir: Path, progress_cb: Callable | None) -> int:
    import cv2

    depth_dir    = out_dir / "depth"
    depth_png_dir = out_dir / "depth_png"
    depth_png_dir.mkdir(parents=True, exist_ok=True)

    npy_paths = sorted(depth_dir.glob("*.npy"))
    n = len(npy_paths)
    if n == 0:
        raise RuntimeError(f"No .npy files found in {depth_dir}. Run extraction first.")

    for i, npy_path in enumerate(npy_paths):
        depth = np.load(str(npy_path))                              # float32, metres (already rotated)
        gray = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(str(depth_png_dir / f"{npy_path.stem}.png"), 255 - gray)

        if progress_cb and (i % 10 == 0 or i == n - 1):
            progress_cb({
                "phase": "depth_png",
                "pct":   round((i + 1) / n * 100, 1),
                "msg":   f"{i + 1} / {n} depth maps",
            })

    return n


# ── Public API ────────────────────────────────────────────────────────────────

def prepare(
    out_dir: Path,
    mat_path: Path | None = None,
    splits_path: Path | None = None,
    progress_cb: Callable | None = None,
) -> None:
    """
    Prepare the NYU Depth v2 test split.

    Parameters
    ----------
    out_dir      : destination directory (rgb/ and depth/ subdirs will be created)
    mat_path     : path to nyu_depth_v2_labeled.mat — downloaded if None / missing
    splits_path  : path to splits.mat               — downloaded if None / missing
    progress_cb  : optional callback(dict) for progress events
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if mat_path is None:
        mat_path = out_dir / "nyu_depth_v2_labeled.mat"
    if splits_path is None:
        splits_path = out_dir / "splits.mat"

    mat_path    = Path(mat_path)
    splits_path = Path(splits_path)

    if not mat_path.exists():
        if progress_cb:
            progress_cb({"phase": "download_mat", "pct": 0, "msg": "Starting download (2.8 GB)…"})
        _download(NYU_MAT_URL, mat_path, "download_mat", progress_cb)
    else:
        if progress_cb:
            progress_cb({"phase": "download_mat", "pct": 100, "msg": f"Using existing {mat_path.name}"})

    if not splits_path.exists():
        if progress_cb:
            progress_cb({"phase": "download_splits", "pct": 0, "msg": "Downloading splits.mat…"})
        _download(NYU_SPLITS_URL, splits_path, "download_splits", progress_cb)
    else:
        if progress_cb:
            progress_cb({"phase": "download_splits", "pct": 100, "msg": f"Using existing {splits_path.name}"})

    n = _extract(mat_path, splits_path, out_dir, progress_cb)

    mat_path.unlink(missing_ok=True)
    splits_path.unlink(missing_ok=True)

    if progress_cb:
        progress_cb({"phase": "depth_png", "pct": 0, "msg": "Generating depth PNG previews…"})
    _generate_depth_png(out_dir, progress_cb)

    if progress_cb:
        progress_cb({
            "phase": "done",
            "pct":   100,
            "msg":   f"{n} pairs saved to {out_dir}",
        })


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli_cb(ev: dict) -> None:
    phase = ev["phase"]
    pct   = ev["pct"]
    msg   = ev["msg"]
    if phase in ("download_mat", "download_splits"):
        sys.stdout.write(f"\r  [{pct:5.1f}%] {msg}   ")
        sys.stdout.flush()
    elif phase in ("extract", "depth_png"):
        sys.stdout.write(f"\r  {phase}  {msg}   ")
        sys.stdout.flush()
    else:
        print(f"\n  {msg}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare NYU Depth v2 test split")
    ap.add_argument("--out",    required=True, help="Output directory")
    ap.add_argument("--mat",    default=None,  help="Path to nyu_depth_v2_labeled.mat (skips download)")
    ap.add_argument("--splits", default=None,  help="Path to splits.mat (skips download)")
    args = ap.parse_args()

    prepare(
        out_dir     = Path(args.out),
        mat_path    = Path(args.mat)    if args.mat    else None,
        splits_path = Path(args.splits) if args.splits else None,
        progress_cb = _cli_cb,
    )


if __name__ == "__main__":
    main()
