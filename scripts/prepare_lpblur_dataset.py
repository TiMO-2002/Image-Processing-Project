"""Prepare a clean, deterministic 600-pair LPBlur subset (100 tuning + 500 test) + sample images.

Reads the downloaded LPBlur archive from TEMP, matches blurred and sharp reference pairs,
stratifies across subdirectories/conditions if present, and copies 600 pairs into
`Project/dataset/LPBlur_subset/` without bloating OneDrive with all 20,576 raw files.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
BLUR_KEYS = ("blur", "blurred", "input", "low", "lq", "degraded")
SHARP_KEYS = ("sharp", "gt", "clear", "high", "hq", "target", "ref", "reference")


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        print(f"Extracting ZIP: {archive_path} -> {extract_dir}")
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    elif tarfile.is_tarfile(archive_path):
        print(f"Extracting TAR: {archive_path} -> {extract_dir}")
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir)
    else:
        raise RuntimeError(f"Unsupported archive format: {archive_path}")


def discover_pairs(root: Path) -> list[tuple[str, Path, Path]]:
    """Find (group_key, blur_path, sharp_path) pairs under extracted LPBlur directory."""
    blur_map: dict[tuple[str, str], Path] = {}
    sharp_map: dict[tuple[str, str], Path] = {}

    for dirpath, _, filenames in os.walk(root):
        dpath = Path(dirpath)
        rel_parts = [p.lower() for p in dpath.relative_to(root).parts]
        role = None
        group_parts = []
        for idx, part in enumerate(rel_parts):
            if any(k == part or part.startswith(k) for k in BLUR_KEYS):
                role = "blur"
                group_parts = rel_parts[:idx] + rel_parts[idx + 1 :]
                break
            if any(k == part or part.startswith(k) for k in SHARP_KEYS):
                role = "sharp"
                group_parts = rel_parts[:idx] + rel_parts[idx + 1 :]
                break

        if role is None:
            continue

        group = "/".join(group_parts) if group_parts else "default"
        for fn in filenames:
            ext = Path(fn).suffix.lower()
            if ext not in IMAGE_EXTS:
                continue
            stem = Path(fn).stem
            key = (group, stem)
            full = dpath / fn
            if role == "blur":
                blur_map[key] = full
            else:
                sharp_map[key] = full

    pairs: list[tuple[str, Path, Path]] = []
    for key, bpath in sorted(blur_map.items()):
        if key in sharp_map:
            pairs.append((key[0], bpath, sharp_map[key]))

    # Fallback: match by filename stem globally if folder names differ between blur/sharp
    if not pairs and blur_map and sharp_map:
        sharp_by_stem = {k[1]: v for k, v in sharp_map.items()}
        for (grp, stem), bpath in sorted(blur_map.items()):
            if stem in sharp_by_stem:
                pairs.append((grp, bpath, sharp_by_stem[stem]))

    return pairs


def stratified_sample(
    pairs: list[tuple[str, Path, Path]],
    total_count: int,
    seed: int = 42,
) -> list[tuple[str, Path, Path]]:
    rng = random.Random(seed)
    by_group: dict[str, list[tuple[str, Path, Path]]] = defaultdict(list)
    for item in pairs:
        by_group[item[0]].append(item)

    for grp in by_group:
        rng.shuffle(by_group[grp])

    if len(pairs) <= total_count:
        all_items = list(pairs)
        rng.shuffle(all_items)
        return all_items

    selected: list[tuple[str, Path, Path]] = []
    groups = sorted(by_group.keys())
    # Proportional allocation
    quotas = {}
    remaining = total_count
    for g in groups:
        q = max(1, int(round(total_count * len(by_group[g]) / len(pairs))))
        q = min(q, len(by_group[g]))
        quotas[g] = q

    for g in groups:
        take = min(quotas[g], remaining)
        selected.extend(by_group[g][:take])
        by_group[g] = by_group[g][take:]
        remaining = total_count - len(selected)

    if remaining > 0:
        leftover = [x for g in groups for x in by_group[g]]
        rng.shuffle(leftover)
        selected.extend(leftover[:remaining])

    rng.shuffle(selected)
    return selected[:total_count]


def copy_split(items: list[tuple[str, Path, Path]], split_dir: Path) -> None:
    blur_dir = split_dir / "blur"
    sharp_dir = split_dir / "sharp"
    blur_dir.mkdir(parents=True, exist_ok=True)
    sharp_dir.mkdir(parents=True, exist_ok=True)

    for idx, (grp, bpath, spath) in enumerate(items, start=1):
        safe_grp = grp.replace("/", "_").replace(" ", "_")
        ext_b = bpath.suffix.lower()
        ext_s = spath.suffix.lower()
        out_name_b = f"lp_{idx:04d}_{safe_grp}_{bpath.stem}{ext_b}"
        out_name_s = f"lp_{idx:04d}_{safe_grp}_{bpath.stem}{ext_s}"
        shutil.copy2(bpath, blur_dir / out_name_b)
        shutil.copy2(spath, sharp_dir / out_name_s)


def copy_sample_images(project_dir: Path, test_blur_dir: Path) -> None:
    sample_dir = project_dir / "dataset" / "sample_images"
    sample_dir.mkdir(parents=True, exist_ok=True)
    lab1_code = project_dir.parent / "Lab1" / "Code"
    for fname in ("bears.jpg", "gray.jpg", "binary.jpg"):
        src = lab1_code / fname
        if src.is_file():
            shutil.copy2(src, sample_dir / fname)

    # Also copy 2 LPBlur plates as quick samples
    lp_imgs = sorted(test_blur_dir.glob("*"))[:2]
    for i, p in enumerate(lp_imgs, start=1):
        shutil.copy2(p, sample_dir / f"lpblur_sample_{i}{p.suffix.lower()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--extract-dir", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--tuning-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not any(args.extract_dir.iterdir()) if args.extract_dir.exists() else True:
        extract_archive(args.archive, args.extract_dir)

    pairs = discover_pairs(args.extract_dir)
    print(f"Total matched LPBlur pairs discovered: {len(pairs)}")
    if len(pairs) < args.tuning_count + args.test_count:
        raise RuntimeError(
            f"Expected at least {args.tuning_count + args.test_count} pairs, found {len(pairs)}"
        )

    subset = stratified_sample(pairs, args.tuning_count + args.test_count, seed=args.seed)
    tuning_items = subset[: args.tuning_count]
    test_items = subset[args.tuning_count :]

    out_root = args.project_dir / "dataset" / "LPBlur_subset"
    if out_root.exists():
        shutil.rmtree(out_root)

    copy_split(tuning_items, out_root / "tuning")
    copy_split(test_items, out_root / "test")
    copy_sample_images(args.project_dir, out_root / "test" / "blur")

    print(f"Prepared LPBlur subset at: {out_root}")
    print(f"  Tuning pairs: {len(list((out_root / 'tuning' / 'blur').glob('*')))}")
    print(f"  Test pairs:   {len(list((out_root / 'test' / 'blur').glob('*')))}")


if __name__ == "__main__":
    main()
