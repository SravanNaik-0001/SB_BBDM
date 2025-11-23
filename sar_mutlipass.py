
import os
import argparse
from pathlib import Path
import shutil
import cv2
import numpy as np
import sys

# -----------------------
# augmentation utilities
# -----------------------
def _apply_sar_augment(img, pass_idx, seed=None,
                       max_speckle_var=0.04,
                       max_blur_sigma=1.0,
                       max_rotation_deg=1.5,
                       contrast_jitter=0.05):
    """Small deterministic augmentations for SAR-like images."""
    if seed is not None:
        rs = np.random.RandomState(int(seed) + int(pass_idx))
    else:
        rs = np.random

    out = img.astype(np.float32)

    # multiplicative speckle (1 + noise) where noise ~ N(0, var)
    var = max_speckle_var * rs.rand()
    noise = 1.0 + rs.normal(loc=0.0, scale=np.sqrt(var), size=out.shape)
    out = out * noise

    # clip depending on dtype range
    max_val = 65535.0 if img.dtype == np.uint16 else 255.0
    out = np.clip(out, 0, max_val)

    # small gaussian blur
    sigma = max_blur_sigma * rs.rand()
    ksize = max(1, int(round(sigma * 3)) * 2 + 1)
    if ksize > 1:
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    # tiny rotation
    angle = (rs.rand() - 0.5) * 2 * max_rotation_deg
    if abs(angle) > 0.01:
        h, w = out.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # contrast jitter
    alpha = 1.0 + ((rs.rand() - 0.5) * 2 * contrast_jitter)
    out = out * alpha

    # final convert back to dtype
    if img.dtype == np.uint16:
        out = np.clip(out, 0, 65535).astype(np.uint16)
    else:
        out = np.clip(out, 0, 255).astype(np.uint8)
    return out

# -----------------------
# main conversion
# -----------------------
def make_multisar_from_single(
    sar_root,
    multisar=3,
    method='augment',
    out_root=None,
    file_exts=('.tif', '.tiff', '.png', '.jpg', '.jpeg'),
    seed=42,
    keep_original_in_pass1=True,
    visual_check=0
):
    """
    Create N pass folders under sar_root (or out_root).
    Returns list of created pass dir paths.
    """
    sar_root = Path(sar_root)
    if not sar_root.exists():
        raise FileNotFoundError(f"{sar_root} not found")

    if out_root is None:
        out_root = sar_root
    out_root = Path(out_root)

    all_files = sorted([p for p in sar_root.iterdir() if p.suffix.lower() in file_exts and p.is_file()])
    if not all_files:
        raise ValueError(f"No SAR files found in {sar_root} with extensions {file_exts}")

    pass_dirs = []
    for p in range(1, multisar + 1):
        pd = out_root / f"pass{p}"
        pd.mkdir(parents=True, exist_ok=True)
        pass_dirs.append(pd)

    n_files = len(all_files)
    print(f"Found {n_files} SAR files in {sar_root}. Creating {multisar} passes. Method={method}")

    visual_count = 0
    vis_dir = out_root / "multisar_visual_check"
    if visual_check > 0:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for idx, src_path in enumerate(all_files):
        # read once
        img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[WARN] Could not read {src_path}, skipping.")
            continue

        for p_idx, pd in enumerate(pass_dirs, start=1):
            dst_path = pd / src_path.name

            # keep original in pass1 optionally
            if p_idx == 1 and keep_original_in_pass1:
                shutil.copy2(src_path, dst_path)
                continue

            if method == 'duplicate':
                shutil.copy2(src_path, dst_path)
            elif method == 'augment':
                aug = _apply_sar_augment(img, pass_idx=p_idx, seed=seed)
                # try to preserve tif extension; cv2.imwrite supports uint16 for tiff only in some builds
                ok = cv2.imwrite(str(dst_path), aug)
                if not ok:
                    # fallback to png
                    alt = dst_path.with_suffix('.png')
                    cv2.imwrite(str(alt), aug)
            else:
                raise ValueError("method must be 'duplicate' or 'augment'")

        # save visual check images (first `visual_check` files)
        if visual_check > 0 and visual_count < visual_check:
            # create side-by-side image of original + pass2 + pass3 ... (if exists)
            imgs_vis = []
            orig = cv2.imread(str(all_files[idx]), cv2.IMREAD_UNCHANGED)
            if orig is None:
                continue
            imgs_vis.append(cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR) if orig.ndim == 2 else orig)
            for p_idx, pd in enumerate(pass_dirs, start=1):
                try:
                    ipath = pd / src_path.name
                    if ipath.exists():
                        tmp = cv2.imread(str(ipath), cv2.IMREAD_UNCHANGED)
                        if tmp is not None:
                            if tmp.ndim == 2:
                                tmp = cv2.cvtColor(tmp, cv2.COLOR_GRAY2BGR)
                            imgs_vis.append(tmp)
                except Exception:
                    pass
            # horizontally stack (resize to smallest height for neatness)
            min_h = min([im.shape[0] for im in imgs_vis])
            resized = [cv2.resize(im, (int(im.shape[1] * min_h / im.shape[0]), min_h)) for im in imgs_vis]
            try:
                out_vis = np.hstack(resized)
                cv2.imwrite(str(vis_dir / (src_path.stem + "_multisar_check.png")), out_vis)
                visual_count += 1
            except Exception as e:
                print(f"[WARN] visual check failed for {src_path.name}: {e}")

    print(f"Done. Created pass dirs: {[str(p) for p in pass_dirs]}")
    if visual_check > 0:
        print(f"Saved visual checks in {vis_dir} (first {visual_check} files).")
    return [str(p) for p in pass_dirs]

# -----------------------
# CLI
# -----------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sar-root", required=True, help="path to SAR-Intensity folder (single-pass files)")
    p.add_argument("--multisar", type=int, default=3, help="number of passes to create")
    p.add_argument("--method", choices=['augment','duplicate'], default='augment')
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-original-in-pass1", dest='keep_original', action='store_true')
    p.add_argument("--no-keep-original-in-pass1", dest='keep_original', action='store_false')
    p.add_argument("--visual-check", type=int, default=0, help="save visual check images for first K files")
    p.set_defaults(keep_original=True)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    created = make_multisar_from_single(
        sar_root=args.sar_root,
        multisar=args.multisar,
        method=args.method,
        seed=args.seed,
        keep_original_in_pass1=args.keep_original,
        visual_check=args.visual_check
    )
    print("Created:", created)
