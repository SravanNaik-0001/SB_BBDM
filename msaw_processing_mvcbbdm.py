import numpy as np
import os
import cv2
import shutil
from PIL import Image
import json
import glob
import subprocess
from pathlib import Path

# -------------------------
# Utility functions
# -------------------------

def naming(source_dir, target_dir, word):
    """
    Copy files from source directory to target directory, renaming them to start from the specified word.
    If word not found, keep original filename.
    """
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    for file in os.listdir(source_dir):
        pos = file.find(word)
        new_name = file[pos:] if pos != -1 else file
        shutil.copy(Path(source_dir) / file, Path(target_dir) / new_name)


def count_zero(vector):
    return np.sum(vector == 0)


# -------------------------
# Patch extraction
# -------------------------

def extract_patches(RGB_directory, RGB_target_directory, target_height, target_width, min_leftover_ratio, small_image_policy='skip'):
    """
    Extract patches from paired RGB and SAR directories. The function expects the two folders
    to contain matching filenames. It is robust to single-channel or multi-channel images.
    """
    # Determine SAR directories by replacing PS-RGB with SAR-Intensity in the path
    SAR_directory = RGB_directory.replace("PS-RGB", "SAR-Intensity")
    SAR_target_directory = RGB_target_directory.replace("PS-RGB", "SAR-Intensity")

    for directory in [RGB_target_directory, SAR_target_directory]:
        os.makedirs(directory, exist_ok=True)

    RGB_file_list = sorted([f for f in os.listdir(RGB_directory) if f.endswith('.png')])
    SAR_file_list = sorted([f for f in os.listdir(SAR_directory) if f.endswith('.png')]) if os.path.exists(SAR_directory) else []

    # Ensure matching filenames
    common_files = sorted(list(set(RGB_file_list) & set(SAR_file_list))) if SAR_file_list else RGB_file_list

    if not common_files:
        print(f"⚠️ No matching files found between {RGB_directory} and {SAR_directory}")
        return

    RGB_file_list = common_files

    total_files = len(RGB_file_list)

    for idx_file in range(total_files):
        rgb_path = os.path.join(RGB_directory, RGB_file_list[idx_file])
        sar_path = os.path.join(SAR_directory, RGB_file_list[idx_file]) if SAR_file_list else None

        RGB_arr = cv2.imread(rgb_path, cv2.IMREAD_UNCHANGED)
        if RGB_arr is None:
            print(f"Failed to read RGB: {rgb_path}")
            continue

        SAR_arr = None
        if sar_path and os.path.exists(sar_path):
            SAR_arr = cv2.imread(sar_path, cv2.IMREAD_UNCHANGED)
        else:
            # create a placeholder single-channel zeros to avoid crashes
            SAR_arr = np.zeros_like(RGB_arr) if RGB_arr.ndim == 3 else np.zeros(RGB_arr.shape, dtype=np.uint8)

        # ensure RGB is HxWxC
        if RGB_arr.ndim == 2:
            RGB_arr = cv2.cvtColor(RGB_arr, cv2.COLOR_GRAY2RGB)
        # ensure SAR is HxWxC
        if SAR_arr is None:
            SAR_arr = np.zeros_like(RGB_arr)
        elif SAR_arr.ndim == 2:
            SAR_arr = cv2.cvtColor(SAR_arr, cv2.COLOR_GRAY2RGB)

        image_shape = [int(RGB_arr.shape[0]), int(RGB_arr.shape[1])]
        target_shape = [target_height, target_width]
        num_full_patches = [image_shape[0] // target_shape[0], image_shape[1] // target_shape[1]]
        leftover_pixels = [image_shape[0] % target_shape[0], image_shape[1] % target_shape[1]]

        if image_shape[0] < target_height or image_shape[1] < target_width:
            if small_image_policy == 'skip':
                print(f"Skipping file {RGB_file_list[idx_file]} due to small dimensions")
                continue
            elif small_image_policy == 'pad':
                pad_h = max(0, target_height - image_shape[0])
                pad_w = max(0, target_width - image_shape[1])
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                RGB_patch = cv2.copyMakeBorder(RGB_arr, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
                SAR_patch = cv2.copyMakeBorder(SAR_arr, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
                filename = f"{RGB_file_list[idx_file].split('.png')[0]}_0_0.png"
                cv2.imwrite(os.path.join(RGB_target_directory, filename), RGB_patch)
                cv2.imwrite(os.path.join(SAR_target_directory, filename), SAR_patch)
                continue
            else:
                print(f"Unknown small_image_policy: {small_image_policy}. Skipping file {RGB_file_list[idx_file]}")
                continue

        num_patches_per_axis = []
        for i in range(2):
            n = num_full_patches[i]
            if leftover_pixels[i] >= min_leftover_ratio * target_shape[i]:
                n += 1
            num_patches_per_axis.append(n)

        try:
            for h in range(num_patches_per_axis[0]):
                for w in range(num_patches_per_axis[1]):
                    start_h = h * target_shape[0]
                    start_w = w * target_shape[1]
                    end_h = start_h + target_shape[0]
                    end_w = start_w + target_shape[1]

                    if end_h > image_shape[0]:
                        start_h = image_shape[0] - target_shape[0]
                        end_h = image_shape[0]
                    if end_w > image_shape[1]:
                        start_w = image_shape[1] - target_shape[1]
                        end_w = image_shape[1]

                    RGB_patch = RGB_arr[start_h:end_h, start_w:end_w, :]
                    SAR_patch = SAR_arr[start_h:end_h, start_w:end_w, :]

                    filename = f"{RGB_file_list[idx_file].split('.png')[0]}_{start_h}_{start_w}.png"
                    cv2.imwrite(os.path.join(RGB_target_directory, filename), RGB_patch)
                    cv2.imwrite(os.path.join(SAR_target_directory, filename), SAR_patch)

        except Exception as e:
            print(f"Error processing file {RGB_file_list[idx_file]}: {str(e)}")

    print("Extraction completed.")


# -------------------------
# Helpers for filename and conversion
# -------------------------

def get_tile_name(filename, word="tile_"):
    idx = filename.find(word)
    return filename[idx:] if idx != -1 else filename


def rgb_to_png(RGB_dir, RGB_png_dir):
    os.makedirs(RGB_png_dir, exist_ok=True)
    for RGB_file_name in os.listdir(RGB_dir):
        if not RGB_file_name.endswith('.tif'):
            continue
        img = cv2.imread(os.path.join(RGB_dir, RGB_file_name), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        minv = np.min(img)
        maxv = np.max(img)
        if maxv == minv:
            out = np.zeros_like(img, dtype=np.uint8)
        else:
            out = ((img - minv) / (maxv - minv) * 255.0).astype(np.uint8)
        png_name = get_tile_name(RGB_file_name, "tile_").replace(".tif", ".png")
        cv2.imwrite(os.path.join(RGB_png_dir, png_name), out)
    print("rgb_to_png conversion completed.")


def sar_to_HHVVVH_bgr2rgb(SAR_dir, SAR_png_dir):
    os.makedirs(SAR_png_dir, exist_ok=True)
    for SAR_file_name in os.listdir(SAR_dir):
        if not SAR_file_name.endswith('.tif'):
            continue
        tif_img = cv2.imread(os.path.join(SAR_dir, SAR_file_name), cv2.IMREAD_UNCHANGED)
        if tif_img is None:
            continue
        # Ensure we have at least 4 channels (some SAR stacks do)
        if tif_img.ndim == 2:
            # single band -> replicate
            tif_img = np.stack([tif_img, tif_img, tif_img, tif_img], axis=2)
        h, w = tif_img.shape[0], tif_img.shape[1]
        # safe channel indices
        ch0 = tif_img[:,:,0] if tif_img.shape[2] > 0 else np.zeros((h,w), dtype=tif_img.dtype)
        ch2 = tif_img[:,:,2] if tif_img.shape[2] > 2 else ch0
        ch3 = tif_img[:,:,3] if tif_img.shape[2] > 3 else ch0
        img = np.stack([ch0, ch3, ch2], axis=2)
        # normalize per-channel
        for c in range(img.shape[2]):
            channel = img[:,:,c]
            if np.max(channel) == np.min(channel):
                img[:,:,c] = np.zeros_like(channel)
            else:
                img[:,:,c] = ((channel - np.min(channel)) / (np.max(channel) - np.min(channel)) * 255.0)
        img_rgb = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB)
        png_name = get_tile_name(SAR_file_name, "tile_").replace(".tif", ".png")
        cv2.imwrite(os.path.join(SAR_png_dir, png_name), img_rgb)
    print("sar_to_HHVVVH and BGR2RGB conversion completed.")


def rename(dir, target_dir, word):
    os.makedirs(target_dir, exist_ok=True)
    for file in os.listdir(dir):
        pos = file.find(word)
        new_name = file[pos:] if pos != -1 else file
        shutil.copy(os.path.join(dir, file), os.path.join(target_dir, new_name))
    print(f"All files under {dir} are renamed.")


# -------------------------
# JSON / Geo helpers
# -------------------------

def cal_min_max_coord(json_dir):
    corners = {
        "top_left": [], "top_right": [],
        "bottom_left": [], "bottom_right": []
    }
    for filename in os.listdir(json_dir):
        if filename.endswith(".json"):
            with open(os.path.join(json_dir, filename)) as json_file:
                data = json.load(json_file)
            try:
                corners["top_left"].append(tuple(map(float, data["cornerCoordinates"]["upperLeft"])))
                corners["top_right"].append(tuple(map(float, data["cornerCoordinates"]["upperRight"])))
                corners["bottom_left"].append(tuple(map(float, data["cornerCoordinates"]["lowerLeft"])))
                corners["bottom_right"].append(tuple(map(float, data["cornerCoordinates"]["lowerRight"])))
            except Exception:
                continue
    if not corners["top_left"]:
        raise ValueError("No corner coordinates found in json_dir")
    max_x = max(max(item[0] for item in corners["top_right"]), max(item[0] for item in corners["bottom_right"]))
    min_x = min(min(item[0] for item in corners["top_left"]), min(item[0] for item in corners["bottom_left"]))
    max_y = max(max(item[1] for item in corners["top_left"]), max(item[1] for item in corners["top_right"]))
    min_y = min(min(item[1] for item in corners["bottom_left"]), min(item[1] for item in corners["bottom_right"]))
    return (min_x, max_y), (max_x, max_y), (min_x, min_y), (max_x, min_y)


def get_coord_from_json(json_path):
    with open(json_path) as json_file:
        data = json.load(json_file)
    return (data["cornerCoordinates"]["upperLeft"],
            data["cornerCoordinates"]["upperRight"],
            data["cornerCoordinates"]["lowerLeft"],
            data["cornerCoordinates"]["lowerRight"]) 


def extract_json(tif_dir, json_extracted_dir):
    os.makedirs(json_extracted_dir, exist_ok=True)
    tif_files = [f for f in os.listdir(tif_dir) if f.endswith('.tif')]
    for tif_file in tif_files:
        base_filename = get_tile_name(tif_file, "tile_").replace('.tif', '')
        output_json = os.path.join(json_extracted_dir, f"{base_filename}.json")
        command = ["gdalinfo", "-json", os.path.join(tif_dir, tif_file)]
        try:
            with open(output_json, "w") as output_file:
                subprocess.run(command, stdout=output_file, text=True, check=True)
        except Exception as e:
            print(f"gdalinfo failed for {tif_file}: {e}")
    print(f"Extraction completed. Extracted JSON files saved in: {json_extracted_dir}")


def split(RGB_json_dir, div_line_coords):
    save_path = RGB_json_dir.replace("extract_json", "split")
    train_save_path = os.path.join(save_path, "train")
    val_save_path = os.path.join(save_path, "val")
    test_save_path = os.path.join(save_path, "test")
    overlapped_save_path = os.path.join(save_path, "overlapped_with_line")
    for path in [save_path, train_save_path, val_save_path, test_save_path, overlapped_save_path]:
        os.makedirs(path, exist_ok=True)
    div_line_1_x = div_line_coords[0][0]
    div_line_2_x = div_line_coords[2][0]
    with open(os.path.join(save_path, "train&test_split_by_geo_coords.txt"), "w") as f:
        f.write(f"Division Line 1 Geo X-Coordinate:	{div_line_1_x}")
        f.write(f"Division Line 2 Geo X-Coordinate:	{div_line_2_x}")
        for filename in os.listdir(RGB_json_dir):
            if not filename.endswith(".json"):
                continue
            json_path = os.path.join(RGB_json_dir, filename)
            data_coords = get_coord_from_json(json_path)
            tile_top_left_x = data_coords[0][0]
            tile_top_right_x = data_coords[1][0]
            if tile_top_right_x <= div_line_1_x:
                set_type = "train"
                target_path = train_save_path
            elif div_line_1_x < tile_top_left_x <= div_line_2_x:
                set_type = "val"
                target_path = val_save_path
            elif div_line_2_x < tile_top_left_x:
                set_type = "test"
                target_path = test_save_path
            else:
                set_type = "overlapped"
                target_path = overlapped_save_path
            f.write(f"{filename}	left_x:{tile_top_left_x}	right_x:{tile_top_right_x}	-> {set_type}")
            base_filename = filename.replace('.json', '.png')
            # copy to PS-RGB_processed split
            src_rgb = os.path.join(RGB_json_dir.replace('extract_json','png').replace('PS-RGB', 'PS-RGB'), base_filename)
            dst_rgb = os.path.join(target_path, base_filename)
            if os.path.exists(src_rgb):
                shutil.copy2(src_rgb, dst_rgb)
            # copy to SAR-Intensity_processed root split placeholder (actual per-pass mirroring later)
            # For completeness, create placeholders under SAR-Intensity_processed/split
            sar_root_place = os.path.join(RGB_json_dir.replace('extract_json','..').replace('PS-RGB','SAR-Intensity'), '..')
            # we intentionally do not copy SAR files here because per-pass handling is done later
    print("Train & test split is done.")


def remove_black_rows_cols(input_directory, output_directory, black_rate=0.95):
    os.makedirs(output_directory, exist_ok=True)
    file_list = sorted([f for f in os.listdir(input_directory) if f.endswith('.png')])
    for file_name in file_list:
        img = cv2.imread(os.path.join(input_directory, file_name))
        if img is None:
            print(f"Failed to read {file_name}")
            continue
        # define black as low-sum across channels
        sums = np.sum(img, axis=2) if img.ndim == 3 else img
        row_black = np.sum(sums == 0, axis=0) if img.ndim == 3 else np.sum(sums == 0)
        # fallback: remove rows/cols with > black_rate fraction of zeros per row/col
        row_mask = np.sum(sums == 0, axis=1) > int(black_rate * img.shape[1])
        img = img[~row_mask]
        if img.size == 0:
            # nothing left after removing rows
            continue
        col_mask = np.sum(np.sum(img, axis=2) == 0, axis=0) > int(black_rate * img.shape[0]) if img.ndim == 3 else np.zeros(img.shape[1], dtype=bool)
        img = img[:, ~col_mask]
        cv2.imwrite(os.path.join(output_directory, file_name), img)


# -------------------------
# Processing pipeline (corrected)
# -------------------------

def processing(
    orig_dir, 
    div_line_coords,
    multisar=1,  
    target_height=512, 
    target_width=512, 
    min_leftover_ratio=0.25,
    use_remove_black=True,
    black_rate=0.95,
    small_image_policy='skip'
):
    """
    Main processing pipeline for dataset preparation (multi-SAR safe).
    Writes outputs under PS-RGB_processed/ and SAR-Intensity_processed/pass{n}/
    """
    RGB_dir = os.path.join(orig_dir, "PS-RGB")
    SAR_dir = os.path.join(orig_dir, "SAR-Intensity")

    # detect pass folders under SAR-Intensity
    sar_pass_dirs = sorted([d for d in os.listdir(SAR_dir) if os.path.isdir(os.path.join(SAR_dir, d))])
    if len(sar_pass_dirs) == 0:
        # single-pass stored directly under SAR-Intensity root
        sar_pass_dirs = ["pass1"]
        implicit_pass_root = True
    else:
        implicit_pass_root = False
    sar_pass_dirs = sar_pass_dirs[:multisar]

    print("Detected SAR passes:", sar_pass_dirs)

    # processed roots
    RGB_processed_root = os.path.join(orig_dir, "PS-RGB_processed")
    SAR_processed_root = os.path.join(orig_dir, "SAR-Intensity_processed")
    os.makedirs(RGB_processed_root, exist_ok=True)
    os.makedirs(SAR_processed_root, exist_ok=True)

    # prepare standard PS-RGB dirs
    rgb_extract_json = os.path.join(RGB_processed_root, "extract_json")
    rgb_png = os.path.join(RGB_processed_root, "png")
    rgb_split = os.path.join(RGB_processed_root, "split")
    for p in [rgb_extract_json, rgb_png, rgb_split]:
        os.makedirs(p, exist_ok=True)

    # prepare per-pass SAR processed dirs
    for p in sar_pass_dirs:
        base = os.path.join(SAR_processed_root, p)
        for sub in ["png", "extract_json", "split"]:
            os.makedirs(os.path.join(base, sub), exist_ok=True)

    # 1. Extract JSON metadata for PS-RGB
    extract_json(RGB_dir, rgb_extract_json)

    # 1b. Extract JSON for each SAR pass
    for sar_pass in sar_pass_dirs:
        if sar_pass == "pass1" and implicit_pass_root:
            sar_src = SAR_dir
        else:
            sar_src = os.path.join(SAR_dir, sar_pass)
        sar_extract_out = os.path.join(SAR_processed_root, sar_pass, "extract_json")
        print(f"Extracting JSON for SAR pass {sar_pass} from {sar_src} -> {sar_extract_out}")
        extract_json(sar_src, sar_extract_out)

    # 2. Convert to PNG
    rgb_to_png(RGB_dir, rgb_png)
    for sar_pass in sar_pass_dirs:
        if sar_pass == "pass1" and implicit_pass_root:
            sar_src = SAR_dir
        else:
            sar_src = os.path.join(SAR_dir, sar_pass)
        sar_png_out = os.path.join(SAR_processed_root, sar_pass, "png")
        print(f"Converting SAR pass {sar_pass} to PNG: {sar_src} -> {sar_png_out}")
        sar_to_HHVVVH_bgr2rgb(sar_src, sar_png_out)

    # 3. Split using JSON from PS-RGB
    split(rgb_extract_json, div_line_coords)

    # Ensure PS-RGB split subfolders exist
    for split_name in ["train", "val", "test", "overlapped_with_line"]:
        os.makedirs(os.path.join(RGB_processed_root, "split", split_name), exist_ok=True)

    # Mirror PS-RGB split into each SAR pass split by filename existence
    for split_name in ["train", "val", "test"]:
        ps_files_dir = os.path.join(RGB_processed_root, "split", split_name)
        if not os.path.exists(ps_files_dir):
            print(f"[WARN] PS-RGB split missing: {ps_files_dir}")
            continue
        ps_files = [f for f in os.listdir(ps_files_dir) if f.endswith('.png')]
        for sar_pass in sar_pass_dirs:
            sar_png_src = os.path.join(SAR_processed_root, sar_pass, "png")
            sar_pass_split = os.path.join(SAR_processed_root, sar_pass, "split", split_name)
            os.makedirs(sar_pass_split, exist_ok=True)
            for fname in ps_files:
                src = os.path.join(sar_png_src, fname)
                dst = os.path.join(sar_pass_split, fname)
                if os.path.exists(src):
                    try:
                        shutil.copy2(src, dst)
                    except Exception as e:
                        print(f"[WARN] copying {src} -> {dst} failed: {e}")

    # 4. Remove black rows/cols: create _removeblack folders and run cleaning
    for split_name in ["train", "val", "test"]:
        # PS-RGB
        src = os.path.join(RGB_processed_root, "split", split_name)
        dst = src + "_removeblack"
        if os.path.exists(src):
            os.makedirs(dst, exist_ok=True)
            if not os.listdir(dst):
                for f in os.listdir(src):
                    if f.endswith('.png'):
                        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
            remove_black_rows_cols(src, dst, black_rate)
        else:
            print(f"[WARN] PS-RGB split source missing: {src}")

        # SAR passes
        for sar_pass in sar_pass_dirs:
            sar_src = os.path.join(SAR_processed_root, sar_pass, "split", split_name)
            sar_dst = sar_src + "_removeblack"
            if os.path.exists(sar_src):
                os.makedirs(sar_dst, exist_ok=True)
                if not os.listdir(sar_dst):
                    for f in os.listdir(sar_src):
                        if f.endswith('.png'):
                            shutil.copy2(os.path.join(sar_src, f), os.path.join(sar_dst, f))
                remove_black_rows_cols(sar_src, sar_dst, black_rate)
            else:
                print(f"[WARN] SAR pass split missing ({sar_pass}/{split_name}): {sar_src}")

    # 5. Patch extraction for PS-RGB and per-pass SAR
    for split_name in ["train", "val", "test"]:
        rgb_in = os.path.join(RGB_processed_root, "split", split_name + "_removeblack")
        rgb_out = rgb_in + f"_patches_{target_height}x{target_width}"
        if os.path.exists(rgb_in) and os.listdir(rgb_in):
            print(f"Extracting PS-RGB patches: {rgb_in} -> {rgb_out}")
            extract_patches(rgb_in, rgb_out, target_height, target_width, min_leftover_ratio, small_image_policy)
        else:
            print(f"[WARN] No PS-RGB files to extract patches from: {rgb_in}")

        for sar_pass in sar_pass_dirs:
            sar_in = os.path.join(SAR_processed_root, sar_pass, "split", split_name + "_removeblack")
            sar_out = sar_in + f"_patches_{target_height}x{target_width}"
            if os.path.exists(sar_in) and os.listdir(sar_in):
                print(f"Extracting SAR patches for pass {sar_pass}: {sar_in} -> {sar_out}")
                extract_patches(sar_in, sar_out, target_height, target_width, min_leftover_ratio, small_image_policy)
            else:
                print(f"[WARN] No SAR files to extract patches from for pass {sar_pass}: {sar_in}")

    # 6. CLAHE on SAR patches
    for sar_pass in sar_pass_dirs:
        for split_name in ["train", "val", "test"]:
            patch_dir = os.path.join(SAR_processed_root, sar_pass, "split", split_name + f"_removeblack_patches_{target_height}x{target_width}")
            if os.path.exists(patch_dir) and os.listdir(patch_dir):
                clahe_sar_png_dir(patch_dir)
            else:
                print(f"[WARN] CLAHE: no SAR patch dir found for {sar_pass}/{split_name}: {patch_dir}")

    print("Multi-SAR preprocessing completed.")


# -------------------------
# CLAHE helper
# -------------------------

def clahe_sar_png_dir(sar_png_dir):
    clahe = cv2.createCLAHE(clipLimit=2)
    sar_png_files = glob.glob(os.path.join(sar_png_dir, "*.png"))
    for sar_png_file in sar_png_files:
        img = cv2.imread(sar_png_file)
        if img is None:
            continue
        clahe_img = np.zeros_like(img)
        h,w,channels = img.shape
        for channel in range(channels):
            clahe_img[:,:,channel] = clahe.apply(img[:,:,channel])
        cv2.imwrite(sar_png_file, clahe_img)


if __name__ == "__main__":
    processing("./AOI_11_Rotterdam", ((595788.885371555, 5753195.131), (595788.885371555, 5753195.131), (596141.3430362847, 5745470.425), (596141.3430362847, 5745470.425)), multisar=3)
