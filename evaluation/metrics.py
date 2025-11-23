# import os
# import torch
# import torchvision.transforms as transforms
# from torchmetrics.image import (
#     SpectralAngleMapper, 
#     ErrorRelativeGlobalDimensionlessSynthesis,
#     SpectralDistortionIndex,  # The one available in torchmetrics
# )
# import cv2
# import numpy as np
# from PIL import Image
# from tqdm import tqdm
# import json
# from datetime import datetime
# from fsim import FSIM, FSIMc
# from CW_SSIM import CW_SSIM

# def load_image(image_path):
#     """Load an image and convert it to a PyTorch tensor with shape (C, H, W)."""
#     img = Image.open(image_path).convert("RGB")
#     transform = transforms.Compose([
#         transforms.ToTensor(),
#     ])
#     tensor_img = transform(img)
#     tensor_img = torch.clamp(tensor_img, min=1e-5, max=1.0)
#     return tensor_img

# def calculate_spatial_distortion(pred, target, window_size=7):
#     """Calculate spatial distortion between two images."""
#     # Add small epsilon to avoid division by zero
#     eps = 1e-5
    
#     kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
#     kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    
#     if torch.cuda.is_available():
#         kernel_x = kernel_x.cuda()
#         kernel_y = kernel_y.cuda()
#         pred = pred.cuda()
#         target = target.cuda()

#     ds_channels = []
    
#     for c in range(pred.shape[1]):
#         pred_channel = pred[:, c:c+1, :, :]
#         target_channel = target[:, c:c+1, :, :]
        
#         grad_pred_x = torch.nn.functional.conv2d(pred_channel, kernel_x, padding=1)
#         grad_pred_y = torch.nn.functional.conv2d(pred_channel, kernel_y, padding=1)
#         grad_target_x = torch.nn.functional.conv2d(target_channel, kernel_x, padding=1)
#         grad_target_y = torch.nn.functional.conv2d(target_channel, kernel_y, padding=1)

#         grad_pred = torch.sqrt(grad_pred_x**2 + grad_pred_y**2 + eps)
#         grad_target = torch.sqrt(grad_target_x**2 + grad_target_y**2 + eps)

#         ds_channel = torch.mean(torch.abs(grad_pred - grad_target))
#         ds_channels.append(ds_channel.item())

#     return np.mean(ds_channels)

# def calculate_qnr(pred, target, alpha=1, beta=1):
#     """Calculate Quality with No Reference (QNR) metric."""
#     eps = 1e-8
#     try:
#         # Calculate spectral distortion
#         spectral_metric = SpectralDistortionIndex()
#         d_lambda = spectral_metric(pred, target).item()
        
#         # Ensure values are within valid range [0,1]
#         d_lambda = np.clip(d_lambda, 0, 1)
        
#         # Calculate spatial distortion
#         d_s = calculate_spatial_distortion(pred, target)
#         d_s = np.clip(d_s, 0, 1)
        
#         # Calculate QNR with protection against invalid values
#         qnr = ((1 - d_lambda + eps)**alpha) * ((1 - d_s + eps)**beta)
        
#         return np.clip(qnr, 0, 1)  # Ensure output is in valid range
#     except Exception as e:
#         print(f"Error in QNR calculation: {str(e)}")
#         return None

# def compute_metrics_for_folders(synthesized_folder, ground_truth_folder, ratio=4, save_log=True):
#     """Compute all metrics between paired images from two folders."""
#     # Set device
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"\nUsing device: {device}")

#     # Initialize metrics and move them to device
#     sam_metric = SpectralAngleMapper(reduction="elementwise_mean").to(device)
#     ergas_metric = ErrorRelativeGlobalDimensionlessSynthesis(ratio=ratio, reduction="elementwise_mean").to(device)
#     spectral_metric = SpectralDistortionIndex().to(device)
    
#     # Initialize FSIM and CW-SSIM metrics
#     fsim_metric = FSIMc().to(device)
#     cwssim_metric = CW_SSIM(imgSize=[512,512], channels=3, level=4, ori=8, device=device).to(device)
    
#     print("\nInitialized metrics on device:", device)
    
#     # Debug CW-SSIM components specifically
#     print("\nCW-SSIM component devices:")
#     if hasattr(cwssim_metric, 'win7'):
#         print(f"win7 device: {cwssim_metric.win7.device}")
#     if hasattr(cwssim_metric, 'w'):
#         print(f"w device: {cwssim_metric.w.device}")
#     if hasattr(cwssim_metric, 'SP'):
#         print("SP components:")
#         if hasattr(cwssim_metric.SP, 'hl0'):
#             print(f"  hl0 device: {cwssim_metric.SP.hl0.device}")
#         if hasattr(cwssim_metric.SP, 'indF'):
#             for i, component in enumerate(cwssim_metric.SP.indF):
#                 print(f"  indF[{i}] device: {component.device}")
#         if hasattr(cwssim_metric.SP, 'indB'):
#             for i, component in enumerate(cwssim_metric.SP.indB):
#                 print(f"  indB[{i}] device: {component.device}")
    
    
#     synthesized_images = sorted(os.listdir(synthesized_folder))
#     ground_truth_images = sorted(os.listdir(ground_truth_folder))
    
#     sam_values = []
#     ergas_values = []
#     spectral_dist_values = []
#     spatial_dist_values = []
#     qnr_values = []
#     chd_values = []
#     fsim_values = []
#     cwssim_values = []
    
#     for filename in tqdm(synthesized_images, desc="Computing Metrics"):
#         if filename in ground_truth_images:
#             try:
#                 synth_img_path = os.path.join(synthesized_folder, filename)
#                 gt_img_path = os.path.join(ground_truth_folder, filename)
                
#                 synth_img = load_image(synth_img_path).to(device)
#                 gt_img = load_image(gt_img_path).to(device)
                
#                 print(f"\nProcessing {filename}")
#                 print(f"Synthesized image device: {synth_img.device}")
#                 print(f"Ground truth image device: {gt_img.device}")
                
#                 if synth_img.shape != gt_img.shape:
#                     print(f"Skipping {filename}: Image shapes do not match")
#                     continue
                
#                 # Add more aggressive clamping here
#                 eps = 1e-5  # Larger epsilon
#                 synth_img = torch.clamp(synth_img, min=eps, max=1.0)
#                 gt_img = torch.clamp(gt_img, min=eps, max=1.0)
#                 # print(f"After clamping - Pred range: [{synth_img.min()}, {synth_img.max()}]")
#                 # print(f"After clamping - Target range: [{gt_img.min()}, {gt_img.max()}]")
#                 # Check means
#                 pred_means = synth_img.mean(dim=(1,2))
#                 target_means = gt_img.mean(dim=(1,2))
#                 # print(f"Pred channel means: {pred_means}")
#                 # print(f"Target channel means: {target_means}")
                
#                 # Check for invalid values before computation
#                 if torch.isnan(synth_img).any() or torch.isinf(synth_img).any() or \
#                    torch.isnan(gt_img).any() or torch.isinf(gt_img).any():
#                     print(f"Found invalid values in {filename}")
#                     continue
                
#                 synth_img = synth_img.unsqueeze(0)
#                 gt_img = gt_img.unsqueeze(0)
                
#                 try:
#                     # Debug inside spectral distortion calculation
#                     print("\nCalculating Spectral Distortion:")
#                     spectral_dist = spectral_metric(synth_img, gt_img)
#                     print(f"Raw spectral distortion value: {spectral_dist}")
                    
#                     if torch.isnan(spectral_dist) or torch.isinf(spectral_dist):
#                         print("WARNING: Invalid spectral distortion value detected")
#                         print("Detailed tensor stats:")
#                         print(f"Pred stats - min: {synth_img.min()}, max: {synth_img.max()}, mean: {synth_img.mean()}")
#                         print(f"Target stats - min: {gt_img.min()}, max: {gt_img.max()}, mean: {gt_img.mean()}")
#                         continue
                        
#                     spectral_dist = spectral_dist.item()
#                     spectral_dist_values.append(spectral_dist)
#                     print(f"Final spectral distortion value: {spectral_dist}")
                    
#                 except Exception as e:
#                     print(f"Error in spectral distortion calculation: {str(e)}")
#                     print("Tensor shapes:")
#                     print(f"Pred shape: {synth_img.shape}")
#                     print(f"Target shape: {gt_img.shape}")
#                     continue
                
#                 # Calculate FSIM (expects input range 0-255)
#                 fsim_score = fsim_metric(synth_img * 255, gt_img * 255)
#                 if not torch.isnan(fsim_score):
#                     fsim_values.append(fsim_score.item())
                
#                 # Try CW-SSIM computation with detailed logging
#                 try:
#                     print("\nStarting CW-SSIM computation:")
#                     print(f"Input tensor devices - Synth: {synth_img.device}, GT: {gt_img.device}")
                    
#                     # Add debug prints inside CW-SSIM forward pass
#                     cwssim_score = cwssim_metric(synth_img, gt_img, as_loss=False, debug=True)
#                     print(f"CW-SSIM computation successful, score: {cwssim_score.item()}")
                    
#                     if not torch.isnan(cwssim_score):
#                         cwssim_values.append(cwssim_score.item())
#                 except Exception as e:
#                     print(f"CW-SSIM computation failed: {str(e)}")
#                     print(f"Exception type: {type(e)}")
#                     import traceback
#                     print(traceback.format_exc())
                    
#                 # Calculate metrics with value checking
#                 sam_score = sam_metric(synth_img, gt_img).item()
#                 if not np.isnan(sam_score):
#                     sam_values.append(sam_score)

#                 ergas_score = ergas_metric(synth_img, gt_img).item()
#                 if not np.isnan(ergas_score):
#                     ergas_values.append(ergas_score)
                
                
                
#                 # spatial_dist = calculate_spatial_distortion(synth_img, gt_img)
#                 # if not np.isnan(spatial_dist):
#                 #     spatial_dist_values.append(spatial_dist)
                
#                 # qnr_score = calculate_qnr(synth_img, gt_img)
#                 # if qnr_score is not None and not np.isnan(qnr_score):
#                 #     qnr_values.append(qnr_score)
                
                
#                 try:
#                     # Before computing CHD, move tensors to CPU
#                     synth_img_cpu = synth_img.cpu()
#                     gt_img_cpu = gt_img.cpu()
#                     chd_score = compute_chd(synth_img_cpu, gt_img_cpu)
#                     if not np.isnan(chd_score):
#                         chd_values.append(chd_score)
#                 except Exception as e:
#                     if filename == synthesized_images[0]:  # Only print for first file
#                         print(f"CHD computation failed: {str(e)}")
#             except Exception as e:
#                 print(f"Error processing {filename}: {str(e)}")
#                 print(f"Exception type: {type(e)}")
#                 import traceback
#                 print(traceback.format_exc())
#                 continue
    
#     # Create results dictionary with metadata
#     final_results = {
#         'metadata': {
#             'synthesized_folder': synthesized_folder,
#             'ground_truth_folder': ground_truth_folder,
#             'timestamp': datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
#             'ratio': ratio,
#             'num_images_processed': len(synthesized_images),
#         },
#         'metrics': {
#             'SAM': np.mean(sam_values) if sam_values else None,
#             'ERGAS': np.mean(ergas_values) if ergas_values else None,
#             'Spectral_Distortion': np.mean(spectral_dist_values) if spectral_dist_values else None,
#             'CHD': np.mean(chd_values) if chd_values else None,
#             'FSIMc': np.mean(fsim_values) if fsim_values else None,  # Changed from FSIM to FSIMc
#             'CW_SSIM': np.mean(cwssim_values) if cwssim_values else None
#         },
#         'detailed_metrics': {
#             'sam_values': sam_values,
#             'ergas_values': ergas_values,
#             'spectral_dist_values': spectral_dist_values,
#             'chd_values': chd_values,
#             'fsim_values': fsim_values,
#             'cwssim_values': cwssim_values
#         }
#     }
    
#     # Save results to log file
#     if save_log:
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         log_filename = f"metrics_results_{timestamp}.json"
        
#         # Convert numpy arrays to lists for JSON serialization
#         for key in final_results['detailed_metrics']:
#             if isinstance(final_results['detailed_metrics'][key], list):
#                 final_results['detailed_metrics'][key] = [float(x) for x in final_results['detailed_metrics'][key]]
        
#         with open(log_filename, 'w') as f:
#             json.dump(final_results, f, indent=4)
            
#         # Also save a simple text summary
#         summary_filename = f"metrics_summary_{timestamp}.txt"
#         with open(summary_filename, 'w') as f:
#             f.write("Metrics Evaluation Summary\n")
#             f.write("=========================\n\n")
#             f.write(f"Synthesized Folder: {synthesized_folder}\n")
#             f.write(f"Ground Truth Folder: {ground_truth_folder}\n")
#             f.write(f"Evaluation Time: {final_results['metadata']['timestamp']}\n")
#             f.write(f"Number of Images: {final_results['metadata']['num_images_processed']}\n\n")
#             f.write("Metric Results:\n")
#             f.write("-------------\n")
#             for metric_name, value in final_results['metrics'].items():
#                 if value is not None:
#                     f.write(f"Mean {metric_name}: {value:.4f}\n")
#                 else:
#                     f.write(f"No valid {metric_name} scores computed.\n")
    
#     return final_results

# def compute_chd(x, y, bins=256):
#     """Compute Color Histogram Distance using OpenCV with Bhattacharyya Distance."""
#     if torch.is_tensor(x):
#         # Move tensors to CPU before converting to NumPy
#         x = x.cpu()
#         y = y.cpu()
#         x = (x.squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
#         y = (y.squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    
#     chd_values = []
#     for channel in range(3):
#         hist1 = cv2.calcHist([x], [channel], None, [bins], [0, 256])
#         hist2 = cv2.calcHist([y], [channel], None, [bins], [0, 256])
        
#         # Normalize histograms
#         hist1 = cv2.normalize(hist1, hist1).flatten()
#         hist2 = cv2.normalize(hist2, hist2).flatten()
        
#         chd_values.append(cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA))
    
#     return np.mean(chd_values)

# if __name__ == "__main__":
#     synthesized_folder = "./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200"
#     ground_truth_folder = "./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_ground_truth"
    
#     results = compute_metrics_for_folders(synthesized_folder, ground_truth_folder)
    
#     print("\nMetric Results:")
#     for metric_name, value in results['metrics'].items():
#         if value is not None:
#             print(f"Mean {metric_name}: {value:.4f}")
#         else:
#             print(f"No valid {metric_name} scores computed.")

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import piq   # PyTorch Image Quality
import torch.nn.functional as F
from torchvision.models import inception_v3, Inception_V3_Weights
import torch.nn as nn

# -----------------------------------------------------
# LOADING IMAGES AS PYTORCH TENSORS (0–1 normalized)
# -----------------------------------------------------
def load_image(input_):
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    # CASE 1: input is a file path
    if isinstance(input_, str):
        img = Image.open(input_).convert("RGB")
        return transform(img).unsqueeze(0)

    # CASE 2: input is already a tensor (C,H,W) or (1,C,H,W)
    elif isinstance(input_, torch.Tensor):
        if input_.ndim == 3:         # (C,H,W)
            return input_.unsqueeze(0)
        elif input_.ndim == 4:       # (1,C,H,W)
            return input_
        else:
            raise ValueError("Tensor must have 3 or 4 dimensions")

    else:
        raise ValueError("load_image() only accepts file paths or tensors")   # (1,3,H,W)

class InceptionFeatures(nn.Module):
    def __init__(self):
        super().__init__()

        # MUST set aux_logits=True when using weights
        weights = Inception_V3_Weights.IMAGENET1K_V1
        self.model = inception_v3(weights=weights, aux_logits=True)

        # Replace final fully connected layer with identity
        self.model.fc = nn.Identity()

        # Disable aux logits pathway OR return only main output
        self.model.AuxLogits = None

    def forward(self, x):
        # Inception v3 expects 299x299 and returns 2048-D vec
        out = self.model(x)

        # If model returns (main, aux) tuple, take only main output
        if isinstance(out, tuple):
            out = out[0]
        return out


def get_features(model, img_list):
    feats = []
    for img in img_list:
        with torch.no_grad():
            f = model(img)  # (1,2048)
            feats.append(f)
    return torch.cat(feats, dim=0)  # (N,2048)
# -----------------------------------------------------
# 1. FID  (Fréchet Inception Distance)
# -----------------------------------------------------
# Uses piq.FID

import os
import torch
from torchvision.models import inception_v3, Inception_V3_Weights
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import piq


# -------------------------------
# Load image from file
# -------------------------------
def load_image(path):
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    return transform(Image.open(path).convert("RGB")).unsqueeze(0)


# -------------------------------
# Inception Feature Extractor
# -------------------------------
class InceptionFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        weights = Inception_V3_Weights.IMAGENET1K_V1
        self.model = inception_v3(weights=weights, aux_logits=True)
        self.model.fc = nn.Identity()
        self.model.AuxLogits = None

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, tuple):
            out = out[0]
        return out


# -------------------------------
# Get list of image files
# -------------------------------
def list_images(folder):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif")
    return sorted([os.path.join(folder, f) 
                   for f in os.listdir(folder) if f.lower().endswith(exts)])


# -------------------------------
# Compute FID from two folders
# -------------------------------
def calc_fid(real_dir, fake_dir):
    real_paths = list_images(real_dir)
    fake_paths = list_images(fake_dir)

    if len(real_paths) < 2 or len(fake_paths) < 2:
        raise ValueError("FID requires at least 2 images in each folder.")

    if len(real_paths) != len(fake_paths):
        print("WARNING: folder sizes differ, pairing by sorted filename")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InceptionFeatures().to(device).eval()

    # Extract features
    real_feats = []
    fake_feats = []

    for rp, fp in zip(real_paths, fake_paths):
        rimg = load_image(rp).to(device)
        fimg = load_image(fp).to(device)

        with torch.no_grad():
            real_feats.append(model(rimg))
            fake_feats.append(model(fimg))

    real_feats = torch.cat(real_feats, dim=0)   # (N,2048)
    fake_feats = torch.cat(fake_feats, dim=0)   # (N,2048)

    fid_metric = piq.FID().to(device)
    return fid_metric(real_feats, fake_feats).item()


# -----------------------------------------------------
# 2. SAM (Spectral Angle Mapper)
# -----------------------------------------------------
# A simple numpy implementation for two images

def calc_sam(img1, img2):
    # img1, img2 shape = (H,W,3) in numpy, float in [0,1]
    eps = 1e-8
    dot = np.sum(img1 * img2, axis=-1)
    n1 = np.linalg.norm(img1, axis=-1)
    n2 = np.linalg.norm(img2, axis=-1)

    cos_val = dot / (n1 * n2 + eps)
    cos_val = np.clip(cos_val, -1, 1)
    angle = np.arccos(cos_val)
    return np.mean(angle)   # lower is better


# -----------------------------------------------------
# 3. CHD – Cosine Hamming Distance (simple form)
# -----------------------------------------------------

def calc_chd(img1, img2):
    # Flatten images
    v1 = img1.flatten()
    v2 = img2.flatten()

    # Cosine distance
    cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    
    # Hamming distance on thresholded binary features
    b1 = (v1 > 0.5).astype(np.int32)
    b2 = (v2 > 0.5).astype(np.int32)
    hamming_dist = np.mean(b1 != b2)

    # Combined CHD metric (common hybrid version)
    return (1 - cos_sim) + hamming_dist


# -----------------------------------------------------
# 4. CW-SSIM (Complex Wavelet SSIM)
# -----------------------------------------------------
# Supported directly by piq
import torch
import pywt
import numpy as np


def _complex_wavelet_transform(img, wavelet='coif1', level=1):
    """
    Apply complex wavelet transform using pywt. 
    Input: (1, 1, H, W) tensor
    Output: list of complex coefficient arrays
    """
    img_np = img.squeeze().cpu().numpy()

    coeffs = pywt.wavedec2(img_np, wavelet=wavelet, level=level)
    cA, cD = coeffs[0], coeffs[1:]

    # Convert detail coefficients to complex form
    complex_coeffs = []
    for (LH, HL, HH) in cD:
        complex_coeffs.append(LH + 1j*HL)

    return complex_coeffs


def calc_cwssim(img1, img2, wavelet='coif1', level=1):
    """
    CW-SSIM for grayscale 1-channel images (PyTorch: 1×1×H×W)
    """
    eps = 1e-8

    cplx1 = _complex_wavelet_transform(img1, wavelet, level)
    cplx2 = _complex_wavelet_transform(img2, wavelet, level)

    sim_total = 0
    count = 0

    for c1, c2 in zip(cplx1, cplx2):
        conj = np.conj(c1)
        num = np.sum(c1 * conj * c2)
        den = np.sqrt(np.sum(np.abs(c1)**2) * np.sum(np.abs(c2)**2)) + eps

        sim = np.abs(num) / den
        sim_total += sim
        count += 1

    return sim_total / count



# -----------------------------------------------------
# 5. FSIMc (Feature Similarity Index – color)
# -----------------------------------------------------
# Also supported by piq

def calc_fsimc(img1, img2):
    img1_01 = (img1 + 1) / 2
    img2_01 = (img2 + 1) / 2

    # Clamp to avoid small numerical negatives
    img1_01 = img1_01.clamp(0, 1)
    img2_01 = img2_01.clamp(0, 1)

    return piq.fsim(img1_01, img2_01).item()


# -----------------------------------------------------
# Example usage
# -----------------------------------------------------
if __name__ == "__main__":
    imgA = load_image("./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200/0.png")
    imgB = load_image("./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_ground_truth/0.png")

    # Convert to numpy for SAM / CHD
    imgA_np = np.array(Image.open("./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200/0.png").convert("RGB")) / 255.0
    imgB_np = np.array(Image.open("./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_ground_truth/0.png").convert("RGB")) / 255.0

    print("FID:    ", calc_fid("./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_ground_truth", "./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200"))
    print("SAM:    ", calc_sam(imgA_np, imgB_np))
    print("CHD:    ", calc_chd(imgA_np, imgB_np))
    print("CW-SSIM:", calc_cwssim(imgA, imgB))
    print("FSIMc:  ", calc_fsimc(imgA, imgB))