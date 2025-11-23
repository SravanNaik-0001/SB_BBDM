🛰️ MVCBBDM – Multi-View Conditional Brownian Bridge Diffusion Model

- Extension of Conditional BBDM for SAR → Optical Translation

Joshi sayali shripad, 2025

📌 Overview

This repository extends the official implementation of Conditional Brownian Bridge Diffusion Model (CBBdM) for VHR SAR-to-Optical translation by introducing:

# 🌟 MVCBBDM – Multi-View Conditional BBDM

A novel diffusion-based framework that conditions on multiple SAR views or modalities to improve semantic consistency, robustness, and texture fidelity.

This README describes:

Part 0 — Environment + Dataset Setup

Part 1 — Reproducing Conditional BBDM (baseline)

Part 2 — Training & Evaluating MVCBBDM (our novelty)

# Part 0 — Environment, VQGAN, and Dataset Setup
## 🔧 0.1 Create the Conda Environment
```commandline
conda env create -f environment.yml
conda activate MVCBBDM
pip install requirements.txt
```
## 📥 0.2 Download VQGAN Checkpoint

Download the VQGAN checkpoint from the official Latent Diffusion Models repository:

- LDM repo (VQGAN weights):
https://github.com/CompVis/latent-diffusion
```commandline
VQGAN/vq-f4/
         └── model.ckpt
```
- make sure your configuration file points to it. For ex: in Template-ConditionalSARtoOptical.yaml
```commandline
vqgan_ckpt_path: "checkpoints/vqgan/model.ckpt"
```
## 📦 0.3 Download Your Dataset (Kaggle)
- If you want to use the MSAW dataset,download it through kaggle a
or aws
-  After that, the dataset configuration should be specified in config file(Ex: Template-ConditionalSARtoOptical.yaml) as:
```commandline
dataset_name: 'your_dataset_name'
dataset_type: 'SARtoOptical'
dataset_config:
  dataset_path: 'your_dataset_path'
```

# Part 1 — Reproducing Conditional BBDM
## 🗂️ 1.1 Data Preprocessing

- Place the original MSAW data in an appropriate directory.
- Prepare the division line coordinates (see division_line_coordinates.txt for an example).
Run the preprocessing script as follows: 
```commandline
python MSAW_processing.py --orig_dir [path_to_original_data] --target_height 512 --target_width 512
```
- After prepprocessing, prepare your dataset in the following structure:
```commandline
your_dataset/train/EO/
your_dataset/train/SAR/

your_dataset/val/EO/
your_dataset/val/SAR/

your_dataset/test/EO/
your_dataset/test/SAR/
```
## 🏋️‍♂️ 1.2 Train CBBdM

- You can start from 0th epoch:
```commandline
python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --train --sample_at_start --save_top --sample_to_eval --gpu_ids 1,2,3
```
- Or, you can resume the training with best epoch model(x) (checkpoint - results/MSAW-512/LBBDM-f4/checkpoint) so far
```commandline
python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --train --sample_at_start --save_top --sample_to_eval --gpu_ids 1,2,3,4,5,6,7,8,9,10 --resume_model results/MSAW-512/LBBDM-f4/checkpoint/top_model_epoch_x.pth

```
## 🔍 1.3 Test CBBdM
- sample with best epoch model(checkpoint - results/MSAW-512/LBBDM-f4/checkpoint) to see the best results 
```
python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --sample_to_eval --gpu_ids 0,1,2,3,4,5 --resume_model results/MSAW-512/LBBDM-f4/checkpoint/top_model_epoch_x.pth
```
- Output images will be saved to(FOR EX):
```
results/MSAW-512/LBBDM-f4/sample_to_eval
```
## 📊 1.4 Evaluation Commands

- Typical evaluation metrics:
  - SAM
  - CHD
  - CW-SSIM
  - FSIMc
  - LPIPS
  - FID

```command line
sh shell/evaluationScript.sh
```


# Part 2 — MV-CBBDM
## 🗂️ 2.1 Data Preprocessing

- Place the original MSAW data in an appropriate directory.
- Prepare the division line coordinates (see division_line_coordinates.txt for an example).
- Make the SAR images into multi passes by using augementation or other techniques (change no. of passes if you need)
```commandline
python sar_multipass.py 
```
- Run the preprocessing script as follows: 
```commandline
python msaw_processing_mvcbbdm.py --orig_dir [path_to_original_data] --target_height 512 --target_width 512 
```
- After prepprocessing, prepare your dataset in the following structure:
```commandline
your_dataset/train/EO/
your_dataset/train/SAR/pass1
...
your_dataset/train/SAR/passk

your_dataset/val/EO/
your_dataset/val/SAR/pass1
...
your_dataset/train/SAR/passk

your_dataset/test/EO/
your_dataset/test/SAR/pass1
...
your_dataset/train/SAR/passk

```

- change the configuration of file (You need to change dataset type , fusion type)
```
data:
  dataset_name: 'MSAW-512'
  dataset_type: 'SARtoOptical_MultiPass'
  dataset_config:
    dataset_path: '/u/student/2024/cs24mtech12003/sayali/ConditionalBBDM-for-VHR-SAR-to-Optical1/AOI_11_Rotterdam'

model:
  model_name: "LBBDM-f4" # part of result path
  model_type: "LBBDM" # specify a module
  fusion:
    type: "cross_attention"   # mean, max, conv3d, channel_attention, cross_attention
    hidden: 64
    in_channels: 3
    embed_dim: 256
    n_heads: 4
```
## 🏋️‍♂️ 2.2 Train MVCBBdM

- Same as cbbdm - You can start from 0th epoch:
```commandline
python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --train --sample_at_start --save_top --sample_to_eval --gpu_ids 1,2,3
```
- Or, you can resume the training with best epoch model(x) (checkpoint - results/MSAW-512/LBBDM-f4/checkpoint) so far
```commandline
python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --train --sample_at_start --save_top --sample_to_eval --gpu_ids 1,2,3,4,5,6,7,8,9,10 --resume_model results/MSAW-512/LBBDM-f4/checkpoint/top_model_epoch_x.pth

```
## 🔍 2.3 Test MVCBBdM
- sample with best epoch model(checkpoint - results/MSAW-512/LBBDM-f4/checkpoint) to see the best results 
```
python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --sample_to_eval --gpu_ids 0,1,2,3,4,5 --resume_model results/MSAW-512/LBBDM-f4/checkpoint/top_model_epoch_x.pth
```
- Output images will be saved to(FOR EX):
```
results/MSAW-512/LBBDM-f4/sample_to_eval
```
## 📊 2.4 Evaluation Commands

- Typical evaluation metrics:
  - SAM
  - CHD
  - CW-SSIM
  - FSIMc
  - LPIPS
  - FID

```command line
sh shell/evaluationScript.sh
```
