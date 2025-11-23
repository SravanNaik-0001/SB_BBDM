import torch
import yaml

# 🔹 Step 1: Load checkpoint
checkpoint_path = "/u/student/2024/cs24mtech12003/sayali/ConditionalBBDM-for-VHR-SAR-to-Optical1/results/MSAW-512/LBBDM-f4/checkpoint/top_model_epoch_5.pth"
checkpoint = torch.load(checkpoint_path, map_location="cpu")
state_dict = checkpoint['model']

# 🔹 Step 2: Inspect fusion-related keys
fusion_keys = [k for k in state_dict.keys() if k.startswith("view_fusion")]
print(f"Found {len(fusion_keys)} fusion keys in checkpoint:")
for k in fusion_keys:
    print(k)

# 🔹 Step 3: Suggest YAML config adjustments
# Example: Print info you need to match
example_keys = ["type", "in_channels", "embed_dim", "num_heads"]
print("\nCheck your YAML config for 'fusion' section and match the following:")
print("fusion:")
for k in example_keys:
    print(f"  {k}: <value_from_checkpoint_or_model_architecture>")

# Optional: print shapes to help match dimensions
print("\nShapes of fusion weights (helpful for config matching):")
for k in fusion_keys:
    print(f"{k}: {state_dict[k].shape}")
