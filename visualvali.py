import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# PATHS
# -----------------------------
original_dir = r"C:\Users\Sony\underwater_dip\dip_image\raw-890"
fused_dir = r"C:\Users\Sony\underwater_dip\outputs\fused_detection"
save_dir = r"C:\Users\Sony\underwater_dip\outputs\fused_overlay"
os.makedirs(save_dir, exist_ok=True)

# -----------------------------
# MANUAL MAPPING
# -----------------------------
# List the original images in the same order as fused_heatmap_0.png, fused_heatmap_1.png, etc.
original_files_to_use = [
    "100_img_.png",
    "10139_img_.png",
    "10159_img_.png",
    "101_img_.png",
    "102_img_.png",
    "104_img_.png",
    "105_img_.png",
    "106_img_.png",
    "107_img_.png",
    "108_img_.png"
]

# -----------------------------
# OVERLAY LOOP
# -----------------------------
num_images = len(original_files_to_use)

for i in range(num_images):
    orig_file = original_files_to_use[i]
    orig_path = os.path.join(original_dir, orig_file)
    fused_path = os.path.join(fused_dir, f"fused_heatmap_{i}.png")  # fused_heatmap_0.png, etc.

    # Read original image
    orig = cv2.imread(orig_path)
    if orig is None:
        print(f"⚠️ Could not read original image: {orig_path}")
        continue
    orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)

    # Read fused heatmap
    heatmap = cv2.imread(fused_path, cv2.IMREAD_GRAYSCALE)
    if heatmap is None:
        print(f"⚠️ Could not read fused heatmap: {fused_path}")
        continue
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Resize heatmap to match original
    heatmap_color = cv2.resize(heatmap_color, (orig.shape[1], orig.shape[0]))

    # Blend overlay
    overlay = cv2.addWeighted(orig, 0.7, heatmap_color, 0.3, 0)

    # Save overlay
    save_path = os.path.join(save_dir, f"overlay_{i}.png")
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # Optional: display
    plt.figure(figsize=(8,6))
    plt.imshow(overlay)
    plt.axis('off')
    plt.title(f"Overlay {i}")
    plt.show()

print(f"✅ Overlay images saved in {save_dir}")
