import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# PATHS
# -----------------------------
rgb_diff_dir = r"C:\Users\Sony\underwater_dip\outputs\rgb_autoencoder"
edge_diff_dir = r"C:\Users\Sony\underwater_dip\outputs\edge_diff"
save_dir = r"C:\Users\Sony\underwater_dip\outputs\fused_detection"
os.makedirs(save_dir, exist_ok=True)

# -----------------------------
# LIST FILES
# -----------------------------
rgb_files = sorted([f for f in os.listdir(rgb_diff_dir) if f.endswith("_diff.png")])
edge_files = sorted([f for f in os.listdir(edge_diff_dir) if f.endswith(".png")])

# Only fuse as many images as Edge AE has
num_images = min(len(rgb_files), len(edge_files))

for i in range(num_images):
    rgb_map = cv2.imread(os.path.join(rgb_diff_dir, rgb_files[i]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    edge_map = cv2.imread(os.path.join(edge_diff_dir, edge_files[i]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    # Element-wise multiplication
    fused_map = rgb_map * edge_map
    fused_map_norm = (fused_map / fused_map.max() * 255).astype(np.uint8)

    # Save fused heatmap
    save_path = os.path.join(save_dir, f"fused_heatmap_{i}.png")
    cv2.imwrite(save_path, fused_map_norm)

    # Optional: preview
    fig, ax = plt.subplots(1, 3, figsize=(12,4))
    ax[0].imshow(rgb_map, cmap='hot'); ax[0].set_title("RGB Diff"); ax[0].axis('off')
    ax[1].imshow(edge_map, cmap='hot'); ax[1].set_title("Edge Diff"); ax[1].axis('off')
    ax[2].imshow(fused_map_norm, cmap='hot'); ax[2].set_title("Fused Heatmap"); ax[2].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"fused_preview_{i}.png"))
    plt.close()

print(f"✅ Fused heatmaps for {num_images} images saved in {save_dir}")

