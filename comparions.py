import os
import cv2
import numpy as np
from tqdm import tqdm

# --- folders ---
orig_dir = r"C:\Users\Sony\underwater_dip\dip_image\raw-890"           # your original UIEB images
enh_dir = r"C:\Users\Sony\underwater_dip\outputs\clahe"             # your enhanced output folder
out_dir = "outputs/comparison"
os.makedirs(out_dir, exist_ok=True)

# --- parameters ---
resize_size = (512, 512)  # adjust for smaller or larger images
num_samples = 30           # how many images to compare

# --- get matching files ---
orig_files = sorted([f for f in os.listdir(orig_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
enh_files = sorted([f for f in os.listdir(enh_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

# --- ensure same number of files ---
pairs = list(zip(orig_files[:num_samples], enh_files[:num_samples]))

for orig_name, enh_name in tqdm(pairs, desc="Creating comparison images"):
    orig_path = os.path.join(orig_dir, orig_name)
    enh_path = os.path.join(enh_dir, enh_name)

    if not os.path.exists(orig_path) or not os.path.exists(enh_path):
        continue

    orig = cv2.imread(orig_path)
    enh = cv2.imread(enh_path)

    # resize both
    orig = cv2.resize(orig, resize_size)
    enh = cv2.resize(enh, resize_size)

    # stack horizontally
    combined = np.hstack((orig, enh))

    # add labels
    cv2.putText(combined, "Original", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(combined, "Enhanced", (resize_size[0] + 30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # save comparison
    save_path = os.path.join(out_dir, f"compare_{orig_name}")
    cv2.imwrite(save_path, combined)

print(f"\n✅ Done! {len(pairs)} comparisons saved in '{out_dir}'")
print("Each image shows: [Original | Enhanced]")
