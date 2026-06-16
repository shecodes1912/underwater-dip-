import cv2
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
import matplotlib.pyplot as plt
import csv
import random

# ---------- Safe Metric Functions ----------

def calc_UIQM(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    r, g, b = cv2.split(img)

    rg = np.std(r - g)
    yb = np.std((r + g) / 2 - b)
    uicm = np.sqrt(np.clip(rg**2 + yb**2, 0, None))

    safe_img = np.clip(img, 1e-6, 1.0)
    entropy = -np.sum(safe_img * np.log2(safe_img)) / safe_img.size

    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sharpness = np.var(cv2.Laplacian(gray, cv2.CV_64F))

    return float(0.0282 * uicm + 0.2953 * entropy + 3.5753 * sharpness)


def calc_UCIQE(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(img)

    chroma = np.sqrt(a**2 + b**2)
    uc = float(np.mean(np.clip(chroma, 0, None)))
    sc = float(np.std(chroma))
    contrast = float(np.std(l))

    uciqe = 0.4680 * sc + 0.2745 * contrast + 0.2576 * uc
    return float(uciqe / 100)


# ---------- Evaluation & Comparison ----------

def evaluate_comparison(before_dir, after_dir, save_dir, max_images=30):
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "metrics_comparison.csv")

    all_files = [f for f in os.listdir(before_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(all_files)
    all_files = all_files[:max_images]

    results = []

    for file in all_files:
        before_path = os.path.join(before_dir, file)
        after_path = os.path.join(after_dir, file)
        if not os.path.exists(after_path):
            continue

        before = cv2.imread(before_path)
        after = cv2.imread(after_path)
        if before is None or after is None:
            continue

        after = cv2.resize(after, (before.shape[1], before.shape[0]))

        # ---- Before metrics ----
        uiqm_before = calc_UIQM(before)
        uciqe_before = calc_UCIQE(before)

        # ---- After metrics ----
        psnr_val = psnr(before, after, data_range=255)
        ssim_val = ssim(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(after, cv2.COLOR_BGR2GRAY))
        uiqm_after = calc_UIQM(after)
        uciqe_after = calc_UCIQE(after)

        # ---- Differences ----
        d_uiqm = uiqm_after - uiqm_before
        d_uciqe = uciqe_after - uciqe_before

        results.append([
            file,
            uiqm_before, uiqm_after, d_uiqm,
            uciqe_before, uciqe_after, d_uciqe,
            psnr_val, ssim_val
        ])

    if not results:
        print("❌ No valid pairs found!")
        return

    # --- Save CSV ---
    with open(csv_path, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Image",
                     "UIQM_before", "UIQM_after", "ΔUIQM",
                     "UCIQE_before", "UCIQE_after", "ΔUCIQE",
                     "PSNR", "SSIM"])
        writer.writerows(results)



    # --- Compute averages ---
    arr = np.array(results, dtype=object)
    mean_uiqm_diff = np.mean(arr[:, 3].astype(float))
    mean_uciqe_diff = np.mean(arr[:, 6].astype(float))
    mean_psnr = np.mean(arr[:, 7].astype(float))
    mean_ssim = np.mean(arr[:, 8].astype(float))

    print("\n📊 Average Improvements (Based on 30 Random Images):")
    print(f"🔹 ΔUIQM  : +{mean_uiqm_diff:.3f}")
    print(f"🔹 ΔUCIQE : +{mean_uciqe_diff:.3f}")
    print(f"🔹 PSNR   : {mean_psnr:.2f} dB")
    print(f"🔹 SSIM   : {mean_ssim:.3f}")

    # --- Summary bar plot ---
    labels = ["ΔUIQM", "ΔUCIQE", "PSNR", "SSIM"]
    values = [mean_uiqm_diff, mean_uciqe_diff, mean_psnr, mean_ssim]
    plt.figure(figsize=(6,4))
    plt.bar(labels, values, color=["coral","lightblue","lightgreen","orchid"])
    plt.title("Average Improvement After Enhancement")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "metrics_comparison_summary.png"))
    plt.close()

    print(f"✅ Results saved in: {save_dir}")
    print(f"📄 metrics_comparison.csv")
    print(f"🖼️ metrics_comparison_summary.png")


# ---------- MAIN ----------

if __name__ == "__main__":
    before_dir = r"C:\Users\Sony\underwater_dip\dip_image\raw-890"
    after_dir  = r"C:\Users\Sony\underwater_dip\outputs\clahe"
    save_dir   = r"C:\Users\Sony\underwater_dip\outputs\metrics"

    evaluate_comparison(before_dir, after_dir, save_dir, max_images=30)
