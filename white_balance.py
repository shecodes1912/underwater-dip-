import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

def adaptive_white_balance(img):
    """
    Adaptive Gray World white balance correction for underwater images.
    Automatically reduces over-correction (too much red) in shallow or balanced scenes.
    """
    img = img.astype(np.float32)
    b, g, r = cv2.split(img)

    # Compute channel means
    mean_r, mean_g, mean_b = np.mean(r), np.mean(g), np.mean(b)
    mean_gray = (mean_r + mean_g + mean_b) / 3

    # Compute scaling factors
    scale_r = mean_gray / (mean_r + 1e-5)
    scale_g = mean_gray / (mean_g + 1e-5)
    scale_b = mean_gray / (mean_b + 1e-5)

    # Detect blue dominance especially for underwater images
    blue_dominance = mean_b / ((mean_r + mean_g) / 2 + 1e-5)

    # --- Adaptive tuning ---
    if blue_dominance > 1.2:
        # Deep water: strong blue tint → apply full correction
        pass
    elif blue_dominance > 1.0:
        # Mild blue tint: limit red gain
        scale_r = 0.6 * scale_r + 0.4
    else:
        # Balanced or shallow water: reduce all gains
        scale_r = 0.4 * scale_r + 0.6
        scale_g = 0.6 * scale_g + 0.4
        scale_b = 0.8 * scale_b + 0.2

    # Apply scaling
    r *= scale_r
    g *= scale_g
    b *= scale_b

    balanced = cv2.merge([b, g, r])
    balanced = np.clip(balanced, 0, 255).astype(np.uint8)
    return balanced


if __name__ == "__main__":
    # ---------- FULL ABSOLUTE PATHS ----------
    input_dir = r"C:\Users\Sony\underwater_dip\dip_image\raw-890"          
    output_dir = r"C:\Users\Sony\underwater_dip\outputs\white_balance_adaptive"

    os.makedirs(output_dir, exist_ok=True)

    processed_count = 0
    for i, file in enumerate(os.listdir(input_dir)):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(input_dir, file)
            img = cv2.imread(img_path)

            if img is None:
                print(f"Could not read image: {file}")
                continue

            balanced_img = adaptive_white_balance(img)
            cv2.imwrite(os.path.join(output_dir, file), balanced_img)
            processed_count += 1

            # Visual check for first 3 images
            if i < 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                balanced_rgb = cv2.cvtColor(balanced_img, cv2.COLOR_BGR2RGB)

                plt.figure(figsize=(10,5))
                plt.subplot(1,2,1)
                plt.imshow(img_rgb)
                plt.title("Original")
                plt.axis("off")

                plt.subplot(1,2,2)
                plt.imshow(balanced_rgb)
                plt.title("Adaptive White Balance")
                plt.axis("off")
                plt.show()

    print(f"✅ Adaptive white balance completed! Processed {processed_count} images.")
    print(f"Results saved in: {output_dir}")
