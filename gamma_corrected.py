import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

def continuous_gamma_correction(img):
    """
    Adaptive gamma correction with continuous adjustment
    based on mean brightness of the underwater image.
    """
    # Normalize
    img = img.astype(np.float32) / 255.0

    # Convert to grayscale to measure brightness
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray) / 255.0

    # Continuous gamma computation
    gamma = 1.2 - mean_brightness
    gamma = np.clip(gamma, 0.5, 1.0)

    # Apply gamma correction
    corrected = np.power(img, gamma)
    corrected = np.clip(corrected * 255, 0, 255).astype(np.uint8)

    return corrected, gamma


if __name__ == "__main__":
    # ---------- PATHS ----------
    input_dir = r"C:\Users\Sony\underwater_dip\outputs\white_balance_adaptive"
    output_dir = r"C:\Users\Sony\underwater_dip\outputs\gamma_continuous"

    os.makedirs(output_dir, exist_ok=True)
    processed_count = 0

    for i, file in enumerate(os.listdir(input_dir)):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(input_dir, file)
            img = cv2.imread(img_path)
            if img is None:
                print(f" not read image: {file}")
                continue

            corrected, gamma = continuous_gamma_correction(img)
            cv2.imwrite(os.path.join(output_dir, file), corrected)
            processed_count += 1

            # Visualize first few
            if i < 3:
                plt.figure(figsize=(10, 5))
                plt.subplot(1, 2, 1)
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                plt.title("After White Balance")
                plt.axis("off")

                plt.subplot(1, 2, 2)
                plt.imshow(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB))
                plt.title(f"Continuous Gamma (γ={gamma:.2f})")
                plt.axis("off")
                plt.show()

    print(f"Continuous gamma correction complete! Processed {processed_count} images.")
    print(f"Results saved in: {output_dir}")
