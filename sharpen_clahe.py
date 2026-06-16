import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

def clahe_denoise(img):
    """
    Applies CLAHE for local contrast enhancement,
    followed by denoising for smooth natural appearance.
    """
    # Convert to LAB color space for better contrast handling
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE to L channel (lightness)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)

    # Merge back and convert to BGR
    lab_clahe = cv2.merge((l_clahe, a, b))
    enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    # Apply gentle denoising
    denoised = cv2.fastNlMeansDenoisingColored(enhanced, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
    return denoised


if __name__ == "__main__":
    # Input: output from gamma correction
    input_dir = r"C:\Users\Sony\underwater_dip\outputs\gamma_continuous"
    output_dir = r"C:\Users\Sony\underwater_dip\outputs\clahe"

    os.makedirs(output_dir, exist_ok=True)
    processed_count = 0

    for i, file in enumerate(os.listdir(input_dir)):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(input_dir, file)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Could not read image: {file}")
                continue

            final_img = clahe_denoise(img)
            cv2.imwrite(os.path.join(output_dir, file), final_img)
            processed_count += 1

            # Visualize for first few
            if i < 3:
                plt.figure(figsize=(12, 6))
                plt.subplot(1, 2, 1)
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                plt.title("After Gamma Correction")
                plt.axis("off")

                plt.subplot(1, 2, 2)
                plt.imshow(cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB))
                plt.title("CLAHE + Denoised")
                plt.axis("off")
                plt.show()

    print(f"CLAHE + Denoising complete! Processed {processed_count} images.")
    print(f"Results saved in: {output_dir}")
