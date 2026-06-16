import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

def edge_segmentation(img):
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to smooth noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)

    # --- Canny Edge Detection ---
    edges_canny = cv2.Canny(blurred, 50, 150)

    # --- Sobel Edge Detection ---
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel_edges = cv2.magnitude(sobelx, sobely)
    sobel_edges = cv2.normalize(sobel_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # --- Combine both edge maps ---
    combined = cv2.bitwise_or(edges_canny, sobel_edges)

    # --- Morphological Filtering ---
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel, iterations=1)

    return edges_canny, sobel_edges, morph


if __name__ == "__main__":
    input_dir = r"C:\Users\Sony\underwater_dip\outputs\clahe"
    output_dir = r"C:\Users\Sony\underwater_dip\outputs\edge_segmentation"
    os.makedirs(output_dir, exist_ok=True)

    sample_images = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.png'))])[:10]

    for file in sample_images:
        path = os.path.join(input_dir, file)
        img = cv2.imread(path)
        if img is None:
            continue

        edges_canny, sobel_edges, morph = edge_segmentation(img)

        # Save results
        cv2.imwrite(os.path.join(output_dir, f"{file[:-4]}_canny.png"), edges_canny)
        cv2.imwrite(os.path.join(output_dir, f"{file[:-4]}_sobel.png"), sobel_edges)
        cv2.imwrite(os.path.join(output_dir, f"{file[:-4]}_morph.png"), morph)

        # Optional: visualize 1–2 samples
        if sample_images.index(file) < 5:
            plt.figure(figsize=(12, 6))
            plt.subplot(1, 4, 1)
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            plt.title("Enhanced Image")
            plt.axis("off")
            plt.subplot(1, 4, 2)
            plt.imshow(edges_canny, cmap='gray')
            plt.title("Canny")
            plt.axis("off")
            plt.subplot(1, 4, 3)
            plt.imshow(sobel_edges, cmap='gray')
            plt.title("Sobel")
            plt.axis("off")
            plt.subplot(1, 4, 4)
            plt.imshow(morph, cmap='gray')
            plt.title("Morphological Result")
            plt.axis("off")
            plt.show()

    print(f"✅ Edge-based segmentation completed! Results saved in: {output_dir}")
