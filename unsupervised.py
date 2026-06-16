import cv2, os, csv
import numpy as np
import matplotlib.pyplot as plt

def detect_objects(img):
    # ----- 1. Saliency -----
    sal = cv2.saliency.StaticSaliencySpectralResidual_create()
    success, sal_map = sal.computeSaliency(img)
    sal_map = (sal_map * 255).astype("uint8")

    # ----- 2. Edge + Morph -----
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    kernel = np.ones((3,3), np.uint8)
    morph = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ----- 3. Fusion -----
    sal_norm = cv2.normalize(sal_map.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    edge_norm = cv2.normalize(morph.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
    fused = (0.6*sal_norm + 0.4*edge_norm)
    fused = (fused*255).astype("uint8")

    # ----- 4. Threshold + Contours -----
    _, binary = cv2.threshold(fused, 128, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w*h > 500:  # ignore tiny regions
            detections.append((x, y, w, h))
            cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

    return img, len(detections), sal_map, fused

# ---------------- MAIN ----------------
if __name__ == "__main__":
    input_dir  = r"C:\Users\Sony\underwater_dip\outputs\clahe"
    output_dir = r"C:\Users\Sony\underwater_dip\outputs\unsupervised_detection"
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image", "Detected_Objects", "Avg_Saliency", "Avg_EdgeFusion"])

        files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg','.png'))][:30]
        for file in files:
            path = os.path.join(input_dir, file)
            img = cv2.imread(path)
            if img is None: 
                continue

            detected_img, count, sal_map, fused = detect_objects(img)

            # Save visual outputs
            cv2.imwrite(os.path.join(output_dir, f"{file[:-4]}_detect.png"), detected_img)
            cv2.imwrite(os.path.join(output_dir, f"{file[:-4]}_saliency.png"), sal_map)
            cv2.imwrite(os.path.join(output_dir, f"{file[:-4]}_fused.png"), fused)

            # Metrics
            writer.writerow([file, count, float(np.mean(sal_map)), float(np.mean(fused))])

            # optional preview for first 2
            if files.index(file) < 2:
                plt.figure(figsize=(12,6))
                plt.subplot(1,3,1); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title("Enhanced")
                plt.subplot(1,3,2); plt.imshow(sal_map, cmap='gray'); plt.title("Saliency")
                plt.subplot(1,3,3); plt.imshow(cv2.cvtColor(detected_img, cv2.COLOR_BGR2RGB)); plt.title("Detected")
                plt.show()

    print(f"✅ Completed unsupervised detection for {len(files)} images.")
    print(f"Results & summary CSV saved in: {output_dir}")
