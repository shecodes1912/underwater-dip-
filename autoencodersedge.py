import os
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models

# -----------------------------
# PATHS
# -----------------------------
input_dir = r"C:\Users\Sony\underwater_dip\outputs\edge_segmentation"
save_dir = r"C:\Users\Sony\underwater_dip\outputs\autoencoder_edges"
os.makedirs(save_dir, exist_ok=True)


# -----------------------------
# FUSED EDGE LOADER FUNCTION
# -----------------------------
def load_fused_edges(input_dir, max_images=200):
    images = []

    all_files = [f for f in os.listdir(input_dir) if f.lower().endswith(".png")]
    print(f"🟢 Found {len(all_files)} total edge files in folder '{input_dir}'.")

    base_map = {}
    # Handles both 101_img__canny.png and 10139_canny.png
    for f in all_files:
        match = re.match(r"([0-9A-Za-z]+)(?:_img)?__?([a-zA-Z]+)\.png$", f)
        if match:
            base, edge_type = match.groups()
            base_map.setdefault(base, {})[edge_type.lower()] = f

    print(f"🟢 Unique base image groups detected: {len(base_map)}")
    print("🟡 Example groups:")
    for i, (b, fs) in enumerate(base_map.items()):
        print("   ", b, "→", list(fs.keys()))
        if i >= 5:
            break

    for base, files in list(base_map.items())[:max_images]:
        imgs = []
        for edge_type in ["canny", "sobel", "morph"]:
            if edge_type in files:
                path = os.path.join(input_dir, files[edge_type])
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, (128, 128)).astype(np.float32) / 255.0
                    imgs.append(img)
                else:
                    print(f"⚠️ Failed to read {path}")

        if len(imgs) == 0:
            print(f"⚠️ No valid edge images for {base}")
            continue

        fused = np.mean(imgs, axis=0)
        images.append(fused)

    images = np.array(images)[..., np.newaxis]
    print(f"✅ Successfully fused {len(images)} image sets (shape: {images.shape})")
    return images


# -----------------------------
# CALL THE LOADER
# -----------------------------
images = load_fused_edges(input_dir, max_images=30)

if len(images) == 0:
    raise ValueError("❌ No images were loaded. Please check your folder or file naming pattern.")
else:
    print("✅ Images loaded successfully:", images.shape)


# -----------------------------
# DEFINE AUTOENCODER MODEL
# -----------------------------
input_img = layers.Input(shape=(128, 128, 1))

# Encoder
x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(input_img)
x = layers.MaxPooling2D((2,2), padding='same')(x)
x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
encoded = layers.MaxPooling2D((2,2), padding='same')(x)

# Decoder
x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(encoded)
x = layers.UpSampling2D((2,2))(x)
x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(x)
x = layers.UpSampling2D((2,2))(x)
decoded = layers.Conv2D(1, (3,3), activation='sigmoid', padding='same')(x)

autoencoder = models.Model(input_img, decoded)
autoencoder.compile(optimizer='adam', loss='mse')

# -----------------------------
# TRAIN AUTOENCODER
# -----------------------------
print("🚀 Starting training ...")
autoencoder.fit(images, images, epochs=20, batch_size=8, shuffle=True, verbose=1)
print("✅ Training completed.")


# -----------------------------
# VISUALIZE & SAVE RESULTS
# -----------------------------
for i in range(min(30, len(images))):
    img = images[i]
    recon = autoencoder.predict(img[np.newaxis, ...])[0]
    diff = np.abs(img - recon)
    diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)

    diff_path = os.path.join(save_dir, f"edge_diff_map_{i}.png")
    cv2.imwrite(diff_path, (diff_norm.squeeze() * 255).astype(np.uint8))

    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    ax[0].imshow(img.squeeze(), cmap='gray'); ax[0].set_title("Fused Edge Input"); ax[0].axis('off')
    ax[1].imshow(recon.squeeze(), cmap='gray'); ax[1].set_title("Reconstructed"); ax[1].axis('off')
    ax[2].imshow(diff_norm.squeeze(), cmap='hot'); ax[2].set_title("Difference Map"); ax[2].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"edge_autoencoder_result_{i}.png"))
    plt.close()

print(f"✅ Edge Autoencoder results saved in {save_dir}")
