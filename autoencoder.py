import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------- 1️⃣ Data loading ----------
input_dir = r"C:\Users\Sony\underwater_dip\outputs\clahe"
img_size = (128, 128)
output_folder = r"C:\Users\Sony\underwater_dip\outputs\rgb_autoencoder"
os.makedirs(output_folder, exist_ok=True)

def load_images(folder, limit=200):
    imgs = []
    filenames = []
    for i, f in enumerate(os.listdir(folder)):
        if i >= limit: break
        if f.lower().endswith(('.jpg', '.png')):
            img = cv2.imread(os.path.join(folder, f))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, img_size)
            imgs.append(img / 255.0)
            filenames.append(os.path.splitext(f)[0])  # store base filename
    return np.array(imgs, dtype=np.float32), filenames

images, filenames = load_images(input_dir, limit=200)
print("✅ Loaded:", images.shape)

# ---------- 2️⃣ Build Autoencoder ----------
def build_autoencoder():
    encoder_input = layers.Input(shape=(128,128,3))
    x = layers.Conv2D(32, 3, activation='relu', padding='same', strides=2)(encoder_input)
    x = layers.Conv2D(64, 3, activation='relu', padding='same', strides=2)(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same', strides=2)(x)
    encoded = layers.Conv2D(256, 3, activation='relu', padding='same', strides=2)(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, activation='relu', padding='same')(encoded)
    x = layers.Conv2DTranspose(64, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, activation='relu', padding='same')(x)
    decoded = layers.Conv2DTranspose(3, 3, strides=2, activation='sigmoid', padding='same')(x)

    model = models.Model(encoder_input, decoded)
    model.compile(optimizer='adam', loss='mse')
    return model

autoencoder = build_autoencoder()
autoencoder.summary()

# ---------- 3️⃣ Train ----------
datagen = ImageDataGenerator(horizontal_flip=True, rotation_range=10)
autoencoder.fit(datagen.flow(images, images, batch_size=8),
                epochs=15, verbose=1)

autoencoder.save("underwater_autoencoder.h5")
print("✅ Training complete and model saved!")

# ---------- 4️⃣ Evaluate + Save Outputs ----------
sample = images
recon = autoencoder.predict(sample)

for i in range(len(sample)):
    inp = (sample[i]*255).astype(np.uint8)
    out = (recon[i]*255).astype(np.uint8)

    diff = cv2.absdiff(inp, out)
    gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)

    # Save outputs
    base_name = filenames[i]
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_input.png"), cv2.cvtColor(inp, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_recon.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_folder, f"{base_name}_diff.png"), mask)

print(f"✅ All RGB autoencoder outputs saved in {output_folder}")

