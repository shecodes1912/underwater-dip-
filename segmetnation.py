import torch
from torchvision import models, transforms
from PIL import Image
import cv2, os, numpy as np
from tqdm import tqdm

# --- Settings ---
input_dir = r"C:\Users\Sony\underwater_dip\outputs\segmentation_fast"   # Enhanced images
output_dir = r"C:\Users\Sony\underwater_dip\outputs\deeplab_visual"
os.makedirs(output_dir, exist_ok=True)

num_samples = 30        # process 30 images
resize_size = (256, 256)

# --- Load pretrained DeepLabV3 model ---
model = models.segmentation.deeplabv3_resnet50(
    weights="COCO_WITH_VOC_LABELS_V1"
).eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# --- Transformations ---
transform = transforms.Compose([
    transforms.Resize(resize_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- Select first N images ---
all_imgs = [
    f for f in os.listdir(input_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
][:num_samples]

# --- Process each image ---
for img_name in tqdm(all_imgs, desc="Segmenting & visualizing"):
    img_path = os.path.join(input_dir, img_name)
    image = Image.open(img_path).convert("RGB")
    inp = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(inp)["out"][0]
    mask = output.argmax(0).byte().cpu().numpy()

    # --- Create color mask ---
    mask_color = cv2.applyColorMap(mask * 10, cv2.COLORMAP_JET)
    mask_color = cv2.resize(mask_color, image.size)

    # --- Create overlay ---
    orig_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_cv, 0.6, mask_color, 0.4, 0)

    # --- Combine into a single 3-column grid ---
    combined = np.hstack([
        cv2.resize(orig_cv, resize_size),
        cv2.resize(mask_color, resize_size),
        cv2.resize(overlay, resize_size)
    ])

    # --- Save outputs ---
    save_path = os.path.join(output_dir, img_name.replace(".", "_compare."))
    cv2.imwrite(save_path, combined)

print(f"\n✅ Done! {num_samples} comparison images saved in '{output_dir}'")
print("Each image shows: [Original | Mask | Overlay]")
