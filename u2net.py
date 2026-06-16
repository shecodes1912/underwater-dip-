import torch
import torchvision.transforms as T
from PIL import Image
import cv2, numpy as np, os
from torchvision import models

# 1. Load pretrained U2Net saliency model from torch hub
model = torch.hub.load("xuebinqin/U-2-Net", "u2net")
model.eval()

def detect_salient_objects(img_path, save_path):
    transform = T.Compose([
        T.Resize((320, 320)),
        T.ToTensor()
    ])
    image = Image.open(img_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        pred = model(tensor)[0][:, 0, :, :]
        mask = pred.squeeze().cpu().numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min())
    mask = (mask * 255).astype(np.uint8)
    cv2.imwrite(save_path, mask)

input_dir = r"C:\Users\Sony\underwater_dip\outputs\clahe"
output_dir = r"C:\Users\Sony\underwater_dip\outputs\saliency_objects"
os.makedirs(output_dir, exist_ok=True)

for img_file in os.listdir(input_dir)[:20]:  # limit for speed
    if img_file.lower().endswith((".jpg", ".png")):
        inp = os.path.join(input_dir, img_file)
        out = os.path.join(output_dir, img_file)
        detect_salient_objects(inp, out)

print("✅ Saliency-based pseudo-object detection completed!")
