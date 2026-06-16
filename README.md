# Underwater Image Enhancement and Object Detection Framework

A comprehensive framework combining classical image processing with deep learning for underwater image enhancement and unsupervised object detection.

## Features
- **3-Stage Enhancement Pipeline**: Adaptive white balance, gamma correction, and CLAHE
- **Multi-Modal Object Detection**: RGB autoencoder + Edge autoencoder + U2Net saliency fusion
- **Unsupervised Learning**: No labeled data required
- **Robust Evaluation**: UIQM, UCIQE, PSNR, and SSIM metrics

## Results
- **UIQM Improvement**: +1,740 average (21 test images)
- **SSIM Fidelity**: 0.84 average structural similarity
- **Object Detection**: 1-47 objects detected per image

## Installation

### Prerequisites
- Python 3.8+
- PyTorch
- OpenCV
- scikit-image
- numpy

### Setup
```bash
git clone https://github.com/yourusername/underwater_dip.git
cd underwater_dip
pip install -r requirements.txt
```

## Usage

### Enhancement
```python
from autoencoder import enhance_image
enhanced = enhance_image('path/to/raw_image.jpg')
```

### Object Detection
```python
from fusion import detect_objects
objects = detect_objects(enhanced_image)
```

## Project Structure
```
underwater_dip/
├── autoencoder.py           # RGB reconstruction model
├── autoencodersedge.py      # Edge reconstruction model
├── u2net.py                 # Saliency detection
├── fusion.py                # Multi-modal fusion
├── white_balance.py         # Color correction
├── gamma_corrected.py       # Gamma adjustment
├── sharpen_clahe.py         # CLAHE denoising
├── segmentation.py          # Semantic segmentation
├── metrics.py               # Quality metrics
├── dip_image/               # Raw images
├── outputs/                 # Results directory
└── research_paper.tex       # LaTeX paper
```

## Results
See `outputs/` directory for:
- Enhanced images
- Detection heatmaps
- Segmentation masks
- Quality metrics (CSV files)

## Paper
"Multi-Modal Fusion Framework for Underwater Image Enhancement and Unsupervised Object Detection" - ICCIS 2026

## Authors
Your Name(s)

## License
MIT License
