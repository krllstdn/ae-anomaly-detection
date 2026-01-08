# Anomaly Detection using Autoencoders

Semestral project comparing different autoencoder architectures for anomaly detection in synthetic dental X-ray images.

## Overview

This project implements and evaluates four different approaches for detecting anomalies (dental caries) in X-ray images using unsupervised learning. The models are trained exclusively on healthy images and use reconstruction error as an anomaly score.

### Implemented Methods

1. **Classical Autoencoder (Fully-Connected)** - Dense layers with bottleneck architecture
2. **Convolutional Autoencoder** - CNN-based with spatial hierarchies
3. **Variational Autoencoder (VAE)** - Probabilistic latent space with KL divergence
4. **PCA Baseline** - Linear dimensionality reduction for comparison

## Project Files

- **`Anomaly-Detection.ipynb`** - Main Jupyter notebook with complete implementation
- **`Anomaly-Detection-Report.pdf`** - Written report with theoretical background and analysis
- **`Anomaly-Detection-Notebook.pdf`** - PDF export of the notebook with all outputs
- **`requirements.txt`** - Python package dependencies

## Results Summary

| Model              | ROC AUC | Error (Healthy) | Error (Anomalous) | Separation Ratio |
|-------------------|---------|-----------------|-------------------|------------------|
| Classical AE (FC) | 0.9742  | 0.0113          | 0.0214            | 1.89             |
| Convolutional AE  | 0.9698  | 0.0106          | 0.0188            | 1.77             |
| VAE               | 0.9309  | 0.0216          | 0.0358            | 1.66             |
| PCA               | 0.9514  | 0.0096          | 0.0152            | 1.58             |

**Best performer:** Classical Autoencoder (fully-connected) with AUC = 0.9742

## Key Features

- **Synthetic Data Generation**: Realistic X-ray-like images with controllable anomalies
- **Multiple Architectures**: Comparison of different autoencoder types
- **Comprehensive Evaluation**: ROC curves, error distributions, pixel-wise error maps
- **Visualization**: Heatmap overlays showing anomalous regions
- **Modular Design**: Easy to extend to real medical imaging datasets

## Installation

### Requirements

- Python 3.8+
- TensorFlow 2.20+
- NumPy, Matplotlib, Scikit-learn, Pandas

### Setup

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter notebook
jupyter notebook Anomaly-Detection.ipynb
```

## How It Works

### Training Phase

1. Generate 2000 synthetic healthy X-ray images
2. Train each autoencoder to reconstruct healthy images
3. Models learn the distribution of "normal" data

### Testing Phase

1. Generate 200 healthy + 200 anomalous test images
2. Compute reconstruction error for each test image
3. High reconstruction error → Anomaly detected
4. Create pixel-wise error heatmaps for localization

### Anomaly Score

For each image, the anomaly score is the Mean Squared Error (MSE) between the original and reconstructed image:

```
score = mean((original - reconstructed)²)
```

## Architecture Details

### Classical Autoencoder
- **Encoder**: 4096 → 512 → 256 → 128 → 32
- **Decoder**: 32 → 128 → 256 → 512 → 4096
- **Activation**: ReLU (hidden), Sigmoid (output)

### Convolutional Autoencoder
- **Encoder**: Conv2D (32, 64, 128) + MaxPooling + Dense(32)
- **Decoder**: Dense + Reshape + Conv2DTranspose + UpSampling
- **Image size**: 64×64×1

### Variational Autoencoder
- **Latent distribution**: N(μ, σ²) with 32-dimensional latent space
- **Loss**: Reconstruction loss + KL divergence
- **Reparameterization trick**: z = μ + σ · ε, where ε ~ N(0, 1)

## Dataset

### Synthetic X-ray Generation

Images are procedurally generated with:
- Sinusoidal patterns mimicking tooth structure
- Multi-scale Perlin noise for realistic texture
- Gaussian blobs for simulating dental caries

**Training set**: 2000 healthy images
**Test set**: 200 healthy + 200 anomalous images
**Image size**: 64×64 grayscale

## Visualization Examples

The notebook includes:
- Sample healthy vs anomalous images
- ROC curves comparing all methods
- Per-model reconstructions with error heatmaps
- Overlay visualizations highlighting anomalous regions

## Known Limitations

1. **VAE Loss Function**: Currently uses binary cross-entropy (Bernoulli assumption). For continuous grayscale images, MSE loss (Gaussian assumption) would be more theoretically appropriate.
2. **Synthetic Data**: Results on real medical images may differ due to increased complexity and variability.
3. **Fixed Threshold**: Anomaly detection requires setting a threshold on reconstruction error.

## Future Work

- Adapt for real dental X-ray datasets
- Experiment with deeper architectures (ResNet-based autoencoders)
- Implement attention mechanisms for better anomaly localization
- Test on other medical imaging modalities (CT, MRI)
- Add data augmentation for improved robustness

## Course Information

**Course**: ZMO (Zpracování medicínských obrazů / Medical Image Processing)
**Assignment**: Semestral Project - Anomaly Detection
**Dataset**: Synthetic dental X-rays (with option for real data)

## References

- Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes. arXiv:1312.6114
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
- Reconstruction-based anomaly detection techniques in deep learning

## License

This project is submitted as academic coursework.
