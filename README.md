# TestingMicroscopy

A research framework for **3D microscopy image enhancement and translation** using deep learning. This project focuses on image-to-image translation, super-resolution, and quality enhancement for biological and medical microscopy data.

## Features

- **3D Volume Processing**: Handle volumetric microscopy data with patch-based processing
- **Multiple Architectures**: Support for GANs, CycleGAN, Autoencoders, and Latent Diffusion Models
- **Flexible Networks**: 14+ encoder-decoder variants including 3D UNet with residual blocks
- **Test-Time Augmentation**: Improve inference quality with flip and transpose augmentation
- **Weighted Patch Blending**: Seamless assembly of large volumes from overlapping patches

## Project Structure

```
TestingMicroscopy/
├── models/                    # High-level model classes
│   ├── base.py               # BaseModel (PyTorch Lightning module)
│   ├── ae0iso0tc.py          # AutoEncoder with isotropic scaling
│   └── IsoScopeXXcyc0cut.py  # CycleGAN with CUT loss
├── networks/                  # Network architectures
│   ├── EncoderDecoder/       # Encoder-decoder variants (UNet3D, etc.)
│   ├── cyclegan/             # CycleGAN implementation
│   ├── DeScarGan/            # DeScar GAN model
│   ├── resunet/              # Residual UNet
│   ├── ldm/                  # LDM networks
│   ├── networks.py           # Core network utilities
│   └── loss.py               # Loss functions
├── ldm/                       # Latent Diffusion Model components
│   ├── modules/              # Diffusion modules, encoders, attention
│   ├── ldmaex2.yaml          # Config for 2x upsampling
│   └── ldmaex2x2.yaml        # Config for 2x2 upsampling
├── taming/                    # VQGAN-like modules
├── utils/                     # Utility functions
│   ├── model_utils.py        # Dynamic model loading
│   ├── data_utils.py         # Image processing utilities
│   └── get_args.py           # Argument parsing
├── test/                      # Test configurations
│   ├── config.yaml           # Local machine config
│   └── config_ghc.yaml       # GHC server config
├── test_ae.py                 # Autoencoder testing script
└── test_combine.py            # Combined model testing script
```

## Requirements

- Python 3.x
- PyTorch
- PyTorch Lightning
- torchvision
- tifffile
- einops
- PyYAML

## Installation

```bash
git clone https://github.com/your-repo/TestingMicroscopy.git
cd TestingMicroscopy
pip install torch torchvision pytorch-lightning tifffile einops pyyaml
```

## Usage

### Testing Autoencoder Models

```python
python test_ae.py
```

The `test_ae.py` script supports multiple test functions:
- `test_womac4ae()` - Test WOMAC4 dataset
- `test_Fly0B()` - Test Fly0B dataset
- `test_DPM4Xtc()` - Test DPM4X with temporal coherence

### Testing Combined Models

```python
python test_combine.py
```

### Configuration

Edit the YAML configuration files in `test/` to customize:
- Dataset paths
- Patch sizes and overlap regions
- Normalization methods
- Model architecture parameters

Example configuration (`test/config.yaml`):
```yaml
dataset: DPM4X
patch_size: [64, 64, 64]
overlap: [16, 16, 16]
normalization: exponential
```

## Supported Architectures

| Architecture | Description | Location |
|--------------|-------------|----------|
| Encoder-Decoder | Basic autoencoder variants | `networks/EncoderDecoder/` |
| 3D UNet | Volumetric segmentation/translation | `networks/EncoderDecoder/ed023eunet3d.py` |
| 3D UNet + Residual | UNet with residual blocks | `networks/EncoderDecoder/ed023eunet3dres.py` |
| CycleGAN | Unpaired image translation | `networks/cyclegan/` |
| DeScarGAN | Scar removal GAN | `networks/DeScarGan/` |
| LDM | Latent Diffusion Models | `ldm/` |

## Data Pipeline

1. **Load**: Read TIFF microscopy images (3D volumes)
2. **Normalize**: Apply intensity normalization (exponential or min-max)
3. **Patch**: Split into overlapping patches
4. **Process**: Encode → Latent Space → Decode
5. **Augment**: Apply test-time augmentation (optional)
6. **Assemble**: Blend patches using weighted blending
7. **Save**: Export results as TIFF

## Datasets

This framework has been tested with:
- **DPM4X**: 3D medical/microscopy data
- **Fly0B**: Drosophila brain imaging data

## Loss Functions

Available loss functions in `networks/loss.py`:
- Adversarial loss (GAN)
- L1/L2 reconstruction loss
- Perceptual loss (VGG-based)
- LPIPS loss
- PatchNCE loss (for contrastive learning)

## License

[Add your license here]

## Citation

If you use this code in your research, please cite:

```bibtex
[Add citation information here]
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
