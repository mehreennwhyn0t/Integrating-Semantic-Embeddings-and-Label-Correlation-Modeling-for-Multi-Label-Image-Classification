# Integrating Semantic Embeddings and Label-Correlation Modeling for Multi-Label Image Classification

This repository contains the full implementation of a multi-stage deep learning pipeline for multi-label land-cover classification using Sentinel-1 SAR imagery from the SEN12MS dataset. The project investigates how semantic embeddings and label-correlation modeling influence classification accuracy in low-data remote-sensing settings.

## Project Overview

Remote-sensing images often contain multiple land-cover types simultaneously, making multi-label classification essential. This project evaluates four progressively advanced model architectures:

### Phase-A — Baseline ResNet50
- 2-channel Sentinel-1 input (VV, VH)
- Independent sigmoid multi-label head

### Phase-B — Semantic Embedding + Correlation Refinement (Best Model)
- Adds lightweight correlation-refinement layer
- Best performance on small dataset

### Phase-C — Learnable Class Embeddings
- Projects image features + class vectors into a shared space
- More expressive but sensitive to data size

### Phase-D — GCN-Inspired Label Attention
- Learns label graphs + optional distillation
- Overfits due to limited data

## Dataset

- 700 Sentinel-1 tiles used  
- Split: 489 train, 105 val, 106 test  
- 10 land-cover classes (grouped ESA labels)  
- Per-tile SAR standardization (mean–std normalization)

## Key Results

### 3-Fold Cross-Validation (Baseline)
- Micro-F1: 0.782  
- mAP: 0.386  

### Final Test-Set Performance

| Model    | Micro-F1 | mAP    |
|----------|----------|--------|
| Phase-B  | 0.8675   | 0.4809 |
| Baseline | 0.7884   | 0.4112 |
| Phase-C  | 0.7570   | 0.4207 |
| Phase-D  | 0.6699   | 0.1830 |

Phase-B achieved the best overall performance.

## Deployment

The repository includes:
- Inference wrapper (`predict_image_from_path`)
- TorchScript export (`model_ts.pt`)
- ONNX export (`baseline.onnx`)
- Flask REST API for real-time predictions
- Run metadata (seed, splits, learning rate)


## Future Work

- Integrate Sentinel-2 for multimodal fusion  
- Train Phase-C/Phase-D on larger datasets  
- Use CLIP for semantic regularization  
- Improve imbalance handling with focal loss  
- Visualize label-correlation graphs  

## Contact

For questions:

- mehreenraheel.412@gmail.com  
- zraees08@gmail.com
