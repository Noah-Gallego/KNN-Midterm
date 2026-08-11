# KNN Midterm

Coursework project for handwritten digit classification using k-nearest neighbors in vanilla NumPy.

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,numpy&theme=light" alt="Python and NumPy" />
</p>

## Overview

The dataset contains 32×32 binary images for digits 0–9. The project compares four distance metrics on raw and preprocessed data and includes cross-validation, visual analysis, failure examples, and a presentation deck.

## Preview

![KNN accuracy by distance metric](https://noah-readme-assets-v4.vercel.app/KNN-Midterm/accuracy_vs_k.png)

The chart compares cross-validation accuracy across neighbor counts and distance metrics.

## Repository contents

- `knn.py` — data loading, preprocessing, distance functions, KNN, and cross-validation
- `data/` — PNG and TXT dataset copies plus custom hand-drawn digits
- `figures/` — accuracy, confusion matrix, failure, and class-map figures
- `preprocess/` — preprocessing-stage visualizations
- `slides/` — CSU Bakersfield-styled figures and deck builder
- `KNN_Presentation.pptx` — final presentation

## Usage

Install the dependencies used by the scripts:

```bash
pip install numpy matplotlib Pillow python-pptx
python knn.py
python figures/accuracy_vs_k.py
python figures/confusion_matrix.py
python slides/build_pptx.py
```

The main script performs cross-validation and saves `boxplot_accuracy.png`. Individual figure scripts require their referenced data and results to be available.

## Recorded results

The README's existing experiment table reports preprocessed accuracies of 73.2% for Euclidean, 72.1% for Manhattan, 71.2% for Chebyshev, and 74.0% for Minkowski. The reported protocol used shuffled 85/15 splits and 5,000 trials per k.

## Academic context

This is CSU Bakersfield coursework. No license is declared; dataset and course materials retain their original rights and attribution.

> [!IMPORTANT]
> The reported accuracy table is preserved project output; rerun the scripts with the included data before treating it as a reproducible benchmark.

## Analysis flow

```mermaid
flowchart LR
    A[PNG and TXT digit data] --> B[Preprocessing]
    B --> C[Distance metric]
    C --> D[K-nearest neighbors]
    D --> E[Cross-validation]
    E --> F[Figures and presentation]
```
