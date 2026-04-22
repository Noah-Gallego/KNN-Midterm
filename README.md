# KNN Midterm

Handwritten digit classification (0-9, 32x32 binary images) using k-nearest neighbors in vanilla NumPy.

## Layout

- `knn.py` - distance functions, data loader, preprocessing pipeline, KNN, cross-validation. Run directly to cross-validate all 4 distance metrics on preprocessed data.
- `data/` - PNG and TXT copies of the dataset, plus custom hand-drawn digits
- `figures/` - presentation figures (accuracy vs k, confusion matrix, failures, class map)
- `preprocess/` - pipeline stage visualization
- `slides/` - CSU Bakersfield-styled figures and the `build_pptx.py` deck builder
- `KNN_Presentation.pptx` - final slide deck

## Running

```bash
pip install numpy matplotlib Pillow python-pptx
python knn.py                       # preprocessed 5,000-trial CV, saves boxplot_accuracy.png
python figures/accuracy_vs_k.py     # accuracy vs k plot
python figures/confusion_matrix.py  # 10x10 confusion matrix
python slides/build_pptx.py         # rebuild KNN_Presentation.pptx
```

## Results

| distance  | best k | accuracy (raw) | accuracy (preprocessed) |
|-----------|--------|----------------|-------------------------|
| euclidean | 1      | 36.2%          | 73.2%                   |
| manhattan | 1      | 36.2%          | 72.1%                   |
| chebyshev | 2      |  9.2%          | 71.2%                   |
| minkowski | 1      | 36.2%          | 74.0%                   |

Cross-validation: 85/15 shuffled splits, 5,000 trials per k.
