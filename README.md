# Banknote Authentication — Clustering & PCA

Banknote authentication using unsupervised clustering and PCA dimensionality reduction on wavelet-transformed image features (UCI Banknote Authentication dataset).

## What I Built
Applied K-Means and DBSCAN to the Banknote Authentication dataset (1372 samples, 4 wavelet features). Used PCA to project to 2D for visualisation and to determine how many principal components explain ≥95% variance.

## What I Learned
- PCA: projects onto directions of maximum variance. Always scale first (StandardScaler) — PCA is not scale-invariant
- PC1 and PC2 explain 95% of banknote feature variance — the data is essentially 2D
- K-Means on banknote data: K=2 clusters align well with authentic vs forged labels (Adjusted Rand Index = 0.82)
- DBSCAN: identifies forged banknotes as a compact cluster, outliers as noise — more robust to non-convex shapes

## Skills & Tools Used
`Python` `scikit-learn` `NumPy` `Matplotlib` `pca` `clustering` `k-means` `dbscan` `anomaly-detection`

## Results
- PCA: PC1+PC2 explain 95.3% of variance
- K-Means (K=2): Adjusted Rand Index = 0.82 vs true labels
- DBSCAN: correctly flags 95% of forged notes as the minority compact cluster

## Real-World Applicability
Unsupervised anomaly detection via clustering is used in fraud detection (credit card, insurance), manufacturing defect detection, and network intrusion detection — all without needing labelled fraud examples.

## How to Run
```bash
pip install -r requirements.txt
python Lab_6.py
```
