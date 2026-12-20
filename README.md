# Data Mining II Project

Group project on a Spotify dataset of tracks, artists and audio time series, covering time-series approximation, classification, clustering and motif discovery, outlier detection, imbalanced learning, advanced classification and regression, and explainability, written in Python.

## Overview

- **Course:** Data Mining II, MSc in Data Science and Business Informatics, University of Pisa, A.Y. 2023/24.
- **Goal:** extend the Data Mining I analysis of the Spotify data with time-series methods and advanced classification, regression and explainability techniques.
- **Approach:** Jupyter notebooks and Python scripts, one folder per task. The tabular tracks dataset is merged with an artists dataset, and the 10,000 audio time series are approximated with PAA and SAX before classification and clustering. Generated plots, metrics, models and intermediate datasets are committed next to the code that produces them.
- **Status:** Completed (A.Y. 2023/24), not maintained.

## Report

The project report covers:

- **Data (pp. 3-7, 18):** a Spotify tracks dataset (34 attributes) merged with an artists dataset, which adds `artists_popularity_mean`, `artists_followers_mean` and a derived `BPM`; the tabular data has close to 90,000 observations. 10,000 audio time series of length 1280; two with odd lengths and duplicate IDs were removed, leaving 9,860 series across 20 genres.
- **Approximation (p. 7):** PAA with 256 segments, and SAX with 256 segments and alphabet size 5.
- **Time-series classification (pp. 7-13):** 80/20 split with StandardScaler. Targets are `genre` and 7 continuous variables discretized into 5 bins. KNN with Euclidean, DTW and DDTW distances and 16 values of k (768 models), MiniRocket/MultiRocket, and Canonical Interval Forest (25-300 estimators). Motifs and discords with window 10, and 7 shapelets with tslearn's LearningShapelets.
- **Time-series clustering (pp. 14-16):** k-means (k = 3, 9, 20, 89, 91, 93), hierarchical clustering on tsfresh features (783 features, reduced to 100 by variance), and MDS, IsoMap and t-SNE on DTW distance matrices.
- **Sequential patterns (pp. 16-17):** GSP with minimum support 0.85, maximum gap 2 and minimum gap 1. The code for this step is not in the repository.
- **Outliers (pp. 17-18):** an ensemble of 9 detectors (Elliptic Envelope, KNN, LOF, DBSCAN, CBLOF, ABOD, Feature Bagging, LODA, Isolation Forest).
- **Imbalanced learning (pp. 18-20):** target `key` (12 classes). Undersampling with RUS, CNN, Tomek links, ENN and Cluster Centroids; oversampling with ROS and SMOTE; a decision tree trained on each result.
- **Advanced classification (pp. 20-25):** target `key`. Logistic regression, linear and RBF SVM, neural networks (Bayesian and hyperband tuning), random forest, bagging, AdaBoost and gradient boosting.
- **Advanced regression (pp. 25-27):** Random Forest and Gradient Boosting regressors predicting `artists_followers_mean`.
- **Explainability (pp. 27-29):** LIME, LORE and SHAP on the logistic regression model, for test instance 112.
- **Conclusions:** time-series classifiers often reached acceptable accuracy and precision, but recall stayed low. Clustering and dimensionality reduction gave unsatisfactory results. Predictions of `key` stayed only modestly above chance, the neural networks overfit within a few epochs, and the regression R² was low.

## Tech Stack

Python, pandas, NumPy, SciPy, scikit-learn, sktime, tslearn, matrixprofile, PyOD, imbalanced-learn, TensorFlow, Keras, Keras Tuner, LIME, SHAP, Matplotlib, seaborn, Jupyter Notebook.

## Project Structure

Most notebooks find the data through a `getDatasets.py` in their folder, which builds the path to `dataset/` relative to the current working directory, so they are run from their own folder.

```
dataset/
  tabular/                          tracks.csv, artists.csv and the CSV produced by each preparation step
  time_series/                      .npy series: original, split by genre, filtered to the tabular IDs, PAA and SAX approximations
src/
  Data Understanding and Preparation/   merging, duplicates, semantic inconsistencies, new columns, time-series checks and genre split
  Time series approximation/        PAA and SAX
  Classification/
    Time series/                    KNN (AAAknn.py), Rocket (AAArocket.py), Canonical Interval Forest (AAAcif.py), results
    Tabular/                        logistic regression, gradient boosting, feature selection
  Shapelets/                        shapelet extraction
  Clustering/                       k-means and tsfresh feature-based clustering, cluster centers, silhouette and SSE results
  Outliers_anomalies/               outlier detection at 1%, 10% and 20% contamination, trimming, plots
  Imbalanced learning/              undersampling, oversampling and comparison of results
  SVM/                              linear and non-linear SVM
  NN/                               Keras Tuner searches (random, Bayesian, hyperband), final models, plots
  Ensemble/                         random forest, bagging, boosting
  Advanced Regression/              Random Forest and Gradient Boosting regressors
  Explainability/                   LIME and SHAP explanations
MotifsShapelets/timeseries/         DTW variants on PAA and SAX, motifs and discords, shapelets, MDS/IsoMap/t-SNE, report plots
dm2_project_guidelines_23_24.pdf    project guidelines
```

## Results

From the report, on the test set unless noted. The random baseline for `key` (12 classes) is 0.0833.

| Task | Result |
|---|---|
| KNN, `genre` | about 18-29.1% accuracy |
| KNN, `speechiness` / `time_signature` / `acousticness` (PAA, DTW) | about 94% / 85.9% / 63.8% accuracy |
| Rocket, `genre` | about 40% accuracy with PAA, 20% with SAX |
| Canonical Interval Forest, `genre` | PAA about 20% better than SAX |
| k-means, best silhouette | 0.42 (PAA, DTW, k = 3); 0.41 (PAA, Euclidean, k = 3) |
| Outlier ensemble | 0 / 163 / 715 outliers at 1% / 10% / 20% contamination; the 715 (about 1%) were removed |
| Imbalanced learning, decision trees | accuracy 0.14, F1 0.067; RandomUnderSampler (2,189 per class) chosen |
| Logistic regression, `key` | accuracy 0.1252, F1 0.1129 |
| SVM, `key` | 12.8% accuracy (linear), 16% (RBF) |
| Neural network, `key` | best accuracy 0.1320 |
| Random forest / bagging / AdaBoost, `key` | accuracy 0.20 / 0.22 / 0.22, F1 0.19 / 0.22 / 0.22 |
| Gradient boosting, `key` | accuracy 0.1807, F1 0.1872 |
| Regression, `artists_followers_mean` | R² 0.322 (Random Forest, MAE 2,132,661) vs 0.283 (Gradient Boosting) |
| Explainability | `n_beats` was the most influential feature, `loudness` also mattered, `valence` had a negative effect |

## Authors

- Sara Hoxha
- Rafael Ignacio Urbina Hincapié
- Alessandro Carella

## License

[Apache License 2.0](LICENSE)
