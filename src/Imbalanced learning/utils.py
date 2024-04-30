#basic imports
import pandas as pd
import os
from os import path
import pickle
import json
import numpy as np
from tqdm import tqdm
import math

#teacher notebook imports

import seaborn as sns
import matplotlib.pyplot as plt

#other imports
#data partitioning
from sklearn.model_selection import train_test_split, cross_val_score

#classification
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_curve, auc, roc_auc_score
from scikitplot.metrics import plot_roc
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from collections import Counter
from collections import defaultdict
from sklearn.decomposition import PCA


featureForClassification = [
        'duration_ms', 'popularity', 
       'danceability', 'energy', 'key', 'loudness',
       'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness',
       'valence', 'tempo', 'features_duration_ms', 'time_signature',
       'start_of_fade_out', 'tempo_confidence', 'time_signature_confidence',
       'key_confidence', 'mode_confidence', 'n_beats', 'n_bars',
       'artists_popularity_mean', 'artists_followers_mean']

def getFeatureForClassification (df:pd.DataFrame):
    actualColumns = list(df.columns)
    
    out = []
    for column in featureForClassification:
        if column in actualColumns:
            out.append(column)
    return out

def getRangeForK (numberOfSamplesInTheDataset:int, numberOfKs = 10) -> list[int]:
    #k should be sqrt of the number of samples in the training dataset, so maybe we can implement a range around that number
    middleK = int(math.sqrt(numberOfSamplesInTheDataset))
    lower_limit = max(3, middleK - 10)
    upper_limit = lower_limit + (numberOfKs * 2) - 1

    if lower_limit % 2 == 0:
        lower_limit += 1

    # Generate a list of odd numbers
    return list(range(lower_limit, upper_limit + 1, 2))

def knnMetrics (predictions, groundTruth):
    # Accuracy
    accuracy = accuracy_score(groundTruth, predictions)

    # Precision
    precision = precision_score(groundTruth, predictions, average='weighted', zero_division=0)

    # Recall
    recall = recall_score(groundTruth, predictions, average='macro', zero_division=0)

    # F1 Score
    f1 = f1_score(groundTruth, predictions, average='weighted')
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1Score": f1
    }

def plot_pca(X_pca, y_train):
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_train, cmap=plt.cm.prism, edgecolor='k', alpha=0.7)
    plt.show()

def makeAndSaveToFileKnnResults(kRange, X_train, y_train, X_test, y_test, fileName):
    clfs = []
    results = {}
    for k in kRange:
        clf = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        clf.fit(X_train, y_train)
        clfs.append(clf)
        
        y_pred0 = clf.predict(X_test)

        results[k] = knnMetrics(y_pred0, y_test)
    
    with open (fileName + ".json", "w") as f:
        json.dump(results, f, indent=4)
    
    return clfs, results