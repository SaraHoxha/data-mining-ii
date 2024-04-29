#base imports
import os
from os import path
import pickle
import math
import random
import json
import time
import pickle
import numpy as np
import builtins 
from datetime import datetime

#models and scalers imports
from sktime.datasets import load_UCR_UEA_dataset
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sktime.transformations.compose import FitInTransform
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sktime.transformations.panel.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

#classifier imports
from sklearn.metrics import classification_report

from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier #replaced by the follwoing 3

from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from sklearn.metrics import accuracy_score

#custom files import
from getDatasetsNotJupyter import getMostUpdatedTimeSeriesInLists, getMostUpdatedParallelToTsTrackDataset, timeSeriesGeneralFolder

def loadDistancesFromFile (approximationFolder, targetColumn, purpose):
    if purpose == "fit": 
        filesFolder = "Xtrain Distance" 
    else: 
        filesFolder = "Xtrain Xtest Distance"

    pickleFilePath = path.join(os.getcwd(), 
                               "src", "Classification", "Time series", "AAA results", "knn", filesFolder,
                                "distances " + filesFolder.replace(" Distance", "") + " " + approximationFolder + " " + targetColumn + ".pickle")
    print (pickleFilePath)
    if path.exists (pickleFilePath):
        with builtins.open (pickleFilePath, "rb") as f:
            return pickle.load(f)
    print ("Could not find pickle file when loading distances from file")
    return {
        'euclidean':np.array([]),
        'dtw': np.array([]),
        'ddtw': np.array([])
    }


def preProcessingTargetColumn (targetColumn):
    return LabelEncoder().fit_transform(targetColumn)


def getColumnFromParallelTabularDataset(df, target_column):
    return df[target_column].to_numpy()

def getScaledDf (parallelDf, newNameTargetColumn, X):
    y = preProcessingTargetColumn(
        getColumnFromParallelTabularDataset(
                df=parallelDf,
                target_column=newNameTargetColumn
            )
        )

    #train test split MIND THAT THE stratify PARAMETER HAS TO HAVE THE TARGET COLUMN SO THAT THE SPLIT IS DONE MINDING THAT COLUMN
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = TabularToSeriesAdaptor(StandardScaler(), fit_in_transform=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test



def getMetrics (predictions, groundTruth):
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
        "f1Score": f1,
    }