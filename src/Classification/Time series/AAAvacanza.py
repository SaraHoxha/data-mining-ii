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

"""
other imports
"""
from AAAknn import knn, loadDistancesFromFile
from AAArocket import rocket

from utils import loadDistancesFromFile, getScaledDf

parallelDf = getMostUpdatedParallelToTsTrackDataset ()

targetColumns = [
    "genre",
    "popularity",
    "artists_popularity_mean",
    "artists_followers_mean",
    "time_signature",
    "tempo",
    "liveness",
    "speechiness",
    "acousticness",
]



#preload datasets and distances
approximationFolders = [
    "PAA approx",
    "SAX approx"
]
Xs = []
approximatedDistances = []
for approximationFolder in approximationFolders:
    #get objects to perform the actions on
    _, _, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
    #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
    timeSeries = np.array(timeSeries)
    
    X = timeSeries
    Xs.append(X)

    distances = loadDistancesFromFile (approximationFolder)
    approximatedDistances.append(distances)

#run alghorithms for each target column 
for targetColumnMain in targetColumns:
    #on both approximations for each column
    for X, distances, approximationFolder in zip(Xs, approximatedDistances, approximationFolders):
        if targetColumnMain != "genre":
            newNameTargetColumn = targetColumnMain + "_category"
        else:
            newNameTargetColumn = targetColumnMain
        
        knnDict = {}
        rocketDict = {}

        #check if the computation got cut off, read the values from file if so:
        jsonFilePath = "knn " + targetColumnMain + " " + approximationFolder + ".json"
        if path.exists (jsonFilePath):
            with open (jsonFilePath) as f:
                knnDict = dict(json.load(f))

        #check if the computation got cut off, read the values from file if so:
        jsonFilePath = "rocket " + targetColumnMain + " " + approximationFolder + ".json"
        if path.exists(jsonFilePath):
            with open (jsonFilePath) as f:
                rocketDict = dict(json.load(f))

        X_train_scaled, X_test_scaled, y_train, y_test = getScaledDf(parallelDf=parallelDf, newNameTargetColumn=newNameTargetColumn, X=X)
        
        knn (
            knnDict, jsonFilePath, X_train_scaled, X_test_scaled, y_train, y_test, targetColumnMain, distances, approximationFolder,
        )
        rocket (
            rocketDict, jsonFilePath, X_train_scaled, X_test_scaled, y_train, y_test, targetColumnMain, approximationFolder
        )
        
        
