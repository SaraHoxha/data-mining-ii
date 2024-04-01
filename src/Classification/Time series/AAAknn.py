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

from utils import getMetrics

def getRangeForK (numberOfSamplesInTheDataset:int, numberOfKs = 10) -> list[int]:
    #k should be sqrt of the number of samples in the training dataset, so maybe we can implement a range around that number
    middleK = int(math.sqrt(numberOfSamplesInTheDataset))
    lower_limit = max(3, middleK - 10)
    upper_limit = lower_limit + (numberOfKs * 2) - 1

    if lower_limit % 2 == 0:
        lower_limit += 1

    # Generate a list of odd numbers
    return list(range(lower_limit, upper_limit + 1, 2))

def makeKnnDictValue (k:int, distance:str, targetVariable:str, metrics:dict, score:float):
    return {
        "k":k, 
        "distance":distance,
        "targetVariable":targetVariable, 
        "metrics": metrics,
        "score": score,
    }

nJobs=-1
def knn (knnDict, jsonFilePath, X_train_scaled, X_test_scaled, y_train, y_test, targetColumn, distances, approximationFolder):
    for distanceStr in distances:
        kRange = getRangeForK(len(X_train_scaled), numberOfKs=5)
                    #added some low values after suggestion of the teacher (added also around 20 (n_genres))
        kRange.extend([5,7,9])
        
        for k in kRange:
            knnDictKey = f"k:{k}, distance:{distanceStr}, approximation:{approximationFolder.split(' ')[0]}"
            if knnDictKey not in knnDict:
                print ("START", knnDictKey, "at time", datetime.now().strftime("%H:%M:%S"))

                model = KNeighborsTimeSeriesClassifier(n_neighbors=k, n_jobs=nJobs, distance=distanceStr, algorithm="brute", pass_train_distances=True)
                print ("created knn model", "at time", datetime.now().strftime("%H:%M:%S"))
                
                print (distanceStr)
                print (distances[distanceStr].shape)
                print (distances[distanceStr])
                model.fit(distances[distanceStr], y_train)
                print ("fitted model", "at time", datetime.now().strftime("%H:%M:%S"))
                
                predictions = model.predict(X_test_scaled)

                #score = model.score(X_test_scaled, y_test) #score is basically the accuracy
                metrics = getMetrics(groundTruth=y_test, predictions=predictions)
                print ("calculated metrics", "at time", datetime.now().strftime("%H:%M:%S"))

                knnDict[knnDictKey] = makeKnnDictValue(k, distanceStr, targetColumn, metrics, 0)
                print ("END", knnDictKey, "at time", datetime.now().strftime("%H:%M:%S"))
                print ()

            with open(jsonFilePath, "w") as f:
                json.dump(knnDict, f, indent=4)
