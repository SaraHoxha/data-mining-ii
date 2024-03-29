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

def loadDistancesFromFile ():
    pickleFilePath = path.join(os.getcwd(), "..","..", "..", "distances " + approximationFolder + ".pickle")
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

def getColumnFromParallelTabularDataset(df, target_column):
    return df[target_column].to_numpy()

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
                
                model.fit(distances[distanceStr], y_train)
                print ("fitted model", "at time", datetime.now().strftime("%H:%M:%S"))
                
                predictions = model.predict(X_test_scaled)
                score = model.score(X_test_scaled, y_test)

                metrics = getMetrics(groundTruth=y_test, predictions=predictions)
                print ("calculated metrics", "at time", datetime.now().strftime("%H:%M:%S"))

                knnDict[knnDictKey] = makeKnnDictValue(k, distanceStr, targetColumn, metrics, score)
                print ("END", knnDictKey)
                print ()

            with open(jsonFilePath, "w") as f:
                json.dump(knnDict, f, indent=4)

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

def main():
    #get objects to perform the actions on
    ids, genres, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
    #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
    timeSeries = np.array(timeSeries)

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

    approximationFolders = [
        "PAA approx",
        "SAX approx"
    ]

    X = timeSeries
    
    for approximationFolder in approximationFolders:
        distances = loadDistancesFromFile ()

        for targetColumnMain in targetColumns:
            if targetColumnMain != "genre":
                newNameTargetColumn = targetColumnMain + "_category"
            else:
                newNameTargetColumn = targetColumnMain
            
            knnDict = {}
            
            #check if the computation got cut off, read the values from file if so:
            jsonFilePath = "knn " + targetColumnMain + " " + approximationFolder + ".json"
            if path.exists (jsonFilePath):
                with open (jsonFilePath) as f:
                    knnDict = dict(json.load(f))

            X_train_scaled, X_test_scaled, y_train, y_test = getScaledDf(parallelDf=parallelDf, newNameTargetColumn=newNameTargetColumn, X=X)
            
            knn (
                knnDict,
                jsonFilePath,
                X_train_scaled, 
                X_test_scaled, 
                y_train, 
                y_test, 
                targetColumnMain, 
                distances, 
                approximationFolder,
            )


main()