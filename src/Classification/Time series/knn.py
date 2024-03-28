#base imports
import os
from os import path
import pickle
import math
import random
import json
import time
import pickle

#models and scalers imports
from sktime.datasets import load_UCR_UEA_dataset
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sktime.transformations.compose import FitInTransform
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sktime.transformations.panel.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

#classifier imports
from sklearn.metrics import classification_report

from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier #replaced by the follwoing 3
from sklearn.neighbors import KNeighborsClassifier
from sktime.distances import distance

from sklearn.metrics import accuracy_score

#custom files import
from getDatasetsNotJupyter import getMostUpdatedTimeSeriesInLists, getMostUpdatedParallelToTsTrackDataset, timeSeriesGeneralFolder

def getRangeForK (numberOfSamplesInTheDataset:int, numberOfKs = 10) -> list[int]:
    #k should be sqrt of the number of samples in the training dataset, so maybe we can implement a range around that number
    middleK = int(math.sqrt(numberOfSamplesInTheDataset))
    lower_limit = max(3, middleK - 10)
    upper_limit = lower_limit + (numberOfKs * 2) - 1

    if lower_limit % 2 == 0:
        lower_limit += 1

    # Generate a list of odd numbers
    return list(range(lower_limit, upper_limit + 1, 2))

def preProcessingTargetColumn (targetColumn):
    return LabelEncoder().fit_transform(targetColumn)

def makeKnnDictValue (k:int, model, distance:str, targetVariable:str, metrics:dict, predictions:np.ndarray, y_test:pd.Series):
    return {
        "k":k, 
        #"model": model, 
        "metrics": metrics,
        "targetVariable":targetVariable,
        #"predictions":predictions,#saving those for 
        #"groundTruth":y_test,#roc curve comupation
        "distance":distance
    }

def getColumnFromParallelTabularDataset(parallelDf, target_column):
    return parallelDf[target_column].to_numpy()

def getDatasetsScaled (approximationFolder, targetColumn):
    #get objects to perform the actions on
    ids, genres, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
    #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
    timeSeries = np.array(timeSeries)

    parallelDf = getMostUpdatedParallelToTsTrackDataset ()

    X = timeSeries
    y = preProcessingTargetColumn(
        getColumnFromParallelTabularDataset(
                parallelDf=parallelDf,
                target_column=targetColumn
            )
        )

    #train test split MIND THAT THE stratify PARAMETER HAS TO HAVE THE TARGET COLUMN SO THAT THE SPLIT IS DONE MINDING THAT COLUMN
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = TabularToSeriesAdaptor(StandardScaler(), fit_in_transform=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X, X_train_scaled, y_train, X_test_scaled, y_test

def loadDistancesFromFile (approximationFolder):
    if path.exists ("distances " + approximationFolder + ".pickle"):
        with open ("distances " + approximationFolder + ".pickle", "rb") as f:
            return pickle.load(f)
    return None

nJobs = -1
def knn (approximationFolder, targetColumn):
    X, X_train_scaled, y_train, X_test_scaled, y_test = getDatasetsScaled (approximationFolder, targetColumn)

    knnDict = {}
    for distance in distances:
                                    #added some low values after suggestion of the teacher (added also around 20 (n_genres))
        for k in getRangeForK(len(X)).extend[3,5,7,17,19,20,21,23]:
            model = KNeighborsTimeSeriesClassifier(n_neighbors=k, distance=distance, n_jobs=nJobs)
            model.pairwise_distance ()
            model.fit(distances[distance], y_train)
            
            predictions = model.predict(X_test_scaled)

            metrics = classification_report(y_test, predictions, output_dict=True)
            metrics["accuracy"] = accuracy_score (y_test, predictions)
            
            knnDictKey = f"k:{k}, distance:{distance}, approximation:{approximationFolder.split(' ')[0]}"
            knnDict[knnDictKey] = makeKnnDictValue(k, model, distance, targetColumn, metrics, predictions, y_test)
            
            print (knnDictKey)

            with open("knn " + targetColumn + " " + approximationFolder + ".json", "w") as f:
                json.dump(knnDict, f, indent=4)


# distances = loadDistancesFromFile ()
# if not distances:
#     distances = {
#         'euclidean':None,
#         'dtw':None,
#         'wdtw':None
#     }

# nJobs = -1

def main():
    targetColumns = [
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

    for approximationFolder in approximationFolders:
        for targetColumnMain in targetColumns:
            newNameTargetColumn = targetColumnMain + "_category"

            knn (approximationFolder=approximationFolder, targetColumn=newNameTargetColumn)


#main()