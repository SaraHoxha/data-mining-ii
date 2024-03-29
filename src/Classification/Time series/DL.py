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
from sktime.classification.interval_based import CanonicalIntervalForest
from sktime.classification.kernel_based import RocketClassifier

from sklearn.metrics import accuracy_score

#custom files import
from getDatasetsNotJupyter import getMostUpdatedTimeSeriesInLists, getMostUpdatedParallelToTsTrackDataset, timeSeriesGeneralFolder

def loadDistancesFromFile (approximationFolder):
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

def makeCifDictValue (n_esitmators:int, targetVariable:str, score:float, metrics:dict):
    return {
        "n_esitmators":n_esitmators,
        "targetVariable":targetVariable, 
        "score": score,
        "metrics":metrics
    }

def makeRocketDictValue (rocket_transform:str, targetColumn:str, metrics:dict, score:float):
    return {
        "rocket_transform":rocket_transform,
        #"use_multivariate":use_multivariate,
        "targetVariable":targetColumn, 
        "score": score,
        "metrics":metrics
    }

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

def cif (X_train_scaled, X_test_scaled, y_train, y_test, targetColumn, approximationFolder):
    nJobs=8
    ns_estimators = [100,300,500]#TODO create learning curve based on those values and check which one to check better

    cifDict = {}

    for n_esitmators in ns_estimators:
        cifDictKey = f"cif number esitmators:{n_esitmators}"
        print ("START", cifDictKey, "at time", datetime.now().strftime("%H:%M:%S"))

        model = CanonicalIntervalForest(n_estimators=n_esitmators, random_state=42, n_jobs=nJobs)
        print ("created cif model", "at time", datetime.now().strftime("%H:%M:%S"))
        
        model.fit(X_train_scaled, y_train)
        print ("fitted model", "at time", datetime.now().strftime("%H:%M:%S"))

        score = model.score(X_test_scaled, y_test)
        metrics = getMetrics(groundTruth=y_test, predictions=model.predict(X_test_scaled))
        
        cifDict[cifDictKey] = makeCifDictValue(n_esitmators, targetColumn, score, metrics)
        print ("END", cifDictKey)
        print ()

        with open("cif " + targetColumn + " " + approximationFolder + ".json", "w") as f:
            json.dump(cifDict, f, indent=4)

def rocket (X_train_scaled, X_test_scaled, y_train, y_test, targetColumn, approximationFolder):
    nJobs = -1
    rocket_transforms = ["minirocket", "multirocket"]
    #use_multivariates = ["yes", "no"] #using default value "auto" that choses based on the data

    rocketDict = {}

    for rocket_transform in rocket_transforms:
        rocketDictKey = f"rocket transform:{rocket_transform}"#, use multivariate:{use_multivariate}"
        print ("START", rocketDictKey, "at time", datetime.now().strftime("%H:%M:%S"))

        model = RocketClassifier(rocket_transform=rocket_transform, random_state=42, n_jobs=nJobs)
        print ("created rocket model", "at time", datetime.now().strftime("%H:%M:%S"))
        
        model.fit(X_train_scaled, y_train)
        print ("fitted model", "at time", datetime.now().strftime("%H:%M:%S"))

        score = model.score(X_test_scaled, y_test)
        metrics = getMetrics(groundTruth=y_test, predictions=model.predict(X_test_scaled))
        
        rocketDict[rocketDictKey] = makeRocketDictValue(rocket_transform, targetColumn, metrics, score)
        print ("END", rocketDictKey)
        print ()

        with open("rocket " + targetColumn + " " + approximationFolder + ".json", "w") as f:
            json.dump(rocketDict, f, indent=4)
            

def main():
    parallelDf = getMostUpdatedParallelToTsTrackDataset ()

    targetColumns = [
        "genre"
        # "popularity",
        # "artists_popularity_mean",
        # "artists_followers_mean",
        # "time_signature",
        # "tempo",
        # "liveness",
        # "speechiness",
        # "acousticness",
    ]

    approximationFolders = [
        "PAA approx",
        "SAX approx"
    ]

    
    for approximationFolder in approximationFolders:  
        #get objects to perform the actions on
        _, _, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
        #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
        timeSeries = np.array(timeSeries)
        
        X = timeSeries
        
        #distances = loadDistancesFromFile ()

        for targetColumnMain in targetColumns:
            if targetColumnMain != "genre":
                newNameTargetColumn = targetColumnMain + "_category"
            else:
                newNameTargetColumn = targetColumnMain

            X_train_scaled, X_test_scaled, y_train, y_test = getScaledDf(parallelDf=parallelDf, newNameTargetColumn=newNameTargetColumn, X=X)
            
            #rocket (X_train_scaled, X_test_scaled, y_train, y_test, targetColumnMain, approximationFolder)
            cif (X_train_scaled, X_test_scaled, y_train, y_test, targetColumnMain, approximationFolder)

#TODO make the dict and the file be input with predefined parameters in the 2 methods
main()