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

from utils import getMetrics

def makeRocketDictValue (rocket_transform:str, targetColumn:str, metrics:dict, score:float):
    return {
        "rocket_transform":rocket_transform,
        #"use_multivariate":use_multivariate,
        "targetVariable":targetColumn, 
        "score": score,
        "metrics":metrics,
    }

nJobs = -1
def rocket (rocketDict, jsonFilePath, X_train_scaled, X_test_scaled, y_train, y_test, targetColumn, approximationFolder):
    rocket_transforms = ["minirocket", "multirocket"]
    #use_multivariates = ["yes", "no"] #using default value "auto" that choses based on the data

    for rocket_transform in rocket_transforms:
        rocketDictKey = f"rocket transform:{rocket_transform}"#, use multivariate:{use_multivariate}"
        if rocketDictKey not in rocketDict:
            print ("START", rocketDictKey, targetColumn, "at time", datetime.now().strftime("%H:%M:%S"))

            model = RocketClassifier(rocket_transform=rocket_transform, random_state=42, n_jobs=nJobs)
            print ("created rocket model", "at time", datetime.now().strftime("%H:%M:%S"))
            
            model.fit(X_train_scaled, y_train)
            print ("fitted model", "at time", datetime.now().strftime("%H:%M:%S"))

            #score = model.score(X_test_scaled, y_test) #score is basically the accuracy
            metrics = getMetrics(groundTruth=y_test, predictions=model.predict(X_test_scaled))
            
            rocketDict[rocketDictKey] = makeRocketDictValue(rocket_transform, targetColumn, metrics, 0)
            print ("END", rocketDictKey, "at time", datetime.now().strftime("%H:%M:%S"))
            print ()

            with open(jsonFilePath, "w") as f:
                json.dump(rocketDict, f, indent=4)