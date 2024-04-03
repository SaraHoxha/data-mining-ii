#base imports
import math
import json
import numpy as np
from datetime import datetime

from sklearn.neighbors import KNeighborsClassifier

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

                model = KNeighborsClassifier(
                    n_neighbors=k, 
                    n_jobs=nJobs,
                    metric="precomputed"
                )
                print ("created knn model", "at time", datetime.now().strftime("%H:%M:%S"))
                
                print (distances[distanceStr].shape)
                print (y_train.shape)
                print (X_test_scaled.shape)
                print (np.any(X_test_scaled < 0))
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
