# remaning
# START PAA approx dtw 89      
# START PAA approx ddtw 89
# START PAA approx ddtw 93
# START PAA approx ddtw 91
# START PAA approx dtw 93
# START PAA approx dtw 91

import os
from os import path
import pickle
import pandas as pd
import json

from sklearn.metrics import silhouette_score
#from mypipo import sse #sse is already saved in the df since i saved the inertia value
#check https://www.sktime.net/en/stable/api_reference/auto_generated/sktime.clustering.k_means.TimeSeriesKMeans.html
#for more info about inertia value (it's sse kek) 

def silhouetteKMeans(): 
    distanceMatricesFolderPath = path.join(os.getcwd(), "src", "Clustering", "AAA distance matrices")
    dfsFolderPath = path.join(os.getcwd(), "src", "Clustering", "AAA dfs")
    jsonFilePath = path.join(os.getcwd(), "src", "Clustering", "silhouette.json")

    silhouetteResults = {}
    if path.exists(jsonFilePath):
        with open (jsonFilePath, "r") as f:
            silhouetteResults = dict(json.load(f))

    for file in os.listdir(distanceMatricesFolderPath):
        with open (path.join(distanceMatricesFolderPath, file), "rb") as f:
            distances = dict(pickle.load(f))
    
        approxName = path.splitext(file)[0]
        if approxName not in silhouetteResults:
            silhouetteResults[approxName] = {}

        for distance, distanceMatrix in distances.items():
            if distance not in silhouetteResults[approxName]:
                silhouetteResults[approxName][distance] = {}

            for file in os.listdir(dfsFolderPath):
                # 9860 is the number of time series (which means that the distance matrix is present)
                if distanceMatrix.shape[0] == 9860:
                    if approxName + " " + distance in file:
                        df = pd.read_csv(path.join(dfsFolderPath, file))
                        clustersVals = df["cluster"]

                        kVal = file.replace("df", "").replace(approxName, "").replace(distance, "").replace(".csv", "").strip()
                    
                        print ("FINDING SILHOUETTE SCORE FOR", file.replace("df", "").replace(".csv", "").strip())
                        if str(kVal) not in silhouetteResults[approxName][distance]:
                            print ("value counts:", clustersVals.value_counts())
                            try:
                                silhouetteResults[approxName][distance][kVal] = silhouette_score(distanceMatrix, clustersVals)
                            except:
                                silhouetteResults[approxName][distance][kVal] = -1 #when all the values are in the same cluster
                            with open (jsonFilePath, "w") as f:
                                json.dump(silhouetteResults, f, indent=4)
                        print("DONE")

distances = ["euclidean", "dtw", "ddtw"]
def sseKMeans(): 
    dfsFolderPath = path.join(os.getcwd(), "src", "Clustering", "AAA dfs")
    jsonFilePath = path.join(os.getcwd(), "src", "Clustering", "sse.json")

    sseResults = {}
    if path.exists(jsonFilePath):
        with open (jsonFilePath, "r") as f:
            sseResults = dict(json.load(f))
    
    for dfFile in os.listdir(dfsFolderPath):
        approx = " ".join(dfFile.split(" ")[1:3])
        distance = dfFile.split(" ")[3]
        kVal = dfFile.split(" ")[4].replace(".csv", "").strip()
        if approx not in sseResults:
            sseResults[approx] = {}
        if distance not in sseResults[approx]:
            sseResults[approx][distance] = {}
        if kVal not in sseResults[approx][distance]:
            sseResults[approx][distance][kVal] = float(pd.read_csv(path.join(dfsFolderPath, dfFile))["inertia"][0])

    with open (jsonFilePath, "w") as f:
        json.dump(sseResults, f, indent=4)

def silhouetteHirearchical(): 
    dfFilePath = path.join(os.getcwd(), "src", "Clustering", "TSFreshFeatureExtractor result clean.csv")
    jsonFilePath = path.join(os.getcwd(), "src", "Clustering", "silhouetteFeatureBased.json")
    clusterColumnsFilePath = path.join(os.getcwd(), "src", "Clustering", "featureBasedColumnsNames.pickle")

    silhouetteResults = {}
    if path.exists(jsonFilePath):
        with open (jsonFilePath, "r") as f:
            silhouetteResults = dict(json.load(f))

    with open (clusterColumnsFilePath, "rb") as f:
        clusterColumns = list(pickle.load(f))

    df = pd.read_csv(dfFilePath)
    dfNoClusterColumns = df.drop(columns=clusterColumns)
    
    for clusterColumn in clusterColumns:
        clusterColumnSplit = clusterColumn.split(" ")
        linkageMethod = clusterColumnSplit[0]
        criterion = clusterColumnSplit[2].replace("criterion=", "")
        threshold = int(clusterColumnSplit[1].replace("threshold", ""))

        if linkageMethod not in silhouetteResults:
            silhouetteResults[linkageMethod] = {}
        if criterion not in silhouetteResults[linkageMethod]:
            silhouetteResults[linkageMethod][criterion] = {}
        
        print (clusterColumn)
        try:
            silhouetteResults[linkageMethod][criterion][threshold] = silhouette_score(dfNoClusterColumns, df[clusterColumn], random_state=42)
        except:
            silhouetteResults[linkageMethod][criterion][threshold] = -1
        
    with open (jsonFilePath, "w") as f:
        json.dump(silhouetteResults, f, indent=4)  

silhouetteHirearchical()
# sseKMeans()
# silhouetteKMeans() 

