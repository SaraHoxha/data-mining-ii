#base imports
from os import path
import json
import numpy as np

#custom files import
from getDatasetsNotJupyter import getMostUpdatedTimeSeriesInLists, getMostUpdatedParallelToTsTrackDataset, timeSeriesGeneralFolder

"""
other imports
"""
from AAAknn import knn
from AAArocket import rocket
from AAAcif import cif

from utils import loadDistancesFromFile, getScaledDf

targetColumns = [
    # "genre",
    # "popularity",
    # "artists_popularity_mean",
    # #"artists_followers_mean", #NOT COMPILED
    # "time_signature",
    # "tempo",
    # "liveness",
    # "speechiness",
    "acousticness",
]

#preload datasets and distances
approximationFolders = [
    #"PAA approx",
    "SAX approx"
]


parallelDf = getMostUpdatedParallelToTsTrackDataset ()   

#run alghorithms for each target column 
for targetColumnMain in targetColumns:
    print (targetColumnMain)
    #run alghorithms for each approximation types 
    for approximationFolder in approximationFolders:
        print ("\t", approximationFolder)
        #get objects to perform the actions on
        _, _, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
        #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
        timeSeries = np.array(timeSeries)

        #distancesTrain = loadDistancesFromFile (approximationFolder, targetColumnMain, "fit")
        #distancesTrainTest = loadDistancesFromFile (approximationFolder, targetColumnMain, "predict")

        if targetColumnMain != "genre":
            newNameTargetColumn = targetColumnMain + "_category"
        else:
            newNameTargetColumn = targetColumnMain
        
        X_train_scaled, X_test_scaled, y_train, y_test = getScaledDf(parallelDf=parallelDf, newNameTargetColumn=newNameTargetColumn, X=timeSeries)


        knnDict = {}
        #check if the computation got cut off, read the values from file if so:
        jsonFilePathKnn = "knn " + targetColumnMain + " " + approximationFolder + ".json"
        if path.exists (jsonFilePathKnn):
            with open (jsonFilePathKnn) as f:
                knnDict = dict(json.load(f))

        # knn (
        #     knnDict,
        #     jsonFilePathKnn,
        #     X_train_scaled, 
        #     X_test_scaled, 
        #     y_train, 
        #     y_test, 
        #     targetColumnMain, 
        #     distancesTrain,
        #     distancesTrainTest, 
        #     approximationFolder
        # )

        ##################################
        #KNN (on top) takes in input the matrix of precomputed distances
        ##################################
        #ROCKET and CIF take in input the relative approximation files splitted in a stratified way 
        #(that depends on the target column)
        ##################################
        # rocketDict = {}        
        # #check if the computation got cut off, read the values from file if so:
        # jsonFilePathRocket = "rocket " + targetColumnMain + " " + approximationFolder + ".json"
        # if path.exists(jsonFilePathRocket):
        #     with open (jsonFilePathRocket) as f:
        #         rocketDict = dict(json.load(f))

        # rocket (
        #     rocketDict, 
        #     jsonFilePathRocket, 
        #     X_train_scaled, 
        #     X_test_scaled, 
        #     y_train, 
        #     y_test, 
        #     targetColumnMain, 
        #     approximationFolder
        # )   
        
        cifDict = {}        
        #check if the computation got cut off, read the values from file if so:
        jsonFilePathCif = "cif " + targetColumnMain + " " + approximationFolder + ".json"
        if path.exists(jsonFilePathCif):
            with open (jsonFilePathCif) as f:
                cifDict = dict(json.load(f))

        cif(
            cifDict,
            jsonFilePathCif,
            X_train_scaled, 
            X_test_scaled, 
            y_train, 
            y_test, 
            targetColumnMain,
            approximationFolder
        )