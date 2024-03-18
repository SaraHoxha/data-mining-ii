"""
this file and the 
DataMining2\src\Data Understanding and Preparation Both dataset\filterTabularBasedOnTimeSeries.py
file are stricly related, so to understand each of them you should
check both of them
"""

import numpy as np
import pandas as pd
from os import path
import os
from tqdm import tqdm

from utils import loadTimeSeriesDataset, timeSeriesDatasetFolderPath

timeSeries, genres, ids = loadTimeSeriesDataset ()
tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
tabularDatasetPath = path.join (tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeries.csv")

"""
print (type(timeSeries))#numpy.ndarray
print ((np.unique(genres)))#20 unique genres
#there are 500 songs for each genre for a total of 10.000 timeseries
"""
def splitTimeSeriesInFoldersBasedOnGenres(folderPath=path.join(os.getcwd(), "dataset", "time_series_modified", "genreSplit")):
    genreIndexes_dict = {}
    # Iterate over the list and populate the dictionary
    for index, value in enumerate(tqdm(genres, desc="Indexing genres")):
        if value not in genreIndexes_dict:
            genreIndexes_dict[value] = [index]  # If value is encountered for the first time, initialize list with index
        else:
            genreIndexes_dict[value].append(index)  # If value already exists in dictionary, append index to the list

    for genre, indexes in tqdm(genreIndexes_dict.items(), desc="Splitting time series by genre"):
        genreFolderPath = path.join(folderPath, genre)
        if not path.exists(genreFolderPath):
            os.makedirs(genreFolderPath)

        genreFilteredTimeSeries = [timeSeries[i] for i in indexes]
        genreFilteredIds = [ids[i] for i in indexes]

        for identifier, timeSerie in tqdm(zip(genreFilteredIds, genreFilteredTimeSeries), desc=f"Saving {genre} genre", total=len(genreFilteredIds)):
            np.save(path.join(genreFolderPath, identifier), timeSerie)

# Defining a function to split time series into folders based on genres and track dataset
def splitTimeSeriesInFoldersBasedOnGenresAndTrackDataset(
        tabularDataset=pd.read_csv(tabularDatasetPath),  # Reading tabular dataset from CSV file
        timeSeriesFolderPath=path.join(os.getcwd(), "dataset", "time_series_modified", "genreSplitBasedOnTabular")  # Defining folder path to save modified time series data
    ):
    oldCode = """# Creating a dictionary mapping tabular IDs to their index
    tabularIdsIndexDict = {id_val: index for index, id_val in enumerate(tabularDataset['id'])}

    # Creating a dictionary mapping time series IDs to their corresponding genres
    tsIdsGenresDict = dict(
        zip(
            list(ids),  # Time series IDs
            list(genres)  # Time series genres
        )
    )

    newTsDataset = {}  # Dict to store new time series dataset

    # Iterating over time series IDs and genres
    for tsId, tsGenre in tsIdsGenresDict.items():
        if tsId in tabularIdsIndexDict:
            tabularRow = tabularDataset.iloc[tabularIdsIndexDict[tsId]]  # Getting tabular row for the current time series ID

            # Checking if the genre in tabular dataset matches the genre in time series data
            if tabularRow["genre"] == tsGenre:
                # Finding indexes where IDs and genres match
                idsIndexes = np.where(ids == tsId)[0].tolist() 
                genresIndexes = np.where(genres == tsGenre)[0].tolist()

                # Finding common indexes between IDs and genres
                commonIndex = list(set(idsIndexes) & set(genresIndexes))

                if len(commonIndex) != 1:
                    raise ValueError("Double index, wtf???")

                # Appending corresponding time series data to newTsDataset
                newTsDataset[tsId] = {
                    "genre": tsGenre,
                    "timeSerie": timeSeries[commonIndex]
                }

    for identifier, genreAndTs in newTsDataset.items():
        folderPath = path.join (timeSeriesFolderPath, genreAndTs["genre"])
        if not path.exists(folderPath):
            os.makedirs(folderPath)
        
        filePath = path.join (folderPath, identifier + "_" + genreAndTs["genre"] + ".npy")
        np.save (filePath, genreAndTs["timeSerie"])"""
    
    idToGenreTsDict = {identifier: {'genre': genre, 'time_serie': ts} for identifier, genre, ts in zip(ids, genres, timeSeries)}
    
    #check for all the files existing
    # for identifier, genre in tabularIdsGenres.items():
        # filePath = path.join (timeSeriesDatasetFolderPath, identifier + "_" + genre + ".npy")
        # if not path.exists(filePath):
        #     print (filePath)
    for tabularId, tabularGenre in zip(list(tabularDataset["id"]), list(tabularDataset["genre"])):
        subFolderPath = path.join (timeSeriesFolderPath, tabularGenre)
        if not path.exists(subFolderPath):
            os.makedirs(subFolderPath)
        
        filePath = path.join (subFolderPath, tabularId + "_" + tabularGenre + ".npy")

        idToGenreDictElem = idToGenreTsDict[tabularId]
        if idToGenreDictElem["genre"] == tabularGenre:
            np.save (filePath, idToGenreDictElem["time_serie"])

"""
With this method we check if there is any folder with less than 500 files in it

"""
def genreWithLessSongs ():
    timeSeriesFolder = path.join (os.getcwd(), "dataset", "time_series_modified", "genreSplitBasedOnTabular")
    genreCounts = {}
    for folder in os.listdir (timeSeriesFolder):
        folderPath = path.join (timeSeriesFolder, folder)
        genreCounts[folder] = (len(os.listdir(folderPath)))

    for genre, count in genreCounts.items():
        print (genre, count)

genreWithLessSongs ()