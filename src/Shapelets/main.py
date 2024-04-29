import pandas as pd
import numpy as np
import os
from os import path

#the getDatasetFile has the same method but jupyter uses a different starting path so yknow, 
#the methods are slightly different on a path level
from getDatasetsNotJupyter import getMostUpdatedTimeSeriesInLists, getMostUpdatedParallelToTsTrackDataset, timeSeriesGeneralFolder

def loadTimeSeriesApproximated ():
    """
    returns a dictionary 
    {
        "PAA approx": matrix with values for PAA approximation
        "SAX approx": matrix with values for SAX approximation
    }
    """
    approximationFolders = [
        "PAA approx",
        "SAX approx"
    ]

    out = {}
    for approximationFolder in approximationFolders:
        #get objects to perform the actions on
        _, _, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
        #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
        out[approximationFolder] = np.array(timeSeries)
    
    return out

def loadTimeSeriesNotApproximated ():
    _, _, timeSeries = getMostUpdatedTimeSeriesInLists ()

    return np.array(timeSeries)

print(loadTimeSeriesApproximated ())
print(loadTimeSeriesNotApproximated ())
print(getMostUpdatedParallelToTsTrackDataset ())
#the last method returns a dataset where the ids are ordered as the time series are when gotten from the 2 methods above

#ENJOY :)