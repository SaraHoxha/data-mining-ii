from utils import loadTimeSeriesDataset, timeSeriesDatasetFolderPath

timeSeries, genres, ids = loadTimeSeriesDataset ()
print (len (ids))
print (len(set(ids)))
