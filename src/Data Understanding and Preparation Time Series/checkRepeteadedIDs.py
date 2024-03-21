import numpy as np

from utils import loadTimeSeriesDataset, timeSeriesDatasetFolderPath

def checkTimSeriesInListEqual(tsList):
    baseTs = tsList[0][0]
    i = 1
    while i < len(tsList):
        if not np.array_equal(baseTs, tsList[i][0]):
            return False
        i += 1  # Increment i to avoid infinite loop
    return True

timeSeries, genres, ids = loadTimeSeriesDataset()
ids = list(ids)
genres = list(genres)
#timeSeries = list(timeSeries)
# print(len(ids))
# print(len(set(ids)))

idsWithMultipleGenres = {}
for i, identifier in enumerate(ids):
    if identifier not in idsWithMultipleGenres:
        idsWithMultipleGenres[identifier] = {"genres": [], "timeSeries": []}  # Corrected dictionary initialization

    idsWithMultipleGenres[identifier]["genres"].append(genres[i])
    idsWithMultipleGenres[identifier]["timeSeries"].append(timeSeries[i])

# clean the idsWithMultipleGenres where the genre list is len() less than 2
identifiersToRemove = []
for identifier, genres_info in idsWithMultipleGenres.items():  # Renamed 'genres' variable to 'genres_info' to avoid shadowing
    if len(genres_info["genres"]) < 2:
        identifiersToRemove.append(identifier)

for identifier in identifiersToRemove:
    del idsWithMultipleGenres[identifier]

for identifier, genres_info in idsWithMultipleGenres.items():
    if not checkTimSeriesInListEqual(genres_info["timeSeries"]):
        print(identifier, genres_info, False)
print ("finish")
