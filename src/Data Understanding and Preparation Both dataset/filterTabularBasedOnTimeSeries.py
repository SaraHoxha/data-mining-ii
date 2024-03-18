"""
this file and the 
DataMining2\src\Data Understanding and Preparation Time Series\splitTimeSeriesInFoldersBasedOnGenres.py
file are stricly related, so to understand each of them you should
check both of them
"""

import os
from os import path
import pandas as pd
from collections import Counter

# tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
# tabularDatasetPath = path.join (tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesID.csv")

# timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

# outputFileName = path.join(tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDFilteredByTimeSeries.csv")


# timeSeriesIds = []
# for timeSerieFile in os.listdir(timeSeriesDatasetFolderPath):
#     timeSeriesIds.append (timeSerieFile.split("_")[0])

# trackDf = pd.read_csv (tabularDatasetPath, index_col=False)
# #filter the trackdf based on the ids in the timeSeriesIds list (the column to use in the trackDf is "id")

# filteredTrackDf = trackDf[trackDf['id'].isin(timeSeriesIds)]
# filteredTrackDf.to_csv(outputFileName, index=False)

# #DONT EVEN ASK WHY WE HAVE TO DO THIS, THE trackDf[trackDf['id'].isin(timeSeriesIds)] just fucks it up
# filteredTrackDf = pd.read_csv(outputFileName)
# filteredTrackDf.drop (columns=["Unnamed: 0"], inplace=True)
# filteredTrackDf.to_csv(outputFileName, index=False)

"""
when running the above code the tabular dataset gets created but not all the ids are in the new tabular dataset
(9862 instead of the expected 10.000)

and this is because there are 135 repeated indexes as showed by the following code
and we have no ids repetitions in the tabular dataset
(if you are intrested the repeated ids are in the following comment)
"""
"""
Repeated indexes found: ['02sas1xqIwRm7iWSoHDvKe', '05fL1P3yj5DLIE9mF7pf1z', '0a8JnrGsVJstKtEzJCnGgD', '0eei3Q3RLKtA9HkvYCQC7t', '0HuS5vFQd06cXV54I0twkV', '0IBfaCdX2yDqb9txRWR9Fn', '0KgOCzQ1XVEkGk979fQnNv', '0kykvs5YmjQlqQnfdjfvfJ', '0lOj8NkloHAEbGQtk1OlTo', '0QSx3sQoHPNUfg2vwh5tOi', '0RsOUnm1wNpbXxZ8a4abOP', '0RT86wBrufYQZSdN852Wjn', '0RZVAhyB8vhxQz6ITjiuyA', '0tnMpHtgVUrSfMOrtIhhmy', '0VEyOWSkQ0yiYJiMxzAkS8', '0WPOxxoEVoglAvhqroDpQA', '117gRrOjnRkMCgWxNtDNSv', '11X4Gw3T4hoktVruLgTnm1', '12yMBcVTUmAweo1eZPmWos', '164OhifL9Eld1xMaptReyR', '17w9YzwFHZH1BfzTDIRiw6', '19CKLFb8SrjZ3IlpalE3RU', '1ALF19nT37rRaJ9frQq35e', '1dnfJhycquK7AK5dRCsNIn', '1gWtHDe403RuyZqhvSRcv8', '1HdCiNsQKptIsDHkKEoFHV', '1kcYfi1mkfhnJYntYSi9gb', '1L4mI0W77dkLDVYCpagz2n', '1ml3WGeluftee3DiSfyIGx', '1sgn8wmK2kuJrF9ppsnH2F', '1u2kXFKLaZu0VEpwBy3oQO', '1UKkPuBWDjdNJQH4gCckPp', '1up0F8kK6mgObzqWi9Myom', '1wVUMLb3gQ2GJWHlxecq4Y', '1xqkbi0rZNNcbGv8r6kK8p', '1y7FoHfVtbZV6mONGJgU7j', '1YYhDizHx7PnDhAhko6cDS', '1ZzSy8HeLFZAeuQi577bhB', '20A2Xe76p9wxUFLbbzZjTM', '2gAEgo5pCqgEEiaV1wwy9i', '2ixsaeFioXJmMgkkbd4uj1', '2jz9uL1m8Ke92TU8qV2PKU', '2M9ro2krNb7nr7HSprkEgo', '2mQqFbBtedRwpccD2b8Y7F', '2Oe8rQW8EwvIO8DKTZNduS', '2PCSrsG1MyOYyFbJ0m9mVN', '2q2cdTPrbgWSxLFFXjjaoO', '2qI0dxrLFzm5oCgjiYc265', '31H6au3jhblhr6MMJiXnCq', '36lkJSDyMEZoWTqtRj8Q8q', '38Qvhp5yjj5uizSxVdcucY', '38zwkK6TtTjIW9tpYBfZ3D', '39hqQ6Tko2I2PkQcCAhGoB', '39lOHITmszIVH9WF4Jpbum', '39VxarnBZV8POFPXvnAD2U', '3AhXZa8sUQht0UEdBJgpGc', '3hB9lDLyAClYVZivMMl20N', '3HCzXf0lNpekSqsGBcGrCd', '3ieLey98V9mIIh3W9gBlPF', '3IW6WWv5CeCgSyNwL9UmJr', '3LP5YM7IMwmffWXPE1VBf1', '3njFQqu9rj8B06TSCDAahy', '3np71XMsjRnFTol0XTEgOZ', '3r3KRYYOFjNGD4OJB5ddam', '3RkQ3UwOyPqpIiIvGVewuU', '3Ta5OTDDDLmWcVXeQAobZ5', '3xr8COed4nPPn6XWZ0iCGr', '3XWRc74od1pT7MUkGiJmoW', '3yrSvpt2l1xhsV9Em88Pul', '3yz60wsJlg630mjAfU4qIv', '405SkgLToVyC2ZjBJMsrO8', '40riOy7x9W7GXjyGp4pjAv', '42bbDWZ8WmXTH7PkYAlGLu', '43wl08dxGA8h51kuahHLYJ', '464RPvFsPPkLd3MNdqH2ZT', '46DBOCyDDj0FFnWniwwNVW', '49MHCPzvMLXhRjDantBMVH', '4aYMKMpoKrFBgo3TTIYT2Z', '4bL2aekMQ0jdrEyBwERSmb', '4bRdtnPxQOCtszlhXHSGFX', '4I1Ot6bt683pce1DFfFeKO', '4lI1izPJwDoyDCrxgMCWtN', '4N5s8lPTsjI9EGP7K4SXzB', '4NeZ7w5jZezntwgohYqIvi', '4ofwffwvvnbSkrMSCKQDaC', '4qto2kJITIHyE086P4WtkU', '4T3SkqoVATAGpizjUyrMzE', '4TntitqQYWyRoIc7WuvESy', '4U45aEWtQhrm8A5mxPaFZ7', '4WPC9MrVbtnpxcKFDyouit', '4xyFKeBM18JfbKI5ksbCzI', '4zdQnUf0viZCBLaRLtFzCn', '51J0zLsmKb265vmylOJGMr', '54fygPF4NkI5lEK2GxsStU', '5EtMSb48HPvR3cV7CkEKvX', '5fpPd6Di3TCFDBF4Z2QxBW', '5h1L6nOR9QYXeeNW14aeus', '5Ic9qQ1QSofntnNasxAN0E', '5JbPjRk4CJCPWJPQ6SQO6K', '5oAvb7LpUBwQfBtQ6hmS4Q', '5Pd7suZX0i2HTHnhJSf5eG', '5QIi1Vv5Wyb7Nw1Dz01xS9', '5RgFlk1fcClZd0Y4SGYhqH', '5TBNZCGMR1NJtJrrg606m0', '5tJqtSvAfTJkMrV4Wst4Le', '6519tbNSnzCyN13ZldQVih', '66iX4HzM7YnmxmUZOSCG2F', '6bcIyAwnUIF34YelBWqMrS', '6bII2soeyLixg1Pwpqd3Bp', '6f5QtSk4rb8HUO5vw4sWDe', '6HSXNV0b4M4cLJ7ljgVVeh', '6IQBnoeLPehnJaE6sKMhVs', '6IVKiq8Xxhvg03MUtu5smv', '6l1VsKiMyaUWElFrM1rsuu', '6L6TuOAEZHf93tJULIjQrj', '6lJ36Dcn9YWs1tP132Zgvk', '6oMZhY0f1ReI6AJDDYfuSb', '6oNLtf8Ri1ADGCu6WSii1p', '6q7bXTv3yBedHblKRoC5uu', '6qWGRBzQMq6DXovBZMSE9d', '6R9j9XEisGCoIE8r8UtbiS', '6tUzFC7gqFurOE3DY3vaO6', '6ujYgJuuMoDJMnJ8N7iKrm', '6xsUlQIjfduRdQt88yekZ5', '6YaKD6M6fcLH5boPdcPK7G', '6yTE5lm0wJq3CcU8GeT0T9', '6Zrv18KGXIISGFDK88emXk', '7aMY3p166A7gDvbugcE2Ao', '7eTy1IzCaICfm6JYy1BV4u', '7pgIbZ3tWdXLUAlofe3r2i', '7rU6Iebxzlvqy5t857bKFq', '7sUuVZwDh9XWtgVwbitU2q', '7uhINGViZPygI2AljxO8KN', '7uzeHzJx33aqpdeKyhXBwh', '7yzbimr8WVyAtBX3Eg6UL9']
"""

# timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

# timeSeriesIds = []
# for timeSerieFile in os.listdir(timeSeriesDatasetFolderPath):
#     timeSeriesIds.append (timeSerieFile.split("_")[0])

# # Count occurrences of each index
# index_counts = Counter(timeSeriesIds)

# # Find repeated indexes
# repeated_indexes = [index for index, count in index_counts.items() if count > 1]

# # if repeated_indexes:
# #     print("Repeated indexes found:", repeated_indexes)
# #     print (len (repeated_indexes))
# # else:
# #     print("No repeated indexes found.")


# totalCount = 0
# for repeated_index in repeated_indexes:
#     totalCount += sum(1 for string in timeSeriesIds if string == repeated_index)

# print (totalCount)
# print (totalCount - len (repeated_indexes))
# totalNumberOfTimeSeries = 500*20 #time series for each genre * number of genres
# print (totalNumberOfTimeSeries - (totalCount - len (repeated_indexes))) #9864 which is the number of rows in the tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDFilteredByTimeSeries dataset

"""
as we can see from the above code the number of elements in the tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDFilteredByTimeSeries dataset
is the same of the totalNumberOfTimeSeries - the number of repeated indexes
we proceeded by filtering the timeSeries by the ids present in the new dataset (splitted in the relative genre folder)
"""

# tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
# lastTrackDfFilePath = path.join(tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDFilteredByTimeSeries.csv")

# lastTrackDf = pd.read_csv (lastTrackDfFilePath)
# ids = lastTrackDf["id"]
# genres = lastTrackDf["genre"]

# timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

# nonExist = []
# for identifier, genre in zip(ids, genres):
#     timeSeriePath = path.join (timeSeriesDatasetFolderPath, identifier + "_" + genre + ".npy")
#     if not path.exists (timeSeriePath):
#         nonExist.append (timeSeriePath)
# print (len (nonExist))

"""
there are 2044 non existant paths, which mean that there is an issue with the tabular dataset we actually have and the genres assigned to each of the tracks
"""

# tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
# lastTrackDfFilePath = path.join(tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesID.csv")

# lastTrackDf = pd.read_csv (lastTrackDfFilePath)

# timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

# ids = []
# genres = []
# for file in os.listdir (timeSeriesDatasetFolderPath):
#     ids.append(file.split("_")[0])
#     genres.append(file.split("_")[1].replace(".npy", ""))

# for identifier, genre in zip(ids, genres):
#     lastTrackDf.loc[lastTrackDf['id'] == identifier, 'genre'] = genre

# lastTrackDf.to_csv (path.join(tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFix.csv"))

"""
the following code is to check if the columns have been modified correctly
and in fact 4600 rows have changed 
"""

# tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
# previousTrackDf = pd.read_csv(path.join(tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesID.csv"))
# lastTrackDf = pd.read_csv(path.join(tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFix.csv"))

# unique_rows_df1 = list(previousTrackDf['genre'])
# unique_rows_df2 = list(lastTrackDf['genre'])

# count = sum(x != y for x, y in zip(unique_rows_df1, unique_rows_df2))
# print (count)#4600

"""
so now we filter the dataset by the time series to have a tabular dataset which has the same songs as the time series
"""

# tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
# tabularDatasetPath = path.join (tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFix.csv")

# timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

# outputFileName = path.join(tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeries.csv")

# timeSeriesIds = []
# for timeSerieFile in os.listdir(timeSeriesDatasetFolderPath):
#     timeSeriesIds.append (timeSerieFile.split("_")[0])

# trackDf = pd.read_csv (tabularDatasetPath, index_col=False)
# #filter the trackdf based on the ids in the timeSeriesIds list (the column to use in the trackDf is "id")

# filteredTrackDf = trackDf[trackDf['id'].isin(timeSeriesIds)]
# filteredTrackDf.to_csv(outputFileName, index=False)

# #DONT EVEN ASK WHY WE HAVE TO DO THIS, THE trackDf[trackDf['id'].isin(timeSeriesIds)] just fucks it up
# filteredTrackDf = pd.read_csv(outputFileName)
# filteredTrackDf.drop (columns=["Unnamed: 0"], inplace=True)
# filteredTrackDf.drop (columns=["Unnamed: 0.1"], inplace=True)
# filteredTrackDf.to_csv(outputFileName, index=False)

"""
Check for the track dataset beeing filtered in the right way, with the right amount of rows based on the timeSeries again
"""

# timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

# timeSeriesIds = []
# for timeSerieFile in os.listdir(timeSeriesDatasetFolderPath):
#     timeSeriesIds.append (timeSerieFile.split("_")[0])

# # Count occurrences of each index
# index_counts = Counter(timeSeriesIds)

# # Find repeated indexes
# repeated_indexes = [index for index, count in index_counts.items() if count > 1]

# # if repeated_indexes:
# #     print("Repeated indexes found:", repeated_indexes)
# #     print (len (repeated_indexes))
# # else:
# #     print("No repeated indexes found.")


# totalCount = 0
# for repeated_index in repeated_indexes:
#     totalCount += sum(1 for string in timeSeriesIds if string == repeated_index)

# print (totalCount)
# print (totalCount - len (repeated_indexes))
# totalNumberOfTimeSeries = 500*20 #time series for each genre * number of genres
# print (totalNumberOfTimeSeries - (totalCount - len (repeated_indexes))) #9864 which is the number of rows in the tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeries dataset


"""
The previous step is in the 
DataMining2\src\Data Understanding and Preparation Time Series\splitTimeSeriesInFoldersBasedOnGenres.py
file since we splitted the files for the time series again based on the new
tabular dataset that we created
refer to the method splitTimeSeriesInFoldersBasedOnGenresAndTrackDataset
"""


"""
The following code is to check if there is a mismatch between the
tabular dataset just created and the time series file, based on the files
that are present in the folder
"""
# tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
# tabularDatasetPath = path.join (tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeries.csv")
# tabularDataset = pd.read_csv(tabularDatasetPath)

# timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

# timeSeriesIds = []
# timeSeriesGenres = []
# for timeSerieFile in os.listdir(timeSeriesDatasetFolderPath):
#     timeSeriesIds.append (timeSerieFile.split("_")[0])
#     timeSeriesGenres.append (timeSerieFile.split("_")[1].replace(".npy", ""))

# tabularIds = list(tabularDataset["id"])
# tabularGenres = list(tabularDataset["genre"])

# tabularDict = dict(zip(tabularIds, tabularGenres))
# timeSeriesDict = dict(zip(timeSeriesIds, timeSeriesGenres))

# misMatch = []
# for identifierT, genreT in tabularDict.items():
#     genreS = timeSeriesDict[identifierT]
#     if genreT != genreS:
#         misMatch.append (identifierT)

# print (len (misMatch))#0