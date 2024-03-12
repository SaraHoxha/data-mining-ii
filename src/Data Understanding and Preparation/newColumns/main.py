import pandas as pd
import os
from os import path
from tqdm import tqdm

tabular_dataset_folder_path = path.join(os.getcwd(), "dataset", "tabular")
artists_df = pd.read_csv(path.join(tabular_dataset_folder_path, "artistV2WithFixedGenresColumn.csv"))
tracks_df = pd.read_csv(path.join(tabular_dataset_folder_path, "tracks.csv"))

def turnArtistDfInDictWithRelevantInfo(df):
    result_dict = {}
    for index, row in df.iterrows():
        name = row['name']
        popularity = row['popularity']
        followers = row['followers']
        genres = row['genres']

        # Create a dictionary for each row
        row_dict = {'popularity': popularity, 'followers': followers, 'genres': genres}

        # Add the row dictionary to the result dictionary with the name as the key
        result_dict[name] = row_dict

    return result_dict

artistRelevantInfosDict = turnArtistDfInDictWithRelevantInfo(artists_df)
notFoundArtists = []

def updateRow(row):
    artists = row["artists"].split(";")

    # 'popularity': popularity, 'followers': followers, 'genres': genres
    artistsPopularities = []
    artistsFollowers = []
    artistsGenres = []
    for artist in artists:
        try:
            artistDict = artistRelevantInfosDict[artist]
            artistsPopularities.append(artistDict['popularity'])
            artistsFollowers.append(artistDict['followers'])
            artistsGenres.append(artistDict["genres"].split(";") if not pd.isna(artistDict["genres"]) else [])
        except KeyError:
            notFoundArtists.append(artist)

    if len(artistsPopularities) != 0:
        row["artists_popularity_mean"] = sum(artistsPopularities) / len(artistsPopularities)
        row["artists_followers_mean"] = sum(artistsFollowers) / len(artistsFollowers)
        row["artists_common_genres"] = ";".join(
            list(set.intersection(*(set(lst) for lst in artistsGenres))))  # find common values in the genres

    return row

# Add new columns with default values
tracks_df["artists_popularity_mean"] = 0
tracks_df["artists_followers_mean"] = 0
tracks_df["artists_common_genres"] = ""

for index, row in tqdm(tracks_df.iterrows(), total=len(tracks_df), desc="Updating rows"):
    newRow = updateRow(row)
    tracks_df.loc[index] = newRow

# Save the updated DataFrame outside of the loop
tracks_df.to_csv(path.join(tabular_dataset_folder_path, "tracksWithArtistMeanValues.csv"), index=False)

print("Artists not in the artists dataset")
for artist in set(notFoundArtists):
    print(artist)
