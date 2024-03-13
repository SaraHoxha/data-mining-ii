import pandas as pd
from os import path
import os

tabular_dataset_folder_path = path.join(os.getcwd(), "dataset", "tabular")
#artists_df = pd.read_csv(path.join(tabular_dataset_folder_path, "artists.csv"))
#tracks_df = pd.read_csv(path.join(tabular_dataset_folder_path, "tracks.csv"))

mostUpdatedTrackDf = pd.read_csv (path.join(tabular_dataset_folder_path, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesID.csv"))
mostUpdatedArtistsDf = pd.read_csv (path.join(tabular_dataset_folder_path,"artistV2WithFixedGenresColumn.csv"))
#TODO update the path when changing the new df
def getMostUpdatedTracksDf ():
    return mostUpdatedTrackDf 

def getMostUpdatedArtistsDf ():
    return mostUpdatedArtistsDf

def getOutputDataUnderstandingOutDir (extraPath = ""):
    outputFolderPath = path.join(os.getcwd(), "src", "Data Understanding and Preparation", "dataUnderstadingRecycledDM1", "outputFolder")
    
    if extraPath != "":
        outputFolderPath = path.join (outputFolderPath, extraPath)
    
    if not path.exists(outputFolderPath):
        os.makedirs(outputFolderPath)

    return outputFolderPath

categoricalFeatures = [
    'id', 
    'name', 
    'disc_number', 
    'explicit', 
    'track_number', 
    'artists', 
    'album_type', 
    'album_name', 
    'album_release_date', 
    'album_release_date_precision', 
    'album_total_tracks', 
    'key', 
    'mode', 
    'time_signature', 
    'genre', 
    #'artists_common_genres'
]

continousFeatures = [
    'duration_ms', 
    'popularity', 
    'danceability', 
    'energy', 
    'loudness', 
    'speechiness', 
    'acousticness', 
    'instrumentalness', 
    'liveness', 
    'valence', 
    'tempo', 
    'features_duration_ms', 
    'start_of_fade_out', 
    'tempo_confidence', 
    'time_signature_confidence', 
    'key_confidence', 
    'mode_confidence', 
    'n_beats', 
    'n_bars', 
    'artists_popularity_mean', 
    'artists_followers_mean', 
]

