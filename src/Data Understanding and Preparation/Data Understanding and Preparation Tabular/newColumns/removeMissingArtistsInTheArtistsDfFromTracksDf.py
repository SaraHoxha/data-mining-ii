import pandas as pd
from os import path
import os

missingArtists = [
    "Patrick Brasca"
    "Vickeblanka"
    "Sophiaaaahjkl"
    "8901"
    "N/A"
    "ReStarT"
    "Kay Kay"
    "sonoradinamita"
]

def removeMissingArtistsInTheArtistsDfFromTracksDf ():
    tabular_dataset_folder_path = path.join(os.getcwd(), "dataset", "tabular")
    df = pd.read_csv (path.join(tabular_dataset_folder_path, "tracksWithArtistMeanValues.csv"))
    
    # List of missing artists
    missingArtists = [
        "Patrick Brasca",
        "Vickeblanka",
        "Sophiaaaahjkl",
        "8901",
        "N/A",
        "ReStarT",
        "Kay Kay",
        "sonoradinamita"
    ]

    # Create a boolean mask indicating whether any missing artist is in the "artists" column
    mask = df['artists'].apply(lambda x: any(artist in x for artist in missingArtists))

    # Remove rows where any missing artist is present
    df = df[~mask]

    # Now, df contains rows where none of the missing artists is present in the "artists" column
    df.to_csv (path.join(tabular_dataset_folder_path,"tracksWithArtistMeanValuesAndNoMissingArtists.csv"), index=False)

removeMissingArtistsInTheArtistsDfFromTracksDf ()