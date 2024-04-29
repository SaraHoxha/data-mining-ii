import pandas as pd
import os
from os import path

"""
before merging the dataset there was a problem in the artist dataset since the
teachers decided to create a column with genres in the worst way possible
they wrote a list of values there as if it was python and also added weird
annotation in it
sometimes the strings are sourranded by '"' chars or some other time they are 
sourranded by "'" or some other times they are sourranded by '""' or "''"
sometimes the list delimiters ("[", "]") are sourranded by one of the above 
combinations
the issue arises also since we can not just search for the '"' in the whole file
because some of the artists names are sourranded by the weird connotations
and the names match in the tracks.csv file
so the first step was to search for empty lists ([]) in the artist.csv file and 
replace them with None values by hand (checked and there is no values like
'"[' or ']"' or "'[" or "]'" or any other similar thing so it's fine to 
do that with search and replace) (to keep the original files clean the artist.csv file
is now artistV2.csv file)
after that we can see the operation made on the generes column in the related method  
"""

def reorder_list_by_string_len(lst):
    """
    Reorder a list of strings based on their length in descending order,
    ensuring that strings containing substrings of other strings come first.

    Parameters:
    - lst (list): A list of strings to be reordered.

    Returns:
    list: The reordered list of strings.

    Example:
    >>> my_list = ["regge", "reggeton", "another", "someother"]
    >>> reorder_list(my_list)
    ['reggeton', 'regge', 'another', 'someother']

    In this example, the list is reordered so that longer strings come first,
    preventing duplicate checks on substrings during iteration.
    """
    lst.sort(key=lambda x: (len(x), x), reverse=True)
    return lst

def clean_artist_genres(artist_genres):
    """
    Clean the artistGenre string from anything that might bother the substring check.

    Parameters:
    - artist_genres (str): String containing artist genres.

    Returns:
    str: Cleaned artist genres string.
    """
    """
    also important note:
        the genres in the artist dataset are spaced by a " " 
        instead in the tracks dataset they are spaced by a "-"
    """
    return artist_genres.replace("\"", "").replace("'", "").replace("[", "").replace("]", "").replace(", ", ",").replace(" ", "-")

def fix_artist_genres_column(artists_df, unique_genres_tracks_df):
    new_artist_genres_column = []

    for artist_genres in artists_df["genres"]:
        if isinstance(artist_genres, str):
            new_artist_genre = []

            artist_genres = clean_artist_genres(artist_genres)
            artist_genres = artist_genres.split(",")

            for track_genre in unique_genres_tracks_df:
                if track_genre in artist_genres:
                    new_artist_genre.append(track_genre)

            new_artist_genres_column.append(";".join(new_artist_genre))
        else:
            new_artist_genres_column.append("")

    artists_df["genres"] = new_artist_genres_column

tabular_dataset_folder_path = path.join(os.getcwd(), "dataset", "tabular")
artists_df = pd.read_csv(path.join(tabular_dataset_folder_path, "artistsV2.csv"))
tracks_df = pd.read_csv(path.join(tabular_dataset_folder_path, "tracks.csv"))

"""
some values in the list are kinda repeated and when searching for
them in the other list we have to make sure that the right one gets read
so we reorder the list by length in descending order
"""
"""
also some of the genres present in the artist dataset are not in the tracks dataset
they will get removed but its fine(?) since they are the ones that will get lost
are the one the artist plays but that are not in the track dataset
so those are informations only related to the artist that are not repeated 
anywhere else in the data 
"""
unique_genres_tracks_df = reorder_list_by_string_len(list(tracks_df['genre'].unique()))

fix_artist_genres_column(artists_df, unique_genres_tracks_df)

artists_df.to_csv(path.join(tabular_dataset_folder_path, "artistV2WithFixedGenresColumn.csv"), index=False)


"""
it became clear that having a merged dataset brings more issues than anything
especially because some songs have up to 28 (YES TWENTY-EIGHT) artists
so it would just get messy

so i wrote a method that does that but it's not really how i wanted and 
if there will ever be an actual need to do this operation we can go back and 
fix/update this method here

anyways now we have a artists dataset (artistV2WithFixedGenresColumn) with 
the genres splitted in the right way and without the values that are not shared
in the genre column in the tracks dataset
"""
def merge_datasets(tracks, artists)->pd.DataFrame:
    # Split the 'artists' column in the 'tracks' dataset by ";" and create a new DataFrame
    tracks_artists_split = tracks['artists'].str.split(';').explode().reset_index()

    # Merge the 'tracks' dataset with the 'artists' dataset on the 'name' column
    merged_data = pd.merge(tracks_artists_split, artists, how='left', left_on='artists', right_on='name')

    # Group by the original index and aggregate the columns
    merged_data_grouped = merged_data.groupby('index').agg({
        'id': lambda x: ';'.join(map(str, x)),
        'popularity': lambda x: ';'.join(map(str, x)),
        'followers': lambda x: ';'.join(map(str, x)),
        'genres': lambda x: ';;'.join(map(str, x))
    }).reset_index()

    # Merge the aggregated data back to the original 'tracks' dataset
    merged_tracks = pd.merge(tracks, merged_data_grouped, how='left', left_index=True, right_on='index')

    # Drop unnecessary columns
    merged_tracks = merged_tracks.drop(columns=['index', 'artists', 'name'])

    return merged_tracks

merged_datasets = merge_datasets (tracks_df, artists_df)
#artist1genre1;artist1genre2;;artist2genre1;artist2genre2;artist2genre3;;
merged_datasets.to_csv(path.join(tabular_dataset_folder_path, "mergedDataset.csv"), index=False)


