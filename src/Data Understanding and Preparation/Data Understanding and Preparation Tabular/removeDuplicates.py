import pandas as pd
from os import path
import os
from tqdm import tqdm

tabular_dataset_folder_path = path.join(os.getcwd(), "dataset", "tabular")
#artists_df = pd.read_csv(path.join(tabular_dataset_folder_path, "artists.csv"))
#tracks_df = pd.read_csv(path.join(tabular_dataset_folder_path, "tracks.csv"))

mostUpdatedTrackDf = pd.read_csv (path.join(tabular_dataset_folder_path, "tracksWithArtistMeanValuesAndNoMissingArtists.csv"))


#at first i removed the duplicates with the standard way of doing it by pandas
df_no_duplicates = mostUpdatedTrackDf.drop_duplicates()

"""
than i gave gpt this prompt
i have very similar records in a dataset
the field I'm sure they match on is the "id" column
but they might be different in other fields
i want to keep only one of the ones that have the same id but i want to chose between them based on the columns that are different in between
write a method that takes in input the pandas dataframe and let me do that
"""
"""
def filter_duplicates(df):
    # Group by the 'id' column
    grouped = df.groupby('id')

    # Create an empty DataFrame to store the results
    result_df = pd.DataFrame()

    # Iterate over groups
    for group_name, group_data in grouped:
        if len(group_data) == 1:
            # If there's only one record for the id, keep it
            result_df = pd.concat([result_df, group_data])
        else:
            # If there are multiple records, find differing columns
            differing_columns = group_data.columns[group_data.nunique() > 1]
            
            # Display only the differing columns
            print(f"Duplicate records for id {group_name}. Differing columns:\n")
            print(group_data[differing_columns])

            # Let the user choose which record to keep
            chosen_index = int(input(f"Choose the index to keep (0 to {len(group_data)-1}): "))
            chosen_record = group_data.iloc[chosen_index]

            # Append the chosen record to the result DataFrame
            result_df = pd.concat([result_df, chosen_record.to_frame().T])

    return result_df

df_no_duplicates = filter_duplicates (mostUpdatedTrackDf)
df_no_duplicates.to_csv (path.join(tabular_dataset_folder_path, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesV2.csv"), index=False)
"""
"""
i did not go through with this code since there are too many tracks with the same values 
except for the genre column
so i decided to generate a list with the genres ordered by most common to least common

than i decided to filter the tracks by chosing the one with the most common genre instead 
of the manual choosing i was doing before

i have a pandas dataframe
i want to get a ordered list of the values in the column "genre"
the order of the list should be the most common to the least common
"""

"""
genre_counts = mostUpdatedTrackDf['genre'].value_counts()
ordered_genre_list = genre_counts.index.tolist()
genre_dict = {genre: index for index, genre in enumerate(ordered_genre_list)}
"""

"""
#To print the number of instances for each genre
for genre in ordered_genre_list:
    count = genre_counts[genre]
    print(f"{genre}: {count} occurrences")
"""

"""
So than we update the method from before
"""

"""
#This operation took way too long
def filter_duplicates(df, genreDict):
    result_list = []

    # Group by the 'id' column
    grouped = df.groupby('id')

    # Iterate over groups
    for group_name, group_data in tqdm(grouped, total=len(grouped), desc="Processing groups"):
        if len(group_data) == 1:
            # If there's only one record for the id, keep it
            result_list.append(group_data)
        else:
            # Replace the loop with a vectorized operation
            indexes = [genreDict[genre] for genre in group_data["genre"]]

            # Use idxmin to find the index of the minimum value
            chosenRecordIndex = indexes.index(min(indexes))
            chosen_record = group_data.iloc[chosenRecordIndex]

            # Append the chosen record to the result list
            result_list.append(chosen_record)

    # Concatenate the result list into a DataFrame
    result_df = pd.concat(result_list)

    return result_df

df_no_duplicates = filter_duplicates (df_no_duplicates, genre_dict)
"""

"""
So i decided to merge the records with the same id by merging the genres in one column 
instead of different records

E.G.:
if there are 2 records with the id "4FbHin5O4lPRgERdQEy6rB" (OFC IT'S A FLORENCE SONG, SARA CMON)
and they have 2 different genres (let's say "a" and "b")
now it will be only one record with the genre "a;b" 
"""

def mergeGenres (df):
    """
    # Group by 'id' and concatenate 'genre' values
    return df.groupby('id')['genre'].agg(lambda x: '; '.join(x)).reset_index()
    """
    # Define columns to aggregate, excluding 'id' and 'genre'
    columns_to_aggregate = [col for col in df.columns if col not in ['id', 'genre']]

    # Create agg_funcs dynamically
    agg_funcs = {'genre': lambda x: ';'.join(x)}
    agg_funcs.update({col: 'first' for col in columns_to_aggregate})

    # Group by 'id' and concatenate 'genre' values, while aggregating other columns
    return df.groupby('id').agg(agg_funcs).reset_index()

mergeGenres(df_no_duplicates).to_csv(path.join(tabular_dataset_folder_path, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesID.csv"), index=False)

"""
the final dataset has way less records than the initial one, with "only" 89543 records in total
"""