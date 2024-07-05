import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import OneHotEncoder
import re

#I was kinda fried today so i did this shitty code, still it works tho.
data = pd.read_csv("dataset/tabular/tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixAndNoSemanticInconsistenciesandBPMandNOoutliers.csv") #Here put the data for train val
featureForClassification = ['key','mode', 
 #'mode_confidence', 
 'energy', 'acousticness', 
 #'key_confidence', 
 'loudness', 'danceability', 
# 'tempo_confidence', 
'valence', 
#'time_signature_confidence', 
'speechiness', 'n_beats', 'time_signature', 
#'n_bars', 
#'start_of_fade_out', 'features_duration_ms', 'duration_ms', 'BPM', 'tempo', 'explicit', 'instrumentalness', 'artists_popularity_mean', 'artists_followers_mean', 'liveness', 'popularity'
]
data_to_clean = data[featureForClassification]
pd.set_option('display.max_columns', None)
#############One hot encode
# Specify columns to encode (categorical)
columns_to_encode = ['key', 'time_signature']  # Adjust as needed
encoder = OneHotEncoder(sparse_output=False)
# Fit and transform the data
encoded_data = encoder.fit_transform(data_to_clean[['key','time_signature']])
# Get the column names for the one-hot encoded features
column_names = []
for i, col in enumerate(data_to_clean[['key', 'time_signature']].columns):
    for j, category in enumerate(encoder.categories_[i]):
        column_names.append(f"{col}_{category}")
# Create a DataFrame with the one-hot encoded data and column names
encoded_df = pd.DataFrame(encoded_data, columns=column_names)
# Concatenate the original DataFrame with the encoded DataFrame
result_df = pd.concat([data_to_clean, encoded_df], axis=1)
###################Normalization
df = data_to_clean[['energy','acousticness','loudness','danceability','valence','speechiness','n_beats']]
# Apply 0-1 normalization
df_normalized = (df - df.min()) / (df.max() - df.min())
###################Creating preprocessed df
filtered_list_ts = [s for s in result_df if re.match(r'^time_signature_', s)]
filtered_list_ts
final1 = result_df[filtered_list_ts]
filtered_list_ts = [s for s in result_df if re.match(r'^key_', s)]
filtered_list_ts
final2 = result_df[filtered_list_ts]
# Final shit
merged_df = pd.concat([final1, df_normalized], axis=1)
merged_df = pd.concat([merged_df,final2],axis=1)
merged_df
merged_df.to_pickle('src/NN/preprocess_data/preprocessed_wKEYvanilla.pkl')
