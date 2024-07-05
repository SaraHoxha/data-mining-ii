import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split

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
list_x = [#'key',
  'mode', 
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
data_ensemble = data[featureForClassification]

X = data_ensemble[list_x] # Assuming 'y' is your target column name, adjust as needed
y = data_ensemble['key']

# Stratified split into train and test sets (70% train, 30% test)
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(X_train_val,y_train_val,test_size=0.3,random_state=42,stratify=y_train_val)

# Save train data as pickle file (replace 'train_data.pkl' with the desired name)
df_train = pd.concat([X_train, y_train], axis=1)
with open('src/Ensemble/preprocess_data/train_data_ensemble_wKEYvanilla.pkl', 'wb') as f:
  pickle.dump(df_train, f)  # You can pickle y_train separately or together

# Save train data as pickle file (replace 'train_data.pkl' with the desired name)
df_val = pd.concat([X_val, y_val], axis=1)
with open('src/Ensemble/preprocess_data/validation_data_ensemble_wKEYvanilla.pkl', 'wb') as f:
  pickle.dump(df_val, f)  # You can pickle y_train separately or together

# Save test data as pickle file (replace 'test_data.pkl' with the desired name)
df_test = pd.concat([X_test, y_test], axis=1)
with open('src/Ensemble/preprocess_data/test_data_ensemble_wKEYvanilla.pkl', 'wb') as f:
  pickle.dump(df_test, f)  # You can pickle y_test separately or together

  