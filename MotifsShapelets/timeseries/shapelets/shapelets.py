import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pickle
import numpy as np
import pandas as pd
import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from tslearn.preprocessing import TimeSeriesScalerMinMax
from sklearn.model_selection import train_test_split
from tslearn.shapelets import LearningShapelets, grabocka_params_to_shapelet_size_dict
from sklearn.model_selection import train_test_split
from tensorflow.keras.optimizers import Adam

def generate_hex_colors(num_colors):
  colors = []
  import random

  for _ in range(num_colors):
    # Generate random RGB values (0-255)
    red = random.randint(0, 255)
    green = random.randint(0, 255)
    blue = random.randint(0, 255)

    # Convert RGB to hexadecimal format (#RRGGBB)
    hex_code = f"#{red:02x}{green:02x}{blue:02x}"

    # Ensure uniqueness (optional, comment out for duplicates)
    if hex_code not in colors:
      colors.append(hex_code)

  return colors

# Load the data from the pickle file
with open("MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled_ASALES.pkl", "rb") as f:
    data = pickle.load(f)
    
print(data)

# Separate features (X) and labels (Y)
X = data.iloc[:-1, 1:]  # Exclude last row and first column
X = X.T  # Transpose X
Y = data.iloc[-1].iloc[1:] 
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42,stratify=Y)

# Define shapelet parameters
shapelet_sizes = grabocka_params_to_shapelet_size_dict(n_ts=X_train.shape[0],
                                                        ts_sz=X_train.shape[1],
                                                        n_classes=len(set(y_train)),
                                                        l=0.1,
                                                        r=1)

# Initialize the ShapeletModel
shp_clf = LearningShapelets(n_shapelets_per_size=shapelet_sizes,
                            weight_regularizer=0.001,
                            optimizer=Adam(learning_rate=0.01),
                            max_iter=250,
                            verbose=0,
                            scale=False,
                            random_state=42)

# Normalize the time series
X_train = TimeSeriesScalerMinMax().fit_transform(X_train)
shp_clf.fit(X_train, y_train)

# Get the shapelets
shapelets = shp_clf.shapelets_

n_shapelets = sum(shapelet_sizes.values())
X_train_shapelet = shp_clf.transform(X_train)
predicted_locations = shp_clf.locate(X_train)

# predicted_locations = shp_clf.locate(X_train)

colors = generate_hex_colors(n_shapelets)  # Generate colors for each shapelet

f, ax = plt.subplots(2, 1, sharex=True)

save_folder = "/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/shapelets/plots"

# Create the folder if it doesn't exist
os.makedirs(save_folder, exist_ok=True) 

n_shapelets = sum(shapelet_sizes.values())
distances = shp_clf.transform(X_train)
predicted_locations = shp_clf.locate(X_train) 

# Iterate over each shapelet
for s in range(n_shapelets):
    shap = shp_clf.shapelets_[s]
    shap = TimeSeriesScalerMinMax().fit_transform(shap.reshape(1, -1, 1)).flatten()
    
    # Identify the time series with the minimum summed distance for this shapelet
    min_distance_idx = np.argmin(distances[:, s])
    # 1 -> synth-pop
    # 2 -> songwriter
    # 3 -> kids
    # 4 -> emo
    # 5 -> heavy-metal
    # 6 -> opera
    # 7 -> kids
    
    pos = predicted_locations[min_distance_idx, s]
    
    # Create a figure for each shapelet
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    
    # Plot the shapelet and align it on the best matched time series
    ax[0].plot(X_train[min_distance_idx].ravel())
    ax[0].plot(np.arange(pos, pos + len(shap)), shap, linewidth=2)
    ax[0].axvline(pos, color='k', linestyle='--', alpha=0.25)
    ax[0].set_title(f"Shapelet {s+1} - Best Time Series {min_distance_idx+1} - Aligned Shapelet")

    # Calculate the distances from the shapelet to this best-fitting time series
    distances_series = []
    time_series = X_train[min_distance_idx].ravel()
    for j in range(len(time_series) - len(shap)):
        distances_series.append(np.linalg.norm(time_series[j:j+len(shap)] - shap))
    ax[1].plot(distances_series)
    ax[1].axvline(np.argmin(distances_series), color='k', linestyle='--', alpha=0.25)
    ax[1].set_title(f'Shapelet {s+1} - Best Time Series {min_distance_idx+1} - Distances')

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, f"shapelet_{s+1}_label_{y_train[min_distance_idx]}.png"))
    plt.close()