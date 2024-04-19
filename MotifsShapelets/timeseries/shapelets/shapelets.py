import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tslearn.preprocessing import TimeSeriesScalerMinMax
from sklearn.model_selection import train_test_split
from tslearn.shapelets import LearningShapelets, grabocka_params_to_shapelet_size_dict
from sklearn.model_selection import train_test_split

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
with open("/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled.pkl", "rb") as f:
    data = pickle.load(f)

# Separate features (X) and labels (Y)
X = data.iloc[:-1, 1:]  # Exclude last row and first column
X = X.T  # Transpose X
Y = data.iloc[-1].iloc[1:] 

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Define shapelet parameters
shapelet_sizes = grabocka_params_to_shapelet_size_dict(n_ts=X_train.shape[0],
                                                        ts_sz=X_train.shape[1],
                                                        n_classes=len(set(y_train)),
                                                        l=0.1,
                                                        r=1)

# Initialize the ShapeletModel
shp_clf = LearningShapelets(n_shapelets_per_size=shapelet_sizes,
                            weight_regularizer=0.001,
                            optimizer="sgd",
                            max_iter=250,
                            verbose=0,
                            scale=False,
                            random_state=42)
shp_clf.fit(X_train, y_train)

# Get the shapelets
shapelets = shp_clf.shapelets_
colors = generate_hex_colors(len(shapelets))  # Generate colors for each shapelet

n_rows = int(np.ceil(len(shapelets) / 2))  # Calculate number of rows for subplots
f, axes = plt.subplots(n_rows, 2, sharex=True, figsize=(15, 10))  # Create subplots

# Loop through each shapelet and plot it
for i, (shap, ax1, ax2) in enumerate(zip(shapelets, axes.flat)):
    # Normalize and flatten the shapelet
    shap = TimeSeriesScalerMinMax().fit_transform(shap.reshape(1, -1, 1)).flatten()
    
    # Select a test time series (you can modify this logic)
    test_ts_id = np.argmin(np.sum(shp_clf.transform(X_train), axis=1))
    pos = shp_clf.locate(X_train)[test_ts_id, 0]
    
    # Plot the time series and the shapelet
    ax1.plot(X_train[test_ts_id].ravel(), color='gray', label='Time Series')
    ax1.plot(np.arange(pos, pos + len(shap)), shap, color=colors[i], linewidth=2, label=f'Shapelet {i+1}')
    ax1.axvline(pos, color='k', linestyle='--', alpha=0.25)
    ax1.set_title(f"Shapelet {i+1}")
    ax1.legend()  # Add legend for clarity

    # Calculate and plot the distances
    time_series = X_train[test_ts_id].ravel()
    distances = [np.linalg.norm(time_series[i:i+len(shap)] - shap) for i in range(len(time_series) - len(shap))]
    ax2.plot(distances, color=colors[i], label=f'Shapelet {i+1} Distances')
    ax2.axvline(np.argmin(distances), color=colors[i], linestyle='--', alpha=0.25)
    ax2.set_title('Distances')
    ax2.legend()  # Add legend for clarity

# Adjust layout and display the plot
plt.tight_layout()
plt.show()
