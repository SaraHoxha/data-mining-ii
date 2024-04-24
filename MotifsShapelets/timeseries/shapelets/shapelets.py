import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pickle
import numpy as np
import pandas as pd
import os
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

def plot_shapelets(shapelets, colors):
    num_shapelets = len(shapelets)
    fig, axs = plt.subplots(num_shapelets, 1, figsize=(15, 4*num_shapelets))

    for i, shapelet in enumerate(shapelets):
        axs[i].plot(shapelet.ravel(), color=colors[i], label= f'Shapelet {i+1}')
        axs[i].set_xlabel('Time')
        axs[i].set_ylabel('Value')
        axs[i].legend()

    plt.tight_layout()
    fig.savefig("allShapeletsPlot.png")
    plt.close(fig)
  

plot_shapelets(shapelets, colors)
