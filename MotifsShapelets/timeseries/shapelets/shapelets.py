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

def plot_time_series_with_shapelets(ts, shapelets, color='red'):
    # Convert pandas Series to NumPy array if necessary
    ts = ts.values if isinstance(ts, pd.Series) else np.asarray(ts)
    
    plt.figure(figsize=(10, 6))
    plt.plot(ts, label='Time Series')
    
    for shapelet in shapelets:
        if len(shapelet) > 0:
            # Ensure the length of the time series is greater than or equal to the length of the shapelet
            if len(ts) >= len(shapelet):
                print('len of ts is' + str((len(ts))))
                # Find the position of the shapelet in the time series
                pos = np.where(np.all(ts[:len(shapelet)] == shapelet[:, 0], axis=0))[0]
                print('len of pos BEFOEE is' + str((len(pos))))
                if len(pos) >= 0:
                    print('len of pos is' + str((len(pos))))
       
                    print(' pos is' + str(pos))
                    plt.plot(np.arange(pos, pos + len(shapelet)), shapelet[:, 0], color=color, label='Shapelet')
                else:
                    print("Shapelet not found in time series.")
            else:
                print("Time series length is less than shapelet length.")
        else:
            print("Empty shapelet detected.")
    
    plt.legend()
    plt.show()





# Function to generate hexadecimal colors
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

# Function to plot shapelets with different colors and labels
def plot_shapelets(shapelets, colors=None):
    colors = generate_hex_colors(len(shapelets))
    plt.figure()
    for i, shapelet in enumerate(shapelets):
        # Assign a color for the current shapelet
        color = colors[i] if colors else 'red'  # Use specified colors or default to red
        label = f'Shapelet {i + 1}'  # Assign a label for the current shapelet
        plt.plot(shapelet[:, 0], color=color, label=label)
    plt.legend()
    plt.show()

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

# Assuming you have shapelets and time series stored in lists
for i in range(len(shapelets)):
    plot_time_series_with_shapelets(X_train[i], [shapelets[i]])
