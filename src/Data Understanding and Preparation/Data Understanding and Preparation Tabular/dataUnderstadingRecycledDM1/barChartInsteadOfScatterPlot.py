import pandas as pd
import matplotlib.pyplot as plt
import os
from os import path
from tqdm import tqdm

from utils import *

# Set the font properties
font = {'family': 'serif', 'weight': 'normal', 'size': 12}
plt.rc('font', **font)

# Replace 'your_dataset.csv' with the path to your dataset file
df = getMostUpdatedTracksDf ()

# Define the output directory
output_dir = path.join(getOutputDataUnderstandingOutDir ("barCharts"))

# for feature in categoricalFeatures:
#     df[feature], _ = pd.factorize(df[feature])
featuresToUse = []
for item in categoricalFeatures:
    if item not in ["album_name", "album_release_date", "album_total_tracks", "artists", 
                    #"artists_common_genres",
                    "genre", "id", "name", "track_number"]:
        featuresToUse.append(item)

# Step 3: Generate bar charts for each feature
for feature in tqdm(featuresToUse):
    plt.figure(figsize=(8, 6))  # Adjust the figure size as needed

    # Count the occurrences of each unique value in the column and order them from most frequent to least frequent
    value_counts = df[feature].value_counts()

    # Plot the bar chart using the sorted value_counts
    plt.bar(value_counts.index, value_counts)
    
    plt.title(f'Bar Chart for {feature}')
    plt.xlabel(feature)
    plt.ylabel('Count')
    plt.xticks(rotation=0)  # Rotate x-axis labels if needed
    plt.savefig(os.path.join(output_dir, f'{feature}_bar.png'))

# Step 4: Save the value counts to CSV files

for feature in tqdm(featuresToUse):
    # Count the occurrences of each unique value in the column and order them from most frequent to least frequent
    value_counts = dict(sorted(df[feature].value_counts().to_dict().items(), key=lambda item: item[1], reverse=True))

    # Define the path where you want to save the CSV file
    output_csv_file = f'{feature}_value_counts.csv'
    output_csv_file_path = os.path.join (output_dir, output_csv_file)

    # Save the dictionary to a CSV file
    with open(output_csv_file_path, 'w', encoding='utf-8') as f:
        f.write(f"{feature}, value_counts\n")
        for key, value in value_counts.items():
            f.write(f"{str(key).replace(',',';')}, {value}\n")