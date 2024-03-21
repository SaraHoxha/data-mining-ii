import pandas as pd
import os

from utils import getMostUpdatedTracksDf, getOutputDataUnderstandingOutDir, categoricalFeatures

df = getMostUpdatedTracksDf ()


# Define the output directory
output_dir_unique = getOutputDataUnderstandingOutDir("Unique Values In Columns in Dataset")

for col in categoricalFeatures:
    file_name = os.path.join(output_dir_unique, f'uniqueValuesIn{col.capitalize()}.txt')
    unique_values = df[col].unique()
    with open(file_name, 'w', encoding='utf-8') as file:
        file.write(f"Unique values in {col}:\n")
        for value in unique_values:
            file.write(f"{value}\n")
