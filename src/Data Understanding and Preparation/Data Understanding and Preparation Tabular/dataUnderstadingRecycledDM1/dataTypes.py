import pandas as pd
import os

from utils import getMostUpdatedTracksDf, getOutputDataUnderstandingOutDir

df = getMostUpdatedTracksDf ()


# Define the output directory
output_dir_dt = getOutputDataUnderstandingOutDir()

file_name = os.path.join(output_dir_dt, 'Data Types.txt')
data_types = df.dtypes
with open(file_name, 'w') as file:
    file.write(f"Data types of columns:\n")
    data_types.to_csv(file_name, header=True, mode='a')