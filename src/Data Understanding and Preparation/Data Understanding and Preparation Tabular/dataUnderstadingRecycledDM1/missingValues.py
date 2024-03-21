import pandas as pd
import os

from utils import getMostUpdatedTracksDf, getOutputDataUnderstandingOutDir

df = getMostUpdatedTracksDf()

# Define the output directory
output_dir_mv = getOutputDataUnderstandingOutDir()

# Create the output directory if it doesn't exist
os.makedirs(output_dir_mv, exist_ok=True)
file_name = os.path.join(output_dir_mv, 'missingValues.csv')

# Get the missing values with column names
missing_values = df.isnull().sum().reset_index()
missing_values.columns = ['ColumnName', 'NumberOfMissingRecords']

# Save to CSV file
missing_values.to_csv(file_name, index=False)
