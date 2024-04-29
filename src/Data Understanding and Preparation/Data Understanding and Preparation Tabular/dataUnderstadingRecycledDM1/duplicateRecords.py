import pandas as pd
import os

from utils import getMostUpdatedTracksDf, getOutputDataUnderstandingOutDir

df = getMostUpdatedTracksDf ()

# Define the output directory
output_dir_dv = getOutputDataUnderstandingOutDir()

file_name = os.path.join(output_dir_dv, 'duplicateRecordsNEW.csv')
duplicate_records = df[df.duplicated(keep=False)]

if duplicate_records.empty:
    print ("No duplicate records")
else:
    duplicate_records.to_csv(file_name, index=False, header=False)
