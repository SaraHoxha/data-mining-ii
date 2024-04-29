#order df by the ids list
import pandas as pd
import os
from os import path

from getDatasets import getMostUpdatedTimeSeriesInLists

datasetPath = path.join(os.getcwd(), "dataset", "tabular", "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeries.csv")
df = pd.read_csv(datasetPath)

ids, _, _ = getMostUpdatedTimeSeriesInLists()

print (ids[:10])

# Filter IDs that are common between df and ids
common_ids = df['id'].isin(ids)

# Reindex df based on the order of ids
df_ordered = df[common_ids].set_index('id').loc[ids].reset_index()

df_ordered.to_csv(datasetPath, index=False)
# Now df_ordered contains the DataFrame df ordered by the ids list
