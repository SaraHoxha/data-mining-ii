from getDatasets import getMostUpdatedParallelToTsTrackDataset

df = getMostUpdatedParallelToTsTrackDataset()

import pandas as pd

columnsToTransform = [
    "popularity",
    "speechiness",
    "acousticness",
    "liveness",
    "tempo",
    "time_signature",
    "artists_popularity_mean",
    "artists_followers_mean"
]

# Define function to generate ranges based on min and max values
def generate_ranges(min_val, max_val, num_ranges):
    step = (max_val - min_val) / num_ranges
    ranges = [min_val + step*i for i in range(num_ranges)]
    ranges.append(max_val)
    return ranges

# Define function to categorize values into ranges
def categorize_range(value, ranges):
    for i, r in enumerate(ranges):
        if value <= r:
            return i
    return len(ranges)

# Define function to generate category names based on column name
def generate_category_names(column_name):
    return [f'very_not_{column_name}', f'not_{column_name}', f'mid_{column_name}', column_name, f'very_{column_name}']

# Load your dataset into a pandas DataFrame
# Example: df = pd.read_csv('your_dataset.csv')

# Assuming your dataset is already loaded into a DataFrame named df

# Number of ranges for each column
num_ranges = 5

# Automatically generate ranges for each column based on min and max values
for column in columnsToTransform:
    if df[column].dtype != object:  # Exclude non-numeric columns
        min_val = df[column].min()
        max_val = df[column].max()
        print (column)
        ranges = generate_ranges(min_val, max_val, num_ranges)
        category_names = generate_category_names(column)
        df[column + '_category'] = df[column].apply(lambda x: categorize_range(x, ranges))

# Map category numbers to category names for each new column
for column in columnsToTransform:
    if '_category' in column:
        column_name = column.split('_')[0]
        category_names = generate_category_names(column_name)
        df[column] = df[column].map(lambda x: category_names[x])


#the mapping of the values doesnt work right, instead of trying to change the code above this is a patch:
def generate_category_names_new(column_name):
    column_name = column_name.replace("_category", "")
    return [f'very_not_{column_name}', f'not_{column_name}', f'mid_{column_name}', column_name, f'very_{column_name}']

def map_values_to_categories(value, column_name):
    categories = generate_category_names_new(column_name)
    return categories[value - 1] if value in range(1, 6) else None

columns = ['popularity_category', 'speechiness_category', 'acousticness_category', 'liveness_category', 'tempo_category', 'time_signature_category', 'artists_popularity_mean_category', 'artists_followers_mean_category']

for column in columns:
    df[column] = [map_values_to_categories(value, column) for value in df[column]]

#save the new df to file
from getDatasets import mostUpdatedParallelToTsTrackDatasetPath
from os.path import splitext
newDfPath = splitext(mostUpdatedParallelToTsTrackDatasetPath)[0] + "AndNewCategoriesForContinuousColumns.csv"
df.to_csv (newDfPath, index=False) 