import pandas as pd

# Step 1: Load the PKL file into a DataFrame
df = pd.read_pickle('/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled_With_Ids.pkl')

print(df)
# Step 2: Get the IDs from the last row
column_ids = df.iloc[-1].tolist()

# Step 3: Load the TXT file containing the list of IDs
with open('/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/shapelets/extracted_ids_ale.txt', 'r') as file:
   id_list = file.read().splitlines()

#print('len' + str(len(id_list)))
# Step 4: Filter the columns in the DataFrame based on the IDs in the TXT file
columns_to_keep = []
for col in df.columns:
    # Get the ID from the last row of the current column
    col_id = df[col].iloc[-1]
    # Check if the ID is in the TXT file
    if col_id in id_list:
        # If ID is in the TXT file, keep the column
        columns_to_keep.append(col)

# Step 4: Filter the DataFrame to keep only the columns with matching IDs
clean_df = df[columns_to_keep]
print('AFTER ALES FILTER')
print(clean_df)

# Step 3: Iterate through each pair of columns and check if they have the same ID
columns_to_remove =set()
for i, col1 in enumerate(clean_df.columns):
    for j, col2 in enumerate(clean_df.columns):
        if i != j:  # Avoid comparing a column with itself
            id1 = column_ids[i]
            id2 = column_ids[j]
            if id1 == id2:                # Add one of the columns to the set of columns to remove
                columns_to_remove.add(col2)

# Step 4: Drop the columns with the same ID
filtered_df = clean_df.drop(columns=columns_to_remove)
print('AFTER DUPLICATES')
print(filtered_df)

# Step 5: Save the modified DataFrame back to a PKL file
filtered_df.to_pickle('/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Final.pkl')
