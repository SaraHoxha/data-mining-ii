import pandas as pd
from os import path
import os

from dataUnderstadingRecycledDM1.utils import * 

def print_latex_table(df, columns, file_path):
    with open(file_path, 'w') as f:
        f.write("\\begin{center}\n")
        f.write("\\footnotesize\n")
        f.write("\\begin{longtable}{|c|c|c|c|c|c|c|}\n")

        f.write("\\hline\n")
        # Write column names
        f.write("Column & Min & \\multicolumn{3}{c|}{25\\%, 50\\%, 75\\%} & Max & Range & Variance & Std \\\\\n")
        f.write("\\hline\n")
        # Write data
        for col in columns:
            description = df[col].describe()
            min_val = description['min']
            q1 = description['25%']
            median = description['50%']
            q3 = description['75%']
            max_val = description['max']
            data_range = max_val - min_val
            variance = description['std'] ** 2
            std_dev = description['std']
            f.write(f"{col} & {min_val:.2f} & {q1:.2f} & {median:.2f} & {q3:.2f} & {max_val:.2f} & {data_range:.2f} & {variance:.2f} & {std_dev:.2f} \\\\\n")
            f.write("\\hline\n")
        f.write("\\end{longtable}\n")
        f.write("\\end{center}")

# Example usage:
# Assuming 'data' is your pandas DataFrame and 'selected_columns' is your list of columns
# print_latex_table(data, selected_columns, 'summary_table.tex')
outputFile = path.join(os.getcwd(), "src", "Data Understanding and Preparation", "latex.txt")
data = pd.read_csv(r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixAndNoSemanticInconsistencies.csv")
print_latex_table(data, continousFeatures, outputFile)
