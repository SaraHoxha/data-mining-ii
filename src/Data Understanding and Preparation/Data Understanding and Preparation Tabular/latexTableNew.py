import pandas as pd
from scipy import stats
from os import path
import os

from dataUnderstadingRecycledDM1.utils import * 

def print_latex_table(df, columns, file_path):
    with open(file_path, 'w') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\begin{tabular}{")
        
        # Write column headers
        f.write("|c|c|c|c|c|c|c|c|c")
        f.write("|}\n")
        f.write("\\hline\n")
        
        # Write column names
        f.write("Column & Min & 25\\% & 50\\% & 75\\% & Max & Range & Variance & Std \\\\\n")
        f.write("\\hline\n")
        
        # Write data
        for col in columns:
            try:
                description = df[col].describe()
                min_val = description['min']
                q1 = description['25%']
                median = description['50%']
                q3 = description['75%']
                max_val = description['max']
                data_range = max_val - min_val
                variance = description['std'] ** 2
                std_dev = description['std']
                
                f.write(f"{col} & {min_val} & {q1} & {median} & {q3} & {max_val} & {data_range} & {variance} & {std_dev} \\\\\n\\hline\n")
            except Exception as e:
                print(f"Error processing column '{col}': {e}")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Summary Statistics}\n")
        f.write("\\label{tab:summary}\n")
        f.write("\\end{table}\n")

# Example usage:
# Assuming 'data' is your pandas DataFrame and 'selected_columns' is your list of columns
# print_latex_table(data, selected_columns, 'summary_table.tex')
outputFile = path.join(os.getcwd(), "src", "Data Understanding and Preparation", "latex.txt")
print_latex_table (getMostUpdatedTracksDf(), continousFeatures, outputFile)