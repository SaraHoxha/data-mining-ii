import pandas as pd

filePath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixAndNoSemanticInconsistenciesandBPMandNOoutliers.csv"

df = pd.read_csv(filePath)

print (df.columns)

df = df.drop (['Unnamed: 0.1', 'Unnamed: 0'], axis=1)

print (df.columns)

df.to_csv(filePath, index=False)