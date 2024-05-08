dfPath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixAndNoSemanticInconsistenciesandBPMandNOoutliers.csv"
finalDfWithIdPath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\finalDatasetWithId.csv"
testDfPath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\test.csv"
testDfWithIdPath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\testWithId.csv"

#basic imports
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter

featureForCreatingTheTestDataset = [
        'mode', 
    #'mode_confidence', 
    'energy', 'acousticness', 
    #'key_confidence', 
    'loudness', 'danceability', 
    # 'tempo_confidence', 
    'valence', 
    #'time_signature_confidence', 
    'speechiness', 'n_beats', 'time_signature', 
    #'n_bars', 
    #'start_of_fade_out', 'features_duration_ms', 'duration_ms', 'BPM', 'tempo', 'explicit', 'instrumentalness', 'artists_popularity_mean', 'artists_followers_mean', 'liveness', 'popularity'
]

def getFeatureForClassification (df:pd.DataFrame):
    actualColumns = list(df.columns)

    out = []
    for column in ['id'] + featureForCreatingTheTestDataset:
        if column in actualColumns:
            out.append(column)
    return out

df = pd.read_csv(dfPath)

def createFinalDatasetWithIds ():
    targetVariable = "key"
    y = df[targetVariable]

    dfForClassification = df[getFeatureForClassification(df)]

    rus = RandomUnderSampler(random_state=42)
    X_res, y_res = rus.fit_resample(dfForClassification, y)
    print('Resampled dataset shape %s' % Counter(y_res))

    undersampled_df = pd.concat([pd.DataFrame(X_res), pd.Series(y_res, name=targetVariable)], axis=1)
    undersampled_df.to_csv(r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\finalDatasetWithId.csv", index=False)

def createTestDataset ():
    originalDf = pd.read_csv(dfPath)
    
    targetVariable = "key"
    y = originalDf[targetVariable]
    
    originalDf = originalDf[getFeatureForClassification(originalDf)]


    idsToRemove = pd.read_csv(finalDfWithIdPath)["id"]

    testDf = originalDf[~originalDf['id'].isin(idsToRemove)]

    testDf = pd.concat([pd.DataFrame(testDf), pd.Series(y, name=targetVariable)], axis=1)

    testDf = testDf.dropna()

    testDf.to_csv(testDfWithIdPath, index=False)

    testDf = testDf.drop(["id"], axis=1)

    testDf.to_csv(testDfPath, index=False)

# createFinalDatasetWithIds()
createTestDataset()