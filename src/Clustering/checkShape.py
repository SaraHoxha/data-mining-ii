import pandas as pd

clean = pd.read_csv ("TSFreshFeatureExtractor result clean.csv")
notclean = pd.read_csv ("TSFreshFeatureExtractor result.csv")

print (clean.shape)
print (notclean.shape)