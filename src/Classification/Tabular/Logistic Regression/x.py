import matplotlib.pyplot as plt

# Data
data = {
    "mode": 1845.316262,
    "mode_confidence": 395.116474,
    "energy": 194.422810,
    "acousticness": 184.305424,
    "key_confidence": 177.416493,
    "loudness": 116.634400,
    "danceability": 109.944828,
    "tempo_confidence": 90.354125,
    "valence": 61.186577,
    "time_signature_confidence": 36.171168,
    "speechiness": 28.497496,
    "n_beats": 26.006391,
    "time_signature": 19.368908,
    "n_bars": 16.231805,
    "start_of_fade_out": 15.457669,
    "features_duration_ms": 14.666458,
    "duration_ms": 14.477489,
    "BPM": 9.420943,
    "tempo": 6.422686,
    "explicit": 5.168433,
    "instrumentalness": 2.533364,
    "artists_popularity_mean": 1.311809,
    "artists_followers_mean": 0.627298,
    "liveness": 0.553634,
    "popularity": 0.170058
}

# Filter out data with percentages above a threshold
threshold = 1.0
filtered_data = {key: value for key, value in data.items() if value >= threshold}

# Plotting
labels = filtered_data.keys()
sizes = filtered_data.values()

plt.figure(figsize=(10, 10))
plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140)
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

plt.title('Distribution of Features (with percentages above {:.1f}%)'.format(threshold))
plt.show()
