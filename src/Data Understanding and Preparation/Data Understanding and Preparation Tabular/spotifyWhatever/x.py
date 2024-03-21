clientId = "e8d85847b5004ee5b8361eb62ebe3e24"
clientPsw = "46dbfedba2b04dcdaa67d3d5a2588513"

import spotipy
from spotipy.oauth2 import SpotifyOAuth
import json

# Replace 'your_client_id', 'your_client_secret', and 'your_redirect_uri' with your Spotify API credentials
sp = spotipy.Spotify(auth_manager=SpotifyOAuth(client_id=clientId,
                                               client_secret=clientPsw,
                                               redirect_uri="https://example.com/callback"))
"""
song_id = '4rjA5kJJWbwU1prXCvg6Fk'  # Replace 'your_song_id' with the actual song ID

endpoints = [
    "https://api.spotify.com/v1/tracks/{id}",
    "https://api.spotify.com/v1/audio-features/{id}",
    "https://api.spotify.com/v1/audio-analysis/{id}",
]

for i, endpoint in enumerate(endpoints):
    url = endpoint.format(id=song_id)
    response = sp._get(url)  # Using the internal _get method to make a direct request

    # Handle the response data as needed
    print(f"Endpoint: {endpoint}")
    print(f"Response: {response}")
    print("\n")

    # Save the response to a JSON file
    with open(f'response_{i + 1}.json', 'w', encoding='utf-8') as json_file:
        json.dump(response, json_file, ensure_ascii=False, indent=4)

    print(f"Response saved to response_{i + 1}.json\n")
"""
newEndpoint = "https://api.spotify.com/v1/artists/{id}"
artistId = "2D9Oe8R9UhbMvFAsMJpXj0"

url = newEndpoint.format(id=artistId)
response = sp._get(url)
with open ("response_4.json", "w", encoding="utf-8") as json_file:
    json.dump(response, json_file, ensure_ascii=False, indent=4)