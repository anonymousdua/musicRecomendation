import os
import pickle
from dotenv import load_dotenv

load_dotenv()

# Get the filename from your .env file (or fall back to the default)
OUTPUT_FILE = os.getenv("OUTPUT_FILE", "song_features.pkl")

with open(OUTPUT_FILE, 'rb') as file:
    song_features = pickle.load(file)

for index, item in enumerate(song_features):
    print(f"Item #{index + 1}: {item['file_name']}")
    print(f"  - Tempo:       {item['tempo']:.2f} BPM")
    
    # Print the shape of the arrays to keep it clean, or print the first few values
    print(f"  - MFCC shape:  {item['mfcc_mean']}")
    print(f"  - Chroma shape: {item['chroma_mean']}")
    print("-" * 40)