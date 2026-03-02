import os
import glob
import pickle
import librosa
import numpy as np
from tqdm import tqdm
import concurrent.futures
import time

from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# --- Configuration ---
# Fetch the variables, providing an optional fallback if they aren't found
AUDIO_DIR = os.getenv("AUDIO_DIR")
OUTPUT_FILE = os.getenv("OUTPUT_FILE", "song_features.pkl")
MAX_RETRIES = 3  # Number of times to attempt a file before giving up
RETRY_DELAY = 1  # Seconds to wait between retries (optional)

def extract_features(file_path):
    """Attempts to extract features and captures the specific error on failure."""
    attempt = 0
    last_error = ""
    
    while attempt < MAX_RETRIES:
        try:
            # Loading with a fixed offset or duration can sometimes bypass header issues
            y, sr = librosa.load(file_path, sr=22050)

            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            tempo = librosa.feature.tempo(y=y, sr=sr)[0]

            return {
                "file_name": os.path.basename(file_path),
                "status": "success",
                "features": {
                    "mfcc_mean": np.mean(mfcc, axis=1),
                    "chroma_mean": np.mean(chroma, axis=1),
                    "contrast_mean": np.mean(contrast, axis=1),
                    "tempo": tempo
                }
            }

        except Exception as e:
            attempt += 1
            last_error = f"{type(e).__name__}: {str(e)}"
            if attempt < MAX_RETRIES:
                time.sleep(0.5) # Short breather
                continue
            
    # If we exit the loop, it means all retries failed
    return {
        "file_name": os.path.basename(file_path),
        "status": "failed",
        "error_reason": last_error,
        "attempts": attempt
    }

def main():
    flac_files = glob.glob(os.path.join(AUDIO_DIR, "*.flac"))
    
    if not flac_files:
        print(f"Error: No FLAC files found in {AUDIO_DIR}")
        return

    all_features = []
    failed_log = []

    print(f"Processing {len(flac_files)} files...")
    
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = list(tqdm(executor.map(extract_features, flac_files), total=len(flac_files)))

    # Sort results into buckets
    for res in results:
        if res["status"] == "success":
            all_features.append(res)
        else:
            failed_log.append(res)

    # Save successful data
    with open(OUTPUT_FILE, "wb") as pkl_file:
        pickle.dump(all_features, pkl_file)

    # --- Final Report ---
    print(f"\n{'='*30}")
    print(f"PROCESSING REPORT")
    print(f"{'='*30}")
    print(f"Success: {len(all_features)}")
    print(f"Failures: {len(failed_log)}")
    
    if failed_log:
        print(f"\nDETAILED FAILURE LOG:")
        print(f"{'File Name':<30} | {'Attempts':<8} | {'Reason'}")
        print("-" * 70)
        for f in failed_log:
            # Truncate filename if too long for the table
            name = (f['file_name'][:27] + '...') if len(f['file_name']) > 30 else f['file_name']
            print(f"{name:<30} | {f['attempts']:<8} | {f['error_reason']}")

if __name__ == "__main__":
    main()