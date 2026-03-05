import os
import pickle
import numpy as np
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

load_dotenv()

OUTPUT_FILE = os.getenv("OUTPUT_FILE", "song_features.pkl")

KEYS = {}        # top-level key map
FEAT_KEY = None  # key inside song that holds the features sub-dict (or None)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_songs(filepath):
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    return data


def detect_keys(songs):
    global FEAT_KEY

    sample = songs[0]
    top_keys = list(sample.keys())
    print(f"  Top-level keys: {top_keys}")

    # Find which dict actually holds the audio features
    # Could be flat (mfcc_mean at top level) or nested under a sub-key
    feature_candidates = ["mfcc_mean", "mfcc", "chroma_mean", "chroma", "tempo", "bpm"]

    search_dict = None
    for k, v in sample.items():
        if isinstance(v, dict):
            if any(fc in v for fc in feature_candidates):
                FEAT_KEY = k
                search_dict = v
                print(f"  Features are nested under key: '{k}'")
                print(f"  Feature sub-keys: {list(v.keys())}")
                break

    if search_dict is None:
        # Features are flat at top level
        FEAT_KEY = None
        search_dict = sample
        print("  Features are flat at top level.")

    available = list(search_dict.keys())

    def find(candidates):
        for c in candidates:
            if c in available:
                return c
        for c in candidates:  # fuzzy fallback
            for k in available:
                if c.lower() in k.lower():
                    return k
        raise KeyError(f"None of {candidates} found in feature keys: {available}")

    name_key = None
    for c in ["file_name", "filename", "name", "title", "path"]:
        if c in top_keys:
            name_key = c
            break
    if name_key is None:
        raise KeyError(f"No name key found in top-level keys: {top_keys}")

    return {
        "name":     name_key,
        "mfcc":     find(["mfcc_mean", "mfcc", "mfcc_features"]),
        "chroma":   find(["chroma_mean", "chroma", "chroma_features"]),
        "contrast": find(["spectral_contrast_mean", "spectral_contrast", "contrast"]),
        "tempo":    find(["tempo", "bpm"]),
    }


# ── Feature helpers ───────────────────────────────────────────────────────────

def get_features(song):
    """Return the dict that holds audio features (handles flat or nested)."""
    if FEAT_KEY is not None:
        return song[FEAT_KEY]
    return song


def song_to_vector(song):
    f = get_features(song)
    return np.concatenate([
        np.atleast_1d(f[KEYS["mfcc"]]).astype(np.float32),
        np.atleast_1d(f[KEYS["chroma"]]).astype(np.float32),
        np.atleast_1d(f[KEYS["contrast"]]).astype(np.float32),
        [float(f[KEYS["tempo"]])],
    ])


def build_feature_matrix(songs):
    return np.array([song_to_vector(s) for s in songs], dtype=np.float32)


def song_name(song):
    return os.path.splitext(song[KEYS["name"]])[0]


# ── KNN ───────────────────────────────────────────────────────────────────────

def get_recommendations(avg_vector, pool, pool_features, n=5):
    scaler = StandardScaler()
    pool_scaled = scaler.fit_transform(pool_features)

    knn = NearestNeighbors(n_neighbors=min(n, len(pool)), metric="euclidean")
    knn.fit(pool_scaled)

    query_scaled = scaler.transform([avg_vector])
    distances, indices = knn.kneighbors(query_scaled)

    return [(pool[i], distances[0][j]) for j, i in enumerate(indices[0])]


# ── UI helpers ────────────────────────────────────────────────────────────────

def display_recommendations(recs):
    print("\n🎵 Recommendations:")
    for i, (song, dist) in enumerate(recs, 1):
        print(f"  [{i}] {song_name(song)}  (distance: {dist:.3f})")


def pick_number(prompt, lo, hi):
    while True:
        raw = input(prompt).strip()
        if raw == "0":
            return 0
        try:
            n = int(raw)
            if lo <= n <= hi:
                return n
            print(f"  Enter a number between {lo} and {hi}, or 0 to quit.")
        except ValueError:
            print("  Invalid input — please enter a number.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global KEYS

    all_songs = load_songs(OUTPUT_FILE)
    print(f"Loaded {len(all_songs)} songs.")

    KEYS = detect_keys(all_songs)
    print()

    # Filter out songs without valid features
    valid_songs = []
    skipped = 0
    for s in all_songs:
        try:
            song_to_vector(s)
            valid_songs.append(s)
        except Exception:
            skipped += 1
    if skipped:
        print(f"  ⚠  Skipped {skipped} songs with missing/invalid features.\n")

    print("Select a starting song:")
    for i, s in enumerate(valid_songs, 1):
        print(f"  [{i:>3}] {song_name(s)}")

    idx = pick_number("\nEnter song number (0 to quit): ", 1, len(valid_songs))
    if idx == 0:
        print("Goodbye! 🎧")
        return

    start = valid_songs[idx - 1]
    print(f"\n▶  Starting with: {song_name(start)}")

    heard = [start]
    remaining = [s for s in valid_songs if s[KEYS["name"]] != start[KEYS["name"]]]

    while remaining:
        avg_vector = np.mean([song_to_vector(s) for s in heard], axis=0)
        pool_features = build_feature_matrix(remaining)

        recs = get_recommendations(avg_vector, remaining, pool_features, n=5)
        display_recommendations(recs)
        print("  [0] Quit")

        choice = pick_number("\nPick a song (1–5) or 0 to quit: ", 1, len(recs))
        if choice == 0:
            print("\nGoodbye! 🎧")
            break

        chosen = recs[choice - 1][0]
        heard.append(chosen)
        remaining = [s for s in remaining if s[KEYS["name"]] != chosen[KEYS["name"]]]

        print(f"\n▶  Now playing: {song_name(chosen)}")
        print(f"   Heard: {len(heard)} | Remaining: {len(remaining)}")
    else:
        print("\nYou've heard every song! 🎉")


if __name__ == "__main__":
    main()