import numpy as np
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr
import os


print("Loading model...")

# Dummy class definition for pickle to load the object correctly
class RTWDataLoader: pass

try:
    with open("rtw_loader.pkl", "rb") as f:
        loader = pickle.load(f)
    # Load SVD embeddings (saved from main.py)
    embeddings = np.load("x_svd_embeddings.npy")
except FileNotFoundError:
    print("ERROR: Model files (rtw_loader.pkl or x_svd_embeddings.npy) not found. Please run main.py first.")
    exit()


# Create a term -> index map for fast lookups
np_to_idx = {np: i for i, np in enumerate(loader.np_list)}

print("Loading WordSim-353 dataset...")
try:
    df = pd.read_csv("wordsim353.csv")
except FileNotFoundError:
    print("ERROR: wordsim353.csv not found in the project directory.")
    exit()

# Compute model's score
model_scores = []
human_scores = []
missed_pairs = 0

print("Scoring each word pair...")
for index, row in df.iterrows():
    w1 = row['Word 1'].lower()
    w2 = row['Word 2'].lower()
    score = row['Human (Mean)']

    # Find the word in our vocabulary (RTW data can have mixed casing)
    # We'll try an exact match, then try capitalizing the first letter if not found.
    idx1 = np_to_idx.get(w1) or np_to_idx.get(w1.capitalize())
    idx2 = np_to_idx.get(w2) or np_to_idx.get(w2.capitalize())

    if idx1 is not None and idx2 is not None:
        vec1 = embeddings[idx1].reshape(1, -1)
        vec2 = embeddings[idx2].reshape(1, -1)

        # Calculate Cosine Similarity
        sim = cosine_similarity(vec1, vec2)[0][0]

        model_scores.append(sim)
        human_scores.append(score)
    else:
        missed_pairs += 1

# Spearman correlation evaluates the ranking: does the model rank pairs (A,B) higher than (C,D) similarly to humans?
correlation, p_value = spearmanr(model_scores, human_scores)

print("\n" + "=" * 40)
print(f"EVALUATION RESULTS (on {len(model_scores)} found pairs)")
print("=" * 40)
print(f"Pairs skipped (not in vocabulary): {missed_pairs}")
print(f"Spearman Correlation: {correlation:.4f}")
print("=" * 40)

if correlation > 0.6:
    print("=> Assessment: EXCELLENT. The model is very strong.")
elif correlation > 0.4:
    print("=> Assessment: QUITE GOOD. The model captures semantic similarity comparable to humans.")
else:
    print("=> Assessment: NEEDS IMPROVEMENT. (The RTW vocabulary might be missing common words from WordSim).")