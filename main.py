import pickle
import numpy as np
from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD
import os
from data_loader import RTWDataLoader

PPMI_FILE = "x_ppmi_matrix.npz"
OUTPUT_EMBEDDINGS_FILE = "x_svd_embeddings.npy"
N_COMPONENTS = 300
def train_svd_model():
    """
    Main function to train the SVD model and save the resulting embeddings.
    This only needs to be run once.
    """
    print("--- STARTING SVD TRAINING PROCESS ---")

    print(f"Loading PPMI matrix from '{PPMI_FILE}'...")
    if not os.path.exists(PPMI_FILE):
        print(f"ERROR: File {PPMI_FILE} not found. Please run data_loader.py first.")
        return
    X_ppmi = load_npz(PPMI_FILE)
    print("-> PPMI matrix loaded successfully!")

    # Perform Truncated SVD (the time-consuming step)
    print(f"Performing Truncated SVD with {N_COMPONENTS} components...")
    svd_model = TruncatedSVD(n_components=N_COMPONENTS, random_state=42)
    X_svd = svd_model.fit_transform(X_ppmi)
    print(f"-> SVD complete! New embedding matrix shape: {X_svd.shape}")

    # Save the results for app.py to use
    print(f"Saving embeddings to '{OUTPUT_EMBEDDINGS_FILE}'...")
    np.save(OUTPUT_EMBEDDINGS_FILE, X_svd)
    print("-> Embeddings saved successfully!")
    print("\n--- TRAINING PROCESS COMPLETE ---")
    print(f"You can now run 'streamlit run app.py' to launch the web application.")

if __name__ == "__main__":
    # Check if embeddings file already exists to avoid unnecessary re-training
    if os.path.exists(OUTPUT_EMBEDDINGS_FILE):
        print(f"File '{OUTPUT_EMBEDDINGS_FILE}' already exists.")
        user_input = input("Do you want to retrain and overwrite the existing file? (yes/no): ")
        if user_input.lower() == 'yes':
            train_svd_model()
        else:
            print("Operation cancelled. No changes were made.")
    else:
        # If the file doesn't exist, run the training process
        train_svd_model()