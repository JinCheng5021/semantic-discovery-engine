import numpy as np
from scipy import sparse
import tqdm
import os
import pickle
from scipy.sparse import save_npz, load_npz

class RTWDataLoader:
    def __init__(self, data_dir):
        """
        data_dir: Path to the directory containing the unzipped data files (e.g., cat_contexts.txt).
        """
        self.data_dir = data_dir
        self.context_map = {}  # Maps String -> Int (Column ID)
        self.np_map = {}       # Maps String -> Int (Row ID)
        self.context_list = [] # List to look up Context String from ID
        self.np_list = []      # List to look up Noun Phrase String from ID

    def load_contexts(self):
        """Step 1: Load the list of contexts to create the column index."""
        context_path = os.path.join(self.data_dir, 'cat_contexts.txt')
        print(f"Loading contexts from {context_path}...")

        # File format is typically: Context_String <TAB> Count
        with open(context_path, 'r', encoding='utf-8', errors='ignore') as f:
            for idx, line in enumerate(tqdm.tqdm(f)):
                parts = line.strip().split('\t')
                if not parts: continue

                ctx_str = parts[0]
                self.context_map[ctx_str] = idx
                self.context_list.append(ctx_str)

        print(f"-> Loaded {len(self.context_map)} contexts successfully.")

    def load_matrix(self, max_rows=None):
        """
        Step 2: Load the pairs file to build the sparse matrix.
        max_rows: Specify the number of rows to load (for quick testing), None loads all.
        """
        pairs_path = os.path.join(self.data_dir, 'cat_pairs_np-idx.txt')
        print(f"Building sparse matrix from {pairs_path}...")

        # Arrays for building the CSR Matrix
        # data: contains the values (counts)
        # indices: contains the column indices (col_idx)
        # indptr: contains the starting position of each row
        values = []
        col_indices = []
        row_ptr = [0]

        current_row_idx = 0

        with open(pairs_path, 'r', encoding='utf-8', errors='ignore') as f:
            # tqdm displays a progress bar
            for line in tqdm.tqdm(f):
                parts = line.strip().split('\t')
                if len(parts) < 2: continue  # Skip malformed lines

                # The first element is the Noun Phrase (Row)
                np_str = parts[0]

                # Save the mapping for this row
                self.np_map[np_str] = current_row_idx
                self.np_list.append(np_str)

                # Subsequent elements are in the format: ContextString---Count
                for item in parts[1:]:
                    try:
                        # Split by '---' (Note: context might contain '-', so we split from the right)
                        last_dash = item.rfind('---')
                        if last_dash == -1: continue

                        ctx_str = item[:last_dash]
                        count_str = item[last_dash + 3:]

                        count = float(count_str)  # Value

                        # Find the ID for this context
                        if ctx_str in self.context_map:
                            col_idx = self.context_map[ctx_str]

                            # Add to the lists for matrix construction
                            values.append(count)
                            col_indices.append(col_idx)
                    except ValueError:
                        continue

                # Update the row pointer (marks the end of the current row)
                row_ptr.append(len(values))
                current_row_idx += 1

                # If testing, stop when enough rows are loaded
                if max_rows and current_row_idx >= max_rows:
                    break

        print("Converting to Scipy CSR Matrix (this may use significant RAM)...")
        # Create the sparse matrix
        # Shape = (Number of NPs, Number of Contexts)
        X = sparse.csr_matrix((values, col_indices, row_ptr),
                              shape=(len(self.np_map), len(self.context_map)))

        print(f"-> Done! Matrix shape: {X.shape}")
        return X

def transform_to_ppmi(X):
    """
    Transforms a raw count CSR matrix into a PPMI CSR matrix.
    """
    print("Transforming to PPMI matrix...")
    total_sum = X.sum()

    # Convert row_sums and col_sums to 1D arrays from the start
    row_sums = X.sum(axis=1).A1
    col_sums = X.sum(axis=0).A1

    # Calculate probabilities P(x) and P(y)
    # Add 1e-8 to avoid division by zero
    P_x = row_sums / (total_sum + 1e-8)
    P_y = col_sums / (total_sum + 1e-8)

    rows, cols = X.nonzero()

    P_xy_data = X.data / (total_sum + 1e-8)

    print("Calculating PMI values for non-zero elements...")

    pmi_denominator = P_x[rows] * P_y[cols]

    # PMI = log( P(x,y) / (P(x)*P(y)) )
    pmi = np.log2(P_xy_data / (pmi_denominator + 1e-8))

    # PPMI = max(0, PMI)
    ppmi = np.maximum(0, pmi)

    print("Creating final PPMI matrix...")
    X_ppmi = sparse.csr_matrix((ppmi, (rows, cols)), shape=X.shape)

    print(f"-> Done! PPMI matrix has {X_ppmi.nnz} non-zero elements.")
    return X_ppmi

if __name__ == "__main__":
    DATA_DIR = "categories"

    loader = RTWDataLoader(DATA_DIR)
    loader.load_contexts()
    X_raw = loader.load_matrix(max_rows=None)
    X_ppmi = transform_to_ppmi(X_raw)

    print("Saving objects to file...")
    save_npz("x_ppmi_matrix.npz", X_ppmi)

    with open("rtw_loader.pkl", "wb") as f:
        pickle.dump(loader, f)

    print("-> Objects saved successfully!")