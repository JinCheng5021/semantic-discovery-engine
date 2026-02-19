# 🔎 Semantic Discovery Engine

An NLP project that builds a semantic search engine from scratch using Vector Space Models, PPMI weighting, and Truncated SVD (LSA) on the massive CMU Read-The-Web (NELL) dataset.

## 📚 About the Dataset
This project utilizes the **Read The Web (NELL - Never-Ending Language Learning)** dataset provided by Carnegie Mellon University (CMU).

- **Source:** [CMU 10-601 Machine Learning Course (Spring 2015)](https://www.cs.cmu.edu/~tom/10709_fall09/NPContext2.txt)
- **Data Scale (Processed):**
  - **Matrix Dimensions:** **389,599** Noun Phrases × **206,553** Contexts.
  - **Sparsity:** Contains over **79 million** non-zero entries.
  - **Storage:** Efficiently handled using `scipy.sparse.csr_matrix` format.
- **Why it matters:** This high-dimensional sparse matrix captures the **distributional semantics** of language on a web scale. Words that appear in similar contexts tend to have similar meanings (Distributional Hypothesis).

**Note:** The raw data files are not included in this repository due to size constraints. You can download the `NPContext1` or `NPContext2` dataset from the course page and place them in the `categories/` directory.

## 🚀 Features
- **Semantic Search:** Find synonyms and related concepts based on context (e.g., *Apple* -> *Banana, Pear*).
- **Word Analogies:** Solve vector arithmetic puzzles (e.g., *King - Man + Woman = ???*).
- **Data Visualization:** Interactive 2D visualization of semantic clusters using PCA/UMAP.
- **End-to-End Pipeline:** From raw sparse matrix processing to a deployed Streamlit web application.

## 🛠️ Tech Stack
- **Python** (NumPy, SciPy, Pandas)
- **Machine Learning:** Scikit-learn (SVD, PCA, Cosine Similarity)
- **Web App:** Streamlit
- **Visualization:** Plotly

## 📊 Evaluation
Evaluated on the **WordSim-353** benchmark, achieving a **Spearman Correlation of 0.423**, demonstrating strong semantic capture capability comparable to baseline LSA models.

## 📦 How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Process Data (Generate PPMI Matrix):**
   ```bash
   python data_loader.py
   ```

3. **Train Model (Perform SVD):**
   ```bash
   python main.py
   ```
   *Note: This step will generate `x_svd_embeddings.npy` (~450MB).*

4. **Launch the App:**
   ```bash
   streamlit run app.py
   ```

## Demo
![img.png](img.png)

![img_1.png](img_1.png)

![img_2.png](img_2.png)