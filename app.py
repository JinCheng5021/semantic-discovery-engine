import streamlit as st
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from data_loader import RTWDataLoader  # Needed for pickle

st.set_page_config(page_title="Semantic Discovery Engine", layout="wide")

st.title("🔎 Semantic Discovery Engine")
st.markdown("""
A search and discovery system based on **Vector Space Models** & **SVD**.
The data was extracted from the **Read The Web (CMU)** project.
""")


@st.cache_resource
def load_data():
    print("Loading data...")
    # Load the loader object
    with open("rtw_loader.pkl", "rb") as f:
        loader = pickle.load(f)

    # Load the SVD embeddings
    embeddings = np.load("x_svd_embeddings.npy")

    # Create a reverse map for quick lookups
    np_to_idx = {np: i for i, np in enumerate(loader.np_list)}

    return loader, embeddings, np_to_idx


# Load data as soon as the app starts
try:
    loader, embeddings, np_to_idx = load_data()
    st.success(f"✅ Data loaded successfully! (Vocabulary size: {len(loader.np_list)} terms)")
except FileNotFoundError:
    st.error("❌ Data files not found (rtw_loader.pkl or x_svd_embeddings.npy). Please run main.py first!")
    st.stop()


def get_embedding(word):
    if word not in np_to_idx:
        return None
    return embeddings[np_to_idx[word]].reshape(1, -1)


def find_similar_words(word, k=10):
    vec = get_embedding(word)
    if vec is None:
        return None

    cos_sim = cosine_similarity(vec, embeddings)[0]

    # Get top k indices, skipping the first one (which is the word itself)
    idxs = cos_sim.argsort()[::-1][1:k + 1]

    results = []
    for idx in idxs:
        results.append({
            "Term": loader.np_list[idx],
            "Similarity": round(cos_sim[idx], 4)
        })
    return results


def find_analogy(a, b, c, k=5):
    vec_a = get_embedding(a)
    vec_b = get_embedding(b)
    vec_c = get_embedding(c)

    if vec_a is None or vec_b is None or vec_c is None:
        return None

    # Perform vector arithmetic
    res_vec = vec_b - vec_a + vec_c

    cos_sim = cosine_similarity(res_vec, embeddings)[0]
    idxs = cos_sim.argsort()[::-1]

    # Filter out input words and get top k
    results = []
    input_words = [a.lower(), b.lower(), c.lower()]
    for idx in idxs:
        word = loader.np_list[idx]
        if word.lower() in input_words:
            continue

        results.append({
            "Term": word,
            "Similarity": round(cos_sim[idx], 4)
        })
        if len(results) >= k:
            break
    return results


tab1, tab2, tab3 = st.tabs(["🔍 Semantic Search", "➗ Vector Math", "📊 Mini Visualization"])

with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Enter a keyword")
        search_term = st.text_input("e.g., apple, car, google", "apple")
        top_k = st.slider("Number of results", 5, 20, 10)

    with col2:
        st.subheader("Results")
        if search_term:
            results = find_similar_words(search_term, top_k)
            if results:
                df_res = pd.DataFrame(results)
                st.dataframe(df_res.style.highlight_max(subset=["Similarity"], color='lightgreen'),
                             use_container_width=True)
            else:
                st.warning(f"Term '{search_term}' not found in vocabulary.")

with tab2:
    st.header("Word Analogies")
    st.markdown("Solve the analogy: **A** is to **B** as **C** is to **???**")
    st.markdown("Formula: `Vector(B) - Vector(A) + Vector(C) = Vector(Result)`")

    c1, c2, c3 = st.columns(3)
    word_a = c1.text_input("Term A (e.g., man)", "man")
    word_b = c2.text_input("Term B (e.g., king)", "king")
    word_c = c3.text_input("Term C (e.g., woman)", "woman")

    if st.button("Calculate"):
        analogy_results = find_analogy(word_a, word_b, word_c)

        if analogy_results is not None:
            st.write("### Predicted results:")
            df_analogy = pd.DataFrame(analogy_results)
            st.dataframe(df_analogy.style.highlight_max(subset=["Similarity"], color='lightgreen'),
                         use_container_width=True)
        else:
            st.error("One of the input terms was not found in the vocabulary.")

with tab3:
    st.markdown("Visualize the relationship between the **Search Term** and its **15 nearest neighbors**.")

    if search_term and find_similar_words(search_term, 1):
        # Get data
        results = find_similar_words(search_term, 15)
        words_to_plot = [search_term] + [r['Term'] for r in results]

        # Get vectors for this group
        vecs_to_plot = np.array([embeddings[np_to_idx[w]] for w in words_to_plot])

        # Use PCA for fast, real-time 2D reduction
        pca = PCA(n_components=2)
        vecs_2d = pca.fit_transform(vecs_to_plot)

        # Create DataFrame for Plotly
        df_plot = pd.DataFrame({
            'x': vecs_2d[:, 0],
            'y': vecs_2d[:, 1],
            'word': words_to_plot,
            'type': ['Seed Word'] + ['Neighbor'] * 15
        })

        # Draw the plot
        fig = px.scatter(df_plot, x='x', y='y', text='word', color='type',
                         size=[20] + [10] * 15,
                         title=f"Semantic Space around '{search_term}'")
        fig.update_traces(textposition='top center')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Please enter a valid term in the 'Semantic Search' tab to see the plot.")