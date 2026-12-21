from pathlib import Path
import pandas as pd
import joblib
import numpy as np

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


# 1. Define file paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "prepared_products.csv"
MODEL_DIR = BASE_DIR / "data" / "models"


# 2. Load dataset and saved artifacts
df = pd.read_csv(DATA_FILE)

vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.joblib"
)

tfidf_matrix = load_npz(
    MODEL_DIR / "tfidf_matrix.npz"
)

saved_ids = pd.read_csv(
    MODEL_DIR / "product_ids.csv"
)


# 3. Verify product alignment
if df["product_id"].tolist() != saved_ids["product_id"].tolist():
    raise ValueError("Product IDs do not match the saved matrix.")

if tfidf_matrix.shape[0] != len(df):
    raise ValueError("Product matrix row count mismatch.")

if tfidf_matrix.shape[1] != len(vectorizer.get_feature_names_out()):
    raise ValueError("Vocabulary size mismatch.")

print("Model and product matrix loaded successfully!")
print("Product matrix shape:", tfidf_matrix.shape)


# 4. Define a user query
query = "lightweight comfortable running shoes"

print("\nUSER QUERY")
print(query)


# 5. Transform the query into a TF-IDF vector
query_vector = vectorizer.transform([query])

print("\nQUERY VECTOR INFORMATION")
print("Query vector shape:", query_vector.shape)
print("Non-zero elements:", query_vector.nnz)

if query_vector.nnz == 0:
    raise ValueError("No recognized terms in the query.")


# 6. Display query TF-IDF weights
feature_names = vectorizer.get_feature_names_out()
query_coo = query_vector.tocoo()

print("\nQUERY TF-IDF WEIGHTS")

for index, weight in zip(
    query_coo.col,
    query_coo.data
):
    print(f"{feature_names[index]}: {weight:.4f}")


# 7. Calculate cosine similarity
similarity_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten()

print("\nSIMILARITY INFORMATION")
print("Number of scores:", len(similarity_scores))
print(f"Minimum score: {np.min(similarity_scores):.4f}")
print(f"Maximum score: {np.max(similarity_scores):.4f}")
print(f"Average score: {np.mean(similarity_scores):.4f}")


# 8. Add similarity scores to products
results = df.copy()

results["similarity_score"] = similarity_scores


# 9. Rank products
ranked_products = results.sort_values(
    by=["similarity_score", "product_id"],
    ascending=[False, True]
)

ranked_products = ranked_products[
    ranked_products["similarity_score"] > 0
]


# 10. Display top 5 matching products
top_products = ranked_products.head(5)

print("\nTOP 5 MATCHING PRODUCTS")

print(
    top_products[
        [
            "product_id",
            "title",
            "sport",
            "price",
            "similarity_score"
        ]
    ].to_string(index=False)
)

print("\nCosine similarity completed successfully!")