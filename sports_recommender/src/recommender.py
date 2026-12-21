from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


class SportsRecommender:

    # 1. Supported sports
    SUPPORTED_SPORTS = [
        "running",
        "football",
        "basketball",
        "fitness",
        "cycling",
        "tennis",
        "swimming",
        "boxing",
        "hiking",
        "volleyball"
    ]

    # 2. Initialize the recommendation engine
    def __init__(self):

        self.base_dir = Path(__file__).resolve().parent.parent

        self.data_file = (
            self.base_dir / "data" / "prepared_products.csv"
        )

        self.model_dir = self.base_dir / "data" / "models"

        # Load dataset
        self.df = pd.read_csv(self.data_file)

        # Load fitted vectorizer
        self.vectorizer = joblib.load(
            self.model_dir / "tfidf_vectorizer.joblib"
        )

        # Load product matrix
        self.tfidf_matrix = load_npz(
            self.model_dir / "tfidf_matrix.npz"
        )

        # Load saved product IDs
        saved_ids = pd.read_csv(
            self.model_dir / "product_ids.csv"
        )

        # Verify product alignment
        if (
            self.df["product_id"].tolist()
            != saved_ids["product_id"].tolist()
        ):
            raise ValueError("Product ID alignment mismatch.")

        if self.tfidf_matrix.shape[0] != len(self.df):
            raise ValueError("Product matrix row count mismatch.")

        if self.tfidf_matrix.shape[1] != len(
            self.vectorizer.get_feature_names_out()
        ):
            raise ValueError("Vocabulary size mismatch.")

        self.output_columns = [
            "product_id",
            "title",
            "sport",
            "brand",
            "price",
            "features",
            "average_rating",
            "rating_number",
            "similarity_score"
        ]

    # 3. Generate recommendations
    def recommend(self, sport, budget, preferences, top_k=5):

        # Validate sport
        if not isinstance(sport, str):
            raise ValueError("Sport must be text.")

        sport = sport.strip().lower()

        if sport not in self.SUPPORTED_SPORTS:
            raise ValueError(f"Unsupported sport: {sport}")

        # Validate budget
        if isinstance(budget, bool) or not isinstance(
            budget, (int, float)
        ):
            raise ValueError("Budget must be a number.")

        if not np.isfinite(budget) or budget < 0:
            raise ValueError(
                "Budget must be finite and non-negative."
            )

        # Validate preferences
        if not isinstance(preferences, str):
            raise ValueError("Preferences must be text.")

        preferences = preferences.strip()

        if not preferences:
            raise ValueError("Preferences cannot be empty.")

        # Validate top_k
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        # 4. Apply sport and budget filters
        mask = (
            (self.df["sport"] == sport)
            & (self.df["price"] <= budget)
        )

        candidate_indices = np.flatnonzero(
            mask.to_numpy()
        )

        # Handle no eligible products
        if len(candidate_indices) == 0:
            return pd.DataFrame(columns=self.output_columns)

        candidates = self.df.iloc[
            candidate_indices
        ].copy()

        candidate_matrix = self.tfidf_matrix[
            candidate_indices
        ]

        # 5. Transform user preferences
        query_vector = self.vectorizer.transform(
            [preferences]
        )

        # Handle unknown query terms
        if query_vector.nnz == 0:
            return pd.DataFrame(columns=self.output_columns)

        # 6. Calculate cosine similarity
        scores = cosine_similarity(
            query_vector,
            candidate_matrix
        ).flatten()

        candidates["similarity_score"] = scores

        # 7. Remove zero-similarity products
        candidates = candidates[
            candidates["similarity_score"] > 0
        ]

        # 8. Rank products
        candidates = candidates.sort_values(
            by=["similarity_score", "product_id"],
            ascending=[False, True]
        )

        # 9. Return top K recommendations
        recommendations = candidates.head(top_k)

        return recommendations[
            self.output_columns
        ].reset_index(drop=True)


# 10. Test the recommendation engine
if __name__ == "__main__":

    recommender = SportsRecommender()

    recommendations = recommender.recommend(
        sport="running",
        budget=100,
        preferences="lightweight comfortable running shoes",
        top_k=5
    )

    print("SPORTS EQUIPMENT RECOMMENDATION SYSTEM")

    print("\nUSER REQUIREMENTS")
    print("Sport: Running")
    print("Budget: $100")
    print("Preferences: lightweight comfortable running shoes")
    print("Top K: 5")

    print("\nRECOMMENDATIONS")

    if recommendations.empty:
        print("No matching products found.")

    else:
        print(
            recommendations[
                [
                    "product_id",
                    "title",
                    "sport",
                    "price",
                    "similarity_score"
                ]
            ].to_string(index=False)
        )

        print(
            "\nNumber of recommendations:",
            len(recommendations)
        )

    print("\nRecommendation engine completed successfully!")