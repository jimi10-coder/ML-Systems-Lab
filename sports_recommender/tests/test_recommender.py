import pytest
import pandas as pd

from sports_recommender.src.recommender import SportsRecommender


# 1. Initialize the engine once
@pytest.fixture(scope="module")
def recommender():
    return SportsRecommender()


# 2. Test all supported sports
@pytest.mark.parametrize("sport", SportsRecommender.SUPPORTED_SPORTS)
def test_sport_filter(recommender, sport):

    results = recommender.recommend(
        sport=sport,
        budget=200,
        preferences=sport,
        top_k=5
    )

    assert not results.empty
    assert (results["sport"] == sport).all()


# 3. Test budget filtering
def test_budget_filter(recommender):

    results = recommender.recommend(
        sport="running",
        budget=50,
        preferences="running",
        top_k=5
    )

    assert not results.empty
    assert (results["price"] <= 50).all()


# 4. Test Top-K selection
def test_top_k(recommender):

    results = recommender.recommend(
        sport="running",
        budget=200,
        preferences="running",
        top_k=3
    )

    assert len(results) == 3


# 5. Test similarity ranking
def test_similarity_ranking(recommender):

    results = recommender.recommend(
        sport="running",
        budget=200,
        preferences="lightweight running shoes",
        top_k=5
    )

    assert not results.empty
    assert results["similarity_score"].is_monotonic_decreasing


# 6. Test similarity score range
def test_similarity_range(recommender):

    results = recommender.recommend(
        sport="running",
        budget=200,
        preferences="running shoes",
        top_k=5
    )

    assert not results.empty
    assert (results["similarity_score"] > 0).all()
    assert (results["similarity_score"] <= 1.000000001).all()


# 7. Test zero budget
def test_zero_budget(recommender):

    results = recommender.recommend(
        sport="running",
        budget=0,
        preferences="running shoes"
    )

    assert results.empty


# 8. Test unsupported sport
def test_invalid_sport(recommender):

    with pytest.raises(ValueError):

        recommender.recommend(
            sport="chess",
            budget=100,
            preferences="equipment"
        )


# 9. Test invalid budgets
@pytest.mark.parametrize(
    "budget",
    [-100, float("inf"), float("nan"), "100", True]
)
def test_invalid_budget(recommender, budget):

    with pytest.raises(ValueError):

        recommender.recommend(
            sport="running",
            budget=budget,
            preferences="running shoes"
        )


# 10. Test empty preferences
@pytest.mark.parametrize("preferences", ["", "   "])
def test_empty_preferences(recommender, preferences):

    with pytest.raises(ValueError):

        recommender.recommend(
            sport="running",
            budget=100,
            preferences=preferences
        )


# 11. Test unknown vocabulary
def test_unknown_vocabulary(recommender):

    results = recommender.recommend(
        sport="running",
        budget=200,
        preferences="xyzabc qwertyxyz"
    )

    assert results.empty


# 12. Test invalid Top K
@pytest.mark.parametrize("top_k", [0, -5, 2.5, True])
def test_invalid_top_k(recommender, top_k):

    with pytest.raises(ValueError):

        recommender.recommend(
            sport="running",
            budget=100,
            preferences="running shoes",
            top_k=top_k
        )


# 13. Test Top K larger than available products
def test_large_top_k(recommender):

    results = recommender.recommend(
        sport="running",
        budget=200,
        preferences="running",
        top_k=100
    )

    assert len(results) == 10


# 14. Test consistent recommendations
def test_consistency(recommender):

    first = recommender.recommend(
        sport="running",
        budget=100,
        preferences="running shoes",
        top_k=5
    )

    second = recommender.recommend(
        sport="running",
        budget=100,
        preferences="running shoes",
        top_k=5
    )

    pd.testing.assert_frame_equal(first, second)


# 15. Test zero similarity exclusion
def test_zero_similarity(recommender):

    results = recommender.recommend(
        sport="running",
        budget=200,
        preferences="dumbbells",
        top_k=5
    )

    assert results.empty


# 16. Test sport normalization
def test_sport_normalization(recommender):

    results = recommender.recommend(
        sport="  RUNNING  ",
        budget=200,
        preferences="running shoes"
    )

    assert not results.empty
    assert (results["sport"] == "running").all()
    