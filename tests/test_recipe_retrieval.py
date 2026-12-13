import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import rag_chain


def recipe(title, tags, protein=10.0, carbs=30.0):
    return {
        "title": title,
        "ingredients": ["salt"],
        "instructions": "Cook it.",
        "macros": {"calories": 300.0, "protein": protein, "carbs": carbs, "fat": 12.0},
        "tags": tags,
    }


class FakeVectorStore:
    """Answers a search only when its filter is one of `answers`."""

    def __init__(self, answers):
        self.answers = answers
        self.filters = []
        self.queries = []

    def max_marginal_relevance_search(self, query, k, fetch_k, filter=None):
        self.queries.append(query)
        self.filters.append(filter)
        for wanted, docs in self.answers:
            if wanted == filter:
                return docs
        return []


def doc(title):
    return Document(
        page_content=f"Title: {title}",
        metadata=rag_chain.recipe_metadata(recipe(title, ["vegan", "indian"])),
    )


class RecipeMetadataTests(unittest.TestCase):
    def test_tags_become_diet_and_cuisine_flags(self):
        metadata = rag_chain.recipe_metadata(recipe("Dal", ["vegan", "indian", "60-minutes-or-less"]))

        self.assertTrue(metadata["diet_vegan"])
        self.assertTrue(metadata["diet_vegetarian"])
        self.assertTrue(metadata["cuisine_indian"])
        self.assertFalse(metadata["cuisine_italian"])
        self.assertEqual(metadata["macro_unit"], "g")

    def test_regional_tags_map_to_broader_cuisines(self):
        metadata = rag_chain.recipe_metadata(recipe("Tagine", ["moroccan"]))
        self.assertTrue(metadata["cuisine_mediterranean"])
        metadata = rag_chain.recipe_metadata(recipe("Pad Thai", ["thai"]))
        self.assertTrue(metadata["cuisine_asian"])

    def test_content_lists_labels_for_semantic_search(self):
        content = rag_chain.recipe_content(recipe("Dal", ["vegan", "indian"]))
        self.assertIn("Labels: Vegan, Vegetarian, Indian", content)


class SearchPlanTests(unittest.TestCase):
    def test_flexible_preferences_search_without_filter(self):
        self.assertEqual(rag_chain.search_plan("Flexible", "Flexible"), [(None, "")])

    def test_both_preferences_relax_step_by_step(self):
        filters = [f for f, _ in rag_chain.search_plan("Indian", "Vegan")]
        self.assertEqual(
            filters,
            [
                {"$and": [{"diet_vegan": True}, {"cuisine_indian": True}]},
                {"diet_vegan": True},
                {"cuisine_indian": True},
                None,
            ],
        )

    def test_macro_goals_use_gram_thresholds(self):
        first_filter, _ = rag_chain.search_plan("Flexible", "High Protein")[0]
        self.assertEqual(
            first_filter, {"$and": [{"macro_unit": "g"}, {"protein": {"$gte": 20.0}}]}
        )


class RetrieveRecipesTests(unittest.TestCase):
    def test_returns_distinct_recipes_for_full_match(self):
        full = {"$and": [{"diet_vegan": True}, {"cuisine_indian": True}]}
        store = FakeVectorStore([(full, [doc("Dal"), doc("Dal"), doc("Chana Masala")])])

        docs, note = rag_chain.retrieve_recipes(store, "lentils", "Indian", "Vegan")

        self.assertEqual([d.metadata["title"] for d in docs], ["Dal", "Chana Masala"])
        self.assertEqual(note, "")
        self.assertIn("Preferences: Indian, Vegan", store.queries[0])

    def test_falls_back_and_explains_unmet_preference(self):
        store = FakeVectorStore([({"diet_vegan": True}, [doc("Tofu Stir Fry")])])

        docs, note = rag_chain.retrieve_recipes(store, "tofu", "Italian", "Vegan")

        self.assertEqual([d.metadata["title"] for d in docs], ["Tofu Stir Fry"])
        self.assertIn("Vegan goal only", note)


class RecipeChainTests(unittest.TestCase):
    def test_prompt_contains_stored_nutrition_and_search_note(self):
        store = FakeVectorStore([(None, [doc("Dal")])])
        captured = []
        fake_model = RunnableLambda(
            lambda prompt_value: captured.append(prompt_value.to_string()) or "Try the dal."
        )

        with patch.object(rag_chain, "llm_mini", fake_model):
            chain = rag_chain.get_recipe_recommendation_chain(store)
            answer = chain.invoke({"question": "lentils", "cuisine": "Flexible", "diet_goal": "Flexible"})

        self.assertEqual(answer, "Try the dal.")
        self.assertIn("Nutrition per serving: 300 kcal, protein 10.0 g", captured[0])
        self.assertIn("All selected preferences were matched.", captured[0])

    def test_old_index_without_gram_macros_is_not_reported_as_grams(self):
        legacy = Document(page_content="Title: Old", metadata={"title": "Old", "protein": 40.0})
        self.assertIn("not available", rag_chain.format_docs([legacy]))


if __name__ == "__main__":
    unittest.main()
