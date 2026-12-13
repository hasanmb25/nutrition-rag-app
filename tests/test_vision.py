import unittest
from unittest.mock import patch

import httpx
import openai
from langchain_core.runnables import RunnableLambda

import ai_models
import vision


def meal(*items):
    return vision.MealAnalysis(items=list(items))


class AnalyzeMealBytesTests(unittest.TestCase):
    def test_png_is_sent_with_png_mime_type(self):
        sent = []

        def fake_model(messages):
            sent.append(messages[0].content[1]["image_url"]["url"])
            return meal(
                vision.FoodItem(food_name="Rice", weight_g=150, calories=195, protein=4, carbs=42, fat=0.5)
            )

        with patch.object(vision, "structured_vision_llm", RunnableLambda(fake_model)):
            result = vision.analyze_meal_bytes(b"png-bytes", "image/png")

        self.assertTrue(sent[0].startswith("data:image/png;base64,"))
        self.assertEqual(result.items[0].food_name, "Rice")

    def test_unsupported_type_is_rejected(self):
        with self.assertRaises(vision.MealAnalysisError):
            vision.analyze_meal_bytes(b"gif", "image/gif")

    def test_no_items_is_an_error(self):
        with patch.object(vision, "structured_vision_llm", RunnableLambda(lambda _: meal())):
            with self.assertRaisesRegex(vision.MealAnalysisError, "No food items"):
                vision.analyze_meal_bytes(b"jpg", "image/jpeg")

    def test_model_failure_becomes_readable_error(self):
        request = httpx.Request("POST", "https://example.test")

        def fail(_):
            raise openai.APITimeoutError(request=request)

        with patch.object(vision, "structured_vision_llm", RunnableLambda(fail)):
            with self.assertRaisesRegex(vision.MealAnalysisError, "took too long"):
                vision.analyze_meal_bytes(b"jpg", "image/jpeg")


class DescribeAiErrorTests(unittest.TestCase):
    def test_rate_limit_message(self):
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
        error = openai.RateLimitError("slow down", response=response, body=None)
        self.assertIn("rate-limiting", ai_models.describe_ai_error(error))

    def test_unknown_error_message(self):
        self.assertIn("unexpectedly", ai_models.describe_ai_error(RuntimeError("boom")))


if __name__ == "__main__":
    unittest.main()
