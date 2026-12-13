import base64
import mimetypes
import os
from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from ai_models import describe_ai_error, get_structured_model

SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/png"}

class FoodItem(BaseModel):
    food_name: str = Field(description="Name of the specific food item")
    pieces: Optional[int] = Field(default=None, description="The exact count for countable items (e.g., 2 for two eggs). Null if the item is a liquid, powder, or amorphous mass like rice.")
    weight_g: float = Field(description="Estimated weight in grams")
    calories: float = Field(description="Estimated total calories")
    protein: float = Field(description="Estimated protein in grams")
    carbs: float = Field(description="Estimated carbohydrates in grams")
    fat: float = Field(description="Estimated fat in grams")

class MealAnalysis(BaseModel):
    items: list[FoodItem] = Field(description="List of all distinct food items identified in the image")


class MealAnalysisError(RuntimeError):
    """Raised with a user-facing message when a meal photo cannot be analyzed."""


structured_vision_llm = get_structured_model("vision", MealAnalysis)

def analyze_meal_bytes(image_bytes: bytes, mime_type: str) -> MealAnalysis:
    """
    Sends an in-memory JPEG or PNG image to the vision model
    to extract structured nutritional data.
    """
    if mime_type == "image/jpg":
        mime_type = "image/jpeg"
    if mime_type not in SUPPORTED_IMAGE_TYPES:
        raise MealAnalysisError("Only JPG and PNG images are supported.")
    if not image_bytes:
        raise MealAnalysisError("The uploaded image is empty.")

    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "You are a clinical nutritionist AI. Analyze this image of a meal. "
                    "Identify each distinct food item and estimate its portion size in grams. "
                    "If the food item is distinctly countable (like eggs, slices of bread, or apples), provide the exact count in pieces. "
                    "Provide a highly accurate estimation of calories, protein, carbs, and fat. "
                    "If it is a receipt, parse the grocery items and estimate macros per standard serving."
                )
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{base64_image}"},
            },
        ]
    )

    print("Analyzing image... This may take a few seconds.")
    try:
        result = structured_vision_llm.invoke([message])
    except Exception as error:
        print(f"Error during image analysis: {error!r}")
        raise MealAnalysisError(describe_ai_error(error)) from error
    if not result.items:
        raise MealAnalysisError(
            "No food items were recognized in this photo. Try a clearer photo taken from above."
        )
    return result


def analyze_meal_image(image_path: str) -> MealAnalysis:
    """Analyze a JPEG or PNG image file from disk."""
    if not os.path.exists(image_path):
        raise MealAnalysisError(f"Image not found at path: {image_path}")
    mime_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    with open(image_path, "rb") as image_file:
        return analyze_meal_bytes(image_file.read(), mime_type)


if __name__ == "__main__":
    test_image_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "chicken_rice.jpg")

    if os.path.exists(test_image_path):
        print(f"Testing vision parser with {test_image_path}...")
        try:
            analysis = analyze_meal_image(test_image_path)
        except MealAnalysisError as error:
            print(f"Analysis failed: {error}")
        else:
            print("\nSuccessfully Parsed Meal:")
            for item in analysis.items:
                count_str = f" ({item.pieces} pieces)" if item.pieces is not None else ""
                print(f"- {item.food_name}{count_str} ({item.weight_g}g): {item.calories} kcal "
                      f"| P: {item.protein}g | C: {item.carbs}g | F: {item.fat}g")
    else:
        print(f"Skipping test: No image found at {test_image_path}.")
