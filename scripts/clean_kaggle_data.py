import pandas as pd
import ast
import json
import os

DAILY_VALUE_GRAMS = {"fat": 65.0, "protein": 50.0, "carbs": 300.0}
MAX_CALORIES_PER_SERVING = 2000


def pdv_to_grams(percent_daily_value, nutrient):
    return round(float(percent_daily_value) / 100 * DAILY_VALUE_GRAMS[nutrient], 1)


def clean_food_com_dataset(csv_path: str, output_path: str, max_recipes: int = 5000):
    """
    Reads the raw Food.com Kaggle CSV, extracts vital nutritional data,
    cleans the formatting, and outputs a structured JSON for ChromaDB ingestion.

    Food.com stores fat, protein and carbohydrates as percent daily value;
    they are converted to grams per serving here.
    """
    print(f"Loading raw dataset from {csv_path}...")

    try:
        usecols = ['name', 'ingredients', 'steps', 'nutrition', 'tags']
        df = pd.read_csv(csv_path, usecols=usecols)
    except FileNotFoundError:
        print(f"ERROR: Could not find {csv_path}. Please download it and place it in the data folder.")
        return

    df = df.dropna(subset=['name', 'ingredients', 'steps', 'nutrition'])

    calories = df['nutrition'].str.extract(r'^\[\s*([0-9.]+)')[0].astype(float)
    df = df[(calories > 0) & (calories <= MAX_CALORIES_PER_SERVING)]

    df = df.sample(n=min(max_recipes, len(df)), random_state=42).reset_index(drop=True)

    processed_recipes = []

    print(f"Processing {len(df)} recipes...")

    for index, row in df.iterrows():
        try:
            nutrition_list = ast.literal_eval(row['nutrition'])
            calories = float(nutrition_list[0])
            fat = pdv_to_grams(nutrition_list[1], "fat")
            protein = pdv_to_grams(nutrition_list[4], "protein")
            carbs = pdv_to_grams(nutrition_list[6], "carbs")

            ingredients_list = ast.literal_eval(row['ingredients'])
            steps_list = ast.literal_eval(row['steps'])
            tags_list = ast.literal_eval(row['tags']) if isinstance(row['tags'], str) else []

            recipe_doc = {
                "title": str(row['name']).title(),
                "ingredients": ingredients_list,
                "instructions": " ".join(steps_list).capitalize(),
                "macros": {
                    "calories": calories,
                    "protein": protein,
                    "carbs": carbs,
                    "fat": fat
                },
                "tags": tags_list
            }
            processed_recipes.append(recipe_doc)

        except (ValueError, SyntaxError, IndexError) as e:
            continue

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed_recipes, f, indent=4)

    print(f"Successfully cleaned and saved {len(processed_recipes)} recipes to {output_path}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    RAW_CSV_PATH = os.path.join(script_dir, "../data/RAW_recipes.csv")
    OUTPUT_JSON_PATH = os.path.join(script_dir, "../data/recipes.json")

    clean_food_com_dataset(RAW_CSV_PATH, OUTPUT_JSON_PATH, max_recipes=5000)
