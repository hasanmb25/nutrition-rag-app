import json
import os
import re
import shutil

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ai_models import chroma_dir, get_chat_model, get_embeddings

CHROMA_DB_DIR = chroma_dir()
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "recipes.json")

embeddings = get_embeddings()

MACRO_UNIT = "g"
RECIPES_PER_ANSWER = 4
CANDIDATES_PER_SEARCH = 12
CANDIDATE_POOL = 40
FLEXIBLE = "Flexible"

CUISINE_TAGS = {
    "Indian": {"indian", "pakistani"},
    "Italian": {"italian"},
    "Mexican": {"mexican"},
    "Asian": {"asian", "chinese", "thai", "japanese", "korean", "vietnamese"},
    "Mediterranean": {
        "mediterranean", "greek", "middle-eastern", "spanish", "moroccan", "lebanese", "turkish"
    },
}

DIET_TAGS = {
    "Vegan": {"vegan"},
    "Vegetarian": {"vegetarian", "vegan"},
}

MACRO_DIET_FILTERS = {
    "High Protein": {"protein": {"$gte": 20.0}},
    "Low Carb": {"carbs": {"$lte": 20.0}},
    "Keto": {"carbs": {"$lte": 10.0}},
}


def _flag_key(prefix, label):
    return f"{prefix}_{label.lower().replace(' ', '_')}"


def recipe_labels(tags):
    """Diet and cuisine labels (e.g. ["Vegan", "Indian"]) a recipe's tags qualify for."""
    tag_set = {tag.lower() for tag in tags}
    diets = [label for label, wanted in DIET_TAGS.items() if tag_set & wanted]
    cuisines = [label for label, wanted in CUISINE_TAGS.items() if tag_set & wanted]
    return diets, cuisines


def recipe_metadata(recipe):
    macros = recipe["macros"]
    diets, cuisines = recipe_labels(recipe["tags"])
    metadata = {
        "title": recipe["title"],
        "calories": float(macros["calories"]),
        "protein": float(macros["protein"]),
        "carbs": float(macros["carbs"]),
        "fat": float(macros["fat"]),
        "macro_unit": MACRO_UNIT,
        "tags": ", ".join(recipe["tags"]),
    }
    for label in DIET_TAGS:
        metadata[_flag_key("diet", label)] = label in diets
    for label in CUISINE_TAGS:
        metadata[_flag_key("cuisine", label)] = label in cuisines
    return metadata


def recipe_content(recipe):
    diets, cuisines = recipe_labels(recipe["tags"])
    labels = ", ".join(diets + cuisines)
    lines = [f"Title: {recipe['title']}"]
    if labels:
        lines.append(f"Labels: {labels}")
    lines.append(f"Ingredients: {', '.join(recipe['ingredients'])}")
    lines.append(f"Instructions: {recipe['instructions']}")
    return "\n".join(lines)


def _diet_filter(diet_goal):
    if diet_goal in DIET_TAGS:
        return {_flag_key("diet", diet_goal): True}
    if diet_goal in MACRO_DIET_FILTERS:
        return {"$and": [{"macro_unit": MACRO_UNIT}, MACRO_DIET_FILTERS[diet_goal]]}
    return None


def _cuisine_filter(cuisine):
    if cuisine in CUISINE_TAGS:
        return {_flag_key("cuisine", cuisine): True}
    return None


def _combine(*filters):
    parts = []
    for item in filters:
        if item is None:
            continue
        parts.extend(item["$and"] if "$and" in item else [item])
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


def search_plan(cuisine, diet_goal):
    """Filters to try in order, from every preference down to none, with a note
    for the model describing which preferences the results could not honour."""
    diet = _diet_filter(diet_goal)
    region = _cuisine_filter(cuisine)
    plan = []
    if diet and region:
        plan.append((_combine(diet, region), ""))
    if diet:
        note = (
            f"No stored recipe matched both the {cuisine} cuisine and the {diet_goal} goal; "
            f"these recipes meet the {diet_goal} goal only."
            if region else ""
        )
        plan.append((diet, note))
    if region:
        note = (
            f"No stored recipe matched the {diet_goal} goal; these recipes are {cuisine} only. "
            f"Adapt them to {diet_goal} and say so."
            if diet else ""
        )
        plan.append((region, note))
    if diet or region:
        plan.append((None, "No stored recipe matched the selected preferences; adapt the "
                           "closest recipes and say clearly that they were adapted."))
    else:
        plan.append((None, ""))
    return plan


def search_query(question, cuisine, diet_goal):
    extras = [value for value in (cuisine, diet_goal) if value and value != FLEXIBLE]
    return question if not extras else f"{question}\nPreferences: {', '.join(extras)}"


def _unique_recipes(docs, limit):
    seen = set()
    unique = []
    for doc in docs:
        title = doc.metadata.get("title") or doc.page_content[:80]
        if title in seen:
            continue
        seen.add(title)
        unique.append(doc)
        if len(unique) == limit:
            break
    return unique


def retrieve_recipes(vector_store, question, cuisine, diet_goal, limit=RECIPES_PER_ANSWER):
    """Return (distinct recipe docs, note) honouring as many preferences as the data allows."""
    query = search_query(question, cuisine, diet_goal)
    for search_filter, note in search_plan(cuisine, diet_goal):
        docs = vector_store.max_marginal_relevance_search(
            query,
            k=CANDIDATES_PER_SEARCH,
            fetch_k=CANDIDATE_POOL,
            filter=search_filter,
        )
        recipes = _unique_recipes(docs, limit)
        if recipes:
            return recipes, note
    return [], "The recipe database returned no recipes."


def build_or_load_vector_store():
    """
    Loads recipes from JSON, chunks them optimally, attaches metadata, 
    and initializes the Chroma vector store.
    """
    if os.path.exists(CHROMA_DB_DIR) and os.listdir(CHROMA_DB_DIR):
        print(f"Loading existing ChromaDB from {CHROMA_DB_DIR}...")
        try:
            store = Chroma(
                persist_directory=CHROMA_DB_DIR,
                embedding_function=embeddings
            )
        except Exception as e:
            print(f"Error loading ChromaDB: {e}")
            print(f"HINT: If you changed embedding models, delete the '{os.path.basename(CHROMA_DB_DIR)}' folder and rerun.")
            return None
        if store._collection.count() > 0:
            return store
        print("Existing ChromaDB is empty; rebuilding it.")
        del store
        shutil.rmtree(CHROMA_DB_DIR, ignore_errors=True)

    print(f"No existing ChromaDB found. Ingesting data from {DATA_FILE}...")
    
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Missing {DATA_FILE}. Please run the scraper first.")

    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        recipes = json.load(f)

    documents = []
    
    for recipe in recipes:
        documents.append(
            Document(page_content=recipe_content(recipe), metadata=recipe_metadata(recipe))
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )

    chunked_docs = text_splitter.split_documents(documents)
    for chunk in chunked_docs:
        title_line = f"Title: {chunk.metadata['title']}"
        if not chunk.page_content.startswith(title_line):
            chunk.page_content = f"{title_line}\n{chunk.page_content}"
    print(f"Split {len(recipes)} recipes into {len(chunked_docs)} chunks.")

    try:
        vector_store = Chroma.from_documents(
            documents=chunked_docs,
            embedding=embeddings,
            persist_directory=CHROMA_DB_DIR
        )
        print("✅ Successfully created and saved ChromaDB!")
        return vector_store
    except Exception as e:
        print(f"❌ Failed to create ChromaDB. Error: {e}")
        shutil.rmtree(CHROMA_DB_DIR, ignore_errors=True)
        return None

llm_mini = get_chat_model("recipe", temperature=0.7)
llm_pro = get_chat_model("critique", temperature=0.3)

def _nutrition_line(metadata):
    if metadata.get("macro_unit") != MACRO_UNIT:
        return "Nutrition per serving: not available"
    return (
        f"Nutrition per serving: {metadata['calories']:.0f} kcal, "
        f"protein {metadata['protein']:.1f} g, carbs {metadata['carbs']:.1f} g, "
        f"fat {metadata['fat']:.1f} g"
    )


def format_docs(docs):
    """Format retrieved recipes, with their stored nutrition, for the prompt."""
    return "\n\n".join(
        f"Recipe {number}:\n{doc.page_content}\n{_nutrition_line(doc.metadata)}"
        for number, doc in enumerate(docs, start=1)
    )


def get_recipe_recommendation_chain(vector_store):
    """
    Chain A: Pantry-to-Recipe using RAG.
    Takes user ingredients, dietary preferences, and retrieves relevant recipes.
    """
    prompt = PromptTemplate.from_template(
        "You are a helpful culinary AI. Based on the user's available ingredients, recommend "
        "the best-fitting recipe from the provided context. "
        "If they are missing a minor ingredient, suggest a smart substitution.\n\n"
        "Consider their specific preferences:\n"
        "- Cuisine Style: {cuisine}\n"
        "- Dietary Goal: {diet_goal}\n"
        "(Note: If a preference is set to 'Flexible', you have full independence to choose the best fit based purely on ingredients).\n\n"
        "Nutrition rules: report the recipe's nutrition per serving exactly as listed in the "
        "context. If you change ingredients or the context says nutrition is not available, "
        "label any numbers you give as a rough estimate. Never present invented numbers as "
        "the recipe's stored values.\n\n"
        "Search note: {match_note}\n\n"
        "Context (Available Recipes):\n{context}\n\n"
        "User's Available Ingredients/Request: {question}\n\n"
        "Recommendation:"
    )

    def retrieve(inputs):
        docs, note = retrieve_recipes(
            vector_store, inputs["question"], inputs["cuisine"], inputs["diet_goal"]
        )
        return {
            "context": format_docs(docs),
            "match_note": note or "All selected preferences were matched.",
            "question": inputs["question"],
            "cuisine": inputs["cuisine"],
            "diet_goal": inputs["diet_goal"],
        }

    return RunnableLambda(retrieve) | prompt | llm_mini | StrOutputParser()

def get_clinical_critique_chain():
    """
    Chain B: Generates qualitative macro feedback and adds a deterministic,
    profile-based calorie comparison. No vector retrieval is needed here.
    """
    prompt = PromptTemplate.from_template(
        "You are a supportive, non-clinical nutrition assistant. "
        "Give brief, practical qualitative feedback on these logged macros only. "
        "Do not discuss calories, calorie targets, standard daily goals, or numerical "
        "recommendations. Do not infer that no food was eaten from zero logged values. "
        "Do not diagnose deficiencies or use alarming language. "
        "Use one or two sentences and avoid all numbers.\n\n"
        "Protein: {protein} g\n"
        "Carbs: {carbs} g\n"
        "Fat: {fat} g"
    )
    macro_feedback_chain = prompt | llm_pro | StrOutputParser()

    def build_personalized_report(inputs):
        calories = float(inputs["calories"])
        calorie_target = float(inputs["daily_calorie_target"])
        if calories < 0 or calorie_target <= 0:
            raise ValueError("Calories must be non-negative and target must be positive.")

        macro_feedback = macro_feedback_chain.invoke(
            {
                "protein": inputs["protein"],
                "carbs": inputs["carbs"],
                "fat": inputs["fat"],
            }
        ).strip()
        unsupported_feedback = (
            re.search(r"\d", macro_feedback)
            or re.search(r"calor|kcal|standard daily|typical target", macro_feedback, re.I)
            or re.search(
                r"critical|critically|severe|dangerous|malnutrition|deficien|"
                r"unsustainable|seek professional|immediately|urgent",
                macro_feedback,
                re.I,
            )
        )
        if not macro_feedback or unsupported_feedback:
            macro_feedback = (
                "Qualitative macro feedback was omitted because the generated "
                "comment included unsupported targets or clinical-sounding claims."
            )

        goal = str(inputs["goal"])
        if calories == 0:
            calorie_comparison = (
                "No meals are logged today (0 kcal logged). This does not mean "
                "you consumed no food. Your personalized estimated daily target is "
                f"{calorie_target:.0f} kcal; log meals to compare today's intake with it."
            )
        else:
            difference = calories - calorie_target
            if difference > 0:
                comparison = f"{difference:.0f} kcal above"
            elif difference < 0:
                comparison = f"{abs(difference):.0f} kcal below"
            else:
                comparison = "at"
            calorie_comparison = (
                f"Calories logged today: {calories:.0f} kcal, which is "
                f"{comparison} your personalized estimated daily target of "
                f"{calorie_target:.0f} kcal."
            )

        return (
            f"Suggested goal: {goal} (informational estimate).\n\n"
            f"{calorie_comparison}\n\n"
            f"Macro feedback: {macro_feedback}\n\n"
            "Your calorie target is an approximate estimate, not medical advice."
        )

    return RunnableLambda(build_personalized_report)

if __name__ == "__main__":
    db = build_or_load_vector_store()
    if db:
        print(f"Vector store ready. Total vectors: {db._collection.count()}")
        print("\n--- Testing RAG Chain with Preferences ---")
        chain = get_recipe_recommendation_chain(db)
        
        test_inputs = {
            "question": "I have chicken, spinach, turmeric, and rice.",
            "cuisine": "Bangladeshi",
            "diet_goal": "High Protein"
        }
        
        print(f"Query: {test_inputs['question']}")
        print(f"Cuisine: {test_inputs['cuisine']} | Goal: {test_inputs['diet_goal']}")
        print("Generating response...\n")
        
        response = chain.invoke(test_inputs)
        print(f"Response:\n{response}")