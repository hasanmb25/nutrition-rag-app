import json
import os
import re
import shutil
from operator import itemgetter

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ai_models import chroma_dir, get_chat_model, get_embeddings

# Vector DB folder (one per embedding model) and the recipe source data
CHROMA_DB_DIR = chroma_dir()
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "recipes.json")

# Model name is set in config.Config.MODELS["<provider>"]["embedding"]
embeddings = get_embeddings()

def build_or_load_vector_store():
    """
    Loads recipes from JSON, chunks them optimally, attaches metadata, 
    and initializes the Chroma vector store.
    """
    # If the database already exists on disk, just load and return it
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
        # An empty folder is left over from a failed build: start again.
        print("Existing ChromaDB is empty; rebuilding it.")
        del store
        shutil.rmtree(CHROMA_DB_DIR, ignore_errors=True)

    # Otherwise, we need to ingest the data for the first time
    print(f"No existing ChromaDB found. Ingesting data from {DATA_FILE}...")
    
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Missing {DATA_FILE}. Please run the scraper first.")

    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        recipes = json.load(f)

    documents = []
    
    for recipe in recipes:
        # Combine highly relevant text for the vector search
        content = f"Title: {recipe['title']}\nIngredients: {', '.join(recipe['ingredients'])}\nInstructions: {recipe['instructions']}"
        
        # Explicit metadata tracking for precise filtering later
        metadata = {
            "title": recipe["title"],
            "calories": float(recipe["macros"]["calories"]),
            "protein": float(recipe["macros"]["protein"]),
            "carbs": float(recipe["macros"]["carbs"]),
            "fat": float(recipe["macros"]["fat"]),
            "tags": ", ".join(recipe["tags"]) 
        }
        
        documents.append(Document(page_content=content, metadata=metadata))

    # We use a larger chunk size to try and keep the whole recipe intact, 
    # but overlap helps if a very long recipe gets split.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )
    
    chunked_docs = text_splitter.split_documents(documents)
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
        # Remove the half-built folder so the next attempt starts cleanly.
        shutil.rmtree(CHROMA_DB_DIR, ignore_errors=True)
        return None

# Model names are set in config.Config.MODELS["<provider>"]["recipe"/"critique"]
llm_mini = get_chat_model("recipe", temperature=0.7)
llm_pro = get_chat_model("critique", temperature=0.3)

def format_docs(docs):
    """Helper to format retrieved documents for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def get_recipe_recommendation_chain(vector_store):
    """
    Chain A: Pantry-to-Recipe using RAG.
    Takes user ingredients, dietary preferences, and retrieves relevant recipes.
    """
    # k=3 retrieves the top 3 most relevant recipe chunks
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    
    prompt = PromptTemplate.from_template(
        "You are a helpful culinary AI. Based on the user's available ingredients, recommend a recipe and it's macros from the provided context. "
        "If they are missing a minor ingredient, suggest a smart substitution.\n\n"
        "Consider their specific preferences:\n"
        "- Cuisine Style: {cuisine}\n"
        "- Dietary Goal: {diet_goal}\n"
        "(Note: If a preference is set to 'Flexible', you have full independence to choose the best fit based purely on ingredients).\n\n"
        "Context (Available Recipes):\n{context}\n\n"
        "User's Available Ingredients/Request: {question}\n\n"
        "Recommendation:"
    )
    
    # itemgetter routes each input field to the prompt variable it fills
    rag_chain = (
        {
            "context": itemgetter("question") | retriever | format_docs, 
            "question": itemgetter("question"),
            "cuisine": itemgetter("cuisine"),
            "diet_goal": itemgetter("diet_goal")
        }
        | prompt
        | llm_mini
        | StrOutputParser()
    )
    
    return rag_chain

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

# Quick test execution block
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