# Nutrify

A Streamlit nutrition assistant: log meals from photos, track daily macros, and
get recipe ideas from the ingredients you have. Each account keeps its own
profile and meal history. Estimates are informational, not medical advice.

## Requirements

- Python 3.10+
- A running MySQL server
- One AI option: OpenAI key, free [Gemini key](https://aistudio.google.com/apikey),
  Hugging Face token ("Inference Providers" permission), or free local models via Ollama

## Setup

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

MySQL: install it, or use XAMPP and start MySQL.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

MySQL on macOS: `brew install mysql && brew services start mysql`.

Then edit `.env`. Only these matter for most setups:

| Setting | Notes |
|---|---|
| `AI_PROVIDER` | `openai`, `gemini`, `huggingface` or `ollama` |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `HF_TOKEN` | Only the key for your provider |
| `MYSQL_PASSWORD` | Leave blank if MySQL `root` has no password (XAMPP default) |

Other settings (`MYSQL_HOST`, `MYSQL_USER`, `MYSQL_DATABASE`, Ollama options)
have working defaults; see `.env.example`. Model names live in `config.py`.
The app creates the database and tables on first start.

## Run

```bash
streamlit run app.py
```

Create an account, then use the sidebar: Dashboard, Log a Meal, Recipe AI.
The recipe database is built from `data/recipes.json` the first time you
generate a recipe.

## Free local models (Ollama)

1. Install [Ollama](https://ollama.com/download) and start it.
2. `ollama pull gemma3:12b` and `ollama pull nomic-embed-text`
   (on an 8 GB machine use `gemma3:4b` and set `OLLAMA_CHAT_MODEL=gemma3:4b`).
3. In `.env`: `AI_PROVIDER=ollama`, plus either a `GOOGLE_API_KEY` (fallback
   if Ollama is off) or `FALLBACK_PROVIDER=none`.

Restart Streamlit after starting Ollama.

## Demo account and tests

```bash
python -m scripts.seed_presentation_demo     # fictional "nutrifyuser" with a week of meals
python -m unittest discover -s tests -v      # tests
```

(Use `python3` on macOS if `python` is not found outside the venv.)
