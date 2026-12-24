# Nutrify

Streamlit nutrition assistant. Log meals from photos, track daily macros, and get recipe ideas from your ingredients.

**Live demo:** https://nutrifyhasan.streamlit.app/

> Estimates are informational, not medical advice.

## Features

- Log meals from photos
- Daily macro dashboard
- Recipe AI (RAG over `data/recipes.json`)
- Per-user accounts and meal history

## Run locally

Needs Python 3.10+, MySQL, and one AI option (OpenAI, [Gemini](https://aistudio.google.com/apikey), Hugging Face, or Ollama).

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env
streamlit run app.py
```

Edit `.env`:

| Setting | Notes |
|---|---|
| `AI_PROVIDER` | `openai`, `gemini`, `huggingface` or `ollama` |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `HF_TOKEN` | Key for your provider only |
| `MYSQL_PASSWORD` | Blank if MySQL `root` has no password (XAMPP) |

The app creates the database and tables on first start. Other options are in `.env.example`.

## Ollama (free, local)

```bash
ollama pull gemma3:12b
ollama pull nomic-embed-text
```

Set `AI_PROVIDER=ollama` in `.env`, then restart Streamlit.

## Demo data and tests

```bash
python -m scripts.seed_presentation_demo
python -m unittest discover -s tests -v
```
