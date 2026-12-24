<div align="center">

# 🥗 Nutrify

**AI nutrition assistant: log meals from photos, track macros, get recipe ideas.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-nutrifyhasan.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://nutrifyhasan.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=flat-square&logo=mysql&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6446?style=flat-square&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-8E75B2?style=flat-square&logo=googlegemini&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat-square&logo=ollama&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)

</div>

> ⚠️ Estimates are informational, not medical advice.

## ✨ Features

- 📸 Log meals from photos
- 📊 Daily macro dashboard
- 🍳 Recipe AI (RAG over `data/recipes.json`)
- 👤 Per-user accounts and meal history

## 📋 Requirements

- Python 3.10+
- MySQL server
- One AI option: OpenAI key, free [Gemini key](https://aistudio.google.com/apikey), Hugging Face token, or Ollama

## 🚀 Setup

**1. Create a virtual environment and install packages**

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Start MySQL**

- Windows: install MySQL, or start MySQL in XAMPP
- macOS: `brew install mysql && brew services start mysql`

**3. Create your `.env`**

```powershell
copy .env.example .env     # macOS/Linux: cp .env.example .env
```

**4. Edit `.env`**

| Setting | Notes |
|---|---|
| `AI_PROVIDER` | `openai`, `gemini`, `huggingface` or `ollama` |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `HF_TOKEN` | Key for your provider only |
| `MYSQL_PASSWORD` | Blank if MySQL `root` has no password (XAMPP) |

Other options are in `.env.example`. The app creates the database and tables on first start.

**5. Run**

```bash
streamlit run app.py
```

**6. Use it**

Create an account, then use the sidebar: Dashboard, Log a Meal, Recipe AI.

## 🦙 Ollama (free, local)

1. Install [Ollama](https://ollama.com/download) and start it.
2. Pull the models:
   ```bash
   ollama pull gemma3:12b
   ollama pull nomic-embed-text
   ```
   On an 8 GB machine use `gemma3:4b` and set `OLLAMA_CHAT_MODEL=gemma3:4b`.
3. In `.env`, set `AI_PROVIDER=ollama`.
4. Optional: add a `GOOGLE_API_KEY` as fallback, or set `FALLBACK_PROVIDER=none`.
5. Restart Streamlit.

## 🧪 Demo data and tests

```bash
python -m scripts.seed_presentation_demo     # demo user "nutrifyuser"
python -m unittest discover -s tests -v      # run tests
```
