"""Build the Gemini recipe vector store ahead of deployment, resumably.

The deployed app (Streamlit Community Cloud) loads this folder instead of
embedding all recipes on its first search. The free Gemini tier only allows a
limited number of embeddings per minute and per day, so this script saves after
every batch: if it stops on a quota error, run it again later and it continues
where it left off.

    python scripts\\build_gemini_vector_store.py

The chunks are made exactly as in rag_chain.build_or_load_vector_store(), so the
app sees the same store it would have built itself.
"""

import os
import sys
import time

os.environ["AI_PROVIDER"] = "gemini"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json  # noqa: E402

from langchain_chroma import Chroma  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

import rag_chain  # noqa: E402

BATCH_SIZE = 90
PAUSE_SECONDS = 65


def build_chunks():
    """Same documents, splitter settings and title prefix as rag_chain."""
    with open(rag_chain.DATA_FILE, "r", encoding="utf-8") as file:
        recipes = json.load(file)
    documents = [
        rag_chain.Document(
            page_content=rag_chain.recipe_content(recipe),
            metadata=rag_chain.recipe_metadata(recipe),
        )
        for recipe in recipes
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        title_line = f"Title: {chunk.metadata['title']}"
        if not chunk.page_content.startswith(title_line):
            chunk.page_content = f"{title_line}\n{chunk.page_content}"
    return chunks


def main():
    chunks = build_chunks()
    ids = [f"recipe-chunk-{index:05d}" for index in range(len(chunks))]
    print(f"{len(chunks)} chunks -> {rag_chain.CHROMA_DB_DIR}")

    store = Chroma(
        persist_directory=rag_chain.CHROMA_DB_DIR,
        embedding_function=rag_chain.embeddings.inner,
    )
    done = set(store.get(include=[])["ids"])
    todo = [index for index, chunk_id in enumerate(ids) if chunk_id not in done]
    print(f"Already embedded: {len(done)}. Remaining: {len(todo)}.")

    for batch_number, start in enumerate(range(0, len(todo), BATCH_SIZE)):
        if batch_number:
            time.sleep(PAUSE_SECONDS)
        batch = todo[start:start + BATCH_SIZE]
        try:
            store.add_documents([chunks[i] for i in batch], ids=[ids[i] for i in batch])
        except Exception as error:  # quota or network error: progress so far is saved
            print(f"\nStopped: {error!r}")
            print(f"Saved {len(done) + start}/{len(ids)} chunks. Run this script again to resume.")
            sys.exit(1)
        print(f"Embedded {len(done) + start + len(batch)}/{len(ids)}", flush=True)

    print("Done. The Gemini vector store is complete.")


if __name__ == "__main__":
    main()
