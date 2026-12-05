"""
Interactive terminal chat over the documents ingested by ingest.py.

For each question you type:
1. Embed the question locally with sentence-transformers (same model as ingest.py)
2. Retrieve the most relevant chunks from the local Chroma vector store, dropping
   any above the distance cutoff (no chunks left = no call to Claude)
3. Send those chunks + your question to Claude
4. Stream and print Claude's answer

Run:
    python chat.py                    # normal chat
    python chat.py --show-chunks      # also print each retrieved chunk's source + distance
    python chat.py --max-distance 1.4 # override the relevance cutoff
"""

import argparse
import os
import sys


def _use_hf_offline_if_cached() -> None:
    """Skip Hugging Face's online update check when the embedding model is
    already cached (saves startup time). Must run before sentence_transformers
    is imported, because huggingface_hub reads HF_HUB_OFFLINE at import time.
    On a fresh machine the model isn't cached, so it can still be downloaded."""
    hub_cache = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")),
        "hub",
    )
    if os.path.isdir(os.path.join(hub_cache, "models--sentence-transformers--all-MiniLM-L6-v2")):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


_use_hf_offline_if_cached()

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CLAUDE_MODEL = "claude-sonnet-4-6"
TOP_K = 4  # how many chunks to retrieve per question
MAX_TOKENS = 1024

# Relevance cutoff on Chroma's L2 distance (lower = more similar). Chunks farther
# than this are dropped; if none are left, Claude isn't called at all.
# Picked from a 10-question test: the top chunk for in-scope questions scored
# 0.73-1.36, for out-of-scope questions 1.64-1.88. 1.5 sits in the middle of
# that gap. Re-check it if you change the docs, chunk size or embedding model.
MAX_DISTANCE = 1.5

SYSTEM_PROMPT = """You are a helpful assistant answering questions using ONLY the \
provided context, which was retrieved from the user's own documents.

Rules:
- Base your answer strictly on the context below. Do not use outside knowledge.
- If the context doesn't contain enough information to answer, say so plainly \
instead of guessing.
- Cite which source file(s) you drew from when relevant, using the source names \
given in the context.
- Be concise and direct."""


def load_api_key() -> None:
    """Load ANTHROPIC_API_KEY from the environment or a local .env file, and
    give clear setup instructions if it's still missing."""
    load_dotenv()  # picks up a .env file in the project root, if present

    if os.environ.get("ANTHROPIC_API_KEY"):
        return

    print(
        "ANTHROPIC_API_KEY is not set.\n\n"
        "This script expects it to already be available as an environment "
        "variable, or in a .env file in the project root.\n\n"
        "To set it for this project, create a file named '.env' next to this "
        "script containing:\n\n"
        "    ANTHROPIC_API_KEY=your-api-key-here\n\n"
        "(.env is already listed in .gitignore, so it won't be committed.)\n",
        file=sys.stderr,
    )
    raise SystemExit(1)


def format_context(results) -> str:
    """Turn Chroma query results into a numbered, source-labeled context block."""
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    parts = []
    for i, (text, meta) in enumerate(zip(documents, metadatas), start=1):
        source = meta.get("source", "unknown")
        parts.append(f"[{i}] (source: {source})\n{text}")

    return "\n\n---\n\n".join(parts)


def print_chunks(results, max_distance: float) -> None:
    """Print each retrieved chunk's source file and distance, marking dropped ones."""
    print("Retrieved chunks:")
    for i, (chunk_id, distance) in enumerate(
        zip(results["ids"][0], results["distances"][0]), start=1
    ):
        status = "kept" if distance <= max_distance else "dropped (above cutoff)"
        print(f"  [{i}] {chunk_id}  distance={distance:.3f}  {status}")
    print()


def filter_by_distance(results, max_distance: float):
    """Keep only chunks within max_distance, in the same shape Chroma returns."""
    keep = [i for i, d in enumerate(results["distances"][0]) if d <= max_distance]
    return {
        key: [[results[key][0][i] for i in keep]]
        for key in ("ids", "documents", "metadatas", "distances")
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with your documents.")
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="print each retrieved chunk's source file and distance before the answer",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=MAX_DISTANCE,
        help=f"drop chunks with L2 distance above this (default: {MAX_DISTANCE})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_api_key()

    if not os.path.isdir(CHROMA_DIR):
        raise SystemExit(
            f"No vector store found at '{CHROMA_DIR}/'. Run 'python ingest.py' first."
        )

    print(f"Loading embedding model '{EMBEDDING_MODEL}'...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_collection(COLLECTION_NAME)

    anthropic_client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    print(f"Ready. {collection.count()} chunks loaded. Ask a question (Ctrl+C to quit).\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not question:
            continue

        query_embedding = embedder.encode([question]).tolist()
        results = collection.query(query_embeddings=query_embedding, n_results=TOP_K)

        if args.show_chunks:
            print_chunks(results, args.max_distance)

        results = filter_by_distance(results, args.max_distance)

        if not results["documents"][0]:
            print("Claude: I couldn't find any relevant content in the knowledge base.\n")
            continue

        context = format_context(results)
        user_message = f"Context:\n\n{context}\n\nQuestion: {question}"

        print("Claude: ", end="", flush=True)
        with anthropic_client.messages.stream(
            model=CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
