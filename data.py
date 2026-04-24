"""
data.py — Shared text dataset
==============================
Downloads a subset of tiny-shakespeare on first run, caches it locally,
and returns it as a list of fixed-size text chunks.

Using only the standard library so it works in every version (v1–v5)
without extra dependencies.
"""

import os
import urllib.request

_URL        = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
_CACHE_FILE = "tiny_shakespeare.txt"

def load_texts(
    chunk_chars:  int = 256,       # characters per chunk (~64 tokens at 4 chars/token)
    subset_chars: int = 100_000,   # use only the first N characters of the file
) -> list[str]:
    """
    Return tiny-shakespeare as a list of non-overlapping text chunks.

    Args:
        chunk_chars:  Approximate number of characters per chunk.
        subset_chars: How many characters of the file to use in total.
                      Set to 0 or None to use the entire file (~1 M chars).

    Returns:
        A list of strings, each of length chunk_chars (the last chunk may be
        shorter and is dropped if it is less than half the target size).
    """
    if not os.path.exists(_CACHE_FILE):
        print(f"Downloading tiny-shakespeare → '{_CACHE_FILE}' ...")
        urllib.request.urlretrieve(_URL, _CACHE_FILE)
        print("Done.")

    with open(_CACHE_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    if subset_chars:
        text = text[:subset_chars]

    chunks = [text[i : i + chunk_chars] for i in range(0, len(text), chunk_chars)]

    # Drop the trailing chunk if it is too short to be a useful training example.
    if len(chunks) > 1 and len(chunks[-1]) < chunk_chars // 2:
        chunks = chunks[:-1]

    return chunks
