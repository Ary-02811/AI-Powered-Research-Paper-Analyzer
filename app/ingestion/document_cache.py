import hashlib
import pickle

from pathlib import Path


# Persistent cache directory.
CACHE_DIR = Path("data/processed_cache")

# Increment this whenever PDF processing or chunking changes.
CACHE_VERSION = 3


def get_cache_path(pdf_bytes: bytes, filename: str) -> Path:
    """
    Generate a unique cache filename using the PDF content,
    original filename and processing version.
    """

    file_hash = hashlib.sha256(
        filename.encode("utf-8")
        + pdf_bytes
        + str(CACHE_VERSION).encode("utf-8")
    ).hexdigest()

    return CACHE_DIR / f"{file_hash}.pkl"


def load_cached_document(
    pdf_bytes: bytes,
    filename: str
):
    """
    Load previously processed PDF data from disk.

    Returns None if no compatible cached version exists.
    """

    cache_path = get_cache_path(pdf_bytes, filename)

    if not cache_path.exists():
        return None

    try:
        with cache_path.open("rb") as file:
            document_data = pickle.load(file)

        print(f"Loaded cached document: {filename}")

        return document_data

    except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError):
        print(
            f"Cache unavailable for {filename}. Reprocessing PDF."
        )
        return None


def save_cached_document(
    pdf_bytes: bytes,
    filename: str,
    document_data: dict
):
    """
    Save processed PDF data to disk for future reuse.
    """

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cache_path = get_cache_path(pdf_bytes, filename)
    temporary_path = cache_path.with_suffix(".tmp")

    with temporary_path.open("wb") as file:
        pickle.dump(
            document_data,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    temporary_path.replace(cache_path)

    print(f"Saved processed document to cache: {filename}")