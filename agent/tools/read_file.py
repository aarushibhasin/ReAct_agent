"""Read file tool: only allows reading from the project data folder."""
from __future__ import annotations
import os

try:
    import PyPDF2  # type: ignore[import]
except ImportError:
    PyPDF2 = None

# Resolve data directory relative to this project root (parent of 'agent')
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(_PROJECT_ROOT, "data")


def read_file(path: str) -> dict:
    """Read the contents of a file from the project data folder.

    Only files under the project's data/ directory can be read (e.g. data/notes.txt).
    Path can be given as "notes.txt", "data/notes.txt", or an absolute path that
    resolves inside data/.

    Supports plain text files and PDFs (PDFs are converted to extracted text).

    Args:
        path: Relative path from the project data folder (e.g. "notes.txt") or path including "data/".

    Returns:
        dict: {"content": "<file contents>"} or {"error": "..."} if path is not allowed or file not found.
    """
    if not path or not path.strip():
        return {"error": "No path provided."}
    path = path.strip()
    # Normalize: remove leading "data/" or "/" for relative paths
    if path.startswith("data/"):
        path = path[5:]
    elif path.startswith("data\\"):
        path = path[5:]
    if path.startswith("/"):
        path = path.lstrip("/")
    if ".." in path or path.startswith("/"):
        return {"error": "Path must be inside the project data folder."}
    full_path = os.path.normpath(os.path.join(DATA_DIR, path))
    if not os.path.abspath(full_path).startswith(os.path.abspath(DATA_DIR)):
        return {"error": "Access denied: path must be inside the project data folder."}
    if not os.path.isfile(full_path):
        return {"error": f"File not found: {path}"}

    ext = os.path.splitext(full_path)[1].lower()

    # PDF support
    if ext == ".pdf":
        if PyPDF2 is None:
            return {"error": "PyPDF2 is not installed. Run: pip install PyPDF2"}
        try:
            with open(full_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                pages_text: list[str] = []
                for page in reader.pages:
                    text = page.extract_text() or ""
                    pages_text.append(text)
            content = "\n".join(pages_text).strip()
            return {"content": content}
        except Exception as e:  # pragma: no cover - defensive
            return {"error": str(e)}

    # Fallback: treat as text file
    try:
        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return {"content": content}
    except OSError as e:
        return {"error": str(e)}
