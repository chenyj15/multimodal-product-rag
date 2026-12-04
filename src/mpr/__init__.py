"""Multimodal product RAG: catalog-grounded answers from text, images, or both."""

import os

# faiss-cpu and torch wheels each ship their own OpenMP runtime; on macOS loading both
# aborts with "OMP: Error #15" unless this is set before the second one loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
