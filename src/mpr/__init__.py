"""Multimodal product RAG: catalog-grounded answers from text, images, or both."""

import os
import sys

# faiss-cpu and torch wheels each ship their own OpenMP runtime; on macOS loading both
# aborts with "OMP: Error #15" unless this is set before the second one loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if sys.platform == "darwin":
    # Two OpenMP runtimes in one process are only safe single-threaded (the first version
    # of this project needed the same). Override with OMP_NUM_THREADS=4 if it is stable.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.1.0"
