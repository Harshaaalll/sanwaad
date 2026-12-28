"""Runs once per deploy: fetch the model and build the policy index.

The function's disk is read-only when it runs, and a visitor should not wait for
a 250 MB download, so both are done here and shipped in the bundle.
"""

import os
import shutil
from pathlib import Path

HERE = Path(__file__).parent
os.environ["FASTEMBED_CACHE_PATH"] = str(HERE / ".cache")

from sanwaad.rag import embedder  # noqa: E402
from sanwaad.rag.store import get_store  # noqa: E402

print(len(get_store(rebuild=True).clauses), "clauses indexed")
found = Path(embedder._get_model().model._model_dir)
# The cache holds links to blobs; the bundle needs the files themselves.
shutil.copytree(found, HERE / "model", symlinks=False, dirs_exist_ok=True)
shutil.rmtree(HERE / ".cache")
