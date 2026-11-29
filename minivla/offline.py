"""Offline Hugging Face hub (data rule: GPU runs download nothing). Standard library only, so it can run before
transformers / huggingface_hub are imported (they read HF_HUB_OFFLINE at import)."""
import glob
import os
import sys
import tarfile
from pathlib import Path


def use_attached_hub_cache(pattern):
    """Unpack the first /kaggle/input/**/<pattern> tar (a hub cache made by a CPU run) to /tmp/hf_cache, once, and
    point the hub there with HF_HUB_OFFLINE=1."""
    if not Path("/tmp/hf_cache").exists():
        tars = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
        if not tars:
            sys.exit(f"no /kaggle/input/**/{pattern}: is the CPU run's output attached?")
        with tarfile.open(tars[0]) as tar:
            tar.extractall("/tmp")
    os.environ["HF_HUB_CACHE"], os.environ["HF_HUB_OFFLINE"] = "/tmp/hf_cache", "1"
