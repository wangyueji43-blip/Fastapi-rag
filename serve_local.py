"""Run the paper workspace locally. Model sharing requires explicit opt-in."""

import argparse
import os
from pathlib import Path

from dotenv import dotenv_values
import uvicorn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-model", action="store_true")
    args = parser.parse_args()
    if args.shared_model:
        config = dotenv_values(Path(__file__).resolve().parents[1] / "reliable_deep_research/.env")
        fields = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
        if not all(config.get(k) for k in fields):
            parser.error("Shared model settings are incomplete")
        os.environ.update({k: config[k] for k in fields})
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    uvicorn.run("main:app", host="127.0.0.1", port=8766)
