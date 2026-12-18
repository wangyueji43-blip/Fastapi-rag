"""Build additional local indexes for four public NLP papers."""
from pathlib import Path
import json
import re
import httpx
import tempfile
import unicodedata

import pymupdf
from transformers import AutoTokenizer

from rag.embedding_service import MODEL_NAME
from rag.index_store import load_index
from scripts.build_docling_embedding import build


PAPERS = {"biobert":"1901.08746", "pubmedbert":"2007.15779",
          "scibert":"1903.10676", "specter":"2004.07180"}


def chunks_for(name, tokenizer):
    rows = []
    with pymupdf.open(f"data/papers/{name}.pdf") as pdf:
        for page in pdf:
            text = unicodedata.normalize("NFKC", page.get_text())
            text = re.sub(r"-\n(?=[a-z])", "", text)
            text = " ".join(text.split())
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
            for start in range(0, len(offsets), 92):
                window = offsets[start:start + 114]
                content = text[window[0][0]:window[-1][1]]
                rows.append(dict(chunk_id=f"p{page.number+1:02}_{start//92:02}",
                                 source=name+".pdf", pages=[page.number+1],
                                 headings=[name], text=content, embed_text=content,
                                 content_type="body"))
                if start + 114 >= len(offsets):
                    break
    return rows


if __name__ == "__main__":
    model = Path("data/models") / MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(str(model) if model.exists() else MODEL_NAME)
    parent = Path("data/collections")
    parent.mkdir(parents=True, exist_ok=True)
    for name in PAPERS:
        target = parent / name
        if target.exists():
            load_index(target)
            continue
        pdf = Path("data/papers") / f"{name}.pdf"
        if not pdf.exists():
            pdf.parent.mkdir(parents=True, exist_ok=True)
            response = httpx.get(f"https://arxiv.org/pdf/{PAPERS[name]}", follow_redirects=True, timeout=60)
            response.raise_for_status()
            with pymupdf.open(stream=response.content, filetype="pdf") as parsed:
                if not parsed.page_count:
                    raise ValueError(name)
            pdf.write_bytes(response.content)
        rows = chunks_for(name, tokenizer)
        source = Path(f"data/processed/{name}_suite.json")
        source.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            staging = Path(temp) / "index"
            build(source, staging)
            load_index(staging)
            staging.rename(target)
