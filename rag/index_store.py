import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data/processed/docling/index"

#计算文件 SHA-256 哈希，用来检测文件是否发生变化
def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()

#加载并校验chunk、embedding和manifest
def load_index(directory=None):
    if directory is None:
        directory = INDEX_DIR
    with (directory / "chunks.json").open(
        encoding="utf-8"
    ) as f:
        chunks = json.load(f)

    with (directory / "manifest.json").open(
        encoding="utf-8"
    ) as f:
        manifest = json.load(f)

    vectors = np.load(
        directory / "embeddings.npy",
        allow_pickle=False,
    )

    # 校验索引完整性
    if vectors.ndim != 2 or vectors.shape != (len(chunks), manifest["embedding_dim"]):
        raise ValueError("Vector shape does not match index")
    if not chunks or len(chunks) != manifest["chunk_count"]:
        raise ValueError("Invalid chunk count")
    if manifest["normalized"] is not True or manifest["text_field"] != "embed_text":
        raise ValueError("Expected normalized vectors from embed_text")

    ids = [c["chunk_id"] for c in chunks]

    if len(set(ids)) != len(ids):
        raise ValueError("存在重复Chunk ID")

    if ids != manifest["row_to_chunk_id"]:
        raise ValueError("Chunk与Embedding顺序不一致")

    if not np.isfinite(vectors).all():
        raise ValueError("Embedding包含非有限数值")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embedding没有正确归一化")

    source = Path(manifest["source_file"])

    if not source.is_absolute():
        source = ROOT / source
    if directory == INDEX_DIR and source.is_file():
        if sha256_file(source) != manifest["source_sha256"]:
            raise ValueError("源Chunk文件已发生变化")

    return chunks, vectors, manifest



def load_collection():
    """Combine prebuilt document indexes without modifying their persisted IDs."""
    from rag.embedding_service import MODEL_NAME

    directories = sorted((ROOT / "data/collections").glob("*/manifest.json"))
    chunks, vectors, manifest = load_index()
    if manifest.get("model_name") != MODEL_NAME:
        raise ValueError("Index and query embedding models differ")
    if not directories:
        return chunks, vectors, manifest

    combined = [dict(row) for row in chunks]
    matrices = [vectors]
    documents = {Path(row["source"]).stem for row in chunks}
    for path in directories:
        document = path.parent.name
        rows, matrix, meta = load_index(path.parent)
        if document in documents or len({row["source"] for row in rows}) != 1:
            raise ValueError(f"Expected one unique document per index: {document}")
        if meta["model_name"] != MODEL_NAME or matrix.shape[1] != vectors.shape[1]:
            raise ValueError(f"Incompatible embedding index: {document}")
        documents.add(document)
        matrices.append(matrix)
        for row in rows:
            combined.append(dict(row, document_id=document,
                                 chunk_id=f"{document}:{row['chunk_id']}"))
    ids = [row["chunk_id"] for row in combined]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate collection chunk ID")
    return combined, np.vstack(matrices), dict(
        manifest, chunk_count=len(ids), row_to_chunk_id=ids
    )
