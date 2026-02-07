from arxiv_model import make_sqlite_engine, get_oai_metadata_with_embedding
from sqlalchemy.orm import Session
from dotenv import load_dotenv
import numpy as np
import faiss
from item import OAIDCMetadataEx
from dataclasses import dataclass
from typing import Iterable
import json
from openai_controller import OpenAiController


@dataclass
class FaissStore:
    index: faiss.Index
    ids: list[str]                   # faiss内の順序 -> arxiv id
    metas: list[OAIDCMetadataEx]       # OAIDCMetadataなど（必要なものだけ持つ）


@dataclass
class FaissResultItem:
    id: str
    score: float
    meta: OAIDCMetadataEx


def build_faiss_store(rows: Iterable, *, use_cosine: bool = True) -> FaissStore:
    """
    rows: get_oai_metadata_with_embedding() の iterable
    use_cosine=True: 内積検索 + 正規化 = cosine類似度
    """
    ids: list[str] = []
    metas: list[OAIDCMetadataEx] = []
    vecs: list[np.ndarray] = []

    dim: int | None = None

    for r in rows:
        v = np.asarray(r.embedding, dtype=np.float32)

        if v.ndim != 1:
            raise ValueError("embedding must be 1-D vector")

        if dim is None:
            dim = int(v.shape[0])
        elif int(v.shape[0]) != dim:
            raise ValueError(f"embedding dim mismatch: {v.shape[0]} != {dim}")

        vecs.append(v)
        ids.append(r.id)
        metas.append(r)

    if dim is None or not vecs:
        raise ValueError("no embeddings found")

    X = np.stack(vecs, axis=0).astype(np.float32)  # (N, dim)

    if use_cosine:
        # cosine = L2正規化して inner product
        faiss.normalize_L2(X)
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexFlatL2(dim)

    index.add(X)
    return FaissStore(index=index, ids=ids, metas=metas)

def search_store(
    store: FaissStore,
    query_embedding: list[float],
    *,
    top_k: int = 10,
    use_cosine: bool = True,
) -> list[FaissResultItem]:
    q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)

    if use_cosine:
        faiss.normalize_L2(q)

    D, I = store.index.search(q, top_k)  # D: score, I: index
    results: list[FaissResultItem] = []

    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0:
            continue
        results.append(
            FaissResultItem(
                id=store.ids[idx],
                score=float(score),
                meta=store.metas[idx]
            )
        )
    return results

def main():
    load_dotenv()
    engine = make_sqlite_engine("arxiv.sqlite3")
    with Session(engine) as session:
        rows = get_oai_metadata_with_embedding(session, "2025-01-01", "2026-01-01")
        store = build_faiss_store(rows, use_cosine=True)

    # 例：検索クエリ文から embedding を作って検索（あなたの OpenAiController を使う想定）
    ctrl = OpenAiController()
    query_vec = ctrl.get_embeddings(["testing software quality"], model="text-embedding-3-small")[0]

    hits = search_store(store, query_vec, top_k=5, use_cosine=True)

    for h in hits:
        m = h.meta
        print(h.score, h.id, " ".join(m.titleList))

if __name__ == "__main__":
    main()
