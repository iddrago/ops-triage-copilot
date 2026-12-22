import json
from pathlib import Path
from qdrant_client import QdrantClient,models
from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

JSONL_PATH = Path("data/issues_corpus.jsonl")
QDRANT_PATH = "data/qdrant_local"
COLLECTION_NAME = "github_issues"

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "BAAI/bge-reranker-base"

class HybridRetriever:
    def __init__(self, path : str = QDRANT_PATH):
        self.client = QdrantClient(path=path)
        self.dense_encoder = TextEmbedding(model_name=DENSE_MODEL)
        self.sparse_encoder = SparseTextEmbedding(model_name=SPARSE_MODEL)
        self.reranker = TextCrossEncoder(model_name=RERANK_MODEL)

    def build_index(self, jsonl_path: Path = JSONL_PATH):
        records = [json.loads(line) for line in open(jsonl_path, encoding="utf-8")]
        if not records : 
            raise ValueError("Corpus is empty. Run src/ingest_github.py first .")

        if self.client.collection_exists(COLLECTION_NAME):
            self.client.delete_collection(COLLECTION_NAME)

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(size=384, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

        texts = [r["text"] for r in records]
        print(f"Encoding {len(texts)} issues (dense + BM25 sparse)...")
        dense_vecs = list(self.dense_encoder.embed(texts))
        sparse_vecs = list(self.sparse_encoder.embed(texts))

        points = []
        for idx,rec in enumerate(records):
            sp = sparse_vecs[idx]
            points.append(
                models.PointStruct(
                    id=rec["id"],
                    vector={
                        "dense": dense_vecs[idx].tolist(),
                        "bm25": models.SparseVector(
                            indices=sp.indices.tolist(),
                            values=sp.values.tolist(),
                        ),
                    },
                    payload=rec,
                )
            )

        self.client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Indexed {len(points)} issues into Qdrant ({QDRANT_PATH}).")

    def search(
            self,
            query: str,
            top_k: int=5,
            prefetch_limit: int=15,
            min_rerank_score: float = -2.0,
    ) -> list[dict]:
        q_dense = next(self.dense_encoder.embed([query])).tolist()
        q_sparse = next(self.sparse_encoder.embed([query]))

        fused = self.client.query_points(
            collection_name=COLLECTION_NAME ,
            prefetch=[
                models.Prefetch(query=q_dense, using="dense", limit=prefetch_limit),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=q_sparse.indices.tolist(),
                        values=q_sparse.values.tolist()
                    ),
                    using="bm25",
                    limit=prefetch_limit,
                ),
            ],
            query= models.FusionQuery(fusion=models.Fusion.RRF),
            limit=prefetch_limit,
            with_payload=True,
        )

        candidates = [hit.payload for hit in fused.points]
        if not candidates:
            return []

        passages = [c["text"] for c in candidates]
        scores = list(self.reranker.rerank(query,passages))

        ranked = sorted(
            zip(candidates,scores),
            key=lambda pair: pair[1],
            reverse=True,
        )

        results = []
        for doc, score in ranked[:top_k]:
            if score < min_rerank_score:
                continue
            results.append(
                {
                    "issue_number": doc["id"],
                    "title": doc["title"],
                    "labels": doc["labels"],
                    "url": doc["url"],
                    "rerank_score": round(float(score), 3),
                    "snippet": doc["text"][:1800],
                }
            )
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    try:
        retriever.build_index()

        test_query = "checkpoint state persistence error with sqlite or postgres"
        print(f"\nTest Query: '{test_query}'\n")
        for res in retriever.search(test_query, top_k=3):
            print(f"[Issue #{res['issue_number']}] (score={res['rerank_score']}) {res['title']}")
    finally:
        retriever.client.close()

