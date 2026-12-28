import sys, uuid
from pathlib import Path
from pypdf import PdfReader
from qdrant_client import QdrantClient, models
from core.agents import EMB
from core.config import E

c = QdrantClient(url=E["QDRANT_URL"], api_key=E["QDRANT_API_KEY"], timeout=60)
if not c.collection_exists("books"):
    c.create_collection("books", vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
for path in map(Path, sys.argv[1:]):
    pts = []
    for n, page in enumerate(PdfReader(path).pages, 1):
        text = " ".join((page.extract_text() or "").split())
        for k in range(0, len(text), 1000):
            pts.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.stem}-{n}-{k}")),
                vector=models.Document(text=text[k:k + 1200], model=EMB),
                payload={"book": path.stem, "page": n, "text": text[k:k + 1200]}))
    for i in range(0, len(pts), 64):
        c.upsert("books", pts[i:i + 64])
    print(path.stem, len(pts), "chunks")
