import pymupdf
from qdrant_client import QdrantClient, models

pdf = pymupdf.open("data/scan_panleukopenia.pdf")
print("Текста в самом PDF, символов:", len(pdf[0].get_text()))

only_scan = models.Filter(must=[models.FieldCondition(
    key="doc", match=models.MatchValue(value="scan_panleukopenia.pdf"))])
points, _ = QdrantClient(url="http://localhost:6333").scroll(
    "chunks", scroll_filter=only_scan, limit=10)
print("Фрагментов в базе после распознавания:", len(points))
print(points[0].payload["text"][:500])
