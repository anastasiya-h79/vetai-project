"""Делает учебный скан: страница руководства превращается в картинку без текста."""
from pathlib import Path

import pymupdf

DATA = Path(__file__).resolve().parent.parent / "data"
with pymupdf.open(DATA / "panleukopenia.pdf") as source:
    image = source[8].get_pixmap(dpi=200).tobytes("jpeg")
    rect = source[8].rect
with pymupdf.open() as scan:
    scan.new_page(width=rect.width, height=rect.height).insert_image(rect, stream=image)
    scan.save(DATA / "scan_panleukopenia.pdf")
print("Создан data/scan_panleukopenia.pdf")
