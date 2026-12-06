"""Rebuild the Word file from a TXT the app produced (to look at layout changes without transcribing again).

  python scripts/lab/redoc.py runtime/lab/e2e/mixat.txt   ->  runtime/lab/e2e/mixat_new.docx"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app import layout  # noqa: E402

src = Path(sys.argv[1])
items = []
for block in src.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip().split("\n\n"):
    head, _, words = block.partition("\n")
    m = re.fullmatch(r"(?:\S+ (\d+))? ?(?:\[(\d+):(\d+):(\d+)\])?", head)
    if not words or not m:
        m, words = None, block
    start = int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4]) if m and m[2] else 0
    items.append(layout.Paragraph(start, int(m[1]) if m and m[1] else None, words))
out = src.with_name(src.stem + "_new.docx")
out.write_bytes(layout.docx(items, src.stem, True, "Recording length 00:02:35 · 1 speaker"))
print(out, len(items), "paragraphs")
