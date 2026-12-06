"""Write the project's terms into transcripts the app has already made, as the documents and settings are now,
without transcribing again. For when a document is added to the folder `project` or `prefer` is changed. Rare
letter forms ("ٱ", "ڨ") are written the usual way as well, as the app does since round 9; that part assumes an
Arabic transcript (the app itself leaves the clips of other languages alone).

  python scripts/lab/reterm.py transcripts [--check]     every <name>.txt with a <name>.docx beside it

Each text file is first read back and written again unchanged; only if that reproduces it byte for byte (and the Word
file's text likewise) are the two files rewritten, so nothing but the terms and those letters can change. --check
stops before writing. Prints numbers only, never words."""
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app import layout, project  # noqa: E402
from app.config import engine_config  # noqa: E402
from app.transcription import familiar  # noqa: E402

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def items(text):
    """Paragraphs of a text file the app wrote, and whether they carry times."""
    out, timed = [], False
    for block in text.replace("\r\n", "\n").strip("\n").split("\n\n"):
        head, _, words = block.partition("\n")
        m = re.fullmatch(r"(?:\S+ (\d+))? ?(?:\[(\d+):(\d+):(\d+)\])?", head) if words else None
        if not m:
            m, words = None, block
        timed = timed or bool(m and m[2])
        out.append(layout.Paragraph(int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4]) if m and m[2] else 0,
                                    int(m[1]) if m and m[1] else None, words))
    return out, timed


def body(data):
    """document.xml of a Word file, as bytes or from a path."""
    with zipfile.ZipFile(data) as z:
        return z.read("word/document.xml")


def styled(xml, style):
    for p in ElementTree.fromstring(xml).iter(W + "p"):
        found = p.find(f"{W}pPr/{W}pStyle")
        if found is not None and found.get(W + "val") == style:
            return "".join(t.text or "" for t in p.iter(W + "t"))
    return ""


def main():
    folder, check = ROOT / sys.argv[1], "--check" in sys.argv
    cfg = engine_config()
    terms, style = project.load(cfg), cfg.get("layout") or {}
    if terms is None:
        sys.exit("no project documents")
    for n, txt in enumerate(sorted(folder.glob("*.txt")), 1):
        word = txt.with_suffix(".docx")
        if not word.exists():
            continue
        old = txt.read_bytes()
        paragraphs, timed = items(old.decode("utf-8-sig"))
        xml = body(word)
        title, note = styled(xml, "Title"), styled(xml, "Note")
        import io
        same = layout.text(paragraphs, timed, **style) == old \
            and body(io.BytesIO(layout.docx(paragraphs, title, timed, note, **style))) == xml
        new = [layout.Paragraph(p.start, p.speaker, familiar(terms.apply(p.text))) for p in paragraphs]
        changed = sum(a.text != b.text for a, b in zip(paragraphs, new))
        named = sum(terms.apply(p.text) != p.text for p in paragraphs)
        latin = sum(len(re.findall(r"[A-Za-z]+", p.text)) for p in new) - sum(len(re.findall(r"[A-Za-z]+", p.text)) for p in paragraphs)
        print(f"file {n}: {len(paragraphs)} paragraphs, read back exactly: {same}, paragraphs changed: {changed} "
              f"({named} by the terms), Latin-letter words gained: {latin}", flush=True)
        if same and changed and not check:
            txt.write_bytes(layout.text(new, timed, **style))
            word.write_bytes(layout.docx(new, title, timed, note, **style))


if __name__ == "__main__":
    main()
