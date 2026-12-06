"""From transcribed stretches of speech to a readable transcript: paragraphs with time stamps and speaker names, as
plain text or as a Word document (written directly as WordprocessingML: no extra dependency)."""
import io
import re
import unicodedata
import zipfile
from typing import NamedTuple
from xml.sax.saxutils import escape

from . import speakers as who


class Paragraph(NamedTuple):
    start: float  # seconds from the beginning of the recording
    speaker: int | None  # 1, 2, ... in order of first speech; None when speakers were not told apart
    text: str


def paragraphs(segments, turns=None, pause_seconds=2.0, paragraph_seconds=45.0, **_):
    """[(start, end, [lines])] -> paragraphs. A new one starts when the speaker changes, after a pause, or once the
    current one has run long enough. `turns`: speaker turns from speakers.turns, or None for no speaker names."""
    out, names, last_end = [], {}, 0.0
    for start, end, lines in segments:
        text = " ".join(x.strip() for x in lines if x.strip())
        if not text:
            continue
        speaker = None if turns is None else names.setdefault(who.speaker(start, end, turns), len(names) + 1)
        p = out[-1] if out else None
        if p and p.speaker == speaker and start - last_end < pause_seconds and start - p.start < paragraph_seconds:
            out[-1] = p._replace(text=f"{p.text} {text}")
        else:
            out.append(Paragraph(start, speaker, text))
        last_end = end
    return out


def clock(seconds):
    t = int(seconds)
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def text(items, timestamps=False, speaker_label="Speaker", **_):
    """Plain text, UTF-8 with BOM and CRLF: one paragraph per line, a blank line between paragraphs, and above each
    paragraph its speaker and time when asked for. The heading is on its own line so that right-to-left text and
    left-to-right labels never share a line."""
    blocks = []
    for p in items:
        head = " ".join(([f"{speaker_label} {p.speaker}"] if p.speaker else []) + ([f"[{clock(p.start)}]"] if timestamps else []))
        blocks.append(f"{head}\r\n{p.text}" if head else p.text)
    return ("\ufeff" + "\r\n\r\n".join(blocks) + "\r\n").encode("utf-8")


# ---- Word document

INVALID = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")  # not allowed in XML 1.0
TIME = '<w:b w:val="0"/><w:bCs w:val="0"/><w:color w:val="6B6B6B"/><w:sz w:val="20"/><w:szCs w:val="20"/>'
NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
PACKAGE = "http://schemas.openxmlformats.org/package/2006"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml"
PARTS = {
    "[Content_Types].xml": f'<Types xmlns="{PACKAGE}/content-types">'
    f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    f'<Default Extension="xml" ContentType="application/xml"/>'
    f'<Override PartName="/word/document.xml" ContentType="{WORD}.document.main+xml"/>'
    f'<Override PartName="/word/styles.xml" ContentType="{WORD}.styles+xml"/></Types>',
    "_rels/.rels": f'<Relationships xmlns="{PACKAGE}/relationships">'
    f'<Relationship Id="rId1" Type="{OFFICE}/officeDocument" Target="word/document.xml"/></Relationships>',
    "word/_rels/document.xml.rels": f'<Relationships xmlns="{PACKAGE}/relationships">'
    f'<Relationship Id="rId1" Type="{OFFICE}/styles" Target="styles.xml"/></Relationships>',
    # Calibri for Latin letters, Arial for Arabic ones (both are on every Windows PC); Arabic a size larger.
    "word/styles.xml": f"<w:styles {NS}><w:docDefaults><w:rPrDefault><w:rPr>"
    '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Arial"/><w:sz w:val="22"/><w:szCs w:val="24"/>'
    '<w:lang w:val="en-US" w:eastAsia="en-US" w:bidi="ar-IQ"/></w:rPr></w:rPrDefault>'
    '<w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="300" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
    '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
    '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
    '<w:qFormat/><w:pPr><w:spacing w:after="60"/></w:pPr><w:rPr><w:b/><w:bCs/><w:sz w:val="36"/><w:szCs w:val="36"/></w:rPr></w:style>'
    '<w:style w:type="paragraph" w:customStyle="1" w:styleId="Note"><w:name w:val="Note"/><w:basedOn w:val="Normal"/>'
    '<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="240"/></w:pPr>'
    '<w:rPr><w:color w:val="6B6B6B"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style>'
    '<w:style w:type="paragraph" w:customStyle="1" w:styleId="Turn"><w:name w:val="Turn"/><w:basedOn w:val="Normal"/>'
    '<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="40"/></w:pPr>'
    "<w:rPr><w:b/><w:bCs/></w:rPr></w:style></w:styles>",
}


def right_to_left(words):
    """Is the text mostly in a right-to-left script (Arabic, Kurdish in Arabic letters, Persian, Hebrew...)?
    When the two kinds of words are even, the first word decides."""
    rtl, ltr, first = 0, 0, None
    for word in words.split():
        kinds = {unicodedata.bidirectional(c) for c in word if c.isalpha()}  # letters only: "project؟" is English
        right, left = bool(kinds & {"R", "AL"}), "L" in kinds and not kinds & {"R", "AL"}
        rtl, ltr = rtl + right, ltr + left
        if first is None and (right or left):
            first = right
    return rtl > ltr or (rtl == ltr and bool(first))


KIND = {"R": "R", "AL": "R", "L": "L", "NSM": "M", "EN": "D", "AN": "D"}


def runs(words, rtl=False):
    """-> [(piece, flag it right-to-left)] for a paragraph that reads right-to-left (rtl) or left-to-right.

    Word lays out each piece in the direction it is flagged with, spaces and punctuation included (seen: a space
    left in an unflagged piece next to an English word moved to the wrong side of it). So the pieces follow the
    Unicode bidirectional rules: in a right-to-left paragraph only the Latin words, with what lies between them and
    the digits after them, run left to right; in a left-to-right paragraph only the right-to-left words do the
    opposite. An English phrase of three words or more keeps its closing full stop."""
    kinds = "".join(KIND.get(unicodedata.bidirectional(c), "N") for c in words)
    out, pos = [], 0
    for m in re.finditer("L(?:[LMND]*[LMD])?" if rtl else "R(?:[RMND]*[RMD])?", kinds):
        end = m.end()
        if rtl and words[end:end + 1] in (".", "!", "?") and len(words[m.start():end].split()) >= 3:
            end += 1
        if m.start() > pos:
            out.append((words[pos:m.start()], rtl))
        out.append((words[m.start():end], not rtl))
        pos = end
    if pos < len(words):
        out.append((words[pos:], rtl))
    return out


def _paragraph(pieces, style=None, rtl=False):
    """pieces: [(text, run properties as XML, digits only: never flagged, so that they stay Western digits)]"""
    props = (f'<w:pStyle w:val="{style}"/>' if style else "") + ("<w:bidi/>" if rtl else "")
    body = ""
    for words, look, digits in pieces:
        words = INVALID.sub("", words)
        for piece, flag in [(words, False)] if digits else runs(words, rtl):
            how = look + ("<w:rtl/>" if flag else "")
            body += f'<w:r>{f"<w:rPr>{how}</w:rPr>" if how else ""}<w:t xml:space="preserve">{escape(piece)}</w:t></w:r>'
    return f'<w:p>{f"<w:pPr>{props}</w:pPr>" if props else ""}{body}</w:p>'


def docx(items, title, timestamps=False, note="", speaker_label="Speaker", **_):
    """A Word document: the title, an optional grey note, then every paragraph under a heading with its speaker (bold)
    and time (grey). Right-to-left paragraphs are marked as such, so Arabic reads from the right margin."""
    main = right_to_left(" ".join(p.text for p in items))
    body = [_paragraph([(title, "", False)], "Title", main)]
    if note:
        body.append(_paragraph([(note, "", False)], "Note", main))
    for p in items:
        way = right_to_left(p.text)
        head = [(f"{speaker_label} {p.speaker}" + "   " * timestamps, "", False)] if p.speaker else []
        if timestamps:
            head.append((clock(p.start), TIME, True))
        if head:
            body.append(_paragraph(head, "Turn", way))
        body.append(_paragraph([(p.text, "", False)], None, way))
    page = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
            'w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>')
    parts = dict(PARTS)
    parts["word/document.xml"] = f"<w:document {NS}><w:body>{''.join(body)}{page}</w:body></w:document>"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("[Content_Types].xml", "_rels/.rels", "word/document.xml", "word/_rels/document.xml.rels", "word/styles.xml"):
            z.writestr(zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)), (HEAD + parts[name]).encode("utf-8"), zipfile.ZIP_DEFLATED)
    return out.getvalue()
