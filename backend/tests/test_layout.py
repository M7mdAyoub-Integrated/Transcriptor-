"""Transcript layout: paragraphs, plain text, Word document."""
import io
import zipfile
from xml.etree import ElementTree

import pytest

from app import layout
from app.layout import Paragraph

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def test_a_paragraph_ends_with_the_speaker_a_pause_or_its_length():
    segments = [(0.5, 4, ["مرحبا", " كيف الحال "]), (4.5, 9, ["زين"]), (9.2, 12, ["hello"]), (12.5, 14, [" ", ""]),
                (17, 20, ["after a pause"]), (20.5, 62, ["long"]), (62.5, 70, ["past the limit"]), (70.2, 71, ["on"])]
    turns = [(0, 9.1, 7), (9.1, 100, 3)]
    assert layout.paragraphs(segments, turns) == [
        Paragraph(0.5, 1, "مرحبا كيف الحال زين"), Paragraph(9.2, 2, "hello"), Paragraph(17, 2, "after a pause long"),
        Paragraph(62.5, 2, "past the limit on")]
    assert [p.speaker for p in layout.paragraphs(segments)] == [None, None, None]  # same breaks, nobody named
    assert [p.speaker for p in layout.paragraphs(segments, [])] == [1, 1, 1]       # asked for, but one voice only
    assert len(layout.paragraphs(segments, turns, pause_seconds=0.1, paragraph_seconds=5)) == 7
    assert layout.paragraphs([], turns) == [] and layout.paragraphs([(0, 1, [""])]) == []


def test_speakers_are_numbered_in_order_of_first_speech():
    segments = [(0, 2, ["a"]), (3, 5, ["b"]), (6, 8, ["c"]), (9, 11, ["d"])]
    turns = [(0, 2.5, 4), (2.5, 5.5, 0), (5.5, 8.5, 4), (8.5, 12, 9)]
    assert [p.speaker for p in layout.paragraphs(segments, turns)] == [1, 2, 1, 3]


def test_plain_text():
    items = [Paragraph(0, 1, "مرحبا"), Paragraph(3725.9, 2, "hello there")]
    assert layout.text(items, True) == "﻿Speaker 1 [00:00:00]\r\nمرحبا\r\n\r\nSpeaker 2 [01:02:05]\r\nhello there\r\n".encode()
    assert layout.text(items) == "﻿Speaker 1\r\nمرحبا\r\n\r\nSpeaker 2\r\nhello there\r\n".encode()
    assert layout.text([Paragraph(61, None, "a"), Paragraph(70, None, "b")], True).decode() == "﻿[00:01:01]\r\na\r\n\r\n[00:01:10]\r\nb\r\n"
    assert layout.text([Paragraph(61, None, "a"), Paragraph(70, None, "b")]).decode() == "﻿a\r\n\r\nb\r\n"
    assert layout.text(items, speaker_label="المتحدث").decode().startswith("﻿المتحدث 1\r\n")


@pytest.mark.parametrize("rtl,words,pieces", [
    # a right-to-left paragraph: only Latin words run the other way; the spaces and commas around them do not
    (True, "رحنا للـ meeting البارحه.", [("رحنا للـ ", True), ("meeting", False), (" البارحه.", True)]),
    (True, "هذا ال podcast، في", [("هذا ال ", True), ("podcast", False), ("، في", True)]),
    (True, "حصلت my life purpose. عرفت", [("حصلت ", True), ("my life purpose.", False), (" عرفت", True)]),  # a phrase keeps its stop
    (True, "اشتريت iPhone 15 جديد و GPT-3.", [("اشتريت ", True), ("iPhone 15", False), (" جديد و ", True), ("GPT-3", False), (".", True)]),
    (True, "سنة 2024 كانت شكراً", [("سنة 2024 كانت شكراً", True)]),
    (True, "Speaker 1   ", [("Speaker 1", False), ("   ", True)]),
    # a left-to-right paragraph: only right-to-left words, and what lies between them, run the other way
    (False, "he said مرحبا بكم. ok 12", [("he said ", False), ("مرحبا بكم", True), (". ok 12", False)]),
    (False, "in سنة 2024 كانت شكراً we", [("in ", False), ("سنة 2024 كانت شكراً", True), (" we", False)]),
    (False, "plain English", [("plain English", False)]), (False, "", []), (True, "", []), (False, "שלום", [("שלום", True)])])
def test_pieces_follow_the_direction_of_the_paragraph(rtl, words, pieces):
    assert layout.runs(words, rtl) == pieces and "".join(p for p, _ in pieces) == words


def test_direction_follows_the_words():
    assert layout.right_to_left("رحنا للـ meeting البارحه") and layout.right_to_left("ده‌نگ و ڕه‌نگ")  # Arabic, Kurdish
    assert not layout.right_to_left("this is كلمة here") and not layout.right_to_left("12:30 ...") and not layout.right_to_left("")
    assert layout.right_to_left("مرحبا hello") and not layout.right_to_left("hello مرحبا")  # even: the first word decides


def parts(body):
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        assert z.testzip() is None
        return {name: ElementTree.fromstring(z.read(name)) for name in z.namelist()}


def test_word_document():
    items = [Paragraph(5, 1, "شنو رأيك بالـ project؟"), Paragraph(75, 2, 'R&D <b> "quoted" \x00\x0b text')]
    body = layout.docx(items, "مقابلة 3", True, "Recording length 00:02:00 · 2 speakers")
    assert body == layout.docx(items, "مقابلة 3", True, "Recording length 00:02:00 · 2 speakers")  # same input, same bytes
    doc = parts(body)
    assert list(doc)[0] == "[Content_Types].xml" and {"_rels/.rels", "word/document.xml", "word/styles.xml",
                                                      "word/_rels/document.xml.rels"} < set(doc)
    styles = {s.get(W + "styleId") for s in doc["word/styles.xml"].iter(W + "style")}
    paragraphs = list(doc["word/document.xml"].iter(W + "p"))

    def look(p):
        style = p.find(f"{W}pPr/{W}pStyle")
        assert style is None or style.get(W + "val") in styles  # every style used is defined
        runs = [(r.find(W + "t").text, r.find(f"{W}rPr/{W}rtl") is not None) for r in p.iter(W + "r")]
        return style.get(W + "val") if style is not None else None, p.find(f"{W}pPr/{W}bidi") is not None, runs

    assert [look(p) for p in paragraphs] == [
        ("Title", False, [("مقابلة 3", True)]),
        ("Note", False, [("Recording length 00:02:00 · 2 speakers", False)]),
        ("Turn", True, [("Speaker 1", False), ("   ", True), ("00:00:05", False)]),  # reads: name, gap, time, from the right
        (None, True, [("شنو رأيك بالـ ", True), ("project", False), ("؟", True)]),
        ("Turn", False, [("Speaker 2   ", False), ("00:01:15", False)]),
        (None, False, [('R&D <b> "quoted"  text', False)])]
    time = paragraphs[2].findall(W + "r")[-1].find(W + "rPr")
    assert time.find(W + "color").get(W + "val") == "6B6B6B" and time.find(W + "b").get(W + "val") == "0"
    assert all(t.get("{http://www.w3.org/XML/1998/namespace}space") == "preserve" for t in doc["word/document.xml"].iter(W + "t"))
    assert doc["word/document.xml"].find(f"{W}body")[-1].tag == W + "sectPr"  # page setup closes the body


def test_word_document_without_headings_and_mostly_arabic():
    doc = parts(layout.docx([Paragraph(0, None, "مرحبا بكم"), Paragraph(50, None, "ok")], "a", note=""))
    looks = [(p.find(f"{W}pPr/{W}pStyle") is not None, p.find(f"{W}pPr/{W}bidi") is not None) for p in doc["word/document.xml"].iter(W + "p")]
    assert looks == [(True, True), (False, True), (False, False)]  # title follows the document's main direction
