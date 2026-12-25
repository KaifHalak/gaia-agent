"""Tests for reading attached files. Every file is made here, inside tmp_path."""

import docx
import openpyxl
import pptx
import pytest
from openpyxl.styles import PatternFill
from openpyxl.styles.colors import Color
from pptx.util import Inches

from gaia_agent import config
from gaia_agent.attachment_reader import apply_tint, read_attachment


def make_workbook(path, value, colour):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Map"
    sheet["A1"] = value
    sheet["B1"].fill = PatternFill("solid", fgColor=colour)
    workbook.create_sheet("Second")["A1"] = 7
    workbook.save(path)

    return path


def test_excel_gives_every_sheet_with_values_and_colours(tmp_path):
    path = make_workbook(tmp_path / "a.xlsx", "Start", "FF00AA00")

    text, variables, image_path = read_attachment(path)

    assert "Sheet Map\nA1='Start' | B1 fill:00AA00" in text
    assert "Sheet Second\nA1=7" in text
    assert image_path is None
    assert variables["sheets"]["Map"][0][1] == {"cell": "B1", "value": None, "color": "00AA00"}


def test_two_excel_files_give_two_different_contents(tmp_path):
    first_text = read_attachment(make_workbook(tmp_path / "a.xlsx", "one", "FF111111"))[0]
    second_text = read_attachment(make_workbook(tmp_path / "b.xlsx", "two", "FF222222"))[0]

    assert "one" in first_text and "two" not in first_text
    assert "two" in second_text and "222222" in second_text


def test_a_theme_colour_becomes_a_hex_colour(tmp_path):
    path = make_workbook(tmp_path / "a.xlsx", "x", Color(theme=4, tint=0.0))

    text = read_attachment(path)[0]
    colour = read_attachment(path)[1]["sheets"]["Map"][0][1]["color"]

    assert "str'>" not in text
    assert len(colour) == 6
    int(colour, 16)  # raises unless it is hex


def test_tint_makes_a_colour_lighter_or_darker():
    assert apply_tint("808080", 0) == "808080"
    assert apply_tint("000000", 0.5) == "808080"
    assert apply_tint("FFFFFF", -0.5) == "808080"


def test_slides_include_tables_and_grouped_shapes(tmp_path):
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(Inches(1), Inches(1), Inches(2), Inches(1)).text = "inside a group"
    table = slide.shapes.add_table(1, 2, Inches(1), Inches(3), Inches(4), Inches(1)).table
    table.cell(0, 0).text = "left"
    table.cell(0, 1).text = "right"
    presentation.slides.add_slide(presentation.slide_layouts[6])
    presentation.save(str(tmp_path / "a.pptx"))

    text = read_attachment(tmp_path / "a.pptx")[0]

    assert "--- Slide 1 ---" in text and "--- Slide 2 ---" in text
    assert "inside a group" in text
    assert "left | right" in text


def test_document_keeps_the_order_of_paragraphs_and_tables(tmp_path):
    document = docx.Document()
    document.add_paragraph("before")
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "cell"
    document.add_paragraph("after")
    document.save(str(tmp_path / "a.docx"))

    text = read_attachment(tmp_path / "a.docx")[0]

    assert text.index("before") < text.index("cell |") < text.index("after")


def test_text_file_with_a_broken_character_and_long_text(tmp_path, monkeypatch):
    path = tmp_path / "a.py"
    path.write_bytes(b"print(1)\xff")
    assert "print(1)\ufffd" in read_attachment(path)[0]

    monkeypatch.setattr(config, "MAX_ATTACHMENT_CHARACTERS", 10)
    path.write_text("y" * 50, encoding="utf-8")
    text = read_attachment(path)[0]
    assert "y" * 10 in text and "y" * 11 not in text
    assert "[cut: the file holds 50 characters" in text


def test_images_go_to_the_model_and_media_to_the_tool(tmp_path):
    text, _, image_path = read_attachment(tmp_path / "board.png")
    assert image_path == tmp_path / "board.png" and "image" in text

    for name in ["memo.mp3", "clip.mp4", "paper.pdf"]:
        text, variables, image_path = read_attachment(tmp_path / name)
        assert 'ask_media(source="attachment")' in text
        assert (variables, image_path) == ({}, None)


@pytest.mark.parametrize("name", ["broken.xlsx", "old.xls"])
def test_an_unreadable_file_gives_a_note_instead_of_a_crash(tmp_path, name):
    (tmp_path / name).write_bytes(b"not a spreadsheet")

    text, variables, _ = read_attachment(tmp_path / name)

    assert "could not be read" in text
    assert variables == {}


def test_no_file_gives_nothing():
    assert read_attachment(None) == ("", {}, None)
