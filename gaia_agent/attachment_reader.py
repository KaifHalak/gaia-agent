"""
Reads the file that is attached to a question, with plain code.

The content goes straight into the task, so the agent does not need a tool for it, and nothing
is ever saved and reused for another question. What plain code cannot read (sound, video, PDF)
is left to the ask_media tool.
"""

import colorsys
from pathlib import Path
from xml.etree import ElementTree

from gaia_agent import config


# =====================================================================
# Settings
# =====================================================================

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
MEDIA_EXTENSIONS = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4", ".mov", ".pdf")
EXCEL_EXTENSIONS = (".xlsx", ".xlsm")
OLD_EXCEL_EXTENSION = ".xls"

IMAGE_NOTE = "The image is attached."
MEDIA_NOTE = 'A file ({extension}) is attached. Ask about it with ask_media(source="attachment").'
FILE_NOTE = "The attached file ({extension}) holds:\n{content}"
SHEETS_NOTE = (
    "In Python the same content is ready as sheets[sheet_name][row][column], "
    'a dict with "cell", "value" and "color".'
)
CUT_NOTE = "[cut: the file holds {total} characters, only the first {shown} are shown]"
UNREADABLE_NOTE = "A file ({extension}) is attached, but it could not be read: {reason}"

THEME_NAMESPACE = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
# Excel counts theme colours as light 1, dark 1, light 2, dark 2. The theme file lists
# dark before light, so these positions have to be swapped.
THEME_ORDER = [1, 0, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11]
UNKNOWN_COLOUR = "unknown"


# =====================================================================
# Spreadsheets
# =====================================================================

def read_theme_colours(workbook):
    """Returns the theme colours of a workbook as 6-digit hex texts, in Excel's order."""
    if not workbook.loaded_theme:
        return []

    theme = ElementTree.fromstring(workbook.loaded_theme)
    colour_scheme = theme.find(".//a:clrScheme", THEME_NAMESPACE)

    listed_colours = []
    for entry in colour_scheme:
        colour = entry[0]
        # A system colour (ie "window text") keeps its last real value in "lastClr".
        listed_colours.append(colour.get("lastClr") or colour.get("val"))

    return [listed_colours[position] for position in THEME_ORDER]


def apply_tint(hex_colour, tint):
    """Make a colour lighter (tint above 0) or darker (below 0), the way Excel does it.

    Returns:
        The new colour as a 6-digit hex text.
    """
    red = int(hex_colour[0:2], 16) / 255
    green = int(hex_colour[2:4], 16) / 255
    blue = int(hex_colour[4:6], 16) / 255

    # HLS = hue, lightness, saturation. The tint only changes the lightness.
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    if tint < 0:
        lightness = lightness * (1 + tint)
    else:
        lightness = lightness * (1 - tint) + tint
    channels = colorsys.hls_to_rgb(hue, lightness, saturation)

    return "".join(f"{round(channel * 255):02X}" for channel in channels)


def find_fill_colour(cell, theme_colours):
    """Returns the fill colour of a cell as a 6-digit hex text, or None without a fill."""
    from openpyxl.styles.colors import COLOR_INDEX

    # A gradient fill has no fill_type, and is skipped.
    if getattr(cell.fill, "fill_type", None) is None:
        return None

    colour = cell.fill.fgColor

    # A colour is stored in one of three ways. Reading "rgb" of the other two gives an error
    # text instead of a colour, so we look at the type first.
    if colour.type == "rgb" and isinstance(colour.rgb, str):
        return colour.rgb[-6:]  # the first two of the 8 characters are the transparency
    if colour.type == "theme" and colour.theme < len(theme_colours):
        return apply_tint(theme_colours[colour.theme], colour.tint)
    if colour.type == "indexed" and colour.indexed < len(COLOR_INDEX):
        return COLOR_INDEX[colour.indexed][-6:]

    return UNKNOWN_COLOUR


def describe_sheet(sheet_name, rows):
    """Returns the text of one sheet. Empty cells without a colour are left out."""
    lines = [f"Sheet {sheet_name}"]
    for row in rows:
        shown_cells = []
        for cell in row:
            if cell["value"] is None and cell["color"] is None:
                continue

            description = cell["cell"]
            if isinstance(cell["value"], str):
                description += f"={cell['value']!r}"
            elif cell["value"] is not None:
                description += f"={cell['value']}"
            if cell["color"] is not None:
                description += f" fill:{cell['color']}"
            shown_cells.append(description)

        if shown_cells:
            lines.append(" | ".join(shown_cells))

    return "\n".join(lines)


def read_excel(path):
    """Read every sheet of an .xlsx or .xlsm file.

    Returns:
        A dict of sheet name -> list of rows, each a list of {"cell", "value", "color"}.
    """
    import openpyxl

    # data_only gives the result of a formula, not the formula itself.
    workbook = openpyxl.load_workbook(path, data_only=True)
    theme_colours = read_theme_colours(workbook)

    sheets = {}
    for sheet in workbook.worksheets:
        rows = []
        for row in sheet.iter_rows():
            cells = []
            for cell in row:
                cells.append({
                    "cell": cell.coordinate,
                    "value": cell.value,
                    "color": find_fill_colour(cell, theme_colours),
                })
            rows.append(cells)
        sheets[sheet.title] = rows

    return sheets


def read_old_excel(path):
    """Read an old .xls file, which needs pandas and xlrd. Colours are not read.

    Returns:
        The same shape as read_excel.
    """
    import pandas
    from openpyxl.utils import get_column_letter

    tables = pandas.read_excel(path, sheet_name=None, header=None)

    sheets = {}
    for sheet_name, table_df in tables.items():
        rows = []
        for row_number, values in enumerate(table_df.itertuples(index=False), start=1):
            cells = []
            for column_number, value in enumerate(values, start=1):
                if pandas.isna(value):
                    value = None
                coordinate = f"{get_column_letter(column_number)}{row_number}"
                cells.append({"cell": coordinate, "value": value, "color": None})
            rows.append(cells)
        sheets[sheet_name] = rows

    return sheets


# =====================================================================
# Slides and documents
# =====================================================================

def describe_table(table):
    """Returns one line per row of a Word or PowerPoint table."""
    return [" | ".join(cell.text for cell in row.cells) for row in table.rows]


def describe_shapes(shapes):
    """Returns the lines of text of some slide shapes, including tables and grouped shapes."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    lines = []
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            lines += describe_shapes(shape.shapes)
        elif shape.has_text_frame:
            lines.append(shape.text_frame.text)
        elif getattr(shape, "has_table", False):
            lines += describe_table(shape.table)

    return lines


def read_slides(path):
    """Returns the text of a .pptx file, slide by slide."""
    import pptx

    parts = []
    slides = pptx.Presentation(str(path)).slides
    for slide_number, slide in enumerate(slides, start=1):
        lines = describe_shapes(slide.shapes)
        parts.append(f"--- Slide {slide_number} ---\n" + "\n".join(lines))

    return "\n".join(parts)


def read_document(path):
    """Returns the paragraphs and tables of a .docx file, in the order of the document."""
    import docx
    from docx.table import Table

    lines = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            lines += describe_table(block)
        elif block.text.strip():
            lines.append(block.text)

    return "\n".join(lines)


# =====================================================================
# Reading any attachment
# =====================================================================

def cut_long_text(text):
    """Returns the text (str), cut with a note when it is too long for the task."""
    limit = config.MAX_ATTACHMENT_CHARACTERS
    if len(text) <= limit:
        return text

    return text[:limit] + "\n" + CUT_NOTE.format(total=len(text), shown=limit)


def read_content(path):
    """Read a file that holds text in some form.

    Returns:
        content: the text of the file (str)
        variables: what Python code may use (dict), empty except for spreadsheets
    """
    extension = path.suffix.lower()

    if extension in EXCEL_EXTENSIONS or extension == OLD_EXCEL_EXTENSION:
        if extension == OLD_EXCEL_EXTENSION:
            sheets = read_old_excel(path)
        else:
            sheets = read_excel(path)

        descriptions = [describe_sheet(name, rows) for name, rows in sheets.items()]
        return "\n\n".join(descriptions), {"sheets": sheets}

    if extension == ".pptx":
        return read_slides(path), {}
    if extension == ".docx":
        return read_document(path), {}

    # errors="replace" shows a placeholder for a broken character instead of crashing.
    return path.read_text(encoding="utf-8", errors="replace"), {}


def read_attachment(path):
    """Read the file of a question.

    path is None when the question has no file.

    Returns:
        task_text: what to add to the task (str)
        variables: what to hand to Python (dict)
        image_path: the image to show the model (Path), or None
    """
    if path is None:
        return "", {}, None

    path = Path(path)
    extension = path.suffix.lower()

    if extension in IMAGE_EXTENSIONS:
        return IMAGE_NOTE, {}, path
    if extension in MEDIA_EXTENSIONS:
        return MEDIA_NOTE.format(extension=extension), {}, None

    # A damaged file, or a missing library, must not stop the attempt.
    try:
        content, variables = read_content(path)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        return UNREADABLE_NOTE.format(extension=extension, reason=reason), {}, None

    task_text = FILE_NOTE.format(extension=extension, content=cut_long_text(content))
    if variables:
        task_text += "\n\n" + SHEETS_NOTE

    return task_text, variables, None
