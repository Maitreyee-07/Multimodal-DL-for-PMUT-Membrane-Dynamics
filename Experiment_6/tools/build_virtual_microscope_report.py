from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


HERE = Path(__file__).resolve()
EXPERIMENT_DIR = HERE.parents[1]
PROJECT_DIR = EXPERIMENT_DIR.parent
RUN_DIR = EXPERIMENT_DIR / "Output" / "m1_two_stage_v1"
WORK_DIR = EXPERIMENT_DIR / ".report_work"
OUTPUT_PATH = EXPERIMENT_DIR / "Virtual_Microscope_Idea_and_Experimentation.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
NAVY = "0B2545"
MUTED = "5B6573"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
PALE = "F7F9FC"
WHITE = "FFFFFF"
GREEN = "2E7D5B"
GOLD = "9A6A00"
RED = "9B1C1C"


def rgb(hex_value: str) -> RGBColor:
    return RGBColor.from_string(hex_value)


def set_run_font(
    run,
    *,
    name: str = "Calibri",
    size: float | None = None,
    color: str | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = rgb(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def configure_styles(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = rgb("222222")
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    settings = {
        "Heading 1": (16, BLUE, 16, 8),
        "Heading 2": (13, BLUE, 12, 6),
        "Heading 3": (12, DARK_BLUE, 8, 4),
    }
    for style_name, (size, color, before, after) in settings.items():
        style = document.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = rgb(color)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True

    caption = document.styles["Caption"]
    caption.font.name = "Calibri"
    caption._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    caption.font.size = Pt(9)
    caption.font.italic = True
    caption.font.color.rgb = rgb(MUTED)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(8)
    caption.paragraph_format.keep_together = True

    for style_name in ("List Bullet", "List Number"):
        style = document.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(11)
        style.paragraph_format.left_indent = Inches(0.5)
        style.paragraph_format.first_line_indent = Inches(-0.25)
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.line_spacing = 1.167


def configure_page(document: Document) -> None:
    for section in document.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
        section.top_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.header_distance = Inches(0.492)
        section.footer_distance = Inches(0.492)


def add_page_field(paragraph) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for element in (begin, instruction, separate, text, end):
        run._r.append(element)


def configure_header_footer(document: Document) -> None:
    for section in document.sections:
        header = section.header
        paragraph = header.paragraphs[0]
        paragraph.clear()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.tab_stops.add_tab_stop(
            Inches(6.5), alignment=WD_ALIGN_PARAGRAPH.RIGHT
        )
        left = paragraph.add_run("PMUT Virtual Microscope")
        set_run_font(left, size=9, color=MUTED, bold=True)
        right = paragraph.add_run("\tTechnical Report | Experiment 6")
        set_run_font(right, size=9, color=MUTED)

        footer = section.footer
        footer_paragraph = footer.paragraphs[0]
        footer_paragraph.clear()
        footer_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer_paragraph.paragraph_format.space_before = Pt(0)
        prefix = footer_paragraph.add_run("Experiment 6  |  Page ")
        set_run_font(prefix, size=9, color=MUTED)
        add_page_field(footer_paragraph)


def create_numbering(document: Document, *, numbered: bool) -> int:
    numbering = document.part.numbering_part.element
    existing_abstract = [
        int(item.get(qn("w:abstractNumId")))
        for item in numbering.findall(qn("w:abstractNum"))
    ]
    abstract_id = max(existing_abstract, default=-1) + 1
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    level.append(start)
    number_format = OxmlElement("w:numFmt")
    number_format.set(qn("w:val"), "decimal" if numbered else "bullet")
    level.append(number_format)
    level_text = OxmlElement("w:lvlText")
    level_text.set(qn("w:val"), "%1." if numbered else "•")
    level.append(level_text)
    justification = OxmlElement("w:lvlJc")
    justification.set(qn("w:val"), "left")
    level.append(justification)
    ppr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "720")
    tabs.append(tab)
    ppr.append(tabs)
    indentation = OxmlElement("w:ind")
    indentation.set(qn("w:left"), "720")
    indentation.set(qn("w:hanging"), "360")
    ppr.append(indentation)
    level.append(ppr)
    if not numbered:
        rpr = OxmlElement("w:rPr")
        fonts = OxmlElement("w:rFonts")
        fonts.set(qn("w:ascii"), "Arial")
        fonts.set(qn("w:hAnsi"), "Arial")
        rpr.append(fonts)
        level.append(rpr)
    abstract.append(level)
    # OOXML requires abstract numbering definitions to precede concrete w:num
    # instances. Insert before Word's first existing w:num so the definition is
    # resolved consistently by both Word and LibreOffice/PDF renderers.
    first_num = numbering.find(qn("w:num"))
    if first_num is None:
        numbering.append(abstract)
    else:
        numbering.insert(list(numbering).index(first_num), abstract)

    existing_num = [
        int(item.get(qn("w:numId"))) for item in numbering.findall(qn("w:num"))
    ]
    num_id = max(existing_num, default=0) + 1
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), str(abstract_id))
    num.append(abstract_ref)
    numbering.append(num)
    return num_id


def add_list_item(document: Document, text: str, num_id: int):
    paragraph = document.add_paragraph(style="Normal")
    ppr = paragraph._p.get_or_add_pPr()
    num_pr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num_pr.append(ilvl)
    num_id_element = OxmlElement("w:numId")
    num_id_element.set(qn("w:val"), str(num_id))
    num_pr.append(num_id_element)
    ppr.append(num_pr)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.08
    paragraph.add_run(text)
    return paragraph


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    tr_pr.append(cant_split)


def set_cell_margins(cell, *, top: int = 80, start: int = 120, bottom: int = 80, end: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def set_table_geometry(table, widths: list[int], *, indent: int = 120) -> None:
    total = sum(widths)
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    width = tbl_pr.first_child_found_in("w:tblW")
    if width is None:
        width = OxmlElement("w:tblW")
        tbl_pr.append(width)
    width.set(qn("w:w"), str(total))
    width.set(qn("w:type"), "dxa")
    table_indent = tbl_pr.first_child_found_in("w:tblInd")
    if table_indent is None:
        table_indent = OxmlElement("w:tblInd")
        tbl_pr.append(table_indent)
    table_indent.set(qn("w:w"), str(indent))
    table_indent.set(qn("w:type"), "dxa")
    layout = tbl_pr.first_child_found_in("w:tblLayout")
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for item_width in widths:
        column = OxmlElement("w:gridCol")
        column.set(qn("w:w"), str(item_width))
        grid.append(column)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            cell_width = tc_pr.first_child_found_in("w:tcW")
            if cell_width is None:
                cell_width = OxmlElement("w:tcW")
                tc_pr.append(cell_width)
            cell_width.set(qn("w:w"), str(widths[index]))
            cell_width.set(qn("w:type"), "dxa")
            cell.width = Inches(widths[index] / 1440)
            set_cell_margins(cell)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.first_child_found_in("w:shd")
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def add_data_table(
    document: Document,
    headers: list[str],
    rows: list[list[str]],
    widths: list[int],
    *,
    alignments: list[str] | None = None,
) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_geometry(table, widths)
    header_row = table.rows[0]
    prevent_row_split(header_row)
    set_repeat_table_header(header_row)
    for index, header in enumerate(headers):
        cell = header_row.cells[index]
        shade_cell(cell, LIGHT_GRAY)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(header)
        set_run_font(run, size=9.5, color=NAVY, bold=True)

    for values in rows:
        row = table.add_row()
        prevent_row_split(row)
        for index, value in enumerate(values):
            cell = row.cells[index]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            if alignments:
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER
                    if alignments[index] == "center"
                    else WD_ALIGN_PARAGRAPH.LEFT
                )
            run = paragraph.add_run(str(value))
            set_run_font(run, size=9.5, color="222222")
    after = document.add_paragraph()
    after.paragraph_format.space_after = Pt(2)


def add_callout(document: Document, label: str, text: str, *, fill: str = LIGHT_BLUE) -> None:
    table = document.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [9360], indent=180)
    cell = table.cell(0, 0)
    prevent_row_split(table.rows[0])
    shade_cell(cell, fill)
    set_cell_margins(cell, top=140, bottom=140, start=180, end=180)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    label_run = paragraph.add_run(f"{label}: ")
    set_run_font(label_run, size=10.5, color=NAVY, bold=True)
    text_run = paragraph.add_run(text)
    set_run_font(text_run, size=10.5, color="222222")
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)


def add_formula(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), PALE)
    paragraph._p.get_or_add_pPr().append(shading)
    run = paragraph.add_run(text)
    set_run_font(run, name="Cambria Math", size=10.5, color=NAVY)


def add_picture_with_alt(
    document: Document,
    image_path: Path,
    *,
    width_inches: float,
    alt_text: str,
    caption: str,
) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    inline_shape = run.add_picture(str(image_path), width=Inches(width_inches))
    doc_pr = inline_shape._inline.docPr
    doc_pr.set("descr", alt_text)
    doc_pr.set("title", caption)
    caption_paragraph = document.add_paragraph(caption, style="Caption")
    caption_paragraph.paragraph_format.keep_with_next = False


def add_title_block(document: Document) -> None:
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(14)

    kicker = document.add_paragraph()
    kicker.paragraph_format.space_after = Pt(4)
    run = kicker.add_run("TECHNICAL RESEARCH REPORT")
    set_run_font(run, size=10, color=BLUE, bold=True)

    title = document.add_paragraph()
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(5)
    title.paragraph_format.keep_with_next = True
    run = title.add_run("Virtual Microscope for PMUTs")
    set_run_font(run, size=27, color=NAVY, bold=True)

    subtitle = document.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(18)
    subtitle.paragraph_format.keep_with_next = True
    run = subtitle.add_run(
        "Two-stage electrical-to-DHM phase reconstruction: concept, implementation, and M1 feasibility experiment"
    )
    set_run_font(run, size=14, color=MUTED)

    metadata = [
        ("Project", "PMUT - MEMS Project"),
        ("Experiment", "Experiment 6 (built from Experiment 5 preprocessing)"),
        ("Dataset", "Dataset 1, M1, 1-10 V"),
        ("Status", "Phase-only feasibility prototype"),
        ("Prepared", "29 August 2026"),
    ]
    for label, value in metadata:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(2)
        label_run = paragraph.add_run(f"{label}: ")
        set_run_font(label_run, size=10.5, color=NAVY, bold=True)
        value_run = paragraph.add_run(value)
        set_run_font(value_run, size=10.5, color="333333")

    document.add_paragraph()
    add_callout(
        document,
        "Key result",
        "The two-stage model generated held-out M1 dynamic phase maps with an aggregate test circular RMSE of 0.7243 rad and circular R2 of 0.7242. The result demonstrates a working software and feasibility path, not generalization beyond the ten available M1 conditions.",
    )


def pil_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / font_name
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill: str) -> None:
    left, top, right, bottom = box
    lines = text.split("\n")
    heights = []
    widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    total_height = sum(heights) + 8 * (len(lines) - 1)
    y = top + (bottom - top - total_height) / 2
    for line, width, height in zip(lines, widths, heights):
        x = left + (right - left - width) / 2
        draw.text((x, y), line, font=font, fill=fill)
        y += height + 8


def draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = "#2E74B5") -> None:
    draw.line((start, end), fill=color, width=6)
    x2, y2 = end
    x1, y1 = start
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        points = [(x2, y2), (x2 - 18 * direction, y2 - 12), (x2 - 18 * direction, y2 + 12)]
    else:
        direction = 1 if y2 > y1 else -1
        points = [(x2, y2), (x2 - 12, y2 - 18 * direction), (x2 + 12, y2 - 18 * direction)]
    draw.polygon(points, fill=color)


def create_architecture_image(path: Path) -> None:
    image = Image.new("RGB", (1800, 1020), "white")
    draw = ImageDraw.Draw(image)
    title_font = pil_font(36, bold=True)
    heading_font = pil_font(29, bold=True)
    body_font = pil_font(23)
    small_font = pil_font(20)
    draw.text((70, 35), "Two-stage virtual microscope architecture", font=title_font, fill="#0B2545")

    draw.rounded_rectangle((55, 105, 1745, 470), radius=24, fill="#F7F9FC", outline="#B9C9DA", width=4)
    draw.text((90, 132), "STAGE 1 - CROSS-MODAL ALIGNMENT", font=heading_font, fill="#2E74B5")
    boxes = [
        ((95, 220, 370, 355), "Processed X/Y sweep\n+ metadata", "#E8EEF5"),
        ((470, 220, 740, 355), "Electrical encoder\n1D CNN + MLP", "#DCEAF7"),
        ((1060, 220, 1330, 355), "DHM encoder\n2D CNN", "#E7F1EA"),
        ((1430, 220, 1705, 355), "Measured H=3 maps\n6 x 100 x 100", "#EAF3ED"),
    ]
    for box, text, fill in boxes:
        draw.rounded_rectangle(box, radius=18, fill=fill, outline="#6E879F", width=3)
        draw_centered_text(draw, box, text, body_font, "#172B3A")
    draw_arrow(draw, (370, 288), (470, 288))
    draw_arrow(draw, (1430, 288), (1330, 288))
    draw_arrow(draw, (740, 288), (875, 288))
    draw_arrow(draw, (1060, 288), (925, 288))
    draw.rounded_rectangle((835, 212, 1100 - 40, 365), radius=18, fill="#FFF4D8", outline="#B58B2A", width=3)
    draw_centered_text(
        draw,
        (835, 212, 1060, 365),
        "Shared latent\nze ~ zd\ncontrastive + pair loss",
        small_font,
        "#5C4300",
    )
    draw.text((575, 390), "DHM latent is also decoded to reconstruct the target maps.", font=small_font, fill="#5B6573")

    draw.rounded_rectangle((55, 515, 1745, 950), radius=24, fill="#F7F9FC", outline="#B9C9DA", width=4)
    draw.text((90, 542), "STAGE 2 - ELECTRICAL-TO-PHASE RECONSTRUCTION", font=heading_font, fill="#2E74B5")
    stage2_boxes = [
        ((95, 660, 365, 795), "New electrical\nmeasurement", "#E8EEF5"),
        ((445, 660, 715, 795), "Stage-1 electrical\nencoder", "#DCEAF7"),
        ((795, 660, 1065, 795), "Spatial decoder\n48D -> 6 maps", "#EAF3ED"),
        ((1145, 660, 1415, 795), "Harmonic renderer\nat requested theta", "#F4EAF7"),
        ((1495, 660, 1710, 795), "Predicted\ndynamic phase", "#FDEDEB"),
    ]
    for box, text, fill in stage2_boxes:
        draw.rounded_rectangle(box, radius=18, fill=fill, outline="#6E879F", width=3)
        draw_centered_text(draw, box, text, body_font, "#172B3A")
    for start, end in [((365, 727), (445, 727)), ((715, 727), (795, 727)), ((1065, 727), (1145, 727)), ((1415, 727), (1495, 727))]:
        draw_arrow(draw, start, end)
    draw.text(
        (450, 850),
        "Virtual Microscope Consistency Loss = coefficient + circular phase + spatial gradient + latent alignment + cross-modal consistency",
        font=small_font,
        fill="#5B6573",
    )
    image.save(path, quality=95)


def create_training_curves(path: Path, history: dict[str, list[dict[str, float]]]) -> None:
    image = Image.new("RGB", (1600, 680), "white")
    draw = ImageDraw.Draw(image)
    title_font = pil_font(34, bold=True)
    label_font = pil_font(21)
    small_font = pil_font(18)
    draw.text((60, 28), "Validation-based training history", font=title_font, fill="#0B2545")

    panels = [
        ("Stage 1: alignment + DHM reconstruction", history["stage1"], (75, 115, 765, 595)),
        ("Stage 2: electrical-to-phase reconstruction", history["stage2"], (850, 115, 1540, 595)),
    ]
    for title, rows, box in panels:
        left, top, right, bottom = box
        plot_left, plot_top, plot_right, plot_bottom = left + 70, top + 55, right - 20, bottom - 55
        draw.text((left, top), title, font=label_font, fill="#2E74B5")
        train = [float(row["train_total"]) for row in rows]
        validation = [float(row["validation_total"]) for row in rows]
        minimum = min(train + validation)
        maximum = max(train + validation)
        span = max(maximum - minimum, 1e-8)

        draw.line((plot_left, plot_top, plot_left, plot_bottom), fill="#687888", width=2)
        draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill="#687888", width=2)
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = plot_bottom - fraction * (plot_bottom - plot_top)
            value = minimum + fraction * span
            draw.line((plot_left, y, plot_right, y), fill="#E4E8EC", width=1)
            draw.text((left, y - 10), f"{value:.2f}", font=small_font, fill="#687888")

        def points(values: list[float]) -> list[tuple[float, float]]:
            count = max(len(values) - 1, 1)
            return [
                (
                    plot_left + index / count * (plot_right - plot_left),
                    plot_bottom - (value - minimum) / span * (plot_bottom - plot_top),
                )
                for index, value in enumerate(values)
            ]

        draw.line(points(train), fill="#2E74B5", width=4, joint="curve")
        draw.line(points(validation), fill="#D07A26", width=4, joint="curve")
        draw.text((plot_left, plot_bottom + 12), "1", font=small_font, fill="#687888")
        draw.text((plot_right - 45, plot_bottom + 12), str(len(rows)), font=small_font, fill="#687888")
        draw.text((plot_left + 190, plot_bottom + 12), "Epoch", font=small_font, fill="#687888")
        best_index = min(range(len(validation)), key=lambda i: validation[i])
        best_point = points(validation)[best_index]
        draw.ellipse((best_point[0] - 7, best_point[1] - 7, best_point[0] + 7, best_point[1] + 7), fill="#D07A26")
        draw.text(
            (plot_left + 10, plot_top + 10),
            f"Best validation epoch: {best_index + 1}",
            font=small_font,
            fill="#5B6573",
        )

    draw.line((510, 635, 555, 635), fill="#2E74B5", width=5)
    draw.text((565, 622), "Train", font=small_font, fill="#222222")
    draw.line((720, 635, 765, 635), fill="#D07A26", width=5)
    draw.text((775, 622), "Validation", font=small_font, fill="#222222")
    image.save(path, quality=95)


def add_sources_section(document: Document) -> None:
    heading = document.add_heading("Sources and reproducibility", level=1)
    heading.paragraph_format.page_break_before = True
    paragraph = document.add_paragraph(
        "This report was assembled from the checked Experiment 5 and Experiment 6 artifacts listed below. All results are local run outputs; no external performance claims are used."
    )
    paragraph.paragraph_format.keep_with_next = True
    sources = [
        "Experiment_5/spec.md - original electrical-to-DHM target representation and preprocessing specification.",
        "Experiment_5/EXPERIMENT_5_RUN_SUMMARY.md - preprocessing results and the earlier ridge/diffusion feasibility baseline.",
        "Experiment_6/README.md - implemented two-stage pipeline and reproduction commands.",
        "Experiment_6/virtual_microscope/ - data loader, encoders, decoder, losses, metrics, training, and visualization code.",
        "Experiment_6/Output/m1_two_stage_v1/metrics.json - machine-readable result source of truth.",
        "Experiment_6/Output/m1_two_stage_v1/training_history.json - epoch-level training and validation losses.",
        "Experiment_6/Output/m1_two_stage_v1/predictions/ - held-out prediction arrays.",
    ]
    bullet_id = create_numbering(document, numbered=False)
    for source in sources:
        add_list_item(document, source, bullet_id)


def build_document() -> Path:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RUN_DIR / "metrics.json").read_text(encoding="utf-8"))
    history = json.loads((RUN_DIR / "training_history.json").read_text(encoding="utf-8"))
    architecture_path = WORK_DIR / "two_stage_architecture.png"
    curves_path = WORK_DIR / "training_curves.png"
    create_architecture_image(architecture_path)
    create_training_curves(curves_path, history)

    document = Document()
    document.core_properties.title = "Virtual Microscope for PMUTs"
    document.core_properties.subject = "Two-stage electrical-to-DHM phase reconstruction"
    document.core_properties.author = "PMUT MEMS Project"
    document.core_properties.keywords = "PMUT, DHM, virtual microscope, phase reconstruction, electrical data"
    configure_styles(document)
    configure_page(document)
    configure_header_footer(document)
    bullet_id = create_numbering(document, numbered=False)
    numbered_id = create_numbering(document, numbered=True)

    add_title_block(document)

    heading = document.add_heading("Executive summary", level=1)
    heading.paragraph_format.page_break_before = True
    document.add_paragraph(
        "The virtual microscope is a two-stage learning system that estimates a PMUT's spatial dynamic phase response from processed electrical measurements. Stage 1 learns a shared representation between the electrical sweep and the complete DHM vibration response. Stage 2 decodes the electrical representation into six harmonic coefficient maps and reconstructs the phase map at any requested vibration angle."
    )
    document.add_paragraph(
        "The implementation uses the ten currently available Dataset 1/M1 voltage conditions. Six complete acquisitions are used for training, two for validation, and two for testing. Frames from the same acquisition never cross split boundaries, and all normalization statistics are fitted on training acquisitions only."
    )
    for item in [
        "The final model contains 301,198 parameters and operates on the processed 2 x 512 electrical X/Y sweep plus measured metadata.",
        "The target is an H=3 representation with six 100 x 100 cosine/sine coefficient maps.",
        "The aggregate test result is 0.7243 rad circular RMSE with circular R2 = 0.7242.",
        "Performance is stronger at M1/4 V than at M1/10 V, and the near-zero M1/1 V validation response remains difficult.",
        "Only dynamic phase is predicted. Optical intensity/amplitude and static DC phase are outside the present dataset and model.",
    ]:
        add_list_item(document, item, bullet_id)

    heading = document.add_heading("1. Research idea and motivation", level=1)
    heading.paragraph_format.page_break_before = True
    document.add_paragraph(
        "A conventional digital holographic microscope directly measures spatial phase and optical intensity. The proposed virtual microscope asks whether the PMUT's electrical response contains enough information to estimate the corresponding spatial vibration pattern after learning from paired electrical and DHM acquisitions. If successful, the trained model could provide rapid phase-map estimates from electrical measurements while the physical DHM remains the calibration and ground-truth instrument."
    )
    add_callout(
        document,
        "Central hypothesis",
        "Electrical and DHM measurements are two observations of the same driven PMUT state. A model can learn a shared state representation and then decode the electrical representation into a spatial dynamic phase response.",
    )

    document.add_heading("Why two stages", level=2)
    for item in [
        "Cross-modal alignment gives the electrical encoder a direct learning target before it must generate tens of thousands of spatial values.",
        "The DHM encoder summarizes the complete periodic response instead of treating individual frames as unrelated images.",
        "The learned DHM encoder can be reused during Stage 2 as a consistency check on generated maps.",
        "An ablation against direct one-stage reconstruction can test whether alignment actually helps.",
    ]:
        add_list_item(document, item, bullet_id)

    document.add_heading("Relationship to Experiment 5", level=2)
    document.add_paragraph(
        "Experiment 5 established the DHM reader, circular repetition averaging, H=3 harmonic target, processed electrical inputs, acquisition-level splitting, and ridge/latent-diffusion baselines. Its two-condition test circular RMSE was 0.930 rad for ridge and 0.904 rad for latent diffusion, with no decisive diffusion advantage. Experiment 6 therefore adds explicit cross-modal alignment and uses a smaller deterministic decoder better matched to the ten-condition M1 subset."
    )

    document.add_heading("2. Data model and scientific constraints", level=1)
    document.add_heading("One acquisition is one independent sample", level=2)
    document.add_paragraph(
        "Each voltage condition contains one processed electrical response and one complete DHM phase-resolved cycle. The 193 source DHM frames at a voltage are correlated views of the same vibration cycle; they are not 193 independent electrical-to-DHM examples. Treating them as independent would create pseudo-replication and train/test leakage."
    )
    add_callout(
        document,
        "Phase query constraint",
        "A single electrical sweep cannot produce different individual DHM frames unless the requested stroboscopic phase angle is supplied. The implemented model instead predicts harmonic coefficients for the complete cycle and renders any requested angle afterward.",
        fill="FFF7E6",
    )

    document.add_heading("Inputs and targets", level=2)
    add_data_table(
        document,
        ["Component", "Implemented representation"],
        [
            ["Electrical sweep", "Mean processed X/Y quadrature sweep on a common 512-point frequency grid"],
            ["Electrical metadata", "Voltage, drive frequency, response at drive, phase, peak frequency/response, apparent Q, and repeat variation"],
            ["DHM phase target", "Six H=3 coefficient maps: C1, S1, C2, S2, C3, S3 at 100 x 100 resolution"],
            ["Measured cycle", "64 phase positions reconstructed from three repetitions after circular preprocessing"],
            ["Unavailable target", "Matched optical intensity/amplitude maps; no intensity model is trained"],
        ],
        [2400, 6960],
        alignments=["left", "left"],
    )

    document.add_heading("Meaning of amplitude", level=2)
    document.add_paragraph(
        "Mechanical vibration amplitude and DHM optical amplitude/intensity are different quantities. Mechanical amplitude can be derived from predicted phase harmonics after validating the phase-to-displacement calibration. Optical intensity/amplitude is a separate measured modality and requires its own matched target maps and output head."
    )

    document.add_heading("DHM data needed for the next phase", level=2)
    for item in [
        "True stroboscopic phase positions or timestamps for every acquisition.",
        "Registered reference phase and intensity maps, plus the applied crop and transform.",
        "A validated membrane/valid-pixel mask for region-weighted losses and metrics.",
        "Independent repeat acquisitions and acquisition quality flags.",
        "Pixel scale, wavelength, and a verified phase-to-displacement calibration.",
        "Matched optical intensity/amplitude cycles before an intensity output head is introduced.",
    ]:
        add_list_item(document, item, bullet_id)

    heading = document.add_heading("3. Two-stage method", level=1)
    heading.paragraph_format.page_break_before = True
    add_picture_with_alt(
        document,
        architecture_path,
        width_inches=6.35,
        alt_text="Flow diagram showing Stage 1 electrical and DHM encoders aligned in a shared latent space, followed by Stage 2 electrical encoding, spatial decoding, harmonic rendering, and predicted dynamic phase.",
        caption="Figure 1. Implemented two-stage virtual microscope architecture.",
    )

    document.add_heading("Stage 1: cross-modal alignment", level=2)
    document.add_paragraph(
        "The electrical encoder uses a small 1D CNN, pooling, and an MLP to encode the full X/Y sweep and metadata. The DHM encoder uses a small 2D CNN to encode all six harmonic maps. The decoder reconstructs the DHM target from the DHM latent while pairwise and contrastive losses align the electrical and DHM latents."
    )
    add_formula(
        document,
        "L_stage1 = L_reconstruction + 0.10 L_gradient + 0.35 L_latent_alignment + 0.20 L_contrastive"
    )
    document.add_paragraph(
        "Positive pairs are electrical and DHM data from the same acquisition condition. Other acquisitions in the batch are comparison candidates. True repetitions of the same physical condition should be treated as multiple positives when they become available."
    )

    document.add_heading("Stage 2: phase-map reconstruction", level=2)
    document.add_paragraph(
        "The trained electrical encoder feeds a spatial decoder that outputs C/S coefficient maps for three harmonics. The DHM encoder is frozen and re-encodes the generated maps, allowing the model to check whether a prediction remains consistent with the electrical state that generated it."
    )
    add_formula(
        document,
        "delta_phi_hat(x,y,theta) = sum_h [ C_hat_h(x,y) cos(h theta) + S_hat_h(x,y) sin(h theta) ]"
    )
    add_formula(
        document,
        "L_VM = L_coefficient + 0.50 L_circular + 0.08 L_complex_gradient + 0.15 L_latent + 0.10 L_cross_modal"
    )

    document.add_heading("Loss interpretation", level=2)
    loss_rows = [
        ["Coefficient", "Robust normalized-map reconstruction of the six C/S targets"],
        ["Circular phase", "Compares rendered cycles using 1 - cos(predicted - target), avoiding the -pi/pi discontinuity"],
        ["Complex gradient", "Compares gradients of cos(phase) and sin(phase) to preserve spatial mode structure without false wrap edges"],
        ["Latent alignment", "Keeps the electrical latent close to the measured DHM latent"],
        ["Cross-modal", "Re-encodes predicted maps and requires their learned identity to match the electrical input"],
    ]
    add_data_table(
        document,
        ["Loss term", "Purpose"],
        loss_rows,
        [2100, 7260],
        alignments=["left", "left"],
    )

    document.add_heading("4. Implementation and training protocol", level=1)
    add_data_table(
        document,
        ["Property", "Value"],
        [
            ["Independent conditions", "10 (M1 at 1-10 V)"],
            ["Electrical tensor", "2 x 512 mean X/Y sweep plus 11 metadata values"],
            ["Target tensor", "6 x 100 x 100 H=3 coefficient maps"],
            ["Shared latent", "48 values"],
            ["Contrastive projection", "32 values"],
            ["Trainable parameters", "301,198"],
            ["Device", "CPU"],
            ["Model selection", "Minimum validation loss with early stopping"],
        ],
        [2600, 6760],
        alignments=["left", "left"],
    )

    document.add_heading("Acquisition-level split", level=2)
    add_data_table(
        document,
        ["Split", "Complete acquisition conditions"],
        [
            ["Train", "M1_2V, M1_3V, M1_5V, M1_6V, M1_8V, M1_9V"],
            ["Validation", "M1_1V, M1_7V"],
            ["Test", "M1_4V, M1_10V"],
        ],
        [1900, 7460],
        alignments=["center", "left"],
    )
    document.add_paragraph(
        "The test set is evaluated only after validation-based model selection. Every electrical, metadata, and target normalizer is fitted from the six training acquisitions."
    )

    training_heading = document.add_heading("Training sequence", level=2)
    training_heading.paragraph_format.page_break_before = True
    steps = [
        "Load paired prepared M1 electrical and DHM artifacts and validate all tensor shapes.",
        "Fit normalization on training acquisitions only.",
        "Train Stage 1 alignment and DHM reconstruction; restore the epoch with minimum validation loss.",
        "Freeze the DHM encoder and DHM projection branch.",
        "Train Stage 2 electrical-to-phase reconstruction with the Virtual Microscope Consistency Loss.",
        "Restore the best Stage 2 checkpoint, reload it strictly, and evaluate train, validation, and test conditions.",
        "Save prediction arrays and side-by-side original/predicted/error images for every held-out condition.",
    ]
    for step in steps:
        add_list_item(document, step, numbered_id)

    add_picture_with_alt(
        document,
        curves_path,
        width_inches=6.35,
        alt_text="Two line charts showing Stage 1 and Stage 2 training and validation loss. Stage 1 best validation epoch is 31 and Stage 2 best validation epoch is 171.",
        caption="Figure 2. Training and validation histories used for checkpoint selection.",
    )

    document.add_heading("5. Experimental results", level=1)
    document.add_heading("Training outcome", level=2)
    document.add_paragraph(
        "Stage 1 selected epoch 31. Stage 2 selected epoch 171 and early-stopped at epoch 216. The deterministic CPU run took approximately 166 seconds. The saved checkpoint reloads strictly, all four held-out prediction files are finite, and six automated tests pass."
    )

    document.add_heading("Cross-modal retrieval", level=2)
    retrieval = metrics["stage1_cross_modal_retrieval_accuracy"]
    final_retrieval = metrics["final_cross_modal_retrieval_accuracy"]
    add_data_table(
        document,
        ["Split", "After Stage 1", "After Stage 2"],
        [
            ["Train", f"{retrieval['train']:.3f}", f"{final_retrieval['train']:.3f}"],
            ["Validation", f"{retrieval['validation']:.3f}", f"{final_retrieval['validation']:.3f}"],
            ["Test", f"{retrieval['test']:.3f}", f"{final_retrieval['test']:.3f}"],
        ],
        [3200, 3080, 3080],
        alignments=["left", "center", "center"],
    )
    document.add_paragraph(
        "Retrieval compares the shared electrical and measured-DHM latent vectors using cosine similarity. Validation and test each contain only two candidates, so perfect held-out retrieval is a diagnostic check rather than strong statistical evidence."
    )

    document.add_heading("Aggregate map metrics", level=2)
    aggregate = metrics["aggregate_metrics"]
    aggregate_rows = []
    for split_name in ("train", "validation", "test"):
        values = aggregate[split_name]
        aggregate_rows.append(
            [
                split_name.title(),
                f"{values['coefficient_rmse_rad']:.4f}",
                f"{values['coefficient_r2']:.4f}",
                f"{values['measured_dynamic_circular_rmse_rad']:.4f}",
                f"{values['measured_dynamic_circular_r2']:.4f}",
            ]
        )
    add_data_table(
        document,
        ["Split", "Coeff. RMSE", "Coeff. R2", "Dynamic phase RMSE", "Dynamic phase R2"],
        aggregate_rows,
        [1500, 1750, 1450, 2350, 2310],
        alignments=["left", "center", "center", "center", "center"],
    )
    add_callout(
        document,
        "Primary result",
        "Across M1_4V and M1_10V, the test dynamic phase circular RMSE is 0.7243 rad and circular R2 is 0.7242.",
    )

    document.add_heading("Held-out condition metrics", level=2)
    rows = []
    for row in metrics["per_condition"]:
        if row["split"] == "train":
            continue
        rows.append(
            [
                row["condition_id"],
                row["split"],
                f"{row['measured_dynamic_circular_rmse_rad']:.4f}",
                f"{row['measured_dynamic_circular_r2']:.4f}",
                f"{row['selected_map_circular_rmse_rad']:.4f}",
                f"{row['selected_map_circular_r2']:.4f}",
            ]
        )
    add_data_table(
        document,
        ["Condition", "Split", "Cycle RMSE", "Cycle R2", "Displayed-map RMSE", "Displayed-map R2"],
        rows,
        [1450, 1350, 1450, 1300, 1950, 1860],
        alignments=["left", "center", "center", "center", "center", "center"],
    )
    document.add_paragraph(
        "Dynamic phase RMSE is circular RMSE over all pixels and phase positions. Dynamic phase R2 uses circular residuals in the R2 numerator. A negative R2 is retained rather than hidden: it means the prediction is worse than a target-mean reference for that evaluation set."
    )

    heading = document.add_heading("6. Original and predicted phase maps", level=1)
    heading.paragraph_format.page_break_before = True
    document.add_paragraph(
        "The following figures use the measured dynamic DHM phase map as ground truth. The original appears directly beside the electrical-only prediction, followed by a circular-error panel. The displayed phase position is selected independently for each acquisition as the measured frame with the largest spatial RMS response."
    )
    add_picture_with_alt(
        document,
        RUN_DIR / "comparisons" / "M1_4V_phase_comparison.png",
        width_inches=6.35,
        alt_text="M1 at 4 V test comparison with original DHM dynamic phase on the left, predicted phase in the center, and circular error on the right. Displayed-map RMSE is 0.4871 rad and R2 is 0.8968.",
        caption="Figure 3. M1_4V test prediction: displayed-map RMSE 0.4871 rad; R2 0.8968.",
    )
    add_picture_with_alt(
        document,
        RUN_DIR / "comparisons" / "M1_10V_phase_comparison.png",
        width_inches=6.35,
        alt_text="M1 at 10 V test comparison with original DHM dynamic phase on the left, predicted phase in the center, and circular error on the right. Displayed-map RMSE is 0.9529 rad and R2 is 0.6999.",
        caption="Figure 4. M1_10V test prediction: displayed-map RMSE 0.9529 rad; R2 0.6999.",
    )

    document.add_heading("Observed behavior", level=2)
    for item in [
        "M1_4V: the predicted spatial pattern closely follows the principal measured ring and central mode structure; the full-cycle R2 is 0.8730.",
        "M1_10V: the model captures the broad multi-ring response but smooths measurement artifacts and misses part of the detailed asymmetry; the full-cycle R2 is 0.6216.",
        "M1_1V validation: the measured dynamic signal is close to zero, while the model predicts a non-zero low-voltage structure. Its displayed-map R2 is -0.9970, exposing a low-signal calibration/generalization problem.",
        "M1_7V validation: the dominant structure is reconstructed well, with displayed-map R2 = 0.9170.",
    ]:
        add_list_item(document, item, bullet_id)

    heading = document.add_heading("7. Interpretation", level=1)
    heading.paragraph_format.page_break_before = True
    document.add_paragraph(
        "The implementation supports the central engineering claim at a feasibility level: the complete processed electrical measurement can condition a compact model that generates spatially coherent phase patterns for held-out M1 voltages. The cross-modal loss strengthens the shared identity during Stage 2, and the harmonic output guarantees a smooth periodic response rather than a collection of unrelated frames."
    )
    document.add_paragraph(
        "The result does not prove a universal electrical-to-optical mapping. Both test points come from one device and one mode, and the model has seen only six training voltages. The test average combines one interpolation-like condition (4 V) and one upper-end condition (10 V), which behave differently. Consequently, the reported R2 and RMSE quantify this split only."
    )

    document.add_heading("What the model has learned", level=2)
    for item in [
        "Voltage- and response-dependent scaling of the dominant M1 spatial mode.",
        "A compact shared state in which the electrical and DHM acquisitions can be matched.",
        "A low-dimensional family of M1 harmonic phase maps that can be rendered at any vibration angle.",
    ]:
        add_list_item(document, item, bullet_id)

    document.add_heading("What remains unproven", level=2)
    for item in [
        "Generalization to unseen PMUT devices, modes, resonance frequencies, and experimental sessions.",
        "Prediction of static DC phase or optical intensity/amplitude maps.",
        "Calibrated conversion from predicted phase to displacement or stress.",
        "Robust performance under frequency detuning and sweep-based Dataset 2 conditions.",
    ]:
        add_list_item(document, item, bullet_id)

    document.add_heading("8. Limitations and risks", level=1)
    limitations = [
        ["Data volume", "Ten independent M1 conditions are insufficient for a broad generalization claim."],
        ["Frequency label", "Electrical documentation uses 482.51 kHz while the DHM folder is labelled 841.52 kHz; pairing remains provisional until experimentally confirmed."],
        ["Strobe metadata", "True stroboscopic timestamps are missing, so uniform phase positions are assumed."],
        ["Registration/mask", "No validated image registration or membrane mask is available for loss weighting."],
        ["Phase target", "H=3 leaves a test representation residual of approximately 0.2234 rad against the measured dynamic cycle."],
        ["Output scope", "Only dynamic phase harmonics are predicted; static DC phase and optical intensity are not generated."],
        ["R2 sensitivity", "R2 becomes unstable for near-zero target variance, as shown by M1_1V."],
    ]
    add_data_table(
        document,
        ["Risk", "Consequence"],
        limitations,
        [2100, 7260],
        alignments=["left", "left"],
    )

    document.add_heading("9. Recommended next experiments", level=1)
    next_steps = [
        "Confirm the M1 electrical/DHM frequency label using acquisition logs or a controlled repeat measurement.",
        "Collect independent repeat acquisitions at each voltage so repeatability and uncertainty can be evaluated without pseudo-replication.",
        "Add Dataset 1 DHM folders for other modes, followed by frequency-sweep conditions and additional devices.",
        "Store true stroboscopic phase positions, reference phase/intensity maps, masks, pixel calibration, and phase-to-displacement calibration.",
        "Run grouped cross-validation and multiple seeds; report confidence intervals instead of a single two-condition test average.",
        "Train direct one-stage and metadata-only ablations to quantify the contribution of Stage 1 and of the full electrical waveform.",
        "Add an intensity head only after matched optical intensity/amplitude targets are available.",
        "Move from 100 x 100 to full resolution only after acquisition-level generalization is stable.",
    ]
    next_steps_numbered_id = create_numbering(document, numbered=True)
    for step in next_steps:
        add_list_item(document, step, next_steps_numbered_id)

    document.add_heading("10. Conclusion", level=1)
    document.add_paragraph(
        "Experiment 6 implements the virtual microscope as a real, trainable two-stage system rather than only an architectural proposal. It produces finite held-out phase predictions, saves original-versus-predicted visualizations, reports circular RMSE and R2, and follows an acquisition-level evaluation protocol. The M1 results are promising enough to justify broader data collection and controlled validation, but the present model should be treated as a phase-only feasibility prototype."
    )

    add_sources_section(document)

    document.save(OUTPUT_PATH)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(build_document())
