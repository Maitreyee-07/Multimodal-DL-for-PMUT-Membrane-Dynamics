from __future__ import annotations

import os
import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


REPORT = Path(
    r"C:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project\Reports\PMUT_Complete_Experiment_Report.docx"
)
TEMP_REPORT = REPORT.with_name(REPORT.stem + ".cleanup.tmp.docx")


def direct_num_pr(paragraph):
    p_pr = paragraph._p.pPr
    return None if p_pr is None else p_pr.numPr


def effective_num_values(paragraph):
    """Return (num_id, ilvl), including numbering inherited from the style."""
    num_pr = direct_num_pr(paragraph)
    if num_pr is None and paragraph.style is not None:
        style_p_pr = paragraph.style.element.pPr
        num_pr = None if style_p_pr is None else style_p_pr.numPr
    if num_pr is None or num_pr.numId is None:
        return None
    num_id = int(num_pr.numId.val)
    ilvl = int(num_pr.ilvl.val) if num_pr.ilvl is not None else 0
    return num_id, ilvl


def remove_direct_numbering(paragraph):
    p_pr = paragraph._p.pPr
    if p_pr is not None and p_pr.numPr is not None:
        p_pr.remove(p_pr.numPr)


def set_direct_numbering(paragraph, num_id: int, ilvl: int):
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = p_pr.numPr
    if num_pr is None:
        num_pr = OxmlElement("w:numPr")
        p_pr.append(num_pr)

    ilvl_el = num_pr.find(qn("w:ilvl"))
    if ilvl_el is None:
        ilvl_el = OxmlElement("w:ilvl")
        num_pr.insert(0, ilvl_el)
    ilvl_el.set(qn("w:val"), str(ilvl))

    num_id_el = num_pr.find(qn("w:numId"))
    if num_id_el is None:
        num_id_el = OxmlElement("w:numId")
        num_pr.append(num_id_el)
    num_id_el.set(qn("w:val"), str(num_id))


def numbering_maps(numbering):
    num_to_abstract: dict[int, int] = {}
    abstract_formats: dict[tuple[int, int], str] = {}

    for num in numbering.findall(qn("w:num")):
        num_id = int(num.get(qn("w:numId")))
        abstract_ref = num.find(qn("w:abstractNumId"))
        if abstract_ref is not None:
            num_to_abstract[num_id] = int(abstract_ref.get(qn("w:val")))

    for abstract in numbering.findall(qn("w:abstractNum")):
        abstract_id = int(abstract.get(qn("w:abstractNumId")))
        for lvl in abstract.findall(qn("w:lvl")):
            ilvl = int(lvl.get(qn("w:ilvl"), "0"))
            num_fmt = lvl.find(qn("w:numFmt"))
            if num_fmt is not None:
                abstract_formats[(abstract_id, ilvl)] = num_fmt.get(qn("w:val"), "")

    return num_to_abstract, abstract_formats


def add_restarting_num(numbering, abstract_id: int, ilvl: int, next_num_id: int):
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(next_num_id))

    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), str(abstract_id))
    num.append(abstract_ref)

    lvl_override = OxmlElement("w:lvlOverride")
    lvl_override.set(qn("w:ilvl"), str(ilvl))
    start_override = OxmlElement("w:startOverride")
    start_override.set(qn("w:val"), "1")
    lvl_override.append(start_override)
    num.append(lvl_override)

    numbering.append(num)
    return next_num_id


def remove_manual_prefix(paragraph):
    pattern = re.compile(r"^\s*\d+\.\s+")
    for run in paragraph.runs:
        if run.text:
            updated = pattern.sub("", run.text, count=1)
            if updated != run.text:
                run.text = updated
            return


def remove_page_break_before_heading(document, heading_prefix: str):
    paragraphs = document.paragraphs
    target_index = next(
        i for i, p in enumerate(paragraphs) if p.text.strip().startswith(heading_prefix)
    )
    target = paragraphs[target_index]
    target.paragraph_format.page_break_before = False

    previous = target._p.getprevious()
    if previous is None or previous.tag != qn("w:p"):
        return False

    has_page_break = any(
        br.get(qn("w:type"), "textWrapping") == "page"
        for br in previous.iter(qn("w:br"))
    )
    has_text = any((text.text or "").strip() for text in previous.iter(qn("w:t")))
    if has_page_break and not has_text:
        previous.getparent().remove(previous)
        return True
    return False


def main():
    document = Document(REPORT)

    # Clean the manually typed numbers from the Report map so Word owns the numbering.
    in_report_map = False
    report_map_heading = None
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if paragraph.style is not None and paragraph.style.name == "Heading 1":
            if text == "Report map":
                in_report_map = True
                report_map_heading = paragraph
                continue
            if in_report_map:
                in_report_map = False
        if in_report_map and text:
            remove_manual_prefix(paragraph)

    if report_map_heading is None:
        raise RuntimeError("Could not find the Report map heading")
    report_map_heading.paragraph_format.page_break_before = True

    removed_break = remove_page_break_before_heading(document, "7. Experiment 6")

    numbering = document.part.numbering_part.element
    num_to_abstract, abstract_formats = numbering_maps(numbering)
    existing_num_ids = [int(num.get(qn("w:numId"))) for num in numbering.findall(qn("w:num"))]
    next_num_id = max(existing_num_ids, default=0) + 1

    active_block = None
    restarted_blocks = 0
    cleared_empty_items = 0

    for paragraph in document.paragraphs:
        values = effective_num_values(paragraph)
        if values is None:
            active_block = None
            continue

        num_id, ilvl = values
        abstract_id = num_to_abstract.get(num_id)
        num_format = abstract_formats.get((abstract_id, ilvl), "")
        if num_format != "decimal":
            active_block = None
            continue

        if not paragraph.text.strip():
            remove_direct_numbering(paragraph)
            active_block = None
            cleared_empty_items += 1
            continue

        block_signature = (abstract_id, ilvl)
        if active_block is None or active_block[0] != block_signature:
            assigned_num_id = add_restarting_num(
                numbering, abstract_id, ilvl, next_num_id
            )
            next_num_id += 1
            restarted_blocks += 1
            active_block = (block_signature, assigned_num_id)

        set_direct_numbering(paragraph, active_block[1], ilvl)

    document.save(TEMP_REPORT)
    os.replace(TEMP_REPORT, REPORT)
    print(
        f"Cleaned {REPORT.name}: restarted {restarted_blocks} decimal-list blocks, "
        f"cleared {cleared_empty_items} empty numbered paragraphs, "
        f"removed_exp6_page_break={removed_break}."
    )


if __name__ == "__main__":
    main()
