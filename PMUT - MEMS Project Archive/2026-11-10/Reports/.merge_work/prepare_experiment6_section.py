from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document


def remove_leading_body_content(document: Document, start_paragraph) -> None:
    body = document._element.body
    start_element = start_paragraph._p
    for child in list(body):
        if child is start_element:
            break
        body.remove(child)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: prepare_experiment6_section.py SOURCE.docx OUTPUT.docx")

    source_path = Path(sys.argv[1]).resolve()
    output_path = Path(sys.argv[2]).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    document = Document(source_path)
    start = next(
        paragraph
        for paragraph in document.paragraphs
        if paragraph.text.strip() == "1. Research idea and motivation"
    )
    remove_leading_body_content(document, start)

    chapter = start.insert_paragraph_before(
        "7. Experiment 6 - virtual microscope implementation and M1 feasibility"
    )
    chapter.style = document.styles["Heading 1"]
    chapter.paragraph_format.page_break_before = False
    chapter.paragraph_format.keep_with_next = True

    status = start.insert_paragraph_before()
    status.style = document.styles["Normal"]
    status.paragraph_format.keep_with_next = True
    label = status.add_run("Status. ")
    label.bold = True
    status.add_run(
        "Experiment 6 implements and trains the two-stage electrical-to-DHM virtual microscope. "
        "Across the held-out M1_4V and M1_10V conditions, the dynamic phase result is 0.7243 rad "
        "circular RMSE with circular R2 = 0.7242. This is a phase-only M1 feasibility result, not "
        "evidence of device- or mode-level generalization."
    )

    current_major: int | None = None
    subsection_counts: dict[int, int] = {}
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        style_name = paragraph.style.name
        if paragraph._p is chapter._p or paragraph._p is status._p:
            continue

        if style_name == "Heading 1":
            if text == "Sources and reproducibility":
                current_major = 11
                title = text
            else:
                match = re.match(r"^(\d+)\.\s*(.+)$", text)
                if not match:
                    continue
                current_major = int(match.group(1))
                title = match.group(2)
            paragraph.text = f"7.{current_major} {title}"
            paragraph.style = document.styles["Heading 2"]
            if current_major == 1:
                paragraph.paragraph_format.page_break_before = False
            subsection_counts.setdefault(current_major, 0)
        elif style_name == "Heading 2" and current_major is not None:
            subsection_counts[current_major] = subsection_counts.get(current_major, 0) + 1
            subnumber = subsection_counts[current_major]
            clean_title = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", text)
            paragraph.text = f"7.{current_major}.{subnumber} {clean_title}"
            paragraph.style = document.styles["Heading 3"]

        if paragraph.style.name == "Caption":
            caption_match = re.match(r"^Figure\s+(\d+)\.(.*)$", paragraph.text.strip())
            if caption_match:
                old_number = int(caption_match.group(1))
                paragraph.text = f"Figure {19 + old_number}.{caption_match.group(2)}"
                paragraph.style = document.styles["Caption"]

    document.save(output_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
