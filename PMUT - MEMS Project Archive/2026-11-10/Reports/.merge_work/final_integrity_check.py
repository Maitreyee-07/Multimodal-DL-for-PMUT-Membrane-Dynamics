import re
import zipfile
from pathlib import Path

from docx import Document


REPORT = Path(
    r"C:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project\Reports\PMUT_Complete_Experiment_Report.docx"
)


with zipfile.ZipFile(REPORT) as package:
    corrupt_member = package.testzip()
    if corrupt_member is not None:
        raise RuntimeError(f"Corrupt DOCX package member: {corrupt_member}")
    package_names = set(package.namelist())
    if "word/document.xml" not in package_names or "[Content_Types].xml" not in package_names:
        raise RuntimeError("DOCX package is missing required parts")

document = Document(REPORT)
full_text = "\n".join(paragraph.text for paragraph in document.paragraphs)

required_phrases = (
    "7. Experiment 6 - virtual microscope implementation and M1 feasibility",
    "0.7243 rad circular RMSE",
    "circular R2 = 0.7242",
    "7.6 Original and predicted phase maps",
)
for phrase in required_phrases:
    if phrase not in full_text:
        raise RuntimeError(f"Required integrated content is missing: {phrase}")

for marker in ("{{", "}}", "<<", ">>", "[PLACEHOLDER]", "TODO", "TBD"):
    if marker in full_text:
        raise RuntimeError(f"Unresolved placeholder marker found: {marker}")

figure_numbers = []
for paragraph in document.paragraphs:
    match = re.match(r"^Figure\s+(\d+)\.", paragraph.text.strip())
    if match:
        figure_numbers.append(int(match.group(1)))

if figure_numbers != list(range(1, 24)):
    raise RuntimeError(f"Unexpected figure numbering: {figure_numbers}")
if len(document.inline_shapes) != 23:
    raise RuntimeError(f"Expected 23 inline images, found {len(document.inline_shapes)}")
if len(document.tables) != 20:
    raise RuntimeError(f"Expected 20 tables, found {len(document.tables)}")

print(
    f"Integrity OK: {len(document.paragraphs)} paragraphs, {len(document.tables)} tables, "
    f"{len(document.inline_shapes)} images, Figures 1-23, {REPORT.stat().st_size} bytes."
)
