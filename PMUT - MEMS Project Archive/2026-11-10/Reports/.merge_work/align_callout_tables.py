from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


REPORT = Path(
    r"C:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project\Reports\PMUT_Complete_Experiment_Report.docx"
)


document = Document(REPORT)
updated = 0
for table in document.tables:
    if len(table.rows) == 1 and len(table.columns) == 1:
        table_properties = table._tbl.tblPr
        table_indent = table_properties.find(qn("w:tblInd"))
        if table_indent is None:
            table_indent = OxmlElement("w:tblInd")
            table_properties.append(table_indent)
        table_indent.set(qn("w:w"), "120")
        table_indent.set(qn("w:type"), "dxa")
        updated += 1

document.save(REPORT)
print(f"Aligned {updated} single-cell callout tables with the body text.")
