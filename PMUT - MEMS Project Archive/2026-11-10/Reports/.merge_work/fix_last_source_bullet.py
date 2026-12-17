from copy import deepcopy
from pathlib import Path

from docx import Document


REPORT = Path(
    r"C:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project\Reports\PMUT_Complete_Experiment_Report.docx"
)
TARGET = "Experiment_6/Output/m1_two_stage_v1/predictions/"


document = Document(REPORT)
paragraphs = document.paragraphs
target_index = next(i for i, p in enumerate(paragraphs) if p.text.startswith(TARGET))
source_num_pr = paragraphs[target_index - 1]._p.pPr.numPr
if source_num_pr is None:
    raise RuntimeError("The preceding source entry is not a bullet")

target_p_pr = paragraphs[target_index]._p.get_or_add_pPr()
if target_p_pr.numPr is not None:
    target_p_pr.remove(target_p_pr.numPr)
target_p_pr.append(deepcopy(source_num_pr))
document.save(REPORT)
print("Restored the final Sources and reproducibility bullet.")
