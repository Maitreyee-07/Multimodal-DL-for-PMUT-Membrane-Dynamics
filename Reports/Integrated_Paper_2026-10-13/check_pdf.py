"""Render the compiled LaTeX PDF and record layout/evidence checks."""
from pathlib import Path
import json
import re
from PIL import Image, ImageDraw
import pdfplumber
import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
PDF = HERE / 'PMUT_Integrated_Paper.pdf'
QA = HERE / 'qa'
QA.mkdir(exist_ok=True)
doc = pdfium.PdfDocument(str(PDF))
thumbs=[]
for index in range(len(doc)):
    page=doc[index]
    pic=page.render(scale=1.6).to_pil().convert('RGB')
    pic.save(QA / f'page-{index+1:02}.png')
    pic.thumbnail((340,480))
    thumb=Image.new('RGB',(360,510),'#dedede')
    thumb.paste(pic,((360-pic.width)//2,20))
    ImageDraw.Draw(thumb).text((12,492),f'Page {index+1}',fill='black')
    thumbs.append(thumb)
for start in range(0,len(thumbs),6):
    sheet=Image.new('RGB',(1080,1020),'white')
    for j,thumb in enumerate(thumbs[start:start+6]):
        sheet.paste(thumb,((j%3)*360,(j//3)*510))
    sheet.save(QA / f'contact-{start//6+1}.png')

with pdfplumber.open(PDF) as extracted:
    texts=[p.extract_text() or '' for p in extracted.pages]
    image_count=sum(len(p.images) for p in extracted.pages)
    outside=[]
    for i,page in enumerate(extracted.pages):
        for char in page.chars:
            if char['x0'] < 12 or char['x1'] > page.width-12 or char['top'] < 12 or char['bottom'] > page.height-12:
                outside.append({'page':i+1,'char':char['text'],'bbox':[char['x0'],char['top'],char['x1'],char['bottom']]})
text='\n\n'.join(texts)
(QA / 'extracted_text.txt').write_text(text,encoding='utf-8')
expected=['0.1137','0.999960','17.6006','5.003','0.3254','0.9076','0.6144','0.6640','214.8704']
missing=[x for x in expected if x not in text]
report={'pages':len(texts),'embedded_saved_figures':image_count,'required_values_missing':missing,'characters_near_page_boundary':outside,'source_template_markers':bool(re.search(r'@@[A-Z_]+@@',text))}
(QA / 'layout_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
assert not missing, missing
assert not outside, outside[:10]
assert image_count==9,image_count
print(json.dumps(report,indent=2))
