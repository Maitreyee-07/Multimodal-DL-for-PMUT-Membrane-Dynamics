"""Render the draft for review, verify sources/assets, and package editable files."""
from pathlib import Path
import hashlib, json, re, shutil, zipfile
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
PDF=HERE/'Paper_3_Rough_Draft.pdf'
QA=HERE/'qa'; QA.mkdir(exist_ok=True)
shutil.copy2(HERE/'main.pdf',PDF)
doc=pdfium.PdfDocument(str(PDF))
thumbs=[]
for i,page in enumerate(doc):
    picture=page.render(scale=1.6).to_pil().convert('RGB')
    picture.save(QA/f'page-{i+1:02}.png')
    picture.thumbnail((340,480))
    thumb=Image.new('RGB',(360,510),'#dedede')
    thumb.paste(picture,((360-picture.width)//2,10))
    ImageDraw.Draw(thumb).text((12,492),f'Page {i+1}',fill='black')
    thumbs.append(thumb)
for first in range(0,len(thumbs),6):
    sheet=Image.new('RGB',(1080,1020),'white')
    for j,thumb in enumerate(thumbs[first:first+6]):sheet.paste(thumb,((j%3)*360,(j//3)*510))
    sheet.save(QA/f'contact-{first//6+1}.png')
with pdfplumber.open(PDF) as extracted:
    texts=[p.extract_text() or '' for p in extracted.pages]
    outside=[]
    for i,p in enumerate(extracted.pages):
        for c in p.chars:
            if c['x0']<12 or c['x1']>p.width-12 or c['top']<12 or c['bottom']>p.height-12:
                outside.append({'page':i+1,'text':c['text'],'bbox':[c['x0'],c['top'],c['x1'],c['bottom']]})
text='\n\n'.join(texts)
(QA/'extracted_text.txt').write_text(text,encoding='utf-8')
required=['0.6640','0.6144','0.1587','0.3254','5.003','0.9076','113.7','0.437','214.8704','0.002498']
missing=[x for x in required if x not in text]
source=(HERE/'main.tex').read_text(encoding='utf-8')
figures=re.findall(r'\\includegraphics\[[^\]]+\]\{([^}]+)\}',source)
assert len(figures)==9 and len(set(figures))==9,figures
assert all((HERE/'figures'/f).exists() for f in figures)
citations=set()
for keys in re.findall(r'\\cite\{([^}]+)\}',source):citations.update(keys.split(','))
assert citations<=set(re.findall(r'\\bibitem\{([^}]+)\}',source))
audit=json.loads((HERE/'evidence_audit.json').read_text())
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in audit['source_hashes'].items())
old=ROOT/'Reports/Integrated_Paper_2026-10-13/main.tex'
assert hashlib.sha256(old.read_bytes()).hexdigest()==audit['previous_integrated_manuscript_sha256']
assert len(audit['saved_prediction_metrics_recomputed'])==5
assert not outside,outside[:10]
assert not missing,missing
assert '??' not in text
assert not re.search(r'@@[A-Z_]+@@',source)
log=(HERE/'main.log').read_text(encoding='utf-8',errors='replace')
assert not re.search(r'Overfull|undefined',log)
checks={'pages':len(texts),'figure_count':len(figures),'required_values_missing':missing,
        'characters_near_page_boundary':outside,'prior_manuscript_unchanged':True,
        'saved_test_conditions_rechecked':5,'citation_keys_resolve':True,
        'pdf_sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),
        'tex_sha256':hashlib.sha256((HERE/'main.tex').read_bytes()).hexdigest()}
(QA/'layout_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
names=['main.tex','paper3_template.tex','README.md','GUIDE_ALIGNMENT.md','transfer_register.csv',
       'figure_register.csv','clarification_register.csv','evidence_audit.json','build_draft.py',
       'figure_style.py','write_registers.py']
files=[HERE/n for n in names]+sorted((HERE/'figures').glob('*'))
archive=HERE/'Paper_3_Rough_Draft_LaTeX.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:
        if p.is_file():z.write(p,p.relative_to(HERE).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for f in figures:assert z.read('figures/'+f)==(HERE/'figures'/f).read_bytes()
print(json.dumps({**checks,'zip':str(archive),'zip_bytes':archive.stat().st_size},indent=2))
