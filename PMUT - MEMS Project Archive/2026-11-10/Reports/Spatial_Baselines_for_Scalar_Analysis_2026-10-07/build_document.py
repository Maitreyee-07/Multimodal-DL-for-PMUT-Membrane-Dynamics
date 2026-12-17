from pathlib import Path
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE=Path(__file__).resolve().parent
for name,filename in [('Body','calibri.ttf'),('Bold','calibrib.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/filename)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Body',boldItalic='Bold')
styles={
 'title':ParagraphStyle('title',fontName='Bold',fontSize=21,leading=25,spaceAfter=8),
 'body':ParagraphStyle('body',fontName='Body',fontSize=10.5,leading=14,spaceAfter=7),
 'heading':ParagraphStyle('heading',fontName='Bold',fontSize=12,leading=15,spaceBefore=8,spaceAfter=4,keepWithNext=True),
 'eq':ParagraphStyle('eq',fontName='Body',fontSize=10.5,leading=15,leftIndent=12,spaceAfter=7),
 'small':ParagraphStyle('small',fontName='Body',fontSize=8.5,leading=11,spaceAfter=6),
}
story=[]
def p(s,k='body'):story.append(Paragraph(s,styles[k]))
p('Spatial baselines for scalar analysis','title')
p('Experiment 6  |  7 October 2026','small')
p('We evaluated <b>four baselines</b> in the spatial analysis, fitting each mode separately. Their spatial output was the six harmonic coefficient maps, flattened into 60,000 values. For scalar analysis, replace that output with one scalar target y per acquisition and use the same fitting rules below. The scalar versions are adaptations to try; they have not been evaluated in this work.')
p('1 Voltage scaled template','heading')
p('Implementation name: <b>voltage_template</b>. Each output is proportional to the applied voltage label V. This is ordinary least squares through the origin, with no intercept and no regularization.')
p('Scalar form: ŷ = βV, where β = Σ(V<sub>i</sub>y<sub>i</sub>) / ΣV<sub>i</sub>².','eq')
p('2 Electrical magnitude scaled template','heading')
p('Implementation name: <b>electrical_template</b>. Replace voltage with the measured electrical magnitude R at the drive frequency, using the recorded repeat-mean feature r_at_drive_mean. Again, fit through the origin without regularization.')
p('Scalar form: ŷ = βR, where β = Σ(R<sub>i</sub>y<sub>i</sub>) / ΣR<sub>i</sub>².','eq')
p('3 Voltage and frequency ridge regression','heading')
p('Implementation name: <b>voltage_frequency</b>. Use voltage and drive frequency as the two predictors. Standardize each predictor using its training mean and standard deviation, then fit ridge regression with an unpenalized intercept.')
p('Scalar form: ŷ = b<sub>0</sub> + b<sub>V</sub>z<sub>V</sub> + b<sub>f</sub>z<sub>f</sub>, where z<sub>x</sub> = (x − μ<sub>x,train</sub>) / σ<sub>x,train</sub>.','eq')
p('The spatial dataset has one drive frequency per mode, so frequency is constant within each fitted mode. A scalar frequency sweep can supply actual variation in this predictor.')
p('4 Electrical summary ridge regression','heading')
p('Implementation name: <b>summaries</b>. Apply the same ridge fit to all eleven recorded scalar features: voltage, drive frequency, drive-point X, Y, magnitude and phase, peak frequency, peak magnitude, apparent Q, drive-magnitude repeat standard deviation, and peak-frequency repeat standard deviation.')
p('Scalar form: ŷ = b<sub>0</sub> + Σ<sub>j=1</sub><super>11</super> b<sub>j</sub>z<sub>j</sub>. This baseline uses raw electrical phase in radians, not the neural model’s sine/cosine phase encoding.','eq')
p('Fitting and model selection for the scalar version','heading')
p('Fit coefficients and input standardization on training acquisitions only; retain the scalar target in its original units. The code floors input standard deviations at 10<super>−6</super>. For both ridge baselines, minimize the sum of squared target errors plus αΣb<sub>j</sub>², excluding the intercept from the penalty. Select α from <b>0.01, 0.1, 1, 10 and 100</b> using validation performance, then evaluate once on the held-out test set.')
p('The spatial implementation selected α using validation measured-cycle circular RMSE. For an ordinary scalar target, select it using scalar RMSE; use circular error if the target is an angle. To mirror the spatial comparison, fit each mode separately and use identical acquisition splits for all four baselines.')
story.append(Spacer(1,3))
p('<b>Source implementation:</b> Experiment_6/virtual_microscope/baselines.py<br/><b>Saved spatial results:</b> Experiment_6/Output/all_modes_full_seed29/baselines/metrics.json','small')
out=HERE/'Spatial_Baselines_for_Scalar_Analysis.pdf'
doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=35,bottomMargin=35,title='Spatial baselines for scalar analysis',author='PMUT MEMS Project')
doc.build(story)
print(out)
