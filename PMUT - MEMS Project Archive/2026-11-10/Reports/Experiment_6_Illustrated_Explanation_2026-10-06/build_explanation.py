from pathlib import Path
from io import BytesIO
import json
import math
from xml.sax.saxutils import escape
from pypdf import PdfWriter

import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, Flowable
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'Experiment_6/Output/all_modes_full_seed29'
DATA=ROOT/'Experiment_6/Data/phase_only_registered_v1'
ASSETS=HERE/'assets'
ASSETS.mkdir(exist_ok=True)
M=json.loads((RUN/'metrics.json').read_text())
B=json.loads((RUN/'baselines/metrics.json').read_text())
HIST=json.loads((RUN/'training_history.json').read_text())
for name, fn in [('Body','calibri.ttf'),('Bold','calibrib.ttf'),('Italic','calibrii.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/fn)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Italic',boldItalic='Bold')
W,H=A4; margin=45; CW=W-2*margin
INK=colors.HexColor('#203844'); BLUE=colors.HexColor('#EAF2F7'); TEAL=colors.HexColor('#E8F3EF'); GRAY=colors.HexColor('#EDF0F2'); GOLD=colors.HexColor('#FFF2D5')
ST={
 'title':ParagraphStyle('title',fontName='Bold',fontSize=26,leading=30,spaceAfter=14),
 'h1':ParagraphStyle('h1',fontName='Bold',fontSize=19,leading=23,spaceAfter=13),
 'h2':ParagraphStyle('h2',fontName='Bold',fontSize=12,leading=16,spaceBefore=10,spaceAfter=6,keepWithNext=True),
 'body':ParagraphStyle('body',fontName='Body',fontSize=10.5,leading=14.2,spaceAfter=8),
 'small':ParagraphStyle('small',fontName='Body',fontSize=9,leading=12,spaceAfter=7),
 'caption':ParagraphStyle('caption',fontName='Italic',fontSize=9,leading=12,spaceAfter=9),
 'eq':ParagraphStyle('eq',fontName='Body',fontSize=11,leading=17,leftIndent=12,spaceBefore=5,spaceAfter=10),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=9,leading=12),
 'th':ParagraphStyle('th',fontName='Bold',fontSize=9,leading=12,textColor=colors.white),
 'box':ParagraphStyle('box',fontName='Body',fontSize=9,leading=12,alignment=TA_CENTER),
 'label':ParagraphStyle('label',fontName='Body',fontSize=8,leading=10,alignment=TA_CENTER),
}

def clean(s):
    return str(s).replace('–','-').replace('—','-').replace('’',"'")
story=[]
def p(text,style='body'):story.append(Paragraph(clean(text),ST[style]))
def h(text):p(text,'h2')
def page(title):
    if story:story.append(PageBreak())
    p(title,'h1')
def table(headers,data,widths):
    t=Table([[Paragraph(clean(escape(str(x))),ST['th']) for x in headers]]+[[Paragraph(clean(str(x)),ST['cell']) for x in r] for r in data],colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),INK),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F4F6F7')]),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#D9D9D9')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([t,Spacer(1,9)])
def img(name,width=CW):
    from PIL import Image as PILImage
    with PILImage.open(ASSETS/name) as im: ww,hh=im.size
    story.append(Image(str(ASSETS/name),width=width,height=width*hh/ww))
def footer(c,doc):
    c.setFillColor(colors.HexColor('#555555'));c.setFont('Body',8)
    c.drawRightString(W-margin,26,str(doc.page))

class Diagram(Flowable):
    def __init__(self,height,drawfn):Flowable.__init__(self);self.width=CW;self.height=height;self.drawfn=drawfn
    def draw(self):self.drawfn(self.canv)
def box(c,x,y,w,ht,text,fill=BLUE):
    c.setFillColor(fill);c.setStrokeColor(colors.HexColor('#8CA1AD'));c.setLineWidth(.7)
    c.roundRect(x,y,w,ht,7,stroke=1,fill=1)
    para=Paragraph(clean(text),ST['box']);pw,ph=para.wrap(w-14,ht-10)
    if ph>ht-9:raise ValueError(f'Box overflow: {text}')
    para.drawOn(c,x+7,y+(ht-ph)/2)
def label(c,x,y,w,text):
    para=Paragraph(clean(text),ST['label']);_,ph=para.wrap(w,50);para.drawOn(c,x,y-ph)
def arrow(c,pts,dashed=False):
    c.setStrokeColor(INK);c.setFillColor(INK);c.setLineWidth(1.1)
    if dashed:c.setDash(3,2)
    path=c.beginPath();path.moveTo(*pts[0])
    for xy in pts[1:]:path.lineTo(*xy)
    c.drawPath(path);c.setDash()
    x,y=pts[-1];px,py=pts[-2];a=math.atan2(y-py,x-px);s=5
    q=c.beginPath();q.moveTo(x,y);q.lineTo(x-s*math.cos(a-.5),y-s*math.sin(a-.5));q.lineTo(x-s*math.cos(a+.5),y-s*math.sin(a+.5));q.close();c.drawPath(q,stroke=0,fill=1)

def concept(c):
    xs=[0,133,266,399];w=106
    texts=['Electrical data<br/><b>X and Y sweep</b>','Learned electrical<br/><b>48 value code</b>','Spatial output<br/><b>6 harmonic maps</b>','Choose angle θ<br/><b>Dynamic phase</b>']
    for i,x in enumerate(xs):box(c,x,104,w,65,texts[i],BLUE if i<2 else TEAL)
    for i in range(3):arrow(c,[(xs[i]+w,136),(xs[i+1],136)])
    box(c,0,0,170,58,'Measured DHM cycles<br/>provide training targets',GOLD)
    box(c,242,0,263,58,'After training, electrical inputs and the<br/>checkpoint generate the phase prediction',GRAY)
    arrow(c,[(85,58),(85,80),(186,80),(186,104)],True)
    label(c,155,77,160,'DHM is required during training')

def split_grid(c):
    cw=40;ch=28;start=81;y0=42
    for j in range(10):label(c,start+j*cw,218,cw,f'{j+1} V')
    for i in range(5):
        y=y0+(4-i)*32;label(c,0,y+20,67,f'<b>M{i+1}</b>')
        for j in range(10):
            fill=BLUE if j<8 else GOLD if j==8 else TEAL
            box(c,start+j*cw,y,cw-3,ch,'Train' if j<8 else 'Val' if j==8 else 'Test',fill)
    label(c,80,28,170,'40 train acquisitions')
    label(c,355,28,75,'5 validation')
    label(c,433,28,72,'5 test')

def preprocess(c):
    xs=[0,132,264,396];w=109
    top=['193 phase frames<br/>800 × 800 each','Take every 8th pixel<br/>100 × 100 field','Remove common phase<br/>using image border','Compare repeats<br/>retain 1 2 and 3']
    bottom=['6 coefficient maps<br/>plus DC and cycle','Least squares fit<br/>DC and 3 harmonics','Unwrap over time<br/>at each pixel','Circular mean across<br/>3 repeats at each angle']
    for i,x in enumerate(xs):box(c,x,130,w,64,top[i]);box(c,x,16,w,64,bottom[i],TEAL)
    for i in range(3):arrow(c,[(xs[i]+w,162),(xs[i+1],162)]);arrow(c,[(xs[i+1],48),(xs[i]+w,48)])
    arrow(c,[(450,130),(450,80)])
    label(c,0,116,330,'Extra endpoint is checked but excluded from fitting')

def architecture(c):
    rows=[(262,'Electrical waveform',BLUE,['2 × 512','1D convolutions<br/>16 → 24 → 32 → 48','Mean and max pooling<br/>96 features','Fuse with metadata<br/>48 value latent zE']),
          (148,'Measured metadata',BLUE,['11 input scalars','Electrical phase<br/>sin and cos encoding','12 effective inputs<br/>MLP produces 32','Concatenate waveform<br/>96 + 32 = 128']),
          (34,'DHM target branch',GOLD,['6 × 100 × 100','2D convolutions<br/>16 → 24 → 32 → 48','Mean and max pooling<br/>96 features','Linear and LayerNorm<br/>48 value latent zD'])]
    for yy,title,fill,texts in rows:
        label(c,0,yy+91,CW,f'<b>{title}</b>')
        for i,text in enumerate(texts):box(c,i*132,yy,109,66,text,fill)
        for i in range(3):arrow(c,[(i*132+109,yy+33),((i+1)*132,yy+33)])
    arrow(c,[(450,214),(450,262)])

def stage1(c):
    for y,inp,enc,latent,proj,fill in [(230,'Electrical input','Electrical encoder','zE<br/>48 values','Projection pE<br/>32 values',BLUE),(80,'DHM coefficients','DHM encoder','zD<br/>48 values','Projection pD<br/>32 values',GOLD)]:
        for x,w,t in [(0,104,inp),(128,108,enc),(261,79,latent),(380,125,proj)]:box(c,x,y,w,58,t,fill)
        for a,b in [(104,128),(236,261),(340,380)]:arrow(c,[(a,y+29),(b,y+29)])
    arrow(c,[(300,230),(300,138)],True);label(c,135,201,146,'Latent alignment<br/>zD detached for this term')
    box(c,378,162,127,37,'Paired contrastive loss',GRAY)
    arrow(c,[(442,230),(442,199)]);arrow(c,[(442,138),(442,162)])
    box(c,150,0,148,46,'Shared decoder<br/>reconstructs the maps',TEAL)
    box(c,355,0,150,46,'Reconstruction and<br/>map gradient losses',GRAY)
    arrow(c,[(300,80),(300,58),(224,58),(224,46)]);arrow(c,[(298,23),(355,23)])
    label(c,0,57,140,'Target map branch<br/>teaches spatial structure')

def stage2(c):
    texts=['Electrical input','Electrical encoder<br/><b>trainable</b>','Shared decoder<br/><b>trainable</b>','Predicted maps<br/>6 × 100 × 100']
    for i,t in enumerate(texts):box(c,i*132,232,109,61,t,BLUE if i<3 else TEAL)
    for i in range(3):arrow(c,[(i*132+109,262),((i+1)*132,262)])
    box(c,0,122,109,64,'Target harmonic maps<br/>from DHM',GOLD)
    box(c,157,122,228,64,'Coefficient loss<br/>Circular cycle loss<br/>Complex spatial gradient loss',GRAY)
    arrow(c,[(109,154),(157,154)]);arrow(c,[(450,232),(450,154),(385,154)])
    box(c,0,9,156,64,'Target maps → frozen DHM<br/>encoder → target latent',GOLD)
    box(c,180,9,145,64,'Latent alignment and<br/>cross-modal consistency',GRAY)
    box(c,349,9,156,64,'Predicted maps → frozen<br/>DHM encoder → predicted latent',TEAL)
    arrow(c,[(55,122),(55,73)]);arrow(c,[(156,41),(180,41)]);arrow(c,[(349,41),(325,41)])
    arrow(c,[(486,232),(486,73)],True)
    label(c,115,113,270,'The electrical embedding participates in both lower losses')

def inference(c):
    xs=[0,132,264,396]
    top=['New electrical artifact','Saved normalization','Electrical encoder','Shared decoder']
    bottom=['Rendered phase cycle<br/>P requested angles','Harmonic renderer<br/>with selected angles θ','Coefficients in radians<br/>6 × 100 × 100','Inverse target<br/>normalization']
    for i,x in enumerate(xs):box(c,x,122,109,60,top[i],BLUE);box(c,x,12,109,60,bottom[i],TEAL)
    for i in range(3):arrow(c,[(xs[i]+109,152),(xs[i+1],152)]);arrow(c,[(xs[i+1],42),(xs[i]+109,42)])
    arrow(c,[(450,122),(450,72)])
    label(c,0,110,337,'No target DHM, target DC or target angle selection is loaded')

def roadmap(c):
    for i,(t,fill) in enumerate([('Electrical → phase<br/><b>implemented</b>',TEAL),('Phase → displacement<br/><b>needs calibration</b>',GOLD),('Displacement → strain<br/><b>needs mechanics</b>',GOLD),('Strain → stress<br/><b>needs validation</b>',GOLD)]):
        box(c,i*132,15,109,72,t,fill)
        if i<3:arrow(c,[(i*132+109,51),((i+1)*132,51)])

p('Understanding Experiment 6','title')
p('An illustrated guide to the electrical to phase virtual microscope','h2')
p('Experiment 6 asks whether electrical measurements can predict the spatial vibration-related phase pattern measured by digital holographic microscopy, or DHM. During training, matched electrical and DHM acquisitions teach the model how those two kinds of measurement relate. After training, the electrical branch alone predicts six maps that describe a complete dynamic phase cycle.')
story.append(Diagram(184,concept));p('Figure 1. The intended flow. The DHM branch supplies training supervision; the deployed prediction path starts from electrical data and a saved model. The requested vibration angle selects a frame from the predicted harmonic representation.','caption')
h('What the experiment has demonstrated')
p('A compact deterministic neural model can be trained and evaluated on the recorded five-mode dataset. The saved seed-29 run predicts dynamic phase on a 100 × 100 pixel grid. Its 10 V test circular RMSE is <b>0.6640 rad</b>, with the implemented cycle R² of <b>0.7098</b>. A simpler voltage/frequency baseline performs better on the same test split, so these results do not establish a neural-model advantage. [S1, S2]')
h('What the output means')
p('The output is optical phase in radians. It is not calibrated displacement, intensity or stress. Spatial scale, absolute drive-phase reference and several acquisition labels remain unverified. The guide explains the implemented pipeline and saved results, while separating those results from proposed physical calibration and future validation.')
p('Read Sections 1 to 4 for the data and representation, Sections 5 to 8 for learning and prediction, and Sections 9 to 12 for results, limitations and reproducibility. The separate technical handover document contains the complete 50-condition folder mapping.','small')

page('1 What enters the experiment')
p('One sample is one complete mode/voltage acquisition, not one DHM image. The current dataset contains M1 to M5 at ten voltage labels each, giving <b>50 paired acquisitions</b>. Every acquisition combines an electrical frequency sweep with a DHM cycle measured at a configured drive frequency. [S3]')
table(['Input or target','Stored information','Role'],[
 ['Electrical X and Y','Two channels on 512 frequency offsets','Characterizes the measured electrical response around the drive frequency'],
 ['Measured metadata','11 source scalar features','Supplies drive settings and response summaries'],
 ['DHM phase sequence','193 frames at 800 × 800','Supplies repeated measurements of a vibration cycle'],
 ['Prepared target','6 coefficient maps at 100 × 100','Compact spatial supervision for the model'],
],[107,151,CW-258])
h('Electrical metadata in the recorded feature order')
p('The eleven scalars are voltage; drive frequency; drive-point X, Y, magnitude and phase; peak frequency; peak magnitude; apparent Q; drive-magnitude repeat standard deviation; and peak-frequency repeat standard deviation. Electrical phase is kept in radians during normalization and converted to sine/cosine inside the neural encoder, producing 12 effective metadata inputs. [S4]')
p('Accepted electrical repeats are averaged before entering the model. The frequency offsets, preprocessing version and feature order form part of the saved input contract. Mode is checked by the loader and inference contract; the implemented neural encoder does not receive a separate one-hot mode label. Drive frequency is one of its metadata inputs.')
h('How the data are separated')
story.append(Diagram(224,split_grid))
p('Figure 2. The saved five-mode split. Forty acquisitions at 1 to 8 V train the model, five at 9 V select the checkpoint, and five at 10 V provide the reported test scores. Complete acquisitions stay together; the 193 correlated frames are never split into independent examples.','caption')
p('This split tests higher voltage within modes already seen during training. With only one configured DHM drive frequency per mode, it does not test generalization across an independently sampled frequency sweep, a new mode or a new device.')

page('2 How raw DHM becomes a training target')
p('The target builder converts repeated wrapped phase images into a compact, reproducible representation. It runs under Experiment_5/pmut_dhm; Experiment 6 then consumes the saved arrays. [S5]')
story.append(Diagram(208,preprocess))
p('Figure 3. The preparation sequence. Arrows run left to right across the top row and right to left across the bottom. Registration to M1_1V is performed after fitting, on the downsampled DC map; it selected zero translation in every saved condition.','caption')
h('Sampling and frame interpretation')
p('The 193 phase frames are interpreted as three repeats of 64 cycle positions plus one extra endpoint. The extra endpoint supplies a closure diagnostic. Spatial sampling is frame[::8, ::8] on the full image, giving 100 × 100 values without average pooling or a membrane crop.')
h('Common phase drift and repeat averaging')
p('A scalar phase offset is estimated for each frame from its circular difference to the first frame over the outer eight rows and columns of the downsampled image. Subtracting that offset is intended to remove common optical phase drift. It assumes the border is a suitable static reference. Corresponding cycle positions are then circularly averaged across accepted repeats; all three were retained for every condition.')
h('Unwrapping and fitting')
p('The averaged 64-position cycle is unwrapped over time independently at each pixel with numpy.unwrap(axis=0). A least-squares model fits DC plus three sine/cosine pairs. The saved cycle remains wrapped, while the fitting calculation uses the temporally unwrapped values. No spatial unwrapping is performed.')
p('Cycle angles are assumed uniform because the original timing metadata are missing: θ = 2πj/64 for j = 0 to 63. This convention supplies a numerical phase origin, but does not prove synchronization with the electrical drive. Targets are in radians; the provisional nm/rad calibration in the configuration is not applied.')

page('3 Why six harmonic maps describe a cycle')
p('For each pixel, the model represents time dependence as a weighted sum of three sinusoidal harmonics. Each harmonic needs a cosine coefficient and a sine coefficient. Six spatial maps therefore encode the dynamic phase at any requested vibration angle. The DC map describes the fitted static offset and is not predicted. [S4, S5]')
p('φ<sub>dynamic</sub>(θ,x,y) = Σ<sub>k=1</sub><super>3</super> [C<sub>k</sub>(x,y) cos(kθ) + S<sub>k</sub>(x,y) sin(kθ)]','eq')
img('harmonic_trace.png')
p('Figure 4. At the fixed illustrative pixel (y=50, x=50), each harmonic contributes a time trace. Adding the three traces gives the represented dynamic phase. This curve is computed from saved target coefficients; it is not a newly measured waveform or a model prediction.','caption')
p('The representation stores 60,000 dynamic coefficients instead of 640,000 phase values for a 64-frame, 100 × 100 cycle. This is a roughly 10.7-fold reduction in dynamic scalar count, excluding DC and metadata. It imposes an H=3 representation limit, whose mismatch with measured phase must be scored separately.')

page('4 The neural architecture')
p('The model has two encoders and one shared spatial decoder. An encoder transforms an input into a 48-value latent vector, a compact learned description. The electrical encoder must learn a vector that carries enough information to recover the target coefficient maps. The DHM encoder provides a complementary description learned directly from those maps. [S4]')
story.append(Diagram(359,architecture))
p('Figure 5. Encoder branches and feature sizes. The electrical waveform and metadata branches fuse into zE. The DHM branch produces zD. Both latents have 48 values. Separate projection heads map them to normalized 32-value vectors for cross-modal losses.','caption')
h('Convolutions and feature pooling')
p('The electrical branch uses four stride-2 1D convolution blocks. The sweep length decreases from 512 to 256, 128, 64 and 32. Mean and maximum pooling across the last axis produce 96 features. The metadata MLP contributes 32 more; a fusion network maps the 128-value concatenation to zE. The DHM encoder uses 2D convolution blocks with spatial sizes 100, 50, 25, 13 and 7 before pooling to 96 features and projecting to zD.')
h('The shared decoder')
p('A linear layer expands either latent to 48 × 7 × 7. Bilinear upsampling and convolution blocks successively produce spatial sizes 13, 25, 50 and 100, with channel counts 40, 32, 24 and 16. A final convolution outputs six coefficient channels. This spatial upsampling inside the decoder is distinct from the stride-8 sampling used to prepare DHM targets.')
p('The saved model contains <b>301,230 parameters</b>. It uses GroupNorm/SiLU in convolution blocks and LayerNorm in latent/metadata layers. It is deterministic during evaluation: there is no diffusion sampler in the Experiment 6 prediction path. [S1, S4]')

page('5 Stage one learns a shared representation')
p('Stage 1 gives the decoder a spatial reconstruction task while encouraging electrical and DHM descriptions of the same acquisition to agree. All model components are trainable. The decoder reconstructs maps from the DHM latent; the electrical branch is trained by alignment and contrastive objectives. [S4, S6]')
story.append(Diagram(302,stage1))
p('Figure 6. Stage 1. Blue is the electrical branch, gold the measured-target branch, green the shared decoder, and grey the comparison losses. Projected embeddings are normalized before contrastive matching. The zD stop-gradient applies only to the direct latent-alignment term, not to all Stage 1 training.','caption')
table(['Loss term','Weight','What it encourages'],[
 ['Map reconstruction','1.00','Smooth L1 agreement between reconstructed and target normalized coefficient maps'],
 ['Map gradient','0.10','Agreement of horizontal and vertical spatial differences'],
 ['Latent alignment','0.35','Electrical latent close to the detached DHM latent'],
 ['Symmetric contrastive','0.20','Paired electrical/DHM projected vectors identify each other among the batch'],
],[126,49,CW-175])
p('L<sub>1</sub> = L<sub>reconstruction</sub> + 0.10 L<sub>gradient</sub> + 0.35 L<sub>latent</sub> + 0.20 L<sub>contrastive</sub>','eq')
p('Contrastive matching uses a temperature of 0.12 and averages cross-entropy in both directions. The saved run processes its training acquisitions as a full batch. Similar voltage conditions can have similar responses, so the matching task alone is not evidence that the representation generalizes to a new device or mode.')
p('The model state with the best Stage 1 validation loss is restored before Stage 2. In the saved run, that state is from epoch <b>42</b>.')

page('6 Stage two learns electrical phase prediction')
p('Stage 2 feeds the electrical latent to the shared decoder. The DHM encoder and DHM projection head are frozen. The electrical encoder, decoder and electrical projection remain trainable. A frozen network can still pass gradients back to its predicted-map input; freezing its weights does not remove that supervision route. [S4, S6]')
story.append(Diagram(306,stage2))
p('Figure 7. Main Stage 2 prediction and supervision paths. The lower row summarizes two embedding comparisons. The cross-modal term compares the projected electrical latent with the projected DHM encoding of predicted maps; direct latent alignment compares zE with the detached encoding of the target maps.','caption')
table(['Loss term','Weight','Comparison'],[
 ['Coefficient','1.00','Smooth L1 on normalized predicted versus target maps'],
 ['Circular phase','0.50','Mean of 1 − cos(predicted cycle − target harmonic cycle)'],
 ['Complex spatial gradient','0.08','Spatial differences of cosine/sine phase channels'],
 ['Latent alignment','0.15','Electrical latent versus frozen target-map latent'],
 ['Cross-modal consistency','0.10','One minus cosine similarity of projected electrical and predicted-map embeddings'],
],[137,49,CW-186])
p('<b>Training and reporting use different phase references.</b> The Stage 2 cycle loss compares predictions with cycles rendered from the fitted target coefficients. Final measured-cycle metrics compare predictions with the measured DHM dynamic cycle, after subtracting fitted DC and wrapping. The latter comparison includes mismatch introduced by the three-harmonic representation.')
p('The term called virtual microscope consistency loss combines these objectives. It does not enforce a calibrated mechanical equation, constitutive law or stress model. The best Stage 2 state is selected by its composite validation loss; the saved run selected epoch <b>207</b>.')

page('7 Electrical only inference')
p('Once a checkpoint has been trained, the standalone prediction function loads the checkpoint and an electrical artifact. It does not load a target DHM acquisition. The requested vibration angles determine which frames are rendered from the predicted maps. [S7]')
story.append(Diagram(197,inference))
p('Figure 8. The deployed path. Fixed training normalization is applied to electrical data; inverse target normalization restores coefficients to radians. Rendering is an analytic sine/cosine calculation, so additional phase frames do not require another neural-network pass.','caption')
h('Normalization is learned only from the training acquisitions')
p('X and Y each use one mean and standard deviation over training acquisitions and sweep points. Metadata features use training means and standard deviations, except electrical phase is preserved in radians for its sine/cosine conversion. Each of the six target channels uses a training-derived mean and standard deviation across retained training pixels. Validation/test data do not set these statistics.')
h('Input checks and stored outputs')
table(['Item','Inference behaviour'],[
 ['Mode and feature order','Checked against the checkpoint contract'],
 ['Frequency-offset grid','Must match the training mode grid within the implemented tolerance'],
 ['Preprocessing version','Must match a versioned checkpoint'],
 ['Angles','Caller-supplied finite vector; default 64 uniform cycle positions'],
 ['Outputs','Predicted coefficients, rendered dynamic cycle, angles, voltage/frequency metadata and provenance sidecar'],
],[134,CW-134])
p('The current voltage convention is recorded as unspecified; compatibility checks do not turn that label into a verified physical convention. Likewise, an accepted input shape or frequency grid establishes software compatibility, not experimental pairing.')
h('What remains unavailable at prediction time')
p('No static DC map, optical intensity or lateral calibration is generated. To display wrapped optical dynamic phase, apply wrap(a)=arg exp(ia) to the rendered prediction. Predicting a frame at 90° means 90° in the adopted numerical cycle convention; its absolute electrical-drive phase still depends on acquisition timing evidence.')

page('8 Training procedure and saved learning curves')
table(['Setting','Saved five mode run'],[
 ['Seed and device','29; CPU'],['Train validation test','40 / 5 / 5 complete acquisitions'],
 ['Optimizer','AdamW; weight decay 0.0001'],['Initial learning rates','Stage 1: 0.0008; Stage 2: 0.0005'],
 ['Epoch limits and stopping','250 / 400 epochs; patience 45; minimum stopping epoch 60'],
 ['Electrical augmentation','Gaussian noise with standard deviation 0.015 on normalized training sweeps'],
 ['Selected checkpoints','Stage 1 epoch 42; Stage 2 epoch 207'],
 ['Training time','1,783.5 seconds, approximately 29.7 minutes'],
],[166,CW-166])
img('training_curves.png')
p('Figure 9. Actual saved composite-loss histories. Dashed lines show the selected epochs. Stage-specific loss values are not directly comparable because the two objectives have different terms and weights. [S1, S6]','caption')
p('A ReduceLROnPlateau scheduler lowers learning rate when validation progress stalls. The best checkpoint is restored after each stage. A minimum stopping epoch of 60 allows training to continue long enough; it does not forbid selecting an earlier best epoch.')
p('The available results comprise one completed five-mode seed-29 benchmark. Multi-seed runs, grouped voltage cross-validation and input ablations are supported by the code but are not completed results in this saved run. Historical M1-only numbers use a different split and should not be treated as an equivalent before/after comparison. [S8]')

page('9 What the saved results show')
table(['Split','Cycle RMSE rad','Cycle R²','Representation rad'],[
 [s.capitalize(),f"{M['aggregate_metrics'][s]['measured_dynamic_circular_rmse_rad']:.4f}",f"{M['aggregate_metrics'][s]['measured_dynamic_circular_r2']:.4f}",f"{M['aggregate_metrics'][s]['harmonic_representation_circular_rmse_rad']:.4f}"] for s in ['train','validation','test']
],[90,136,112,CW-338])
p('The measured-cycle test error is 0.6640 rad, while the target’s own three-harmonic representation differs from measured dynamic phase by 0.1587 rad. The representation residual is a separate diagnostic, not a guaranteed lower bound for every predictor. [S1]')
img('baseline_comparison.png')
p('Figure 10. Saved methods evaluated on the same split. The per-mode voltage/frequency ridge baseline has lower test circular RMSE than the neural model. Baseline regularization is selected on validation data. These results do not demonstrate that the full electrical neural model adds value beyond simpler inputs. [S2]','caption')
test=sorted([x for x in M['per_condition'] if x['split']=='test'],key=lambda x:x['mode'])
table(['Condition','Neural RMSE rad','Neural cycle R²','H3 residual rad'],[
 [x['condition_id'],f"{x['measured_dynamic_circular_rmse_rad']:.4f}",f"{x['measured_dynamic_circular_r2']:.4f}",f"{x['harmonic_representation_circular_rmse_rad']:.4f}"] for x in test
],[92,137,131,CW-360])
p('M1 and M2 dominate the test error and have the largest representation residuals. This motivates checking pairing, signal strength, repeat spread and target quality. It does not prove that all their prediction error originates in the targets.')
p('The summary-ridge baseline also has a very large coefficient RMSE of about 214.87 rad. A bounded circular error can hide implausibly large unwrapped outputs, so coefficient-space diagnostics should accompany circular scores. [S2]','small')

page('10 How to read the phase maps and metrics')
img('phase_examples.png')
p('Figure 11. Actual held-out examples from saved predictions. M1 at 10 V illustrates a large error; M3 at 10 V illustrates a smaller error. All panels share a fixed −π to π scale. Angles were selected retrospectively by maximum measured spatial RMS, so these snapshots are not an electrical-only peak-selection method. [S1]','caption')
p('For each sample, the measured dynamic reference is Y = wrap(measured cycle − fitted DC). If P is the rendered prediction and e = wrap(P − Y), the reported metrics are')
p('Circular RMSE = √mean(e²)<br/>Cycle R² = 1 − Σe² / Σ(wrap(Y) − mean(wrap(Y)))²','eq')
p('The R² denominator uses the arithmetic mean of wrapped target phase. Pooled metrics concatenate all retained pixels, cycle positions and acquisitions; they are not the mean of per-condition R² values. The test pool contains 3,200,000 pixel/phase samples. Those are correlated observations inside five test acquisitions, not millions of independent experimental trials.')
p('The map colour represents wrapped optical phase, and the error map represents the shortest circular phase difference. A spatially smooth prediction can still miss amplitude or phase. Conversely, a sharp apparent colour boundary can be a phase wrap rather than a physical discontinuity. Neither visual smoothness nor a high cycle R² alone verifies calibrated displacement or mechanics.')

page('11 Scientific limits and the next experiment')
h('Acquisition provenance comes first')
p('M1 was configured as 482.51 kHz, but the raw folder label is 481.52 kHz and an older note says 841.52 kHz. A claimed earlier XML confirmation is not backed by the original XML in the available files. M3 also has a 1.8426 versus 1.8462 MHz label discrepancy. Voltage convention is unspecified; device/session labels are configured identifiers rather than independently verified instrument records. [S3, S5]')
h('Geometry and target validity are not yet independently established')
p('The saved benchmark scores the full 100 × 100 field with no membrane or optical-validity mask. Translation registration selected zero shifts for every condition, with minimum similarity 0.28765. Uniform timing, a static border for common-mode removal and adequate temporal unwrapping remain assumptions to check. A fixed geometric ROI and separate invalid-pixel diagnostics would make the next comparison more interpretable.')
h('A phase predictor is one step toward a mechanical result')
story.append(Diagram(100,roadmap))
p('Figure 12. The implemented output and the additional work needed for a stress result. The final three steps are requirements for future work; they have not been completed by Experiment 6.','caption')
p('Phase-to-displacement conversion requires a verified optical phase/sign convention, wavelength and measurement geometry. Strain and stress require lateral scale, the correct device geometry, layer properties, boundary conditions, residual-stress assumptions and a validated mechanical model. These cannot be recovered merely by renaming the predicted phase maps.')
h('Recommended next comparison')
p('First reconcile acquisition records and overlap with the peer’s sweep. Freeze a geometric ROI and optical-validity rule. Compare target generation on matched raw acquisitions using invalid-pixel fractions, repeat spread, signal strength and H3 residuals. Then run the neural model and simple baselines on the same versioned targets, with grouped holdouts and multiple seeds.')
p('The 10 V scores have already been inspected. The code uses validation loss for checkpoint selection, but the files cannot establish that every human modelling decision was independent of the observed test results. Reserve an untouched acquisition or independent session/device for final confirmation after choices are frozen.')

page('12 Files glossary and reproducibility')
h('Where each part lives')
table(['Purpose','Project relative location'],[
 ['DHM target builder','Experiment_5/pmut_dhm/<br/>multimode.py, preprocessing.py, harmonics.py, registration.py'],
 ['Model and losses','Experiment_6/virtual_microscope/<br/>models.py, losses.py, training.py'],
 ['Prediction and evaluation','Experiment_6/virtual_microscope/<br/>inference.py, metrics.py, data.py'],
 ['Prepared targets and inputs','Experiment_6/Data/phase_only_registered_v1/'],
 ['Saved five mode run','Experiment_6/Output/all_modes_full_seed29/'],
],[139,CW-139])
p('The five-mode checkpoint virtual_microscope.pt is present. The original M1-only checkpoint is missing from the audited workspace. The saved run records its configuration, split, normalization, source hashes, input hashes, histories, predictions and metrics. Reproduction should begin with these artifacts rather than a new, silently altered preprocessing run.')
h('Terms used in this guide')
table(['Term','Meaning here'],[
 ['DHM','Digital holographic microscopy; the source of measured phase maps'],
 ['Harmonic','A sinusoidal component at an integer multiple of the cycle angle'],
 ['DC','The intercept fitted to the temporally unwrapped phase cycle'],
 ['Latent vector','A compact set of learned features, 48 values in this model'],
 ['Projection head','A small network mapping latent features to 32 values for comparison'],
 ['Cross-modal','Relating the electrical and optical descriptions of the same acquisition'],
 ['ROI','A specified region of interest; none was used in the saved full-field run'],
],[111,CW-111])
h('Source record')
p('<b>S1</b> Saved run metrics.json, training_history.json and predictions/ in Experiment_6/Output/all_modes_full_seed29/. <b>S2</b> baselines/metrics.json in the same run. <b>S3</b> Current prepared experiment6_manifest.json and quality_control.json. <b>S4</b> Experiment_6/virtual_microscope/models.py, data.py and losses.py. <b>S5</b> Experiment_5/pmut_dhm target-builder modules and Experiment_5/config/dataset.json. <b>S6</b> Experiment_6/virtual_microscope/training.py. <b>S7</b> inference.py and metrics.py in the same package. <b>S8</b> Experiment_6/BENCHMARK_GUIDE.md and README.md.','small')
p('The companion technical handover documents the verification: 100 prepared-input hashes and 15 model-source hashes matched the saved run; pooled test scores were recomputed exactly; four raw acquisitions reproduced the saved targets exactly. This explanatory document uses those verified records and newly drawn diagrams. It does not report a new model-training run.','small')

out=HERE/'Experiment_6_Illustrated_Explanation.pdf'
doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=margin,rightMargin=margin,topMargin=42,bottomMargin=48,title='Understanding Experiment 6',author='PMUT MEMS Project',subject='Illustrated explanation of the electrical to phase virtual microscope')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
writer=PdfWriter(clone_from=BytesIO(out.read_bytes()))
writer.metadata={key:str(value) for key,value in (writer.metadata or {}).items() if key not in ('/CreationDate','/ModDate')}
with out.open('wb') as stream:
    writer.write(stream)
print(out)
