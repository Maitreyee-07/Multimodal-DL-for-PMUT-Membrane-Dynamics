"""Shared figure configuration transcribed from the organisation guide, pp.12--13."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODE_COLORS = {'M1':'#C44E52','M2':'#009E73','M3':'#0072B2','M4':'#CC79A7','M5':'#E69F00'}
MODEL_COLORS = {'neural':'#0072B2','voltage_frequency':'#515A64','electrical_template':'#009E73',
                'voltage_template':'#E69F00','summaries':'#9B59B6','ridge':'#515A64','diffusion':'#0072B2'}
SINGLE=(11.2,6.7)
DOUBLE=(11.2,8.2)

def apply_style():
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':12,'font.weight':'bold','text.color':'black',
        'axes.labelsize':16,'axes.labelweight':'bold','axes.labelcolor':'black','axes.labelpad':11,
        'xtick.labelsize':14,'ytick.labelsize':14,'xtick.color':'black','ytick.color':'black',
        'legend.fontsize':12,'legend.frameon':False,'axes.titlesize':17,'axes.titleweight':'medium',
        'lines.linewidth':2.8,'lines.solid_capstyle':'round','axes.linewidth':1.1,'axes.edgecolor':'black',
        'axes.spines.top':False,'axes.spines.right':False,'xtick.direction':'out','ytick.direction':'out',
        'xtick.major.size':5,'ytick.major.size':5,'xtick.major.width':1,'ytick.major.width':1,
        'xtick.minor.size':2.5,'ytick.minor.size':2.5,'xtick.minor.width':.6,'ytick.minor.width':.6,
        'axes.grid':True,'axes.axisbelow':True,'grid.color':'#DDE2E6','grid.linewidth':.65,
        'grid.alpha':.8,'grid.linestyle':'-','figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','savefig.dpi':300,'svg.fonttype':'none','pdf.fonttype':42,
        'path.simplify':False,'image.interpolation':'nearest',
    })

def save(fig, stem):
    for ext in ('pdf','svg','png'):
        fig.savefig(str(stem)+'.'+ext,dpi=300,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)
