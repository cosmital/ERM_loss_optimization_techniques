"""Publication figures. No fitting or access to pixels."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,NullLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np,pandas as pd
from pathlib import Path
import sys
ink='#172F4B';orange='#B74714';teal='#147662';gray='#475F76';blue='#DDEBF4';grid='#D9E2E9'
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.spines.left':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9aaeba','xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
def style(ax,title,xt,yl,yt,ylabel=None,decimals=2):
    ax.set_title(title,fontweight='bold',color=ink,loc='left',fontsize=14,pad=13)
    ax.set_axisbelow(True);ax.grid(axis='y',c=grid,lw=.9)
    ax.set_xscale('log',base=2)
    ax.set_xlim(xt[0]*.92,xt[-1]*1.09)
    ax.set_xticks(xt,[f'{v:,}' for v in xt],fontsize=10.2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis='x',length=3.5,pad=6);ax.tick_params(axis='y',length=0,pad=6,labelsize=10.4)
    ax.set_ylim(yl);ax.set_yticks(yt)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:('0' if abs(x)<1e-10 else f'{x:.{decimals}f}'.replace('-','−'))))
    if ylabel:ax.set_ylabel(ylabel,fontsize=11.8,labelpad=9)
def curves(ax,s):
    x=s.n.values
    ax.fill_between(x,s.lo,s.hi,fc=blue,lw=0,zorder=1)
    ax.plot(x,s.risk,c=ink,marker='o',lw=2.5,ms=6.9,zorder=3)
    ax.plot(x,s.forecast,c=orange,marker='D',ls=(0,(3.5,2)),mfc='white',mew=1.6,lw=2.05,ms=5.5,zorder=4)
def legend(fig,cont=False):
    handles=[Line2D([],[],c=orange,ls='--',mfc='white',lw=2.1,marker='D',mew=1.7,ms=6),Line2D([],[],c=ink,lw=2.5,marker='o',ms=7),Patch(fc=blue,ec='none')]
    fig.legend(handles,['Mean calibration forecast','Mean measured risk','10th–90th percentiles of forecasts'],loc='upper center',bbox_to_anchor=(.5,.893),frameon=False,ncol=3,columnspacing=2.,handlelength=2.2,fontsize=11.5)
def save(fig,name):
    if preview:fig.savefig(name+'_preview.png',dpi=100)
    else:
        for ext in ['pdf','png','svg']:fig.savefig(name+'.'+ext,dpi=300,facecolor='white')
    plt.close(fig)
def setup(title):
    fig,axs=plt.subplots(1,2,figsize=(13.6,5.78))
    fig.subplots_adjust(left=.086,right=.976,bottom=.21,top=.708,wspace=.229)
    fig.text(.5,.921,title,ha='center',weight='bold',size=17.6)
    fig.text(.53,.083,r'Training images in the target model, $n$  (log scale)',ha='center',size=12.3)
    return fig,axs
xt=[768,1536,3072,6144,12288]
def main(f):
    fig,axs=setup('MNIST    /    Forecasting logistic risk from 640 calibration images')
    legend(fig)
    style(axs[0],r'Decreasing risk     $\lambda = 0.005$',xt,(-.39,-.065),np.arange(-.35,-.08,.05),'Logistic risk minus loss at zero')
    style(axs[1],r'Overfitting peak     $\lambda = 10^{-5}$',xt,(-.55,3.06),np.arange(-.5,3.1,.5),decimals=1)
    for ax,l in zip(axs,[.005,.00001]):curves(ax,f[(f.lam==l)&(f.n>640)])
    fig.text(.528,.022,'Digits 0–4 vs 5–9    •    784 original pixels    •    24 random splits    •    32,736 held-out images per split',ha='center',size=10.6,color=gray)
    save(fig,'MNIST_profiles')
def decisions(a):
    fig,axs=setup('MNIST    /    Choosing the ridge penalty from 640 images')
    style(axs[0],'Selected ridge penalty',xt,(.0015,.38),[.002,.005,.01,.02,.05,.1,.3],r'Ridge penalty $\lambda$  (log scale)')
    axs[0].set_yscale('log')
    axs[0].set_yticks([.002,.005,.01,.02,.05,.1,.3],['0.002','0.005','0.01','0.02','0.05','0.1','0.3'])
    axs[0].yaxis.set_minor_locator(NullLocator())
    style(axs[1],'Excess test risk',xt,(-.002,.055),np.arange(0,.051,.01),'Mean excess logistic risk')
    # Geometric means to summarize the discrete choices on log axes.
    h=[]
    for key,color,marker,ls in [('best',ink,'o','-'),('cv',teal,'x',':'),('scaled','#805499','^',(0,(5,2,1.5,2))),('pred',orange,'D','--')]:
        lam=a.groupby('n')[key+'_lambda'].apply(lambda s:np.exp(np.log(s).mean()))
        gap=a.groupby('n')[key+'_risk'].mean()-a.groupby('n').best_risk.mean()
        for k,(ax,v) in enumerate(zip(axs,[lam,gap])):
            line,=ax.plot(v.index,v,c=color,lw=2.05,marker=marker,ms=5.8 if marker=='D' else 6.6,mew=1.65,mfc='white' if marker in ('D','^') else color,ls=ls)
            if k==0:h.append(line)
    fig.legend([h[3],h[1],h[2],h[0]],['Calibration forecast','Five-fold CV',r'CV scaled by $512/n$','Best on the test grid'],loc='upper center',bbox_to_anchor=(.5,.893),ncol=4,columnspacing=1.85,frameon=False,fontsize=11.3)
    fig.text(.524,.022,'24 splits    •    Geometric mean of the selected penalties    •    Excess risk relative to the best of 10 penalties per split',ha='center',size=10.35,color=gray)
    save(fig,'MNIST_penalty_choice')
def controlled(df):
    fig,axs=setup('MNIST with added noise features    /    192 calibration images')
    legend(fig)
    ctrl=[64,192,512,1280,3072,6144]
    style(axs[0],r'Stronger ridge     $\lambda = 10^{-4}$',ctrl,(-.44,.19),np.arange(-.4,.19,.1),'Logistic risk minus loss at zero',1)
    style(axs[1],r'Double descent     $\lambda = 3\times 10^{-6}$',ctrl,(-.52,1.35),np.arange(-.4,1.31,.2),decimals=1)
    for ax,l in zip(axs,[.0001,.000003]):
        g=df[df.lam==l].groupby('n')
        s=g.agg(risk=('risk','mean'),forecast=('forecast','mean'),lo=('forecast',lambda x:x.quantile(.1)),hi=('forecast',lambda x:x.quantile(.9))).reset_index()
        curves(ax,s)
        ax.axvline(192,ls=(0,(4,3)),c=gray,zorder=2,lw=1.1)
    fig.text(.524,.022,'Odd vs even    •    16 block averages + 512 Gaussian features    •    24 splits    •    Vertical line at the calibration size',ha='center',size=10.5,color=gray)
    save(fig,'MNIST_noise_features')
if __name__=='__main__':
    preview='--preview' in sys.argv
    if preview:
        from report import summarize
        f,r,_=summarize(False)
    else:
        f=pd.read_csv('curves.csv')
        r=pd.read_csv('choices.csv')
    main(f)
    from scaled import scaling
    sc=scaling(r,pd.read_csv('observed.csv'))
    decisions(r.merge(sc,on=['rep','n'],validate='one_to_one'))
    controlled(pd.read_csv('controlled.csv'))
