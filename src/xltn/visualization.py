"""Shared, original-time figures with named units and no inferred ground truth."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams.update({'font.family':'DejaVu Sans','axes.grid':True,'grid.alpha':.2,'figure.dpi':120,'savefig.dpi':145})
def save(fig,path,vector=True):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(path.with_suffix('.png'))
 if vector:fig.savefig(path.with_suffix('.svg'))
 plt.close(fig)

def review_figure(path,row,x,sr,measure,segments,regions):
 fig,ax=plt.subplots(4,1,figsize=(12,10),sharex=True);t=np.arange(len(x))/sr
 ax[0].plot(t,x,lw=.5,color='.25');ax[0].set_ylabel('Amplitude');ax[0].set_title(f"{row['file_id']} | {row['label_id']} | predicted boundaries; manual review pending")
 ax[1].plot(measure['times'],measure['energy_db'],label='STE dB',color='black');ax[1].axhline(segments['D0'].high_db,color='C0',ls=':',label='High');ax[1].axhline(segments['D1'].low_db,color='C1',ls=':',label='Low');ax[1].set_ylabel('10log10(STE)');ax[1].legend(loc='upper right')
 ax[2].plot(measure['times'],measure['ma'],label='MA');other=ax[2].twinx();other.plot(measure['times'],measure['zcr_rate'],color='.6',alpha=.7,label='ZCR rate');other.set_ylabel('Crossings / pair');ax[2].set_ylabel('MA');ax[2].legend(loc='upper left')
 spec=20*np.log10(np.maximum(abs(np.fft.rfft(measure['frames']*np.hamming(measure['frames'].shape[1]),n=512)),1e-10));mx=spec.max();ax[3].pcolormesh(measure['times'],np.fft.rfftfreq(512,1/sr),spec.T,shading='nearest',vmin=mx-80,vmax=mx,cmap='magma');ax[3].set_ylabel('Frequency (Hz)');ax[3].set_xlabel('Original recording time (s)')
 for key,color in [('D0','C0'),('D1','C1')]:
  for a in ax:
   a.axvline(segments[key].start/sr,color=color,ls='--',lw=1.4,label=key+' onset');a.axvline(segments[key].end/sr,color=color,ls='--',lw=1.4)
 if regions:
  for key,color in [('D0_middle','green'),('D0_D2','purple'),('D1_D2','orange')]:
   if key in regions:
    reg=regions[key];ax[0].axvspan(reg['start']/sr,reg['end']/sr,alpha=.14,color=color,label=key)
 ax[0].legend(loc='upper right',ncols=2,fontsize=8);save(fig,path)

def confusion_figure(path,metric):
 a=np.asarray(metric['confusion_counts']);fig,ax=plt.subplots(figsize=(max(7,len(a)*.17),max(6,len(a)*.16)));im=ax.imshow(a,cmap='Blues',aspect='auto');ax.set_xticks(range(a.shape[1]),metric['confusion_columns'],rotation=90,fontsize=6);ax.set_yticks(range(a.shape[0]),metric['confusion_rows'],fontsize=6);ax.set_xlabel('Predicted');ax.set_ylabel('True');ax.grid(False);fig.colorbar(im,ax=ax,label='Utterances');save(fig,path)
