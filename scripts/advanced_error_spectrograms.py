"""Plot existing fixed examples; no training or model selection."""
from advanced_research import *
from xltn.dsp import frames,time_features
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Research();ids=sorted({p['file_id'] for p in read_json(OUT/'analysis/selected_examples.json')})
for fid in ids:
 x=r.audio[fid];s,m,_=segment(x,DSP);mid=region(x,s,'middle',DSP);stable=region(x,s,'D2',DSP);a,starts=frames(x-x.mean());w=np.hamming(480);S=2*abs(np.fft.rfft(a*w,n=512,axis=1))/w.sum();db=20*np.log10(np.maximum(S,1e-12));fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True);ax[0].plot(np.arange(len(x))/16000,x,lw=.7);ax[0].set_ylabel('Amplitude');im=ax[1].pcolormesh((starts+240)/16000,np.arange(257)*16000/512,db.T,vmin=-100,vmax=0,shading='auto',cmap='magma');ax[1].set_ylabel('Hz');ax[2].plot(m['times'],m['energy_db']);ax[2].axhline(s.high_db,color='gray',ls=':');ax[2].set_ylabel('STE dB');ax[2].set_xlabel('Original time (s)')
 for j in range(3):
  for rr,color,label in [(mid,'tab:orange','middle'),(stable,'cyan','D2')]:
   ax[j].axvline(rr['start']/16000,color=color,ls='--',label=label if j==0 else None);ax[j].axvline(rr['end']/16000,color=color,ls='--')
  ax[j].axvline(s.start/16000,color='green',ls=':');ax[j].axvline(s.end/16000,color='green',ls=':')
 ax[0].legend();fig.suptitle(fid+' | fixed spectrogram reference: 0 dBFS, color −100..0 dB');fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(OUT/'figures'/('boundaries_'+fid+'.'+ext),dpi=180)
 plt.close(fig)
p=Path('reports/bt1_bt2/ACOUSTIC_ERROR_ANALYSIS.md');p.write_text(p.read_text()+'\nWaveform, spectrogram và energy của toàn bộ ví dụ cố định được lưu dưới prefix `boundaries_` trong figures. Spectrogram dùng Hamming30ms/hop10ms/N512; amplitude `2*abs(rFFT)/sum(window)`, mốc1, thang màu chung −100..0 dB. D2 màu cyan, middle màu cam, D0 crop màu xanh; không có biên ground truth.\n')
print(len(ids),'boundary/spectrogram figures')
