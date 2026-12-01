"""Expose all robustness trade-offs, including c0 and smaller-capacity controls."""
from advanced_research import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Research();ns=['mfcc_K1','mfcc_K3','mfcc_combined','mfcc_soft_tau10.0','mfcc_robust_scaler','mfcc_c0_suppressed','mfcc_capacity_K2'];labels=['K1 baseline','K3 mean baseline','Incumbent hard K3','Soft K4 tau10','RobustScaler K4','Suppress c0 K4','Hard K2'];fig,axes=plt.subplots(1,3,figsize=(17,5))
for n,label in zip(ns,labels):
 vals={c:read_json(OUT/'robustness'/n/c/'metrics.json')['accuracy']*100 for c in CONDITIONS};noise=[vals[c] for c in ['snr0','snr10','snr20','clean']];axes[0].plot([0,10,20,30],noise,'o-',label=label);axes[1].plot([0,10,20,30],[v-vals['clean'] for v in noise],'o-');axes[2].plot([.5,1,2],[vals[c] for c in ['gain0.5','clean','gain2.0']],'o-')
for ax in axes[:2]:ax.set_xticks([0,10,20,30],['0','10','20','clean']);ax.set_xlabel('SNR (dB)')
axes[0].set_ylim(0,100);axes[2].set_ylim(0,100);axes[0].set_ylabel('OOF accuracy (%)');axes[1].set_ylabel('Change vs clean (pp)');axes[2].set_xlabel('Gain');axes[2].set_ylabel('OOF accuracy (%)');axes[0].legend(fontsize=8);fig.tight_layout()
for ext in ['png','svg']:fig.savefig(OUT/'figures'/('mfcc_robustness_tradeoffs.'+ext),dpi=180)
plt.close(fig)
p=Path('reports/bt1_bt2/ROBUSTNESS_REPORT.md');text=p.read_text()+'\n## Các trade-off bổ sung, không bỏ kết quả thuận/nghịch\n\n|MFCC candidate|Clean|20dB|10dB|0dB|gain0.5|gain2|\n|---|---:|---:|---:|---:|---:|---:|\n'
for n in ['mfcc_capacity_K2','mfcc_c0_suppressed']:
 vals=[round(read_json(OUT/'robustness'/n/c/'metrics.json')['accuracy']*140) for c in CONDITIONS];text+='|'+n+'|'+'|'.join(map(str,vals))+'|\n'
text+='\nSuppress c0 K4 là MFCC candidate tốt nhất ở0dB trong các cấu hình đã chạy (82/140), đồng hạng tốt nhất20dB (122); K2 hard có97/140 ở10dB nhưng chỉ67 ở0dB và124 sạch. Do đó không gọi RobustScaler là noise winner duy nhất. Candidate c0 là CONDITIONAL cho môi trường gain/noise, soft K4 vẫn là lựa chọn ưu tiên clean. Mọi kết luận phụ thuộc đúng white Gaussian realizations đã lưu.\n\n![MFCC trade-offs](../../experiments/bt1_bt2/advanced_v1/figures/mfcc_robustness_tradeoffs.png)\n'
md=[read_json(p) for p in (OUT/'corruptions').rglob('*.json')];noise=[m for m in md if m['achieved_snr'] is not None];text+=f"\nCorruption integrity: {len(md)} file/condition arrays; max achieved-SNR deviation={max(abs(m['achieved_snr']-float(m['condition'][3:])) for m in noise):.3g}dB. Max peak={max(m['peak'] for m in md):.5f}; {sum(m['above_full_scale_count']>0 for m in md)} arrays có mẫu vượt±1 nhưng **không hard clip**.\n"
text+='\nFallback cho các mô hình chính (detector / region, từngcondition):\n\n|Method|Condition|Detector fallback|Region fallback|Technical failures|\n|---|---|---:|---:|---:|\n'
for n in ['fft_combined','mfcc_combined','mfcc_soft_tau10.0','mfcc_c0_suppressed']:
 for c in CONDITIONS[1:]:
  b=read_json(OUT/'robustness'/n/c/'benchmark.json');text+=f"|{n}|{c}|{b['detector_fallback_count']}|{b['region_fallback_count']}|{b['failure_count']}|\n"
p.write_text(text)
p=Path('reports/bt1_bt2/FINAL_CANDIDATE_COMPARISON.md');p.write_text(p.read_text()+'\n## Noise frontier bổ sung\n\nSuppress c0 K4:126 sạch,122/96/82 ở20/10/0dB và126 ởcảhai gain; đây là candidate noise/gain CONDITIONAL đáng giữ hơn một kết luận chỉ chọn RobustScaler. K2 hard124 sạch,122/97/67 dướinoise cho thấy ít prototype có thể giúp ở10dB nhưng kém ở0dB. Không có noise winner MFCC chung cho mọiSNR. Các fold checkpoints đã lưu; chưa refit toàntrain các candidate phụ. Xem [full robustness trade-off](ROBUSTNESS_REPORT.md).\n')
p=Path('reports/bt1_bt2/ADVANCED_RESEARCH_REPORT.md');p.write_text(p.read_text()+'\n## Diễn giải chi phí reuse\n\nFit seconds của soft/Fisher là thời gian load/reuse model và thiết lập score/weights, **không** bao gồm chi phí KMeans đã được trả bởi control. Không dùng con số nhỏ này để tuyên bố soft train nhanh hơn hard. [Buffer sizes](../../experiments/bt1_bt2/advanced_v1/model_buffer_sizes.csv) lưu centers/scaler/weights và pickle bytes riêng cho từngfold.\n')
# Explicit config and provenance for presentation trade-off, without changing primary selection.
s=read_json(OUT/'final_selection.json');s.update(conditional_noise_candidates=['mfcc_c0_suppressed','mfcc_robust_scaler','mfcc_capacity_K2'],reason='No MFCC candidate dominates all SNR/gain/clean conditions');write_json(OUT/'final_selection.json',s)
print('Robustness frontier, metadata and fallback tables added')
