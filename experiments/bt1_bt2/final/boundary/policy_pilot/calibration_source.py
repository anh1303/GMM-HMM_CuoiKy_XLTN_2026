"""Small sequential calibration to agent visual references, never recognition labels/scores."""
from pathlib import Path
import numpy as np
from xltn.artifacts import read_csv,read_json,write_json,write_csv,digest,sha256
from xltn.data import load_audio
from xltn.experiments import histogram as h

OUT=Path('experiments/bt1_bt2/histogram_boundary_v1')
LABELS=Path('experiments/bt1_bt2/histogram_v1/agent_annotations/labels_provisional.csv')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(source=str(LABELS),source_sha256=sha256(LABELS),
        authorization='User explicitly authorized agent-created signal labels for boundary optimization without listening confirmation',
        label_source='Codex visual waveform/spectrogram review, no auditory verification',
        split='existing annotation role: 19 fit, 6 heldout; no audio train/test split changed',
        candidates='original sigma1; sigma2; sigma3; padding0/10 on fit-selected smoothing; all other settings fixed',
        candidate_limit=5,new_recognition_fits=0,
        rationale='four fit examples have spurious low-energy histogram modes and long boundary overhang; smooth histogram more, then reduce padding',
        objective='fit-only mean positive boundary error outside annotated uncertainty; no accuracy or weighted composite score',
        acceptance='no full fallback, threshold fallback <=2/19; under95percent coverage cases <= original+1',
        stopping_rule='one smoothing and one padding step; no W/bin/frame/min-duration/recognition search; heldout read only after final lock')
    if (OUT/'calibration_protocol.json').exists():raise ValueError('Calibration already executed; do not retune')
    write_json(OUT/'calibration_protocol.json',protocol)
    rows=read_csv(LABELS);assert len([r for r in rows if r['role']=='fit'])==19
    dsp=read_json('configs/dsp_baseline.json');audio={r['file_id']:load_audio(r['relative_path'])[0] for r in rows}
    all_records=[];summaries=[]
    def measure(name,spec,role):
        records=[]
        for r in rows:
            if r['role']!=role:continue
            s,_,_=h.detect(audio[r['file_id']],dsp,'H1',spec)
            onset,offset=s.start/16000,s.end/16000;lo,hi=float(r['onset_s']),float(r['offset_s'])
            overlap=max(0,min(offset,hi)-max(onset,lo));union=max(offset,hi)-min(onset,lo)
            outside=[max(float(r['onset_low_s'])-onset,0,onset-float(r['onset_high_s'])),
                     max(float(r['offset_low_s'])-offset,0,offset-float(r['offset_high_s']))]
            records.append(dict(candidate=name,role=role,file_id=r['file_id'],start_s=onset,end_s=offset,
                onset_error_ms=abs(onset-lo)*1000,offset_error_ms=abs(offset-hi)*1000,
                outside_uncertainty_mean_ms=float(np.mean(outside)*1000),iou=overlap/union,
                coverage=overlap/(hi-lo),fallback=s.fallback,full_fallback='FULL:' in s.fallback))
        summary=dict(candidate=name,role=role,spec=spec,n=len(records),
            onset_mae_ms=float(np.mean([r['onset_error_ms'] for r in records])),
            offset_mae_ms=float(np.mean([r['offset_error_ms'] for r in records])),
            outside_uncertainty_mean_ms=float(np.mean([r['outside_uncertainty_mean_ms'] for r in records])),
            mean_iou=float(np.mean([r['iou'] for r in records])),
            coverage_under95=sum(r['coverage']<.95 for r in records),
            full_fallback=sum(r['full_fallback'] for r in records),fallback=sum(bool(r['fallback']) for r in records))
        all_records.extend(records);summaries.append(summary);return summary
    original=measure('original',h.ADAPTED,'fit')
    for sigma in [2.,3.]:measure(f'sigma{int(sigma)}',dict(h.ADAPTED,smoothing_sigma=sigma),'fit')
    def choose(candidates):
        valid=[s for s in candidates if s['full_fallback']==0 and s['fallback']<=2 and s['coverage_under95']<=original['coverage_under95']+1]
        if not valid:raise ValueError('No boundary candidate meets coverage/fallback constraints')
        return min(valid,key=lambda s:(s['outside_uncertainty_mean_ms'],s['spec']['smoothing_sigma'],s['spec']['padding_ms']))
    smoothing=choose(summaries[:])
    for padding in [0,10]:measure('selected_smoothing_pad'+str(padding),dict(smoothing['spec'],padding_ms=padding),'fit')
    winner=choose(summaries[:])
    write_json(OUT/'CALIBRATED_FRONTEND_SPEC.json',dict(frontend='H1',spec=winner['spec'],
        chosen_on='19 fit visual reference annotations only',candidate=winner['candidate'],
        source_sha256=sha256(LABELS),frontend_family='unchanged energy-only weighted histogram',
        detector_does_not_use_manual_labels_at_inference=True,recognition_results_not_consulted=True,
        label_status='AGENT_VISUAL_REFERENCE_AUTHORIZED_BY_USER; not independent human ground truth',
        original_lock='experiments/bt1_bt2/histogram_v1/HISTOGRAM_FRONTEND_LOCK.json',
        further_frontend_tuning_allowed=False))
    # Inspect heldout only after immutable selected specification has been written.
    before=measure('original',h.ADAPTED,'heldout');after=measure(winner['candidate'],winner['spec'],'heldout')
    write_json(OUT/'boundary_calibration_results.json',dict(fit=summaries[:-2],selected=winner,
        heldout_before=before,heldout_after=after,
        limit='small case-selected subset and agent visual references; boundary evidence is label-conditional, not independently confirmed GT'))
    write_csv(OUT/'boundary_calibration_predictions.csv',all_records)
    print('Selected',winner);print('HELDOUT BEFORE',before);print('HELDOUT AFTER',after)


if __name__=='__main__':main()
