"""Delete retired BT1/BT2 delivery after preserving active evidence; never creates archives."""
from pathlib import Path
import shutil
from xltn.artifacts import *

ROOT=Path.cwd();OUT=Path('experiments/bt1_bt2/final')

def main():
    if (OUT/'cleanup_manifest.json').exists():raise ValueError('Cleanup already recorded')
    keep=OUT/'development_prior';scope=[]
    # These MFCC artifacts remain active inputs for the user's subsequent Stage A/B audit.
    initial=Path('experiments/bt1_bt2/histogram_v1')
    for folder in (initial/'clean').iterdir():
        summary=folder/'summary.json'
        if not summary.exists():continue
        c=read_json(summary)['config']
        if c['family']!='mfcc' or c['region']!='middle':continue
        target=keep/'initial_h1'/folder.name;shutil.copytree(folder,target)
        scope.append(dict(origin=str(folder),path=str(target),purpose='active BT2 development evidence; same-family historical parameter scope'))
    for folder in (initial/'robustness').iterdir():
        if folder.name.startswith(('mfcc','baseline_mfcc')):
            target=keep/'initial_h1_robustness'/folder.name;shutil.copytree(folder,target)
    for name in ['guard.json','HISTOGRAM_FRONTEND_LOCK.json','clean_summary.json','robustness_summary.json','candidate_selection.json']:
        if (initial/name).exists():
            target=keep/'initial_h1_metadata'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(initial/name,target)
    write_json(keep/'provenance.json',scope)
    required=['FINALIZATION_REPORT.md','REPORT_EVIDENCE_INDEX.md','REPOSITORY_CLEANUP_REPORT.md',
        'LITERATURE_REQUIREMENT_AUDIT.md','BASELINE_TRACEABILITY_MATRIX.md','BASELINE_IMPLEMENTATION_CORRECTIONS.md',
        'BASELINE_VERIFICATION_REPORT.md','HISTOGRAM_REFERENCE_IMPLEMENTATION.md','HISTOGRAM_BOUNDARY_CALIBRATION.md',
        'HISTOGRAM_BASELINE_REPORT.md','HISTOGRAM_BT1_REASSESSMENT.md','HISTOGRAM_BT2_REASSESSMENT.md',
        'HISTOGRAM_FAIR_COMPARISON.md','HISTOGRAM_FINAL_METHOD_RECOMMENDATION.md','CONTRIBUTION_TRACKER_BT1_BT2.md']
    paths=[Path('demo'),Path('archive/bt1_bt2'),Path('experiments/phase02_03'),Path('configs/phase23'),Path('configs/histogram'),Path('configs/config.yaml'),Path('configs/bt1'),Path('configs/bt2'),Path('src/xltn/experiments'),Path('src/xltn/presentation/cli.py'),Path('tests/bt1/test_histogram.py')]
    paths += [p for p in Path('experiments/bt1_bt2').iterdir() if p.name!='final']
    paths += [p for task in ['bt1','bt2'] for p in (Path('models')/task).iterdir()]
    paths += [p for p in Path('configs/final').iterdir() if p.name not in ['dsp.json','histogram_frontend.json','delivery_registry.json','run_defaults.json']]
    paths += [p for p in Path('reports/bt1_bt2').iterdir() if p.is_file() and p.name not in required]
    shared_scripts={'run_phase01.py','build_phase01_report.py','verify_phase01.py','phase01_contributions.py','phase01_error_examples.py','phase01_segmentation_ablation.py'}
    delivery_scripts={'build_final_notebooks.py','evaluate_vowels.py','train_vowels.py','verify_final_delivery.py','finalize_cleanup.py','write_final_reports.py','README.md'}
    paths += [p for p in Path('scripts').iterdir() if p.name not in shared_scripts|delivery_scripts]
    # Retire task-specific command wrappers that selected the old frontend; Shared Core remains intact.
    paths += [Path('src/xltn/bt1/cli.py'),Path('src/xltn/bt2/cli.py')]
    manifest=[];bytes_removed=0
    for p in paths:
        if not p.exists():continue
        fs=[p] if p.is_file() else [f for f in p.rglob('*') if f.is_file()]
        for f in fs:
            size=f.stat().st_size;manifest.append(dict(path=str(f),bytes=size,sha256=sha256(f),reason='retired task pipeline,unused duplicate or superseded artifacts; current evidence promoted first'));bytes_removed+=size
    # Registry is the live dependency allowlist; every checkpoint/prediction must survive.
    registry=read_json('configs/final/delivery_registry.json')
    live=[Path(registry[k]) for k in ['dsp','frontend_spec','manifest','folds','test_manifest']]
    for entry in registry['methods'].values():
        live += [Path(entry[k]) for k in ['predictions','metrics','official_predictions','official_metrics']]
        live += [Path(s['path']) for s in [entry['all_train'],*entry['folds'].values()]]
    for target in live:
        assert target.exists(),target
        assert not any(target==p or target.is_relative_to(p) for p in paths),target
    write_json(OUT/'cleanup_manifest.json',dict(removed=manifest,removed_bytes=bytes_removed,active_registry='configs/final/delivery_registry.json',
        retained_shared=['experiments/phase01','src/xltn/common','src/xltn/bt3','src/xltn/bt4','configs/dsp_baseline.json','configs/dsp_candidates.json','preflight'],
        histogram_mfcc_evidence_retained_for_next_request=True,no_new_archive=True))
    for p in paths:
        if p.is_dir():shutil.rmtree(p)
        elif p.exists():p.unlink()
    print('Deleted',len(manifest),'files,',round(bytes_removed/2**20,2),'MiB; no new archive')

if __name__=='__main__':main()
