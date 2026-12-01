"""Final matched capacity and leave-one-component-out controls; no baseline fit."""
from advanced_research import *
r=Research();selected=read_json(OUT/'stage_selection.json')['capacity_selected'];c=r.config(selected)
r.train('mfcc_soft_K3_tau10',dict(r.config('mfcc_combined'),tau=10.),reuse='mfcc_combined')
# Finalist initially tau10 at nominated K. Drop D2 / scaler as final-model controls,
# while soft -> hard reuses existing nominated-capacity prediction exactly.
full=dict(c,tau=10.)
r.train('mfcc_final_without_D2',dict(full,region='middle'))
r.train('mfcc_final_without_scaler',dict(full,standardize=False))
r.final()
