"""Published optional region selector; original middle/D2 remain in segmentation."""
import numpy as np
from xltn.segmentation import region_selection
def region(x,seg,kind,config):
 r=region_selection(x,seg,config,'middle' if kind in ('activity','flux') else kind)
 if kind in ('activity','flux'):
  n=r['n_frames'];opts=[]
  for i in range(len(r['frame_starts'])-n+1):
   score=-r['active'][i:i+n].mean() if kind=='activity' else np.median(r['flux'][i+1:i+n]) if n>1 else 0
   opts.append((score,i))
  i=min(opts)[1];r['indices']=np.arange(i,i+n);r['start']=int(r['frame_starts'][i]);r['end']=int(r['frame_ends'][i+n-1])
 return r
