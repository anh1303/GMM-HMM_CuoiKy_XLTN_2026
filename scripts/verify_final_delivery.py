"""Restart a real ipykernel per notebook, execute all cells via local IPC, save outputs.
Uses jupyter_client already installed; no internet or system-package installation.
"""
from pathlib import Path
import os,sys,json,time,uuid,queue
from jupyter_client import KernelManager
ROOT=Path(__file__).resolve().parents[1]
def execute(path):
 nb=json.loads(path.read_text());token=uuid.uuid4().hex;km=KernelManager(kernel_name='python3',transport='ipc',ip='/private/tmp/xltn-'+token,connection_file='/private/tmp/xltn-'+token+'.json');km.kernel_spec.argv[0]=sys.executable
 env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),MPLCONFIGDIR='/private/tmp/xltn_delivery_mpl',NUMBA_CACHE_DIR='/private/tmp/xltn_numba',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 km.start_kernel(cwd=str(ROOT),env=env);client=km.client();client.start_channels();client.wait_for_ready(timeout=120);count=0;started=time.perf_counter()
 try:
  for i,cell in enumerate(nb['cells']):
   if cell['cell_type']!='code':continue
   source=cell['source'] if isinstance(cell['source'],str) else ''.join(cell['source']);mid=client.execute(source,store_history=True,stop_on_error=True);outputs=[];deadline=time.monotonic()+240
   while True:
    if time.monotonic()>deadline:raise TimeoutError(f'{path.name} cell{i}')
    try:msg=client.get_iopub_msg(timeout=2)
    except queue.Empty:continue
    if msg['parent_header'].get('msg_id')!=mid:continue
    typ=msg['header']['msg_type'];c=msg['content']
    if typ=='stream':outputs.append(dict(output_type='stream',name=c['name'],text=c['text']))
    elif typ in ['display_data','execute_result']:
     out=dict(output_type=typ,data=c['data'],metadata=c.get('metadata',{}))
     if typ=='execute_result':out['execution_count']=c['execution_count']
     outputs.append(out)
    elif typ=='error':outputs.append(dict(output_type='error',ename=c['ename'],evalue=c['evalue'],traceback=c['traceback']))
    elif typ=='status' and c['execution_state']=='idle':break
   reply=client.get_shell_msg(timeout=20)
   while reply['parent_header'].get('msg_id')!=mid:reply=client.get_shell_msg(timeout=20)
   cell.update(outputs=outputs,execution_count=reply['content']['execution_count']);path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n');count+=1;print(path.name,'cell',i,'PASS' if reply['content']['status']=='ok' else 'FAIL',flush=True)
   if reply['content']['status']!='ok':raise RuntimeError(f"{path.name} cell{i}: "+reply['content'].get('ename','')+': '+reply['content'].get('evalue',''))
  nb['metadata']['xltn_execution']=dict(status='PASS',fresh_kernel=True,code_cells=count,seconds=time.perf_counter()-started,transport='local IPC',training=False,official_test=True);path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n');print(path.name,'COMPLETE',count,flush=True)
 finally:
  client.stop_channels();km.shutdown_kernel(now=True)
if __name__=='__main__':
 paths=[ROOT/p for p in sys.argv[1:]] or sorted((ROOT/'notebooks').glob('0[12]_*.ipynb'))
 for p in paths:execute(p)
