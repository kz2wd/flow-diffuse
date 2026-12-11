# Supervise serial GPU jobs, persisting completion, time limits, and verified checkpoint/Trackio decisions.
from pathlib import Path
import json,math,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
mode=sys.argv[1]; root=Path(sys.argv[2]); smoke=mode=='smoke'; state=root/('smoke' if smoke else 'live'); state.mkdir(exist_ok=smoke)
def write(p,a):
 t=p.with_suffix('.tmp'); t.write_text(json.dumps(a,indent=2)); t.replace(p)
plan=json.loads((root/'manifest.json').read_text()); jobs=plan['jobs']; start=datetime.fromisoformat(plan['start_utc']).timestamp(); results=[]
if not smoke:
 assert (root/'smoke/exit_code').read_text()=='0'; write(state/'status.json',{'status':'waiting','start':plan['start_utc']});
 while time.time()<start: time.sleep(min(30,max(0,start-time.time())))
try:
 for job in jobs:
  name=job['job']; p=state/name
  if not smoke:
   if shutil.disk_usage(state).free<4*1024**3: raise RuntimeError('low disk')
   avail=int(next(l.split()[1] for l in Path('/proc/meminfo').open() if l.startswith('MemAvailable:')))*1024
   for ln in Path('/proc/self/cgroup').read_text().splitlines():
    if not ln.startswith('0::'): continue
    cg=Path('/sys/fs/cgroup'); a=cg/ln.split(':',2)[2].lstrip('/')
    while a.is_relative_to(cg):
     if (a/'memory.max').exists() and (v:=(a/'memory.max').read_text().strip())!='max': avail=min(avail,int(v)-int((a/'memory.current').read_text()))
     if a==cg: break
     a=a.parent
   gpu_deadline=time.time()+900
   while True:
    gpu,mem=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')); procs=subprocess.check_output(['ps','-eo','args'],text=True); busy=any(k in procs for k in ['half_channel_experiments.suite ','/cuellar-scored-7485r9uj/train.py live','/weekend.py ']);
    if gpu<10 and mem>=32000 and not busy: break
    if time.time()>=gpu_deadline: raise RuntimeError('GPU busy')
    time.sleep(30)
   if avail<64*1024**3: raise RuntimeError('low RAM')
   import trackio
   if trackio.SQLiteStorage.get_run_config(plan['project'],'weekend-1212-'+name): raise RuntimeError('duplicate Trackio run')
  try:
   p.mkdir(); cmd=(['timeout','--kill-after=30','70'] if smoke else [])+[sys.executable,'-B','-u',str(root/'weekend.py'),name,mode,str(p)]; write(p/'command.json',cmd); write(state/'status.json',{'status':'running','job':name,'results':results});
   with (p/'job.log').open('wb') as f:
    c=subprocess.Popen(cmd,stdout=f,stderr=f); write(p/'pid',c.pid); code=c.wait()
   write(p/'exit_code',code); assert code==0,(name,code)
   summary=json.loads((p/'summary.json').read_text()); assert summary['config']['job']==name and summary['epochs']==(1 if smoke else 15) and (p/'ckpt_best.pt').stat().st_size>0 and math.isfinite(summary['best_score']);
   if name=='parikh': assert (p/'ensemble_metrics.npz').is_file() and (p/'swag.pt').is_file()
   if not smoke: assert summary['selection']['train']['examples']==5992 and summary['selection']['validation']['examples']==1602 and not summary['config']['test_loaded']
  except Exception as exc:
   if smoke: raise
   event=dict(job=name,state='failed',reason=str(exc) or 'checkpoint or score verification failed'); results.append(event); write(state/'results.json',results); write(state/f'failure-{name}.json',event); print('FAILED',event,flush=True); continue
  results.append(dict(job=name,state='complete',summary=summary)); write(state/'results.json',results); print('VERIFIED',name,summary['best_score'],flush=True)
 else: write(state/'status.json',{'status':'complete_with_failures' if any(x['state']=='failed' for x in results) else 'complete','results':results});
 write(state/'exit_code',0)
except BaseException as exc:
 write(state/'status.json',{'status':'blocked','job':locals().get('name'),'reason':str(exc) or type(exc).__name__,'results':results}); write(state/'exit_code',1); raise
