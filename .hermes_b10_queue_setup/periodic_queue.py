# Wait for verified Cuellar completion, then run and score the single authorized padding ablation.
import io,json,math,os,re,shutil,subprocess,sys,time,traceback
from pathlib import Path
import torch,trackio
from networks.full import train_channel as t
q=Path(sys.argv[1]); b=q.parent; pre=b/'cuellar-scored-7485r9uj'; plan=json.loads((q/'manifest.json').read_text()); project=plan['project']; name=plan['run']; cmd=plan['argv']; base=plan['baseline']; fs=t._s3fs()
def mark(k,v):
 tmp=q/(k+'.tmp'); tmp.write_text(json.dumps(v)); tmp.replace(q/k)
def scores(project,run): return [float(r['val/mse']) for r in trackio.SQLiteStorage.get_logs(project,run,scalar_only=True) if 'val/mse' in r]
def exitcheck(path): return (path/'exit_code').read_text().strip() if (path/'exit_code').exists() else None
def resources():
 g,u=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')); mem=int(next(l.split()[1] for l in Path('/proc/meminfo').open() if l.startswith('MemAvailable:')))*1024
 for ln in Path('/proc/self/cgroup').read_text().splitlines():
  if ln.startswith('0::'):
   root=Path('/sys/fs/cgroup'); node=root/ln.split(':',2)[2].lstrip('/')
   while node.is_relative_to(root):
    if (node/'memory.max').is_file() and (lim:=(node/'memory.max').read_text().strip())!='max': mem=min(mem,int(lim)-int((node/'memory.current').read_text()))
    if node==root: break
    node=node.parent
 return g>=38000 and u<10 and mem>=48*1024**3 and shutil.disk_usage(q).free>=3*1024**3
try:
 mark('state','waiting_for_cuellar'); deadline=time.monotonic()+12*3600
 while exitcheck(pre) is None:
  assert time.monotonic()<deadline,'Cuellar wait expired'; time.sleep(45)
 assert exitcheck(pre)=='0'; log=(pre/'job.log').read_text(); assert 'VERIFIED channel_half_ablation_per_y cuellar-3dgan-pressure-a1-s42 20 ' in log; rows=scores(project,'cuellar-3dgan-pressure-a1-s42'); ck=torch.load(pre/'ckpt_best.pt',weights_only=True,map_location='cpu'); assert len(rows)==20 and math.isclose(ck['val_mse'],min(rows),abs_tol=1e-8); del ck
 assert not trackio.SQLiteStorage.get_run_config(project,name)
 for i in range(20):
  if resources(): break
  time.sleep(30)
 else: raise RuntimeError('GPU/RAM/disk not available after Cuellar')
 env=dict(os.environ,TMPDIR=str(q)); mark('state','launching_b10')
 with (q/'job.log').open('xb') as out:
  child=subprocess.Popen(cmd,stdout=out,stderr=out,env=env); mark('child_pid',child.pid); mark('state','b10_running'); rc=child.wait()
 mark('training_exit',rc); assert rc==0
 log=(q/'job.log').read_text()[-200000:]; m=list(re.finditer(r'^\{\s*\n +"val_mse"',log,re.M)); assert m; summary=json.JSONDecoder().raw_decode(log[m[-1].start():])[0]; rows=scores(project,name); matched=rows[:14]; assert 14<=summary['epochs_completed']<=15 and summary['stop_reason'] in ('epoch_cap','early_stopping') and len(rows)==summary['epochs_completed'] and math.isclose(summary['val_mse'],min(rows),abs_tol=1e-8)
 ck=torch.load(io.BytesIO(fs.cat_file(summary['checkpoint_uri'].removeprefix('s3://'))),weights_only=True,map_location='cpu'); assert ck['config']['arch']['padding_xz']=='circular' and ck['config']['data_selection']==base['selection']
 score=min(matched); gate=base['val_mse']*1.01; decision={'b10_val_mse_matched_14_epochs':score,'b10_best_all_epochs':summary['val_mse'],'zero_padding_c64_val_mse':base['val_mse'],'maximum_accepted':gate,'next_b01_padding_xz':'circular' if score<=gate else 'zeros','b01_launched':False}; mark('summary.json',summary); mark('decision.json',decision); mark('state','complete'); print('VERIFIED',json.dumps(decision),flush=True); mark('exit_code',0)
except BaseException:
 traceback.print_exc(); mark('state','blocked'); mark('exit_code',1); raise
