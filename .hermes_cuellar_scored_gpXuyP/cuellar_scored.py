# Run a scored Cuellar benchmark with an isolated Trackio/checkpoint smoke mode.
from pathlib import Path
import argparse, json, time, math, os
import numpy as np
import torch, trackio
from networks.full import train_channel as t
from networks.full.half_channel_experiments import suite as s
from reproduction.cuellar_original_3d_gan.model import Generator, Discriminator, generator_loss, discriminator_loss
p=argparse.ArgumentParser(); p.add_argument('mode',choices=['plan','smoke','live']); p.add_argument('out',type=Path); a=p.parse_args(); smoke=a.mode=='smoke'; project='channel_half_ablation_per_y'; name='cuellar-3dgan-pressure-a1-s42'; train_n,val_n=2996,801
cfg=dict(task='wall_pressure_to_velocity',architecture='Cuellar_A_pressure_only_65',seed=42,batch_size=4,epochs=20,lr=1e-4,adversarial_weight=.001,precision='bf16_autocast',normalization_scheme='train_per_field_per_y_v1',grid=[64,65,64],split={'train':[200,3196,1],'validation':[200,1001,1]},test_loaded=False)
if a.mode=='plan': print(json.dumps(cfg)); raise SystemExit
if not smoke: assert trackio.SQLiteStorage.get_run_config(project,'dainty-sunset-0') and trackio.SQLiteStorage.get_run_config(project,name) is None
else: assert os.environ.get('TRACKIO_DIR'); name+='-smoke'
torch.manual_seed(42); torch.set_num_threads(2); dev='cuda'; fmt=torch.channels_last_3d; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); width=4 if smoke else 64; nx=8 if smoke else 64
G=Generator(65,architecture='A',width=width).to(dev,memory_format=fmt); D=Discriminator((nx,65,nx),architecture='A',**({'dense_units':8} if smoke else {})).to(dev,memory_format=fmt); og=torch.optim.Adam(G.parameters(),lr=cfg['lr']); od=torch.optim.Adam(D.parameters(),lr=cfg['lr']); sch=torch.optim.lr_scheduler.ReduceLROnPlateau(og,patience=t.SCHEDULER_PATIENCE,factor=t.SCHEDULER_FACTOR)
run=trackio.init(project=project,name=name,config=cfg,embed=False,auto_log_gpu=False,auto_log_cpu=False); trackio.log({'phase/preload_started':1}); print('TRACKIO_STARTED',project,name,flush=True)
try:
 if smoke:
  tr=(torch.randn(5,1,nx,1,nx),torch.randn(5,3,nx,65,nx)); va=(torch.randn(5,1,nx,1,nx),torch.randn(5,3,nx,65,nx)); st=(*s._stats(tr[0]),*s._stats(tr[1])); selection={}
 else:
  begin=time.perf_counter(); data=s.prepare_data('wall_pressure_to_velocity',workers=4,log=True); elapsed=time.perf_counter()-begin; tr,va=data.train,data.val; st=(data.x_mean,data.x_std,data.y_mean,data.y_std); selection=data.selection; assert len(tr[0])==2*train_n and len(va[0])==2*val_n and not selection['test']['loaded']; trackio.log({'phase/load_and_normalize_seconds':elapsed}); print('PREP_DONE',elapsed,flush=True)
  fields=[tr[1][:,j] for j in range(3)]; frame=va[1][:2]; print('RAW_TRAIN_CENTER_MEANS_STD',[(m[0,-1].item(),sd[0,-1].item()) for m,sd in [(st[0],st[1]),(st[2],st[3])]],'FIRST_VALIDATION_SNAPSHOT_RANGES',[(float(v.min()),float(v.max())) for v in [va[0][:2],*frame.unbind(1)]],flush=True)
 xm,xs,ym,ys=[v.to(dev)[None,:,None,:,None] for v in st]; rng=torch.Generator().manual_seed(42)
 def batch(pair,idx):
  x,y=pair; return ((x[idx].to(dev)-xm)/xs).contiguous(memory_format=fmt),((y[idx].to(dev)-ym)/ys).contiguous(memory_format=fmt)
 best=math.inf
 for epoch in range(1,2 if smoke else 21):
  G.train(); D.train(); begin=time.perf_counter(); trsum=torch.zeros(3,device=dev,dtype=torch.float64)
  print('EPOCH_START',epoch,flush=True)
  for j,ix in enumerate(torch.randperm(len(tr[0]),generator=rng).split(4),1):
   x,y=batch(tr,ix); og.zero_grad(set_to_none=True); od.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pred=G(x); assert pred.shape==y.shape; dl=discriminator_loss(D(y),D(pred.detach()))
   dl.backward(); od.step(); D.requires_grad_(False)
   with torch.autocast('cuda',dtype=torch.bfloat16): gl=generator_loss(pred,y,D(pred)); mse=(pred.float()-y).square().mean()
   gl.backward(); og.step(); D.requires_grad_(True); trsum+=len(ix)*torch.stack((mse.detach(),gl.detach(),dl.detach()))
   if j==1 or j%100==0: print('TRAIN_BATCH',epoch,j,float(mse),flush=True)
  torch.cuda.synchronize(); train_s=time.perf_counter()-begin; begin=time.perf_counter(); G.eval(); sums=torch.zeros((3,65),device=dev,dtype=torch.float64)
  with torch.inference_mode():
   for j in range(0,len(va[0]),4):
    x,y=batch(va,slice(j,j+4));
    with torch.autocast('cuda',dtype=torch.bfloat16): pred=G(x)
    sums+=(pred.float()-y).square().mean((2,4),dtype=torch.float64).sum(0)
  norm=(sums/len(va[0])).cpu(); physical=norm*st[3].double().square(); score=float(norm.mean()); vals=(trsum/len(tr[0])).tolist(); assert np.isfinite([score,*vals]).all(); val_s=time.perf_counter()-begin; sch.step(score); best=min(best,score)
  metrics={'epoch':epoch,'train/mse':vals[0],'train/generator_loss':vals[1],'train/discriminator_loss':vals[2],'val/mse':score,'val/best_mse':best,'val/mse_dns_units':float(physical.mean()),'timing/train_epoch_s':train_s,'timing/val_epoch_s':val_s}
  for j,k in enumerate('uvw'): metrics[f'val/mse_{k}_dns_units']=float(physical[j].mean())
  if score==best:
   temp=a.out/'best.tmp'; torch.save(dict(model_state_dict=G.state_dict(),config=cfg,normalization=dict(zip(('x_mean','x_std','y_mean','y_std'),st)),selection=selection,epoch=epoch,val_mse=score,physical_mse_by_y=physical),temp); temp.replace(a.out/'ckpt_best.pt')
  np.savez(a.out/f'validation_epoch_{epoch:02d}.npz',physical_mse=physical.numpy(),normalized_mse=norm.numpy()); trackio.log(metrics); print('SCORE',json.dumps(metrics),flush=True)
finally: trackio.finish()
rows=trackio.SQLiteStorage.get_logs(project,name,scalar_only=True); scored=[r for r in rows if 'val/mse' in r]; assert len(scored)==(1 if smoke else 20),(len(scored),rows[:2]); ck=torch.load(a.out/'ckpt_best.pt',map_location='cpu',weights_only=True); assert abs(ck['val_mse']-min(r['val/mse'] for r in scored))<1e-8; print('VERIFIED',project,name,len(scored),ck['epoch'],ck['val_mse'],flush=True)
