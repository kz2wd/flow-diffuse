# Time one pressure-only Cuéllar GAN epoch, separating preload, normalization and optimization.
import argparse,json,math,subprocess,time
from pathlib import Path
import numpy as np
import torch
from networks.full import train_channel as t
from networks.full.half_channel_experiments import suite as s
from reproduction.cuellar_original_3d_gan.model import Generator,Discriminator,generator_loss,discriminator_loss
p=argparse.ArgumentParser(); p.add_argument('mode',choices=['inventory','synthetic','live']); p.add_argument('--batch',type=int,default=4); p.add_argument('--out',type=Path); opt=p.parse_args()
uri=f'{t.S3_BUCKET}/{t.STORE_PATH}/data.zarr'; indices=range(200,3196); assert len(indices)==2996
if opt.mode=='inventory':
 z=t._open_data_zarr(); assert z.shape[1:]==(5,128,129,128) and z.chunks==(1,5,128,129,128); entries=t._s3fs().ls(uri,detail=True); sizes={r['name'].rsplit('/',1)[-1]:r['size'] for r in entries}; selected=[sizes[f'{i}.0.0.0.0'] for i in indices]; assert min(selected)>0; print('INVENTORY',len(selected),sum(selected),sum(selected)/2**30); print('GPU',subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader'],text=True).strip()); print('RAM',next(l.strip() for l in Path('/proc/meminfo').open() if l.startswith('MemAvailable:'))); quit()
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); torch.manual_seed(42); torch.set_num_threads(2); fmt=torch.channels_last_3d
G=Generator(65,architecture='A').to('cuda',memory_format=fmt); D=Discriminator((64,65,64),architecture='A').to('cuda',memory_format=fmt); og=torch.optim.Adam(G.parameters(),lr=1e-4); od=torch.optim.Adam(D.parameters(),lr=1e-4)
def step(x,y):
 og.zero_grad(set_to_none=True); od.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  pred=G(x); assert pred.shape==y.shape
  dl=discriminator_loss(D(y),D(pred.detach()))
 dl.backward(); od.step(); D.requires_grad_(False)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  gl=generator_loss(pred,y,D(pred)); mse=torch.nn.functional.mse_loss(pred,y)
 gl.backward(); og.step(); D.requires_grad_(True)
 return torch.stack((mse.detach(),gl.detach(),dl.detach()))
if opt.mode=='synthetic':
 xb=torch.randn(opt.batch,1,64,1,64,device='cuda').contiguous(memory_format=fmt); yb=torch.randn(opt.batch,3,64,65,64,device='cuda').contiguous(memory_format=fmt); times=[]
 for j in range(5):
  torch.cuda.synchronize(); begin=time.perf_counter(); losses=step(xb,yb); torch.cuda.synchronize(); times.append(time.perf_counter()-begin); assert torch.isfinite(losses).all(); print('SYNTHETIC_STEP',j,times[-1],losses.tolist(),flush=True)
 print('SYNTHETIC_RESULT',json.dumps(dict(batch=opt.batch,steady_seconds_per_batch=float(np.median(times[1:])),projected_train_minutes=float(np.median(times[1:]))*math.ceil(5992/opt.batch)/60,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,device=torch.cuda.get_device_name())),flush=True); quit()
assert opt.out is not None; z=t._open_data_zarr(); assert z.shape[1:]==(5,128,129,128); print('PRELOAD_START',uri,repr(indices),flush=True); begin=time.perf_counter(); x,y=s.load_halves(z,indices,'wall_pressure_to_velocity',workers=4); load=time.perf_counter()-begin; assert x.shape==(5992,1,64,1,64) and y.shape==(5992,3,64,65,64); print('PRELOAD_DONE',load,flush=True)
begin=time.perf_counter(); xm,xs=s._stats(x); ym,ys=s._stats(y); xm,xs,ym,ys=[v.to('cuda')[None,:,None,:,None] for v in (xm,xs,ym,ys)]; torch.cuda.synchronize(); norm=time.perf_counter()-begin; print('NORMALIZATION_DONE',norm,flush=True)
order=torch.randperm(len(x),generator=torch.Generator().manual_seed(42)); assert len(torch.unique(order))==5992; batch_ids=order.split(opt.batch); total=torch.zeros(3,device='cuda',dtype=torch.float64); transfer=0.; mathsec=0.; step_times=[]; print('EPOCH_START',len(batch_ids),flush=True); start=time.perf_counter()
for j,ix in enumerate(batch_ids,1):
 at=time.perf_counter(); xb=((x[ix].to('cuda')-xm)/xs).contiguous(memory_format=fmt); yb=((y[ix].to('cuda')-ym)/ys).contiguous(memory_format=fmt); torch.cuda.synchronize(); mid=time.perf_counter(); val=step(xb,yb); total+=len(ix)*val; torch.cuda.synchronize(); end=time.perf_counter(); transfer+=mid-at; mathsec+=end-mid; step_times.append(end-mid)
 if j==1 or j%25==0 or j==len(batch_ids):
  assert torch.isfinite(total).all(); print('BATCH',j,'/',len(batch_ids),'elapsed',end-start,'recent_step_s',float(np.median(step_times[-25:])),flush=True)
res=dict(load_seconds=load,normalization_seconds=norm,train_epoch_seconds=time.perf_counter()-start,batch_transfer_seconds=transfer,optimizer_loop_seconds=mathsec,batches=len(batch_ids),examples=len(order),batch=opt.batch,mean_losses=(total/len(order)).tolist(),min_steady_step_s=float(np.median(step_times[1:])),peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,device=torch.cuda.get_device_name(),validation=False,test=False,dtype='bf16_autocast'); opt.out.write_text(json.dumps(res,indent=2)); print('EPOCH_DONE',json.dumps(res),flush=True)
