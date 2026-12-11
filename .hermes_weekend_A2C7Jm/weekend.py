# Train each bounded A1 benchmark with matched normalization, Trackio, and reloadable checkpoints.
import argparse,json,math,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
JOBS=('b01','pressure','wp_vort','vort_vel','guastoni_near','guastoni_far','parikh')
def curl(u,axes):
 x,y,z=axes
 def periodic(a,axis,coord):
  step=np.diff(coord); np.testing.assert_allclose(step,step[0],rtol=1e-5); k=2*np.pi*np.fft.rfftfreq(len(coord),step[0]); shape=[1]*3; shape[axis]=len(k); return np.fft.irfft(np.fft.rfft(a,axis=axis)*(1j*k.reshape(shape)),n=len(coord),axis=axis)
 a,b,c=u; return np.stack([np.gradient(c,y,axis=1,edge_order=2)-periodic(b,2,z),periodic(a,2,z)-periodic(c,0,x),periodic(b,0,x)-np.gradient(a,y,axis=1,edge_order=2)])
def orient(a,side,axial=False):
 n=(a.shape[2]+1)//2
 return a[:,:,:n,:] if not side else a[:,:,-1:-n-1:-1,:]*np.array([-1,1,-1] if axial else [1,-1,1])[:,None,None,None]
def main():
 import torch,trackio
 from networks.full import train_channel as t
 from networks.full.half_channel_experiments import suite as s
 from reproduction.cuellar_original_3d_gan.model import Generator
 from reproduction.guastoni_convolutional_networks.model import FCN
 from reproduction.parikh_conditional_flow_matching.model import VelocityPrior,PressureOperator,SWAG,flow_matching_loss,pressure_training_loss,sample_velocity
 pa=argparse.ArgumentParser(); pa.add_argument('job',choices=JOBS); pa.add_argument('mode',choices=['smoke','live']); pa.add_argument('out',type=Path); a=pa.parse_args(); smoke=a.mode=='smoke'; job=a.job; out=a.out; planar=job.startswith('guastoni') or job=='parikh'; parikh=job=='parikh'; vort='vort' in job; cin=3 if job=='vort_vel' else 1; cout=1 if job in ('b01','pressure') else 3; project='channel_half_ablation_per_y'; name='weekend-1212-'+job+('-smoke' if smoke else ''); torch.manual_seed(42); torch.set_num_threads(2); dev='cuda'; torch.backends.cudnn.allow_tf32=False; epochs=1 if smoke else 15; batch=4; iy=6 if smoke else (20 if job!='guastoni_far' else 48); print('START',name,flush=True)
 def get_data():
  if smoke:
   w=8; xp=torch.rand(5,cin,w,65 if cin==3 else 1,w); yp=torch.rand(5,cout,w,65,w)
   if planar: xp=xp[:,:,:,0,:]; yp=yp[:,:,:,iy,:]
   return (xp,yp),(xp.clone(),yp.clone()),{},None
  pairs=[]; sels={}; ydist=None
  for label,store,rg in [('train',t.STORE_PATH,range(200,3196)),('validation',t.VALIDATION_STORE_PATH,range(200,1001))]:
   zz=t._open_data_zarr(store); axes=tuple(np.asarray(t._open_channel_axis(store,k),float) for k in 'xyz'); assert zz.shape[1:]==(5,128,129,128) and zz.chunks==(1,5,128,129,128); d=(axes[1][:65]-axes[1][0])/((axes[1][-1]-axes[1][0])/2); np.testing.assert_allclose(axes[1]-axes[1][0],axes[1][-1]-axes[1][::-1],atol=1e-7,rtol=1e-6)
   if ydist is None: ydist=d; reference=axes
   else:
    for k,l in zip(axes,reference): np.testing.assert_allclose(k,l,atol=1e-8,rtol=1e-7)
   nx=64; n=2*len(rg); xx=np.empty((n,cin,nx,nx) if planar else (n,cin,nx,65 if cin==3 else 1,nx),np.float32); uu=np.empty((n,cout,nx,nx) if planar else (n,cout,nx,65,nx),np.float32)
   def load(j):
    f=np.asarray(zz[rg[j]],dtype=np.float32); assert np.isfinite(f).all(); omega=curl(f[:3],axes) if vort else None
    for wall in (0,1):
     frame=f if not wall else f[:,:,::-1,:]; p=frame[3,::2,0,::2]; q=frame[4,::2,:65,::2]; pr=frame[3,::2,:65,::2]; v=orient(f[:3],wall)[:,::2,:,::2]; om=orient(omega,wall,True)[:,::2,:,::2] if vort else None; row=2*j+wall
     if planar: xx[row,0]=p; uu[row]=v[:,:,iy,:]
     elif job=='vort_vel': xx[row]=om; uu[row]=v
     else: xx[row,0,:,0,:]=p; uu[row]=om if job=='wp_vort' else q[None] if job=='b01' else pr[None]
   with ThreadPoolExecutor(max_workers=4) as pool:
    for j in range(0,len(rg),24):
     list(pool.map(load,range(j,min(j+24,len(rg)))));
     if j%240==0: print('PRELOAD',label,j,len(rg),flush=True)
   pairs.append((torch.from_numpy(xx),torch.from_numpy(uu))); sels[label]={'uri':f's3://{t.S3_BUCKET}/{store}/data.zarr','slice':[rg.start,rg.stop,1],'examples':n}
  return *pairs,sels,ydist
 if job=='b01': m=Generator(65,architecture='A',out_channels=1,width=4 if smoke else 64)
 elif parikh: m=VelocityPrior(width=8 if smoke else 128)
 elif planar:
  m=FCN()
  for node in m.modules():
   if isinstance(node,torch.nn.Conv2d): node.padding_mode='zeros'; assert node.padding_mode=='zeros'
 else: m=t.make_model(dict(c=64,n_blocks=15,dy=65,in_ch=cin,out_ch=cout),dev)
 m=m.to(dev); fmt=torch.channels_last if planar else torch.channels_last_3d; m.to(memory_format=fmt)
 op=PressureOperator(width=8 if smoke else 64).to(dev,memory_format=fmt) if parikh else None; swag=SWAG(op) if op is not None else None; opto=torch.optim.Adam(op.parameters(),lr=.001) if parikh else None
 opt=torch.optim.Adam(m.parameters(),lr=.001 if planar else .0001); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5); config=dict(job=job,epochs=epochs,padding='zeros',seed=42,batch=batch,target_y_index=iy if planar else None,precision='BF16 autocast for training; FP32 validation',test_loaded=False)
 run=trackio.init(project=project,name=name,config=config,embed=False,auto_log_gpu=False,auto_log_cpu=False); print('TRACKIO',project,name,flush=True)
 try:
  t0=time.perf_counter(); tr,va,sel,dist=get_data(); print('PREP_SECONDS',time.perf_counter()-t0,flush=True)
  def fit(a):
   b=a.unsqueeze(3) if planar else a; return s._stats(b)
  stats=(*fit(tr[0]),*fit(tr[1]));
  def move(v): return v.flatten().to(dev)[None,:,None,None] if planar else v.to(dev)[None,:,None,:,None]
  xm,xs,ym,ys=[move(v) for v in stats]; xrand=torch.Generator().manual_seed(42)
  def batches(pair,ids):
   x,y=pair; norm=lambda a,b,c: ((a[ids].to(dev)-b)/c).contiguous(memory_format=fmt); return norm(x,xm,xs),norm(y,ym,ys)
  best=math.inf; best_epoch=0
  for ep in range(1,epochs+1):
   m.train(); start=time.perf_counter(); tn=0.; pa=0.;
   if op is not None: op.train()
   for j,ix in enumerate(torch.randperm(len(tr[0]),generator=xrand).split(batch),1):
    x,y=batches(tr,ix); opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16): loss=flow_matching_loss(m,y) if parikh else (m(x).float()-y).square().mean()
    loss.backward(); opt.step(); tn+=loss.detach().float().item()*len(ix)
    if parikh:
     opto.zero_grad(set_to_none=True); k=(j*7)%33 if not smoke else 0; l=(j*11)%33 if not smoke else 0; width=32 if not smoke else 8
     v=pressure_training_loss(op,y[...,k:k+width,l:l+width].contiguous(),x[...,k:k+width,l:l+width].contiguous())
     v.backward(); opto.step(); pa+=v.detach().item()*len(ix)
    if j==1 or j%100==0: print('BATCH',ep,j,math.ceil(len(tr[0])/batch),flush=True)
   train_s=time.perf_counter()-start; m.eval(); total=0.; size=0; mean=0.; pressure=0.; profile=None
   if parikh: op.eval(); swag.eval()
   with torch.inference_mode():
    with torch.random.fork_rng(devices=[0]):
     torch.manual_seed(739)
     for j in range(0,len(va[0]),batch):
      x,y=batches(va,slice(j,j+batch)); size+=len(x)
      if parikh: total+=float(flow_matching_loss(m,y))*len(x); pressure+=float((op(y)-x).square().mean())*len(x)
      else:
       err=(m(x)-y).square(); dims=(0,2,3) if planar else (0,2,4); row=err.mean(dims,dtype=torch.float64)*len(x); row=row.cpu(); profile=row if profile is None else profile+row; sel_err=err[:,:,:,1:,:] if job=='pressure' else err; yy=y[:,:,:,1:,:] if job=='pressure' else y; total+=float(sel_err.mean())*len(x); mean+=float(yy.square().mean())*len(x)
   score=total/size; assert math.isfinite(score); scheduler.step(score)
   if parikh and (ep in (5,10,15) or smoke):
    swag.collect(); torch.save(swag.state_dict(),out/'swag.pt')
   row={'epoch':ep,'timing/train_epoch_s':train_s}; row.update({'train/flow_loss':tn/len(tr[0]),'val/flow_loss':score,'val/forward_pressure_mse':pressure/size,'train/forward_pressure_mse':pa/len(tr[0])} if parikh else {'train/mse':tn/len(tr[0]),'val/mse':score,'val/mean_only_mse':mean/size})
   if profile is not None: np.savez(out/f'epoch_{ep:02d}_profiles.npz',network=(profile/size).numpy(),dns=(profile/size*stats[3].double().square().reshape(profile.shape)).numpy())
   if score<best:
    best=score; best_epoch=ep; tmp=out/'checkpoint.tmp'; torch.save(dict(model=m.state_dict(),stats=stats,selection=sel,config=config,epoch=ep,score=score,d_over_h=dist.tolist() if dist is not None else None),tmp); tmp.replace(out/'ckpt_best.pt')
   trackio.log(row); print('SCORE',json.dumps(row),flush=True)
  if parikh:
   m.load_state_dict(torch.load(out/'ckpt_best.pt',map_location=dev,weights_only=True)['model']); operator=op if smoke else swag; sz=2 if smoke else 8; draws=2 if smoke else 8; steps=2 if smoke else 250; rows=[]; gen=torch.Generator(device=dev).manual_seed(202); idx=np.linspace(0,len(va[0])-1,sz,dtype=int)
   for i in idx:
    x,y=batches(va,slice(int(i),int(i)+1)); preds=torch.stack([sample_velocity(m,pressure=x,operator=operator,steps=steps,generator=gen).detach() for _ in range(draws)]); assert torch.isfinite(preds).all(); avg=preds.mean(0); lo,hi=torch.quantile(preds,torch.tensor([.05,.95],device=dev),dim=0); rows.append([float((avg-y).square().mean()),float(((lo<=y)&(y<=hi)).float().mean()),float(preds.var(0,unbiased=False).mean()),float((preds-y).square().mean())]);
   values=np.asarray(rows); np.savez(out/'ensemble_metrics.npz',values=values,idx=idx,draws=draws,steps=steps); trackio.log(dict(zip(['ensemble/mean_mse','ensemble/empirical_90pct_coverage','ensemble/variance','ensemble/member_mse'],values.mean(0).tolist())))
 finally: trackio.finish()
 logs=trackio.SQLiteStorage.get_logs(project,name,scalar_only=True); key='val/flow_loss' if parikh else 'val/mse'; values=[float(r[key]) for r in logs if key in r]; check=torch.load(out/'ckpt_best.pt',map_location='cpu',weights_only=True); assert len(values)==epochs and math.isclose(min(values),check['score'],rel_tol=1e-7) and best_epoch==check['epoch']; result=dict(run=name,status='complete',best_score=best,best_epoch=best_epoch,key=key,epochs=epochs,selection=sel,config=config); (out/'summary.json').write_text(json.dumps(result)); print('VERIFIED',json.dumps(result),flush=True)
if __name__=='__main__': main()
