# Compare frozen checkpoints at 101 validation snapshots and benchmark inference precision.
from pathlib import Path
import io,json,sys
import numpy as np,torch
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from networks.full import train_channel as t
from networks.full.half_channel_experiments import suite as s
from reproduction.cuellar_original_3d_gan.model import Generator
out=Path(sys.argv[1]); ids=list(range(200,1001,8)); assert len(ids)==101; dev='cuda'; torch.set_num_threads(3); torch.backends.cudnn.allow_tf32=False; fmt=torch.channels_last_3d; fs=t._s3fs(); val=t.VALIDATION_STORE_PATH; src=f'{t.S3_BUCKET}/{val}/data.zarr'; inv={r['name'].rsplit('/',1)[-1]:r['size'] for r in fs.ls(src,detail=True)}; size=sum(inv[f'{i}.0.0.0.0'] for i in ids); assert 0<size<4*2**30; print('READ',size,flush=True)
base='models/channel-1/channel_half_ablation_per_y_c64/dainty-sunset-0/ckpt_best.pt'; gp=Path('/home/chancrin/.cache/half-channel-runs/cuellar-scored-7485r9uj'); c=torch.load(io.BytesIO(fs.cat_file(base)),weights_only=True,map_location='cpu'); g=torch.load(gp/'ckpt_best.pt',weights_only=True,map_location='cpu'); assert c['config']['arch']==dict(c=64,n_blocks=15,dy=65,out_ch=3,in_ch=1) and g['epoch']==9 and (gp/'exit_code').read_text().strip()=='0'; assert g['selection']==c['config']['data_selection'] and g['selection']['validation']['uri']=='s3://'+src and not g['selection']['test']['loaded']; models=[t.make_model(c['config']['arch'],dev),Generator(65,architecture='A').cuda()]; stats=[c['config']['normalization'],g['normalization']]; keys=('x_mean','x_std','y_mean','y_std');
for k in keys: torch.testing.assert_close(torch.as_tensor(stats[0][k]),torch.as_tensor(stats[1][k]),rtol=1e-6,atol=1e-8)
for m,w in zip(models,[c,g]): m.load_state_dict(w['model_state_dict'],strict=True); m.eval().to(memory_format=fmt)
xm,xs,ym,ys=[torch.as_tensor(stats[0][k],device=dev)[None,:,None,:,None] for k in keys]; assert (xs>0).all() and (ys>0).all(); z=t._open_data_zarr(val); assert z.shape==(1001,5,128,129,128); yy=np.asarray(t._open_channel_axis(val,'y'),float); d=(yy[:65]-yy[0])/((yy[-1]-yy[0])/2); rr=[]; zz=[]; timing=[]
with torch.inference_mode():
 for j,i in enumerate(ids):
  p,u=s.load_halves(z,[i],'wall_pressure_to_velocity',workers=1); p=((p.cuda()-xm)/xs).contiguous(memory_format=fmt); ref=(u.cuda()-ym)/ys; preds=[m(p) for m in models]; rr.append(torch.stack([(v-ref).square().mean((2,4),dtype=torch.float64) for v in preds]).cpu().numpy()); zz.append(ref.square().mean((2,4),dtype=torch.float64).cpu().numpy());
  if j==0:
   for m in models:
    times=[[],[]]; drift=[]; b=p[:1]; truth=ref[:1]; original=m(b); origloss=(original-truth).square().mean().item()
    for n in range(18):
     for mode in ([0,1] if n%2==0 else [1,0]):
      start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True); start.record()
      with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bool(mode)): v=m(b)
      end.record(); end.synchronize();
      if n>=5: times[mode].append(start.elapsed_time(end))
      if mode: variant=v.float()
    timing.append(dict(ms=[float(np.median(v)) for v in times],speedup=float(np.median(times[0])/np.median(times[1])),example_fp32_mse=origloss,example_bf16_mse=(variant-truth).square().mean().item()))
  if j%10==0 or j==100: print('PROGRESS',j+1,flush=True)
err=np.asarray(rr); mean=np.asarray(zz); assert err.shape==(101,2,2,3,65) and mean.shape==(101,2,3,65) and np.isfinite(err).all(); a=err.mean((0,2)); ref=mean.mean((0,1)); sigma=ys.cpu().numpy().reshape(3,65); phys=a*sigma**2; delta=a[1]-a[0]; dp=phys[1]-phys[0]; np.testing.assert_allclose(dp,delta*sigma**2,atol=1e-12); 
fig=Figure(figsize=(12,6.2),layout='constrained'); FigureCanvasAgg(fig); ax=fig.subplots(2,3,sharex=True); colors=['#176c9c','#a43678'];
for r,metric in enumerate([delta,dp]):
 for k,lab in enumerate(['Streamwise $u$','Wall-normal $v$','Spanwise $w$']):
  p=ax[r,k]; p.axvspan(.5,1,color='#aaaaaa',alpha=.13); p.axhline(0,color='#555555',lw=1); p.plot(d,metric[k],color=colors[r],lw=2); p.set_xlim(0,1); p.grid(alpha=.2); p.ticklabel_format(axis='y',style='sci',scilimits=(-2,2));
  if r==0: p.set_title(lab)
  else: p.set_xlabel('Wall distance / half-gap')
ax[0,0].set_ylabel('Δ normalized MSE'); ax[1,0].set_ylabel('Δ DNS-space MSE\n(export velocity units²)'); fig.suptitle('Cuéllar minus 64-channel conv net · negative favors Cuéllar\n101 matched validation snapshots · both walls · shaded: outer half'); png=out/'gan_y101_difference.png'; fig.savefig(png,dpi=165); Image.open(png).verify();
far=d>=.5; bysnap=err.mean(2); gains=bysnap[:,1]-bysnap[:,0]; res=dict(count=len(ids),bytes=size,timing=timing,net=a.mean(-1).tolist(),outer_net=a[...,far].mean(-1).tolist(),outer_mean_only=ref[...,far].mean(-1).tolist(),outer_win_count=(gains[...,far].mean(-1)<0).sum(0).tolist(),outer_dns=phys[...,far].mean(-1).tolist(),center=a[...,-1].tolist()); np.savez_compressed(out/'gan_y101_metrics.npz',ids=ids,d_over_h=d,error=err,network=a,physical=phys,sigma=sigma,mean_only=mean); (out/'result.json').write_text(json.dumps(res)); print('RESULT',json.dumps(res),flush=True)
