# Score and time the frozen Cuéllar generator and 64-channel baseline on paired validation snapshots.
import io,json,re,sys,time
from pathlib import Path
import numpy as np,torch,trackio
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from networks.full import train_channel as t
from networks.full.half_channel_experiments import suite as s
from reproduction.cuellar_original_3d_gan.model import Generator
out=Path(sys.argv[1]); base=Path('/home/chancrin/.cache/half-channel-runs'); gan=base/'cuellar-scored-7485r9uj'; key='models/channel-1/channel_half_ablation_per_y_c64/dainty-sunset-0/ckpt_best.pt'; fs=t._s3fs(); val=t.VALIDATION_STORE_PATH; uri=f'{t.S3_BUCKET}/{val}/data.zarr'; ids=list(range(200,1001,40)); layers=[6,20,48]; show=[200,600,1000]; fmt=torch.channels_last_3d; torch.set_num_threads(3); torch.backends.cudnn.allow_tf32=False
entries={r['name'].rsplit('/',1)[-1]:r['size'] for r in fs.ls(uri,detail=True)}; size=sum(entries[f'{i}.0.0.0.0'] for i in ids); assert size==752010633; print('SELECTION',len(ids),size,flush=True)
c0=torch.load(io.BytesIO(fs.cat_file(key)),map_location='cpu',weights_only=True); c1=torch.load(gan/'ckpt_best.pt',map_location='cpu',weights_only=True); assert c0['config']['arch']==dict(c=64,n_blocks=15,dy=65,out_ch=3,in_ch=1) and c1['epoch']==9 and (gan/'exit_code').read_text().strip()=='0'; assert c0['config']['data_selection']==c1['selection'] and not c1['selection']['test']['loaded'] and c1['selection']['validation']['uri']=='s3://'+uri
models=[t.make_model(c0['config']['arch'],'cuda'),Generator(65,architecture='A').cuda()]; scales=[]
for m,c,cfg in zip(models,[c0,c1],[c0['config']['normalization'],c1['normalization']]):
 m.load_state_dict(c['model_state_dict'],strict=True); m.eval().to(memory_format=fmt); a=[torch.as_tensor(cfg[k],dtype=torch.float32,device='cuda')[None,:,None,:,None] for k in ('x_mean','x_std','y_mean','y_std')]; assert (a[1]>0).all() and (a[3]>0).all(); scales.append(a)
for a,b in zip(*scales): torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-8)
mx,sx,my,sy=scales[0]; z=t._open_data_zarr(val); coords=[np.asarray(t._open_channel_axis(val,a),dtype=float) for a in 'xyz']; x,y,zz=coords; h=(y[-1]-y[0])/2; d=(y[:65]-y[0])/h; x=x[::2]; zz=zz[::2]; assert z.chunks==(1,5,128,129,128) and np.all(np.diff(d)>0)
series=[]; means=[]; maps={}; fp=[]; timing={}; torch.cuda.set_per_process_memory_fraction(.65)
with torch.inference_mode():
 for i in ids:
  obs,dns=s.load_halves(z,[i],'wall_pressure_to_velocity',workers=1); a=((obs.cuda()-mx)/sx).contiguous(memory_format=fmt); target=dns.cuda(); targetn=(target-my)/sy; pr=[m(a) for m in models]; raw=[p*sy+my for p in pr]; err=torch.stack([(p-targetn).square().mean((2,4),dtype=torch.float64) for p in pr]); ref=targetn.square().mean((2,4),dtype=torch.float64); assert torch.isfinite(err).all(); series.append(err.cpu().numpy()); means.append(ref.cpu().numpy());
  uu=torch.stack([target,*raw],dim=1)[:,:,0,:,layers,:].cpu().numpy(); assert uu.shape==(2,3,64,3,64); arr=uu.transpose(0,1,3,2,4).astype(float); F=np.fft.fft2(arr,axes=(-2,-1),norm='forward'); fp.append([abs(F)**2,abs(F[:,1:]-F[:,:1])**2]);
  if i in show: maps[i]=[obs[0,0,:,0,:].numpy(),arr[0]]
  if i==ids[0]:
   b=a[:1].contiguous(memory_format=fmt); samples=[[],[]];
   for j in range(27):
    for k in ([0,1] if j%2==0 else [1,0]):
     start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True); start.record(); models[k](b); end.record(); end.synchronize();
     if j>=7: samples[k].append(start.elapsed_time(end))
   timing={'ms_batch1_fp32_no_tf32':[float(np.median(v)) for v in samples],'p10_p90':[np.percentile(v,[10,90]).tolist() for v in samples],'device':torch.cuda.get_device_name()}
  print('SNAPSHOT',i,flush=True)
errors=np.asarray(series); zero=np.asarray(means); assert errors.shape==(21,2,2,3,65); net=errors.mean((0,2)); nz=zero.mean((0,1)); sigma=sy.cpu().numpy().reshape(3,65); phys=net*sigma**2; pz=nz*sigma**2
with np.load(base/'b02-wall-mse-four-models/wall_mse_y_four_models.npz') as f:
 assert f['indices'].tolist()==ids and f['checkpoints'][1]=='s3://'+key; np.testing.assert_allclose(phys[0],f['mse'][1],rtol=.005,atol=1e-6)
colors=['#1b6a9d','#a13878']; labels=['64-ch conv net','Cuéllar generator'];
def new(size):
 fig=Figure(figsize=size,layout='constrained'); FigureCanvasAgg(fig); return fig
def save(fig,name):
 p=out/name; fig.savefig(p,dpi=155); Image.open(p).verify()
fig=new((11.5,6.5)); axs=fig.subplots(2,3,sharex=True)
for j in range(3):
 for row,(metric,ref) in enumerate([(net,nz),(phys,pz)]):
  ax=axs[row,j]; ax.plot(d,ref[j],':',color='gray',label='Training mean');
  for k in range(2): ax.plot(d,metric[k,j],color=colors[k],label=labels[k],lw=2)
  ax.grid(alpha=.2); ax.set(xlim=(0,1),ylim=(0,None));
  if row==0: ax.set_title('uvw'[j]);
  else: ax.set_xlabel('Wall distance / half-gap'); ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
axs[0,0].set_ylabel('Network-space MSE'); axs[1,0].set_ylabel('DNS-space MSE (export units²)'); fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3); fig.suptitle('Cuéllar vs. 64-channel pressure-only baseline\n21 validation snapshots · both walls · best checkpoints'); save(fig,'gan_mse.png')
def fold(a,axis):
 b=np.moveaxis(a,axis,-1); n=b.shape[-1]; k=np.arange(n//2+1); j=(-k)%n; return np.moveaxis(b[...,k]+b[...,j]*(k!=j),-1,axis)
pw,er=[fold(fold(np.stack([r[k] for r in fp]).mean((0,1)),-2),-1)[...,1:,1:] for k in range(2)]; k=np.arange(1,33); lamx=len(x)*(x[1]-x[0])/h/k; lamz=len(zz)*(zz[1]-zz[0])/h/k; w=k[:,None]*k[None,:]; short=(lamx[:,None]<1)&(lamz[None,:]<1); skill=1-er[...,short].sum(-1)/pw[0][...,short].sum(-1); power=pw[1:][...,short].sum(-1)/pw[0][...,short].sum(-1)
fig=new((11.5,4.4)); axs=fig.subplots(1,3,sharey=True); lev=[.1,.5,.9]; X=lamx[::-1]*200; Z=lamz[::-1]*200
for row,ax in enumerate(axs):
 a=(pw[:,row]*w)[:,::-1,::-1]; a/=a[0].max(); ax.contourf(X,Z,a[0].T,levels=[*lev,1.001],colors=['#d7dadd','#9ba1a7','#525b63']);
 for k in range(2):
  ls=[v for v in lev if a[k+1].min()<v<a[k+1].max()];
  if ls: ax.contour(X,Z,a[k+1].T,levels=ls,colors=[colors[k]],linestyles=['-' if k==0 else '--'],linewidths=1.6)
 ax.set(xscale='log',yscale='log',xlim=(X[0],X[-1]),ylim=(Z[0],Z[-1]),xlabel=r'$\lambda_x^+$',title=f'y index {layers[row]} · y⁺ ≈ {d[layers[row]]*200:.1f}'); ax.grid(alpha=.18)
axs[0].set_ylabel(r'$\lambda_z^+$'); fig.suptitle('Premultiplied u spectra · 21 shared snapshots, both walls\nNominal wall units; levels at 10%, 50%, 90% of DNS peak'); fig.legend(handles=[Patch(facecolor='#9ba1a7',label='DNS'),*[Line2D([0],[0],color=c,ls=l,label=n) for c,l,n in zip(colors,['-','--'],labels)]],loc='outside lower center',ncol=3); save(fig,'gan_spectra.png')
# Three snapshots, three depths, same scale across all truth/predictions and across all error panels.
mu=my.cpu().numpy()[0,0,0,layers,0]; velmax=max(abs(a-mu[None,:,None,None]).max() for _,a in maps.values()); errmax=max(abs(a[1:]-a[:1]).max() for _,a in maps.values()); pm=max(abs(p).max() for p,_ in maps.values());
for i,(pressure,a) in maps.items():
 fig=new((13.6,6.1)); ax=fig.subplots(3,6); pp=None
 for j in range(3):
  for k in range(6):
   v=ax[j,k]; v.set_xticks([]); v.set_yticks([])
   if k==0:
    if j!=1: v.axis('off'); continue
    pp=v.imshow(pressure.T,origin='lower',cmap='PRGn',norm=Normalize(-pm,pm)); v.set_title('Wall pressure')
   elif k<4: vel=v.imshow((a[k-1,j]-mu[j]).T,origin='lower',cmap='RdBu_r',norm=Normalize(-velmax,velmax));
   else: dif=v.imshow((a[k-3,j]-a[0,j]).T,origin='lower',cmap='PuOr_r',norm=Normalize(-errmax,errmax));
   if j==0 and k>0: v.set_title(['','DNS','64-ch conv net','Cuéllar','64-ch − DNS','Cuéllar − DNS'][k]);
   if k==1: v.set_ylabel(f'y index {layers[j]}\nd/h={d[layers[j]]:.3f}')
 for artist,panel,label in [(pp,[ax[1,0]],'Pressure'),(vel,ax[:,1:4].ravel().tolist(),"u − training mean"),(dif,ax[:,4:].ravel().tolist(),'Signed error')]: fig.colorbar(artist,ax=panel,orientation='horizontal',shrink=.75,pad=.04,label=label)
 fig.suptitle(f'Snapshot {i} · lower-wall u slices · x horizontal, z vertical'); save(fig,f'gan_slice_{i}.png')
# Trackio timestamp distances compare complete epoch cycles, not separately attributed training time.
from datetime import datetime
get=lambda p,n:[r for r in trackio.SQLiteStorage.get_logs(p,n,scalar_only=True) if 'val/mse' in r]; g=get('channel_half_ablation_per_y','cuellar-3dgan-pressure-a1-s42'); b=get('channel_half_ablation_per_y_c64','dainty-sunset-0'); assert len(g)==20 and len(b)==14
cycle=lambda r:float(np.median(np.diff([datetime.fromisoformat(v['timestamp']).timestamp() for v in r])));
bl=base/'b03-c64-0o_7p_wc'; baseline_files=sorted(f.name for f in bl.iterdir() if f.suffix!='.pt'); log=(bl/'job.log').read_text(errors='replace'); ep=re.split(r'(?m)^\s*epoch\s+\d+\s+train=',log); train=[]
for part in ep[:-1]:
 hits=re.findall(r'Train:\s*100%[^\r\n]*?\[(\d+(?::\d+)+)<',part);
 if hits: train.append(sum(int(x)*60**i for i,x in enumerate(reversed(hits[-1].split(':')))))
result=dict(normalized_mean=net.mean((1,2)).tolist(),physical_components=phys.mean(-1).tolist(),network_components=net.mean(-1).tolist(),energy_short=power.tolist(),skill_short=skill.tolist(),timing=timing,train_epoch_s=[float(np.median(train)) if len(train)==14 else None,float(np.median([r['timing/train_epoch_s'] for r in g]))],baseline_train_log_count=len(train),epoch_cycle_s=[cycle(b),cycle(g)],baseline_files=baseline_files,best_val=[min(r['val/mse'] for r in b),min(r['val/mse'] for r in g)],baseline_final_epoch=b[-1]['epoch']+1); (out/'result.json').write_text(json.dumps(result,indent=2)); np.savez_compressed(out/'gan_paired_metrics.npz',models=labels,ids=ids,y=d,normalized_errors=errors,mean_profile_errors=zero,normalization_scale=sigma,power=pw,spectral_error=er,lambda_x=lamx,lambda_z=lamz); print('RESULT',json.dumps(result),flush=True)
