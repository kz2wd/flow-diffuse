# Render the implemented pressure-only model paths as SVG/HTML and Slack PNG diagrams.
from io import StringIO
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

out = Path(__file__).resolve().parent / 'model_architecture_plots'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
colors = {'input':'#38bdf8','learned':'#a78bfa','math':'#fbbf24','output':'#34d399'}
plots = [
 ('guastoni', 'Guastoni · FCN and FCN-POD', 'One pressure plane in, one velocity plane out. Train one model per target height.',[
 ('FCN', [('Wall pressure','[B,1,X,Z]','input'),('Five circular Conv–BN–ReLU blocks','64 → 128 → 256 → 256 → 128\n5×5 first; then 3×3','learned'),('Three linear 3×3 heads','Concatenate signed u′, v′, w′','learned'),('Velocity plane','[B,3,X,Z]','output')]),
 ('FCN-POD', [('Wall pressure','[B,1,X,Z]','input'),('Five conv/pool blocks','128 → 256 → 256 → 512 → 512\nReduce X and Z by ×16','learned'),('Linear coefficient head','[B,R,X/16,Z/16]','learned'),('Frozen POD synthesis','Decode and stitch 16×16 tiles','output')]),
 ('POD BASIS · TRAINING ONLY', [('Training velocity','Tile a single y plane','input'),('Joint u′,v′,w′ tiles','Flatten 16×16×3 → 768','math'),('Eigenvectors of tile Gram matrix','Retain the top R modes','math'),('Frozen basis Φ','Use for targets and synthesis','output')])], 'Changes from source: pressure only; signed linear FCN heads; documented FCN-POD pooling inference.'),
 ('parikh', 'Parikh · Flow matching and SWAG pressure guidance', 'A pressure-free velocity prior and a separate probabilistic pressure operator.',[
 ('TRAIN THE VELOCITY PRIOR', [('DNS velocity + noise','One plane + Gaussian x₀ + time t','input'),('Gaussian path','xₜ = t x₁ + σ(t) x₀','math'),('Time-conditioned U-Net','128 / 256 / 512 / 512','learned'),('Flow-matching MSE','Match analytic transport velocity','output')]),
 ('TRAIN THE PRESSURE OPERATOR', [('Paired DNS patches','Velocity [3] → pressure [1]','input'),('Residual pressure U-Net','64 / 128 / 128 / 128','learned'),('Pressure MSE','Collect weight checkpoints','math'),('SWAG posterior','Diagonal + low-rank covariance','output')]),
 ('INFERENCE · REPEAT OVER FLOW TIME', [('Start from noise','One SWAG draw per trajectory','input'),('Prior → endpoint prediction','x̂₁ = xₜ + (1 − t) vθ','learned'),('Predict pressure; mask residual','Differentiate through both nets','math'),('Norm-scaled correction','Euler update → velocity sample','output')])], 'Empty observation mask: bypass the pressure operator and sample the unconditional prior.'),
 ('cuellar', 'Cuéllar · Shared 3D-GAN for both papers', 'One wall-pressure plane to a jointly predicted velocity volume.',[
 ('GENERATOR', [('Wall pressure','[B,1,X,1,Z]','input'),('C9 stem + PReLU','Optional wall-parallel feature lift','learned'),('32 residual blocks','Scheduled Y lifts + global skip','learned'),('Linear C9 head','A/limited also have a C3 pre-head','learned'),('Velocity volume','[B,3,X,Y,Z]','output')]),
 ('DISCRIMINATOR · TRAINING ONLY', [('DNS or generated velocity','Does not see pressure directly','input'),('Strided C3 blocks','LeakyReLU; case-dependent depth','learned'),('Dense 1024 → logit','Stable real/fake BCE','learned'),('Generator objective','Velocity MSE + λ × adversarial BCE','output')]),
 ('PROJECT TARGETS · ALTERNATIVE CONFIGURATIONS', [('Case C · shallow slab','32 y planes','input'),('Case A · half-channel','64 native → 65 project planes','learned'),('Pressure-only follow-up','Uses same A-style generator path','output')])], 'Y=65 adds one learned output through asymmetric head padding; it is not an interpolated DNS plane.'),
 ('encinar', 'Encinar & Jiménez · Pressure-only spectral LSE', 'Closed-form PyTorch fit; no neural layers or optimizer.',[
 ('FIT · TRAINING ONLY', [('Paired pressure + velocity','All selected y planes','input'),('Periodic x–z FFTs','Keep components and y distinct','math'),('Mode-wise least squares','H = ⟨Û P̂*⟩ / (⟨|P̂|²⟩ + λ)','math'),('Frozen transfer + mean','One H per component, y and mode','output')]),
 ('PREDICT', [('New wall pressure','[B,1,X,Z]','input'),('Periodic x–z FFT','Discard spatial DC','math'),('Apply H and inverse FFT','Restore training velocity mean','math'),('Velocity volume or slice','[B,3,X,Y,Z]','output')])], 'No shear input. Missing pressure modes contribute zero fluctuation; the mean supplies spatial DC.')]

svgs=[]
for key,title,subtitle,rows,note in plots:
    height=1.62+1.28*len(rows)
    fig, ax = plt.subplots(figsize=(13.8,height),facecolor='#020617')
    fig.subplots_adjust(left=.023,right=.977,bottom=.04,top=.98)
    ax.set(xlim=(0,1),ylim=(0,height)); ax.axis('off')
    for x in [i/50 for i in range(51)]: ax.axvline(x,color='#182039',lw=.36,zorder=0)
    for i in range(int(height*6)+1): ax.axhline(i/6,color='#182039',lw=.36,zorder=0)
    ax.text(.014,height-.33,title,color='#f8fafc',fontsize=24,weight='bold',va='center')
    ax.text(.014,height-.69,subtitle,color='#c0ccde',fontsize=11,va='center')
    for idx,(label,nodes) in enumerate(rows):
        y=height-1.97-1.28*idx; gap=.027; left=.012
        w=(.976-gap*(len(nodes)-1))/len(nodes)
        ax.text(left,y+.9,label,color='#94a3b8',fontsize=9,weight='bold')
        for i,(name,desc,kind) in enumerate(nodes):
            x=left+i*(w+gap)
            if i and not label.startswith('PROJECT TARGETS'):
                ax.add_patch(FancyArrowPatch((x-gap+.002,y+.36),(x-.003,y+.36),color='#a7b6cd',arrowstyle='-|>',mutation_scale=12,zorder=1))
            ax.add_patch(FancyBboxPatch((x,y),w,.72,boxstyle='round,pad=0.004,rounding_size=0.013',fc='#111c32',ec=colors[kind],lw=1.2,zorder=2))
            ax.text(x+w/2,y+.50,name,ha='center',va='center',color='#f8fafc',fontsize=10.4,weight='bold',zorder=3)
            ax.text(x+w/2,y+.24,desc,ha='center',va='center',color='#c0ccde',fontsize=9,zorder=3)
    ax.text(.014,.22,note,va='center',color='#c0ccde',fontsize=9.6)
    fig.savefig(out/f'{key}.png',dpi=145,facecolor=fig.get_facecolor())
    with Image.open(out/f'{key}.png') as im:
        assert im.width>1800 and im.height>600
        im.verify()
    svg=StringIO(); fig.savefig(svg,format='svg',facecolor=fig.get_facecolor())
    raw=svg.getvalue().split('<svg',1)[1]
    raw=re.sub(r'\b([\w:-]+)="([^"]*)"',lambda m:m[1]+'="'+((key+'-'+m[2]) if m[1]=='id' else m[2].replace('url(#','url(#'+key+'-') if 'url(#' in m[2] else '#'+key+'-'+m[2][1:] if m[1].endswith('href') and m[2].startswith('#') else m[2])+'"',raw)
    svgs.append('<section><svg'+raw+'</section>')
    plt.close(fig)
page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pressure-only reproduction architectures</title><style>body{background:#020617;color:#f8fafc;font:16px system-ui;margin:2rem auto;padding:0 1rem;max-width:1400px}section{border:1px solid #334155;border-radius:12px;margin:1.2rem 0;overflow:hidden}svg{width:100%;height:auto;display:block}</style><h1>Pressure-only reproduction architectures</h1><p>Implemented model paths. The per-paper MODEL.md files document departures and source references.</p>'''+''.join(svgs)+'</html>'
assert page.count('<svg')==len(plots)==4 and '<script' not in page.lower()
(out/'model_architectures.html').write_text(page)
for file in sorted(out.iterdir()): print(file,file.stat().st_size)
