#!/usr/bin/env python3
# Stream Couette HDF5 realizations to separate, verified S3 Zarr v2 arrays.
import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import h5py
import numpy as np
from numcodecs import Blosc

FIELDS = ('u', 'v', 'w', 'p_total')
SOURCE = '/data1/dataToYouri/couette_dns_ml_f32.h5'
DEST = 's3://simulations/flow_export/couette'
COMPRESSOR = Blosc(cname='lz4', clevel=5, shuffle=Blosc.SHUFFLE)


def dump(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()


def metadata(shape, chunks, dtype):
    return dict(zarr_format=2, shape=list(shape), chunks=list(chunks), dtype=np.dtype(dtype).str,
                compressor=COMPRESSOR.get_config(), filters=None, order='C', fill_value=0,
                dimension_separator='.')


def encode(array, dtype):
    a = np.ascontiguousarray(array, dtype=dtype)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite values after dtype conversion')
    return bytes(COMPRESSOR.encode(a))


def decode(data, dtype, shape):
    return np.frombuffer(COMPRESSOR.decode(data), dtype=dtype).reshape(shape)


def plan(f, names, start, stop, stride):
    axes = tuple(np.asarray(f[k], dtype='<f8') for k in 'xyz')
    if any(a.ndim != 1 or a.size < 2 or not np.isfinite(a).all() or not np.all(np.diff(a)>0) for a in axes):
        raise ValueError('Expected strictly increasing, finite x/y/z coordinates')
    if not np.allclose(axes[1][[0, -1]], [-1, 1]):
        raise ValueError('Expected the Couette wall coordinates y = −1 and +1')
    if not names:
        names = sorted((k for k in f if re.fullmatch(r'R[0-9]+', k)), key=lambda k:int(k[1:]))
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r'R[0-9]+', k) for k in names):
        raise ValueError('Select unique realization names such as R18')
    if start < 0 or stride < 1 or (stop is not None and stop <= start):
        raise ValueError('Invalid start/stop/stride')
    grid = tuple(map(len, axes)); jobs = {}
    for name in names:
        group = f[name]; shape = group[FIELDS[0]].shape
        if len(shape)!=4 or shape[1:]!=grid:
            raise ValueError(f'{name}: unexpected field shape {shape}; expected (T,{grid})')
        if any(group[k].shape!=shape or group[k].dtype.kind!='f' or group[k].dtype.itemsize not in (4,8) for k in FIELDS):
            raise ValueError(f'{name}: inconsistent field shapes or dtypes')
        if group['t'].shape!=(shape[0],) or group['t'].dtype.kind not in 'fiu':
            raise ValueError(f'{name}: missing or incompatible time vector')
        end=shape[0] if stop is None else stop
        if not start < end <= shape[0]:
            raise ValueError(f'{name}: selection [{start},{end}) outside 0–{shape[0]-1}')
        sel=range(start,end,stride)
        t=np.asarray(group['t'][start:end:stride],dtype='<f8')
        if not np.isfinite(t).all() or not np.all(np.diff(t)>0):
            raise ValueError(f'{name}: selected times must be finite and strictly increasing')
        jobs[name]=(sel,t)
    return axes,jobs


class S3:
    def __init__(self, uri, endpoint, profile):
        import s3fs
        u=urlsplit(uri)
        self.bucket=u.netloc; self.prefix=u.path.strip('/')
        if u.scheme!='s3' or not self.bucket or not self.prefix or u.query or u.fragment or any(part in ('','.','..') for part in self.prefix.split('/')):
            raise ValueError('Destination must be a specific s3://bucket/prefix')
        self.fs=s3fs.S3FileSystem(profile=profile,client_kwargs={'endpoint_url':endpoint},use_listings_cache=False)

    def key(self,key): return f'{self.prefix}/{key}'
    def put(self,key,data):
        # Do not replace an existing object, even if another writer wins the initial preflight race.
        self.fs.call_s3('put_object',Bucket=self.bucket,Key=self.key(key),Body=data,IfNoneMatch='*')
    def get(self,key): return self.fs.cat_file(f'{self.bucket}/{self.key(key)}')
    def inventory(self):
        base=f'{self.bucket}/{self.prefix}/'
        found=self.fs.find(base,detail=True)
        return {key[len(base):]:obj['size'] for key,obj in found.items() if key.startswith(base) and obj.get('type')!='directory'}


def export(f, axes, jobs, store):
    if store.inventory():
        raise FileExistsError('Destination prefix is not empty. Choose a new prefix; nothing overwritten.')
    written={}
    def put(k,data):
        store.put(k,data); written[k]=len(data)
    def vector(path,values,dtype):
        m=metadata(values.shape,values.shape,dtype)
        put(path+'/0',encode(values,dtype)); put(path+'/.zarray',dump(m))
        np.testing.assert_array_equal(decode(store.get(path+'/0'),dtype,values.shape),values)
        if json.loads(store.get(path+'/.zarray'))!=m: raise RuntimeError(f'Bad vector metadata: {path}')
    def frame(name,i): return np.stack([np.asarray(f[name][field][i],dtype='<f4') for field in FIELDS])
    put('_export_started.json',dump({'realizations':list(jobs),'schema':'couette-zarr-v1'}))
    manifest=dict(schema='couette-zarr-v1',fields=list(FIELDS),axes=['snapshot','field','x','y','z'],realizations={})
    grid=tuple(map(len,axes)); chunk=(1,len(FIELDS),*grid)
    pending={}
    for name,(indices,times) in jobs.items():
        data=f'{name}/data.zarr'; geo=f'{name}/channel.zarr'
        for k in ('x','y','z'): vector(f'{geo}/{k}',axes['xyz'.index(k)],'<f8')
        vector(f'{geo}/t',times,'<f8'); vector(f'{geo}/source_index',np.asarray(indices,dtype='<i8'),'<i8')
        put(f'{geo}/.zgroup',dump({'zarr_format':2}))
        put(f'{data}/.zattrs',dump({'fields':list(FIELDS),'realization':name,'axis_order':manifest['axes'],'source_index_path':'channel.zarr/source_index','time_path':'channel.zarr/t'}))
        reps={0,len(indices)//2,len(indices)-1}; fingerprints={}
        import hashlib
        for j,i in enumerate(indices):
            a=frame(name,i); key=f'{data}/{j}.0.0.0.0'; put(key,encode(a,'<f4'))
            if j in reps: fingerprints[key]=hashlib.sha256(a.tobytes(order='C')).digest()
            if (j+1)%500==0: print(f'{name}: {j+1}/{len(indices)} snapshots staged',flush=True)
        for k,digest in fingerprints.items():
            actual=decode(store.get(k),'<f4',chunk)
            if hashlib.sha256(actual.tobytes(order='C')).digest()!=digest: raise RuntimeError(f'Chunk mismatch: {k}')
        pending[data]=metadata((len(indices),*chunk[1:]),chunk,'<f4')
        manifest['realizations'][name]=dict(snapshots=len(indices),source_slice=[indices.start,indices.stop,indices.step],shape=pending[data]['shape'])
        print(f'{name}: verified representative frames and grid ({len(indices)} snapshots)',flush=True)
    if store.inventory()!=written: raise RuntimeError('Staged object inventory mismatch; arrays not published')
    for data,m in pending.items():
        k=data+'/.zarray'; put(k,dump(m))
        if json.loads(store.get(k))!=m: raise RuntimeError(f'Bad data metadata: {data}')
    put('manifest.json',dump(manifest))
    if store.inventory()!=written or json.loads(store.get('manifest.json'))!=manifest:
        raise RuntimeError('Final remote verification failed')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__ or 'Export Couette HDF5 realizations; dry-run unless --upload is supplied.')
    p.add_argument('--source',default=SOURCE); p.add_argument('--dest',default=DEST)
    p.add_argument('--endpoint',default='http://localhost:8333'); p.add_argument('--profile',default='default')
    p.add_argument('--realization',action='append',help='Repeat for multiple realizations. Default: all R<n> groups.')
    p.add_argument('--start',type=int,default=0); p.add_argument('--stop',type=int,help='Exclusive local snapshot index in each realization.')
    p.add_argument('--stride',type=int,default=1); p.add_argument('--upload',action='store_true')
    args=p.parse_args()
    with h5py.File(Path(args.source),'r') as f:
        axes,jobs=plan(f,args.realization,args.start,args.stop,args.stride)
        total=sum(len(r) for r,_ in jobs.values())
        print(f'{args.source} → {args.dest}\nFields: {FIELDS}; grid: {tuple(map(len,axes))}')
        for k,(r,t) in jobs.items(): print(f'{k}: {len(r)} snapshots, source indices {r[0]}–{r[-1]} (stride {r.step}), t={t[0]:g}–{t[-1]:g}')
        print(f'{total} snapshots, {total*len(FIELDS)*int(np.prod([len(a) for a in axes]))*4/2**30:.2f} GiB of uncompressed field data',flush=True)
        if not args.upload:
            print('Dry run: no simulation field payloads read and no S3 objects written. Use --upload to publish.')
            return
        m=export(f,axes,jobs,S3(args.dest,args.endpoint,args.profile or None))
        print(f'Published and verified {len(m["realizations"])} realizations: {args.dest.rstrip("/")}/manifest.json')

if __name__=='__main__':
    main()
