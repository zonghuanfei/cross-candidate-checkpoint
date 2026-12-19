"""Bit-pack both group-32 codecs, decode the packet, return to native k64 PACE-4, compare to original folded base."""
from pathlib import Path
import hashlib
import json
import numpy as np
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE / 'Cross_二次优化_20261201' / 'snapshots'
EPS = np.float32(2**-24)

def unpack_base(source, scale):
    q = np.stack((source & 15, source >> 4), axis=-1).reshape(*source.shape[:-1], -1)
    return (q.astype(np.float32) - 8) * scale.astype(np.float32).repeat(64, axis=-1)

def pack_base(values):
    v = values.reshape(*values.shape[:-1], 2, 64)
    s = np.maximum((np.maximum(np.abs(v).max(axis=-1), np.float32(1e-8)) / 7).astype(np.float16), EPS).astype(np.float16)
    q = np.clip(np.rint(v / s.astype(np.float32)[...,None]) + 8, 1, 15).astype(np.uint8).reshape(values.shape)
    return q[..., ::2] | (q[..., 1::2] << 4), s

def group(v, axis):
    if axis == 'cross':
        return np.moveaxis(v, 0, -1)
    return v.reshape(32,128,4,32)

def ungroup(v, axis):
    if axis == 'cross':
        return np.moveaxis(v,-1,0)
    return v.reshape(32,128,128)

def make_packet(x, anchor, axis):
    delta = group(x - anchor, axis)
    lo,hi = delta.min(axis=-1),delta.max(axis=-1)
    m=((hi+lo)*0.5).astype(np.float16)
    w=((hi-lo)/3).astype(np.float16)
    wf=np.maximum(w.astype(np.float32),EPS)
    q=np.clip(np.rint((delta-m.astype(np.float32)[...,None])/wf[...,None]+1.5),0,3).astype(np.uint8)
    physical=ungroup(q,axis)
    packed=(physical[...,0::4] | (physical[...,1::4]<<2) | (physical[...,2::4]<<4) | (physical[...,3::4]<<6))
    return packed,m,w

def from_packet(packet,anchor,axis):
    packed,m,w=packet
    q=np.stack([(packed>>(2*j))&3 for j in range(4)],axis=-1).reshape(32,128,128)
    q=group(q,axis).astype(np.float32)
    return anchor+ungroup(m.astype(np.float32)[...,None]+(q-1.5)*np.maximum(w.astype(np.float32),EPS)[...,None],axis)

def ss(x):
    return np.sum(np.square(x,dtype=np.float64),dtype=np.float64)

def main():
    questions=json.loads((BASE/'数据广度与暂停长度_Qwen32路'/'breadth_questions.json').read_text(encoding='utf-8-sig'))
    byid={v['index']:v for v in questions}
    files=sorted(ROOT.glob('*.npz'))
    assert {p.stem for p in files}=={f'{j}_{n}' for j in (12,13,14) for n in (81,513)}
    rows=[]
    for path in files:
        j,pos=map(int,path.stem.split('_'))
        with np.load(path) as f:
            assert f['S'].shape==(48,32,128,64) and len(set(map(tuple,f['lh'])))==48
            info=byid[j];assert info['rank']==4
            v,s,anchors=f['S'],f['SC'],f['root']
            assert not (anchors.view(np.uint32)&65535).any() and np.isfinite(s).all()
            stats={k:dict(pre=0.,post=0.) for k in ('row','cross')}
            raw_norm=0.; identity_max=0.; improved=0;head_rows=[]
            for h,coord in enumerate(f['lh']):
                x=unpack_base(v[h],s[h]); raw_norm+=ss(x)
                identity_max=max(identity_max,float(np.abs(x-unpack_base(*pack_base(x))).max()))
                results={}
                for axis in stats:
                    blob=make_packet(x,anchors[h],axis)
                    size=sum(z.nbytes for z in blob);assert size==196608
                    rebuilt=from_packet(blob,anchors[h],axis)
                    back=unpack_base(*pack_base(rebuilt))
                    pre,post=ss(rebuilt-x),ss(back-x)
                    stats[axis]['pre']+=pre;stats[axis]['post']+=post;results[axis]=post
                improved+=int(results['cross']<results['row'])
                head_rows.append(dict(layer=int(coord[0]),head=int(coord[1]),norm2=ss(x),row_sse=results['row'],cross_sse=results['cross']))
            for st in stats.values():
                for metric in ('pre','post'):st[metric]=100*np.sqrt(st[metric]/raw_norm)
            rows.append(dict(index=j,id=info['id'],suite=info['suite'],position=pos,stats=stats,heads_improved=improved,
                             bytes_per_head=size,identity_max=identity_max,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),head_rows=head_rows))
            print(j,pos,stats,'identity',identity_max,flush=True)
    (HERE/'snapshot_results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__':main()
