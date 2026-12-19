"""Paired 12-question full-model protocol. Run with the unchanged Qwen 27B breadth harness in an isolated study directory."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from breadth_trial import B, R, T, Study, digest, writejson
from score_snapshots import make_packet, from_packet, unpack_base, pack_base, ss

POSITION = 81
STEPS = 8
TARGET = Path(__file__).resolve().with_name('full_axis_results.json')

def set_up(st, item, bank):
    ids = st.start(item['index'], 'pace', POSITION+STEPS, bank['paths'])
    for step in range(1, POSITION+1):
        generated = st.step('pace', step)
    words = {r.request_id: list(r.outputs[0].token_ids) for r in generated}
    history = [words[k] for k in ids]
    assert history == [v[:POSITION] for v in bank['paths']]
    st.ctrl.pace.check_tick(POSITION)
    layers = st.obs.current(B)
    st.arc.setup_at(st.aux, st.obs, layers, POSITION)
    by_slot = [None]*B
    for l, layer in enumerate(layers):
        mapping = layer['mapping'].cpu().tolist()
        assert mapping == st.ctrl.pace.pool[l,B]['mapping'].cpu().tolist()
        owners = [None]*B
        for i, c in enumerate(mapping):
            owners[c]=T['row_owner'][i]
        assert sorted(owners) == list(range(B))
        if l == 0:
            by_slot=owners
        assert by_slot==owners
    return layers, by_slot, digest(history)

def capture(st, layers, by_slot):
    # Store all native base fields and deferred updates together, keyed by candidate identity.
    st.arc.side.move(False)
    slots = np.argsort(by_slot).tolist()
    pace = st.ctrl.pace
    return dict(base=[pace.big[1+c].cpu().clone() for c in slots],
                side=[st.arc.side.raw[c].cpu().clone() for c in slots],
                root=[layer['root'].cpu().clone() for layer in layers])

def reset_from(st,layers,by_slot,frozen):
    for c, owner in enumerate(by_slot):
        st.ctrl.pace.big[1+c].copy_(frozen['base'][owner])
        st.arc.side.raw[c].copy_(frozen['side'][owner])
    st.arc.side.move(True)
    for layer,root in zip(layers,frozen['root']):
        layer['root'].copy_(root)
    torch.cuda.synchronize()

def change_axis(st,layers,tag):
    pre=post=norm=0.
    byte_count=0
    for level,layer in enumerate(layers):
        view=st.ctrl.pace.pool[level,B]['v']
        vb=view['S'][1:]; vs=view['SC'][1:]
        packed=vb.cpu().numpy(); scales=vs.cpu().numpy()
        roots=layer['root'].float().cpu().numpy()
        assert (len(roots),packed.shape,scales.shape)==(48,(32,48,128,64),(32,48,128,2))
        for h,root in enumerate(roots):
            x=unpack_base(packed[:,h],scales[:,h]); packet=make_packet(x,root,tag)
            y=from_packet(packet,root,tag)
            p,s=pack_base(y);final=unpack_base(p,s)
            packed[:,h],scales[:,h]=p,s
            byte_count+=sum(z.nbytes for z in packet)
            pre+=ss(x-y); post+=ss(x-final); norm+=ss(x)
        vb.copy_(torch.from_numpy(packed));vs.copy_(torch.from_numpy(scales))
    assert byte_count==48*48*196608
    return dict(before=(pre/norm)**.5,after=(post/norm)**.5,base_archive_bytes=byte_count)

@torch.inference_mode()
def main():
    assert B==32
    items=[v for v in json.loads((R/'breadth_questions.json').read_text()) if v['rank']<4]
    assert len(items)==12
    rows=json.loads(TARGET.read_text()) if TARGET.exists() else []
    assert len({v['index'] for v in rows})==len(rows)
    st=Study(items)
    for item in items:
        if any(v['index']==item['index'] for v in rows):continue
        bank=st.source(item); first_source=None;arms={}
        tags=['row','cross'];random.Random(33021+item['index']).shuffle(tags)
        for tag in tags:
            layers,order,sha=set_up(st,item,bank)
            if first_source is None:
                first_source=capture(st,layers,order)
            reset_from(st,layers,order,first_source)
            metrics=change_axis(st,layers,tag)
            T['score_after']=POSITION
            for k in range(POSITION+1,POSITION+STEPS+1):st.step('pace',k)
            pred=np.array(T['top']);ref=np.array(bank['reference'][str(POSITION)])
            assert pred.shape==ref.shape==(B,STEPS)
            arms[tag]=dict(**metrics,exact_count=int((pred==ref).sum()),pred=pred.tolist(),prefix_sha=sha)
            st.end()
        assert arms['row']['prefix_sha']==arms['cross']['prefix_sha']
        rows.append(dict(index=item['index'],suite=item['suite'],id=item['id'],arms=arms,reference=ref.tolist()))
        writejson(TARGET,rows)
        print('PAIRED_AXIS',item['index'],flush=True)
    assert len(rows)==12

if __name__=='__main__':main()
