"""Repeat selected supported arms on archived question trajectories without regenerating them."""
import argparse
import json
import random
from pathlib import Path
import torch
import breadth_trial as bt

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ids',default='0,1,2')
    ap.add_argument('--pauses',default='81,513')
    ap.add_argument('--methods',default='pace,pacex')
    ap.add_argument('--mode',choices=['free','fixed8'],default='free')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    ids=list(map(int,args.ids.split(',')));pauses=list(map(int,args.pauses.split(',')));tags=args.methods.split(',')
    if len(set(ids))!=len(ids) or len(set(tags))!=len(tags) or len(set(pauses))!=len(pauses):ap.error('duplicate setting')
    if not set(tags)<=set(bt.TAGS):ap.error('supported methods: '+','.join(bt.TAGS))
    if args.out.exists() or args.out.resolve()==bt.OUT.resolve():ap.error('supply a new output file')
    if not args.out.parent.is_dir():ap.error('output directory does not exist')
    all_items=json.loads((bt.R/'breadth_questions.json').read_text());lookup={v['index']:v for v in all_items}
    items=[lookup[j] for j in ids]
    config=json.loads(Path('/model/config.json').read_text())
    arch=config.get('text_config',config)
    if arch.get('linear_num_value_heads') != 48 or arch.get('layer_types',[]).count('linear_attention') != 48:
        ap.error('expected the 27B architecture with 48 recurrent layers and 48 value heads per layer')
    banks={j:json.loads((bt.BANKS/f'{j}.json').read_text()) for j in ids}
    for item in items:
        bank=banks[item['index']]
        if not set(pauses)<=set(item['lengths']) or any(len(path)<max(pauses)+8 for path in bank['paths']):ap.error('no recorded trajectory at the requested length')
        if args.mode=='fixed8' and any(str(p) not in bank['reference'] for p in pauses):ap.error('this item has no fixed-history reference at the requested pause')
    bt.OUT=args.out
    study=bt.Study(items)
    for j,item in zip(ids,items):assert banks[j]['prompt_sha']==bt.digest(study.prompts[j]['prompt_token_ids'])
    rows=[]
    for p in pauses:
        for tag in tags:study.trial(items[0],p,tag,args.mode,banks[ids[0]])
    for item in items:
        combinations=[(p,t) for p in pauses for t in tags]
        random.Random(29017+item['index']).shuffle(combinations)
        for p,t in combinations:
            rows.append(study.trial(item,p,t,args.mode,banks[item['index']]))
            bt.writejson(args.out,rows)
    print('REPEAT_DONE',len(rows))
if __name__=='__main__':main()
