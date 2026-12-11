#!/usr/bin/env python3
"""V3.1 resource-dispatch overlay; no submission or automatic PASS."""
import csv,json,argparse
from scheduler_reference import ROOT,load_graph,validate_graph,check_node,status,deps
NOVEL={'CDQ':'CN','AKV':'K08','REQ':'R03N'}
ROOT_CHECKS={'CDQ':{'E01','E02','CN'},'AKV':{'K01','K02','K08'},'REQ':{'R01','R02_O','R03N'}}
def load_policy(track):
    with (ROOT/'PRIORITY_ALL.csv').open() as f:return {r['id']:r for r in csv.DictReader(f) if r['track']==track}
def dispatch(track,g,p,state,i):
    val,reason=check_node(g,state,i)
    if val not in {'READY','READY_REVIEW'}:return val,reason
    if status(state,NOVEL[track])=='FAIL' and i not in ROOT_CHECKS[track] and g[i]['kind']!='report':
        return 'HOLD_NOVELTY_FAIL',['Review negative diagnostics separately; no candidate launch']
    add=[x for x in p[i]['additional_dispatch_pass'].split(';') if x]
    bad=[d for d in add if status(state,d) in {'FAIL','BLOCKED','NOT_APPLICABLE'}]
    if bad:return 'HOLD_UPSTREAM_FAIL',bad
    waiting=[d for d in add if status(state,d)!='PASS']
    if waiting:return 'HOLD_PRIORITY_GATE',waiting
    return val,reason

def validate_policy(track):
    g=load_graph(track);p=load_policy(track);validate_graph(g)
    assert set(g)==set(p)
    merged={i:dict(r,prerequisites=';'.join(dict.fromkeys(deps(r)+[x for x in p[i]['additional_dispatch_pass'].split(';') if x]))) for i,r in g.items()}
    validate_graph(merged)
    assert sum(r['priority_type']=='1' for r in p.values())==7
    return g,p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--track',choices=list(NOVEL),required=True);ap.add_argument('--state',default='state_template.json');a=ap.parse_args()
    from pathlib import Path
    path=Path(a.state);path=path if path.exists() else ROOT/path
    obj=json.loads(path.read_text());state=obj.get('tracks',{}).get(a.track,obj.get('jobs',obj));g,p=validate_policy(a.track)
    out=[]
    for i in g:
        v,r=dispatch(a.track,g,p,state,i);out.append({'id':i,'type':int(p[i]['priority_type']),'dispatch':v,'reason':r})
    print(json.dumps(sorted(out,key=lambda r:(r['type'],r['dispatch'] not in {'READY','READY_REVIEW'})),indent=2))
if __name__=='__main__':main()
