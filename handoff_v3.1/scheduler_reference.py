#!/usr/bin/env python3
"""Reference DAG checker, not a GPU runner. Evidence is reviewed by the Agent.
Usage: python scheduler_reference.py --track CDQ --state state_template.json
No automatic PASS, retries, or artifact mutation. Use an external transactional runner.
"""
import argparse,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TERMINAL={'PASS','FAIL','BLOCKED','NOT_APPLICABLE'}
ACTIVE={'PENDING','READY','RUNNING','STALE'}
OPTIONAL_PREFIX=('E18_','E19_','K18_','K19_','E12S_','K13S_','R18_','R19_','R13S_','R11M')

def load_graph(track):
    with (ROOT/'job_graph_all.csv').open() as f:
        return {r['id']:r for r in csv.DictReader(f) if r['track']==track}

def deps(r): return [x for x in r['prerequisites'].split(';') if x]

def validate_graph(g):
    visited=set(); stack=set()
    def visit(i):
        if i in stack: raise ValueError('Cycle '+i)
        if i in visited:return
        stack.add(i)
        for d in deps(g[i]):
            if d not in g: raise ValueError('Unknown dependency '+d)
            visit(d)
        stack.remove(i);visited.add(i)
    for i in g:visit(i)

def status(state,i): return state.get(i,{}).get('status','PENDING')
def check_node(g,state,i):
    r=g[i];kind=r['kind'];s=status(state,i)
    if s not in {'PENDING','READY','STALE'}:return s,[]
    waiting=[]; blocked=[]
    for d in deps(r):
        ds=status(state,d); dr=g[d]
        # Reports preserve and include terminal negative/blocked evidence.
        terminal_dep=(kind=='report' or (i.startswith('K18_') and d.startswith('K06_')) or (i.startswith('R18_') and d.startswith('R05_')) or (i.startswith('R19_') and d.startswith('R07_')))
        # Freeze permits explicit optional non-applicability and reviewed diagnostic closure.
        if kind=='freeze' and (d.startswith(OPTIONAL_PREFIX) or dr['kind']=='diagnostic'):
            terminal_dep=True
        if terminal_dep:
            if ds not in TERMINAL:waiting.append(d)
        elif ds!='PASS':
            if ds in {'FAIL','BLOCKED','NOT_APPLICABLE'}:blocked.append(d)
            else:waiting.append(d)
    if blocked:return 'BLOCKED',blocked
    if waiting:return 'WAITING',waiting
    if kind=='conditional':
        trigger=state.get(i,{}).get('trigger',{})
        if trigger.get('status')!='CONFIRMED' or not trigger.get('evidence_ref'):
            return 'WAIT_TRIGGER', ['Review actual evidence; close NOT_APPLICABLE only after trigger window closes.']
    if kind=='freeze':
        # Closure of optional/diagnostic jobs does not imply that selected method is valid.
        # Reviewer must verify excluded variants, gate evidence versions and freeze hash.
        return 'READY_REVIEW',['Human/agent evidence review required; no final evaluation yet.']
    if kind=='gate':return 'READY_REVIEW',['Evaluate preregistered gate evidence, never auto-PASS.']
    return 'READY',[]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--track',choices=['CDQ','AKV','REQ'],required=True);ap.add_argument('--state',default='state_template.json');a=ap.parse_args()
    p=Path(a.state);p=p if p.exists() else ROOT/p
    obj=json.loads(p.read_text());st=obj.get('tracks',{}).get(a.track,obj.get('jobs',obj));g=load_graph(a.track);validate_graph(g)
    result={}
    for i in g:
        val,reason=check_node(g,st,i);result.setdefault(val,[]).append({'id':i,'reason':reason})
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
