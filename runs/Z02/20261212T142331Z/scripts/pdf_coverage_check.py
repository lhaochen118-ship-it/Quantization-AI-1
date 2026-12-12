import re,sys
from pathlib import Path
S=Path(sys.argv[1]); pdf=Path(sys.argv[2]).read_text()
def toks(s): return re.findall(r"[a-z0-9]+",s.lower())
src=""
for p in ["01_CDQ/plan.md","02_AKV/plan.md","03_REQ/plan.md","ORCHESTRATION.md","README.md","PRIORITY_POLICY.md","job_graph_all.csv"]: src+=" "+(S/p).read_text()
st=toks(src); grams=set(tuple(st[i:i+6]) for i in range(len(st)-5))
lines=pdf.splitlines(); unc=[]
tot=cov=0
for i,l in enumerate(lines):
    t=toks(l)
    if len(t)<6: continue
    g=[tuple(t[j:j+6]) for j in range(len(t)-5)]
    c=sum(x in grams for x in g)/len(g); tot+=1; cov+= c>0.5
    if c<=0.5: unc.append((i+1,l.strip()))
print("lines>=6tok",tot,"covered",cov)
for i,l in unc: print(i,l[:160])
