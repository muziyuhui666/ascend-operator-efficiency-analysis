"""Analyze a normalized, model-labeled full forward CSV. No implicit cross-rank matching."""
import argparse,csv,statistics as st,collections as co
from pathlib import Path
from decimal import Decimal as D

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(source,out,ranks=None,limit=None):
    out.mkdir(exist_ok=True,parents=True)
    sums=co.Counter()
    groups=co.defaultdict(list)
    samples=co.defaultdict(list)
    bound=[]
    with source.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            x=int(r['x'])
            u=float(r['Duration(us)'])
            if x<=0 or not 0<u<float('inf') or any(not r[k].strip() for k in ('role','rank','step','Name')):
                raise ValueError('invalid row')
            key=(x,r['role'],r['Name'])
            samples[key].append(u)
            sums[x]+=u
            top=[]
            for field in ('aic_mac_ratio','aiv_vec_ratio','aic_mte2_ratio','aiv_mte2_ratio','aiv_mte3_ratio','aic_scalar_ratio','aiv_scalar_ratio','aic_fixpipe_ratio'):
                if r.get(field,'') not in ('','N/A'):
                    v=float(r[field])
                    if not 0<=v<=1:raise ValueError('ratio in [0,1] required')
                    top.append((v,field))
            top.sort(reverse=True)
            if top:
                bound.append(dict(x=x,role=key[1],kernel=key[2],rank=r['rank'],step=r['step'],layer=r.get('layer'),lead=top[0][1],ratio=top[0][0],hint='/'.join(k for v,k in top if v>=.9*top[0][0]) if top[0][0]>=.2 else 'uncertain'))
            if ranks and r.get('sync_id'):
                groups[x,r['step'],r['sync_id'],*key[1:]].append((r['rank'],D(r['Start Time(us)']),D(r['Duration(us)'])))
    result=[]
    for x in sorted(sums):
        for j,k in enumerate(sorted((k for k in samples if k[0]==x),key=lambda k:-sum(samples[k])),1):
            a=samples[k]
            q=st.quantiles(a,n=10,method='inclusive') if len(a)>1 else [a[0]]*9
            result.append(dict(x=x,position=j,role=k[1],kernel=k[2],calls=len(a),sum_us=sum(a),share_pct=100*sum(a)/sums[x],p10=q[0],p50=st.median(a),p90=q[8]))
    if not result:raise ValueError('empty input')
    write(out/'hotspots.csv',result)
    if bound:write(out/'pipeline.csv',bound)
    skew=[]
    for k,a in groups.items():
        start=[v for _,v,_ in a]
        end=[v+d for _,v,d in a]
        ds=max(start)-min(start)
        de=max(end)-min(end)
        status='matched'
        if len(a)!=len(ranks) or {z[0] for z in a}!=ranks:status='missing_or_duplicate'
        elif ds>D(str(limit)):status='outside_window'
        skew.append(dict(x=k[0],step=k[1],sync_id=k[2],role=k[3],kernel=k[4],status=status,start_span_us=ds,end_span_us=de,last_enter=max(a,key=lambda z:z[1])[0],shortest=min(a,key=lambda z:z[2])[0]))
    if skew:write(out/'rank_skew.csv',skew)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--ranks')
    p.add_argument('--window-us',type=float)
    a=p.parse_args()
    if a.ranks and not (a.window_us and a.window_us>0):p.error('provide clock-aligned matching window')
    run(a.input,a.out,set(a.ranks.split(',')) if a.ranks else None,a.window_us)
