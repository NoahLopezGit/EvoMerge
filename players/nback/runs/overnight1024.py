"""Audit generation logs for the 1024-unit overnight experiment."""
from pathlib import Path
import json
import numpy as np

ROOT=Path('data/nback/depth32_h1024_vnni_fixed4_8h/results')
if __name__=='__main__':
    for s in (41,42,43):
        p=ROOT/str(s)
        n=json.loads((p/'config.json').read_text())['generations']
        rows=[]
        with (p/'scores.csv').open() as f:
            next(f)
            for g in range(1,n+1):
                batch=[next(f).rstrip().split(',') for _ in range(200)]
                assert all(int(r[0])==g and int(r[1])==j for j,r in enumerate(batch,1))
                ids=np.array([int(r[2]) for r in batch])
                scores=np.array([int(r[4]) for r in batch])
                newborn=ids>=200+160*(g-2) if g>1 else np.zeros(200,bool)
                assert len(set(ids))==200 and newborn.sum()==(160 if g>1 else 0)
                cross=np.array([bool(r[8]) for r in batch])
                single=newborn & ~cross
                crossed=newborn & cross
                rows.append([g,ids[0],scores[0],float(batch[0][5]),scores.mean(),crossed.sum(),crossed[:40].sum(),single.sum(),single[:40].sum(),scores[newborn].sum(),newborn[0]])
            assert not f.read().strip()
        a=np.array(rows)
        np.savetxt(p/'generations.csv',a,delimiter=',',header='generation,id,mastered,frontier,pop_mean,cross_births,cross_selected,single_births,single_selected,newborn_depth_sum,new_leader',comments='',fmt='%.10g')
        print(s,'first',np.flatnonzero(a[:,2])[0]+1,'hist',np.unique(a[:,2],return_counts=True),'last1k',a[-1000:,2:5].mean(0),'max frontier at 1',a[a[:,2]==1,3].max(),'last leaders',len(set(a[-1000:,1])),flush=True)
        for b in (a,a[-1000:]):
            z=b.sum(0)
            print(z[5:],z[6]/z[5],z[8]/z[7],flush=True)
