"""Cross-seed clustering, null controls, and export for the structure viewer."""
import json
import numpy as np
from players.nback.analysis.structure import OUT, SEEDS, table


def distances(x, y):
    return np.maximum((x*x).sum(1)[:, None] + (y*y).sum(1) - 2*x@y.T, 0)


def kmeans(x, k, seed):
    rng = np.random.default_rng(seed)
    best = np.inf
    for _ in range(40):
        centers = x[rng.choice(len(x), k, replace=False)]
        for _ in range(100):
            labels = distances(x, centers).argmin(1)
            if len(set(labels)) < k:
                break
            new = np.stack([x[labels == j].mean(0) for j in range(k)])
            if np.array_equal(centers, new):
                break
            centers = new
        loss = np.sum((x - centers[labels])**2)
        if loss < best and len(set(labels)) == k:
            best, result = loss, labels.copy()
    return result


def quality(x, labels, other):
    d = np.sqrt(distances(x,x))
    counts = np.bincount(labels)
    avg = np.stack([d[:,labels==j].mean(1) for j in range(len(counts))],1)
    idx = np.arange(len(x)), labels
    within = avg[idx]*counts[labels]/np.maximum(1,counts[labels]-1)
    avg[idx] = np.inf
    between = avg.min(1)
    sil = np.where(counts[labels]>1,(between-within)/np.maximum(within,between),0)
    def pairs(a):
        return (a*(a-1)).sum()/2
    n = len(x)
    shared = pairs(np.bincount(labels*len(counts)+other))
    p, q = pairs(counts), pairs(np.bincount(other))
    expected = p*q/(n*(n-1)/2)
    return sil.mean(), (shared-expected)/(.5*(p+q)-expected)


def transfer(d):
    # Orient both axes toward positive evidence for B. Rows are sources.
    lag = d['lag']
    sign = np.sign(d['strength'])
    aligned = d['signed'] * np.outer(sign,sign)
    np.fill_diagonal(aligned,0)
    groups = (lag[:,None] == np.arange(6)).astype(float)
    counts = groups.sum(0)
    denom = np.outer(counts,counts)-np.diag(counts)
    def summarize(g):
        return np.divide(g.T @ aligned @ g, denom, where=denom>0,
                         out=np.full(denom.shape, np.nan))
    def score(mat):
        return np.nanmean(np.diag(mat,1))
    matrix = summarize(groups)
    rng = np.random.default_rng(1893)
    ix = np.where(groups.sum(1)>0)[0]
    null = []
    for _ in range(2000):
        shuffled = groups.copy()
        shuffled[ix] = groups[rng.permutation(ix)]
        null.append(score(summarize(shuffled)))
    return matrix, float(score(matrix)), float(np.percentile(null,99)), int(sum(v>=score(matrix) for v in null))


def main():
    data = [dict(np.load(OUT/f"{s}.npz")) for s in SEEDS]
    def features(key):
        return abs(np.vstack([d[key] for d in data]))
    good = np.concatenate([d['sd']>.01 for d in data])
    x, y = features('half1')[good], features('half2')[good]
    metrics, solutions = [], {}
    for k in range(2,10):
        labels = kmeans(x,k,83)
        metrics.append((k,*quality(x,labels,kmeans(y,k,84))))
        solutions[k] = labels
    print('metrics',np.round(metrics,3))
    table("cluster_quality.csv",["k","silhouette","split_half_ARI"],metrics)
    k = max(metrics, key=lambda r:r[1])[0]
    labels = solutions[k]
    sort = sorted(range(k), key=lambda j: x[labels==j].mean(0).argmax())
    cluster = np.full(len(good),-1)
    cluster[good] = np.argsort(sort)[labels]
    for j in range(k):
        v = cluster==j
        print('group',j, v.sum(),v.reshape(3,-1).sum(1),features('profile')[v].mean(0)[:8].round(2), 'alpha',np.median(np.concatenate([d['rate'] for d in data])[v]).round(2))
    rows, edges, report, spectral, tests = [], [], [], [], []
    for seed,d,c in zip(SEEDS,data,cluster.reshape(3,-1)):
        matrix,score,upper,exceed = transfer(d)
        print('transfer',seed,score,upper,exceed, matrix[:5].argmax(1),np.round(matrix,3))
        tests.append([seed,score,upper,exceed])
        table(f"transfer_{seed}.csv",['source',*range(6)],[[i,*row] for i,row in enumerate(matrix)])
        for i,(sd,p,f) in enumerate(d['free']):
            ids = p.mean(0)>=.75
            peak = f[:,ids][p[:,ids].astype(bool)]
            spectral.append([seed,('blank','A','B')[i%3],int(i>=3),sum(ids),
                             round(1/np.median(peak),2) if peak.size else ''])
        for i in range(len(d['rate'])):
            rows.append([seed,i,c[i],*[d[key][i] for key in ('lag','strength','verified','rate','bias','sd','clock','incoming','outgoing','ablation','fixed')],*d['profile'][i]])
            for j in range(len(d['rate'])):
                edges.append([seed,i,j,d['signed'][i,j],*d['effects'][:,i,j]])
        d.update(cluster=c, transfer=matrix)
        payload = {key:val.round(5).tolist() for key,val in d.items()
                   if key not in ['half1','half2','phase_lags','free','effects','transfer']}
        payload.update(seed=seed, rms=d['effects'][1].round(5).tolist(),
                       periodic=d['free'][:,1].mean(1).round(3).tolist())
        report.append(payload)
    table('transfer_control.csv',['seed','next_lag_mean','shuffle_p99','exceedances_of_2000'],tests)
    table('rhythms.csv',['seed','constant','pulse','periodic_units','median_period_ticks'],spectral)
    table('neurons.csv',['seed','id','cluster','preferred_lag','discovery_r','replication_aligned_r','rate','mean','sd','phase_fraction','incoming','outgoing','zero_loss_pp','fixed_loss_pp',*[f'r{i}' for i in range(33)]],rows)
    table('edges.csv',['seed','source','target','signed_one_symbol','rms_tick','rms_one_symbol','rms_two_symbols','rms_five_symbols'],edges)
    (OUT/'explorer.json').write_text(json.dumps(report,separators=(',',':')))


if __name__=='__main__':
    main()
