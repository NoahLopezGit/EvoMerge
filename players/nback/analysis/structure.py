"""Measure temporal encoding and network dynamics of the final N-back leaders."""
from pathlib import Path
import os
import csv
import numpy as np
from players.nback.analysis.checkpoint import final_leader

ROOT = Path(os.environ.get("NBACK_ANALYSIS_ROOT", "data/nback/depth32"))
OUT = ROOT / "structure"
SEEDS = (41, 42, 43)


def table(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def corr(x, y):
    """Column correlations, masking constant channels."""
    def normalize(a):
        a = a - a.mean(0)
        return a / np.maximum(np.linalg.norm(a, axis=0), 1e-10)
    return normalize(x).T @ normalize(y)


def advance(state, w, rate, drive):
    return (1-rate)*state + rate*np.tanh(state @ w.T + drive)


def free_run(initial, w, rate, drive, pulse, period):
    # Remove the pulse and hold the external drive constant for 2048 ticks.
    state = initial.copy()
    late = []
    for i in range(2048):
        state = advance(state, w, rate, drive + pulse if i % period == 0 else drive)
        if i >= 1024:
            late.append(state)
    a = np.stack(late)
    sd = a.std(0)
    power = abs(np.fft.rfft(a - a.mean(0), axis=0)[1:])**2
    peak = power.max(0)/np.maximum(power.sum(0), 1e-16)
    freq = (power.argmax(0)+1)/len(a)
    periodic = (sd > .01) & (peak > .4) & (freq >= .005)
    return (sd, periodic, freq), a[-256:, 0]


def influence(initial, future, w, rate, pulse, inputs, steps, eps=.000001):
    """Perturb every source both ways, keeping all later stimuli matched."""
    total = {t: np.zeros_like(w) for t in (1, steps, 2*steps, 5*steps)}
    signed = np.zeros_like(w)
    for start in range(0, len(initial), 4):
        base = initial[start:start+4]
        perturb = np.array([1,-1])[:, None, None]*np.eye(len(rate))*eps
        state = base[:, None, None, :] + perturb
        for tick in range(1, 5*steps+1):
            t, k = divmod(tick-1, steps)
            drive = inputs[future[start:start+4, t]] + (k == 0)*pulse
            state = advance(state, w, rate, drive[:, None, None, :])
            if tick in total:
                response = (state[:, 0]-state[:, 1])/(2*eps)
                total[tick] += (response**2).sum(0)
                if tick == steps:
                    signed += response.sum(0)
    return [np.sqrt(v/len(initial)) for v in total.values()], signed/len(initial)


def analyze(seed, stream):
    with np.load(final_leader(ROOT / str(seed))) as model:
        h, out, rate = model["hidden"], model["output"], model["rates"]
        steps = int(model["steps"])
    w = h[:, 3:-1]
    inputs = h[:, :2].T + h[:, -1]
    pulse = h[:, 2]
    # Use the reference matrix-vector operation for each stream. Small rounding
    # differences in a batched matrix product can accumulate over many ticks.
    def trace(clock):
        inputs_full = np.zeros((len(stream),h.shape[1]))
        inputs_full[:, -1] = 1
        state = inputs_full[:, 3:-1]
        rows = np.arange(len(stream))
        log = []
        for symbols in stream.T:
            inputs_full[rows, symbols] = 1
            for k in range(steps):
                inputs_full[:,2] = clock and k == 0
                state[:] = (1-rate)*state + rate*np.tanh(np.matvec(h, inputs_full))
                if clock:
                    log.append(state.copy())
            inputs_full[rows, symbols] = 0
            if not clock:
                log.append(state.copy())
        return np.stack(log, axis=1).reshape(len(stream), 256, -1, len(rate))
    ticks = trace(True)
    state = ticks[:, -1, -1]
    off_pred = trace(False)[:, :, -1] @ out[:, :-1].T + out[:, -1] > 0
    pred = ticks[:, :, -1] @ out[:, :-1].T + out[:, -1] > 0
    from games.nback.depth import accuracy
    normal, removed = [np.stack([accuracy(row, x) for row,x in zip(arr, stream)])
                       for arr in (pred, off_pred)]
    table(f"clock_{seed}.csv", ["delay", "normal", "pulse_removed", "paired_loss_pp"],
          ((k+1, a, b, (a-b)*100) for k,(a,b) in enumerate(zip(normal.mean(0),removed.mean(0)))))
    print("Pulse test", seed, normal[:,:5].mean(),removed[:,:5].mean(),removed[:,:5].mean(0))
    # Verify against the reference driver.
    from players.nback.drivers.depth import DepthDriver
    driver = DepthDriver(seed=seed,hidden=len(rate))
    driver.on_birth(0, None)
    driver._matrices[0] = h, out
    driver.steps[0], driver.update_rates[0] = steps, rate
    np.testing.assert_array_equal(driver.predict([0], stream[0])[0],
                                  ticks[0, :, -1] @ out[:, :-1].T + out[:, -1] > 0)
    a = ticks[:, 32:]
    final = a[:, :, -1]
    targets = np.stack([stream[:, 32-i:256-i] for i in range(33)], axis=-1)
    def profile(x, y):
        return corr(x.reshape(-1, len(rate)), y.reshape(-1, 33))
    first = profile(final[:32], targets[:32])
    second = profile(final[32:], targets[32:])
    best = np.abs(first).argmax(1)
    strength = first[np.arange(len(rate)), best]
    verified = second[np.arange(len(rate)), best]*np.sign(strength)
    # Freeze preferred lag from the first half and test the same sign on the second.
    active = (abs(strength) >= .2) & (verified >= .2) & (final.std((0,1)) > .01)
    lag = np.where(active, best, -1)
    means = a.mean((0,1))
    sd = a.std((0,1,2))
    clock = means.var(0)/np.maximum(sd**2, 1e-16)
    free, traces = zip(*(free_run(state[:12], w, rate, d, pulse if pulsed else 0, steps)
                         for pulsed in (False, True) for d in [h[:, -1], *inputs]))
    print(seed, 'steps',steps,'lag counts',np.bincount(lag+1),'stable',sum(active & (best==abs(second).argmax(1))),
          'max',np.round(abs(first).max(0)[:12],2),'phase',sum((clock>.5)&(sd>.01)),
          'free', [(int((s.mean(0)>.01).sum()),int((p.mean(0)>=.75).sum()),np.unique(f[p], return_counts=True)[0][:4]) for s,p,f in free],flush=True)
    probe = np.random.default_rng(91172).integers(2, size=(128, 133))
    baseline = np.zeros((len(probe), len(rate)))
    for symbols in probe[:, :128].T:
        for k in range(steps):
            baseline = advance(baseline, w, rate, inputs[symbols] + (k == 0)*pulse)
    matrices, signed = influence(baseline, probe[:, 128:], w, rate, pulse, inputs, steps)
    # Compare independent perturbation contexts at a tenfold smaller step.
    _, check = influence(baseline[:8], probe[:8,128:], w, rate, pulse, inputs, steps, eps=.0000001)
    _, check2 = influence(baseline[:8], probe[:8,128:], w, rate, pulse, inputs, steps)
    np.testing.assert_allclose(check, check2, atol=1e-5)
    one = matrices[1].copy()
    np.fill_diagonal(one, 0)
    incoming, outgoing = np.linalg.norm(one, axis=0), np.linalg.norm(one, axis=1)
    ab = np.loadtxt(ROOT/"ablation.csv", delimiter=",", skiprows=1)
    ab = ab[ab[:,0]==seed]
    np.testing.assert_array_equal(ab[:,2], np.arange(len(rate)))
    print('hub',outgoing.argsort()[-5:][::-1], 'frozen',ab[:,12].argsort()[-5:][::-1],
          'corr',corr(outgoing[:,None], ab[:,12,None])[0,0],flush=True)
    np.savez(OUT / f"{seed}.npz", rate=rate, traces=traces, half1=first, half2=second, bias=a.mean((0,1,2)), sd=sd, clock=clock,
             profile=profile(final,targets), lag=lag, strength=strength, verified=verified,
             phase=means, free=np.stack(free), effects=np.stack(matrices), signed=signed,
             incoming=incoming, outgoing=outgoing, ablation=ab[:,4], fixed=ab[:,12],
             phase_lags=np.stack([profile(a[:,:,k],targets) for k in range(steps)]),
             examples=a[0,:32].reshape(-1,len(rate)), stream=stream[0,32:64])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    streams = np.random.default_rng(93301).integers(2, size=(64, 256))
    for seed in SEEDS:
        analyze(seed, streams)
