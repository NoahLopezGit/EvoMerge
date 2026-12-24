"""Build the self-contained depth replay and neuron ablation table."""
import csv
import json
from pathlib import Path
import os

import numpy as np
from players.nback.analysis.checkpoint import final_leader

from games.nback.depth import accuracy
from players.nback.drivers.depth import DepthDriver

ROOT = Path(os.environ.get("NBACK_ANALYSIS_ROOT", "data/nback/depth32"))


def inspect(seed, stream, contexts, writer):
    with np.load(final_leader(ROOT / str(seed))) as m:
        h, o, rates = m['hidden'], m['output'], m['rates']
        steps, pid = int(m['steps']), int(m['pid'])
    # Replay the first held-out stream alongside an otherwise identical stream.
    pair = np.stack([stream, stream.copy()])
    pair[1, 39] ^= 1
    x = np.zeros((2, h.shape[1]))
    x[:, -1] = 1
    state = x[:, 3:-1]
    ticks, predictions = [], []
    for symbol in pair.T:
        x[[0, 1], symbol] = 1
        for k in range(steps):
            x[:, 2] = k == 0
            state[:] = (1-rates)*state + rates*np.tanh(np.matvec(h, x))
            ticks.append(state.copy())
        predictions.append((np.matvec(o, x[:, 3:]) > 0).astype(int))
        x[[0, 1], symbol] = 0
    ticks = np.array(ticks)
    predictions = np.array(predictions)
    ref = DepthDriver(hidden=len(rates))
    ref.on_birth(0, None)
    ref._matrices[0] = h, o
    ref.update_rates[0], ref.steps[0] = rates, steps
    for j in range(2):
        np.testing.assert_array_equal(ref.predict([0], pair[j])[0], predictions[:, j])
    assert (ticks[:39*steps, 0] == ticks[:39*steps, 1]).all()
    # Estimate a per-neuron constant on the replay, independent of ablation streams.
    typical = ticks[:, 0].mean(axis=0)
    # Each row clamps one unit to zero from the first tick. Last row is intact.
    scores = []
    width = len(rates)
    rows = np.arange(width)
    for seq in contexts:
        x = np.zeros((2*width+1, h.shape[1]))
        x[:, -1] = 1
        state = x[:, 3:-1]
        answers = np.empty((2*width+1, len(seq), 6), dtype=bool)
        for t, symbol in enumerate(seq):
            x[:, symbol] = 1
            for k in range(steps):
                x[:, 2] = k == 0
                state[:] = (1-rates)*state + rates*np.tanh(x @ h.T)
                state[rows, rows] = 0
                state[rows+width, rows] = typical
            answers[:, t] = x[:, 3:] @ o[:6].T > 0
            x[:, symbol] = 0
        scores.append(accuracy(answers, seq))
    scores = np.mean(scores, axis=0)
    loss = (scores[-1] - scores[:width])*100
    fixed = (scores[-1] - scores[width:2*width])*100
    effect = loss[:, :5].mean(axis=1)
    for i in rows:
        writer.writerow([seed, pid, i, rates[i], effect[i], *loss[i], typical[i], fixed[i,:5].mean(), *fixed[i]])
    print(seed, pid, steps, 'zero', sum(rates==0), 'base',scores[-1].round(3),
          'most',effect.argmax(),effect.max(), 'median',np.median(effect),
          'over5',sum(effect>5), 'mean_abs_delta',np.abs(ticks[:,1]-ticks[:,0]).mean(1)[steps-1::steps][39:53].round(4),flush=True)
    return dict(seed=seed, pid=pid, steps=steps, rates=rates.tolist(), loss=loss.round(3).tolist(),
                fixed=fixed[:, :5].mean(axis=1).round(3).tolist(),
                states=ticks[:, 0].round(4).tolist(),
                delta=(ticks[:, 1]-ticks[:, 0]).round(4).tolist(),
                predictions=predictions.tolist())


def build():
    stream = np.random.default_rng(98374).integers(2, size=256)
    contexts = np.random.default_rng(41265).integers(2, size=(12, 256))
    with (ROOT/'ablation.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','player','neuron','update_rate','mean_loss_pp_1_to_5',
                    *[f'loss_pp_depth_{i}' for i in range(1,7)], 'constant','mean_fixed_loss_pp_1_to_5',
                    *[f'fixed_loss_pp_depth_{i}' for i in range(1,7)]])
        data = [inspect(seed, stream, contexts, w) for seed in (41,42,43)]
    payload = json.dumps(dict(stream=stream.tolist(), models=data), separators=(',',':'))
    (ROOT/'activity.json').write_text(payload)


def render():
    template = Path(__file__).with_name('activity.html').read_text(encoding='utf8')
    (ROOT/'activity.html').write_text(template.replace('__DATA__', (ROOT/'activity.json').read_text()), encoding='utf8')


if __name__ == '__main__':
    build()
    render()
