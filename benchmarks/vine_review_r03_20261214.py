"""Paired review benchmark; reconstructed from the repository logistic test.

This is not a bitwise reproduction of the historical eight-node benchmark.
Eight directed ring edges, three predeclared seeds, T=800, 80 shuffles.
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from causationentropy.core.discovery import discover_network


def main():
    seed = int(sys.argv[1])
    label = sys.argv[2]
    n, t, burn = 8, 800, 300
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n))
    for j in range(n):
        a[(j + 1) % n, j] = 1
    x = np.zeros((t + burn, n))
    x[0] = rng.uniform(0.1, 0.9, n)
    for i in range(len(x) - 1):
        f = 3.9 * x[i] * (1 - x[i])
        x[i + 1] = np.clip(
            0.75 * f + 0.25 * (a @ f) + rng.normal(0, 0.01, n),
            1e-5, 1 - 1e-5,
        )
    x = x[burn:]
    truth = {(j, (j + 1) % n, 1) for j in range(n)}
    start = time.perf_counter()
    g = discover_network(
        x, method="standard", information="vine_copula",
        max_lag=1, n_shuffles=80, random_state=42,
        vine_n_internal=5, vine_deg=3, vine_lam=0.015, vine_grid_size=25,
    )
    elapsed = time.perf_counter() - start
    pred = {(int(u[1:]), int(v[1:]), d["lag"]) for u, v, d in g.edges(data=True)}
    tp, fp, fn = len(pred & truth), len(pred - truth), len(truth - pred)
    tn = n * (n - 1) - tp - fp - fn
    result = dict(label=label, seed=seed, seconds=elapsed, tp=tp, fp=fp,
                  fn=fn, tn=tn, recall=tp/(tp+fn),
                  precision=tp/max(1,tp+fp), f1=2*tp/(2*tp+fp+fn),
                  fpr=fp/(fp+tn), data_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  predicted=sorted(pred), numpy=np.__version__, scipy=scipy.__version__,
                  python=platform.python_version(),
                  reported=[dict(source=u, target=v, lag=d["lag"],
                                 cmi=float(d["cmi"]), p_value=float(d["p_value"]))
                            for u,v,d in g.edges(data=True)])
    print("BENCH_RESULT", json.dumps(result, sort_keys=True), flush=True)
    out = Path(sys.argv[3])
    with out.open("a") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
