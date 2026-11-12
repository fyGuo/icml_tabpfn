"""AIPW for the ATE with TabPFN nuisances: full-sample fit (no cross-fitting) vs
K-fold cross-fitting, with a random forest as the memorising (non-stable) contrast.

Setting = Section 3.1 of the paper: O = (L, A, Y), binary A and Y,
  theta = E(Y^1) - E(Y^0),
  m(O; theta, g) = theta - {mu(1,L) - mu(0,L)} - A/pi(L) {Y - mu(1,L)} + (1-A)/(1-pi(L)) {Y - mu(0,L)}.
mu(a, L) is fit as ONE classifier of Y on (L, A) and predicted at A=1 and A=0,
pi(L) as a classifier of A on L.

Arms (per replication, all on the SAME simulated dataset):
  oracle      true mu, pi                       (benchmark)
  tabpfn_full TabPFN fit on all n rows, predicts the same rows   <- the paper's claim
  tabpfn_cf   TabPFN, K-fold cross-fitting
  rf_full     random forest (sklearn default, min_samples_leaf=1), no splitting
  rf_cf       same random forest, K-fold cross-fitting

Output: one row per (rep, arm) appended to a CSV; rerunning the same command skips
(n, rep, arm) triples already present (resumable).

  python aipw_sim.py --n 500 1000 2000 4000 --reps 200
"""
import argparse
import csv
import os
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
# TabPFN licence token: env var TABPFN_TOKEN, else KEY=VALUE lines in sim/.env, else the
# original location on the first Mac.
ENV_CANDIDATES = [HERE / ".env", HERE.parent / ".env",
                  Path("/Users/fuyuguo/Collab_Sinclair/CausalTransPrediction/logit_tv/tabpfn_exp/.env")]
CLIP = 0.01          # propensity clipping, applied identically in every arm
P = 4                # number of confounders


def load_env():
    """TabPFN licence token (never printed)."""
    path = next((p for p in ENV_CANDIDATES if p.exists()), None)
    if path is not None:
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ----------------------------------------------------------------------------- DGP
def true_pi(L):
    return expit(-0.2 + 0.5 * L[:, 0] - 0.4 * L[:, 1] + 0.3 * L[:, 0] * L[:, 2]
                 + 0.4 * np.sin(np.pi * L[:, 3] / 2))


def true_mu(a, L):
    return expit(-0.4 + 0.8 * a + 0.7 * L[:, 0] - 0.5 * L[:, 1] ** 2 + 0.6 * L[:, 2]
                 + 0.4 * a * L[:, 3] + 0.3 * L[:, 1] * L[:, 2])


def simulate(n, rng):
    L = rng.standard_normal((n, P))
    A = rng.binomial(1, true_pi(L))
    Y = rng.binomial(1, np.where(A == 1, true_mu(1, L), true_mu(0, L)))
    return L, A, Y


def true_ate(m=4_000_000, seed=12345):
    L = np.random.default_rng(seed).standard_normal((m, P))
    return float(np.mean(true_mu(1, L) - true_mu(0, L)))


THETA0 = None  # filled lazily


# ------------------------------------------------------------------------ learners
def _device():
    dev = os.environ.get("TABPFN_DEVICE")
    if dev:
        return dev
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_clf(kind, seed, ens):
    if kind == "tabpfn":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(device=_device(), random_state=seed, n_estimators=ens)
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)


def fit_predict(kind, L, A, Y, train, test, seed, ens):
    """Fit pi and mu on rows `train`; return (pi_hat, mu1_hat, mu0_hat) on rows `test`."""
    Lt, Lq = L[train], L[test]
    pi_m = make_clf(kind, seed, ens).fit(Lt, A[train])
    mu_m = make_clf(kind, seed, ens).fit(np.column_stack([Lt, A[train]]), Y[train])
    pi_h = pi_m.predict_proba(Lq)[:, 1]
    nq = len(Lq)
    Q = np.vstack([np.column_stack([Lq, np.ones(nq)]), np.column_stack([Lq, np.zeros(nq)])])
    mu_q = mu_m.predict_proba(Q)[:, 1]            # one forward pass for both arms of A
    return pi_h, mu_q[:nq], mu_q[nq:]


def nuisances(kind, L, A, Y, crossfit, K, seed, ens):
    n = len(Y)
    if not crossfit:
        idx = np.arange(n)
        return fit_predict(kind, L, A, Y, idx, idx, seed, ens)
    pi_h, mu1, mu0 = np.empty(n), np.empty(n), np.empty(n)
    folds = np.random.default_rng(seed + 7).permutation(n) % K
    for k in range(K):
        te, tr = np.where(folds == k)[0], np.where(folds != k)[0]
        pi_h[te], mu1[te], mu0[te] = fit_predict(kind, L, A, Y, tr, te, seed, ens)
    return pi_h, mu1, mu0


# ----------------------------------------------------------------------- estimator
def aipw(A, Y, pi_h, mu1, mu0):
    pi_h = np.clip(pi_h, CLIP, 1 - CLIP)
    phi = mu1 - mu0 + A / pi_h * (Y - mu1) - (1 - A) / (1 - pi_h) * (Y - mu0)
    est = phi.mean()
    se = phi.std(ddof=1) / np.sqrt(len(Y))
    return est, se


ARMS = {  # name -> (learner, crossfit)
    "oracle": (None, False),
    "tabpfn_full": ("tabpfn", False),
    "tabpfn_cf": ("tabpfn", True),
    "rf_full": ("rf", False),
    "rf_cf": ("rf", True),
}
FIELDS = ["n", "rep", "seed", "arm", "est", "se", "theta0", "pi_mse", "mu_mse",
          "resid_cov", "secs"]


def one(task):
    """task = (arm, n, rep, seed, K, ens) -> result dict."""
    arm, n, rep, seed, K, ens = task
    warnings.filterwarnings("ignore")
    L, A, Y = simulate(n, np.random.default_rng(seed))
    t0 = time.time()
    kind, cf = ARMS[arm]
    pt, m1t, m0t = true_pi(L), true_mu(1, L), true_mu(0, L)
    if kind is None:
        pi_h, mu1, mu0 = pt, m1t, m0t
    else:
        pi_h, mu1, mu0 = nuisances(kind, L, A, Y, cf, K, seed, ens)
    est, se = aipw(A, Y, pi_h, mu1, mu0)
    mu_obs_h = np.where(A == 1, mu1, mu0)
    mu_obs_t = np.where(A == 1, m1t, m0t)
    return dict(n=n, rep=rep, seed=seed, arm=arm, est=est, se=se, theta0=THETA0,
                pi_mse=np.mean((pi_h - pt) ** 2), mu_mse=np.mean((mu_obs_h - mu_obs_t) ** 2),
                # own-label leakage: sqrt(n) * mean[(Y - mu)(mu_hat - mu)] -- the empirical-
                # process term that cross-fitting kills; ~0 for a stable learner
                resid_cov=np.sqrt(n) * np.mean((Y - mu_obs_t) * (mu_obs_h - mu_obs_t)),
                secs=round(time.time() - t0, 2))


def _init_worker(theta0):
    global THETA0
    THETA0 = theta0
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"


def main():
    global THETA0
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--K", type=int, default=5, help="cross-fitting folds")
    ap.add_argument("--ens", type=int, default=4, help="TabPFN n_estimators")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed0", type=int, default=20261111)
    ap.add_argument("--out", default="results/aipw_sim.csv")
    args = ap.parse_args()
    load_env()
    out = HERE / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    THETA0 = true_ate()
    print(f"true ATE = {THETA0:.5f}", flush=True)

    done = set()
    if out.exists():
        with out.open() as f:
            done = {(int(r["n"]), int(r["rep"]), r["arm"]) for r in csv.DictReader(f)}

    def write(row):
        new = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

    cpu_arms = [a for a in args.arms if ARMS[a][0] != "tabpfn"]
    gpu_arms = [a for a in args.arms if ARMS[a][0] == "tabpfn"]
    mk = lambda arms: [(a, n, r, args.seed0 + 1000 * n + r, args.K, args.ens)
                       for n in args.n for r in range(args.reps) for a in arms
                       if (n, r, a) not in done]

    # CPU arms in parallel first (fast), then TabPFN serially on the one GPU
    tasks = mk(cpu_arms)
    if tasks:
        from concurrent.futures import ProcessPoolExecutor
        t0 = time.time()
        with ProcessPoolExecutor(args.jobs, initializer=_init_worker, initargs=(THETA0,)) as ex:
            for k, row in enumerate(ex.map(one, tasks, chunksize=4), 1):
                write(row)
                if k % 200 == 0 or k == len(tasks):
                    print(f"  cpu arms {k}/{len(tasks)} ({time.time()-t0:.0f}s)", flush=True)
    tasks = mk(gpu_arms)
    t0 = time.time()
    for k, task in enumerate(tasks, 1):
        row = one(task)
        write(row)
        if k % 10 == 0 or k == len(tasks):
            el = time.time() - t0
            print(f"  tabpfn {k}/{len(tasks)}  last: n={row['n']} {row['arm']} "
                  f"{row['secs']:.1f}s  ETA {el/k*(len(tasks)-k)/60:.0f} min", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
