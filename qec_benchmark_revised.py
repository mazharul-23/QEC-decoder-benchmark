"""
Seeded QEC decoder benchmark (revised for manuscript MANS-SUJ-75-02-26).

Run everything:          python code_revised.py
Run for limited time:    python code_revised.py --budget 250     (re-run to resume)
Quick pipeline test:     python code_revised.py --quick          (never report these)
Figures/tables only:     python code_revised.py --figures-only

Install: pip install numpy pandas matplotlib scikit-learn xgboost stim pymatching scipy torch

Every job writes its own CSV file in qec_results/jobs/ and is skipped if that file
exists, so an interrupted run (e.g. a Colab disconnect) resumes where it stopped.
Delete qec_results/ to start again.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymatching
import sklearn
import stim
import torch
import scipy
import scipy.sparse as sp
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

try:
    import xgboost
    from xgboost import XGBClassifier
except ImportError:
    xgboost = None

# ------------------------------------------------------------------ configuration
warnings.filterwarnings("ignore", message="Sparse")
SEEDS = [42, 43, 44, 45, 46]                 # five independent runs
BASE_P = np.linspace(0.001, 0.15, 12)
BASE_SHOTS = 20_000                          # per p, per run
REP_DISTANCES = [3, 5, 7, 9]

ML_SAMPLES, SWEEP_SAMPLES = 30_000, 5_000
DATA_ERROR_P, BASE_Q, ROUNDS = 0.10, 0.05, 5
Q_LEVELS = np.linspace(0.0, 0.30, 10)

SURFACE_DISTANCES = [3, 5, 9]
NOISE_MODELS = ["independent", "correlated"]
TRAIN_P = [float(round(p, 6)) for p in np.linspace(0.002, 0.10, 8)]
EXTRA_P = [0.004, 0.006, 0.008, 0.010, 0.012]  # threshold window
TEST_P = sorted(set(TRAIN_P + EXTRA_P))
TRAIN_SHOTS, VAL_SHOTS = 2_000, 400          # per training p
TEST_SHOTS_LOW, TEST_SHOTS_HIGH = 20_000, 5_000   # per p, per run
MWPM_EXTRA_SHOTS = 200_000                   # MWPM only, p <= 0.012, per run
EPOCHS, HIDDEN, BATCH, LR = 25, 16, 64, 1e-3

OUT = Path("qec_results")
QUICK = False


def shots_for(p):
    return TEST_SHOTS_LOW if p <= 0.0165 else TEST_SHOTS_HIGH


def subseed(*keys):
    """Deterministic 31-bit seed derived from a tuple of integers."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1)[0] >> 1)


# ------------------------------------------------------------------ codes
H_STEANE = np.array([[0, 0, 0, 1, 1, 1, 1],
                     [0, 1, 1, 0, 0, 1, 1],
                     [1, 0, 1, 0, 1, 0, 1]], dtype=np.int8)
H_3Q = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)


def span_masks(h):
    """All elements of the GF(2) row space of h, as integer bit masks."""
    rows = [int(sum(int(b) << q for q, b in enumerate(r))) for r in h]
    out = {0}
    for r in rows:
        out |= {m ^ r for m in out}
    return np.array(sorted(out))


def syndrome_index(err, h):
    s = (err @ h.T) % 2
    return s @ (1 << np.arange(h.shape[0]))


def lookup_array(h):
    """syndrome index -> minimum-weight correction (rows)."""
    n = h.shape[1]
    table = np.zeros((2 ** h.shape[0], n), dtype=np.int8)
    for q in range(n):
        e = np.eye(n, dtype=np.int8)[q]
        table[syndrome_index(e[None], h)[0]] = e
    return table


def sample_pauli(rng, shots, n, p, channel):
    hit = rng.random((shots, n)) < p
    zero = np.zeros_like(hit)
    if channel == "bit_flip":
        return hit.astype(np.int8), zero.astype(np.int8)
    if channel == "phase_flip":
        return zero.astype(np.int8), hit.astype(np.int8)
    kind = rng.integers(0, 3, size=(shots, n))           # X, Z, Y
    return (hit & (kind != 1)).astype(np.int8), (hit & (kind != 0)).astype(np.int8)


def steane_success(rng, shots, p, channel):
    ex, ez = sample_pauli(rng, shots, 7, p, channel)
    table, stab = lookup_array(H_STEANE), span_masks(H_STEANE)
    ok = np.ones(shots, dtype=bool)
    for e in (ex, ez):
        residual = e ^ table[syndrome_index(e, H_STEANE)]
        ok &= np.isin(residual @ (1 << np.arange(7)), stab)
    return int(ok.sum())


def three_qubit_success(rng, shots, p, channel="depolarizing"):
    ex, ez = sample_pauli(rng, shots, 3, p, channel)
    residual = ex ^ lookup_array(H_3Q)[syndrome_index(ex, H_3Q)]
    ok = ~residual.any(axis=1)
    ok &= np.isin(ez @ (1 << np.arange(3)), span_masks(H_3Q))
    return int(ok.sum())


def repetition_success(d, p, shots, seed):
    c = stim.Circuit.generated("repetition_code:memory", distance=d, rounds=2 * d,
                               before_round_data_depolarization=p,
                               after_clifford_depolarization=p,
                               before_measure_flip_probability=p)
    m = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True))
    det, obs = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return int((~np.any(m.decode_batch(det) != obs, axis=1)).sum())


def job_baseline(run):
    seed, rows = SEEDS[run], []
    for i, p in enumerate(BASE_P):
        rng = np.random.default_rng(subseed(seed, 1, i))
        rows.append(("three_qubit", "depolarizing", 3, p, three_qubit_success(rng, BASE_SHOTS, p)))
        for c, ch in enumerate(["bit_flip", "phase_flip", "depolarizing"]):
            rng = np.random.default_rng(subseed(seed, 2, i, c))
            rows.append(("steane", ch, 3, p, steane_success(rng, BASE_SHOTS, p, ch)))
        for d in REP_DISTANCES:
            ok = repetition_success(d, float(p), BASE_SHOTS, subseed(seed, 3, d, i))
            rows.append(("repetition", "circuit", d, p, ok))
    df = pd.DataFrame(rows, columns=["code", "channel", "distance", "p", "successes"])
    df["shots"], df["seed"] = BASE_SHOTS, seed
    return df


# ------------------------------------------------------------------ ML decoders
ALL_E = ((np.arange(128)[:, None] >> np.arange(7)) & 1).astype(np.int8)
_STAB = span_masks(H_STEANE)
_CANON = np.array([min(m ^ s for s in _STAB) for m in range(128)])
_, COSET = np.unique(_CANON, return_inverse=True)        # 16 classes, 0 = trivial


def make_data(n, q, rng):
    e = (rng.random((n, 7)) < DATA_ERROR_P).astype(np.int8)
    s = (e @ H_STEANE.T) % 2
    obs = np.repeat(s[:, None, :], ROUNDS, axis=1) ^ (rng.random((n, ROUNDS, 3)) < q)
    return obs.reshape(n, -1).astype(np.float32), COSET[e @ (1 << np.arange(7))]


def majority_index(X):
    bits = X.reshape(-1, ROUNDS, 3).mean(axis=1) >= 0.5
    return bits @ np.array([1, 2, 4])


def fit_table(X, y):
    counts = np.zeros((8, 16), dtype=np.int64)
    np.add.at(counts, (majority_index(X), y), 1)
    return counts.argmax(axis=1)


def bayes_exact(q):
    """Exact Bayes-optimal accuracy, balanced accuracy over all 2^15 observations."""
    prior = DATA_ERROR_P ** ALL_E.sum(1) * (1 - DATA_ERROR_P) ** (7 - ALL_E.sum(1))
    syn = (ALL_E @ H_STEANE.T) % 2
    obs = (np.arange(2 ** 15)[:, None] >> np.arange(15)) & 1
    obs = obs.reshape(-1, ROUNDS, 3)
    ones = obs.sum(axis=1)                               # (32768, 3)
    joint = np.zeros((2 ** 15, 16))                      # P(observation, class)
    for e in range(128):
        flips = np.where(syn[e] == 1, ROUNDS - ones, ones).sum(axis=1)
        joint[:, COSET[e]] += prior[e] * q ** flips * (1 - q) ** (15 - flips)
    best = joint.argmax(axis=1)
    hit = joint[np.arange(2 ** 15), best]
    recall = np.bincount(best, weights=hit, minlength=16) / joint.sum(axis=0)
    return float(hit.sum()), float(recall.mean())


def build_models(seed):
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10,
                                                random_state=seed, n_jobs=1),
        "SVM (RBF)": SVC(C=1.0, kernel="rbf", random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
    }
    if xgboost is not None:
        models["XGBoost"] = XGBClassifier(n_estimators=100, max_depth=5, random_state=seed,
                                          n_jobs=1, eval_metric="mlogloss", verbosity=0)
    else:
        models["Gradient boosting (fallback)"] = GradientBoostingClassifier(
            n_estimators=100, max_depth=5, random_state=seed)
    return models


def timed_predict(fn, X, repeats=5):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        pred = fn(X)
        times.append(time.perf_counter() - t)
    return pred, float(np.median(times)) / len(X) * 1e6  # ms per 1,000


def job_ml(run):
    seed = SEEDS[run]
    n = 2_000 if QUICK else ML_SAMPLES
    X, y = make_data(n, BASE_Q, np.random.default_rng(subseed(seed, 10)))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    models = build_models(seed)
    rows, sweep, fitted = [], [], {}

    def record(name, fit_s, fn):
        pred, lat = timed_predict(fn, Xte)
        rows.append(dict(seed=seed, decoder=name, accuracy=accuracy_score(yte, pred),
                         balanced_accuracy=balanced_accuracy_score(yte, pred),
                         macro_f1=f1_score(yte, pred, average="macro", zero_division=0),
                         train_s=fit_s, latency_ms_per_1000=lat))
        fitted[name] = fn
        return pred

    for name, model in models.items():
        t = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t
        pred = record(name, fit_s, model.predict)
        if run == 0 and name == "MLP":
            np.savetxt(OUT / "mlp_confusion_matrix.csv",
                       confusion_matrix(yte, pred, labels=np.arange(16)), fmt="%d", delimiter=",")
    t = time.perf_counter()
    table = fit_table(Xtr, ytr)
    record("Lookup table", time.perf_counter() - t, lambda Z: table[majority_index(Z)])

    rng = np.random.default_rng(subseed(seed, 11))
    for q in Q_LEVELS:
        Xq, yq = make_data(SWEEP_SAMPLES, float(q), rng)
        for name, fn in fitted.items():
            sweep.append(dict(seed=seed, q=float(q), decoder=name,
                              accuracy=accuracy_score(yq, fn(Xq))))
    pd.DataFrame(sweep).to_csv(OUT / "jobs" / f"sweep_{run}.csv", index=False)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ surface code
def surface_circuit(d, p, model):
    base = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=d,
                                  before_round_data_depolarization=p,
                                  before_measure_flip_probability=p)
    if model == "independent":
        return base

    def add(circ):
        out = stim.Circuit()
        for ins in circ:
            if isinstance(ins, stim.CircuitRepeatBlock):
                out.append(stim.CircuitRepeatBlock(ins.repeat_count, add(ins.body_copy())))
                continue
            out.append(ins)
            if ins.name in ("CX", "CNOT"):
                out.append("DEPOLARIZE2", ins.targets_copy(), p)
        return out
    return add(base)


def normalise(rows, cols, vals, n):
    a = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    a = a + sp.identity(n)
    inv = sp.diags(1.0 / np.sqrt(np.asarray(a.sum(axis=1)).ravel()))
    m = (inv @ a @ inv).tocsr().astype(np.float32)
    if n <= 200:
        return torch.from_numpy(m.toarray())
    return torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)),
                                   torch.from_numpy(m.indices.astype(np.int64)),
                                   torch.from_numpy(m.data), size=(n, n))


def plain_graph(dem, n):
    """Unweighted graph of the original GNN."""
    edges = set()
    for ins in dem.flattened():
        if ins.type == "error":
            ids = sorted({t.val for t in ins.targets_copy() if t.is_relative_detector_id()})
            edges |= {(a, b) for a in ids for b in ids if a != b}
    r, c = zip(*edges)
    return normalise(r, c, np.ones(len(r)), n)


def weighted_graph(circuit):
    """DEM-weighted graph plus per-detector position and boundary features."""
    n = circuit.num_detectors
    dem = circuit.detector_error_model(decompose_errors=True)
    edge, boundary, logical = {}, np.zeros(n), np.zeros(n)

    def merge(a, b):
        return a * (1 - b) + b * (1 - a)

    for ins in dem.flattened():
        if ins.type != "error":
            continue
        prob, parts, cur = ins.args_copy()[0], [], [[], False]
        for t in ins.targets_copy():
            if t.is_separator():
                parts.append(cur)
                cur = [[], False]
            elif t.is_relative_detector_id():
                cur[0].append(t.val)
            else:
                cur[1] = True
        parts.append(cur)
        for ids, flips in parts:
            if len(ids) == 2:
                k = tuple(sorted(ids))
                edge[k] = merge(edge.get(k, 0.0), prob)
            elif len(ids) == 1:
                boundary[ids[0]] = merge(boundary[ids[0]], prob)
                if flips:
                    logical[ids[0]] = merge(logical[ids[0]], prob)

    def strength(q):                     # inverse of the matching weight ln((1-q)/q)
        q = np.clip(q, 1e-9, 0.45)
        return 1.0 / np.log((1 - q) / q)

    rows, cols, vals = [], [], []
    for (a, b), q in edge.items():
        rows += [a, b]
        cols += [b, a]
        vals += [float(strength(q))] * 2
    coords = circuit.get_detector_coordinates()
    pos = np.array([coords[i][:3] for i in range(n)], dtype=np.float32)
    pos /= np.maximum(pos.max(axis=0), 1)
    feats = np.column_stack([
        pos,
        np.where(boundary > 0, strength(boundary), 0),
        np.where(logical > 0, strength(logical), 0),
    ]).astype(np.float32)
    return normalise(rows, cols, vals, n), torch.from_numpy(feats)


class GNN(torch.nn.Module):
    """Three graph convolutions, mean pooling and a two-layer head."""

    def __init__(self, in_features):
        super().__init__()
        L = torch.nn.Linear
        self.conv = torch.nn.ModuleList([L(in_features, HIDDEN), L(HIDDEN, HIDDEN),
                                         L(HIDDEN, HIDDEN)])
        self.head1, self.head2 = L(HIDDEN, HIDDEN), L(HIDDEN, 1)

    def forward(self, x, adj):           # x: (batch, nodes, features)
        h = x
        for layer in self.conv:
            b, n, f = h.shape
            z = h.permute(1, 0, 2).reshape(n, b * f)
            z = torch.sparse.mm(adj, z) if adj.layout != torch.strided else adj @ z
            h = torch.relu(layer(z.reshape(n, b, f).permute(1, 0, 2)))
        return self.head2(torch.relu(self.head1(h.mean(dim=1)))).squeeze(-1)


class FlatMLP(torch.nn.Module):
    """Control decoder: no graph and no pooling, so each detector keeps its identity."""

    def __init__(self, detectors):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(detectors, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))

    def forward(self, x, adj):
        return self.net(x.flatten(1)).squeeze(-1)


def features(det, static):
    x = torch.from_numpy(det.astype(np.float32)).unsqueeze(-1)
    if static is None:
        return x
    return torch.cat([x, static.unsqueeze(0).expand(len(x), -1, -1)], dim=-1)


def sample(d, p, model, shots, seed):
    c = surface_circuit(d, p, model)
    det, obs = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return c, det, obs[:, 0]


def job_surface(d, model, variant, run):
    seed = SEEDS[run]
    m_id = NOISE_MODELS.index(model)
    torch.manual_seed(subseed(seed, 20, d, m_id))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rng = np.random.default_rng(subseed(seed, 21, d, m_id))

    graphs = {}

    def graph(p):
        if variant == "mlp":
            return None, None
        key = p if variant == "weighted" else 0
        if key not in graphs:
            c = surface_circuit(d, p if variant == "weighted" else TRAIN_P[0], model)
            if variant == "weighted":
                graphs[key] = weighted_graph(c)
            else:
                dem = c.detector_error_model(decompose_errors=True)
                graphs[key] = (plain_graph(dem, c.num_detectors), None)
        return graphs[key]

    train_shots = 100 if QUICK else TRAIN_SHOTS
    data = {}
    for split, shots, tag in [("train", train_shots, 22), ("val", VAL_SHOTS, 23)]:
        for i, p in enumerate(TRAIN_P):
            _, det, obs = sample(d, p, model, shots, subseed(seed, tag, d, m_id, i))
            data[split, p] = (det, torch.from_numpy(obs.astype(np.float32)))

    net = (FlatMLP(data["val", TRAIN_P[0]][0].shape[1]) if variant == "mlp"
           else GNN(1 if variant == "compact" else 6))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    det_all = np.concatenate([data["train", p][0] for p in TRAIN_P])
    y_all = torch.cat([data["train", p][1] for p in TRAIN_P])

    def batches():
        if variant != "weighted":         # mixed-noise batches, one fixed graph
            order = rng.permutation(len(det_all))
            for s in range(0, len(order), BATCH):
                ids = order[s:s + BATCH]
                yield TRAIN_P[0], det_all[ids], y_all[ids]
        else:                             # one p per batch: edge weights depend on p
            todo = []
            for p in TRAIN_P:
                order = rng.permutation(train_shots)
                todo += [(p, order[s:s + BATCH]) for s in range(0, train_shots, BATCH)]
            for j in rng.permutation(len(todo)):
                p, ids = todo[j]
                yield p, data["train", p][0][ids], data["train", p][1][ids]

    history, epochs, t0, train_s = [], (2 if QUICK else EPOCHS), time.perf_counter(), 0.0
    for epoch in range(epochs):
        t0 = time.perf_counter()
        net.train()
        total = count = correct = 0
        for p, det, y in batches():
            adj, static = graph(p)
            opt.zero_grad()
            logits = net(features(det, static), adj)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(y)
            correct += int(((logits > 0) == (y > 0.5)).sum())
            count += len(y)
        train_s += time.perf_counter() - t0
        net.eval()
        vl = va = vn = 0
        with torch.no_grad():
            for p in TRAIN_P:
                adj, static = graph(p)
                det, y = data["val", p]
                logits = net(features(det, static), adj)
                vl += float(loss_fn(logits, y)) * len(y)
                va += int(((logits > 0) == (y > 0.5)).sum())
                vn += len(y)
        history.append(dict(epoch=epoch + 1, train_loss=total / count, train_acc=correct / count,
                            val_loss=vl / vn, val_acc=va / vn))
    tag = f"{variant}_d{d}_{model}_{run}"
    pd.DataFrame(history).assign(distance=d, noise_model=model, variant=variant, seed=seed)\
        .to_csv(OUT / "jobs" / f"history_{tag}.csv", index=False)

    rows = []
    for p in TEST_P:
        i = int(round(p * 1000))
        shots = 200 if QUICK else shots_for(p)
        circuit, det, obs = sample(d, p, model, shots, subseed(seed, 24, d, m_id, i))
        matching = pymatching.Matching.from_detector_error_model(
            circuit.detector_error_model(decompose_errors=True))
        t = time.perf_counter()
        pred_m = matching.decode_batch(det)[:, 0]
        t_m = time.perf_counter() - t
        adj, static = graph(p)
        t = time.perf_counter()
        out = []
        with torch.no_grad():
            for s in range(0, shots, BATCH):
                out.append(net(features(det[s:s + BATCH], static), adj) > 0)
        t_g = time.perf_counter() - t
        pred_g = torch.cat(out).numpy()
        row = dict(distance=d, noise_model=model, variant=variant, seed=seed, p=p, shots=shots,
                   mwpm_ok=int((pred_m == obs).sum()), zero_ok=int((obs == 0).sum()),
                   gnn_ok=int((pred_g == obs).sum()),
                   mwpm_ms=t_m / shots * 1e6, gnn_ms=t_g / shots * 1e6, train_s=train_s,
                   detectors=circuit.num_detectors, params=sum(w.numel() for w in net.parameters()))
        if variant == "compact" and p <= 0.0125 and not QUICK:
            _, det2, obs2 = sample(d, p, model, MWPM_EXTRA_SHOTS, subseed(seed, 25, d, m_id, i))
            row["mwpm_extra_errors"] = int((matching.decode_batch(det2)[:, 0] != obs2).sum())
            row["mwpm_extra_shots"] = MWPM_EXTRA_SHOTS
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ job runner
def all_jobs():
    jobs = [(f"baseline_{r}", job_baseline, (r,)) for r in range(len(SEEDS))]
    jobs += [(f"ml_{r}", job_ml, (r,)) for r in range(len(SEEDS))]
    for r in range(len(SEEDS)):
        for d in SURFACE_DISTANCES:
            for m in NOISE_MODELS:
                for v in ["compact", "weighted", "mlp"]:
                    jobs.append((f"surface_{v}_d{d}_{m}_{r}", job_surface, (d, m, v, r)))
    return jobs


def environment():
    cpu = platform.processor() or "unknown"
    mem = None
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
        with open("/proc/meminfo") as f:
            mem = round(int(f.readline().split()[1]) / 1024 ** 2, 1)
    except (OSError, StopIteration):
        pass
    info = dict(cpu=cpu, logical_cpus=os.cpu_count(), memory_GiB=mem,
                gpu="not used", os=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                matplotlib=matplotlib.__version__, scikit_learn=sklearn.__version__,
                xgboost=getattr(xgboost, "__version__", "not installed"),
                stim=stim.__version__, pymatching=pymatching.__version__,
                torch=torch.__version__, seeds=SEEDS)
    (OUT / "environment.json").write_text(json.dumps(info, indent=2))


# ------------------------------------------------------------------ tables, figures
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def t_interval(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return T975.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x))


def wilson(k, n, z=1.96):
    ph = k / n
    mid = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def load(prefix):
    files = sorted((OUT / "jobs").glob(prefix + "*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarise():
    base = load("baseline_").groupby(["code", "channel", "distance", "p"], as_index=False)[
        ["successes", "shots"]].sum()
    base["fidelity"] = base.successes / base.shots
    base["lo"], base["hi"] = wilson(base.successes, base.shots)
    base.to_csv(OUT / "summary_baseline.csv", index=False)

    ml = load("ml_")
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "train_s", "latency_ms_per_1000"]
    g = ml.groupby("decoder")[cols]
    ml_sum = g.mean().join(g.agg(t_interval).add_suffix("_ci95"))
    ml_sum.to_csv(OUT / "summary_ml.csv")

    sweep = load("sweep_").groupby(["decoder", "q"]).accuracy.agg(["mean", t_interval])
    sweep.reset_index().to_csv(OUT / "summary_sweep.csv", index=False)
    bayes = pd.DataFrame([(q, *bayes_exact(float(q))) for q in Q_LEVELS],
                         columns=["q", "accuracy", "balanced_accuracy"])
    bayes.to_csv(OUT / "summary_bayes.csv", index=False)
    pd.DataFrame([bayes_exact(BASE_Q)], columns=["accuracy", "balanced_accuracy"])\
        .to_csv(OUT / "summary_bayes_q005.csv", index=False)

    s = load("surface_")
    for col in ["mwpm_extra_errors", "mwpm_extra_shots"]:
        if col not in s:
            s[col] = 0
    # test shots are seeded identically for all decoders, so share the constant-predictor count
    s["p_key"] = (s.p * 1000).round().astype(int)
    s["zero_ok"] = s.groupby(["distance", "noise_model", "seed", "p_key"]).zero_ok.transform("max")
    s["gnn_f"], s["mwpm_f"] = s.gnn_ok / s.shots, s.mwpm_ok / s.shots
    s["zero_f"] = s.zero_ok / s.shots
    keys = ["variant", "distance", "noise_model", "p"]
    g = s.groupby(keys)
    out = g[["gnn_f", "mwpm_f", "zero_f", "gnn_ms", "mwpm_ms", "train_s"]].mean()
    out["gnn_ci"] = g.gnn_f.agg(t_interval)
    tot = g[["mwpm_ok", "shots", "mwpm_extra_errors", "mwpm_extra_shots"]].sum()
    errors = tot.shots - tot.mwpm_ok + tot.mwpm_extra_errors
    shots = tot.shots + tot.mwpm_extra_shots
    out["mwpm_ler"] = errors / shots
    out["mwpm_ler_lo"], out["mwpm_ler_hi"] = wilson(errors, shots)
    out["mwpm_errors"], out["mwpm_shots"] = errors, shots
    out.reset_index().to_csv(OUT / "summary_surface.csv", index=False)

    gaps = []
    s["gap"] = 100 * (s.gnn_f - s.mwpm_f)
    for key, grp in s.groupby(["variant", "distance", "noise_model"]):
        grid = grp[grp.p.isin(TRAIN_P)]
        useful = out.loc[key].query("mwpm_f >= 0.6").index
        useful = [p for p in useful if p in TRAIN_P]
        a = grid.groupby("seed").gap.mean()
        b = grid[grid.p.isin(useful)].groupby("seed").gap.mean()
        gaps.append((*key, a.mean(), t_interval(a), b.mean(), t_interval(b), len(useful)))
    pd.DataFrame(gaps, columns=["variant", "distance", "noise_model", "gap_all", "gap_all_ci",
                                "gap_useful", "gap_useful_ci", "n_useful"])\
        .to_csv(OUT / "summary_gaps.csv", index=False)


STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif",
                                                "DejaVu Serif"],
         "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 12,
         "legend.fontsize": 10, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
         "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
         "lines.linewidth": 1.5, "lines.markersize": 4.5, "axes.titlesize": 11.5,
         "errorbar.capsize": 2.5}
MARKERS = ["o", "s", "^", "D", "v"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=400)
    fig.savefig(OUT / "figures" / f"{name}.pdf")
    plt.close(fig)


def bars(ax, x, y, lo, hi, **kw):
    err = [np.maximum(np.asarray(y - lo), 0), np.maximum(np.asarray(hi - y), 0)]
    ax.errorbar(x, y, yerr=err, **kw)


def figures():
    plt.rcParams.update(STYLE)
    (OUT / "figures").mkdir(exist_ok=True)
    b = pd.read_csv(OUT / "summary_baseline.csv")

    def lines(name, series, ylabel, size=(6.3, 3.7)):
        fig, ax = plt.subplots(figsize=size)
        for i, (label, g) in enumerate(series):
            bars(ax, g.p, g.fidelity, g.lo, g.hi, marker=MARKERS[i], label=label)
        ax.set(xlabel="Physical error probability $p$", ylabel=ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
        save(fig, name)

    dep = b[b.channel == "depolarizing"]
    lines("fig1", [("Steane [[7,1,3]]", dep[dep.code == "steane"]),
                   ("Three-qubit repetition", dep[dep.code == "three_qubit"])],
          "Success probability")
    lines("fig2", [(lab, b[(b.code == "steane") & (b.channel == ch)]) for lab, ch in
                   [("Bit flip", "bit_flip"), ("Phase flip", "phase_flip"),
                    ("Depolarizing", "depolarizing")]], "Success probability")
    rep = b[b.code == "repetition"]
    lines("fig3", [(f"$d$ = {d}", rep[rep.distance == d]) for d in REP_DISTANCES],
          "Logical fidelity")

    cm = np.loadtxt(OUT / "mlp_confusion_matrix.csv", delimiter=",", dtype=int)
    fig, ax = plt.subplots(figsize=(6.3, 5.6))
    im = ax.imshow(cm, cmap="Blues", norm=matplotlib.colors.SymLogNorm(1, vmin=0, vmax=cm.max()))
    for i in range(16):
        for j in range(16):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7.5,
                        color="white" if cm[i, j] > cm.max() ** 0.55 else "black")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.set(xlabel="Predicted class", ylabel="True class")
    fig.colorbar(im, ax=ax, label="Test samples (log scale)", shrink=0.85)
    save(fig, "fig4")

    sw = pd.read_csv(OUT / "summary_sweep.csv")
    by = pd.read_csv(OUT / "summary_bayes.csv")
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for i, (name, g) in enumerate(sw.groupby("decoder")):
        ax.errorbar(g.q, 100 * g["mean"], yerr=100 * g.t_interval, marker=MARKERS[i], label=name)
    ax.plot(by.q, 100 * by.accuracy, "k--", label="Bayes optimal (exact)")
    ax.set(xlabel="Measurement-flip probability $q$", ylabel="Accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "fig5")

    s = pd.read_csv(OUT / "summary_surface.csv")
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 7.6), sharex=True, sharey=True)
    for r, d in enumerate(SURFACE_DISTANCES):
        for c, m in enumerate(NOISE_MODELS):
            ax = axes[r, c]
            a = s[(s.distance == d) & (s.noise_model == m)]
            comp, wt = a[a.variant == "compact"], a[a.variant == "weighted"]
            bars(ax, comp.p, comp.mwpm_f, 1 - comp.mwpm_ler_hi, 1 - comp.mwpm_ler_lo,
                 marker="o", label="MWPM")
            mlp = a[a.variant == "mlp"]
            ax.plot(mlp.p, mlp.zero_f, "k:", label="Always 'no flip'")
            ax.errorbar(mlp.p, mlp.gnn_f, yerr=mlp.gnn_ci, marker="D", label="Flat MLP (control)")
            ax.errorbar(comp.p, comp.gnn_f, yerr=comp.gnn_ci, marker="s", label="Compact GNN")
            ax.errorbar(wt.p, wt.gnn_f, yerr=wt.gnn_ci, marker="^", label="Weighted GNN")
            ax.set_title(f"({'abcdef'[2 * r + c]}) $d$ = {d}, {m}")
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Logical fidelity")
    for ax in axes[2]:
        ax.set_xlabel("Physical error probability $p$")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "figures" / "fig6.png", dpi=400)
    fig.savefig(OUT / "figures" / "fig6.pdf")
    plt.close(fig)

    ml = pd.read_csv(OUT / "summary_ml.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2))
    for ax, col, lab in zip(axes, ["train_s", "latency_ms_per_1000"],
                            ["Training time (s)", "Latency per 1,000 samples (ms)"]):
        ax.bar(ml.decoder, ml[col], yerr=ml[col + "_ci95"], capsize=3)
        ax.set_yscale("log")
        ax.set_ylabel(lab)
        ax.tick_params(axis="x", rotation=40)
    save(fig, "figS1")

    h = load("history_")
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 7.4), sharex=True)
    for r, d in enumerate(SURFACE_DISTANCES):
        for c, m in enumerate(NOISE_MODELS):
            ax = axes[r, c]
            for v, col in [("compact", "C1"), ("weighted", "C2"), ("mlp", "C3")]:
                g = h[(h.distance == d) & (h.noise_model == m) & (h.variant == v)]\
                    .groupby("epoch")[["train_loss", "val_loss"]].mean()
                ax.plot(g.index, g.train_loss, color=col, label=f"{v}, training")
                ax.plot(g.index, g.val_loss, color=col, ls="--", label=f"{v}, validation")
            ax.set_title(f"$d$ = {d}, {m}")
    axes[0, 0].legend(fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cross-entropy loss")
    for ax in axes[2]:
        ax.set_xlabel("Epoch")
    save(fig, "figS2")


def main():
    global QUICK, OUT, SEEDS, SURFACE_DISTANCES, BASE_SHOTS, SWEEP_SAMPLES
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--budget", type=float, default=None, help="stop starting jobs after N seconds")
    ap.add_argument("--figures-only", action="store_true")
    args, _ = ap.parse_known_args()      # parse_known_args also works inside Colab
    if args.quick:
        QUICK, OUT = True, Path("qec_results_quick")
        SEEDS, SURFACE_DISTANCES = [42, 43], [3, 5, 9]
        BASE_SHOTS, SWEEP_SAMPLES = 500, 500
    (OUT / "jobs").mkdir(parents=True, exist_ok=True)
    environment()
    start, longest = time.time(), 0.0
    if not args.figures_only:
        for name, fn, a in all_jobs():
            path = OUT / "jobs" / f"{name}.csv"
            if path.exists():
                continue
            if args.budget and time.time() - start > args.budget:
                print("Budget reached; run again to resume.")
                return
            t = time.time()
            df = fn(*a)
            df.to_csv(path, index=False)
            print(f"{name}: {time.time() - t:.1f} s", flush=True)
    summarise()
    figures()
    print("Done. Results in", OUT.resolve())


if __name__ == "__main__":
    main()
