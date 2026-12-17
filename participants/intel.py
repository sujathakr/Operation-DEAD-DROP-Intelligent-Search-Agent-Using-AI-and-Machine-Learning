"""
intel.py - the machine-learning half of the agent.

Three models, all trained from the files shipped in data/:

 1. Report reliability  (LogisticRegression on intel_history.csv)
      P(report is accurate | claim, source, age, corroborations, signal)
 2. Signal -> distance  (LinearRegression on ping_calibration.csv)
      log10(distance) = a + b*strength_dbm + c*foliage
      Used on the 5 listening posts to trilaterate the file.
 3. SIGINT ping cloud   (robust kernel-density estimate, no training needed)
      pings are (x=col, y=row) noisy samples around the file, plus decoys.

build_priors() fuses them into two per-cell maps the agent can use:
      file_w[cell]  relative weight that the file is there
      mine_p[cell]  prior probability that a mine is there
"""
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import DBSCAN

from sim import MP, SIZE

CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
BASE_MINE_P = 0.07          # about 4 mines over 60 unknown cells


def logit(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


# ---------------------------------------------------------------- model 1


def train_reliability(history_csv):
    df = pd.read_csv(history_csv)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["claim", "source"]),
        ("num", StandardScaler(), ["age_hrs", "corroborations", "signal"]),
    ])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])
    model.fit(df[["claim", "source", "age_hrs", "corroborations", "signal"]],
              df["accurate"])
    return model


# ---------------------------------------------------------------- model 2


def train_distance(calib_csv):
    df = pd.read_csv(calib_csv)
    X = df[["strength_dbm", "foliage"]]
    y = np.log10(df["distance"])
    m = LinearRegression().fit(X, y)
    sigma = float(np.std(y - m.predict(X)))
    return m, sigma


# ---------------------------------------------------------------- helpers


def cluster_pings(pings_csv, eps=1.25, min_samples=3):
    """Cluster SIGINT coordinates with DBSCAN; return labels and cluster centres.

    Coordinates are (x=column, y=row). Noise points are retained in the data
    but are not allowed to dominate the cluster-derived location prior.
    """
    df = pd.read_csv(pings_csv)
    xy = df[["x", "y"]].to_numpy(dtype=float)
    model = DBSCAN(eps=eps, min_samples=min_samples).fit(xy)
    labels = model.labels_
    centres = {}
    for label in sorted(set(labels) - {-1}):
        pts = xy[labels == label]
        centres[int(label)] = tuple(map(float, pts.mean(axis=0)))
    return labels, centres


def ping_density(pings_csv, sigma=0.9):
    """DBSCAN-informed kernel density score over all 64 cells."""
    df = pd.read_csv(pings_csv)
    labels, _ = cluster_pings(pings_csv)
    # DBSCAN core clusters receive full weight; isolated noise pings receive
    # a small residual weight rather than being discarded completely.
    weights = np.where(labels == -1, 0.20, 1.0)
    dens = {}
    for (r, c) in CELLS:
        d2 = (df["x"].to_numpy() - c) ** 2 + (df["y"].to_numpy() - r) ** 2
        dens[(r, c)] = float((np.exp(-d2 / (2 * sigma ** 2)) * weights).sum())
    return dens


def trilaterate(posts_csv, dist_model, sigma_log):
    """Likelihood of each cell given distances estimated from the 5 posts."""
    df = pd.read_csv(posts_csv)
    est = dist_model.predict(df[["strength_dbm", "foliage"]])   # log10 distance
    like = {}
    for cell in CELLS:
        sse = 0.0
        for (_, p), e in zip(df.iterrows(), est):
            d = max(math.hypot(cell[0] - p["row"], cell[1] - p["col"]), 0.3)
            sse += ((math.log10(d) - e) / (2.0 * sigma_log)) ** 2   # widened a bit
        like[cell] = math.exp(-0.5 * sse)
    return like


# ---------------------------------------------------------------- fusion


def build_priors(sim, log=None):
    rel = train_reliability(sim.data_path("intel_history.csv"))
    dist_model, sigma_log = train_distance(sim.data_path("ping_calibration.csv"))

    intel = pd.read_csv(sim.map_path("intel_live.csv"))
    p_acc = rel.predict_proba(
        intel[["claim", "source", "age_hrs", "corroborations", "signal"]])[:, 1]

    mine_lo = {c: logit(BASE_MINE_P) for c in CELLS}
    file_lo = {c: 0.0 for c in CELLS}
    for (_, row), p in zip(intel.iterrows(), p_acc):
        cell = (int(row["row"]), int(row["col"]))
        s = max(min(logit(float(p)), 2.5), -2.5)     # log-odds the report is right
        if row["claim"] == "MINE":
            mine_lo[cell] += s
            file_lo[cell] -= max(s, 0)               # a real mine is not the file
        elif row["claim"] == "CLEAR":
            mine_lo[cell] -= s
        elif row["claim"] == "FILE":
            file_lo[cell] += s
            mine_lo[cell] -= max(s, 0)               # file cell cannot hold a mine
        if log:
            log("intel %s %s %s src=%s age=%.1f corr=%d -> P(accurate)=%.2f" % (
                row["report_id"], row["claim"], cell, row["source"],
                row["age_hrs"], row["corroborations"], p))

    dens = ping_density(sim.map_path("sigint_pings.csv"))
    tri = trilaterate(sim.map_path("listening_posts.csv"), dist_model, sigma_log)

    file_w = {}
    for c in CELLS:
        w = math.exp(file_lo[c]) * (0.05 + dens[c]) * (0.02 + tri[c])
        file_w[c] = 0.0 if c == MP else w
    tot = sum(file_w.values()) or 1.0
    file_w = {c: w / tot for c, w in file_w.items()}
    mine_p = {c: 1 / (1 + math.exp(-mine_lo[c])) for c in CELLS}
    for c in (MP, (1, 2), (2, 1)):
        mine_p[c] = 0.0                              # rulebook: always clear
    return file_w, mine_p, {"p_acc": list(map(float, p_acc))}
