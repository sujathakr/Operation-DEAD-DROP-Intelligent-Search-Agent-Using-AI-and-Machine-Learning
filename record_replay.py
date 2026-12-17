"""
record_replay.py - runs the REAL Operation Dead Drop agent (participants/agent.py)
on the practice maps and records every turn (percept, knowledge-base state,
ML priors, decision, proof) into ui/data/replays.js for the animated UI.

    python record_replay.py

Nothing here changes the agent: it mirrors agent.run() and snapshots after each step.
"""
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PART = os.path.join(HERE, "participants")
sys.path.insert(0, PART)

from sim import Sim, MP, SIZE, neighbours, manhattan      # noqa: E402
import agent as agent_mod                                  # noqa: E402
import intel                                               # noqa: E402
import pandas as pd                                        # noqa: E402

CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]


def fmt_term(t):
    if isinstance(t, tuple):
        if t and isinstance(t[0], str):
            return "%s(%s)" % (t[0], ", ".join(fmt_term(x) for x in t[1:]))
        return "(" + ",".join(fmt_term(x) for x in t) + ")"
    return str(t)


def fmt_proof(steps):
    out = []
    for step in steps:
        kind = step[0]
        if kind == "FACT":
            out.append({"kind": "FACT", "text": fmt_term(step[1])})
        else:
            body, head = step[1]
            derived = fmt_term(step[2]) if len(step) > 2 else fmt_term(head)
            out.append({"kind": "RULE",
                        "text": " ∧ ".join(fmt_term(b) for b in body) + "  ⟹  " + fmt_term(head),
                        "derived": derived})
    return out


def cell_key(c):
    return "%d,%d" % c


def static_info(sim, ag):
    """Everything that is known before the first move."""
    rel = intel.train_reliability(sim.data_path("intel_history.csv"))
    reports = pd.read_csv(sim.map_path("intel_live.csv"))
    p_acc = rel.predict_proba(reports[["claim", "source", "age_hrs", "corroborations", "signal"]])[:, 1]
    labels, centres = intel.cluster_pings(sim.map_path("sigint_pings.csv"))
    pings = pd.read_csv(sim.map_path("sigint_pings.csv"))
    posts = pd.read_csv(sim.map_path("listening_posts.csv"))
    dist_model, sigma = intel.train_distance(sim.data_path("ping_calibration.csv"))
    est = dist_model.predict(posts[["strength_dbm", "foliage"]])
    return {
        "reports": [{"id": r.report_id, "row": int(r.row), "col": int(r.col), "claim": r.claim,
                     "source": r.source, "age": float(r.age_hrs), "corr": int(r.corroborations),
                     "p": float(p)} for r, p in zip(reports.itertuples(), p_acc)],
        "pings": [{"id": r.ping_id, "x": float(r.x), "y": float(r.y), "cluster": int(l)}
                  for r, l in zip(pings.itertuples(), labels)],
        "centres": {str(k): list(v) for k, v in centres.items()},
        "posts": [{"id": r.post_id, "row": int(r.row), "col": int(r.col), "foliage": float(r.foliage),
                   "dbm": float(r.strength_dbm), "dist": float(10 ** e)}
                  for r, e in zip(posts.itertuples(), est)],
        "file_w": {cell_key(c): ag.file_w[c] for c in CELLS},
        "mine_p": {cell_key(c): ag.mine_p[c] for c in CELLS},
    }


def snapshot(ag, pct):
    cands = ag.file_candidates()
    frontier = {n for v in ag.visited for n in neighbours(v)} - ag.visited
    return {
        "pos": list(pct["pos"]),
        "tremor": pct["tremor"], "signal": pct["signal"],
        "last_result": pct["last_result"], "alive": pct["agent_alive"],
        "has_file": pct["has_file"], "left": pct["actions_left"],
        "visited": sorted(cell_key(c) for c in ag.visited),
        "mines": sorted(cell_key(c) for c in ag.mines),
        "safe": sorted(cell_key(c) for c in ag.safe),
        "tremors": sorted(cell_key(c) for c in ag.tremors),
        "file_cands": sorted(cell_key(c) for c in cands),
        "risk": {cell_key(c): round(ag.risk(c), 3) for c in frontier if c not in ag.safe},
        "kb": {"cells_safe_proven": len(ag.safe), "mines_proven": len(ag.mines),
               "file_candidates": len(cands),
               "clauses": len(ag.kb.clauses) if hasattr(ag.kb, "clauses") else None},
    }


def record(map_name):
    sim = Sim.practice(map_name, PART)
    ag = agent_mod.Agent(sim)
    pct = sim.reset()
    steps = []
    n_init_lines = len(ag.lines)
    while not pct["mission_over"]:
        ag.perceive(pct)
        snap = snapshot(ag, pct)
        before = len(ag.lines)
        ag.log("pos=%s tremor=%s signal=%s" % (pct["pos"], pct["tremor"], pct["signal"]))
        action = ag.decide(pct)
        lines = ag.lines[before:]
        decision, target_proof, step_proof, notes = None, [], [], []
        for ln in lines:
            if ln.startswith("DECISION"):
                decision = ln
            elif ln.startswith("TARGET PROOF"):
                target_proof = fmt_proof(ast.literal_eval(ln[len("TARGET PROOF "):]))
            elif ln.startswith("NEXT-STEP PROOF"):
                step_proof = fmt_proof(ast.literal_eval(ln[len("NEXT-STEP PROOF "):]))
            elif not ln.startswith("pos="):
                notes.append(ln)
        # parse a few decision fields for display
        dec = {}
        if decision:
            import re
            for k, v in re.findall(r"(\w+)=(\([^)]*\)|FOL backward chain|resolution refutation|risk fallback|[^\s|]+)", decision):
                dec[k] = v
            dec["raw"] = decision
        snap["decision"] = dec
        snap["target_proof"], snap["step_proof"], snap["notes"] = target_proof, step_proof, notes
        if action is None:
            snap["action"] = None
            steps.append(snap)
            break
        snap["action"] = list(action)
        pct = sim.step(action)
        snap["result"] = pct["last_result"]
        snap["next_pos"] = list(pct["pos"])
        steps.append(snap)
    # final state frame (after last action)
    ag.perceive(pct) if not pct["mission_over"] else None
    final = {"pos": list(pct["pos"]), "result": pct["last_result"], "alive": pct["agent_alive"],
             "has_file": pct["has_file"], "left": pct["actions_left"]}
    return {
        "name": map_name,
        "size": SIZE,
        "truth": {"mines": [list(m) for m in sorted(sim._mines)], "file": list(sim._file)},
        "static": static_info(sim, ag),
        "steps": steps,
        "final": final,
        "summary": sim.summary(),
        "init_log": ag.lines[:n_init_lines],
    }


if __name__ == "__main__":
    out = {m: record(m) for m in ("map_A", "map_B")}
    path = os.path.join(HERE, "ui", "data", "replays.js")
    with open(path, "w") as f:
        f.write("window.REPLAYS = " + json.dumps(out) + ";\n")
    for m, r in out.items():
        print(m, r["summary"], "steps:", len(r["steps"]))
    print("wrote", path, os.path.getsize(path), "bytes")
