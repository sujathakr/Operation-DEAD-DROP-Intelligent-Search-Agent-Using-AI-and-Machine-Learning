"""
Operation DEAD DROP - agent.

Pipeline each turn:
  1. PERCEIVE  TELL the knowledge base what the percept proves (kb.py)
  2. INFER     forward chaining + unit resolution (+ resolution on ASK)
  3. BELIEVE   ML priors (intel.py) rank the cells logic cannot decide
  4. PLAN      A*-style choice of the next unvisited cell, never entering a
               cell the KB has proved to be a mine; risk is priced in
  5. RETURN    once the file is picked up, BFS home over visited cells
Everything the agent decides is written to trace.log.
"""
import os
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim import MP, SIZE, manhattan, neighbours
from kb import KnowledgeBase
import intel

RISK_WEIGHT = 60.0          # cost of 100% mine risk, in steps (tuned on random maps)
DIR_OF = {(1, 0): "N", (-1, 0): "S", (0, 1): "E", (0, -1): "W"}
CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]


class Agent:
    def __init__(self, sim):
        self.sim = sim
        self.kb = KnowledgeBase()
        self.visited = set()
        self.tremors = []                    # cells where a tremor was felt
        self.lines = []
        self.file_w = {c: 1.0 for c in CELLS}
        self.mine_p = {c: 0.07 for c in CELLS}
        try:
            self.file_w, self.mine_p, _ = intel.build_priors(sim, self.log)
        except Exception as e:               # never let an ML failure kill the run
            self.log("ML priors failed (%r); using uniform priors" % (e,))
        self._init_kb()

    # ------------------------------------------------------------ logging
    def log(self, msg):
        self.lines.append(msg)

    def dump(self):
        try:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")
            with open(path, "w") as f:
                f.write("\n".join(self.lines) + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------ KB setup
    def _init_kb(self):
        kb = self.kb
        for a in CELLS:
            for b in neighbours(a):
                kb.tell_fact(("Adj", a, b))
            for b in CELLS:
                d = manhattan(a, b)
                if 1 <= d <= 2:
                    kb.tell_fact(("Within2", a, b))
                if d == 1:
                    kb.tell_fact(("Dist1", a, b))
                if d == 2:
                    kb.tell_fact(("Dist2", a, b))
        # Horn rules (matched by unification)
        kb.tell_rule([("Visited", "?c")], ("Safe", "?c"))
        kb.tell_rule([("NoTremor", "?c"), ("Adj", "?c", "?n")], ("Safe", "?n"))
        kb.tell_rule([("SigNone", "?c"), ("Within2", "?c", "?n")], ("NoFile", "?n"))
        kb.tell_rule([("SigStrong", "?c"), ("Dist2", "?c", "?n")], ("NoFile", "?n"))
        kb.tell_rule([("SigWeak", "?c"), ("Dist1", "?c", "?n")], ("NoFile", "?n"))
        # rulebook facts: MP and its two neighbours are always clear
        for c in (MP, (1, 2), (2, 1)):
            kb.tell_fact(("Safe", c))
        # exactly one file exists, and it never shares a cell with a mine
        file_cells = [c for c in CELLS if c != MP]
        # Exactly one file: at least one, plus pairwise at-most-one clauses.
        kb.tell_clause([(True, ("F", c)) for c in file_cells])
        for i, a in enumerate(file_cells):
            for b in file_cells[i + 1:]:
                kb.tell_clause([(False, ("F", a)), (False, ("F", b))])
        for c in CELLS:
            # No cell can contain both a mine and the file.
            kb.tell_clause([(False, ("F", c)), (False, ("M", c))])
        kb.infer()

    # ------------------------------------------------------------ perceive
    def perceive(self, pct):
        kb, pos = self.kb, pct["pos"]
        self.visited.add(pos)
        kb.tell_fact(("Visited", pos))
        # Being alive at this cell without carrying the file proves that the
        # current cell is not the file location. FOUND_FILE is handled below.
        if not pct["has_file"]:
            kb.tell_fact(("NoFile", pos))
        elif pct["last_result"] == "FOUND_FILE":
            kb.tell_clause([(True, ("F", pos))])
        if pct["tremor"]:
            kb.tell_clause([(True, ("M", n)) for n in neighbours(pos)])
            self.tremors.append(pos)
        else:
            kb.tell_fact(("NoTremor", pos))
        if not pct["has_file"]:
            sig = pct["signal"]
            if sig == "STRONG":
                kb.tell_clause([(True, ("F", n)) for n in neighbours(pos)])
                kb.tell_fact(("SigStrong", pos))
            elif sig == "WEAK":
                ring2 = [c for c in CELLS if manhattan(c, pos) == 2]
                kb.tell_clause([(True, ("F", c)) for c in ring2])
                kb.tell_fact(("SigWeak", pos))
            else:
                kb.tell_fact(("SigNone", pos))
        kb.infer()
        if kb.contradiction:
            self.log("WARNING: KB contradiction (inconsistent percepts)")
        self._refresh()

    def _refresh(self):
        """Cache what the KB proves this turn (the KB only changes in perceive)."""
        kb = self.kb
        self.mines = {a[1] for a, v in kb.value.items() if a[0] == "M" and v}
        self.safe = set(self.visited) | {a[1] for a, v in kb.value.items()
                                         if a[0] == "M" and v is False}
        # resolution refutation on frontier cells unit propagation left open
        frontier = {n for v in self.visited for n in neighbours(v)} - self.safe - self.mines
        for c in frontier:
            if kb.ask((False, ("M", c)), max_resolvents=150):
                self.safe.add(c)

    # ------------------------------------------------------------ beliefs
    def known_mine(self, c):
        return c in self.mines

    def known_safe(self, c):
        return c in self.safe

    def file_candidates(self):
        return [c for c in CELLS
                if c not in self.visited and self.kb.value.get(("F", c)) is not False]

    def _odds(self, c):
        p = self.mine_p.get(c, 0.07)
        return p / (1 - p + 1e-9)

    def risk(self, c):
        if self.known_safe(c):
            return 0.0
        if self.known_mine(c):
            return 1.0
        r = self.mine_p.get(c, 0.07)
        for t in self.tremors:                   # unresolved tremor clauses
            nb = neighbours(t)
            if c not in nb or any(self.known_mine(n) for n in nb):
                continue
            unk = [n for n in nb if not self.known_safe(n)]
            tot = sum(self._odds(n) for n in unk) or 1.0
            r = max(r, self._odds(c) / tot)
        return min(r, 1.0)

    def target(self, pos):
        cands = self.file_candidates()
        if not cands:
            return None
        return max(cands, key=lambda c: self.file_w.get(c, 0) - 1e-4 * manhattan(c, pos))

    # ------------------------------------------------------------ planning
    @staticmethod
    def bfs(start, allowed):
        dist, parent = {start: 0}, {start: None}
        q = deque([start])
        while q:
            u = q.popleft()
            for v in neighbours(u):
                if v in allowed and v not in dist:
                    dist[v], parent[v] = dist[u] + 1, u
                    q.append(v)
        return dist, parent

    @staticmethod
    def first_step(parent, goal, start):
        node = goal
        while parent[node] != start:
            node = parent[node]
        return node

    @staticmethod
    def move_to(pos, nxt):
        return ("MOVE", DIR_OF[(nxt[0] - pos[0], nxt[1] - pos[1])])

    def decide(self, pct):
        pos = pct["pos"]
        if pct["has_file"]:
            if pos == MP:
                self.log("at MP with file -> EXTRACT")
                return ("EXTRACT",)
            dist, parent = self.bfs(pos, self.visited | {MP})
            self.log("returning home over visited cells, %d steps" % dist[MP])
            return self.move_to(pos, self.first_step(parent, MP, pos))

        safe = self.safe | {pos}
        reach, parent = self.bfs(pos, safe)
        tgt = self.target(pos)
        best, best_cost = None, 1e9
        # First exhaust provably-safe frontier cells. Only if none exist may
        # the hidden-map policy consider a calculated-risk move.
        safe_frontier = {n for v in reach for n in neighbours(v)
                         if n not in self.visited and self.known_safe(n)
                         and not self.known_mine(n)}
        candidates = safe_frontier
        fallback_used = not bool(candidates)
        if fallback_used:
            candidates = {u for u in CELLS if u not in self.visited
                          and not self.known_mine(u)}
            self.log("CALCULATED-RISK MODE: no logically proven-safe frontier remains; "
                     "ranking unknown cells by intel prior and tremor constraints")
        for u in candidates:
            if u in reach:
                g = reach[u]
            else:
                adj = [n for n in neighbours(u) if n in reach]
                if not adj:
                    continue
                g = min(reach[n] for n in adj) + 1
            h = manhattan(u, tgt) if tgt else 0
            cost = g + 1.01 * h + RISK_WEIGHT * self.risk(u)
            if cost < best_cost:
                best, best_cost = u, cost
        if best is None:
            self.log("no reachable unexplored cell left; mission cannot progress")
            return None
        if best in reach:
            nxt = self.first_step(parent, best, pos)
        else:
            via = min((n for n in neighbours(best) if n in reach), key=lambda n: reach[n])
            nxt = best if via == pos else self.first_step(parent, via, pos)
        proof, proof_steps = self.kb.backward_chain(("Safe", best))
        resolution_proof = self.kb.ask((False, ("M", best)))
        if best in safe_frontier and not proof and not resolution_proof:
            self.log("ERROR: candidate marked safe without a derivation: %s" % (best,))
        proof_kind = "FOL backward chain" if proof else ("resolution refutation" if resolution_proof else "risk fallback")
        step_proof, step_steps = self.kb.backward_chain(("Safe", nxt))
        step_resolution = self.kb.ask((False, ("M", nxt)))
        next_proven = bool(step_proof or step_resolution or nxt in self.visited)
        self.log("DECISION target=%s file_prior=%.3f | aim=%s mine_risk=%.3f | "
                 "aim_proven_safe=%s proof=%s | next_step=%s next_step_proven=%s | "
                 "mode=%s | score=%.3f" % (
            tgt, self.file_w.get(tgt, 0) if tgt else 0, best, self.risk(best),
            self.known_safe(best), proof_kind, nxt, next_proven,
            "calculated-risk" if fallback_used else "proven-safe-frontier", best_cost))
        if not next_proven and nxt not in self.visited:
            self.log("RISK JUSTIFICATION next_step=%s has no logical safety proof; "
                     "estimated mine probability=%.3f from supplied intelligence and "
                     "unresolved tremor constraints" % (nxt, self.risk(nxt)))
        if proof_steps:
            self.log("TARGET PROOF %s" % (proof_steps,))
        if step_steps:
            self.log("NEXT-STEP PROOF %s" % (step_steps,))
        return self.move_to(pos, nxt)


def run(sim):
    agent = Agent(sim)
    percept = sim.reset()
    try:
        while not percept["mission_over"]:
            agent.perceive(percept)
            agent.log("pos=%s tremor=%s signal=%s left=%d proven_mines=%s" % (
                percept["pos"], percept["tremor"], percept["signal"],
                percept["actions_left"],
                sorted(agent.mines)))
            action = agent.decide(percept)
            if action is None:
                agent.log("STOP: no defensible action available")
                break
            agent.log("ACTION %s" % (action,))
            percept = sim.step(action)
            agent.log("   result=%s alive=%s has_file=%s" % (
                percept["last_result"], percept["agent_alive"], percept["has_file"]))
    finally:
        agent.log("SUMMARY %s" % (sim.summary(),))
        agent.dump()
