"""
kb.py - hand-written knowledge base for Operation DEAD DROP.
No external logic libraries. Contains:

  * unify / subst        first-order unification over tuples and ?variables
  * Horn rules           forward chaining with unification (facts -> new facts)
  * CNF clauses          propositional clauses over atoms M(cell) and F(cell)
  * unit resolution      cheap propagation after every TELL
  * resolution refutation  ASK fallback (negate query, resolve to empty clause)

Atoms:   ("M", cell) = "cell holds a mine"    ("F", cell) = "cell holds the file"
Literal: (True, atom) positive, (False, atom) negated.   Clause: frozenset of literals.
"""
from itertools import product

# ----------------------------------------------------------------- unification


def is_var(t):
    return isinstance(t, str) and t.startswith("?")


def unify(x, y, theta):
    if theta is None:
        return None
    if x == y:
        return theta
    if is_var(x):
        return _unify_var(x, y, theta)
    if is_var(y):
        return _unify_var(y, x, theta)
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for a, b in zip(x, y):
            theta = unify(a, b, theta)
            if theta is None:
                return None
        return theta
    return None


def _unify_var(v, x, theta):
    if v in theta:
        return unify(theta[v], x, theta)
    if is_var(x) and x in theta:
        return unify(v, theta[x], theta)
    t = dict(theta)
    t[v] = x
    return t


def subst(x, theta):
    if is_var(x):
        return subst(theta[x], theta) if x in theta else x
    if isinstance(x, tuple):
        return tuple(subst(a, theta) for a in x)
    return x


# ------------------------------------------------------------------- the KB


class KnowledgeBase:
    def __init__(self):
        self.facts = set()          # ground first-order facts, e.g. ("Safe", (2,1))
        self._by_pred = {}          # predicate -> facts          (index)
        self._by_pred_arg = {}      # (predicate, 1st arg) -> facts (index)
        self.rules = []             # (premises, conclusion) Horn rules with ?vars
        self.clauses = set()        # propositional clauses (frozenset of literals)
        self.value = {}             # atom -> True/False, proven by unit resolution
        self.contradiction = False
        self._fired = set()         # facts already converted to clauses

    # ---- TELL ----------------------------------------------------------
    def tell_fact(self, fact):
        if fact in self.facts:
            return
        self.facts.add(fact)
        self._by_pred.setdefault(fact[0], []).append(fact)
        if len(fact) > 1:
            self._by_pred_arg.setdefault((fact[0], fact[1]), []).append(fact)

    def tell_rule(self, premises, conclusion):
        self.rules.append((tuple(premises), conclusion))

    def tell_clause(self, literals):
        clause = frozenset(literals)
        # A tautological clause is always true and adds no information.
        if any((not sign, atom) in clause for sign, atom in clause):
            return
        self.clauses.add(clause)

    # ---- inference -----------------------------------------------------
    def forward_chain(self):
        """Apply Horn rules with unification until no new fact appears."""
        changed = True
        while changed:
            changed = False
            for premises, conclusion in self.rules:
                for theta in self._match(premises, {}):
                    new = subst(conclusion, theta)
                    if new not in self.facts:
                        self.tell_fact(new)
                        changed = True

    def _match(self, premises, theta):
        if not premises:
            yield theta
            return
        first, rest = premises[0], premises[1:]
        pat = subst(first, theta)
        if len(pat) > 1 and not is_var(pat[1]) and not (
                isinstance(pat[1], tuple) and any(is_var(x) for x in pat[1])):
            pool = self._by_pred_arg.get((pat[0], pat[1]), ())
        else:
            pool = self._by_pred.get(pat[0], ())
        for fact in list(pool):
            t2 = unify(first, fact, theta)
            if t2 is not None:
                for t3 in self._match(rest, t2):
                    yield t3

    def _facts_to_clauses(self):
        """Bridge: Safe(c) -> not M(c);  NoFile(c) -> not F(c)."""
        for f in list(self.facts):
            if f in self._fired:
                continue
            if f[0] == "Safe":
                self.tell_clause([(False, ("M", f[1]))])
            elif f[0] == "NoFile":
                self.tell_clause([(False, ("F", f[1]))])
            else:
                continue
            self._fired.add(f)

    def infer(self):
        """Run forward chaining, then unit resolution to a fixed point."""
        self.forward_chain()
        self._facts_to_clauses()
        self._unit_propagate()

    def _unit_propagate(self):
        changed = True
        while changed and not self.contradiction:
            changed = False
            for cl in list(self.clauses):
                live, sat = [], False
                for lit in cl:
                    v = self.value.get(lit[1])
                    if v is None:
                        live.append(lit)
                    elif v == lit[0]:
                        sat = True
                        break
                if sat:
                    continue
                if not live:
                    self.contradiction = True      # observations disagree
                    return
                if len(live) == 1:
                    sign, atom = live[0]
                    self.value[atom] = sign
                    changed = True

    # ---- ASK -----------------------------------------------------------
    def ask(self, literal, max_resolvents=400):
        """True if KB entails the literal, False if not provably so."""
        sign, atom = literal
        v = self.value.get(atom)
        if v is not None:
            return v == sign
        return self._refute(literal, max_resolvents)

    def ask_mine(self, cell):
        return self.value.get(("M", cell)) is True

    def ask_safe(self, cell):
        if self.value.get(("M", cell)) is False:
            return True
        return self.ask((False, ("M", cell)))

    def backward_chain(self, query, max_depth=32):
        """Prove a positive Horn query by backward chaining.

        Returns (proved, proof_steps). Substitutions discovered while proving
        one premise are carried into the next premise (standard SLD-style
        backward chaining).
        """
        serial = [0]

        def freshen(term, mapping):
            if is_var(term):
                if term not in mapping:
                    mapping[term] = term + "__bc" + str(serial[0])
                return mapping[term]
            if isinstance(term, tuple):
                return tuple(freshen(x, mapping) for x in term)
            return term

        def solve(goal, theta, depth, active):
            goal = subst(goal, theta)
            if depth > max_depth or goal in active:
                return None
            active2 = active | {goal}

            for premises, conclusion in self.rules:
                serial[0] += 1
                mapping = {}
                rule_premises = tuple(freshen(x, mapping) for x in premises)
                rule_conclusion = freshen(conclusion, mapping)
                theta_rule = unify(rule_conclusion, goal, dict(theta))
                if theta_rule is None:
                    continue
                current_theta = theta_rule
                steps = []
                for premise in rule_premises:
                    result = solve(premise, current_theta, depth + 1, active2)
                    if result is None:
                        break
                    current_theta, subproof = result
                    steps.extend(subproof)
                else:
                    steps.append(("RULE", (premises, conclusion), subst(goal, current_theta)))
                    return current_theta, steps

            # Facts are the terminal leaves when no rule proves the goal.
            for fact in self._by_pred.get(goal[0], ()):
                theta_fact = unify(goal, fact, dict(theta))
                if theta_fact is not None:
                    return theta_fact, [("FACT", fact)]
            return None

        result = solve(query, {}, 0, set())
        return (result is not None, result[1] if result else [])

    def _simplify(self, cl):
        out = []
        for lit in cl:
            v = self.value.get(lit[1])
            if v is None:
                out.append(lit)
            elif v == lit[0]:
                return None
        return frozenset(out)

    def _refute(self, literal, max_resolvents):
        """Resolution refutation: KB and not(query) |- empty clause.

        Uses a literal index so the 1,953 pairwise exactly-one-file clauses do
        not cause an unnecessary all-pairs scan.
        """
        neg = (not literal[0], literal[1])
        clauses = set()
        for cl in self.clauses:
            simplified = self._simplify(cl)
            if simplified is not None and len(simplified) <= 6:
                clauses.add(simplified)
        clauses.add(frozenset([neg]))
        used = 0
        while True:
            index = {}
            for cl in clauses:
                for lit in cl:
                    index.setdefault(lit, set()).add(cl)
            new = set()
            for c1 in list(clauses):
                for lit in c1:
                    complement = (not lit[0], lit[1])
                    for c2 in index.get(complement, ()):
                        if c1 == c2:
                            continue
                        for resolvent in _resolve(c1, c2):
                            used += 1
                            if not resolvent:
                                return True
                            if len(resolvent) <= 6 and resolvent not in clauses:
                                new.add(resolvent)
                            if used >= max_resolvents:
                                return False
            if not new:
                return False
            clauses |= new


def _resolve(c1, c2):
    """All non-tautological resolvents of two clauses."""
    out = []
    for lit in c1:
        comp = (not lit[0], lit[1])
        if comp in c2:
            r = (c1 - {lit}) | (c2 - {comp})
            if any((not l[0], l[1]) in r for l in r):
                continue                      # tautology
            out.append(frozenset(r))
    return out
