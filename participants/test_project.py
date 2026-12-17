"""Small regression suite for the corrected Operation Dead Drop package."""
from kb import KnowledgeBase, unify
from sim import Sim
import agent


def test_unification():
    theta = unify(("Safe", "?x"), ("Safe", (2, 3)), {})
    assert theta == {"?x": (2, 3)}


def test_backward_chaining():
    kb = KnowledgeBase()
    kb.tell_fact(("NoTremor", (1, 1)))
    kb.tell_fact(("Adj", (1, 1), (2, 1)))
    kb.tell_rule([("NoTremor", "?c"), ("Adj", "?c", "?n")], ("Safe", "?n"))
    proved, proof = kb.backward_chain(("Safe", (2, 1)))
    assert proved
    assert any(step[0] == "RULE" for step in proof)


def test_exactly_one_file_encoding():
    a = agent.Agent(Sim.practice("map_A"))
    file_clauses = [c for c in a.kb.clauses
                    if c and all(lit[1][0] == "F" for lit in c)]
    assert any(len(c) == 63 for c in file_clauses)  # at-least-one
    assert sum(len(c) == 2 for c in file_clauses) >= 63 * 62 // 2


def test_practice_map(name):
    sim = Sim.practice(name)
    agent.run(sim)
    result = sim.summary()
    assert result["file_extracted"] is True, (name, result)
    assert result["agent_alive"] is True, (name, result)
    assert all(outcome != "MINE" for _, outcome, _ in sim._trace)


if __name__ == "__main__":
    test_unification()
    test_backward_chaining()
    test_exactly_one_file_encoding()
    test_practice_map("map_A")
    test_practice_map("map_B")
    print("All Operation Dead Drop regression tests passed.")
