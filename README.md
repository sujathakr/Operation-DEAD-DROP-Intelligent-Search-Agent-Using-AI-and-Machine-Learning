# Operation DEAD DROP – Animated Simulation UI

An animated replay of your **real** agent (`participants/agent.py`) solving the practice maps.
Every frame in the UI comes from an actual run – nothing is faked.

## Open it (no install needed)

Open `ui/index.html` in any modern browser (double-click works – data is bundled in `ui/data/replays.js`).

## What you will see

* **Pipeline strip** – the 5 phases of each turn: Perceive → Infer → Believe → Plan → Act, lighting up in order.
* **Sector map** – agent token, path trail (teal = searching, amber = carrying the file home), visited / proven-safe / proven-mine cells, tremor ≈ and signal ●/●● badges.
* **Layers** – file belief (ML prior ∩ logic), mine prior, risk, intel reports, SIGINT pings + DBSCAN clusters, listening posts + estimated range, and *Reveal truth*.
* **Live reasoning** – actions left, percept, knowledge-base counts, the decision trace and the proof chain (backward chaining) for the next step.
* **Intel & ML** – report reliability table, signal→distance regression, cluster summary, ROC and confusion matrix.
* **How it works** and a clickable **Step log**.

Controls: Play/Pause, step ◀ ▶, scrubber, speed. Keys: `Space`, `←`, `→`, `Home`.

## Regenerate the replays (optional)

```bash
pip install -r participants/requirements.txt
python record_replay.py          # re-runs agent.py on map_A and map_B -> ui/data/replays.js
```

Drop a new map into `participants/maps/` and add its name to the tuple at the bottom of `record_replay.py`
(and an `<option>` in `ui/index.html`) to animate it as well.

## Layout

```
record_replay.py        runs the real agent and records every turn
participants/           your original project (agent, kb, intel, sim, maps, data) – unchanged
ui/index.html           page
ui/style.css            styling
ui/app.js               animation / playback engine
ui/data/replays.js      recorded runs (generated)
ui/assets/*.png         ML report figures
```

Recorded results match your README: Map A – 15 actions, Map B – 37 actions, both extracted alive.
