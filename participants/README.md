# Operation DEAD DROP – corrected submission package

## Mission implementation

This project implements the Python agent required by the Operation Dead Drop briefing. The organiser-provided `sim.py`, practice maps and CSV datasets are retained. The agent does not read hidden mine/file coordinates; it uses simulator percepts plus the supplied intelligence files.

## Modules

| File | Responsibility |
|---|---|
| `agent.py` | `run(sim)` entry point, percept/action loop, decision policy, BFS routing, trace logging |
| `kb.py` | Hand-written unification, Horn forward chaining, SLD-style backward chaining with proof steps, CNF clauses, unit propagation and resolution refutation |
| `intel.py` | Report-reliability classification, signal-distance regression, DBSCAN-informed SIGINT density and fusion into soft priors |
| `ml_report.py` | Reproducible ML evaluation, cost-based threshold, confusion matrix, ROC curve, DBSCAN plots and regression metrics |
| `sim.py` | Organiser-provided simulator; do not modify for submission |
| `run_practice.py` | Runs the agent on Map A or Map B |
| `test_project.py` | Regression tests for logic and both practice maps |
| `ML_REPORT.md` | Generated ML report |
| `trace.log` | Decision/proof trace of the agent on Map A and Map B (two sections) |

## Logic and safety behaviour

- The file constraint is encoded as **at least one** file location plus pairwise **at most one** clauses (exactly one file).
- A cell visited alive without acquiring the file is recorded as `NoFile(cell)`. The cell where `FOUND_FILE` occurs is instead asserted as the file location. This avoids the previous contradictory `Searched -> NoFile` inference on the found-file cell.
- `NoTremor(cell)` plus adjacency proves neighbouring cells safe.
- `STRONG`, `WEAK` and `NONE` readings eliminate file locations according to Manhattan distance.
- The agent first explores provably-safe frontier cells. Only when no provably-safe frontier exists does it use the briefing's calculated-risk fallback for hidden maps that provide no provably safe move. Unknown cells are never silently labelled safe.
- After collecting the file, BFS returns over already visited (therefore survived) cells to the Mission Point.

## Machine learning

- Classification: Logistic Regression estimates report accuracy from claim, source, age, corroborations and signal. Evaluation uses stratified out-of-fold predictions, a confusion matrix and ROC/AUC.
- Threshold: the report selects a threshold by minimising an explicitly declared false-positive/false-negative cost. The briefing does not give numeric costs, so the report labels these values as modelling assumptions rather than official values.
- Clustering: DBSCAN groups SIGINT pings. Cluster inliers receive full weight and isolated noise points receive reduced weight in the spatial density prior.
- Regression: Linear Regression predicts log10(distance) from signal strength and foliage; the output is treated as uncertain evidence, not a guaranteed sensor fact.
- Sensor facts and logical deductions take priority over ML priors.

## Setup

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
```

## Run the practice maps

```bash
python run_practice.py map_A
python run_practice.py map_B --trace
```

## Run regression tests

```bash
python test_project.py
```

## Regenerate the ML report and figures

```bash
python ml_report.py
```

Generated figures are saved under `results/`.

## Verified practice results

The corrected code was executed against the supplied practice simulator:

| Map | File extracted | Agent alive | Actions used | Actions left |
|---|---:|---:|---:|---:|
| Map A | Yes | Yes | 15 | 85 |
| Map B | Yes | Yes | 37 | 63 |

No mine-hit result occurred on either practice map. The trace records the proof path for selected moves on both maps. These are practice-map results only; they do not guarantee success on unseen scoring maps.

## Submission note

The archive contains the shared training CSVs and both practice maps with their map-specific `intel_live.csv`, `sigint_pings.csv` and `listening_posts.csv` files. Keep the directory structure intact so `sim.data_path()` and `sim.map_path()` resolve correctly.
