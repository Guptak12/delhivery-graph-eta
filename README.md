# Delhivery Graph-Based ETA Optimization

Graph-based network intelligence project for improving Delhivery ETA prediction beyond clean-road OSRM estimates. The pipeline converts shipment movement data into corridor-level features, builds a directed logistics graph, audits network bottlenecks, trains graph-enhanced ETA models, evaluates FTL vs Carting decisions, and produces an operations strategy memo.

## Current Status

All five phases are implemented. The latest graph-enhanced ETA model beats the tuned baseline on the 7,421-trip holdout set:

| Model | MAE | Within 15% of Actual ETA |
|---|---:|---:|
| Baseline Random Forest | 28.02 min | 49.94% |
| Graph-Enhanced Random Forest | 25.96 min | 55.73% |

Primary outputs are available under `artifacts/metrics/`, `artifacts/models/`, `reports/figures/`, and `reports/memos/`.

## Project Layout

```text
.
|-- configs/                  
|-- data/
|   |-- raw/                  
|   |-- interim/             
|   `-- processed/            
|-- artifacts/
|   |-- graphs/               
|   |-- models/               
|   `-- metrics/              
|-- reports/
|   |-- figures/              
|   `-- memos/                
|-- scripts/                  
`-- src/delhivery_eta/        
```

## Setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the source dataset at:

```text
data/raw/delivery_data.csv
```

## Phase 1: Preprocessing and Graph Construction

Run:

```powershell
python scripts/run_phase1.py --input data/raw/delivery_data.csv
```

Outputs:

- `data/interim/clean_segments.parquet`
- `data/processed/trip_corridor_level.parquet`
- `data/processed/corridor_strata_weights.parquet`
- `artifacts/graphs/delhivery_corridor_graph.pkl`

Phase 1 cleans the shipment data, aggregates segment-level rows into trip/corridor-level records, computes delay ratios, and builds a directed NetworkX graph where facilities are nodes and corridors are weighted edges.

## Phase 2: Bottleneck and Corridor Audit

Run:

```powershell
python scripts/run_phase2.py
```

Outputs:

- `artifacts/metrics/hub_bottleneck_metrics.parquet`
- `artifacts/metrics/delayed_corridor_audit.parquet`
- `reports/figures/network_bottlenecks.png`
- `reports/figures/top_delayed_corridors.png`
- `reports/figures/top_chokepoint_hubs.png`

Current top chokepoint hubs:

| Rank | Hub | SLA Breach Contribution |
|---:|---|---:|
| 1 | Gurgaon Bilaspur HB, Haryana | 10.77% |
| 2 | Bangalore Nelamangala H, Karnataka | 5.84% |
| 3 | Bhiwandi Mankoli HB, Maharashtra | 5.37% |
| 4 | Kolkata Dankuni HB, West Bengal | 3.55% |
| 5 | Hyderabad Shamshabad H, Telangana | 2.76% |

## Phase 3: Graph-Enhanced ETA Prediction

Run:

```powershell
python scripts/run_phase3.py
```

Outputs:

- `artifacts/metrics/phase3_eta_benchmark.parquet`
- `artifacts/metrics/phase3_eta_predictions.parquet`
- `artifacts/models/baseline_eta_random_forest.joblib`
- `artifacts/models/graph_enhanced_eta_random_forest.joblib`

Current holdout benchmark on 7,421 test trips:

| Model | MAE | Within 15% of Actual ETA |
|---|---:|---:|
| Baseline Random Forest | 28.02 min | 49.94% |
| Graph-Enhanced Random Forest | 25.96 min | 55.73% |

Graph advantage:

- 7.34% lower MAE versus the tuned baseline.
- 5.79 percentage point lift in the within-15% business accuracy metric.
- Graph features are generated from training trips only to avoid holdout leakage.

The graph-enhanced model combines standard trip features with corridor attributes, source/destination hub metrics, and weighted graph embeddings derived from the logistics network.

## Phase 4: FTL vs Carting Decision Framework

Run:

```powershell
python scripts/run_phase4.py
```

Outputs:

- `artifacts/metrics/phase4_route_type_decisions.parquet`
- `artifacts/metrics/phase4_decision_rules.parquet`
- `artifacts/models/route_type_eta_decision_model.joblib`

The framework scores each holdout shipment as both `FTL` and `Carting`, estimates ETA, transport cost, late-minute penalty exposure, and recommends the route type with the lower generalized cost.

Default recommendation mix:

| Recommended Mode | Share |
|---|---:|
| Carting | 92.52% |
| FTL | 7.48% |

Cost assumptions can be tuned through CLI flags such as:

```powershell
python scripts/run_phase4.py --late-penalty-per-minute 50 --value-of-time-per-minute 20
```

## Phase 5: Network Operations Strategy Memo

Memo output:

```text
reports/memos/network_operations_strategy_memo.md
```

The memo translates the graph audit and model outputs into executive recommendations for hub upgrades, corridor interventions, FTL vs Carting policy, and estimated SLA/revenue-at-risk impact.

## End-to-End Run Order

```powershell
python scripts/run_phase1.py --input data/raw/delivery_data.csv
python scripts/run_phase2.py
python scripts/run_phase3.py
python scripts/run_phase4.py
```

Then review:

- Bottleneck figures in `reports/figures/`
- Model metrics in `artifacts/metrics/`
- Strategy memo in `reports/memos/network_operations_strategy_memo.md`
