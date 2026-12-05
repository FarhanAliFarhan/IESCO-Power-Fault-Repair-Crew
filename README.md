# AI-Based Smart Operations System - IESCO Power-Fault Repair Crew

AI Lab Open Ended Lab (OEL), BSCS 4th semester, Fall-2026.
An agent finds the best route for a repair crew to power faults. Machine-learning
models predict the risk and the repair time, and the agent uses these predictions.

## Setup (Python 3.10 - 3.12)
```
pip install -r requirements.txt
python main.py
```

## Order of use
1. **Module 2** first - generates `CSV/iesco_fault_dataset.csv` (400 records, fixed seed 42).
2. **Module 3** - trains KNN and two Keras ANNs, evaluates them, saves the best model in `models/`.
3. **Module 4** - uses the model saved by Module 3 (run Module 3 first).

## Files
| File | Content |
|---|---|
| `main.py` | Console menu that loads all modules |
| `Module1_agent_search.py` | Model-based reflex agent, weighted grid, BFS / DFS / A*, comparison, 3 layouts |
| `Module2_data_ml.py` | Dataset generation, Pandas pipeline, EDA, KNN, K-Means |
| `Module3_neural_network.py` | Keras ANN, evaluation, model saving, prediction service |
| `Module4_integrated_system.py` | Risk-aware routing, multi-target planning, re-planning, experiments |
| `CSV/` | Generated dataset |
| `models/` | Saved model, preprocessor, regressor (created by Module 3) |

## Design in one paragraph
Each cell of the 10x10 service area is a feeder zone with a real test-set fault record,
so its true risk and the model's predicted risk are both known. The agent plans with
predicted risk (cost = base + 3 x risk level) while the world charges the true cost, so
prediction errors have a real effect. Performance measure: priority-weighted mean
completion time of all targets (lower is better).
