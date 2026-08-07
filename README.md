# Vehicle Routing Optimization for Small Logistics Companies
### An Enhanced Hybrid Algorithm Approach — CVRPTW

**Author:** STEPHEN Jennifer  
**Institution:** CESI École d'Ingénieurs, Lyon  
**Supervisor:** HORCHANI Leila  
**Academic Year:** 2025–2026  

---

## Project Overview

Small logistics companies operating 3 to 5 delivery vehicles face a critical gap: manual route planning wastes 45 to 60 minutes daily and achieves only 60 to 70 percent efficiency, while commercial optimisation software costs 1,000 to 2,000 EUR per year — out of reach for most small operators.

This project develops and validates an **Enhanced Hybrid Algorithm** for the **Capacitated Vehicle Routing Problem with Time Windows (CVRPTW)**, specifically designed for small logistics companies. The algorithm guarantees 100% capacity and time window constraint compliance, achieves 21 to 24% shorter routes than baseline algorithms, and completes planning in under 4 seconds.

---

## Key Results

| Metric | Result |
|---|---|
| Solution quality vs baselines | 21–24% shorter routes |
| Constraint feasibility | 100% across all 144 experimental runs |
| Average computation time | 3.60 seconds |
| Statistical significance | Kruskal-Wallis H = 29.12, p < 0.001 |
| Multi-trip capability | 80 orders delivered across 2 trips in < 1 second |
| Estimated annual savings | 5,500–6,500 EUR per company |

---

## Project Structure

```
VRP_Project/
├── src/
│   ├── config.py                   # All fleet and algorithm parameters
│   ├── data_loader.py              # Loads São Paulo and Solomon datasets
│   ├── solution.py                 # Hard constraint feasibility evaluator
│   └── algorithms/
│       ├── solomon_i1.py           # Construction heuristic baseline
│       ├── simulated_annealing.py  # Metaheuristic baseline (50,000 iterations)
│       ├── tabu_search.py          # Metaheuristic baseline (memory-based)
│       └── enhanced_hybrid.py      # Proposed solution
├── data/
│   └── processed/                  # São Paulo and Solomon benchmark datasets
├── results/
│   ├── figures/                    # All generated charts and route maps
│   ├── algorithm_comparison.csv    # Full 144-run experimental results
│   ├── algorithm_summary.csv       # Per-algorithm summary statistics
│   └── pairwise_tests.csv          # Statistical test results
├── 01_data_exploration.ipynb       # Load and visualise datasets
├── 02_algorithm_comparison.ipynb   # Run all 4 algorithms, save results
├── 03_statistical_analysis.ipynb   # Kruskal-Wallis and Mann-Whitney tests
├── 04_performance_figures.ipynb    # Generate all publication figures
├── 05_route_visualisation.ipynb    # Plot delivery routes per algorithm
└── 06_multi_trip_planning.ipynb    # Multi-trip overflow scenarios
```

---

## Algorithms Compared

All four algorithms enforce **hard capacity and time window constraints** — no soft penalties, no infeasible solutions.

| Algorithm | Type | Avg Distance | Avg Time | Feasibility |
|---|---|---|---|---|
| **Enhanced Hybrid** | Proposed solution | **273.1 km** | **3.60s** | **100%** |
| Tabu Search | Metaheuristic | 348.8 km | 11.07s | 100% |
| Simulated Annealing | Metaheuristic | 360.4 km | 23.92s | 100% |
| Solomon I1 | Construction heuristic | 360.8 km | 0.64s | 100% |

---

## Datasets

**Real-world São Paulo data (7 instances):**
- `real_delivery_data_saopaulo.xlsx` — 3 days × 50 orders
- `sao_paulo_multiday.xlsx` — 3 days × 51–60 orders
- `sao_paulo_olist.xlsx` — 1 day × 49 orders

Source: [Olist Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — Kaggle/MDIC (2018)

**Solomon VRPTW benchmarks (5 instances):**
- C101, C201 — clustered customer geography
- R201 — random customer geography
- RC101, RC201 — mixed customer geography

Source: Solomon (1987), Operations Research 35(2), 254–265

---

## Requirements

### Python Version
Python 3.8 or higher

### Required Libraries

Install all dependencies with:

```bash
pip install -r requirements.txt
```

**`requirements.txt`:**
```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
scipy>=1.7.0
openpyxl>=3.0.0
jupyter>=1.0.0
notebook>=6.4.0
```

### Library Purposes

| Library | Purpose |
|---|---|
| `numpy` | Distance matrix computation, numerical operations |
| `pandas` | Loading Excel datasets, saving results to CSV |
| `matplotlib` | Generating all charts and route visualisation figures |
| `scipy` | Kruskal-Wallis H-test and Mann-Whitney U-tests |
| `openpyxl` | Reading `.xlsx` dataset files |
| `jupyter` / `notebook` | Running the six experiment notebooks |

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/jenny-steve/Multri-trip-CVRPTW.git
cd VRP_Project
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter

```bash
jupyter notebook
```

Make sure Jupyter opens from the **project root folder** (`VRP_Project/`) — not a subfolder. All relative paths in the notebooks depend on this.

---

## How to Run

Run the notebooks **in order**. Each notebook saves its outputs so subsequent notebooks can load them without re-running.

| Step | Notebook | What it does | Runtime |
|---|---|---|---|
| 1 | `01_data_exploration.ipynb` | Load datasets, verify time windows, plot delivery maps | ~30 seconds |
| 2 | `02_algorithm_comparison.ipynb` | Run all 4 algorithms × 12 datasets × 3 seeds = 144 runs | ~15–20 minutes |
| 3 | `03_statistical_analysis.ipynb` | Kruskal-Wallis + pairwise Mann-Whitney tests + significance matrix | ~10 seconds |
| 4 | `04_performance_figures.ipynb` | Generate all publication charts | ~15 seconds |
| 5 | `05_route_visualisation.ipynb` | Plot route maps for all algorithms | ~2 minutes |
| 6 | `06_multi_trip_planning.ipynb` | Validate multi-trip overflow scenarios | ~2–3 minutes |

> **Note:** Notebook 2 saves results to `results/algorithm_comparison.csv`. On subsequent runs it loads from this file automatically — you only need to run the experiments once.

---

## Configuration

All fleet and algorithm parameters are centralised in `src/config.py`. Change any parameter here and all algorithms adapt automatically — no code modification required.

```python
# Fleet parameters
NUM_VEHICLES      = 4       # Number of delivery vehicles
VEHICLE_CAPACITY  = 40.0    # kg per vehicle

# Depot
DEPOT_LAT   = -23.55        # São Paulo centre
DEPOT_LON   = -46.63
DEPOT_OPEN  = 8  * 60       # 08:00
DEPOT_CLOSE = 18 * 60       # 18:00

# Time windows
TIME_WINDOWS = {
    'morning':   (8*60,  14*60),   # 08:00 – 14:00
    'afternoon': (12*60, 18*60),   # 12:00 – 18:00
    'anytime':   (8*60,  18*60),   # 08:00 – 18:00
}

# Random seeds for reproducibility
RANDOM_SEEDS = [42, 123, 456]
```

---

## Multi-Trip Planning

When total daily demand exceeds fleet capacity (4 × 40 kg = 160 kg) or time windows are too tight for a single trip, the Enhanced Hybrid automatically plans sequential trips.

**Scenario 1 — Capacity overflow (80 orders, ~240 kg demand):**
- Trip 1: 40 orders, 323.0 km, feasible
- Trip 2: 40 orders, 276.5 km, feasible
- Total: 80/80 orders delivered, 599.5 km, < 1 second planning time

**Scenario 2 — Time-window overflow (Solomon R101, 60-min tight windows):**
- Trip 1 + Trip 2: all 60 orders delivered, 734.1 km, feasible
- No order cancelled, no constraint violated

---

## Constraint Design

All algorithms enforce **hard constraints** — infeasible moves are rejected entirely, never accepted with penalties:

- **Capacity:** vehicle load never exceeds `VEHICLE_CAPACITY` kg
- **Time windows:** vehicle always arrives within `[TW_start, TW_end]` for each customer
- **Depot return:** all vehicles return before `DEPOT_CLOSE` (18:00)
- **Waiting:** vehicles arriving early wait at the customer location (permitted)

---

## Output Files

After running all notebooks, the `results/` folder contains:

```
results/
├── algorithm_comparison.csv       # 144 rows — all experimental runs
├── algorithm_summary.csv          # Mean/std per algorithm
├── pairwise_tests.csv             # Mann-Whitney pairwise results
├── multi_trip_summary.csv         # Multi-trip scenario results
└── figures/
    ├── delivery_map.png           # São Paulo order locations
    ├── distance_comparison.png    # Algorithm distance bar chart
    ├── computation_time.png       # Algorithm time bar chart
    ├── feasibility_comparison.png # Feasibility rate chart
    ├── dataset_comparison.png     # Per-dataset grouped bar chart
    ├── radar_comparison.png       # Multi-metric radar chart
    ├── significance_matrix.png    # Statistical significance heatmap
    ├── algorithm_ranking.png      # Ranking with confidence intervals
    ├── route_comparison_grid.png  # 4-panel route comparison map
    ├── routes_enhanced_hybrid.png # Detailed Enhanced Hybrid routes
    └── multi_trip_summary.png     # Multi-trip visualisation
```

---

## References

1. Solomon, M.M. (1987). Algorithms for the vehicle routing and scheduling problems with time window constraints. *Operations Research*, 35(2), 254–265.
2. Laporte, G. (1992). The vehicle routing problem: An overview of exact and approximate algorithms. *European Journal of Operational Research*, 59(3), 345–358.
3. Toth, P. & Vigo, D. (2014). *Vehicle Routing: Problems, Methods, and Applications* (2nd ed.). SIAM.
4. Cordeau, J.F. et al. (2001). A unified tabu search heuristic for vehicle routing problems with time windows. *Journal of the Operational Research Society*, 53(8), 928–936.
5. Kirkpatrick, S. et al. (1983). Optimization by simulated annealing. *Science*, 220(4598), 671–680.
6. Olist Brazilian E-Commerce Dataset (2018). Kaggle/MDIC. https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

---

## Licence

This project is released as open-source for academic and non-commercial use. Free to use, modify, and distribute with attribution.

---

*CESI École d'Ingénieurs — ADS Project — April 2026*
