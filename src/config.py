"""
ADS Project Configuration
Vehicle Routing Optimization for Small Logistics Companies
CESI École d'Ingénieurs — STEPHEN Jennifer

Context: 4 delivery vehicles, 40 kg capacity each, 45-60 orders/day
All parameters centralised here — algorithms adapt automatically.
"""

# =============================================================================
# FLEET — change here, all algorithms adapt automatically
# =============================================================================
NUM_VEHICLES      = 4       # Number of delivery vehicles
VEHICLE_CAPACITY  = 40.0    # kg per vehicle (cargo box capacity)
SERVICE_TIME_MIN  = 5       # minutes spent at each delivery stop
AVERAGE_SPEED_KMH = 30      # urban delivery speed (São Paulo urban context)

# =============================================================================
# DEPOT (São Paulo centre)
# =============================================================================
DEPOT_LAT   = -23.55
DEPOT_LON   = -46.63
DEPOT_OPEN  = 8  * 60   # 08:00 in minutes from midnight = 480
DEPOT_CLOSE = 18 * 60   # 18:00 in minutes from midnight = 1080

# =============================================================================
# TIME WINDOWS (minutes from midnight)
# morning  : 08:00 – 14:00  couriers aim to deliver by early afternoon
# afternoon: 12:00 – 18:00  afternoon slot, last delivery by depot close
# anytime  : 08:00 – 18:00  flexible, any time during working day
# =============================================================================
TIME_WINDOWS = {
    'morning':   (8*60,  14*60),   # 480  – 840
    'afternoon': (12*60, 18*60),   # 720  – 1080
    'anytime':   (8*60,  18*60),   # 480  – 1080
}

# =============================================================================
# ALGORITHM HYPERPARAMETERS
# =============================================================================
# Simulated Annealing — tuned for 45-60 order instances
SA_INITIAL_TEMP        = 1000.0
SA_COOLING_RATE        = 0.995
SA_MIN_TEMP            = 0.1
SA_ITERATIONS_PER_TEMP = 100
SA_MAX_ITERATIONS      = 50000

# Tabu Search
TS_MAX_ITERATIONS    = 200
TS_TABU_TENURE       = 10
TS_NEIGHBOURHOOD_SIZE = 20

# Enhanced Hybrid
HYBRID_LOCAL_SEARCH_ITER = 100

# =============================================================================
# MULTI-TRIP
# =============================================================================
RELOAD_TIME_MIN       = 15   # minutes to reload at depot between trips
MAX_TRIPS_PER_VEHICLE = 3

# =============================================================================
# EXPERIMENT
# =============================================================================
RANDOM_SEEDS = [42, 123, 456]
MAX_ORDERS_DAY = 60
RESULTS_DIR  = 'results'
FIGURES_DIR  = 'results/figures'
