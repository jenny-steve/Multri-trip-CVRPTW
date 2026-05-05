from .solomon_i1 import SolomonI1
from .simulated_annealing import SimulatedAnnealing
from .tabu_search import TabuSearch
from .enhanced_hybrid import EnhancedHybrid

ALGORITHMS = [SolomonI1, SimulatedAnnealing, TabuSearch, EnhancedHybrid]
ALGORITHM_NAMES = [a().name for a in ALGORITHMS]
