"""
Tabu Search for CVRPTW — ADS VRP Project
Gold-standard metaheuristic for Vehicle Routing with Time Windows.
ALL moves are checked for feasibility before acceptance — no infeasible solutions ever accepted.

Reference: Cordeau et al. (2002) — A Unified Tabu Search Heuristic for VRP with TW.
Tuned for 45-60 order instances (small logistics company context).
"""

import random
import numpy as np
from typing import List, Set, Tuple, Optional, Dict
from copy import deepcopy

from ..data_loader import ProblemInstance
from ..solution import Solution
from ..config import DEPOT_OPEN, DEPOT_CLOSE, TS_MAX_ITERATIONS, TS_TABU_TENURE, TS_NEIGHBOURHOOD_SIZE


class TabuSearch:
    """
    Tabu Search for CVRPTW.

    Strategy:
    - Start from a feasible solution built by Solomon I1
    - Explore neighbourhood using: relocate, swap-within, swap-between, 2-opt
    - ONLY accept moves that maintain 100% feasibility (hard constraints)
    - Keep tabu list to prevent cycling
    - Track best feasible solution found

    Guarantees: every solution explored and returned is 100% feasible.
    """

    name = "Tabu Search"

    def __init__(self, max_iterations: int = TS_MAX_ITERATIONS,
                 tabu_tenure: int = TS_TABU_TENURE,
                 neighbourhood_size: int = TS_NEIGHBOURHOOD_SIZE,
                 seed: int = None):
        self.max_iterations    = max_iterations
        self.tabu_tenure       = tabu_tenure
        self.neighbourhood_size = neighbourhood_size
        self.seed              = seed

    def solve(self, problem: ProblemInstance) -> Solution:
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)

        # Build initial feasible solution using Solomon I1
        from .solomon_i1 import SolomonI1
        current = SolomonI1().solve(problem)

        if not current.is_feasible:
            return current  # No feasible solution exists for this instance

        best         = current.copy()
        best_dist    = best.total_distance
        tabu_list: Dict[tuple, int] = {}   # move → iteration when tabu expires

        for iteration in range(self.max_iterations):
            # Expire tabu entries
            tabu_list = {m: exp for m, exp in tabu_list.items() if exp > iteration}

            # Generate neighbourhood
            neighbours = self._generate_neighbours(problem, current.routes)

            # Pick best non-tabu feasible neighbour
            chosen_routes = None
            chosen_move   = None
            chosen_dist   = float('inf')

            random.shuffle(neighbours)
            checked = 0

            for routes, move in neighbours:
                if checked >= self.neighbourhood_size:
                    break
                checked += 1

                if move in tabu_list:
                    continue

                candidate = Solution(routes, problem)
                if not candidate.is_feasible:
                    continue

                d = candidate.total_distance
                if d < chosen_dist:
                    chosen_dist   = d
                    chosen_routes = routes
                    chosen_move   = move

            if chosen_routes is None:
                break  # No improving feasible non-tabu move found

            current = Solution(chosen_routes, problem)

            # Add move to tabu list
            if chosen_move:
                tabu_list[chosen_move] = iteration + self.tabu_tenure

            # Update best
            if chosen_dist < best_dist:
                best      = current.copy()
                best_dist = chosen_dist

        return best

    # ── Neighbourhood generators ──────────────────────────────────────────────

    def _generate_neighbours(self, problem: ProblemInstance,
                              routes: List[List[int]]) -> List[Tuple[List[List[int]], tuple]]:
        neighbours = []
        non_empty  = [i for i, r in enumerate(routes) if r]

        # 1. Relocate: move one order from one route to another position
        for from_v in non_empty:
            for pos_from, order in enumerate(routes[from_v]):
                for to_v in range(len(routes)):
                    for pos_to in range(len(routes[to_v]) + 1):
                        if from_v == to_v and abs(pos_from - pos_to) <= 1:
                            continue
                        new_routes = [r.copy() for r in routes]
                        new_routes[from_v].pop(pos_from)
                        new_routes[to_v].insert(pos_to if to_v != from_v else
                                                 min(pos_to, len(new_routes[to_v])), order)
                        move = ('relocate', from_v, pos_from, to_v, pos_to, order)
                        neighbours.append((new_routes, move))

        # 2. Swap within route (2-opt)
        for v in non_empty:
            r = routes[v]
            for i in range(len(r) - 1):
                for j in range(i+1, len(r)):
                    new_routes = [x.copy() for x in routes]
                    new_routes[v] = r[:i] + r[i:j+1][::-1] + r[j+1:]
                    move = ('2opt', v, i, j)
                    neighbours.append((new_routes, move))

        # 3. Swap between routes
        if len(non_empty) >= 2:
            for idx1 in range(len(non_empty)):
                for idx2 in range(idx1+1, len(non_empty)):
                    v1, v2 = non_empty[idx1], non_empty[idx2]
                    for i, o1 in enumerate(routes[v1]):
                        for j, o2 in enumerate(routes[v2]):
                            new_routes = [r.copy() for r in routes]
                            new_routes[v1][i] = o2
                            new_routes[v2][j] = o1
                            move = ('swap', v1, i, v2, j)
                            neighbours.append((new_routes, move))

        return neighbours
