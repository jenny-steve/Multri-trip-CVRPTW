"""
Solomon I1 Insertion Heuristic — Standalone
Construction heuristic that GUARANTEES feasibility by checking time windows
and capacity before every insertion. No improvement phase.

Reference: Solomon (1987) — the original CVRPTW benchmark paper.
This serves as the construction heuristic baseline in our comparison.
"""

import numpy as np
from typing import List, Set, Optional, Tuple

from ..data_loader import ProblemInstance, Order
from ..solution import Solution
from ..config import DEPOT_OPEN, DEPOT_CLOSE


class SolomonI1:
    """
    Solomon's I1 Sequential Insertion Heuristic for CVRPTW.

    How it works:
    1. Start a new route with the unrouted customer furthest from depot
       that has the most urgent time window
    2. Repeatedly find the best feasible insertion position for remaining customers
    3. When no feasible insertion exists in the current route, open a new route
    4. Repeat until all customers are routed or no feasible solution exists

    Guarantees: 100% capacity + time window compliance.
    No improvement phase — pure construction.
    """

    name = "Solomon I1"

    def __init__(self, alpha1: float = 1.0, lambda_param: float = 1.0):
        self.alpha1 = alpha1          # weight on distance in cost function
        self.lambda_param = lambda_param  # weight on urgency for seed selection

    def solve(self, problem: ProblemInstance) -> Solution:
        unrouted: Set[int] = set(range(1, problem.num_orders + 1))
        routes: List[List[int]] = []

        while unrouted and len(routes) < problem.num_vehicles:
            route: List[int] = []
            load = 0.0

            # Select seed: furthest from depot with tightest time window
            seed = self._select_seed(problem, unrouted)
            if seed is None:
                break

            order = problem.get_order(seed)
            if load + order.weight_kg <= problem.vehicle_capacity:
                if self._check_feasible_append(problem, route, seed, load):
                    route.append(seed)
                    load += order.weight_kg
                    unrouted.remove(seed)

            # Greedily insert best feasible customer
            while True:
                best_c, best_pos, best_cost = None, None, float('inf')

                for c in list(unrouted):
                    order_c = problem.get_order(c)
                    if load + order_c.weight_kg > problem.vehicle_capacity:
                        continue
                    for pos in range(len(route) + 1):
                        if self._is_feasible_insertion(problem, route, pos, c, load):
                            cost = self._insertion_cost(problem, route, pos, c)
                            if cost < best_cost:
                                best_cost = cost
                                best_c    = c
                                best_pos  = pos

                if best_c is None:
                    break

                order_c = problem.get_order(best_c)
                route.insert(best_pos, best_c)
                load += order_c.weight_kg
                unrouted.remove(best_c)

            routes.append(route)

        # Pad with empty routes to match num_vehicles
        while len(routes) < problem.num_vehicles:
            routes.append([])

        return Solution(routes=routes, problem=problem)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _select_seed(self, problem: ProblemInstance, unrouted: Set[int]) -> Optional[int]:
        """Furthest from depot with most urgent time window end."""
        best, best_score = None, -float('inf')
        for c in unrouted:
            order = problem.get_order(c)
            dist  = problem.get_distance(0, c)
            urgency = -order.time_window_end  # tighter = higher score
            score = self.lambda_param * dist + urgency
            if score > best_score:
                best_score = score
                best = c
        return best

    def _is_feasible_insertion(self, problem: ProblemInstance,
                                route: List[int], pos: int,
                                customer: int, current_load: float) -> bool:
        """Check if inserting customer at pos is capacity + time-window feasible."""
        order = problem.get_order(customer)

        # Capacity
        if current_load + order.weight_kg > problem.vehicle_capacity:
            return False

        # Simulate time along modified route
        test_route = route[:pos] + [customer] + route[pos:]
        return self._check_route_feasibility(problem, test_route)

    def _check_feasible_append(self, problem: ProblemInstance,
                                route: List[int], customer: int, load: float) -> bool:
        return self._is_feasible_insertion(problem, route, len(route), customer, load)

    def _check_route_feasibility(self, problem: ProblemInstance, route: List[int]) -> bool:
        current_time = DEPOT_OPEN
        prev = 0
        for idx in route:
            order = problem.get_order(idx)
            current_time += problem.get_travel_time(prev, idx)
            if current_time < order.time_window_start:
                current_time = order.time_window_start  # wait
            if current_time > order.time_window_end:
                return False
            current_time += order.service_time
            prev = idx
        # Check depot return
        current_time += problem.get_travel_time(prev, 0)
        return current_time <= DEPOT_CLOSE

    def _insertion_cost(self, problem: ProblemInstance,
                         route: List[int], pos: int, customer: int) -> float:
        """Cost increase from inserting customer at pos."""
        prev_idx = 0 if pos == 0 else route[pos - 1]
        next_idx = 0 if pos == len(route) else route[pos]
        d_before = problem.get_distance(prev_idx, customer)
        d_after  = problem.get_distance(customer, next_idx)
        d_direct = problem.get_distance(prev_idx, next_idx)
        return self.alpha1 * (d_before + d_after - d_direct)
