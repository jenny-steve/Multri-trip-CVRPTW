"""
Solution — ADS VRP Project
Evaluates route feasibility with HARD constraints (no soft penalties).
A solution is feasible if and only if ALL capacity and time window constraints are met.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from .data_loader import ProblemInstance, Order
from .config import DEPOT_OPEN, DEPOT_CLOSE


@dataclass
class RouteMetrics:
    distance_km:        float = 0.0
    duration_min:       int   = 0
    load_kg:            float = 0.0
    capacity_ok:        bool  = True
    time_windows_ok:    bool  = True
    feasible:           bool  = True


class Solution:
    """
    Represents a complete VRP solution.
    Feasibility is HARD — capacity and time windows must both be satisfied.
    """

    def __init__(self, routes: List[List[int]], problem: ProblemInstance):
        self.routes  = routes
        self.problem = problem
        self._metrics: Optional[List[RouteMetrics]] = None
        self._total_distance: Optional[float] = None
        self._feasible: Optional[bool] = None

    # ── Lazy evaluation ───────────────────────────────────────────────────────

    def _evaluate(self):
        if self._metrics is not None:
            return
        self._metrics = []
        total_dist = 0.0
        all_feasible = True

        for route in self.routes:
            m = self._evaluate_route(route)
            self._metrics.append(m)
            total_dist += m.distance_km
            if not m.feasible:
                all_feasible = False

        self._total_distance = total_dist
        self._feasible = all_feasible

    def _evaluate_route(self, route: List[int]) -> RouteMetrics:
        if not route:
            return RouteMetrics()

        total_dist   = 0.0
        total_load   = 0.0
        current_time = DEPOT_OPEN
        capacity_ok  = True
        tw_ok        = True
        prev_idx     = 0  # depot

        for order_idx in route:
            order = self.problem.get_order(order_idx)
            dist  = self.problem.get_distance(prev_idx, order_idx)
            ttime = self.problem.get_travel_time(prev_idx, order_idx)

            total_dist  += dist
            total_load  += order.weight_kg
            current_time += ttime

            # Wait if arriving early (waiting is allowed)
            if current_time < order.time_window_start:
                current_time = order.time_window_start

            # Hard time window check: arriving late = infeasible
            if current_time > order.time_window_end:
                tw_ok = False

            current_time += order.service_time
            prev_idx      = order_idx

        # Return to depot
        dist = self.problem.get_distance(prev_idx, 0)
        total_dist  += dist
        current_time += self.problem.get_travel_time(prev_idx, 0)

        # Hard capacity check
        if total_load > self.problem.vehicle_capacity:
            capacity_ok = False

        # Hard depot return check
        if current_time > DEPOT_CLOSE:
            tw_ok = False

        feasible = capacity_ok and tw_ok

        return RouteMetrics(
            distance_km=round(total_dist, 3),
            duration_min=current_time - DEPOT_OPEN,
            load_kg=round(total_load, 3),
            capacity_ok=capacity_ok,
            time_windows_ok=tw_ok,
            feasible=feasible,
        )

    # ── Public properties ─────────────────────────────────────────────────────

    @property
    def total_distance(self) -> float:
        self._evaluate()
        return self._total_distance

    @property
    def is_feasible(self) -> bool:
        self._evaluate()
        return self._feasible

    @property
    def route_metrics(self) -> List[RouteMetrics]:
        self._evaluate()
        return self._metrics

    @property
    def objective_value(self) -> float:
        """For optimisers: distance if feasible, huge penalty if not."""
        self._evaluate()
        if self._feasible:
            return self._total_distance
        return self._total_distance + 1e9

    def copy(self) -> Solution:
        return Solution([r.copy() for r in self.routes], self.problem)

    def summary(self) -> dict:
        self._evaluate()
        return {
            'total_distance_km': round(self._total_distance, 2),
            'feasible':          self._feasible,
            'num_routes':        len([r for r in self.routes if r]),
            'total_orders':      sum(len(r) for r in self.routes),
        }
