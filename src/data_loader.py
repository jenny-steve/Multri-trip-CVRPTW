"""
Data Loader — ADS VRP Project
STEPHEN Jennifer | CESI École d'Ingénieurs

Confirmed column formats from actual processed files:
  São Paulo files : Date, Order_ID, Latitude, Longitude, Weight_kg, TimeWindow
  Solomon files   : Date, Order_ID, Latitude, Longitude, Weight_kg, TimeWindow, TW_Start, TW_End

Time windows (from config.py):
  morning   → 08:00 – 14:00
  afternoon → 12:00 – 18:00
  anytime   → 08:00 – 18:00
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
from math import radians, sin, cos, sqrt, atan2

from .config import (
    DEPOT_LAT, DEPOT_LON, DEPOT_OPEN, DEPOT_CLOSE,
    TIME_WINDOWS, SERVICE_TIME_MIN, AVERAGE_SPEED_KMH,
    NUM_VEHICLES, VEHICLE_CAPACITY
)


# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class Order:
    order_id:          str
    latitude:          float
    longitude:         float
    weight_kg:         float
    time_window_start: int    # minutes from midnight
    time_window_end:   int    # minutes from midnight
    time_window_type:  str
    service_time:      int = SERVICE_TIME_MIN

    def __hash__(self):  return hash(self.order_id)
    def __eq__(self, o): return self.order_id == o.order_id


@dataclass
class Depot:
    latitude:   float = DEPOT_LAT
    longitude:  float = DEPOT_LON
    open_time:  int   = DEPOT_OPEN
    close_time: int   = DEPOT_CLOSE


# ── Distance / Time helpers ───────────────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    a = sin((lat2-lat1)/2)**2 + cos(lat1)*cos(lat2)*sin((lon2-lon1)/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))


def travel_time(dist_km: float) -> int:
    return int(np.ceil((dist_km / AVERAGE_SPEED_KMH) * 60))


def parse_time_window(tw: str) -> Tuple[int, int]:
    key = str(tw).lower().strip()
    return TIME_WINDOWS.get(key, TIME_WINDOWS['anytime'])


# ── Problem Instance ──────────────────────────────────────────────────────────

class ProblemInstance:
    def __init__(self, orders: List[Order], depot: Depot,
                 num_vehicles: int, vehicle_capacity: float):
        self.orders           = orders
        self.depot            = depot
        self.num_vehicles     = num_vehicles
        self.vehicle_capacity = vehicle_capacity

        locs = [(depot.latitude, depot.longitude)] + \
               [(o.latitude, o.longitude) for o in orders]
        n = len(locs)

        self.distance_matrix    = np.zeros((n, n))
        self.travel_time_matrix = np.zeros((n, n), dtype=int)

        for i in range(n):
            for j in range(i+1, n):
                d = haversine(*locs[i], *locs[j])
                self.distance_matrix[i][j] = self.distance_matrix[j][i] = d
                t = travel_time(d)
                self.travel_time_matrix[i][j] = self.travel_time_matrix[j][i] = t

        self._idx_to_order = {i+1: o for i, o in enumerate(orders)}

    @property
    def num_orders(self): return len(self.orders)

    def get_order(self, idx: int) -> Order:
        return self._idx_to_order[idx]

    def get_distance(self, i: int, j: int) -> float:
        return self.distance_matrix[i][j]

    def get_travel_time(self, i: int, j: int) -> int:
        return int(self.travel_time_matrix[i][j])


# ── Data Loader ───────────────────────────────────────────────────────────────

class DataLoader:
    def __init__(self, depot: Optional[Depot] = None):
        self.depot = depot or Depot()

    def load_sao_paulo(self, filepath: str,
                       date: Optional[str] = None,
                       max_orders: int = 60) -> List[Order]:
        """
        Load São Paulo delivery data.
        Columns: Date, Order_ID, Latitude, Longitude, Weight_kg, TimeWindow
        TimeWindow values: 'morning', 'afternoon', 'anytime' — resolved via config.py
        """
        df = pd.read_excel(filepath)
        if date and 'Date' in df.columns:
            df = df[df['Date'].astype(str).str.startswith(date)]
        df = df.head(max_orders).reset_index(drop=True)
        return self._build_orders(df)

    def get_dates(self, filepath: str) -> List[str]:
        df = pd.read_excel(filepath)
        if 'Date' not in df.columns:
            return ['all']
        return sorted(df['Date'].astype(str).str[:10].unique().tolist())

    def load_solomon(self, filepath: str, max_orders: int = 60) -> List[Order]:
        """
        Load preprocessed Solomon benchmark data.
        Columns: Date, Order_ID, Latitude, Longitude, Weight_kg, TimeWindow, TW_Start, TW_End
        Uses TW_Start and TW_End directly (already numeric, minutes from midnight).
        Does NOT use XCOORD/YCOORD or any raw Solomon column names.
        """
        df = pd.read_excel(filepath)
        df = df.head(max_orders).reset_index(drop=True)

        orders = []
        for _, row in df.iterrows():
            tw_start = int(row['TW_Start']) if pd.notna(row.get('TW_Start')) else DEPOT_OPEN
            tw_end   = int(row['TW_End'])   if pd.notna(row.get('TW_End'))   else DEPOT_CLOSE
            orders.append(Order(
                order_id=str(row.get('Order_ID', _)),
                latitude=float(row['Latitude']),
                longitude=float(row['Longitude']),
                weight_kg=float(row['Weight_kg']),
                time_window_start=tw_start,
                time_window_end=tw_end,
                time_window_type=str(row.get('TimeWindow', 'anytime')),
                service_time=SERVICE_TIME_MIN,
            ))
        return orders

    def build_problem(self, orders: List[Order],
                      num_vehicles: int = NUM_VEHICLES,
                      vehicle_capacity: float = VEHICLE_CAPACITY) -> ProblemInstance:
        return ProblemInstance(orders, self.depot, num_vehicles, vehicle_capacity)

    def _build_orders(self, df: pd.DataFrame) -> List[Order]:
        orders = []
        for _, row in df.iterrows():
            tw_label = str(row.get('TimeWindow', 'anytime'))
            tw_start, tw_end = parse_time_window(tw_label)
            orders.append(Order(
                order_id=str(row.get('Order_ID', _)),
                latitude=float(row['Latitude']),
                longitude=float(row['Longitude']),
                weight_kg=float(row['Weight_kg']),
                time_window_start=tw_start,
                time_window_end=tw_end,
                time_window_type=tw_label,
                service_time=SERVICE_TIME_MIN,
            ))
        return orders
