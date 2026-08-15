from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GroupStats:
    means: dict[str, float] = field(default_factory=dict)
    medians: dict[str, float] = field(default_factory=dict)
    global_mean: float = 0.0
    global_median: float = 0.0


@dataclass
class V13FitState:
    contract_stats: GroupStats = field(default_factory=GroupStats)
    internet_stats: GroupStats = field(default_factory=GroupStats)
    tenure_stage_stats: GroupStats = field(default_factory=GroupStats)
    peer_group_stats: GroupStats = field(default_factory=GroupStats)
    high_charge_threshold: float = 0.0
    high_price_threshold: float = 0.0
    low_addon_ratio_threshold: float = 0.0
    revenue_risk_threshold: float = 0.0
    billing_gap_low_threshold: float = 0.0
    billing_gap_high_threshold: float = 0.0
    sorted_train_monthly_charges: np.ndarray = field(default_factory=lambda: np.array([]))
