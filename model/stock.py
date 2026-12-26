from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class Stock:
    """Represents a financial asset with price/return history and credit metadata."""

    ticker: str
    sector: Optional[str] = None
    rating_score: Optional[float] = None
    rating_date: Optional[pd.Timestamp] = None
    financial_ratios: Dict[str, float] = field(default_factory=dict)
    prices: Optional[pd.Series] = None
    returns: Optional[pd.Series] = None

    def set_prices(self, prices: pd.Series) -> None:
        """Assign close price series and compute daily log-returns."""
        ordered = prices.sort_index().astype(float)
        self.prices = ordered
        self.returns = np.log(ordered / ordered.shift(1))
