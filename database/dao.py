from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

from model.stock import Stock

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PRICES_PATH = os.path.join(BASE_DIR, "all_stocks_5yr.csv")
DEFAULT_RATINGS_PATH = os.path.join(BASE_DIR, "corporateCreditRatingWithFinancialRatios.csv")

RATING_MAP: Dict[str, int] = {
    "AAA": 22, "AA+": 21, "AA": 20, "AA-": 19,
    "A+": 18, "A": 17, "A-": 16,
    "BBB+": 15, "BBB": 14, "BBB-": 13,
    "BB+": 12, "BB": 11, "BB-": 10,
    "B+": 9, "B": 8, "B-": 7,
    "CCC+": 6, "CCC": 5, "CCC-": 4,
    "CC": 3, "C": 2, "D": 1,
}

FINANCIAL_RATIO_COLS: List[str] = [
    "Current Ratio",
    "Long-term Debt / Capital",
    "Debt/Equity Ratio",
    "Gross Margin",
    "Operating Margin",
    "EBIT Margin",
    "EBITDA Margin",
    "Pre-Tax Profit Margin",
    "Net Profit Margin",
    "Asset Turnover",
    "ROE - Return On Equity",
    "Return On Tangible Equity",
    "ROA - Return On Assets",
    "ROI - Return On Investment",
    "Operating Cash Flow Per Share",
    "Free Cash Flow Per Share",
]


class DAO:
    """Data Access Object for S&P 500 prices/volumes and corporate credit ratings."""

    def __init__(
        self,
        prices_path: str = DEFAULT_PRICES_PATH,
        ratings_path: str = DEFAULT_RATINGS_PATH,
    ) -> None:
        self._prices_path = prices_path
        self._ratings_path = ratings_path
        self._prices_df: Optional[pd.DataFrame] = None
        self._volumes_df: Optional[pd.DataFrame] = None
        self._ratings_df: Optional[pd.DataFrame] = None

    def _load_market_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self._prices_df is not None and self._volumes_df is not None:
            return self._prices_df, self._volumes_df

        df = pd.read_csv(self._prices_path)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")

        prices = df.pivot(index="date", columns="Name", values="close").sort_index()
        volumes = df.pivot(index="date", columns="Name", values="volume").sort_index()

        self._prices_df = prices
        self._volumes_df = volumes
        return self._prices_df, self._volumes_df

    def _load_ratings(self) -> pd.DataFrame:
        if self._ratings_df is not None:
            return self._ratings_df

        df = pd.read_csv(self._ratings_path)
        df["rating_score"] = df["Rating"].map(RATING_MAP)
        df["Rating Date"] = pd.to_datetime(df["Rating Date"])
        self._ratings_df = df.sort_values("Rating Date").reset_index(drop=True)
        return self._ratings_df

    def get_prices_df(self) -> pd.DataFrame:
        """Return close prices DataFrame (date x ticker)."""
        prices, _ = self._load_market_data()
        return prices

    def get_volumes_df(self) -> pd.DataFrame:
        """Return trading volume DataFrame (date x ticker)."""
        _, volumes = self._load_market_data()
        return volumes

    def get_ratings_df(self) -> pd.DataFrame:
        """Return corporate credit ratings DataFrame with numeric rating_score."""
        return self._load_ratings()

    def build_stock_dict(
        self,
        as_of_date: Optional[pd.Timestamp] = None,
        attach_prices: bool = True,
    ) -> Dict[str, Stock]:
        """Build ticker -> Stock mapping using only ratings known on or before as_of_date."""
        prices, _ = self._load_market_data()
        ratings = self._load_ratings()

        if as_of_date is not None:
            cutoff = pd.Timestamp(as_of_date)
            ratings_filtered = ratings[ratings["Rating Date"] <= cutoff]
        else:
            ratings_filtered = ratings

        if not ratings_filtered.empty:
            last_ratings = (
                ratings_filtered.sort_values("Rating Date")
                .groupby("Ticker")
                .tail(1)
                .set_index("Ticker")
            )
        else:
            last_ratings = pd.DataFrame()

        stock_dict: Dict[str, Stock] = {}
        for ticker in sorted(prices.columns):
            if not last_ratings.empty and ticker in last_ratings.index:
                row = last_ratings.loc[ticker]
                rs = row["rating_score"]
                rating_score = float(rs) if pd.notna(rs) else None
                sec = row.get("Sector")
                sector = str(sec) if pd.notna(sec) else None
                rdate = row["Rating Date"]
                rating_date = pd.Timestamp(rdate) if pd.notna(rdate) else None
                ratios = {
                    col: float(row[col])
                    for col in FINANCIAL_RATIO_COLS
                    if col in row.index and pd.notna(row[col])
                }
            else:
                rating_score = None
                sector = None
                rating_date = None
                ratios = {}

            stock = Stock(
                ticker=ticker,
                sector=sector,
                rating_score=rating_score,
                rating_date=rating_date,
                financial_ratios=ratios,
            )
            if attach_prices:
                series = prices[ticker]
                if as_of_date is not None:
                    series = series.loc[:pd.Timestamp(as_of_date)]
                stock.set_prices(series)
            stock_dict[ticker] = stock

        return stock_dict

    def load_universe(
        self, as_of_date: Optional[pd.Timestamp] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Stock]]:
        """Load prices, ratings, and Stock dictionary."""
        prices, _ = self._load_market_data()
        ratings = self._load_ratings()
        stocks = self.build_stock_dict(as_of_date=as_of_date, attach_prices=True)
        return prices, ratings, stocks
