"""
Standardized data loading, cleaning, and panel construction for the commodity IPCA project.

Usage:
    from data_utils import DataManager
    dm = DataManager()
    monthly_panel = dm.get_monthly_returns()          # monthly excess return panel
    daily_returns = dm.get_daily_returns()             # daily return series
    nearby = dm.get_nearby_prices(n=0)                 # first nearby continuous contract
    train, test = dm.train_test_split(test_start='2020-01')
"""

import os
import warnings
import numpy as np
import pandas as pd
from functools import lru_cache

import config

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


class DataManager:
    """Central data manager — loads raw TSV files once, provides cleaned views."""

    def __init__(self):
        self._daily_quotes = None
        self._contract_info = None
        self._code_mapping = None
        self._risk_free = None

    # ──────────────────── Raw data loaders ────────────────────

    def _load_daily_quotes(self) -> pd.DataFrame:
        """Load daily quotes, parse dates, basic cleaning."""
        if self._daily_quotes is not None:
            return self._daily_quotes

        df = pd.read_csv(
            config.DAILY_QUOTES_FILE, sep="\t",
            dtype={"TRADE_DATE": str, "SYMBOL": str, "CONTRACT": str,
                   "FSTYPE": int, "MAPPING_CONTRACT": str},
        )
        df["date"] = pd.to_datetime(df["TRADE_DATE"], format="%Y%m%d")
        df = df.dropna(subset=["SYMBOL", "SETTLE"])
        df = df.sort_values(["SYMBOL", "CONTRACT", "date"]).reset_index(drop=True)
        self._daily_quotes = df
        return df

    def load_contract_info(self) -> pd.DataFrame:
        if self._contract_info is not None:
            return self._contract_info
        df = pd.read_csv(config.CONTRACT_INFO_FILE, sep="\t", dtype=str)
        self._contract_info = df
        return df

    def load_code_mapping(self) -> pd.DataFrame:
        if self._code_mapping is not None:
            return self._code_mapping
        df = pd.read_csv(config.CODE_MAPPING_FILE, sep="\t", dtype=str)
        self._code_mapping = df
        return df

    def _load_risk_free(self) -> pd.DataFrame:
        """Load risk-free rate (1-year treasury yield), convert to daily rate."""
        if self._risk_free is not None:
            return self._risk_free
        df = pd.read_csv(config.RISK_FREE_RATE_FILE, sep="\t", dtype={"TRADE_DATE": str})
        # Use 1-year treasury yield
        df = df[df["RNAME"] == "1年期国债"].copy()
        df["date"] = pd.to_datetime(df["TRADE_DATE"], format="%Y%m%d")
        df["rf_annual"] = df["RT"] / 100.0  # convert from percentage
        df["rf_daily"] = (1 + df["rf_annual"]) ** (1 / 252) - 1
        df["rf_monthly"] = (1 + df["rf_annual"]) ** (1 / 12) - 1
        df = df[["date", "rf_annual", "rf_daily", "rf_monthly"]].sort_values("date")
        self._risk_free = df
        return df

    # ──────────────────── Continuous contract views ────────────────────

    def get_continuous_quotes(self, nearby: int = 0) -> pd.DataFrame:
        """
        Get daily quotes for the n-th nearby continuous contract.
        nearby=0 → first nearby (XX00), nearby=1 → second nearby (XX01), etc.
        Returns: DataFrame with columns [date, symbol, settle, volume, open_interest, ...]
        """
        df = self._load_daily_quotes()
        cont = df[df["FSTYPE"] == config.FSTYPE_CONTINUOUS].copy()

        # Extract nearby index from CONTRACT: e.g., "RU00.SHF" → 0
        cont["nearby_idx"] = cont["CONTRACT"].str.extract(
            r"[A-Za-z_\-]+(\d{2})\.", expand=False
        ).astype(float)
        cont = cont[cont["nearby_idx"] == nearby].copy()

        result = cont[["date", "SYMBOL", "OPEN", "HIGH", "LOW", "CLOSE",
                        "SETTLE", "VOLUME", "OPEN_INTEREST", "PRESETTLE"]].copy()
        result.columns = ["date", "symbol", "open", "high", "low", "close",
                          "settle", "volume", "open_interest", "presettle"]
        result = result.sort_values(["symbol", "date"]).reset_index(drop=True)
        return result

    def get_main_contract_quotes(self) -> pd.DataFrame:
        """Get daily quotes for main (dominant) contracts."""
        df = self._load_daily_quotes()
        main = df[df["FSTYPE"] == config.FSTYPE_MAIN].copy()
        result = main[["date", "SYMBOL", "OPEN", "HIGH", "LOW", "CLOSE",
                        "SETTLE", "VOLUME", "OPEN_INTEREST", "PRESETTLE"]].copy()
        result.columns = ["date", "symbol", "open", "high", "low", "close",
                          "settle", "volume", "open_interest", "presettle"]
        result = result.sort_values(["symbol", "date"]).reset_index(drop=True)
        return result

    # ──────────────────── Daily returns ────────────────────

    def get_daily_returns(self, use_settle: bool = True) -> pd.DataFrame:
        """
        Compute daily returns from first-nearby continuous contract settle prices.
        Returns: DataFrame [date, symbol, ret, excess_ret]
        """
        nearby0 = self.get_continuous_quotes(nearby=0)
        price_col = "settle" if use_settle else "close"
        nearby0 = nearby0.dropna(subset=[price_col])

        # Compute returns per symbol
        nearby0 = nearby0.sort_values(["symbol", "date"])
        nearby0["ret"] = nearby0.groupby("symbol")[price_col].pct_change()

        # Drop first day per symbol (NaN return) and extreme values
        nearby0 = nearby0.dropna(subset=["ret"])
        nearby0 = nearby0[nearby0["ret"].abs() < 0.2]  # drop > 20% daily moves (likely errors)

        # Merge risk-free rate
        rf = self._load_risk_free()[["date", "rf_daily"]]
        result = nearby0.merge(rf, on="date", how="left")
        # For dates before rf data starts, use 0
        result["rf_daily"] = result["rf_daily"].fillna(0)
        result["excess_ret"] = result["ret"] - result["rf_daily"]

        return result[["date", "symbol", "ret", "excess_ret", "volume",
                        "open_interest", "settle"]].reset_index(drop=True)

    # ──────────────────── Monthly returns ────────────────────

    def get_monthly_returns(self) -> pd.DataFrame:
        """
        Aggregate daily returns to monthly frequency.
        Returns: DataFrame [year_month, symbol, ret, excess_ret, n_days]
        """
        daily = self.get_daily_returns()
        daily["year_month"] = daily["date"].dt.to_period("M")

        monthly = daily.groupby(["year_month", "symbol"]).agg(
            ret=("ret", lambda x: (1 + x).prod() - 1),
            excess_ret=("excess_ret", lambda x: (1 + x).prod() - 1),
            n_days=("ret", "count"),
            volume_avg=("volume", "mean"),
            oi_avg=("open_interest", "mean"),
            last_settle=("settle", "last"),
        ).reset_index()

        # Require at least 10 trading days in a month
        monthly = monthly[monthly["n_days"] >= 10]

        return monthly

    # ──────────────────── Panel construction ────────────────────

    def get_monthly_panel(self, chars: list[str] | None = None,
                          lag_chars: bool = True) -> pd.DataFrame:
        """
        Build the full monthly panel: returns + characteristics.
        Loads pre-computed factor files from output/factors/.

        Args:
            chars: list of characteristic names to include, or None for all available
            lag_chars: if True (default), lag all characteristics by 1 month so that
                z_{i,t-1} predicts r_{i,t} — the correct IPCA convention.
                Set to False only for diagnostic purposes.
        Returns:
            DataFrame [year_month, symbol, excess_ret, char1, char2, ...]
        """
        monthly = self.get_monthly_returns()

        # Load factor files
        factor_dir = config.FACTOR_OUTPUT_DIR
        if chars is None:
            chars = config.ALL_CHARS

        for char_name in chars:
            fpath = os.path.join(factor_dir, f"{char_name}.parquet")
            if os.path.exists(fpath):
                fdf = pd.read_parquet(fpath)
                # Expect columns: year_month, symbol, <char_name>
                if "year_month" in fdf.columns:
                    fdf["year_month"] = fdf["year_month"].astype(str)
                    monthly["year_month"] = monthly["year_month"].astype(str)
                    monthly = monthly.merge(fdf, on=["year_month", "symbol"], how="left")

        if lag_chars:
            # Lag all characteristics by 1 month within each symbol:
            # z_{i,t-1} (known at start of month t) predicts r_{i,t}
            char_cols = [c for c in monthly.columns
                         if c not in ("year_month", "symbol", "excess_ret",
                                      "ret", "n_days", "first_settle", "last_settle")]
            monthly = monthly.sort_values(["symbol", "year_month"])
            monthly[char_cols] = monthly.groupby("symbol")[char_cols].shift(1)

        return monthly

    def get_daily_panel(self, chars: list[str] | None = None,
                        char_freq: str = "monthly") -> pd.DataFrame:
        """
        Build a daily panel: daily excess returns + characteristics.

        Args:
            chars: list of characteristic names, or None for BASELINE_CHARS
            char_freq: 'monthly' — forward-fill monthly chars (legacy);
                       'daily'   — load daily-frequency chars from output/factors/daily/

        Returns:
            DataFrame [date, year_month, symbol, excess_ret, char1, char2, ...]
        """
        if chars is None:
            chars = config.BASELINE_CHARS

        if char_freq == "daily":
            return self._build_daily_panel_daily_chars(chars)
        return self._build_daily_panel_monthly_chars(chars)

    def _build_daily_panel_monthly_chars(self, chars: list[str]) -> pd.DataFrame:
        """Daily panel with monthly chars forward-filled (legacy approach)."""
        daily = self.get_daily_returns()[["date", "symbol", "excess_ret"]].copy()
        daily["year_month"] = daily["date"].dt.to_period("M").astype(str)

        monthly_panel = self.get_monthly_panel(chars=chars, lag_chars=True)
        char_cols = [c for c in chars if c in monthly_panel.columns]
        monthly_panel = self.preprocess_characteristics(monthly_panel, char_cols)

        monthly_chars = monthly_panel[["year_month", "symbol"] + char_cols].copy()
        panel = daily.merge(monthly_chars, on=["year_month", "symbol"], how="inner")
        panel = panel.dropna(subset=["excess_ret"] + char_cols).reset_index(drop=True)
        panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
        return panel

    def _build_daily_panel_daily_chars(self, chars: list[str]) -> pd.DataFrame:
        """Daily panel with true daily-frequency characteristics."""
        daily = self.get_daily_returns()[["date", "symbol", "excess_ret"]].copy()
        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

        # Load daily factor parquets
        daily_factor_dir = config.DAILY_FACTOR_OUTPUT_DIR
        char_cols = []
        for char_name in chars:
            fpath = os.path.join(daily_factor_dir, f"{char_name}.parquet")
            if os.path.exists(fpath):
                fdf = pd.read_parquet(fpath)
                fdf["date"] = pd.to_datetime(fdf["date"])
                daily = daily.merge(fdf, on=["date", "symbol"], how="left")
                char_cols.append(char_name)

        # Lag all characteristics by 1 trading day: z_{i,d-1} predicts r_{i,d}
        daily = daily.sort_values(["symbol", "date"])
        daily[char_cols] = daily.groupby("symbol")[char_cols].shift(1)

        # Preprocess per day (winsorize + cross-sectional rank)
        daily = self.preprocess_characteristics(daily, char_cols, time_col="date")

        # Drop NaN and finalize
        daily = daily.dropna(subset=["excess_ret"] + char_cols).reset_index(drop=True)
        daily["year_month"] = daily["date"].dt.to_period("M").astype(str)
        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        return daily

    # ──────────────────── Preprocessing ────────────────────

    @staticmethod
    def winsorize(series: pd.Series, pct: float = 0.01) -> pd.Series:
        """Winsorize a series at pct and 1-pct quantiles."""
        lower = series.quantile(pct)
        upper = series.quantile(1 - pct)
        return series.clip(lower, upper)

    @staticmethod
    def cross_sectional_rank(df: pd.DataFrame, char_cols: list[str],
                             time_col: str = "year_month") -> pd.DataFrame:
        """
        Cross-sectional rank normalization per time period (as in the paper).
        Transforms each characteristic to a [0, 1] rank within each period.
        """
        result = df.copy()
        for col in char_cols:
            if col in result.columns:
                result[col] = result.groupby(time_col)[col].transform(
                    lambda x: x.rank(pct=True) if x.notna().sum() > 2 else x
                )
        return result

    @staticmethod
    def preprocess_characteristics(df: pd.DataFrame, char_cols: list[str],
                                    winsorize_pct: float = 0.01,
                                    time_col: str = "year_month") -> pd.DataFrame:
        """
        Full characteristic preprocessing pipeline (paper Section 5.3):
        1. Winsorize within each time period
        2. Cross-sectional rank normalization
        """
        result = df.copy()
        for col in char_cols:
            if col in result.columns:
                result[col] = result.groupby(time_col)[col].transform(
                    lambda x: DataManager.winsorize(x, winsorize_pct)
                )
        result = DataManager.cross_sectional_rank(result, char_cols, time_col=time_col)
        return result

    # ──────────────────── Train / Test split ────────────────────

    def train_test_split(self, test_start: str = "2020-01",
                         chars: list[str] | None = None):
        """
        Split the monthly panel into train and test sets.
        Returns: (train_df, test_df)
        """
        panel = self.get_monthly_panel(chars=chars)
        panel["ym_str"] = panel["year_month"].astype(str)
        train = panel[panel["ym_str"] < test_start].drop(columns=["ym_str"])
        test = panel[panel["ym_str"] >= test_start].drop(columns=["ym_str"])
        return train, test


# ──────────────────── Convenience functions ────────────────────

def load_data_manager() -> DataManager:
    """Create and return a DataManager instance."""
    return DataManager()


if __name__ == "__main__":
    print("Loading data...")
    dm = DataManager()

    print("\n=== Daily Returns Sample ===")
    daily = dm.get_daily_returns()
    print(f"Shape: {daily.shape}")
    print(f"Symbols: {daily['symbol'].nunique()}")
    print(f"Date range: {daily['date'].min()} to {daily['date'].max()}")
    print(daily.head())

    print("\n=== Monthly Returns Sample ===")
    monthly = dm.get_monthly_returns()
    print(f"Shape: {monthly.shape}")
    print(f"Symbols: {monthly['symbol'].nunique()}")
    print(f"Month range: {monthly['year_month'].min()} to {monthly['year_month'].max()}")
    print(monthly.head())
