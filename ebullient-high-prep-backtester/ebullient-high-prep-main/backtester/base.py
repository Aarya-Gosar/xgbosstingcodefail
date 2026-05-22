from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import numpy as np
import polars as pl
import os
import shutil
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from copy import deepcopy
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
pio.renderers.default = 'browser'

# TODO! How to calculate metrics across days?
# TODO! Need to check 1 -> -1 not allowed, and 15 seconds min hold, and how returns are calculated.
# TODO! Do this for dollars - Have put 0 risk free rate for now.
# TODO! Penalty for not squaring off - Not applying penalty. Just warning.


class Strategy:
    day: int
    df: pl.DataFrame
    N: int
    signals: np.ndarray
    positions: np.ndarray
    returns: np.ndarray
    pnl: np.ndarray
    simple_ar: float
    max_dd: float
    sharpe: float
    cagr: float
    calmar: float
    trade_log_file: str
    metric_log_file: str
    series_log_file: str
    RISK_FREE_RATE = 0.0

    def __init__(self, data=None) -> None:
        self.data = data
        if data is None:
            self.N = 0
        else:
            self.N = len(data)

    @abstractmethod
    def calculateSignals(self) -> np.ndarray:
        """
        A few notes regarding signals:
        - Signals can only be 0,-1,+1
        - Signals[t] is executed at time stamp t itself. So the price used is Price[t]
        - Signals[t] is to be generated using data only upto time stamp t (no peeking ahead!)
        """
        raise NotImplementedError("Should implement calculatePositions method")

    def set_data(self, day, SIM_DIR, df: pl.DataFrame) -> None:
        self.day = day
        log_dir = os.path.join(SIM_DIR, f"day{day}")
        self.trade_log_file = os.path.join(log_dir, "trade_logs.csv")
        self.metric_log_file = os.path.join(log_dir, "metrics.txt")
        self.series_log_file = os.path.join(log_dir, "series_log.csv")

        os.makedirs(log_dir, exist_ok=True)

        with open(self.trade_log_file, "w", encoding="utf-8") as f:
            f.write("Action,Time,Price,Position\n")
        self.df = df
        self.N = len(df)

    def calculatePnL(self, transaction_cost_p=0.0002):
        """
        Compute cumulative PnL given arrays of positions and prices.
        The output has the same length as prices (starts at 0).

        Returns
        -------
        cumulative_pnl : np.ndarray
            Cumulative PnL at each timestep (same length as prices).
        """
        positions = self.positions
        prices = self.df["Price"]

        price_diff = np.diff(prices)
        self.returns = positions[:-1] * price_diff
        index_adjusted_returns = np.concatenate(([0], self.returns))

        # transaction cost
        t_cost = np.abs(self.signals) * transaction_cost_p * \
            prices * np.abs(np.diff(np.concatenate(([0], positions))))

        pnl = index_adjusted_returns - t_cost
        cumulative_pnl = np.cumsum(pnl)
        return cumulative_pnl

    def compute_drawdown(self, capital=105) -> np.ndarray:
        """
        Compute drawdown time series from cumulative PnL.

        Parameters
        ----------
        capital : float, optional
            Initial capital (default = 100,000).

        Returns
        -------
        drawdown : np.ndarray
            Drawdown at each timestep (same length as cumulative_pnl).
        """
        cumulative_pnl = (self.pnl)
        running_max = np.maximum.accumulate(cumulative_pnl)
        drawdown = ((running_max - cumulative_pnl) / capital)
        return drawdown

    def compute_sharpe(self, risk_free_rate=0.0):
        """
        Compute the Sharpe ratio from cumulative PnL.

        Parameters
        ----------
        risk_free_rate : float, optional
            Risk-free rate per period (default = 0.0).

        Returns
        -------
        sharpe_ratio : float
            Sharpe ratio (annualized if periods_per_year is given).
        """

        cumulative_pnl = (self.pnl)
        returns = np.diff(cumulative_pnl)
        excess_returns = returns - risk_free_rate
        mean_excess = np.mean(excess_returns)
        std_excess = np.std(excess_returns, ddof=1)  # sample std
        if std_excess == 0:
            return np.nan  # avoid division by zero
        sharpe = mean_excess / std_excess

        periods_per_year = 252*self.N
        if periods_per_year is not None:
            sharpe *= np.sqrt(periods_per_year)

        return float(sharpe)

    def compute_simple_annual_return(self, capital=105):
        """
        Compute simple annual return from cumulative PnL.

        Parameters
        ----------
        capital : float, optional
            Initial capital (default = 100,000).

        Returns
        -------
        annual_return : float
            Simple annual return.
        """
        cumulative_pnl = (self.pnl)
        total_return = cumulative_pnl[-1] / capital
        years = 1/252
        annual_return = total_return / years
        return annual_return

    def compute_cagr_fixed_capital(self, capital=105):
        """
        Compute CAGR when a fixed amount of capital is used for each position.

        Parameters
        ----------
        cumulative_pnl : array-like
            Cumulative PnL over time.
        capital : float, optional
            Fixed capital used for each trade (default = 100,000).

        Returns
        -------
        cagr : float
            Annualized growth rate of total equity (capital + cumulative PnL).
        """
        cumulative_pnl = (self.pnl)
        initial_equity = capital
        final_equity = capital + cumulative_pnl[-1]
        years = 1/252
        if initial_equity <= 0:
            return np.nan
        cagr = (final_equity / initial_equity) ** (1 / years) - 1
        return cagr

    def compute_calmar(self):
        """
        Compute the Calmar ratio from CAGR and maximum drawdown.

        Returns
        -------
        calmar_ratio : float
            Calmar ratio.
        """
        if self.max_dd == 0:
            return np.inf
        calmar = self.cagr / self.max_dd
        return calmar

    def log(self, message: str, log_file=None) -> None:
        """
        Log a message to the strategy's log file.

        Parameters
        ----------
        message : str
            The message to log.
        """
        if log_file is None:
            log_file = self.trade_log_file
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{message}\n")

    def log_series(self):
        """
        Log the cumulative PnL time series to a CSV file.
        """
        series_log_file = self.series_log_file
        pl.DataFrame({
            "PnL": self.pnl,
            "Price": self.df["Price"],
            "Position": self.positions,
        }).write_csv(series_log_file)

    def display_metrics(self):
        """
        Display performance metrics and plot cumulative PnL.
        """

        self.log(f"PnL:               {
                 self.pnl[-1]}", log_file=self.metric_log_file)
        self.log(f"Annualised Return: {
                 self.simple_ar:.4f}", log_file=self.metric_log_file)
        self.log(f"Maximum Drawdown:  {
                 self.max_dd:.4f}", log_file=self.metric_log_file)
        self.log(f"Sharpe Ratio:      {
                 self.sharpe:.4f}", log_file=self.metric_log_file)
        self.log(f"CAGR:              {
                 self.cagr:.4f}", log_file=self.metric_log_file)
        self.log(f"Calmar Ratio:      {
                 self.calmar:.4f}", log_file=self.metric_log_file)

    def executeStrategy(self, capital=105, transaction_cost_p=2e-4) -> None:
        signals = self.calculateSignals()

        # position calc + checks
        positions = np.zeros_like(signals)

        prices = self.df["Price"].to_numpy()

        curr_position, last_trade_i = 0, -15
        for i in range(len(signals)):
            match signals[i]:
                case 1:
                    match curr_position:
                        case 1:
                            self.log(f"WAR,{i},buy signal when already in 1")
                            signals[i] = 0
                            continue
                        case 0:
                            if (i - last_trade_i < 15):
                                self.log(f"WAR,{i},Min 15s gap between trades violated,{
                                         last_trade_i}")
                            last_trade_i = i
                            positions[i] = capital // (prices[i]
                                                       * (1 + transaction_cost_p))
                            self.log(f"BUY,{i},{prices[i]},{positions[i]}")
                            curr_position = 1
                        case -1:
                            if (i - last_trade_i < 15):
                                self.log(f"WAR,{i},Min 15s gap between trades violated,{
                                         last_trade_i}")
                            last_trade_i = i
                            positions[i] = 0
                            self.log(f"BUY,{i},{prices[i]},{positions[i]}")
                            curr_position = 0

                case -1:
                    match curr_position:
                        case 1:
                            if (i - last_trade_i < 15):
                                self.log(f"WAR,{i},Min 15s gap between trades violated,{
                                         last_trade_i}")
                            last_trade_i = i
                            positions[i] = 0
                            self.log(f"SELL,{i},{prices[i]},{positions[i]}")
                            curr_position = 0
                        case 0:
                            if (i - last_trade_i < 15):
                                self.log(f"WAR,{i},Min 15s gap between trades violated,{
                                         last_trade_i}")
                            last_trade_i = i
                            positions[i] = - (
                                capital // (prices[i] *
                                            (1 + transaction_cost_p)))
                            self.log(f"SELL,{i},{prices[i]},{positions[i]}")
                            curr_position = -1
                        case -1:
                            self.log(f"WAR,{i},sell signal when already in -1")
                            signals[i] = 0
                            continue

                case 0:
                    positions[i] = positions[max(i-1, 0)]

        if curr_position != 0:
            self.log(
                f"WAR,{len(self.df)-1},Position not squared off at end of day")
            positions[-1] = 0
        self.signals = signals
        self.positions = positions

        # Calc Pnl and other metrics
        self.pnl = self.calculatePnL()
        self.simple_ar = self.compute_simple_annual_return(capital=capital)
        drawdown = self.compute_drawdown(capital=capital)
        self.max_dd = np.max(drawdown)
        self.sharpe = self.compute_sharpe(self.RISK_FREE_RATE)
        self.cagr = self.compute_cagr_fixed_capital(capital=capital)
        self.calmar = self.compute_calmar()
        self.log_series()


def plot_all_strats(strats):
    """
    Plots all strategies with a 2-row layout per day:
    1. Cumulative PnL.
    2. Price with shaded long/short position blocks.

    This version is optimized to be much faster by vectorizing
    the position-block finding.
    """
    n = len(strats)
    if n == 0:
        print("No strategies to plot.")
        return

    total_rows = n * 2

    subplot_titles = []
    for i, strat in enumerate(strats):
        day_num = getattr(strat, 'day', i + 1)
        subplot_titles.append(f"<b>Day {day_num} - PnL</b>")
        subplot_titles.append(f"<b>Day {day_num} - Price & Positions</b>")

    fig = make_subplots(
        rows=total_rows, cols=1,
        shared_xaxes=False,
        vertical_spacing=0.05,  # Tighter spacing
        subplot_titles=subplot_titles
    )

    for i, strat in enumerate(strats):
        pnl = strat.pnl
        price = strat.df['Price']

        # Ensure positions is a numpy array for vectorized ops
        positions = np.array(strat.positions)

        # Calculate the two row indices for this strategy
        pnl_row = i * 2 + 1
        price_row = i * 2 + 2

        # === 1. PnL Plot (Top Row) ===
        fig.add_trace(go.Scatter(
            y=pnl,
            mode='lines',
            line=dict(color='black', width=1.5),
            name=f"Day {strat.day} PnL"
        ), row=pnl_row, col=1)

        # === 2. Price Plot (Bottom Row) ===
        fig.add_trace(go.Scatter(
            y=price,
            mode='lines',
            line=dict(color='blue', width=1.2),
            name=f"Day {strat.day} Price"
        ), row=price_row, col=1)

        # --- OPTIMIZED Rectangle Plotting ---
        states = np.sign(positions)
        n_points = len(states)

        change_indices = np.where(np.diff(states) != 0)[0] + 1
        block_indices = np.concatenate(([0], change_indices, [n_points]))

        # Now, loop over the BLOCKS, not every point
        for k in range(len(block_indices) - 1):
            start_idx = block_indices[k]
            end_idx = block_indices[k+1]

            current_state = states[start_idx]

            if current_state != 0:
                color = 'rgba(0, 200, 0, 0.15)' if current_state > 0 else 'rgba(200, 0, 0, 0.15)'
                fig.add_vrect(
                    x0=start_idx,
                    x1=end_idx,
                    fillcolor=color,
                    line_width=0,
                    layer='below',
                    row=price_row, col=1
                )

    fig.update_layout(
        title_text="Strategy PnL and Price Analysis",
        template="plotly_white",
        height=500 * total_rows,  # Modify this for more y axis height
        showlegend=False
    )

    for i in range(1, total_rows + 1):
        if i % 2 == 1:  # PnL row
            fig.update_yaxes(title_text="PnL", row=i, col=1)
            # Hide x-axis labels on PnL plots for a cleaner look
            fig.update_xaxes(showticklabels=False, row=i, col=1)
        else:  # Price row
            fig.update_yaxes(title_text="Price", row=i, col=1)
            fig.update_xaxes(title_text="Timestamp", row=i, col=1)

    fig.show()


class Backtester:
    strategy: Strategy
    days: list[int]
    DATA_DIR_BASE: str
    SIM_DIR: str
    isParallel: bool

    def __init__(self, strategy: Strategy, DATA_DIR_BASE: str, SIM_DIR: str, days: list[int], isParallel: bool) -> None:
        self.strategy = strategy
        self.days = days
        self.DATA_DIR_BASE = DATA_DIR_BASE
        self.SIM_DIR = SIM_DIR
        self.isParallel = isParallel

    def run_future_peeking_check(self, day: int, exchange="EBY") -> bool:
        """
        Returns true if no future peeking is detected, else false.
        """
        df_full = pl.read_csv(os.path.join(
            self.DATA_DIR_BASE, f"{exchange}/day{day}.csv"))
        df_half = pl.DataFrame(df_full[:len(df_full) // 2])
        strat_full = deepcopy(self.strategy)
        strat_half = deepcopy(self.strategy)
        strat_full.set_data(day, self.SIM_DIR, df_full)
        strat_half.set_data(day, self.SIM_DIR, df_half)
        strat_full.executeStrategy()
        strat_half.executeStrategy()
        if np.array_equal(strat_full.signals[:len(df_half)], strat_half.signals):
            return False
        else:
            return True

    def backtest_one_day(self, day: int, exchange="EBY"):
        df = pl.read_csv(os.path.join(
            self.DATA_DIR_BASE, f"{exchange}/day{day}.csv"))
        strat = deepcopy(self.strategy)
        strat.set_data(day, self.SIM_DIR, df)
        strat.executeStrategy()
        return strat

    def run_backtest(self):
        print("Future Peeking: ", self.run_future_peeking_check(self.days[0]))
        print("Starting backtest for all days...")
        os.makedirs(self.SIM_DIR, exist_ok=True)
        strats = []

        if self.isParallel:
            with ProcessPoolExecutor() as executor:
                futures = {executor.submit(
                    self.backtest_one_day, day): day for day in self.days}
                for future in futures:
                    strat = future.result()
                    strats.append(strat)
                    strat.display_metrics()
        else:
            for day in self.days:
                strat = self.backtest_one_day(day)
                strats.append(strat)
                strat.display_metrics()

        print("Completed backtest for all days")
        print("-----------------------------")
        pnls = [strat.pnl[-1] for strat in strats]
        total_pnl = np.sum(pnls)
        drawdowns = [strat.max_dd for strat in strats]
        total_max_dd = np.max(drawdowns)
        annual_returns = [strat.simple_ar for strat in strats]
        total_annual_return = np.mean(annual_returns)

        print("Backtest Summary across all days:")
        print(f"    Total PnL:         {total_pnl:.4f}")
        print(f"    Annualised Return: {total_annual_return:.4f}")
        print(f"    Maximum Drawdown:  {total_max_dd:.4f}")

        def chunk_list(lst, size=10):
            return [lst[i:i + size] for i in range(0, len(lst), size)]

        for group in chunk_list(strats):
            plot_all_strats(group)
