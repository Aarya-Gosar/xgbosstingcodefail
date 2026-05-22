import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
from typing import Dict, Any, List,Optional, Tuple
import seaborn as sns


def run_backtest(df: pd.DataFrame, price_column: str, signal_column: str, transaction_cost: float = 0):
	"""
	Simulates trading based on a signal column and calculates performance metrics.

	Args:
		df: DataFrame containing the price and signal columns.
		price_column: Name of the column representing the asset price.
		signal_column: Name of the column representing the trading signal (1, 0, -1).
		transaction_cost: Percentage cost (e.g., 0.01% = 0.0001) applied per trade.
	"""
	if price_column not in df.columns or signal_column not in df.columns:
		print(f"Error: Missing columns. Requires '{price_column}' and '{signal_column}'.")
		return

	df = df.copy()

	# Calculate Asset Returns (Percentage Change)
	df['Asset_Returns'] = df[price_column].pct_change()
	
	# Shift signal by one period to simulate trading on the NEXT bar after the signal is generated
	df['Strategy_Position'] = df[signal_column].shift(1).fillna(0)
	
	# Calculate costs only when a position change happens
	df['Position_Change'] = df['Strategy_Position'].diff().abs()
	df['Costs'] = df['Position_Change'] * transaction_cost

	# Strategy Returns = Position * Asset_Returns - Costs
	df['Strategy_Returns'] = df['Strategy_Position'] * df['Asset_Returns'] - df['Costs']

	# --- Performance Metrics ---
	
	# Calculate Cumulative Returns
	df['Strategy_Cumulative'] = (1 + df['Strategy_Returns']).cumprod()
	df['Buy_Hold_Cumulative'] = (1 + df['Asset_Returns']).cumprod()

	# Calculate Total Return (excluding NaNs from lookback/shift)
	strategy_total_return = df['Strategy_Cumulative'].iloc[-1] - 1
	buy_hold_total_return = df['Buy_Hold_Cumulative'].iloc[-1] - 1
	
	# Annualized Volatility (assuming high frequency data; scale by sqrt(periods per year))
	# Using 252 trading days * 6.5 hours/day * 60 minutes/hour * 60 seconds/minute for second-by-second data.
	PERIODS_PER_YEAR = 252 * 6.5 * 60 * 60
	
	strategy_annualized_vol = df['Strategy_Returns'].std() * np.sqrt(PERIODS_PER_YEAR)
	
	# Sharpe Ratio: (Return - Risk-Free Rate) / Volatility. (Risk-Free Rate assumed 0)
	# Annualized Return approximation: (1 + total_return) ** (PERIODS_PER_YEAR / len(df)) - 1
	annualized_return = (df['Strategy_Cumulative'].iloc[-1]) ** (PERIODS_PER_YEAR / len(df)) - 1
	sharpe_ratio = annualized_return / strategy_annualized_vol if strategy_annualized_vol else 0
	# Drawdown calculation
	df['Peak'] = df['Strategy_Cumulative'].cummax()
	df['Drawdown'] = (df['Strategy_Cumulative'] - df['Peak']) / df['Peak']
	max_drawdown = df['Drawdown'].min()

	print("\n--- Backtest Summary ---")
	print(f"Total Trading Periods: {len(df.dropna(subset=['Strategy_Position']))}")
	print(f"Strategy Total Return: {strategy_total_return:.2%}")
	print(f"Buy & Hold Total Return: {buy_hold_total_return:.2%}")
	print(f"Annualized Return: {annualized_return:.2%}")
	print(f"Sharpe Ratio (Annualized): {sharpe_ratio:.2f}")
	print(f"Max Drawdown: {max_drawdown:.2%}")
	print(f"Total Transactions (changes in position): {df['Position_Change'].sum():.0f}")


	# --- Plotting ---
	plt.figure(figsize=(12, 6))
	
	# Drop leading NaNs for cleaner plot comparison
	plot_df = df.dropna(subset=['Strategy_Cumulative', 'Buy_Hold_Cumulative'])
	
	plt.plot(plot_df['Buy_Hold_Cumulative'], label='Buy & Hold', color='gray', alpha=0.7)
	plt.plot(plot_df['Strategy_Cumulative'], label='Regime-Switching Strategy', color='blue')
	
	plt.title('Strategy Performance vs. Buy & Hold')
	plt.xlabel('Time Step')
	plt.ylabel('Cumulative Return (Starting at 1.0)')
	plt.legend()
	plt.grid(True, linestyle='--', alpha=0.6)
	plt.show()

