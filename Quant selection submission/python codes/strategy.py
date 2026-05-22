import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
from typing import Dict, Any, List,Optional, Tuple
import seaborn as sns
lookback = {"T1" : 5,"T2" : 10,"T3" : 30,"T4" : 60,"T5" : 90,"T6" : 120,"T7" : 300,"T8" : 600,"T9" : 900,"T10" : 1500,"T11" : 1800,"T12" : 3600}

def create_multi_factor_signal(
	df: pd.DataFrame, 
	factor_signs: Dict[str, float],
	regime_feature: str,
	regime_threshold: float,
	buy_threshold: float = 1.5,
	sell_threshold: float = -1.5
) -> pd.DataFrame:
	"""
	Creates the raw entry/exit triggers (1, 0, -1) based on a weighted sum of factors 
	and the volatility regime.

	Args:
		... (arguments remain the same)

	Returns:
		pd.DataFrame: The DataFrame with the new 'Signal_Trigger' column.
	"""
	
	factor_features = list(factor_signs.keys())

	# 1. Standardize the factors (Calculate Z-scores)
	df_factors = df[factor_features].copy()
	
	# Fill NaNs temporarily for standardization, using the mean
	df_factors_filled = df_factors.fillna(df_factors.mean())
	
	# Calculate Z-scores: (Value - Mean) / StdDev
	df_factors_standardized = (df_factors_filled - df_factors_filled.mean()) / df_factors_filled.std()
	
	# 2. Apply Correlation Sign Inversion
	for feature, sign in factor_signs.items():
		if sign < 0:
			df_factors_standardized[feature] *= -1

	# 3. Create the Composite Score
	df['Composite_Score'] = df_factors_standardized.sum(axis=1)

	# 4. Define the High Volatility Regime
	df[regime_feature] = df[regime_feature].fillna(df[regime_feature].mean())
	high_vol_filter = (df[regime_feature] >= regime_threshold)

	# 5. Generate the RAW ENTRY/EXIT TRIGGER (Default to Hold (0))
	# This is NOT the final position, but the *intent* to trade.
	df['Signal_Trigger'] = 0

	# Apply Buy Trigger (only in High Volatility)
	df.loc[
		(high_vol_filter) & (df['Composite_Score'] >= buy_threshold), 
		'Signal_Trigger'
	] = 1

	# Apply Sell Trigger (only in High Volatility)
	df.loc[
		(high_vol_filter) & (df['Composite_Score'] <= sell_threshold), 
		'Signal_Trigger'
	] = -1

	print(f"SUCCESS: Created raw 'Signal_Trigger' using {len(factor_features)} features.")
	
	# NOTE: The final position column 'Multi_Factor_Signal' is created in apply_strategy_rules
	return df

def apply_strategy_rules(
	df: pd.DataFrame, 
	price_col: str, 
	trigger_col: str, 
	stop_loss_pct: float
) -> pd.DataFrame:
	"""
	Applies continuous, stateful trading logic: hold position until counter-signal or trailing stop-loss.

	Args:
		df: DataFrame containing price and entry triggers.
		price_col: Column name for the asset price ('Price').
		trigger_col: Column name for the entry/exit triggers ('Signal_Trigger').
		stop_loss_pct: Percentage stop loss (e.g., 0.02 for 2%). This defines the distance 
					   from the peak/trough for the trailing stop.

	Returns:
		pd.DataFrame: DataFrame with the final 'Multi_Factor_Signal' (continuous position).
	"""
	
	# Initialize state variables
	position = 0.0
	entry_price = 0.0
	# max_favorable_price tracks the highest price in a long trade or the lowest in a short trade.
	max_favorable_price = 0.0 
	
	# Create the column for the final continuous position
	df['Multi_Factor_Signal'] = 0.0

	# Iterate through the data to maintain state (required for stop-loss logic)
	for i in range(len(df)):
		
		current_price = df[price_col].iloc[i]
		trigger = df[trigger_col].iloc[i]
		
		# 1. --- EXIT LOGIC (TRAILING STOP LOSS) ---
		if position == 1.0 and max_favorable_price != 0.0:
			# Long Position: Update favorable price and check stop-loss
			if current_price > max_favorable_price:
				max_favorable_price = current_price
			
			# Trailing Stop Level: distance from the peak
			trailing_stop_level = max_favorable_price * (1 - stop_loss_pct)
			
			if current_price <= trailing_stop_level:
				position = 0.0
				entry_price = 0.0
				max_favorable_price = 0.0 # Reset trailing state
				# print(f"SL hit Long at index {i}. Exited at {current_price:.2f}")
		
		elif position == -1.0 and max_favorable_price != 0.0:
			# Short Position: Update favorable price and check stop-loss
			# max_favorable_price is tracking the *minimum* price achieved since entry
			if current_price < max_favorable_price:
				max_favorable_price = current_price
			
			# Trailing Stop Level: distance from the trough (must rise to exit)
			trailing_stop_level = max_favorable_price * (1 + stop_loss_pct)
			
			if current_price >= trailing_stop_level:
				position = 0.0
				entry_price = 0.0
				max_favorable_price = 0.0 # Reset trailing state
				# print(f"SL hit Short at index {i}. Exited at {current_price:.2f}")


		# 2. --- ENTRY & COUNTER-SIGNAL LOGIC ---
		if position == 0.0:
			# Enter Long
			if trigger == 1.0:
				position = 1.0
				entry_price = current_price
				max_favorable_price = current_price # Initialize trailing high
			# Enter Short
			elif trigger == -1.0:
				position = -1.0
				entry_price = current_price
				max_favorable_price = current_price # Initialize trailing low
		
		elif position == 1.0:
			# Exit Long AND Flip to Short on Sell Trigger (Opposite Signal)
			if trigger == -1.0:
				position = -1.0
				entry_price = current_price # New entry price for the short trade
				max_favorable_price = current_price # Initialize trailing low
		
		elif position == -1.0:
			# Exit Short AND Flip to Long on Buy Trigger (Opposite Signal)
			if trigger == 1.0:
				position = 1.0
				entry_price = current_price # New entry price for the long trade
				max_favorable_price = current_price # Initialize trailing high
		
		# Record the final position for this bar
		df.loc[df.index[i], 'Multi_Factor_Signal'] = position

	print(f"SUCCESS: Applied continuous position rules with TRAILING Stop Loss of {stop_loss_pct:.2%}.")
	return df



