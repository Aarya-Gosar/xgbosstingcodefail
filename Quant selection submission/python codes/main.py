import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
from typing import Dict, Any, List,Optional, Tuple
import seaborn as sns
from strategy import create_multi_factor_signal, apply_strategy_rules
from backtest import run_backtest

lookback = {"T1" : 5,"T2" : 10,"T3" : 30,"T4" : 60,"T5" : 90,"T6" : 120,"T7" : 300,"T8" : 600,"T9" : 900,"T10" : 1500,"T11" : 1800,"T12" : 3600}


print("Running on first 50 days")
for day in range(1,51):
    path = f"Dataset/EBY/day{day}.csv"
    df  = pd.read_csv(path)
    abs_return_data = df['Price'].diff(1).shift(-1).fillna(0).values 
    df['Abs_Return'] = abs_return_data 
    regime_feature = 'VB6_T1'
    regime_threshold_quantile = 0.999
    
    # Calculate the exact regime threshold based on the data
    rows_to_drop = lookback.get(f'T{2}')
    df_regime_base = df[[regime_feature]].iloc[rows_to_drop:].copy()
    regime_feature_series = df_regime_base[regime_feature].fillna(df_regime_base[regime_feature].mean())
    
    # Standardize and calculate the actual threshold value for the signal function
    regime_series_standardized = (regime_feature_series - regime_feature_series.mean()) / regime_feature_series.std()
    actual_regime_threshold = regime_series_standardized.quantile(regime_threshold_quantile)
    FACTOR_SIGNS = {
        'PB2_T1': -1.0,
        "BB9_T1": 1.0,
        "PB4_T1" : -1.0,
    }
    
    for tt in range(1,13):
        #df = add_pb_mean_for_t_scale(df , tt)
        pass
    df = create_multi_factor_signal(
        df,
         factor_signs=FACTOR_SIGNS,
        regime_feature=regime_feature,
        regime_threshold=actual_regime_threshold,
        buy_threshold=2, # Z-score of 1.5 needed for buy signal
        sell_threshold= -2 # Z-score of -1.5 needed for sell signal
    )
    STOP_LOSS_PERCENTAGE = 0.001# 2% Stop Loss
    df = apply_strategy_rules(
        df, 
        price_col='Price', 
        trigger_col='Signal_Trigger', 
        stop_loss_pct=STOP_LOSS_PERCENTAGE
    )
    run_backtest(df, price_column='Price', signal_column='Multi_Factor_Signal')
