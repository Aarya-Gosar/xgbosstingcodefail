import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def backtest(df, cost=0.0):
    df = df.copy()
    
    # Identify new days
    df['new_day'] = (df['Index'] == 300)
    df['day_id'] = df['new_day'].cumsum()
    df['Signal'] = -df['signal']
    
    for day, ddf in df.groupby('day_id'):
        ddf = ddf.copy()

        # Clean duplicate consecutive signals
        ddf['Signal'] = ddf['Signal'].where(ddf['Signal'].diff() != 0, np.nan).ffill().fillna(0)

        # Returns and position
        ddf['Return'] = ddf['Price'].pct_change().fillna(0)
        ddf['Position'] = ddf['Signal'].shift(1).fillna(0)

        # Strategy return (with cost)
        trade_change = ddf['Position'].diff().abs()
        ddf['Strategy_Return'] = ddf['Position'] * ddf['Return'] - trade_change * cost
        ddf['Cumulative_PnL'] = (1 + ddf['Strategy_Return']).cumprod()

        # --- Normalize PnL to align with Price base ---
        base_price = ddf['Price'].iloc[0]
        ddf['PnL_Scaled'] = ddf['Cumulative_PnL'] * base_price

        # --- Plot ---
        fig, ax = plt.subplots(figsize=(10, 4), facecolor='none')
        plt.grid(alpha=0.2)

        # Background highlight as transparent bars (not solid)
        for i in range(len(ddf)):
            x0 = ddf['Index'].iloc[i]
            x1 = ddf['Index'].iloc[i+1] if i < len(ddf)-1 else x0
            if ddf['Position'].iloc[i] == 1:
                ax.axvspan(x0, x1, color='limegreen', alpha=0.08)
            elif ddf['Position'].iloc[i] == -1:
                ax.axvspan(x0, x1, color='red', alpha=0.08)

        # Plot price and scaled PnL
        ax.plot(ddf['Index'], ddf['Price'], color='royalblue', label='Price', linewidth=1.5)
        ax.plot(ddf['Index'], ddf['PnL_Scaled'], color='orange', label='Strategy PnL (aligned)', linewidth=1.5)

        # Labels & titles
        ax.set_title(f"Day {day}: Price vs Strategy PnL", fontsize=12)
        ax.set_xlabel("Index (seconds)")
        ax.set_ylabel("Value")
        ax.legend(loc="upper left")
        plt.tight_layout()
        plt.show()

df = pd.read_csv("signals.csv")
print(backtest(df)[2])
