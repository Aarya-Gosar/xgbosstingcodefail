import numpy as np
import polars as pl
import os
import shutil
from copy import deepcopy
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
pio.renderers.default = 'browser'
from itertools import islice
import configparser
# Update the above

def plot_days_strats(days: list):
    """
    Plots all strategies with a 2-row layout per day:
    1. Cumulative PnL.
    2. Price with shaded long/short position blocks.
    
    This version is optimized to be much faster by vectorizing
    the position-block finding.
    """
    n = len(days)
    if n == 0:
        print("No strategies to plot.")
        return
    days_series = [pl.read_csv(os.path.join(SIM_DIR, f"day{day}/series_log.csv")) for day in days]

    total_rows = n * 2

    subplot_titles = []
    for day_num in days:
        subplot_titles.append(f"<b>Day {day_num} - PnL</b>")
        subplot_titles.append(f"<b>Day {day_num} - Price & Positions</b>")

    fig = make_subplots(
        rows=total_rows, cols=1,
        shared_xaxes=False,
        vertical_spacing=0.05, # Tighter spacing
        subplot_titles=subplot_titles
    )

    for i in range(n):
        pnl = days_series[i]['PnL']
        price = days_series[i]['Price']

        # Ensure positions is a numpy array for vectorized ops
        positions = np.array(days_series[i]['Position'])

        # Calculate the two row indices for this strategy
        pnl_row = i * 2 + 1
        price_row = i * 2 + 2

        # === 1. PnL Plot (Top Row) ===
        fig.add_trace(go.Scatter(
            y=pnl,
            mode='lines',
            line=dict(color='black', width=1.5),
            name=f"Day {days[i]} PnL"
        ), row=pnl_row, col=1)

        # === 2. Price Plot (Bottom Row) ===
        fig.add_trace(go.Scatter(
            y=price,
            mode='lines',
            line=dict(color='blue', width=1.2),
            name=f"Day {days[i]} Price"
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
        height= 500 * total_rows,  # Modify this for more y axis height
        showlegend=False
    )
    

    for i in range(1, total_rows + 1):
         if i % 2 == 1: # PnL row
             fig.update_yaxes(title_text="PnL", row=i, col=1)
             # Hide x-axis labels on PnL plots for a cleaner look
             fig.update_xaxes(showticklabels=False, row=i, col=1) 
         else: # Price row
             fig.update_yaxes(title_text="Price", row=i, col=1)
             fig.update_xaxes(title_text="Timestamp", row=i, col=1)

    fig.show()

if __name__ == "__main__":
    config = configparser.ConfigParser()
    config.read(os.path.join(os.path.dirname(__file__), 'config.ini'))
    SIM_DIR = config['paths']['SIM_DIR']
    start_date = int(config['dates']['START_DATE'])
    end_date = int(config['dates']['END_DATE'])
    days = list(range(start_date, end_date + 1))
    plot_days_strats(days)