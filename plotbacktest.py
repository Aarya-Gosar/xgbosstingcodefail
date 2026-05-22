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
import sys
# Update the above

def plot_days_strats(days: list, indicator: str = None):
    """
    Plots all strategies with a 2-row layout per day:
    1. Cumulative PnL.
    2. Price with shaded long/short position blocks.
    
    *** MODIFIED ***
    This version also plots the 'BB25' column on a secondary Y-axis
    on the Price & Positions chart.
    """
    n = len(days)
    if n == 0:
        print("No strategies to plot.")
        return
    
    # SIM_DIR is read from the __main__ block and assumed to be available
    days_series = [pl.read_csv(os.path.join(SIM_DIR, f"day{day}/series_logs.csv")) for day in days]

    total_rows = n * 2

    subplot_titles = []
    for day_num in days:
        subplot_titles.append(f"<b>Day {day_num} - PnL</b>")
        # Updated title to include indicator_data
        subplot_titles.append(f"<b>Day {day_num} - Price, Positions & {indicator}</b>")

    # --- MODIFICATION 1: Create specs for secondary Y-axis ---
    # We need a spec for each row. Odd rows are normal, even rows get a secondary Y-axis.
    specs_list = []
    for _ in range(n):
        specs_list.append([{"secondary_y": False}]) # PnL row
        specs_list.append([{"secondary_y": True}])  # Price/BB25 row

    vertical_spacing = 0.6 / total_rows
    if total_rows > 0:
        vertical_spacing = 0.6 / total_rows
    else:
        vertical_spacing = 0.05 # Default if n=0 (though we check for this)

    fig = make_subplots(
        rows=total_rows, cols=1,
        shared_xaxes=False,
        vertical_spacing=vertical_spacing,
        subplot_titles=subplot_titles,
        specs=specs_list  # <-- Pass the specs here
    )

    for i in range(n):
        pnl = days_series[i]['PnL']
        price = days_series[i]['Price']
        positions = np.array(days_series[i]['Position'])

        # --- MODIFICATION 2: Get indicator_data ---
        indicator_data = None
        if indicator:
            if indicator in days_series[i].columns:
                indicator_data = days_series[i][indicator]
            else:
                print(f"Warning: {indicator} column not found in indicator_logs.csv for day {days[i]}")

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

        # === 2. Price Plot (Bottom Row - LEFT Y-AXIS) ===
        fig.add_trace(go.Scatter(
            y=price,
            mode='lines',
            line=dict(color='blue', width=1.2),
            name=f"Day {days[i]} Price"
        ), row=price_row, col=1, secondary_y=False) # Specify this is the left axis

        # --- MODIFICATION 2: Add BB25 Trace (Bottom Row - RIGHT Y-AXIS) ---
        if indicator_data is not None:
            fig.add_trace(go.Scatter(
                y=indicator_data,
                mode='lines',
                line=dict(color='rgba(255, 165, 0, 0.7)', width=1), # Orange, 70% opacity
                name=f"Day {days[i]} {indicator}"
            ), row=price_row, col=1, secondary_y=True) # <-- Assign to secondary axis

        # --- OPTIMIZED Rectangle Plotting (Unchanged) ---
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
        height= 1000 * total_rows,  # Modify this for more y axis height
        showlegend=False
    )
    
    # --- MODIFICATION 3: Update Y-axis titles for both axes ---
    for i in range(1, total_rows + 1):
         if i % 2 == 1: # PnL row
             fig.update_yaxes(title_text="PnL", row=i, col=1)
             # Hide x-axis labels on PnL plots for a cleaner look
             fig.update_xaxes(showticklabels=False, row=i, col=1) 
         else: # Price row
             # Left axis
             fig.update_yaxes(title_text="Price", row=i, col=1, secondary_y=False)
             # Right axis
             fig.update_yaxes(title_text=indicator, row=i, col=1, secondary_y=True)
             
             fig.update_xaxes(title_text="Timestamp", row=i, col=1)

    fig.show()

if __name__ == "__main__":
    print(sys.argv)
    if len(sys.argv) > 1:
        indicator_name = sys.argv[1]
    else:
        indicator_name = None

    config = configparser.ConfigParser()
    config_path = os.path.join(os.path.dirname(__file__), 'config.ini')
    if not os.path.exists(config_path):
        print(f"Error: config.ini not found at {config_path}")
    else:
        config.read(config_path)
        
        # Make SIM_DIR a global variable for plot_days_strats to access
        global SIM_DIR
        SIM_DIR = config['paths']['SIM_DIR']
        
        start_date = int(config['dates']['START_DATE'])
        end_date = int(config['dates']['END_DATE'])
        days = list(range(start_date, end_date))
        
        def chunk_list(lst, size=10):
            return [lst[i:i + size] for i in range(0, len(lst), size)]

        for group in chunk_list(days):
            plot_days_strats(group, indicator_name)