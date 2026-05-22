import base
import numpy as np
import polars as pl
import pandas as pd
import os
import configparser


class my15secondViolationStrategy(base.Strategy):
    def calculateSignals(self) -> np.ndarray:
        # Filling with dumb strategy
        return np.array([1, -1, 1] + [0] * (len(self.df) - 4) + [-1])


class myPositionSquareOffViolationStrategy(base.Strategy):
    def calculateSignals(self) -> np.ndarray:
        # Filling with dumb strategy
        return np.array([1] + [0] * (len(self.df) - 1))


class myStrategy(base.Strategy):
    def __init__(self):
        self.last = 0
    def calculateSignals(self) -> np.ndarray:

        df = pd.read_csv("signals.csv")
        days = df[self.last : self.last + len(self.df)]
        self.last += len(self.df)
        print(self.last)

        #print(len(days))
        #print(len(self.df))
        return np.array(days['signal'])
        
        return np.array([1] + [0] * (len(self.df) - 2) + [-1])
        # return np.array([1, 0, 1, -1, 0, 1] + [0] * (len(self.df) - 2 - 5) + [-1])
        # return np.array([0] + [0] * (len(self.df) - 2 - 2) + [0, 1, -1])


if __name__ == "__main__":
    # Load configuration
    config = configparser.ConfigParser()
    config.read(os.path.join(os.path.dirname(__file__), 'example-config.ini'))
    DATA_DIR_BASE = config['paths']['DATA_DIR_BASE']
    SIM_DIR = config['paths']['SIM_DIR']
    start_date = int(config['dates']['START_DATE'])
    end_date = int(config['dates']['END_DATE'])
    isParallel = config.getboolean('running', 'parallel', fallback=True)

    # Run backtester
    strategy = myStrategy()  # Replace with a concrete strategy implementation
    backtester = base.Backtester(strategy,
                                 DATA_DIR_BASE,
                                 SIM_DIR,
                                 days=list(range(start_date, end_date + 1)),
                                 isParallel=isParallel)
    backtester.run_backtest()
