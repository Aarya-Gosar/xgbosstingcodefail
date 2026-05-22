# Ebullient High Prep Backtester
- No UI, have fun
- Currently gives out PnL graph + other metrics for each day

### Config file
```
[paths]
DATA_DIR_BASE = /path/to/data
SIM_DIR = /path/to/simulation/output

[dates]
START_DATE = 0 // start date of simulation
END_DATE = 10  // end date of simulation

[running]
parallel = False
```

### How to run:
- Install `requirements.txt` using: `pip install -r requirements.txt`. If it doesn't work, create a virtual environment, refer to virtual environment guide.
- Write code in "calculateSignals" in `strategy.py`. Use `self.df` to access the dataframe.
- Do not change names of functions and classes.
- Note: the "calculateSignals" function must return an array of signals; signals[i] is executed with price[i].
- Edit config file as needed, name it `config.ini`
- Run using "python3 strategy.py".

### Output
- A folder for each day containing `metrics.txt` and `trade_logs.csv`

### Virtual environment guide
```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```
