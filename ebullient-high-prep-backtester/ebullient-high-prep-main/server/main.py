# main.py

import importlib.util
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np
import math

import traceback

sys.path.insert(0, "backtester")
import backtester.base as base

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def import_module_from_file(file_path: Path):
    """Dynamically imports a module from a given file path."""
    module_name = f"user_module_{id(file_path)}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for module from {file_path}")
        
    sys.path.insert(0, "backtester")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serves the main HTML page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/upload/")
async def create_upload_file(
    file: UploadFile = File(...),
    exchange: str = Form(...),
    day: int = Form(...)
):
    """
    Handles file upload, executes backtest function, and returns 3 arrays.
    The uploaded Python file MUST contain a function called `run_backtest(exchange, day)`
    which returns a tuple of 3 arrays: (equity_curve, drawdown, returns)
    """
    if not file.filename or not file.filename.endswith(".py"):
        return JSONResponse(
            status_code=400, 
            content={"error": "Please upload a valid Python (.py) file."}
        )

    # Validate exchange and day parameters
    if exchange == "EBX" and not (0 <= day <= 509):
        return JSONResponse(
            status_code=400,
            content={"error": "Day must be between 0-509 for EBX"}
        )
    elif exchange == "EBY" and not (0 <= day <= 278):
        return JSONResponse(
            status_code=400,
            content={"error": "Day must be between 0-278 for EBY"}
        )
    elif exchange not in ["EBX", "EBY"]:
        return JSONResponse(
            status_code=400,
            content={"error": "Exchange must be either EBX or EBY"}
        )

    # Use temporary file that auto-deletes
    with tempfile.NamedTemporaryFile(mode='wb', suffix='.py', delete=False) as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = Path(tmp_file.name)

    try:
        user_module = import_module_from_file(tmp_path)

        if not hasattr(user_module, "myStrategy"):
            raise AttributeError(
                "The Python file must contain a class named 'myStrategy'"
            )

        try:
            backtester = base.Backtester(user_module.myStrategy(), days=[])
            strat = backtester.backtest_one_day(day, exchange)
        except Exception as e:
            # traceback.print_exception(e)
            return JSONResponse(
                status_code=500, 
                content={"error": f"Error: {str(e)}"}
            )

        return JSONResponse(content={
            "filename": file.filename,
            "exchange": exchange,
            "day": day,

            # metrics
            "metric_return": strat.pnl[-1],
            "metric_max_dd": strat.max_dd,
            "metric_CAGR": strat.cagr,
            "metric_sharpe": strat.sharpe,
            "metric_calmar": strat.calmar,

            # arrays
            "plot_pnl": strat.pnl.tolist(),
            "plot_positions": np.sign(strat.positions).tolist(),
        })

    except Exception as e:
        traceback.print_exception()
        return JSONResponse(
            status_code=500, 
            content={"error": f"Error: {str(e)}"}
        )
    finally:
        # Clean up temporary file
        if tmp_path.exists():
            tmp_path.unlink()
        # Remove from sys.modules to avoid conflicts
        module_name = f"user_module_{id(tmp_path)}"
        if module_name in sys.modules:
            del sys.modules[module_name]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)