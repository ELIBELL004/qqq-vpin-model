# QQQ VPIN Model

Four-stage quantitative signal system for QQQ.

| Stage | Module | Role |
|-------|--------|------|
| 1 | `model/vpin.py` | Volume bars + Bulk Volume Classification → VPIN |
| 2 | `model/psr.py` | Probabilistic Sharpe Ratio + fractional Kelly sizing |
| 3 | `model/var_system.py` | VAR(1) companion matrix eigenvalue → regime filter |
| 4 | `model/ef3m.py` | EM Gaussian mixture → return distribution characterisation |

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env          # add Alpaca paper keys
python run.py --no-trade      # signals only, no orders
python run.py                 # live paper trading
python run.py --once          # single run then exit
```

Dashboard: `http://localhost:8080` (auto-served on launch).

## Signal gate

```
signal = kelly  if  VPIN < 0.50  AND  max|eigenvalue| < 0.95  AND  PSR > 0.80
signal = 0      otherwise
```

## Environment variables

| Variable | Description |
|----------|-------------|
| `ALPACA_API_KEY` | Alpaca API key |
| `ALPACA_SECRET_KEY` | Alpaca secret key |

## Architecture

```
run.py
 ├── data/feed.py         yfinance → OHLCV (Alpaca fallback)
 ├── model/vpin.py        BVC daily VPIN
 ├── model/psr.py         PSR + Kelly
 ├── model/var_system.py  VAR(1) + eigenvalue
 ├── model/ef3m.py        EM Gaussian mixture
 ├── execution/broker.py  Alpaca paper orders
 └── dashboard/           NYT-style HTML + state.json
```
