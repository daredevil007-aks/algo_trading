import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
E = os.environ

# book: (capital, risk per trade, max open positions)
BOOKS = {"paper": (300_000, .005, 6), "paper10k": (10_000, .02, 2), "real": (10_000, .02, 2)}
SLIP = .001              # slippage per side
DP = 23.6                # DP charge per sell; confirm with Angel One
MAX_COST_R = .25         # reject if costs exceed 25% of the risk
HOLDOUT = "2025-01-01"   # locked test period
TRIALS = 5               # add 1 for EVERY rule variant you ever test
MAX_AGENT_CALLS = 6      # candidates sent to Gemini per night
RESET = "2000-01-01"     # after reviewing a drawdown pause, set to that date
