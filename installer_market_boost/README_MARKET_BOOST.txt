MarketBoost v1.0.0 — Stock-Market & Portfolio Risk-Efficiency Suite (x64)
==========================================================================

DISCLAIMER: For analytical & educational research purposes only — NOT financial advice.

Standalone native Windows x64 application (zero external runtime dependencies,
static CRT — no VC++ redistributable required) built on the stackC engine suite.

OPTIMIZATION & RISK ENGINES
---------------------------
1. Bierman UDUT SqrtRlsLinUcb<4> Regime/Volatility Forecaster + ZCBF Barrier
   Tracks online return volatility, momentum, drawdown, and regime shifts
   (BULL_TREND, VOL_SHOCK, DRAWDOWN_GUARD, STABLE) and enforces a discrete
   Zeroing Control Barrier Function drawdown ceiling (h >= 0).

2. SWAR21 3-Objective Pareto + Certified Conic Branch-and-Bound Optimizer
   Balances Sharpe vs. Drawdown/CVaR Safety vs. Fee/Turnover Efficiency across
   6 macro buckets, reporting certified global optimality gap and pruning %.
   Includes 30-day walk-forward backtest (Volatility, Sharpe, Max DD, VaR/CVaR).

3. ChromaSAT (color3) Correlation Sleeves + S^3 Glome Geodesic Risk Twins
   Groups correlated holdings into Poly4-verified conflict-free sleeves and
   lifts (Return, Vol, Beta) vectors onto 4D S^3 to find geodesic risk twins
   and strongest diversifiers.

4. HyperSAT CDCL Mandate & Tax-Wash Compliance Debugger (MUS)
   Verifies position caps, drawdown floors, liquidity reserves, 30-day wash-sale
   guards, and turnover limits; extracts exact verified-minimal conflicting
   rules (Minimal UNSAT-Core) when mandates contradict.

5. BalTrit64 SWAR Overlapping-ETF & Fee-Bloat Detector
   Uses order-invariant 64-trit balanced ternary signatures to detect duplicate
   ETFs/holdings (e.g. SPY vs VOO, SMH vs SOXX) and quantify annual fee savings.

QUICK START (GUI)
-----------------
Launch "MarketBoost" from the Desktop or Start Menu.
- Select a strategy preset (Balanced, Defensive Income, Growth Alpha, Crisis Hedge).
- Click "Open CSV..." to analyze your own holdings spreadsheet.
- Click "Export Sample CSV..." for a ready-to-edit Excel template.
- Click "Export Trades CSV..." for the rebalance trade sheet.
- Click "Simulate Mandate Conflict (MUS)" to inspect exact conflict debugging.

CLI COMMANDS
------------
  market_boost --gui
  market_boost self-test
  market_boost demo [--strategy=balanced|defensive|growth|crisis]
  market_boost audit-csv <in.csv> [--strategy=...] [--out-trades=t.csv] [--out-report=r.txt]
  market_boost export-sample <out.csv>
  market_boost optimize [in.csv] [--strategy=...] [--out-trades=t.csv]
  market_boost risk-forecast [in.csv] [--strategy=...]
  market_boost correlation-sleeves [in.csv]
  market_boost check-mandates [in.csv] [--conflict]
  market_boost etf-overlap [in.csv]
  market_boost rebalance [in.csv] [--strategy=...] [--out-trades=t.csv]

CSV COLUMNS
-----------
Required: ticker, shares, price
Optional: name, sector, asset_class, cost_basis, expense_ratio_bps,
          dividend_yield_pct, beta, recent_wash_sale, factor_tags,
          prices_30d (semicolon-separated daily closes)

Bundled file: sample_portfolio.csv (18-asset multi-regime demo portfolio).
