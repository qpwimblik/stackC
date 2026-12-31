StockBoost v1.0.0 — Warehouse & Supply-Chain Stock Efficiency Suite (x64)
==========================================================================

Standalone native Windows x64 application (zero external runtime dependencies,
static CRT — no VC++ redistributable required) built on the stackC engine suite.

FIVE OPTIMIZATION ENGINES
-------------------------
1. SWAR21 3-Objective Pareto Reorder Optimizer
   Simultaneously balances Stockout Risk vs. Carrying/Spoilage Cost vs. Working
   Capital & Space across EOQ, MOQ, pack-size, and shelf-life limits, using
   branchless 64-bit SWAR21 dominance filtering + ABC/XYZ classification.

2. Bierman UDUT SqrtRlsLinUcb<4> Online Demand Forecaster + ZCBF Safety Barrier
   Adapts to demand velocity and volatility shifts online in O(D^2), flags surge
   items early, and enforces discrete Zeroing Control Barrier safety-stock floors
   (h(stock) >= 0) so active critical SKUs stay protected against stockouts.

3. ChromaSAT (color3) Conflict-Free Picking Waves + Morton23 Spatial Slotting
   Assigns incompatible warehouse classes (flammable hazmat, oxidizers, food,
   cold-chain, fast-aisle congestion) into conflict-free waves certified by
   Poly4 SWAR edge verification, and re-slots high-velocity SKUs into low
   Morton Z-order distance bins near the shipping dock to slash picker travel.

4. HyperSAT CDCL Order-Constraint Verifier & Minimal UNSAT-Core (MUS) Debugger
   Verifies purchase-order budget caps, cold-chain pallets, hazmat racks, dead-
   stock freezes, perishable shelf life, and dock throughput. When rules clash,
   extracts the exact verified-minimal conflicting rule core (MUS) with fixes.

5. BalTrit64 SWAR SKU Catalog Deduplicator
   Fingerprints messy supplier SKU descriptions with order-invariant 64-trit
   balanced ternary signatures to spot duplicate SKUs and estimate safety-stock
   working capital recoverable by consolidating them.

QUICK START (GUI)
-----------------
Launch "StockBoost" from the Desktop or Start Menu.
- Click any Policy button (Balanced / Cash-Saver / Zero-Stockout / Peak Season).
- Click "Open CSV..." to audit your own inventory spreadsheet.
- Click "Export Sample CSV..." for a ready-to-edit Excel template.
- Click "Export Orders CSV..." to export purchase-order quantities.
- Click "Simulate Rule Conflict (MUS)" to see exact conflict root-cause analysis.

CLI COMMANDS
------------
  stock_boost --gui
  stock_boost self-test
  stock_boost demo [--policy=balanced|cash|zero-stockout|peak]
  stock_boost audit-csv <in.csv> [--policy=...] [--out-csv=orders.csv] [--out-report=out.txt]
  stock_boost export-sample <out.csv>
  stock_boost plan-orders [in.csv] [--policy=...] [--out-csv=orders.csv]
  stock_boost forecast [in.csv] [--policy=...]
  stock_boost slot-warehouse [in.csv]
  stock_boost check-rules [in.csv] [--conflict]
  stock_boost dedup-skus [in.csv]
  stock_boost dead-stock [in.csv]

CSV COLUMNS
-----------
Required: sku_id, name, unit_cost, on_hand, daily_demand
Optional: category, supplier, unit_price, on_order, demand_std, lead_time_days,
          moq, pack_size, holding_rate, pallet_units, shelf_life_days, zone_tag,
          aisle, bay, tier, recent_sales (semicolon-separated daily sales)

Bundled file: sample_warehouse_inventory.csv (24-SKU realistic demo warehouse).
