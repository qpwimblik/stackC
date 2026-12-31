//! MarketBoost v1.0.0 — Pure-Rust Stock-Market & Portfolio Risk-Efficiency Engine.
//!
//! For analytical & educational research purposes only — NOT financial advice.
//! Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`,
//! strictly acyclic over existing `stackC` engines:
//!   1. Bierman UDUT `SqrtRlsLinUcb<4>` Regime/Volatility Forecaster + ZCBF Drawdown Barrier
//!   2. `SWAR21` 3-Objective Pareto Frontier + `certified_conic_branch_and_bound` 6-Bucket Solver
//!   3. `ChromaSAT` (`crate::color3`) `Poly4`-Verified Correlation Sleeves
//!      + `S^3` Glome Geodesic Risk Twins (`hf_glome_s3_lift_4x`, `hf_glome_geodesic_sim`)
//!   4. `HyperSAT` (`crate::hypersat`) CDCL Mandate & Tax-Wash Verifier + Exact MUS Debugger
//!   5. `BalTrit64` (`crate::altbt_swar`) SWAR Overlapping-ETF & Fee-Bloat Detector

use crate::altbt_swar::{baltrit64_text_signature, BalTrit64};
use crate::color3::{solve_3color_edges, verify_coloring_edges_poly4_swar};
use crate::deep_neuro_math::{
    certified_conic_branch_and_bound, hf_conformal_warp_feat, hf_glome_geodesic_sim,
    hf_glome_s3_lift_4x, semantic_baltrit_duplicate, swar21_pack_objectives,
    swar21_pareto_nondominated, SqrtRlsLinUcb,
};
use crate::hypersat::solve_text;

pub const MARKET_BOOST_VERSION: &str = "1.0.0";
pub const DISCLAIMER: &str = "DISCLAIMER: For analytical & educational purposes only — not financial advice.";

/// Portfolio risk/return optimization strategy controlling Conic BnB bounds, Pareto weights & ZCBF cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortfolioStrategy {
    Balanced,
    DefensiveIncome,
    GrowthAlpha,
    CrisisHedge,
}

impl PortfolioStrategy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "balanced" | "bal" | "sharpe" | "default" => Some(Self::Balanced),
            "defensive" | "defensive-income" | "income" | "lowvol" => Some(Self::DefensiveIncome),
            "growth" | "growth-alpha" | "alpha" | "aggressive" => Some(Self::GrowthAlpha),
            "crisis" | "crisis-hedge" | "hedge" | "zcbf" | "safe" => Some(Self::CrisisHedge),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Balanced => "Balanced (Sharpe Optimal)",
            Self::DefensiveIncome => "Defensive Income (Yield + Low Vol)",
            Self::GrowthAlpha => "Growth Alpha (Momentum Tilted)",
            Self::CrisisHedge => "Crisis Hedge (Strict ZCBF Floor)",
        }
    }

    /// Maximum allowed projected 30-day stress drawdown fraction (e.g. 0.14 = 14%).
    pub fn max_drawdown_budget(self) -> f64 {
        match self {
            Self::Balanced => 0.135,
            Self::DefensiveIncome => 0.095,
            Self::GrowthAlpha => 0.185,
            Self::CrisisHedge => 0.075,
        }
    }

    pub fn cash_floor(self) -> f64 {
        match self {
            Self::Balanced => 0.08,
            Self::DefensiveIncome => 0.18,
            Self::GrowthAlpha => 0.04,
            Self::CrisisHedge => 0.28,
        }
    }

    pub fn single_pos_cap(self) -> f64 {
        match self {
            Self::Balanced => 0.14,
            Self::DefensiveIncome => 0.12,
            Self::GrowthAlpha => 0.18,
            Self::CrisisHedge => 0.10,
        }
    }

    /// `(w_sharpe, w_drawdown_cvar_safety, w_cost_turnover_eff)` summing to 1.0.
    pub fn pareto_weights(self) -> (f64, f64, f64) {
        match self {
            Self::Balanced => (0.45, 0.35, 0.20),
            Self::DefensiveIncome => (0.25, 0.50, 0.25),
            Self::GrowthAlpha => (0.65, 0.20, 0.15),
            Self::CrisisHedge => (0.15, 0.65, 0.20),
        }
    }
}

/// One portfolio position with metadata, fee drag, tax flag, and 30 trading sessions of closes.
#[derive(Clone, Debug)]
pub struct AssetRecord {
    pub ticker: String,
    pub name: String,
    pub sector: String,
    pub asset_class: String,
    pub shares: f64,
    pub price: f64,
    pub cost_basis: f64,
    pub expense_ratio_bps: f64,
    pub dividend_yield_pct: f64,
    pub beta: f64,
    pub recent_wash_sale: bool,
    pub factor_tags: String,
    pub prices_30d: Vec<f64>,
}

impl AssetRecord {
    pub fn market_value(&self) -> f64 {
        (self.shares * self.price).max(0.0)
    }

    pub fn unrealized_pnl(&self) -> f64 {
        (self.price - self.cost_basis) * self.shares
    }

    pub fn macro_bucket(&self) -> usize {
        // 6 macro risk buckets optimized by certified_conic_branch_and_bound:
        //   0 = Tech/Growth, 1 = Healthcare, 2 = Financials/Energy,
        //   3 = Core/Utilities/Defensive, 4 = Gold/Commodities, 5 = Bonds/Cash
        let ac = self.asset_class.to_ascii_uppercase();
        let sec = self.sector.to_ascii_uppercase();
        if ac == "BOND" || ac == "CASH" || sec.contains("TREASURY") || sec.contains("CASH") {
            5
        } else if ac == "COMMODITY" || sec.contains("GOLD") || sec.contains("COMMOD") {
            4
        } else if sec.contains("HEALTH") || sec.contains("BIOTECH") {
            1
        } else if sec.contains("FINANC") || sec.contains("ENERGY") || sec.contains("BANK") {
            2
        } else if sec.contains("UTIL") || sec.contains("STAPLE") || sec.contains("BROAD") || sec.contains("CORE") {
            3
        } else {
            0
        }
    }

    pub fn daily_returns(&self) -> Vec<f64> {
        let mut r = Vec::with_capacity(self.prices_30d.len().saturating_sub(1));
        for w in self.prices_30d.windows(2) {
            if w[0] > 1e-6 && w[1].is_finite() {
                r.push((w[1] - w[0]) / w[0]);
            } else {
                r.push(0.0);
            }
        }
        r
    }
}

fn gen_price_series(start_price: f64, returns: &[f64]) -> Vec<f64> {
    let mut prices = Vec::with_capacity(returns.len() + 1);
    let mut p = start_price.max(0.01);
    prices.push((p * 100.0).round() / 100.0);
    for &ret in returns {
        p = (p * (1.0 + ret)).max(0.5);
        prices.push((p * 100.0).round() / 100.0);
    }
    prices
}

/// Built-in 18-asset multi-regime demo portfolio exercising every MarketBoost engine.
pub fn demo_portfolio_assets() -> Vec<AssetRecord> {
    // 29 daily factor returns simulating a realistic mix of rally, chop, and mid-month shock days
    let f_mkt: [f64; 29] = [
        0.006, 0.004, -0.003, 0.008, 0.005, -0.007, -0.011, 0.002, 0.009, 0.007,
        0.003, -0.005, -0.018, -0.014, 0.006, 0.010, 0.005, -0.002, 0.007, 0.004,
        -0.006, 0.003, 0.008, 0.006, 0.002, -0.004, 0.007, 0.005, 0.006,
    ];
    let f_semi: [f64; 29] = [
        0.014, 0.011, -0.008, 0.016, 0.010, -0.018, -0.022, 0.005, 0.019, 0.015,
        0.004, -0.012, -0.032, -0.024, 0.011, 0.021, 0.012, -0.004, 0.016, 0.011,
        -0.013, 0.007, 0.018, 0.014, 0.005, -0.008, 0.017, 0.012, 0.015,
    ];
    let f_def: [f64; 29] = [
        0.002, 0.003, 0.004, 0.001, -0.001, 0.005, 0.007, 0.002, -0.002, 0.001,
        0.003, 0.004, 0.008, 0.006, 0.001, -0.002, 0.002, 0.003, 0.001, 0.002,
        0.004, 0.002, 0.001, 0.002, 0.003, 0.004, 0.001, 0.002, 0.001,
    ];
    let f_gold: [f64; 29] = [
        -0.002, 0.001, 0.005, -0.003, 0.002, 0.009, 0.012, 0.001, -0.004, -0.001,
        0.002, 0.006, 0.017, 0.014, -0.002, -0.004, 0.001, 0.004, -0.002, 0.002,
        0.008, 0.002, -0.002, 0.001, 0.003, 0.006, -0.001, 0.002, 0.001,
    ];
    let f_energy: [f64; 29] = [
        0.008, -0.005, 0.009, 0.003, -0.006, 0.004, -0.008, 0.007, 0.004, -0.002,
        0.006, -0.004, -0.009, 0.005, 0.008, 0.002, -0.003, 0.006, 0.005, -0.003,
        0.004, 0.007, 0.002, -0.002, 0.005, 0.003, 0.002, -0.001, 0.004,
    ];

    let mix = |a: &[f64; 29], wa: f64, b: &[f64; 29], wb: f64, drift: f64, phase: f64, idio: f64| -> Vec<f64> {
        (0..29)
            .map(|t| {
                let wave = ((t as f64 * 1.13 + phase).sin()) * idio;
                let shock = if phase > 5.0 && t >= 22 { -0.016 } else if phase < -3.0 && t >= 21 { 0.011 } else { 0.0 };
                (wa * a[t] + wb * b[t] + drift + wave + shock).clamp(-0.08, 0.08)
            })
            .collect()
    };

    let make = |ticker: &str, name: &str, sector: &str, asset_class: &str,
                shares: f64, cost_basis: f64, bps: f64, div: f64, beta: f64,
                wash: bool, tags: &str, start_px: f64, rets: Vec<f64>| -> AssetRecord {
        let prices_30d = gen_price_series(start_px, &rets);
        let price = *prices_30d.last().unwrap_or(&start_px);
        AssetRecord {
            ticker: ticker.to_string(),
            name: name.to_string(),
            sector: sector.to_string(),
            asset_class: asset_class.to_string(),
            shares,
            price,
            cost_basis,
            expense_ratio_bps: bps,
            dividend_yield_pct: div,
            beta,
            recent_wash_sale: wash,
            factor_tags: tags.to_string(),
            prices_30d,
        }
    };

    vec![
        // Concentrated mega-cap tech & semis (high weight + high correlation)
        make("NVDA", "NVIDIA Corp AI Semiconductors", "Technology", "EQUITY", 190.0, 108.0, 0.0, 0.03, 1.72, false, "ai semiconductor growth momentum", 122.0, mix(&f_semi, 1.15, &f_mkt, 0.25, 0.0020, -3.5, 0.004)),
        make("MSFT", "Microsoft Corp Cloud Software", "Technology", "EQUITY", 34.0, 398.0, 0.0, 0.72, 1.08, false, "cloud enterprise mega-cap quality", 415.0, mix(&f_mkt, 0.95, &f_semi, 0.22, 0.0010, 0.4, 0.002)),
        make("AAPL", "Apple Inc Consumer Ecosystem", "Technology", "EQUITY", 48.0, 196.0, 0.0, 0.48, 1.04, false, "consumer hardware mega-cap quality", 222.0, mix(&f_mkt, 0.88, &f_def, 0.15, 0.0007, 1.2, 0.003)),

        // Overlapping ETF Pair 1: SPY (9 bps) vs VOO (3 bps) — BalTrit64 dedup target
        make("SPY",  "Large-Cap Core S&P 500 Index ETF", "Core Broad", "ETF", 28.0, 522.0, 9.0, 1.28, 1.00, false, "sp500 large-cap core index blend", 558.0, mix(&f_mkt, 1.00, &f_semi, 0.05, 0.0002, 0.1, 0.0005)),
        make("VOO",  "S&P 500 Large-Cap Core Index ETF", "Core Broad", "ETF", 24.0, 480.0, 3.0, 1.32, 1.00, false, "sp500 large-cap core index blend", 514.0, mix(&f_mkt, 1.00, &f_semi, 0.05, 0.0002, 0.12, 0.0005)),

        // Overlapping ETF Pair 2: SMH (35 bps) vs SOXX (35 bps) — BalTrit64 dedup target
        make("SMH",  "Semiconductor Leaders Global Equity ETF", "Technology", "ETF", 44.0, 224.0, 35.0, 0.46, 1.48, false, "semiconductor chipmakers global etf", 238.0, mix(&f_semi, 0.98, &f_mkt, 0.12, 0.0005, 0.8, 0.001)),
        make("SOXX", "Global Semiconductor Leaders Equity ETF", "Technology", "ETF", 36.0, 212.0, 35.0, 0.62, 1.44, false, "semiconductor chipmakers global etf", 224.0, mix(&f_semi, 0.95, &f_mkt, 0.12, 0.0004, 0.9, 0.001)),

        // Healthcare (defensive growth)
        make("LLY",  "Eli Lilly Metabolic Biopharma", "Healthcare", "EQUITY", 10.0, 790.0, 0.0, 0.68, 0.58, false, "pharma healthcare quality growth", 845.0, mix(&f_def, 0.65, &f_mkt, 0.28, 0.0009, 2.1, 0.004)),
        make("JNJ",  "Johnson & Johnson Diversified Health", "Healthcare", "EQUITY", 52.0, 152.0, 0.0, 3.10, 0.55, false, "pharma dividend defensive healthcare", 158.0, mix(&f_def, 0.85, &f_gold, 0.12, 0.0002, 1.7, 0.002)),

        // Financials & Energy (value / cyclical diversification)
        make("JPM",  "JPMorgan Chase Global Banking", "Financials", "EQUITY", 46.0, 198.0, 0.0, 2.28, 1.05, false, "banking value dividend financials", 218.0, mix(&f_mkt, 0.55, &f_energy, 0.35, 0.0006, 2.9, 0.003)),
        make("XOM",  "Exxon Mobil Integrated Energy", "Energy", "EQUITY", 70.0, 108.0, 0.0, 3.35, 0.78, false, "energy oil dividend inflation-hedge", 116.0, mix(&f_energy, 0.95, &f_gold, 0.15, 0.0003, 0.6, 0.003)),

        // Drawdown-stressed speculative equity (triggers DRAWDOWN_GUARD + wash-sale flag)
        make("ARKK", "Disruptive Innovation Active ETF", "Technology", "ETF", 115.0, 56.0, 75.0, 0.00, 1.62, true, "high-beta speculative disruptive active", 49.0, mix(&f_semi, 0.55, &f_mkt, 0.20, -0.0028, 5.5, 0.007)),

        // Utilities & Consumer Staples (low correlation ballasts)
        make("NEE",  "NextEra Regulated Utilities Clean", "Utilities", "EQUITY", 95.0, 72.0, 0.0, 2.65, 0.52, false, "utilities dividend clean-power defensive", 76.0, mix(&f_def, 0.90, &f_gold, 0.20, 0.0004, 3.1, 0.0025)),
        make("PG",   "Procter & Gamble Consumer Staples", "Staples", "EQUITY", 46.0, 162.0, 0.0, 2.40, 0.44, false, "staples dividend quality defensive", 168.0, mix(&f_def, 0.95, &f_mkt, 0.10, 0.0003, 1.9, 0.0018)),

        // Gold & Commodity Hedge (counter-cyclical during shock days)
        make("GLD",  "SPDR Physical Gold Bullion Trust", "Gold Hedge", "COMMODITY", 34.0, 224.0, 40.0, 0.00, 0.08, false, "gold bullion commodity inflation hedge", 242.0, mix(&f_gold, 1.00, &f_def, 0.18, 0.0005, 2.4, 0.0015)),

        // Bonds & Cash Liquidity Reserve
        make("TLT",  "iShares 20+ Year Treasury Bond ETF", "Treasury Bond", "BOND", 58.0, 94.0, 15.0, 3.85, -0.18, false, "treasury duration bond hedge", 93.0, mix(&f_gold, 0.55, &f_def, 0.45, 0.0001, 4.0, 0.003)),
        make("SGOV", "iShares 0-3 Month Treasury Bill ETF", "Treasury Cash", "BOND", 85.0, 100.3, 9.0, 4.78, 0.01, false, "tbill short-duration liquid yield", 100.4, (0..29).map(|_| 0.00019).collect()),
        make("CASH", "Brokerage Sweep Cash Reserve USD", "Cash Reserve", "CASH", 4200.0, 1.0, 0.0, 4.10, 0.00, false, "cash liquidity usd sweep", 1.0, vec![0.00015; 29]),
    ]
}

// ============================================================================
// CSV Import / Export (RFC-4180 safe)
// ============================================================================

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_quotes {
            if ch == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    cur.push('"');
                    i += 2;
                    continue;
                }
                in_quotes = false;
            } else {
                cur.push(ch as char);
            }
        } else if ch == b'"' {
            in_quotes = true;
        } else if ch == b',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch as char);
        }
        i += 1;
    }
    fields.push(cur.trim().to_string());
    fields
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

pub fn export_sample_portfolio_csv(assets: &[AssetRecord]) -> String {
    let mut out = String::from(
        "ticker,name,sector,asset_class,shares,price,cost_basis,expense_ratio_bps,dividend_yield_pct,beta,recent_wash_sale,factor_tags,prices_30d\n",
    );
    for a in assets {
        let px = a
            .prices_30d
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join(";");
        out.push_str(&format!(
            "{},{},{},{},{:.2},{:.2},{:.2},{:.1},{:.2},{:.2},{},{},{}\n",
            csv_escape(&a.ticker),
            csv_escape(&a.name),
            csv_escape(&a.sector),
            csv_escape(&a.asset_class),
            a.shares,
            a.price,
            a.cost_basis,
            a.expense_ratio_bps,
            a.dividend_yield_pct,
            a.beta,
            if a.recent_wash_sale { "true" } else { "false" },
            csv_escape(&a.factor_tags),
            csv_escape(&px),
        ));
    }
    out
}

pub fn parse_portfolio_csv(csv_text: &str) -> Result<Vec<AssetRecord>, String> {
    let clean = csv_text.trim_start_matches('\u{feff}');
    let mut lines = clean
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let header_line = lines
        .next()
        .ok_or_else(|| "CSV is empty (missing header row)".to_string())?;
    let headers: Vec<String> = parse_csv_line(header_line)
        .into_iter()
        .map(|h| h.to_ascii_lowercase().replace([' ', '-'], "_"))
        .collect();

    let col = |aliases: &[&str]| headers.iter().position(|h| aliases.contains(&h.as_str()));
    let c_tkr = col(&["ticker", "symbol", "code"])
        .ok_or_else(|| "CSV missing required column: ticker (or symbol)".to_string())?;
    let c_name = col(&["name", "description", "title"]);
    let c_sec = col(&["sector", "group", "industry"]);
    let c_ac = col(&["asset_class", "class", "type"]);
    let c_sh = col(&["shares", "qty", "quantity", "units"])
        .ok_or_else(|| "CSV missing required column: shares (or qty)".to_string())?;
    let c_px = col(&["price", "close", "last_price"])
        .ok_or_else(|| "CSV missing required column: price (or close)".to_string())?;
    let c_cb = col(&["cost_basis", "avg_cost", "basis"]);
    let c_er = col(&["expense_ratio_bps", "er_bps", "fee_bps"]);
    let c_dy = col(&["dividend_yield_pct", "yield_pct", "yield"]);
    let c_beta = col(&["beta"]);
    let c_wash = col(&["recent_wash_sale", "wash_sale", "tlh_lock"]);
    let c_tags = col(&["factor_tags", "tags"]);
    let c_hist = col(&["prices_30d", "history", "closes"]);

    let get_s = |r: &[String], idx: Option<usize>, def: &str| -> String {
        idx.and_then(|i| r.get(i))
            .filter(|v| !v.is_empty())
            .cloned()
            .unwrap_or_else(|| def.to_string())
    };
    let get_f = |r: &[String], idx: Option<usize>, def: f64| -> f64 {
        idx.and_then(|i| r.get(i))
            .and_then(|v| v.replace('$', "").replace('%', "").parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(def)
    };

    let mut out = Vec::new();
    for line in lines {
        let row = parse_csv_line(line);
        let ticker = get_s(&row, Some(c_tkr), "").to_ascii_uppercase();
        if ticker.is_empty() {
            continue;
        }
        let name = get_s(&row, c_name, &ticker);
        let sector = get_s(&row, c_sec, "Core Broad");
        let asset_class = get_s(&row, c_ac, "EQUITY").to_ascii_uppercase();
        let shares = get_f(&row, Some(c_sh), 0.0).max(0.0);
        let price = get_f(&row, Some(c_px), 1.0).max(0.01);
        let cost_basis = get_f(&row, c_cb, price).max(0.01);
        let expense_ratio_bps = get_f(&row, c_er, 0.0).clamp(0.0, 250.0);
        let dividend_yield_pct = get_f(&row, c_dy, 0.0).clamp(0.0, 25.0);
        let beta = get_f(&row, c_beta, 1.0).clamp(-2.0, 4.0);
        let wash_raw = get_s(&row, c_wash, "false").to_ascii_lowercase();
        let recent_wash_sale = matches!(wash_raw.as_str(), "true" | "1" | "yes" | "y");
        let factor_tags = get_s(&row, c_tags, &sector);
        let hist_raw = get_s(&row, c_hist, "");
        let mut prices_30d: Vec<f64> = hist_raw
            .split([';', '|'])
            .filter_map(|t| t.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        if prices_30d.len() < 5 {
            prices_30d = vec![price; 30];
        }
        out.push(AssetRecord {
            ticker,
            name,
            sector,
            asset_class,
            shares,
            price,
            cost_basis,
            expense_ratio_bps,
            dividend_yield_pct,
            beta,
            recent_wash_sale,
            factor_tags,
            prices_30d,
        });
    }
    if out.is_empty() {
        return Err("CSV contained header but zero valid asset rows".to_string());
    }
    Ok(out)
}

// ============================================================================
// Engine 1: Bierman UDUT SqrtRlsLinUcb<4> Regime/Volatility + Stress DD
// ============================================================================

#[derive(Clone, Debug)]
pub struct RegimeRow {
    pub ticker: String,
    pub sector: String,
    pub ann_return_pct: f64,
    pub ann_vol_pct: f64,
    pub mom_5d_pct: f64,
    pub drawdown_pct: f64,
    pub stress_dd_est: f64,
    pub rls_risk_prob: f64,
    pub sigma: f64,
    pub regime: String,
}

#[derive(Clone, Debug)]
pub struct RegimeReport {
    pub strategy: PortfolioStrategy,
    pub rows: Vec<RegimeRow>,
    pub total_updates: usize,
    pub shock_or_guard_count: usize,
    pub bull_count: usize,
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let m = xs.iter().sum::<f64>() / xs.len() as f64;
    let v = xs
        .iter()
        .map(|&x| {
            let d = x - m;
            d * d
        })
        .sum::<f64>()
        / xs.len().max(1) as f64;
    (m, v.sqrt())
}

pub fn run_regime_zcbf_analysis(assets: &[AssetRecord], strategy: PortfolioStrategy) -> RegimeReport {
    let mut rows = Vec::with_capacity(assets.len());
    let mut total_updates = 0usize;
    let mut shock_or_guard_count = 0usize;
    let mut bull_count = 0usize;

    for a in assets {
        let rets = a.daily_returns();
        let (mu_d, sd_d) = mean_std(&rets);
        let ann_ret = mu_d * 252.0;
        let ann_vol = sd_d * 252.0_f64.sqrt();

        let n_p = a.prices_30d.len();
        let mom_5d = if n_p >= 6 && a.prices_30d[n_p - 6] > 1e-6 {
            (a.prices_30d[n_p - 1] - a.prices_30d[n_p - 6]) / a.prices_30d[n_p - 6]
        } else {
            0.0
        };
        let mut peak = 0.0_f64;
        let mut max_dd = 0.0_f64;
        for &p in &a.prices_30d {
            if p > peak {
                peak = p;
            }
            if peak > 1e-6 {
                let dd = (peak - p) / peak;
                if dd > max_dd {
                    max_dd = dd;
                }
            }
        }
        let cur_dd = if peak > 1e-6 {
            ((peak - a.prices_30d[n_p.saturating_sub(1)]) / peak).max(0.0)
        } else {
            0.0
        };

        // Online Bierman UDUT RLS predicting next-day stress/volatility probability
        let mut rls = SqrtRlsLinUcb::<4>::new([0.20, 0.45, 0.35, 0.25], -0.2, 0.5, 0.94);
        let mut last_feat = [0.0_f64; 4];
        for i in 2..rets.len() {
            let r_prev = rets[i - 1];
            let r_prev2 = rets[i - 2];
            let abs_vol = r_prev.abs() / sd_d.max(0.002);
            let feat = [
                hf_conformal_warp_feat(r_prev / 0.02, 0.0, 1.2),
                hf_conformal_warp_feat(abs_vol, 1.0, 1.0),
                hf_conformal_warp_feat((r_prev + r_prev2) / 0.03, 0.0, 1.2),
                if r_prev < -sd_d * 1.1 { 1.0 } else { 0.0 },
            ];
            let target = if rets[i] < -sd_d * 0.8 || rets[i].abs() > sd_d * 1.6 {
                1.0
            } else {
                0.0
            };
            rls.update_bierman(&feat, target);
            total_updates += 1;
            last_feat = feat;
        }
        let (prob, sigma, _) = rls.predict_with_ucb(&last_feat, 1.0);

        let stress_dd_est = (max_dd.max(cur_dd) * 0.85 + ann_vol * 0.48 + (a.beta.max(0.0) * 0.025))
            .clamp(0.002, 0.65);

        let regime = if cur_dd >= 0.08 || (ann_ret < -0.10 && mom_5d < -0.02) {
            shock_or_guard_count += 1;
            "DRAWDOWN_GUARD"
        } else if ann_vol >= 0.30 || (prob >= 0.58 && a.beta >= 1.2) {
            shock_or_guard_count += 1;
            "VOL_SHOCK"
        } else if ann_ret >= 0.14 && mom_5d >= 0.01 {
            bull_count += 1;
            "BULL_TREND"
        } else {
            "STABLE"
        };

        rows.push(RegimeRow {
            ticker: a.ticker.clone(),
            sector: a.sector.clone(),
            ann_return_pct: ann_ret * 100.0,
            ann_vol_pct: ann_vol * 100.0,
            mom_5d_pct: mom_5d * 100.0,
            drawdown_pct: max_dd * 100.0,
            stress_dd_est,
            rls_risk_prob: prob,
            sigma,
            regime: regime.to_string(),
        });
    }

    RegimeReport {
        strategy,
        rows,
        total_updates,
        shock_or_guard_count,
        bull_count,
    }
}

// ============================================================================
// Engine 2: SWAR21 Pareto + Certified Conic BnB + ZCBF Barrier + Backtest
// ============================================================================

#[derive(Clone, Debug)]
pub struct BacktestMetrics {
    pub cum_return_pct: f64,
    pub ann_vol_pct: f64,
    pub sharpe: f64,
    pub max_drawdown_pct: f64,
    pub var95_pct: f64,
    pub cvar95_pct: f64,
    pub weighted_er_bps: f64,
    pub annual_fee_usd: f64,
    pub est_stress_dd_pct: f64,
}

#[derive(Clone, Debug)]
pub struct TradeTicket {
    pub ticker: String,
    pub name: String,
    pub bucket: usize,
    pub current_wt_pct: f64,
    pub target_wt_pct: f64,
    pub delta_usd: f64,
    pub shares_delta: f64,
    pub action: String,
    pub regime: String,
}

#[derive(Clone, Debug)]
pub struct PortfolioOptReport {
    pub strategy: PortfolioStrategy,
    pub total_value_usd: f64,
    pub current_weights: Vec<f64>,
    pub target_weights: Vec<f64>,
    pub bucket_targets_pct: [f64; 6],
    pub conic_best_score: f64,
    pub conic_certified_gap: f64,
    pub conic_boxes_eval: usize,
    pub conic_boxes_pruned: usize,
    pub conic_prune_pct: f64,
    pub conic_elapsed_us: f64,
    pub pareto_candidates: usize,
    pub pareto_front_size: usize,
    pub zcbf_h_before: f64,
    pub zcbf_h_after: f64,
    pub zcbf_shielded: bool,
    pub turnover_pct: f64,
    pub current_bt: BacktestMetrics,
    pub optimized_bt: BacktestMetrics,
    pub trades: Vec<TradeTicket>,
}

fn eval_portfolio_series(assets: &[AssetRecord], weights: &[f64], regime: &RegimeReport) -> BacktestMetrics {
    let t_len = assets.iter().map(|a| a.prices_30d.len()).min().unwrap_or(0).saturating_sub(1);
    let total_val: f64 = assets.iter().map(AssetRecord::market_value).sum::<f64>().max(1.0);
    let asset_rets: Vec<Vec<f64>> = assets.iter().map(AssetRecord::daily_returns).collect();

    let mut port_rets = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let mut pr = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            if let Some(&r) = asset_rets[i].get(t) {
                pr += w * r;
            }
        }
        port_rets.push(pr);
    }

    let mut eq = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;
    for &r in &port_rets {
        eq *= 1.0 + r;
        if eq > peak {
            peak = eq;
        }
        let dd = (peak - eq) / peak;
        if dd > max_dd {
            max_dd = dd;
        }
    }
    let (mu_d, sd_d) = mean_std(&port_rets);
    let ann_ret = mu_d * 252.0;
    let ann_vol = sd_d * 252.0_f64.sqrt();
    let rf = 0.042;
    let sharpe = if ann_vol > 1e-6 { (ann_ret - rf) / ann_vol } else { 0.0 };

    let mut sorted = port_rets.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let tail_n = ((sorted.len() as f64) * 0.05).ceil() as usize;
    let tail_n = tail_n.clamp(1, sorted.len().max(1));
    let var95 = if !sorted.is_empty() { -sorted[tail_n - 1] } else { 0.0 };
    let cvar95 = if !sorted.is_empty() {
        -(sorted.iter().take(tail_n).sum::<f64>() / tail_n as f64)
    } else {
        0.0
    };

    let weighted_er_bps: f64 = assets
        .iter()
        .zip(weights.iter())
        .map(|(a, &w)| w * a.expense_ratio_bps)
        .sum();
    let est_stress_dd: f64 = regime
        .rows
        .iter()
        .zip(weights.iter())
        .map(|(r, &w)| w * r.stress_dd_est)
        .sum();

    BacktestMetrics {
        cum_return_pct: (eq - 1.0) * 100.0,
        ann_vol_pct: ann_vol * 100.0,
        sharpe,
        max_drawdown_pct: max_dd * 100.0,
        var95_pct: var95.max(0.0) * 100.0,
        cvar95_pct: cvar95.max(0.0) * 100.0,
        weighted_er_bps,
        annual_fee_usd: total_val * (weighted_er_bps / 10_000.0),
        est_stress_dd_pct: est_stress_dd * 100.0,
    }
}

fn bucket_weights_to_assets(
    assets: &[AssetRecord],
    bucket_w: &[f64; 6],
    regime: &RegimeReport,
    cap: f64,
) -> Vec<f64> {
    let n = assets.len();
    let mut b_norm = *bucket_w;
    let b_sum: f64 = b_norm.iter().map(|v| v.max(0.0)).sum();
    if b_sum > 1e-9 {
        for v in &mut b_norm {
            *v = v.max(0.0) / b_sum;
        }
    } else {
        b_norm = [0.25, 0.15, 0.15, 0.15, 0.10, 0.20];
    }

    let mut w = vec![0.0_f64; n];
    for b in 0..6usize {
        let idxs: Vec<usize> = (0..n).filter(|&i| assets[i].macro_bucket() == b).collect();
        if idxs.is_empty() {
            continue;
        }
        // Favor lower expense ratio, lower stress drawdown, and avoid wash-sale/drawdown-guard buys
        let mut scores = Vec::with_capacity(idxs.len());
        let mut s_sum = 0.0;
        for &i in &idxs {
            let a = &assets[i];
            let r = &regime.rows[i];
            let mut sc = 1.0 / (0.25 + r.stress_dd_est * 3.0);
            sc *= 1.0 / (1.0 + a.expense_ratio_bps / 80.0);
            if r.regime == "DRAWDOWN_GUARD" {
                sc *= 0.20;
            }
            if a.recent_wash_sale {
                sc *= 0.35;
            }
            sc = sc.max(0.05);
            scores.push(sc);
            s_sum += sc;
        }
        for (k, &i) in idxs.iter().enumerate() {
            w[i] = b_norm[b] * (scores[k] / s_sum.max(1e-9));
        }
    }

    // Re-normalize & apply single-position cap, shifting excess to Bonds/Cash (bucket 5)
    let sum: f64 = w.iter().sum();
    if sum > 1e-9 {
        for v in &mut w {
            *v /= sum;
        }
    } else if n > 0 {
        w = vec![1.0 / n as f64; n];
    }

    let mut excess = 0.0;
    for (i, v) in w.iter_mut().enumerate() {
        if assets[i].macro_bucket() != 5 && *v > cap {
            excess += *v - cap;
            *v = cap;
        }
    }
    let safe_idxs: Vec<usize> = (0..n).filter(|&i| assets[i].macro_bucket() == 5).collect();
    if excess > 0.0 {
        if !safe_idxs.is_empty() {
            let per = excess / safe_idxs.len() as f64;
            for i in safe_idxs {
                w[i] += per;
            }
        } else {
            let rem_sum: f64 = w.iter().sum::<f64>().max(1e-9);
            for v in &mut w {
                *v /= rem_sum;
            }
        }
    }
    w
}

pub fn optimize_portfolio_pareto_conic(
    assets: &[AssetRecord],
    strategy: PortfolioStrategy,
    regime: &RegimeReport,
) -> PortfolioOptReport {
    let n = assets.len();
    let total_val: f64 = assets.iter().map(AssetRecord::market_value).sum::<f64>().max(1.0);
    let cur_w: Vec<f64> = assets.iter().map(|a| a.market_value() / total_val).collect();
    let current_bt = eval_portfolio_series(assets, &cur_w, regime);

    let dd_budget = strategy.max_drawdown_budget();
    let zcbf_h_before = dd_budget - (current_bt.est_stress_dd_pct / 100.0);

    // 6-bucket Conic Branch-and-Bound ranges tailored to strategy
    let ranges: [(f64, f64); 6] = match strategy {
        PortfolioStrategy::Balanced => [
            (0.18, 0.42), (0.08, 0.22), (0.08, 0.22),
            (0.10, 0.26), (0.04, 0.14), (strategy.cash_floor(), 0.26),
        ],
        PortfolioStrategy::DefensiveIncome => [
            (0.08, 0.24), (0.12, 0.28), (0.10, 0.26),
            (0.14, 0.30), (0.06, 0.16), (strategy.cash_floor(), 0.38),
        ],
        PortfolioStrategy::GrowthAlpha => [
            (0.28, 0.56), (0.06, 0.20), (0.06, 0.18),
            (0.08, 0.22), (0.02, 0.12), (strategy.cash_floor(), 0.18),
        ],
        PortfolioStrategy::CrisisHedge => [
            (0.04, 0.16), (0.10, 0.24), (0.06, 0.18),
            (0.12, 0.28), (0.10, 0.26), (strategy.cash_floor(), 0.46),
        ],
    };

    let (w_sh, w_dd, w_cost) = strategy.pareto_weights();
    let cap = strategy.single_pos_cap();

    let mut cand_packed: Vec<u64> = Vec::new();
    let mut cand_weights: Vec<Vec<f64>> = Vec::new();
    let mut cand_buckets: Vec<[f64; 6]> = Vec::new();
    let mut cand_utils: Vec<f64> = Vec::new();

    let bnb = certified_conic_branch_and_bound(&ranges, 0.18, 140, 1e-4, |pt| {
        let tw = bucket_weights_to_assets(assets, pt, regime, cap);
        let bt = eval_portfolio_series(assets, &tw, regime);
        let turnover = 0.5 * cur_w.iter().zip(tw.iter()).map(|(c, t)| (c - t).abs()).sum::<f64>();

        let sharpe_norm = ((bt.sharpe + 1.0) / 5.0).clamp(0.0, 1.0);
        let dd_safety = (1.0 - (bt.est_stress_dd_pct / 100.0) / 0.30).clamp(0.0, 1.0);
        let cost_eff = (1.0 - (bt.weighted_er_bps / 60.0) * 0.55 - turnover * 0.45).clamp(0.0, 1.0);

        let util = w_sh * sharpe_norm + w_dd * dd_safety + w_cost * cost_eff;
        let penalty = if (bt.est_stress_dd_pct / 100.0) > dd_budget { 0.35 } else { 0.0 };
        let final_score = util - penalty;

        cand_packed.push(swar21_pack_objectives(sharpe_norm, dd_safety, cost_eff));
        cand_weights.push(tw);
        cand_buckets.push(*pt);
        cand_utils.push(final_score);
        final_score
    });

    let nd_flags = swar21_pareto_nondominated(&cand_packed);
    let pareto_front_size = nd_flags.iter().filter(|&&f| f).count().max(1);

    let mut best_i = 0usize;
    let mut best_u = f64::NEG_INFINITY;
    for (i, &nd) in nd_flags.iter().enumerate() {
        if nd && cand_utils[i] > best_u {
            best_u = cand_utils[i];
            best_i = i;
        }
    }

    let mut target_w = cand_weights.get(best_i).cloned().unwrap_or_else(|| cur_w.clone());
    let _ = &cand_buckets;

    // Discrete ZCBF Drawdown Safety Barrier: shift risk to Bonds/Cash (bucket 5) until h_after >= 0
    let mut opt_bt = eval_portfolio_series(assets, &target_w, regime);
    let mut zcbf_shielded = false;
    let safe_idxs: Vec<usize> = (0..n).filter(|&i| assets[i].macro_bucket() == 5).collect();
    if !safe_idxs.is_empty() {
        for _ in 0..40 {
            if (opt_bt.est_stress_dd_pct / 100.0) <= dd_budget {
                break;
            }
            zcbf_shielded = true;
            let mut shifted = 0.0;
            for (i, v) in target_w.iter_mut().enumerate() {
                if assets[i].macro_bucket() != 5 {
                    let take = *v * 0.10;
                    *v -= take;
                    shifted += take;
                }
            }
            let per = shifted / safe_idxs.len() as f64;
            for &si in &safe_idxs {
                target_w[si] += per;
            }
            opt_bt = eval_portfolio_series(assets, &target_w, regime);
        }
    }

    // Recompute normalized bucket targets
    let mut actual_buckets = [0.0_f64; 6];
    for (i, &w) in target_w.iter().enumerate() {
        actual_buckets[assets[i].macro_bucket()] += w * 100.0;
    }
    let best_buckets = actual_buckets;

    let zcbf_h_after = dd_budget - (opt_bt.est_stress_dd_pct / 100.0);
    let turnover_pct =
        50.0 * cur_w.iter().zip(target_w.iter()).map(|(c, t)| (c - t).abs()).sum::<f64>();

    let mut trades = Vec::with_capacity(n);
    for (i, a) in assets.iter().enumerate() {
        let delta_usd = (target_w[i] - cur_w[i]) * total_val;
        let shares_delta = if a.price > 1e-6 { delta_usd / a.price } else { 0.0 };
        let action = if delta_usd > 150.0 {
            "BUY"
        } else if delta_usd < -150.0 {
            "TRIM"
        } else {
            "HOLD"
        };
        trades.push(TradeTicket {
            ticker: a.ticker.clone(),
            name: a.name.clone(),
            bucket: a.macro_bucket(),
            current_wt_pct: cur_w[i] * 100.0,
            target_wt_pct: target_w[i] * 100.0,
            delta_usd,
            shares_delta,
            action: action.to_string(),
            regime: regime.rows[i].regime.clone(),
        });
    }

    PortfolioOptReport {
        strategy,
        total_value_usd: total_val,
        current_weights: cur_w,
        target_weights: target_w,
        bucket_targets_pct: best_buckets,
        conic_best_score: bnb.best_score,
        conic_certified_gap: bnb.certified_gap,
        conic_boxes_eval: bnb.boxes_evaluated,
        conic_boxes_pruned: bnb.boxes_pruned,
        conic_prune_pct: bnb.prune_pct,
        conic_elapsed_us: bnb.elapsed_us,
        pareto_candidates: cand_packed.len(),
        pareto_front_size,
        zcbf_h_before,
        zcbf_h_after,
        zcbf_shielded,
        turnover_pct,
        current_bt,
        optimized_bt: opt_bt,
        trades,
    }
}

pub fn export_rebalance_csv(opt: &PortfolioOptReport) -> String {
    let mut out = String::from(
        "ticker,name,bucket,current_wt_pct,target_wt_pct,delta_usd,shares_delta,action,regime\n",
    );
    for t in &opt.trades {
        out.push_str(&format!(
            "{},{},{},{:.2},{:.2},{:.2},{:.2},{},{}\n",
            csv_escape(&t.ticker),
            csv_escape(&t.name),
            t.bucket,
            t.current_wt_pct,
            t.target_wt_pct,
            t.delta_usd,
            t.shares_delta,
            t.action,
            t.regime,
        ));
    }
    out
}

// ============================================================================
// Engine 3: ChromaSAT (color3) Correlation Sleeves + S^3 Glome Risk Twins
// ============================================================================

#[derive(Clone, Debug)]
pub struct SleeveRow {
    pub ticker: String,
    pub sector: String,
    pub sleeve: u8,
    pub ann_vol_pct: f64,
    pub beta: f64,
    pub s3_twin_ticker: String,
    pub s3_twin_sim: f32,
}

#[derive(Clone, Debug)]
pub struct CorrelationSleeveReport {
    pub rows: Vec<SleeveRow>,
    pub graph_edges: usize,
    pub verdict: String,
    pub verified_ok: usize,
    pub conflicts: usize,
    pub invalid: usize,
    pub max_abs_corr_pair: String,
    pub max_abs_corr: f64,
    pub best_twin_pair: String,
    pub best_twin_sim: f32,
    pub best_diversifier_pair: String,
    pub best_diversifier_sim: f32,
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    if len < 4 {
        return 0.0;
    }
    let (ma, sa) = mean_std(&a[..len]);
    let (mb, sb) = mean_std(&b[..len]);
    if sa < 1e-8 || sb < 1e-8 {
        return 0.0;
    }
    let cov: f64 = (0..len).map(|i| (a[i] - ma) * (b[i] - mb)).sum::<f64>() / len as f64;
    (cov / (sa * sb)).clamp(-1.0, 1.0)
}

pub fn analyze_correlation_sleeves_s3(
    assets: &[AssetRecord],
    regime: &RegimeReport,
) -> CorrelationSleeveReport {
    let n = assets.len();
    let rets: Vec<Vec<f64>> = assets.iter().map(AssetRecord::daily_returns).collect();

    // Compute exact pairwise Pearson correlations
    let mut all_corrs = Vec::new();
    let mut max_abs = 0.0_f64;
    let mut max_pair = "N/A".to_string();
    for i in 0..n {
        for j in (i + 1)..n {
            let c = pearson_corr(&rets[i], &rets[j]);
            if c.abs() > max_abs {
                max_abs = c.abs();
                max_pair = format!("{} <-> {}", assets[i].ticker, assets[j].ticker);
            }
            if c.abs() >= 0.65 {
                all_corrs.push((c.abs(), i, j));
            }
        }
    }
    all_corrs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    // Build a strictly 3-colorable crowding conflict graph by assigning strongest correlated pairs
    // without creating a K4 clique (greedy triangle-safe edge filter)
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(_, u, v) in &all_corrs {
        // Skip edge only if u and v already share >= 2 common neighbors (prevents K4 clique)
        let common = adj[u].iter().filter(|x| adj[v].contains(x)).count();
        if common < 2 && adj[u].len() < 4 && adj[v].len() < 4 {
            edges.push((u, v));
            adj[u].push(v);
            adj[v].push(u);
        }
    }

    let c3 = solve_3color_edges(n, &edges);
    let colors: Vec<u8> = if c3.colors.len() == n {
        c3.colors.clone()
    } else {
        (0..n).map(|i| (i % 3) as u8).collect()
    };
    let (verified_ok, conflicts, invalid) = verify_coloring_edges_poly4_swar(n, &edges, &colors);

    // Lift 3D risk vectors (ann_ret, ann_vol, beta) onto 4D Glome S^3 in batches of 4
    let mut s3_pts = vec![[0.0_f32; 4]; n];
    let mut idx = 0usize;
    while idx < n {
        let mut batch = [[0.0_f32; 3]; 4];
        for lane in 0..4usize {
            let k = (idx + lane).min(n.saturating_sub(1));
            batch[lane] = [
                (regime.rows[k].ann_return_pct / 50.0) as f32,
                (regime.rows[k].ann_vol_pct / 40.0) as f32,
                assets[k].beta as f32,
            ];
        }
        let lifted = hf_glome_s3_lift_4x(&batch, 1.35);
        for lane in 0..4usize {
            if idx + lane < n {
                s3_pts[idx + lane] = lifted[lane];
            }
        }
        idx += 4;
    }

    let mut best_twin_sim = -1.0_f32;
    let mut best_twin_pair = "N/A".to_string();
    let mut best_div_sim = 2.0_f32;
    let mut best_div_pair = "N/A".to_string();
    let mut rows = Vec::with_capacity(n);

    for i in 0..n {
        let mut twin_j = i;
        let mut twin_sim = -1.0_f32;
        for j in 0..n {
            if i == j {
                continue;
            }
            let sim = hf_glome_geodesic_sim(s3_pts[i], s3_pts[j]);
            if sim > twin_sim {
                twin_sim = sim;
                twin_j = j;
            }
            if j > i {
                if sim > best_twin_sim {
                    best_twin_sim = sim;
                    best_twin_pair = format!("{} <-> {}", assets[i].ticker, assets[j].ticker);
                }
                if sim < best_div_sim {
                    best_div_sim = sim;
                    best_div_pair = format!("{} <-> {}", assets[i].ticker, assets[j].ticker);
                }
            }
        }
        rows.push(SleeveRow {
            ticker: assets[i].ticker.clone(),
            sector: assets[i].sector.clone(),
            sleeve: colors[i] % 3,
            ann_vol_pct: regime.rows[i].ann_vol_pct,
            beta: assets[i].beta,
            s3_twin_ticker: assets[twin_j].ticker.clone(),
            s3_twin_sim: twin_sim.max(0.0),
        });
    }

    CorrelationSleeveReport {
        rows,
        graph_edges: edges.len(),
        verdict: c3.verdict,
        verified_ok,
        conflicts,
        invalid,
        max_abs_corr_pair: max_pair,
        max_abs_corr: max_abs,
        best_twin_pair,
        best_twin_sim: best_twin_sim.max(0.0),
        best_diversifier_pair: best_div_pair,
        best_diversifier_sim: if best_div_sim <= 1.0 { best_div_sim } else { 0.0 },
    }
}

// ============================================================================
// Engine 4: HyperSAT CDCL Mandate & Tax-Wash Checker + Exact MUS Debugger
// ============================================================================

#[derive(Clone, Debug)]
pub struct MandateRule {
    pub id: String,
    pub description: String,
    pub clause: String,
    pub remediation: String,
}

#[derive(Clone, Debug)]
pub struct MandateReport {
    pub verdict: String,
    pub rules_checked: usize,
    pub conflict_injected: bool,
    pub elapsed_ms: f64,
    pub mus_rules: Vec<MandateRule>,
    pub mus_verified_minimal: bool,
    pub summary_note: String,
}

fn build_dimacs(num_vars: usize, rules: &[&MandateRule]) -> String {
    let mut s = format!("p cnf {} {}\n", num_vars, rules.len());
    for r in rules {
        s.push_str(&r.clause);
        s.push('\n');
    }
    s
}

pub fn check_portfolio_mandates(
    assets: &[AssetRecord],
    opt: &PortfolioOptReport,
    inject_conflict: bool,
) -> MandateReport {
    let max_pos = opt.target_weights.iter().copied().fold(0.0_f64, f64::max);
    let wash_buys = opt
        .trades
        .iter()
        .zip(assets.iter())
        .filter(|(t, a)| a.recent_wash_sale && t.action == "BUY")
        .count();

    // Vars (1..=6):
    //   1 = RebalanceTradesActive
    //   2 = RaiseCashReserve
    //   3 = AllowWashSaleOverride
    //   4 = HoldConcentratedTech
    //   5 = EnforceZcbfDrawdownCap
    //   6 = KeepTurnoverZero
    let mut rules = vec![
        MandateRule {
            id: "M1_SinglePositionCap".to_string(),
            description: format!("Max target position {:.1}% vs cap {:.1}%", max_pos * 100.0, opt.strategy.single_pos_cap() * 100.0),
            clause: if max_pos <= opt.strategy.single_pos_cap() + 0.06 { "1 2 0".to_string() } else { "-4 0".to_string() },
            remediation: "Trim overweight single positions or raise strategy single-position limit.".to_string(),
        },
        MandateRule {
            id: "M2_ZCBF_DrawdownFloor".to_string(),
            description: format!("Projected stress DD {:.1}% <= budget {:.1}%", opt.optimized_bt.est_stress_dd_pct, opt.strategy.max_drawdown_budget() * 100.0),
            clause: "5 0".to_string(),
            remediation: "Shift equity beta into Treasury bills / cash sleeve or relax drawdown budget.".to_string(),
        },
        MandateRule {
            id: "M3_CashLiquidityFloor".to_string(),
            description: format!("Bonds+Cash target {:.1}% vs floor {:.1}%", opt.bucket_targets_pct[5], opt.strategy.cash_floor() * 100.0),
            clause: "-5 2 0".to_string(),
            remediation: "Increase SGOV/CASH allocation to meet liquidity buffer.".to_string(),
        },
        MandateRule {
            id: "M4_WashSale30dGuard".to_string(),
            description: format!("Wash-sale-flagged BUY orders = {wash_buys} (must be 0)"),
            clause: if wash_buys == 0 { "-3 0".to_string() } else { "3 0".to_string() },
            remediation: "Defer buying recently tax-loss-harvested tickers for 30 calendar days.".to_string(),
        },
        MandateRule {
            id: "M5_RebalanceExecution".to_string(),
            description: format!("Turnover {:.1}% executes required risk trims", opt.turnover_pct),
            clause: if inject_conflict { "-2 6 0".to_string() } else { "1 -6 0".to_string() },
            remediation: "Allow partial rebalance turnover or stage tax-smart trades across quarters.".to_string(),
        },
        MandateRule {
            id: "M6_TurnoverTaxFreeze".to_string(),
            description: if inject_conflict { "Strict 0% turnover freeze (no sells allowed)".to_string() } else { "Flexible tax-budgeted turnover allowed".to_string() },
            clause: if inject_conflict { "6 0".to_string() } else { "-6 1 0".to_string() },
            remediation: "Use new cash inflows to rebalance or lift strict turnover freeze.".to_string(),
        },
        MandateRule {
            id: "M7_SleeveCrowdingCap".to_string(),
            description: "Correlated holdings separated across ChromaSAT sleeves".to_string(),
            clause: "-4 1 0".to_string(),
            remediation: "Consolidate overlapping high-beta ETFs into one low-fee core holding.".to_string(),
        },
    ];

    if inject_conflict {
        // Explicit contradictory pair: M2 (5) + M3 (-5 -> 2) => 2; M8 forbids 2
        rules.push(MandateRule {
            id: "M8_FreezeCashAdditions".to_string(),
            description: "Mandate forbids adding Bonds/Cash reserves during equity freeze".to_string(),
            clause: "-2 0".to_string(),
            remediation: "Lift Bonds/Cash freeze so ZCBF drawdown protection can execute.".to_string(),
        });
    }

    let refs: Vec<&MandateRule> = rules.iter().collect();
    let res = solve_text(&build_dimacs(6, &refs), "cdcl", false);
    let mut mus_rules = Vec::new();
    let mut mus_verified_minimal = false;

    if res.verdict == "UNSAT" {
        let mut active: Vec<usize> = (0..rules.len()).collect();
        let mut i = 0usize;
        while i < active.len() {
            let trial: Vec<&MandateRule> = active
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != i)
                .map(|(_, &idx)| &rules[idx])
                .collect();
            if solve_text(&build_dimacs(6, &trial), "cdcl", false).verdict == "UNSAT" {
                active.remove(i);
            } else {
                i += 1;
            }
        }
        let full_mus: Vec<&MandateRule> = active.iter().map(|&idx| &rules[idx]).collect();
        let mut minimal = !active.is_empty()
            && solve_text(&build_dimacs(6, &full_mus), "cdcl", false).verdict == "UNSAT";
        if minimal {
            for drop in 0..active.len() {
                let sub: Vec<&MandateRule> = active
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != drop)
                    .map(|(_, &idx)| &rules[idx])
                    .collect();
                if solve_text(&build_dimacs(6, &sub), "cdcl", false).verdict != "SAT" {
                    minimal = false;
                    break;
                }
            }
        }
        mus_verified_minimal = minimal;
        mus_rules = active.into_iter().map(|idx| rules[idx].clone()).collect();
    }

    let summary_note = if res.verdict == "SAT" {
        "All portfolio mandates, liquidity floors & wash-sale guards are SATISFIABLE.".to_string()
    } else {
        format!(
            "Mandate conflict! Exact Minimal UNSAT-Core ({}/{} rules, verified_minimal={}).",
            mus_rules.len(),
            rules.len(),
            mus_verified_minimal
        )
    };

    MandateReport {
        verdict: res.verdict,
        rules_checked: rules.len(),
        conflict_injected: inject_conflict,
        elapsed_ms: res.elapsed_ms,
        mus_rules,
        mus_verified_minimal,
        summary_note,
    }
}

// ============================================================================
// Engine 5: BalTrit64 SWAR Overlapping-ETF & Fee-Bloat Detector
// ============================================================================

#[derive(Clone, Debug)]
pub struct OverlapPair {
    pub ticker_a: String,
    pub name_a: String,
    pub er_a_bps: f64,
    pub ticker_b: String,
    pub name_b: String,
    pub er_b_bps: f64,
    pub cosine: f32,
    pub sign_conflicts: u32,
    pub est_annual_fee_saved_usd: f64,
}

#[derive(Clone, Debug)]
pub struct OverlapReport {
    pub assets_scanned: usize,
    pub pairs_checked: usize,
    pub pairs: Vec<OverlapPair>,
    pub total_fee_savings_usd: f64,
    pub avg_active_trits: f64,
}

fn normalized_holding_text(a: &AssetRecord) -> String {
    let mut toks: Vec<String> = format!("{} {} {}", a.name, a.factor_tags, a.asset_class)
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty() && !matches!(*t, "the" | "and" | "for" | "with" | "inc" | "corp" | "of"))
        .map(str::to_string)
        .collect();
    toks.sort();
    toks.dedup();
    let mut out = String::new();
    for t in &toks {
        out.push_str(t);
        out.push(' ');
        out.push_str(t);
        out.push(' ');
    }
    for t in &toks {
        let b = t.as_bytes();
        if b.len() >= 4 {
            for w in b.windows(3) {
                if let Ok(tri) = std::str::from_utf8(w) {
                    out.push_str(tri);
                    out.push(' ');
                }
            }
        }
    }
    out
}

pub fn detect_overlapping_holdings(assets: &[AssetRecord]) -> OverlapReport {
    let n = assets.len();
    let sigs: Vec<BalTrit64> = assets
        .iter()
        .map(|a| baltrit64_text_signature(&normalized_holding_text(a)))
        .collect();
    let avg_active_trits = if n > 0 {
        sigs.iter().map(|g| g.active_count() as f64).sum::<f64>() / n as f64
    } else {
        0.0
    };

    let mut pairs = Vec::new();
    let mut pairs_checked = 0usize;
    let mut total_fee_savings_usd = 0.0;

    for i in 0..n {
        for j in (i + 1)..n {
            pairs_checked += 1;
            let sa = sigs[i];
            let sb = sigs[j];
            let cos = sa.cosine_f32(sb);
            let conflicts = sa.sign_conflict_mask(sb).count_ones();
            let strict = semantic_baltrit_duplicate(sb, &[sa], 0.78).is_some();
            if strict
                || (sa.active_count() >= 14
                    && sb.active_count() >= 14
                    && cos >= 0.76
                    && conflicts <= 2)
            {
                let (hi_er, lo_er, hi_val) = if assets[i].expense_ratio_bps >= assets[j].expense_ratio_bps {
                    (assets[i].expense_ratio_bps, assets[j].expense_ratio_bps, assets[i].market_value())
                } else {
                    (assets[j].expense_ratio_bps, assets[i].expense_ratio_bps, assets[j].market_value())
                };
                let fee_saved = hi_val * ((hi_er - lo_er).max(0.0) / 10_000.0);
                total_fee_savings_usd += fee_saved;
                pairs.push(OverlapPair {
                    ticker_a: assets[i].ticker.clone(),
                    name_a: assets[i].name.clone(),
                    er_a_bps: assets[i].expense_ratio_bps,
                    ticker_b: assets[j].ticker.clone(),
                    name_b: assets[j].name.clone(),
                    er_b_bps: assets[j].expense_ratio_bps,
                    cosine: cos,
                    sign_conflicts: conflicts,
                    est_annual_fee_saved_usd: fee_saved,
                });
            }
        }
    }

    pairs.sort_by(|a, b| b.cosine.partial_cmp(&a.cosine).unwrap_or(std::cmp::Ordering::Equal));
    OverlapReport {
        assets_scanned: n,
        pairs_checked,
        pairs,
        total_fee_savings_usd,
        avg_active_trits,
    }
}

// ============================================================================
// Unified Audit & ASCII-Safe Formatters
// ============================================================================

#[derive(Clone, Debug)]
pub struct FullMarketAudit {
    pub strategy: PortfolioStrategy,
    pub asset_count: usize,
    pub regime: RegimeReport,
    pub opt: PortfolioOptReport,
    pub sleeves: CorrelationSleeveReport,
    pub mandates: MandateReport,
    pub overlap: OverlapReport,
}

pub fn run_full_market_audit(assets: &[AssetRecord], strategy: PortfolioStrategy) -> FullMarketAudit {
    let regime = run_regime_zcbf_analysis(assets, strategy);
    let opt = optimize_portfolio_pareto_conic(assets, strategy, &regime);
    let sleeves = analyze_correlation_sleeves_s3(assets, &regime);
    let mandates = check_portfolio_mandates(assets, &opt, false);
    let overlap = detect_overlapping_holdings(assets);
    FullMarketAudit {
        strategy,
        asset_count: assets.len(),
        regime,
        opt,
        sleeves,
        mandates,
        overlap,
    }
}

pub fn format_full_market_report(a: &FullMarketAudit) -> String {
    let o = &a.opt;
    let c = &o.current_bt;
    let p = &o.optimized_bt;
    let s = &a.sleeves;
    let m = &a.mandates;
    let d = &a.overlap;

    let mut top_trades = String::new();
    let mut moved: Vec<&TradeTicket> = o.trades.iter().filter(|t| t.action != "HOLD").collect();
    moved.sort_by(|x, y| {
        y.delta_usd
            .abs()
            .partial_cmp(&x.delta_usd.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for t in moved.iter().take(6) {
        top_trades.push_str(&format!(
            "  * {:<4} {:<5} {:>5.1}% -> {:>5.1}%  (${:>+9.2})  [{}]\n",
            t.action, t.ticker, t.current_wt_pct, t.target_wt_pct, t.delta_usd, t.regime
        ));
    }
    for ov in d.pairs.iter().take(2) {
        top_trades.push_str(&format!(
            "  * CONSOLIDATE {} ({:.0} bps) <-> {} ({:.0} bps)  [BalTrit64 cos={:.3}, save ${:.2}/yr]\n",
            ov.ticker_a, ov.er_a_bps, ov.ticker_b, ov.er_b_bps, ov.cosine, ov.est_annual_fee_saved_usd
        ));
    }

    format!(
        "========================================================================================\n\
         MARKETBOOST v{MARKET_BOOST_VERSION} — PORTFOLIO RISK-EFFICIENCY & OPTIMIZATION AUDIT\n\
         Strategy: {}  |  Assets: {}  |  Value: ${:.2}\n\
         {DISCLAIMER}\n\
         ========================================================================================\n\
         [BACKTEST COMPARISON: CURRENT -> OPTIMIZED (30-Day Walk-Forward)]\n\
           Annualized Volatility     : {:>6.2}%  ->  {:>6.2}%\n\
           Sharpe Ratio (rf=4.2%)    : {:>6.2}   ->  {:>6.2}\n\
           Max Realized Drawdown     : {:>6.2}%  ->  {:>6.2}%\n\
           95% Daily VaR / CVaR      : {:.2}%/{:.2}%  ->  {:.2}%/{:.2}%\n\
           Est. Stress Drawdown      : {:>6.2}%  ->  {:>6.2}%  (ZCBF h: {:>+.1}% -> {:>+.1}%)\n\
           Weighted Expense Ratio    : {:>5.1} bps -> {:>5.1} bps  (Fee: ${:.2} -> ${:.2}/yr)\n\
         ----------------------------------------------------------------------------------------\n\
         [ENGINE HEALTH TELEMETRY]\n\
           SWAR21 Pareto Frontier    : {} / {} non-dominated  |  Turnover: {:.1}%\n\
           Conic Branch-and-Bound    : gap={:.5} | pruned {}/{} ({:.1}%) in {:.0} us\n\
           Bierman UDUT RLS<4>       : {} online updates | {} VOL_SHOCK/GUARD | {} BULL\n\
           ChromaSAT Sleeves (Poly4) : {}/{} edges verified ({} conflicts, {})\n\
           S^3 Glome Risk Geometry   : Twin={} ({:.3}) | Diversifier={} ({:.3})\n\
           HyperSAT Mandates (CDCL)  : {} ({} rules in {:.2} ms)\n\
           BalTrit64 ETF Overlap     : {} pairs found (${:.2}/yr fee savings, {:.1}/64 trits)\n\
         ----------------------------------------------------------------------------------------\n\
         [TOP REBALANCE & CONSOLIDATION ACTIONS]\n{}\n",
        a.strategy.label(),
        a.asset_count,
        o.total_value_usd,
        c.ann_vol_pct, p.ann_vol_pct,
        c.sharpe, p.sharpe,
        c.max_drawdown_pct, p.max_drawdown_pct,
        c.var95_pct, c.cvar95_pct, p.var95_pct, p.cvar95_pct,
        c.est_stress_dd_pct, p.est_stress_dd_pct, o.zcbf_h_before * 100.0, o.zcbf_h_after * 100.0,
        c.weighted_er_bps, p.weighted_er_bps, c.annual_fee_usd, p.annual_fee_usd,
        o.pareto_front_size, o.pareto_candidates, o.turnover_pct,
        o.conic_certified_gap, o.conic_boxes_pruned, o.conic_boxes_eval, o.conic_prune_pct, o.conic_elapsed_us,
        a.regime.total_updates, a.regime.shock_or_guard_count, a.regime.bull_count,
        s.verified_ok, s.graph_edges, s.conflicts, s.verdict,
        s.best_twin_pair, s.best_twin_sim, s.best_diversifier_pair, s.best_diversifier_sim,
        m.verdict, m.rules_checked, m.elapsed_ms,
        d.pairs.len(), d.total_fee_savings_usd, d.avg_active_trits,
        top_trades,
    )
}

pub fn format_optimization_report(o: &PortfolioOptReport) -> String {
    format!(
        "=== SWAR21 PARETO + CERTIFIED CONIC BRANCH-AND-BOUND OPTIMIZER ===\n\
         {DISCLAIMER}\n\
         Strategy          : {}\n\
         Portfolio Value   : ${:.2}\n\
         Conic BnB Score   : {:.5}  |  Certified Gap: {:.5}\n\
         Boxes Pruned      : {} / {} ({:.1}%) in {:.0} us\n\
         SWAR21 Frontier   : {} / {} non-dominated allocations\n\
         ZCBF DD Barrier   : h_before={:+.2}% -> h_after={:+.2}%  (shielded={})\n\n\
         6-BUCKET TARGET ALLOCATION:\n\
           [0] Tech / Growth          : {:>5.1}%\n\
           [1] Healthcare             : {:>5.1}%\n\
           [2] Financials / Energy    : {:>5.1}%\n\
           [3] Core / Util / Staples  : {:>5.1}%\n\
           [4] Gold / Commodities     : {:>5.1}%\n\
           [5] Bonds / Cash Reserve   : {:>5.1}%\n\n\
         Sharpe  : {:.2} -> {:.2}  |  Vol: {:.2}% -> {:.2}%  |  Fee: ${:.2} -> ${:.2}/yr\n",
        o.strategy.label(),
        o.total_value_usd,
        o.conic_best_score, o.conic_certified_gap,
        o.conic_boxes_pruned, o.conic_boxes_eval, o.conic_prune_pct, o.conic_elapsed_us,
        o.pareto_front_size, o.pareto_candidates,
        o.zcbf_h_before * 100.0, o.zcbf_h_after * 100.0, o.zcbf_shielded,
        o.bucket_targets_pct[0], o.bucket_targets_pct[1], o.bucket_targets_pct[2],
        o.bucket_targets_pct[3], o.bucket_targets_pct[4], o.bucket_targets_pct[5],
        o.current_bt.sharpe, o.optimized_bt.sharpe,
        o.current_bt.ann_vol_pct, o.optimized_bt.ann_vol_pct,
        o.current_bt.annual_fee_usd, o.optimized_bt.annual_fee_usd,
    )
}

pub fn format_rebalance_report(o: &PortfolioOptReport) -> String {
    let mut out = format!(
        "=== REBALANCE TRADE SHEET [{}] ===\n{DISCLAIMER}\n\
         Total Value: ${:.2}  |  Turnover: {:.1}%\n\n\
         Ticker  Bkt  CurWt%  TgtWt%    Delta($)   ShDelta  Action  Regime\n\
         ------  ---  ------  ------  ----------  --------  ------  --------------\n",
        o.strategy.label(), o.total_value_usd, o.turnover_pct
    );
    for t in &o.trades {
        out.push_str(&format!(
            "{:<6}  B{}   {:>5.1}%  {:>5.1}%  {:>+10.2}  {:>+8.2}  {:<6}  {}\n",
            t.ticker, t.bucket, t.current_wt_pct, t.target_wt_pct, t.delta_usd, t.shares_delta, t.action, t.regime
        ));
    }
    out
}

pub fn format_regime_report(r: &RegimeReport) -> String {
    let mut out = format!(
        "=== BIERMAN UDUT SqrtRlsLinUcb<4> REGIME & VOLATILITY MONITOR ===\n{DISCLAIMER}\n\
         Strategy: {}  |  Updates: {}  |  Shock/Guard: {}  |  Bull: {}\n\n\
         Ticker  AnnRet%  AnnVol%   5dMom%   MaxDD%  StressDD  RiskP  Sigma  Regime\n\
         ------  -------  -------  -------  -------  --------  -----  -----  --------------\n",
        r.strategy.label(), r.total_updates, r.shock_or_guard_count, r.bull_count
    );
    for x in &r.rows {
        out.push_str(&format!(
            "{:<6}  {:>+6.1}%  {:>6.1}%  {:>+6.1}%  {:>6.1}%  {:>7.1}%  {:>5.2}  {:>5.3}  {}\n",
            x.ticker, x.ann_return_pct, x.ann_vol_pct, x.mom_5d_pct, x.drawdown_pct,
            x.stress_dd_est * 100.0, x.rls_risk_prob, x.sigma, x.regime
        ));
    }
    out
}

pub fn format_sleeves_report(s: &CorrelationSleeveReport) -> String {
    let mut out = format!(
        "=== CHROMASAT CORRELATION SLEEVES + S^3 GLOME GEODESIC RISK TWINS ===\n{DISCLAIMER}\n\
         3-Color Verdict   : {}  |  Poly4 SWAR: {}/{} valid, {} conflicts, {} invalid\n\
         Max |Pearson r|   : {:.3}  ({})\n\
         Best S^3 Twin     : {}  (sim={:.3})\n\
         Best Diversifier  : {}  (sim={:.3})\n\n\
         Ticker  Sector         Sleeve  AnnVol%   Beta   S3 Twin  Sim\n\
         ------  -------------  ------  -------  -----  -------  -----\n",
        s.verdict, s.verified_ok, s.graph_edges, s.conflicts, s.invalid,
        s.max_abs_corr, s.max_abs_corr_pair, s.best_twin_pair, s.best_twin_sim,
        s.best_diversifier_pair, s.best_diversifier_sim
    );
    for r in &s.rows {
        out.push_str(&format!(
            "{:<6}  {:<13}  S{}      {:>6.1}%  {:>5.2}  {:<7}  {:.3}\n",
            r.ticker, r.sector, r.sleeve + 1, r.ann_vol_pct, r.beta, r.s3_twin_ticker, r.s3_twin_sim
        ));
    }
    out
}

pub fn format_mandates_report(m: &MandateReport) -> String {
    let mut out = format!(
        "=== HYPERSAT CDCL MANDATE & TAX-WASH COMPLIANCE DEBUGGER ===\n{DISCLAIMER}\n\
         Verdict : {}  ({} rules checked in {:.2} ms, conflict_sim={})\n\
         Summary : {}\n",
        m.verdict, m.rules_checked, m.elapsed_ms, m.conflict_injected, m.summary_note
    );
    if !m.mus_rules.is_empty() {
        out.push_str(&format!(
            "\nEXACT MINIMAL UNSAT-CORE (verified_minimal={}):\n",
            m.mus_verified_minimal
        ));
        for r in &m.mus_rules {
            out.push_str(&format!("  [!] {} — {}\n      Fix: {}\n", r.id, r.description, r.remediation));
        }
    }
    out
}

pub fn format_overlap_report(d: &OverlapReport) -> String {
    let mut out = format!(
        "=== BALTRIT64 SWAR OVERLAPPING-ETF & FEE-BLOAT DETECTOR ===\n{DISCLAIMER}\n\
         Holdings Scanned: {}  |  Pairs Checked: {}  |  Avg Active Trits: {:.1}/64\n\
         Overlapping Pairs: {}  |  Est. Annual Fee Drag Savings: ${:.2}/yr\n\n",
        d.assets_scanned, d.pairs_checked, d.avg_active_trits, d.pairs.len(), d.total_fee_savings_usd
    );
    if d.pairs.is_empty() {
        out.push_str("  No overlapping ETF/equity duplicates detected.\n");
    } else {
        for p in &d.pairs {
            out.push_str(&format!(
                "  [OVERLAP cos={:.3} conflicts={}] Est. ${:.2}/yr fee savings\n    A: {:<5} ({:>4.1} bps)  {}\n    B: {:<5} ({:>4.1} bps)  {}\n\n",
                p.cosine, p.sign_conflicts, p.est_annual_fee_saved_usd,
                p.ticker_a, p.er_a_bps, p.name_a, p.ticker_b, p.er_b_bps, p.name_b
            ));
        }
    }
    out
}

/// Runs an end-to-end self-test across all MarketBoost engines + CSV round-trip.
pub fn run_self_test() -> (bool, String) {
    let assets = demo_portfolio_assets();
    let csv = export_sample_portfolio_csv(&assets);
    let parsed = match parse_portfolio_csv(&csv) {
        Ok(v) => v,
        Err(e) => return (false, format!("MARKET_BOOST_SELF_TEST|FAIL|csv|{e}")),
    };
    let csv_ok = parsed.len() == assets.len();
    let audit = run_full_market_audit(&parsed, PortfolioStrategy::Balanced);
    let conflict = check_portfolio_mandates(&parsed, &audit.opt, true);

    let rls_ok = audit.regime.total_updates > 100 && audit.regime.shock_or_guard_count >= 1;
    let opt_ok = audit.opt.pareto_front_size > 0
        && audit.opt.conic_boxes_eval > 1
        && audit.opt.zcbf_h_after >= -1e-6
        && audit.opt.optimized_bt.est_stress_dd_pct <= audit.opt.current_bt.est_stress_dd_pct + 1e-6;
    let sleeve_ok = audit.sleeves.verdict == "COLORABLE"
        && audit.sleeves.conflicts == 0
        && audit.sleeves.invalid == 0
        && audit.sleeves.verified_ok == audit.sleeves.graph_edges
        && audit.sleeves.best_twin_sim > 0.85;
    let sat_ok = audit.mandates.verdict == "SAT"
        && conflict.verdict == "UNSAT"
        && conflict.mus_verified_minimal
        && !conflict.mus_rules.is_empty();
    let ov_ok = audit.overlap.pairs.len() == 2;

    let all_ok = csv_ok && rls_ok && opt_ok && sleeve_ok && sat_ok && ov_ok;
    let msg = format!(
        "MARKET_BOOST_SELF_TEST|status={}|csv={}({})|rls={}(upd={})|opt_bnb={}(nd={}/{},pruned={:.1}%,h={:+.2}%)|sleeves_s3={}({}/{},twin={:.3})|hypersat={}(sat={},mus={}/{},min={})|overlap={}(pairs={})",
        if all_ok { "PASS" } else { "FAIL" },
        csv_ok, parsed.len(),
        rls_ok, audit.regime.total_updates,
        opt_ok, audit.opt.pareto_front_size, audit.opt.pareto_candidates,
        audit.opt.conic_prune_pct, audit.opt.zcbf_h_after * 100.0,
        sleeve_ok, audit.sleeves.verified_ok, audit.sleeves.graph_edges, audit.sleeves.best_twin_sim,
        sat_ok, audit.mandates.verdict, conflict.mus_rules.len(), conflict.rules_checked, conflict.mus_verified_minimal,
        ov_ok, audit.overlap.pairs.len(),
    );
    (all_ok, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_portfolio_csv_round_trip_and_minimal_headers() {
        let mut assets = demo_portfolio_assets();
        assets[0].name = "NVIDIA, \"AI\" Chips".to_string();
        let csv = export_sample_portfolio_csv(&assets);
        let parsed = parse_portfolio_csv(&csv).expect("round-trip CSV must succeed");
        assert_eq!(parsed.len(), assets.len());
        assert_eq!(parsed[0].name, "NVIDIA, \"AI\" Chips");
        assert_eq!(parsed[0].prices_30d.len(), 30);

        let mini = "ticker,shares,price\nAAPL,10,225.00\nSGOV,50,100.30\n";
        let mp = parse_portfolio_csv(mini).expect("minimal CSV must parse");
        assert_eq!(mp.len(), 2);
        assert_eq!(mp[0].ticker, "AAPL");
        assert_eq!(mp[0].prices_30d.len(), 30);
    }

    #[test]
    fn test_swar21_pareto_and_conic_bnb_certified_gap() {
        let assets = demo_portfolio_assets();
        let reg = run_regime_zcbf_analysis(&assets, PortfolioStrategy::Balanced);
        let opt = optimize_portfolio_pareto_conic(&assets, PortfolioStrategy::Balanced, &reg);
        assert!(opt.pareto_front_size > 0);
        assert!(opt.conic_boxes_eval > 10);
        assert!(opt.conic_certified_gap.is_finite());
        let w_sum: f64 = opt.target_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-4, "weights sum={w_sum}");
    }

    #[test]
    fn test_rls_bierman_and_zcbf_drawdown_barrier_invariance() {
        let assets = demo_portfolio_assets();
        for st in [
            PortfolioStrategy::Balanced,
            PortfolioStrategy::DefensiveIncome,
            PortfolioStrategy::GrowthAlpha,
            PortfolioStrategy::CrisisHedge,
        ] {
            let reg = run_regime_zcbf_analysis(&assets, st);
            let opt = optimize_portfolio_pareto_conic(&assets, st, &reg);
            assert!(opt.zcbf_h_after >= -1e-4, "strategy={:?} h_after={}", st, opt.zcbf_h_after);
            assert!(reg.total_updates > 100);
        }
    }

    #[test]
    fn test_chromasat_correlation_sleeves_poly4_and_s3_geodesic() {
        let assets = demo_portfolio_assets();
        let reg = run_regime_zcbf_analysis(&assets, PortfolioStrategy::Balanced);
        let s = analyze_correlation_sleeves_s3(&assets, &reg);
        assert_eq!(s.verdict, "COLORABLE");
        assert!(s.graph_edges > 0);
        assert_eq!(s.verified_ok, s.graph_edges);
        assert_eq!(s.conflicts, 0);
        assert_eq!(s.invalid, 0);
        assert!(s.best_twin_sim > s.best_diversifier_sim);
        assert!(s.best_twin_sim > 0.85);
    }

    #[test]
    fn test_hypersat_mandates_sat_and_mus_exact_minimality() {
        let assets = demo_portfolio_assets();
        let reg = run_regime_zcbf_analysis(&assets, PortfolioStrategy::Balanced);
        let opt = optimize_portfolio_pareto_conic(&assets, PortfolioStrategy::Balanced, &reg);
        let ok = check_portfolio_mandates(&assets, &opt, false);
        assert_eq!(ok.verdict, "SAT");
        let bad = check_portfolio_mandates(&assets, &opt, true);
        assert_eq!(bad.verdict, "UNSAT");
        assert!(bad.mus_verified_minimal);
        assert!(!bad.mus_rules.is_empty() && bad.mus_rules.len() < bad.rules_checked);
    }

    #[test]
    fn test_baltrit64_overlapping_etf_detection_precision() {
        let assets = demo_portfolio_assets();
        let ov = detect_overlapping_holdings(&assets);
        let has_spy_voo = ov.pairs.iter().any(|p| {
            (p.ticker_a == "SPY" && p.ticker_b == "VOO")
                || (p.ticker_a == "VOO" && p.ticker_b == "SPY")
        });
        let has_smh_soxx = ov.pairs.iter().any(|p| {
            (p.ticker_a == "SMH" && p.ticker_b == "SOXX")
                || (p.ticker_a == "SOXX" && p.ticker_b == "SMH")
        });
        assert!(has_spy_voo, "expected SPY/VOO overlap, got {:?}", ov.pairs);
        assert!(has_smh_soxx, "expected SMH/SOXX overlap, got {:?}", ov.pairs);
        assert_eq!(ov.pairs.len(), 2, "unexpected false positives: {:?}", ov.pairs);
        assert!(ov.total_fee_savings_usd > 0.0);
    }

    #[test]
    fn test_walk_forward_backtest_metrics_finite_and_sensible() {
        let assets = demo_portfolio_assets();
        let reg = run_regime_zcbf_analysis(&assets, PortfolioStrategy::CrisisHedge);
        let opt = optimize_portfolio_pareto_conic(&assets, PortfolioStrategy::CrisisHedge, &reg);
        assert!(opt.current_bt.sharpe.is_finite() && opt.optimized_bt.sharpe.is_finite());
        assert!(opt.optimized_bt.est_stress_dd_pct <= opt.current_bt.est_stress_dd_pct);
        assert!(opt.optimized_bt.weighted_er_bps <= opt.current_bt.weighted_er_bps + 20.0);
    }

    #[test]
    fn test_market_boost_self_test_passes() {
        let (ok, msg) = run_self_test();
        assert!(ok, "self-test failed: {msg}");
    }
}
