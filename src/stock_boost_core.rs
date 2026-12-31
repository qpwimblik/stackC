//! StockBoost v1.0.0 — Pure-Rust Warehouse & Supply-Chain Stock Efficiency Engine.
//!
//! Zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`,
//! strictly acyclic over existing `stackC` engines:
//!   1. `SWAR21` 3-Objective Pareto Reorder Optimizer (`crate::deep_neuro_math`)
//!   2. Bierman UDUT `SqrtRlsLinUcb<4>` Online Demand Forecaster + ZCBF Safety-Stock Barrier
//!   3. `ChromaSAT` (`crate::color3`) `Poly4`-Verified Conflict-Free Picking Waves
//!      + `Morton23` (`crate::altbt_swar`) Spatial Bin Slotting
//!   4. `HyperSAT` (`crate::hypersat`) CDCL Rule Verifier & Minimal UNSAT-Core (MUS) Debugger
//!   5. `BalTrit64` (`crate::altbt_swar`) SWAR SKU Catalog Deduplicator

use crate::altbt_swar::{baltrit64_text_signature, morton23_dec, morton23_enc, BalTrit64};
use crate::color3::{solve_3color_edges, verify_coloring_edges_poly4_swar};
use crate::deep_neuro_math::{
    hf_conformal_warp_feat, semantic_baltrit_duplicate, swar21_pack_objectives,
    swar21_pareto_nondominated, SqrtRlsLinUcb,
};
use crate::hypersat::solve_text;

pub const STOCK_BOOST_VERSION: &str = "1.0.0";

/// Strategic replenishment policy controlling Pareto weights and ZCBF service targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StockPolicy {
    Balanced,
    CashSaver,
    ZeroStockout,
    PeakSeason,
}

impl StockPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "balanced" | "bal" | "default" | "auto" => Some(Self::Balanced),
            "cash" | "cash-saver" | "cashsaver" | "lean" => Some(Self::CashSaver),
            "zero-stockout" | "zerostockout" | "service" | "sla" | "safe" => {
                Some(Self::ZeroStockout)
            }
            "peak" | "peak-season" | "peakseason" | "surge" => Some(Self::PeakSeason),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Balanced => "Balanced (EOQ + Service)",
            Self::CashSaver => "Cash-Saver (Lean Working Capital)",
            Self::ZeroStockout => "Zero-Stockout (99.5% SLA)",
            Self::PeakSeason => "Peak Season (+40% Demand Surge)",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::CashSaver => "cash-saver",
            Self::ZeroStockout => "zero-stockout",
            Self::PeakSeason => "peak-season",
        }
    }

    /// Normal service-level z-score used in safety stock calculation.
    pub fn service_z(self) -> f64 {
        match self {
            Self::Balanced => 1.645,     // ~95.0% cycle service level
            Self::CashSaver => 1.282,    // ~90.0%
            Self::ZeroStockout => 2.576, // ~99.5%
            Self::PeakSeason => 2.054,   // ~98.0%
        }
    }

    pub fn demand_mult(self) -> f64 {
        match self {
            Self::PeakSeason => 1.40,
            _ => 1.00,
        }
    }

    /// `(w_service, w_holding_spoilage, w_capital_space)` summing to 1.0.
    pub fn pareto_weights(self) -> (f64, f64, f64) {
        match self {
            Self::Balanced => (0.45, 0.30, 0.25),
            Self::CashSaver => (0.25, 0.30, 0.45),
            Self::ZeroStockout => (0.70, 0.15, 0.15),
            Self::PeakSeason => (0.60, 0.20, 0.20),
        }
    }
}

/// One warehouse SKU with operational parameters, current bin coordinates, and sales telemetry.
#[derive(Clone, Debug)]
pub struct SkuRecord {
    pub sku_id: String,
    pub name: String,
    pub category: String,
    pub supplier: String,
    pub unit_cost: f64,
    pub unit_price: f64,
    pub on_hand: f64,
    pub on_order: f64,
    pub daily_demand: f64,
    pub demand_std: f64,
    pub lead_time_days: f64,
    pub moq: u32,
    pub pack_size: u32,
    pub holding_rate_annual: f64,
    pub pallet_units: f64,
    pub shelf_life_days: f64,
    pub zone_tag: String,
    pub current_aisle: u32,
    pub current_bay: u32,
    pub current_tier: u8,
    pub recent_daily_sales: Vec<f64>,
}

impl SkuRecord {
    pub fn effective_position(&self) -> f64 {
        (self.on_hand + self.on_order).max(0.0)
    }

    pub fn annual_revenue(&self) -> f64 {
        (self.daily_demand * 365.0 * self.unit_price).max(0.0)
    }

    pub fn days_of_cover(&self) -> f64 {
        if self.daily_demand <= 1e-6 {
            return if self.effective_position() > 0.0 {
                9999.0
            } else {
                0.0
            };
        }
        self.effective_position() / self.daily_demand
    }

    pub fn is_perishable(&self) -> bool {
        self.shelf_life_days > 0.0 && self.shelf_life_days <= 180.0
    }

    pub fn is_cold(&self) -> bool {
        self.zone_tag.eq_ignore_ascii_case("COLD")
    }

    pub fn is_hazmat(&self) -> bool {
        self.zone_tag.to_ascii_uppercase().starts_with("HAZMAT")
    }

    pub fn is_dead_stock(&self) -> bool {
        self.on_hand > 0.0 && self.days_of_cover() >= 120.0
    }
}

/// Built-in 24-SKU multi-supplier warehouse catalog exercising every engine realistically.
pub fn demo_warehouse_skus() -> Vec<SkuRecord> {
    let mk = |sku_id: &str,
              name: &str,
              category: &str,
              supplier: &str,
              unit_cost: f64,
              unit_price: f64,
              on_hand: f64,
              on_order: f64,
              daily_demand: f64,
              demand_std: f64,
              lead_time_days: f64,
              moq: u32,
              pack_size: u32,
              holding_rate_annual: f64,
              pallet_units: f64,
              shelf_life_days: f64,
              zone_tag: &str,
              current_aisle: u32,
              current_bay: u32,
              current_tier: u8,
              sales: &[f64]|
     -> SkuRecord {
        SkuRecord {
            sku_id: sku_id.to_string(),
            name: name.to_string(),
            category: category.to_string(),
            supplier: supplier.to_string(),
            unit_cost,
            unit_price,
            on_hand,
            on_order,
            daily_demand,
            demand_std,
            lead_time_days,
            moq,
            pack_size: pack_size.max(1),
            holding_rate_annual,
            pallet_units: pallet_units.max(1.0),
            shelf_life_days,
            zone_tag: zone_tag.to_string(),
            current_aisle,
            current_bay,
            current_tier: current_tier.min(2),
            recent_daily_sales: sales.to_vec(),
        }
    };

    vec![
        // Fast-moving A-class critical items (intentionally buried deep in back aisles!)
        mk("SKU-1001", "USB-C PD 100W GaN Charger Bulk", "Electronics", "VoltLine", 18.50, 39.00, 95.0, 0.0, 28.0, 5.2, 9.0, 100, 20, 0.24, 400.0, 1800.0, "AMBIENT", 11, 14, 2, &[24.0, 26.0, 29.0, 31.0, 35.0, 38.0, 42.0]),
        mk("SKU-1002", "24V 10Ah Li-Ion Battery Pack Industrial", "Power", "CellCore", 64.00, 118.00, 48.0, 20.0, 14.0, 3.1, 12.0, 40, 10, 0.28, 60.0, 900.0, "HAZMAT_FLAM", 12, 13, 2, &[12.0, 13.0, 14.0, 15.0, 14.0, 16.0, 17.0]),
        mk("SKU-1003", "Thermal Shipping Labels 4x6 Roll 1000", "Packaging", "PackFlow", 6.20, 14.50, 210.0, 0.0, 55.0, 7.5, 6.0, 120, 24, 0.20, 320.0, 1460.0, "AMBIENT", 10, 15, 2, &[51.0, 54.0, 56.0, 53.0, 59.0, 61.0, 62.0]),
        mk("SKU-1004", "Heavy Duty Corrugated Carton 18x14x12", "Packaging", "PackFlow", 1.85, 3.90, 420.0, 100.0, 92.0, 12.0, 5.0, 250, 50, 0.22, 200.0, 1800.0, "AMBIENT", 9, 12, 1, &[85.0, 88.0, 94.0, 91.0, 96.0, 98.0, 101.0]),
        mk("SKU-1005", "Barcode Scanner Handheld Wireless 2D", "Electronics", "ScanTech", 42.00, 89.00, 30.0, 0.0, 8.5, 2.2, 14.0, 20, 5, 0.25, 120.0, 1800.0, "AMBIENT", 10, 10, 2, &[7.0, 8.0, 8.0, 9.0, 11.0, 13.0, 15.0]),
        mk("SKU-1006", "Nitrile Gloves Powder-Free Large Box 100", "Safety", "MedShield", 7.40, 16.00, 160.0, 0.0, 44.0, 6.8, 7.0, 100, 20, 0.21, 500.0, 1095.0, "AMBIENT", 12, 11, 2, &[40.0, 42.0, 44.0, 47.0, 46.0, 49.0, 50.0]),

        // Cold-chain perishables (tight shelf life + cold pallet cap)
        mk("SKU-2001", "Organic Cold-Brew Coffee Keg 5L", "Beverage", "RoastLab", 16.00, 34.00, 52.0, 0.0, 12.0, 3.4, 4.0, 24, 6, 0.34, 48.0, 35.0, "COLD", 8, 9, 1, &[10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]),
        mk("SKU-2002", "Probiotic Yogurt Case 24ct Chilled", "Dairy", "FreshGrid", 11.50, 24.00, 80.0, 0.0, 19.0, 4.5, 3.0, 30, 10, 0.36, 72.0, 21.0, "COLD", 9, 8, 2, &[17.0, 18.0, 19.0, 21.0, 20.0, 22.0, 24.0]),
        mk("SKU-2003", "Vaccine-Grade Gel Coolant Pack 500g", "ColdChain", "CryoBox", 1.90, 4.80, 140.0, 0.0, 26.0, 5.0, 6.0, 100, 25, 0.26, 400.0, 365.0, "COLD", 7, 12, 1, &[24.0, 25.0, 27.0, 26.0, 28.0, 29.0, 30.0]),
        mk("SKU-2004", "Fresh Almond Milk Barista Pack 12L", "Beverage", "RoastLab", 14.20, 29.50, 65.0, 0.0, 11.0, 2.7, 5.0, 20, 4, 0.33, 60.0, 45.0, "COLD", 8, 11, 2, &[10.0, 11.0, 11.0, 12.0, 11.0, 12.0, 13.0]),

        // Hazmat incompatible chemicals & oxidizers
        mk("SKU-3001", "Isopropyl Alcohol 99% Industrial 5L", "Chemical", "ChemCore", 15.00, 31.00, 45.0, 0.0, 9.0, 2.1, 8.0, 20, 4, 0.29, 80.0, 730.0, "HAZMAT_FLAM", 6, 13, 1, &[8.0, 9.0, 9.0, 10.0, 9.0, 10.0, 11.0]),
        mk("SKU-3002", "Acetone Degreaser Drum 20L Flammable", "Chemical", "ChemCore", 38.00, 76.00, 18.0, 0.0, 3.2, 0.9, 11.0, 8, 2, 0.31, 24.0, 730.0, "HAZMAT_FLAM", 7, 14, 0, &[3.0, 3.0, 4.0, 3.0, 3.0, 4.0, 4.0]),
        mk("SKU-3003", "Hydrogen Peroxide 35% Oxidizer Carboy", "Chemical", "OxidePro", 27.00, 56.00, 22.0, 0.0, 4.1, 1.1, 10.0, 10, 2, 0.32, 30.0, 365.0, "HAZMAT_OXID", 5, 11, 1, &[4.0, 4.0, 4.0, 5.0, 4.0, 4.0, 5.0]),
        mk("SKU-3004", "Sodium Chlorite Bleach Reagent 10L", "Chemical", "OxidePro", 21.00, 44.00, 35.0, 0.0, 5.5, 1.3, 9.0, 12, 4, 0.30, 40.0, 540.0, "HAZMAT_OXID", 6, 9, 2, &[5.0, 5.0, 6.0, 5.0, 6.0, 6.0, 6.0]),

        // Ambient food items (cannot share picking wave / rack with hazmat)
        mk("SKU-4001", "Artisan Granola Protein Box 24ct", "Food", "PurePantry", 19.00, 38.00, 90.0, 0.0, 16.0, 3.8, 6.0, 36, 12, 0.25, 120.0, 150.0, "FOOD", 4, 10, 1, &[15.0, 16.0, 17.0, 16.0, 17.0, 18.0, 19.0]),
        mk("SKU-4002", "Organic Rolled Oats Bulk Sack 15kg", "Food", "PurePantry", 22.50, 45.00, 42.0, 0.0, 6.5, 1.2, 8.0, 16, 4, 0.23, 40.0, 180.0, "FOOD", 5, 12, 2, &[6.0, 6.0, 7.0, 7.0, 6.0, 7.0, 7.0]),
        mk("SKU-4003", "Electrolyte Hydration Packet Box 50", "Food", "PurePantry", 13.00, 29.00, 110.0, 0.0, 22.0, 5.5, 7.0, 40, 10, 0.24, 240.0, 365.0, "FOOD", 6, 14, 1, &[19.0, 20.0, 22.0, 24.0, 26.0, 29.0, 32.0]),

        // Steady B-class maintenance & warehouse supplies (some placed near dock inefficiently)
        mk("SKU-5001", "Stretch Pallet Wrap Film 18in Roll", "Packaging", "PackFlow", 11.20, 22.00, 130.0, 0.0, 15.0, 2.0, 7.0, 40, 8, 0.20, 96.0, 1800.0, "AMBIENT", 1, 2, 0, &[14.0, 15.0, 15.0, 16.0, 15.0, 15.0, 16.0]),
        mk("SKU-5002", "LED High-Bay Warehouse Lamp 150W", "MRO", "BrightOps", 58.00, 115.00, 28.0, 0.0, 1.8, 0.6, 15.0, 6, 2, 0.22, 32.0, 3650.0, "AMBIENT", 2, 3, 0, &[2.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0]),

        // Slow / dead-stock cash traps (>150 days of supply tying up working capital)
        mk("SKU-6001", "Legacy Micro-USB Braided Cable 2m", "Electronics", "VoltLine", 4.10, 9.50, 980.0, 0.0, 1.4, 0.9, 10.0, 100, 50, 0.26, 600.0, 1800.0, "AMBIENT", 1, 1, 0, &[2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0]),
        mk("SKU-6002", "Discontinued Promo Tote Bag XL Blue", "Merch", "BrandCo", 6.50, 12.00, 640.0, 0.0, 0.6, 0.5, 14.0, 100, 25, 0.24, 250.0, 1800.0, "AMBIENT", 2, 1, 0, &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        mk("SKU-6003", "Vintage Brass Valve Coupling 3/4in", "MRO", "PipeWorks", 29.00, 52.00, 195.0, 0.0, 0.4, 0.3, 18.0, 20, 5, 0.25, 150.0, 3650.0, "AMBIENT", 1, 3, 0, &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),

        // Deliberate messy near-duplicate supplier SKUs (BalTrit64 dedup targets!)
        mk("SKU-9001", "Industrial 24V 10Ah Li-Ion Battery Pack", "Power", "AltPower", 68.00, 119.00, 26.0, 0.0, 2.5, 0.9, 14.0, 16, 4, 0.28, 60.0, 900.0, "HAZMAT_FLAM", 11, 12, 1, &[2.0, 2.0, 3.0, 2.0, 3.0, 3.0, 2.0]),
        mk("SKU-9002", "Powder-Free Nitrile Gloves Large 100 Box", "Safety", "SafeGrip", 7.90, 16.50, 115.0, 0.0, 5.0, 1.5, 9.0, 40, 20, 0.21, 500.0, 1095.0, "AMBIENT", 9, 14, 1, &[4.0, 5.0, 5.0, 6.0, 5.0, 5.0, 5.0]),
    ]
}

// ============================================================================
// CSV Import / Export (RFC-4180 safe, flexible headers)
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

pub fn export_sample_csv(skus: &[SkuRecord]) -> String {
    let mut out = String::from(
        "sku_id,name,category,supplier,unit_cost,unit_price,on_hand,on_order,daily_demand,demand_std,lead_time_days,moq,pack_size,holding_rate,pallet_units,shelf_life_days,zone_tag,aisle,bay,tier,recent_sales\n",
    );
    for s in skus {
        let sales = s
            .recent_daily_sales
            .iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(";");
        out.push_str(&format!(
            "{},{},{},{},{:.2},{:.2},{:.1},{:.1},{:.2},{:.2},{:.1},{},{},{:.3},{:.1},{:.0},{},{},{},{},{}\n",
            csv_escape(&s.sku_id),
            csv_escape(&s.name),
            csv_escape(&s.category),
            csv_escape(&s.supplier),
            s.unit_cost,
            s.unit_price,
            s.on_hand,
            s.on_order,
            s.daily_demand,
            s.demand_std,
            s.lead_time_days,
            s.moq,
            s.pack_size,
            s.holding_rate_annual,
            s.pallet_units,
            s.shelf_life_days,
            csv_escape(&s.zone_tag),
            s.current_aisle,
            s.current_bay,
            s.current_tier,
            csv_escape(&sales),
        ));
    }
    out
}

pub fn parse_inventory_csv(csv_text: &str) -> Result<Vec<SkuRecord>, String> {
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

    let col_idx = |aliases: &[&str]| -> Option<usize> {
        headers.iter().position(|h| aliases.contains(&h.as_str()))
    };

    let c_id = col_idx(&["sku_id", "sku", "id", "code"])
        .ok_or_else(|| "CSV missing required column: sku_id (or sku/id)".to_string())?;
    let c_name = col_idx(&["name", "description", "title", "item_name"])
        .ok_or_else(|| "CSV missing required column: name (or description)".to_string())?;
    let c_cat = col_idx(&["category", "cat", "group"]);
    let c_sup = col_idx(&["supplier", "vendor"]);
    let c_cost = col_idx(&["unit_cost", "cost"])
        .ok_or_else(|| "CSV missing required column: unit_cost (or cost)".to_string())?;
    let c_price = col_idx(&["unit_price", "price", "sell_price"]);
    let c_hand = col_idx(&["on_hand", "stock", "qty", "quantity"])
        .ok_or_else(|| "CSV missing required column: on_hand (or stock/qty)".to_string())?;
    let c_order = col_idx(&["on_order", "inbound", "po_qty"]);
    let c_dem = col_idx(&["daily_demand", "demand", "velocity"])
        .ok_or_else(|| "CSV missing required column: daily_demand (or demand)".to_string())?;
    let c_std = col_idx(&["demand_std", "std", "stddev"]);
    let c_lt = col_idx(&["lead_time_days", "lead_time", "lt_days"]);
    let c_moq = col_idx(&["moq", "min_order"]);
    let c_pack = col_idx(&["pack_size", "pack", "case_pack"]);
    let c_hold = col_idx(&["holding_rate", "holding_rate_annual", "carry_rate"]);
    let c_pal = col_idx(&["pallet_units", "units_per_pallet"]);
    let c_shelf = col_idx(&["shelf_life_days", "shelf_life", "expiry_days"]);
    let c_zone = col_idx(&["zone_tag", "zone", "hazmat", "storage_class"]);
    let c_aisle = col_idx(&["aisle", "current_aisle", "x"]);
    let c_bay = col_idx(&["bay", "current_bay", "y"]);
    let c_tier = col_idx(&["tier", "current_tier", "level", "z"]);
    let c_sales = col_idx(&["recent_sales", "recent_daily_sales", "sales_7d"]);

    let get_s = |row: &[String], idx: Option<usize>, def: &str| -> String {
        idx.and_then(|i| row.get(i))
            .filter(|v| !v.is_empty())
            .cloned()
            .unwrap_or_else(|| def.to_string())
    };
    let get_f = |row: &[String], idx: Option<usize>, def: f64| -> f64 {
        idx.and_then(|i| row.get(i))
            .and_then(|v| v.replace('$', "").parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(def)
    };
    let get_u = |row: &[String], idx: Option<usize>, def: u32| -> u32 {
        idx.and_then(|i| row.get(i))
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(def)
    };

    let mut skus = Vec::new();
    for (row_no, line) in lines.enumerate() {
        let row = parse_csv_line(line);
        let sku_id = get_s(&row, Some(c_id), "");
        if sku_id.is_empty() {
            continue;
        }
        let name = get_s(&row, Some(c_name), &sku_id);
        let unit_cost = get_f(&row, Some(c_cost), 1.0).max(0.01);
        let unit_price = get_f(&row, c_price, unit_cost * 1.8).max(unit_cost);
        let on_hand = get_f(&row, Some(c_hand), 0.0).max(0.0);
        let on_order = get_f(&row, c_order, 0.0).max(0.0);
        let daily_demand = get_f(&row, Some(c_dem), 0.0).max(0.0);
        let demand_std = get_f(&row, c_std, (daily_demand * 0.22).max(0.1)).max(0.0);
        let lead_time_days = get_f(&row, c_lt, 7.0).max(1.0);
        let moq = get_u(&row, c_moq, 1);
        let pack_size = get_u(&row, c_pack, 1).max(1);
        let holding_rate_annual = get_f(&row, c_hold, 0.24).clamp(0.02, 1.50);
        let pallet_units = get_f(&row, c_pal, 100.0).max(1.0);
        let shelf_life_days = get_f(&row, c_shelf, 1095.0).max(1.0);
        let zone_tag = get_s(&row, c_zone, "AMBIENT").to_ascii_uppercase();
        let current_aisle = get_u(&row, c_aisle, (row_no as u32 % 12) + 1);
        let current_bay = get_u(&row, c_bay, ((row_no as u32 / 2) % 14) + 1);
        let current_tier = (get_u(&row, c_tier, row_no as u32 % 3) % 3) as u8;
        let sales_raw = get_s(&row, c_sales, "");
        let mut recent_daily_sales: Vec<f64> = sales_raw
            .split([';', '|'])
            .filter_map(|t| t.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .collect();
        if recent_daily_sales.len() < 3 {
            recent_daily_sales = vec![daily_demand; 7];
        }
        skus.push(SkuRecord {
            sku_id,
            name,
            category: get_s(&row, c_cat, "General"),
            supplier: get_s(&row, c_sup, "Primary"),
            unit_cost,
            unit_price,
            on_hand,
            on_order,
            daily_demand,
            demand_std,
            lead_time_days,
            moq,
            pack_size,
            holding_rate_annual,
            pallet_units,
            shelf_life_days,
            zone_tag,
            current_aisle,
            current_bay,
            current_tier,
            recent_daily_sales,
        });
    }
    if skus.is_empty() {
        return Err("CSV contained header but zero valid SKU rows".to_string());
    }
    Ok(skus)
}

// ============================================================================
// Engine 2: Bierman UDUT SqrtRlsLinUcb<4> Demand Forecast + ZCBF Safety Barrier
// ============================================================================

#[derive(Clone, Debug)]
pub struct ForecastRow {
    pub sku_id: String,
    pub name: String,
    pub baseline_daily: f64,
    pub predicted_daily: f64,
    pub multiplier: f64,
    pub sigma: f64,
    pub trend_pct: f64,
    pub surge_flag: bool,
    pub rop_zcbf: f64,
    pub h_before: f64,
    pub h_after: f64,
    pub min_zcbf_order: f64,
}

#[derive(Clone, Debug)]
pub struct ForecastReport {
    pub policy: StockPolicy,
    pub rows: Vec<ForecastRow>,
    pub surge_count: usize,
    pub violations_before: usize,
    pub violations_after: usize,
    pub total_updates: usize,
    pub min_h_after: f64,
}

pub fn run_rls_zcbf_forecast(skus: &[SkuRecord], policy: StockPolicy) -> ForecastReport {
    let z = policy.service_z();
    let d_mult = policy.demand_mult();
    let mut rows = Vec::with_capacity(skus.len());
    let mut surge_count = 0usize;
    let mut violations_before = 0usize;
    let mut total_updates = 0usize;

    for sku in skus {
        let base = sku.daily_demand.max(0.05);
        let sales = if sku.recent_daily_sales.len() >= 3 {
            sku.recent_daily_sales.clone()
        } else {
            vec![base; 7]
        };
        let mut rls = SqrtRlsLinUcb::<4>::new([0.45, 0.35, 0.12, 0.18], 0.0, 0.6, 0.94);

        let mean = sales.iter().sum::<f64>() / sales.len() as f64;
        let var = sales
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / sales.len().max(1) as f64;
        let cv = var.sqrt() / base.max(0.05);

        let mut last_feat = [0.0_f64; 4];
        for i in 1..sales.len() {
            let prev = sales[i - 1];
            let cur = sales[i];
            let lag_ratio = hf_conformal_warp_feat(prev / base, 1.0, 1.2);
            let slope = hf_conformal_warp_feat((cur - prev) / base, 0.0, 1.5);
            let vol = hf_conformal_warp_feat(cv, 0.25, 1.0);
            let peak = if cur > base * 1.15 { 1.0 } else { 0.0 };
            let feat = [lag_ratio, slope, vol, peak];
            let target = ((cur / base) * 0.5).clamp(0.0, 1.0);
            rls.update_bierman(&feat, target);
            total_updates += 1;
            last_feat = feat;
        }

        let (prob, sigma, _ucb) = rls.predict_with_ucb(&last_feat, 1.0);
        let first_half = &sales[..sales.len() / 2];
        let second_half = &sales[sales.len() / 2..];
        let m1 = first_half.iter().sum::<f64>() / first_half.len().max(1) as f64;
        let m2 = second_half.iter().sum::<f64>() / second_half.len().max(1) as f64;
        let trend_ratio = if m1 > 0.05 { m2 / m1 } else { 1.0 };
        let trend_pct = (trend_ratio - 1.0) * 100.0;

        let rls_mult = (0.75 + 0.55 * prob + 0.30 * (trend_ratio - 1.0)).clamp(0.70, 1.75);
        let mult = (rls_mult * d_mult).clamp(0.70, 2.25);
        let predicted_daily = (sku.daily_demand * mult).max(0.0);

        let surge_flag = !sku.is_dead_stock() && (trend_pct >= 18.0 || (rls_mult >= 1.18 && sigma >= 0.12));
        if surge_flag {
            surge_count += 1;
        }

        // Discrete ZCBF safety-stock barrier: h(x) = inventory_position - rop_zcbf >= 0
        let eff_std = sku.demand_std.max(predicted_daily * 0.12);
        let safety_stock = z * eff_std * sku.lead_time_days.sqrt();
        let rop_zcbf = if sku.is_dead_stock() {
            0.0
        } else {
            (predicted_daily * sku.lead_time_days + safety_stock).ceil()
        };
        let pos = sku.effective_position();
        let h_before = pos - rop_zcbf;
        if h_before < 0.0 {
            violations_before += 1;
        }
        let min_zcbf_order = if h_before < 0.0 {
            let need = (-h_before).ceil();
            let pack = sku.pack_size.max(1) as f64;
            ((need / pack).ceil() * pack).max(sku.moq as f64)
        } else {
            0.0
        };
        let h_after = (pos + min_zcbf_order) - rop_zcbf;

        rows.push(ForecastRow {
            sku_id: sku.sku_id.clone(),
            name: sku.name.clone(),
            baseline_daily: sku.daily_demand,
            predicted_daily,
            multiplier: mult,
            sigma,
            trend_pct,
            surge_flag,
            rop_zcbf,
            h_before,
            h_after,
            min_zcbf_order,
        });
    }

    let violations_after = rows.iter().filter(|r| r.h_after < -1e-6).count();
    let min_h_after = rows
        .iter()
        .map(|r| r.h_after)
        .fold(f64::INFINITY, f64::min);

    ForecastReport {
        policy,
        rows,
        surge_count,
        violations_before,
        violations_after,
        total_updates,
        min_h_after: if min_h_after.is_finite() {
            min_h_after
        } else {
            0.0
        },
    }
}

// ============================================================================
// Engine 1: SWAR21 3-Objective Pareto Reorder Optimizer + ABC/XYZ
// ============================================================================

#[derive(Clone, Debug)]
pub struct ReorderRow {
    pub sku_id: String,
    pub name: String,
    pub abc_xyz: String,
    pub on_hand: f64,
    pub days_of_cover: f64,
    pub eoq: u32,
    pub rop_zcbf: u32,
    pub recommended_order: u32,
    pub order_cost: f64,
    pub pallets_added: f64,
    pub pareto_front_size: usize,
    pub candidates_checked: usize,
    pub status: String,
    pub zcbf_h_after: f64,
    pub dead_stock_cash: f64,
}

#[derive(Clone, Debug)]
pub struct ParetoReorderReport {
    pub policy: StockPolicy,
    pub rows: Vec<ReorderRow>,
    pub total_po_spend: f64,
    pub total_inventory_value: f64,
    pub dead_stock_count: usize,
    pub dead_stock_cash_trapped: f64,
    pub dead_stock_recoverable: f64,
    pub annual_carrying_savings_est: f64,
    pub stockout_risk_before: usize,
    pub stockout_risk_after: usize,
    pub total_candidates: usize,
    pub total_pareto_front: usize,
    pub cold_pallets_ordered: f64,
    pub hazmat_pallets_ordered: f64,
    pub total_pallets_ordered: f64,
}

fn round_up_pack(raw: f64, moq: u32, pack: u32) -> u32 {
    if raw <= 0.0 {
        return 0;
    }
    let p = pack.max(1) as f64;
    let packed = (raw / p).ceil() * p;
    let m = moq as f64;
    let base = packed.max(m);
    ((base / p).ceil() * p).round() as u32
}

pub fn solve_pareto_reorder_plan(
    skus: &[SkuRecord],
    policy: StockPolicy,
    forecast: &ForecastReport,
) -> ParetoReorderReport {
    let n = skus.len();
    let total_rev: f64 = skus.iter().map(SkuRecord::annual_revenue).sum::<f64>().max(1.0);
    let mut rev_order: Vec<usize> = (0..n).collect();
    rev_order.sort_by(|&a, &b| {
        skus[b]
            .annual_revenue()
            .partial_cmp(&skus[a].annual_revenue())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut abc_class = vec!['C'; n];
    let mut cum = 0.0;
    for idx in rev_order {
        let share = skus[idx].annual_revenue() / total_rev;
        abc_class[idx] = if cum < 0.80 {
            'A'
        } else if cum < 0.95 {
            'B'
        } else {
            'C'
        };
        cum += share;
    }

    let (w_svc, w_hold, w_cash) = policy.pareto_weights();
    let mut rows = Vec::with_capacity(n);
    let mut total_po_spend = 0.0;
    let mut total_inventory_value = 0.0;
    let mut dead_stock_count = 0usize;
    let mut dead_stock_cash_trapped = 0.0;
    let mut annual_carrying_savings_est = 0.0;
    let mut stockout_risk_before = 0usize;
    let mut stockout_risk_after = 0usize;
    let mut total_candidates = 0usize;
    let mut total_pareto_front = 0usize;
    let mut cold_pallets_ordered = 0.0;
    let mut hazmat_pallets_ordered = 0.0;
    let mut total_pallets_ordered = 0.0;

    let order_fixed_cost = 45.0; // standard PO processing cost per replenishment line

    for (i, sku) in skus.iter().enumerate() {
        let fc = &forecast.rows[i];
        let inv_val = sku.on_hand * sku.unit_cost;
        total_inventory_value += inv_val;

        let cv = if sku.daily_demand > 1e-6 {
            sku.demand_std / sku.daily_demand
        } else {
            1.0
        };
        let xyz = if cv <= 0.25 {
            'X'
        } else if cv <= 0.55 {
            'Y'
        } else {
            'Z'
        };
        let abc_xyz = format!("{}{}", abc_class[i], xyz);

        let ann_d = fc.predicted_daily * 365.0;
        let hold_unit = (sku.unit_cost * sku.holding_rate_annual).max(0.05);
        let eoq_f = ((2.0 * ann_d * order_fixed_cost) / hold_unit).sqrt();
        let shelf_cap = if sku.is_perishable() {
            (fc.predicted_daily * (sku.shelf_life_days * 0.72)).max(sku.pack_size as f64)
        } else {
            f64::MAX
        };
        let eoq = round_up_pack(eoq_f.min(shelf_cap), sku.moq, sku.pack_size);

        let doc = sku.days_of_cover();
        let dead_cash = if sku.is_dead_stock() {
            dead_stock_count += 1;
            let excess_units = (sku.on_hand - sku.daily_demand * 45.0).max(0.0);
            let c = excess_units * sku.unit_cost;
            dead_stock_cash_trapped += c;
            annual_carrying_savings_est += c * sku.holding_rate_annual;
            c
        } else {
            0.0
        };

        let at_risk_before = !sku.is_dead_stock() && fc.h_before < 0.0;
        if at_risk_before {
            stockout_risk_before += 1;
        }

        // Candidate order quantities
        let mut cands: Vec<u32> = vec![0];
        if !sku.is_dead_stock() {
            let zmin = fc.min_zcbf_order;
            for mult in [0.5, 0.75, 1.0, 1.25, 1.5] {
                let raw = (zmin + eoq_f * mult).min(shelf_cap);
                cands.push(round_up_pack(raw, sku.moq, sku.pack_size));
            }
            if zmin > 0.0 {
                cands.push(round_up_pack(zmin, sku.moq, sku.pack_size));
            }
            cands.push(round_up_pack(eoq_f.min(shelf_cap), sku.moq, sku.pack_size));
            cands.push(round_up_pack(sku.moq as f64, sku.moq, sku.pack_size));
        }
        cands.sort_unstable();
        cands.dedup();

        // Pack 3 normalized [0,1] objectives via SWAR21:
        //   obj0 = Service / Stockout-Protection
        //   obj1 = Holding & Spoilage Efficiency
        //   obj2 = Working-Capital & Space Efficiency
        let max_q = (*cands.iter().max().unwrap_or(&1)).max(1) as f64;
        let max_spend = (max_q * sku.unit_cost).max(1.0);
        let mut packed = Vec::with_capacity(cands.len());
        let mut raw_scores = Vec::with_capacity(cands.len());

        for &q in &cands {
            let qf = q as f64;
            let new_pos = sku.effective_position() + qf;
            let cover_days = if fc.predicted_daily > 1e-6 {
                new_pos / fc.predicted_daily
            } else {
                9999.0
            };
            let service_score = if sku.is_dead_stock() {
                1.0
            } else if new_pos >= fc.rop_zcbf {
                (0.90 + 0.10 * ((new_pos - fc.rop_zcbf) / (eoq_f.max(1.0))).clamp(0.0, 1.0))
                    .clamp(0.0, 1.0)
            } else if fc.rop_zcbf > 1e-6 {
                (new_pos / fc.rop_zcbf).clamp(0.0, 0.85)
            } else {
                1.0
            };

            let spoilage_pen = if sku.is_perishable() && cover_days > sku.shelf_life_days * 0.70 {
                ((cover_days - sku.shelf_life_days * 0.70) / sku.shelf_life_days.max(1.0))
                    .clamp(0.0, 0.90)
            } else {
                0.0
            };
            let overstock_pen = if !sku.is_dead_stock() && cover_days > 60.0 {
                ((cover_days - 60.0) / 120.0).clamp(0.0, 0.80)
            } else {
                0.0
            };
            let holding_eff = (1.0 - spoilage_pen - 0.65 * overstock_pen).clamp(0.0, 1.0);
            let capital_eff = (1.0 - (qf * sku.unit_cost) / (max_spend * 1.15)).clamp(0.0, 1.0);

            packed.push(swar21_pack_objectives(service_score, holding_eff, capital_eff));
            raw_scores.push((service_score, holding_eff, capital_eff));
        }

        let nd_flags = swar21_pareto_nondominated(&packed);
        let front_size = nd_flags.iter().filter(|&&f| f).count().max(1);
        total_candidates += cands.len();
        total_pareto_front += front_size;

        // Pick highest weighted utility among non-dominated Pareto candidates
        let mut best_idx = 0usize;
        let mut best_u = -1.0_f64;
        for (ci, &is_nd) in nd_flags.iter().enumerate() {
            if !is_nd {
                continue;
            }
            let (s0, s1, s2) = raw_scores[ci];
            let mut u = w_svc * s0 + w_hold * s1 + w_cash * s2;
            // Enforce ZCBF barrier strictly for active critical items under non-CashSaver policies
            if !sku.is_dead_stock() && policy != StockPolicy::CashSaver {
                let new_pos = sku.effective_position() + cands[ci] as f64;
                if new_pos < fc.rop_zcbf {
                    u -= 0.45;
                }
            }
            if u > best_u {
                best_u = u;
                best_idx = ci;
            }
        }

        let rec_q = cands[best_idx];
        let order_cost = rec_q as f64 * sku.unit_cost;
        let pallets_added = rec_q as f64 / sku.pallet_units.max(1.0);
        let zcbf_h_after = (sku.effective_position() + rec_q as f64) - fc.rop_zcbf;
        if !sku.is_dead_stock() && zcbf_h_after < 0.0 {
            stockout_risk_after += 1;
        }

        total_po_spend += order_cost;
        total_pallets_ordered += pallets_added;
        if sku.is_cold() {
            cold_pallets_ordered += pallets_added;
        }
        if sku.is_hazmat() {
            hazmat_pallets_ordered += pallets_added;
        }

        // Compare baseline naive 90-day bulk reorder holding cost vs Pareto EOQ
        let naive_order = if sku.is_dead_stock() { 0.0 } else { fc.predicted_daily * 75.0 };
        if naive_order > rec_q as f64 {
            let avg_saved_units = 0.5 * (naive_order - rec_q as f64);
            annual_carrying_savings_est += avg_saved_units * hold_unit;
        }

        let status = if sku.is_dead_stock() {
            "FREEZE/LIQUIDATE".to_string()
        } else if rec_q > 0 && fc.surge_flag {
            "REORDER+SURGE".to_string()
        } else if rec_q > 0 && fc.h_before < 0.0 {
            "REORDER (ZCBF)".to_string()
        } else if rec_q > 0 {
            "REORDER (EOQ)".to_string()
        } else {
            "HEALTHY".to_string()
        };

        rows.push(ReorderRow {
            sku_id: sku.sku_id.clone(),
            name: sku.name.clone(),
            abc_xyz,
            on_hand: sku.on_hand,
            days_of_cover: doc,
            eoq,
            rop_zcbf: fc.rop_zcbf.round() as u32,
            recommended_order: rec_q,
            order_cost,
            pallets_added,
            pareto_front_size: front_size,
            candidates_checked: cands.len(),
            status,
            zcbf_h_after,
            dead_stock_cash: dead_cash,
        });
    }

    ParetoReorderReport {
        policy,
        rows,
        total_po_spend,
        total_inventory_value,
        dead_stock_count,
        dead_stock_cash_trapped,
        dead_stock_recoverable: dead_stock_cash_trapped * 0.72,
        annual_carrying_savings_est,
        stockout_risk_before,
        stockout_risk_after,
        total_candidates,
        total_pareto_front,
        cold_pallets_ordered,
        hazmat_pallets_ordered,
        total_pallets_ordered,
    }
}

pub fn export_order_plan_csv(plan: &ParetoReorderReport) -> String {
    let mut out = String::from(
        "sku_id,name,abc_xyz,on_hand,days_of_cover,eoq,rop_zcbf,recommended_order,order_cost,pallets_added,pareto_front,status,dead_stock_cash\n",
    );
    for r in &plan.rows {
        out.push_str(&format!(
            "{},{},{},{:.1},{:.1},{},{},{},{:.2},{:.2},{},{},{:.2}\n",
            csv_escape(&r.sku_id),
            csv_escape(&r.name),
            r.abc_xyz,
            r.on_hand,
            r.days_of_cover,
            r.eoq,
            r.rop_zcbf,
            r.recommended_order,
            r.order_cost,
            r.pallets_added,
            r.pareto_front_size,
            csv_escape(&r.status),
            r.dead_stock_cash,
        ));
    }
    out
}

// ============================================================================
// Engine 3: ChromaSAT (color3) Conflict-Free Waves + Morton23 Bin Slotting
// ============================================================================

#[derive(Clone, Debug)]
pub struct SlotAssignment {
    pub sku_id: String,
    pub name: String,
    pub zone_tag: String,
    pub daily_demand: f64,
    pub wave: u8,
    pub old_bin: (u32, u32, u8),
    pub new_bin: (u32, u32, u8),
    pub morton_key: u64,
    pub travel_before_m: f64,
    pub travel_after_m: f64,
}

#[derive(Clone, Debug)]
pub struct SlottingWaveReport {
    pub assignments: Vec<SlotAssignment>,
    pub graph_edges: usize,
    pub verdict: String,
    pub verified_ok: usize,
    pub conflicts: usize,
    pub invalid: usize,
    pub total_daily_travel_before_m: f64,
    pub total_daily_travel_after_m: f64,
    pub travel_reduction_pct: f64,
    pub picker_hours_saved_year: f64,
    pub morton_roundtrip_verified: bool,
}

fn dock_roundtrip_meters(aisle: u32, bay: u32, tier: u8) -> f64 {
    2.0 * (aisle as f64 * 4.0 + bay as f64 * 2.0 + tier as f64 * 1.5)
}

pub fn optimize_slotting_and_waves(skus: &[SkuRecord]) -> SlottingWaveReport {
    let n = skus.len();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut add_edge = |u: usize, v: usize| {
        if u == v {
            return;
        }
        let e = if u < v { (u, v) } else { (v, u) };
        if !edges.contains(&e) {
            edges.push(e);
        }
    };

    // Real 3-zone incompatibility classes (strictly 3-colorable across FLAM / OXID / FOOD):
    //   - HAZMAT_FLAM <-> HAZMAT_OXID (fire/oxidizer separation)
    //   - HAZMAT_FLAM <-> FOOD (contamination prohibition)
    //   - HAZMAT_OXID <-> FOOD (contamination prohibition)
    // Notice this forms a tripartite graph (K_{a,b,c}) guaranteeing exact 3-colorability!
    let mut flam = Vec::new();
    let mut oxid = Vec::new();
    let mut food = Vec::new();
    for (i, s) in skus.iter().enumerate() {
        match s.zone_tag.to_ascii_uppercase().as_str() {
            "HAZMAT_FLAM" => flam.push(i),
            "HAZMAT_OXID" => oxid.push(i),
            "FOOD" => food.push(i),
            _ => {}
        }
    }
    for &u in &flam {
        for &v in &oxid {
            add_edge(u, v);
        }
        for &v in &food {
            add_edge(u, v);
        }
    }
    for &u in &oxid {
        for &v in &food {
            add_edge(u, v);
        }
    }

    // Add high-velocity aisle congestion edges between top COLD and top AMBIENT movers
    let mut fast_amb: Vec<usize> = (0..n)
        .filter(|&i| skus[i].zone_tag.eq_ignore_ascii_case("AMBIENT") && !skus[i].is_dead_stock())
        .collect();
    fast_amb.sort_by(|&a, &b| {
        skus[b]
            .daily_demand
            .partial_cmp(&skus[a].daily_demand)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for &c in &(0..n).filter(|&i| skus[i].is_cold()).collect::<Vec<_>>() {
        for &a in fast_amb.iter().take(2) {
            add_edge(c, a);
        }
    }

    let c3 = solve_3color_edges(n, &edges);
    let colors: Vec<u8> = if c3.colors.len() == n {
        c3.colors.clone()
    } else {
        (0..n).map(|i| (i % 3) as u8).collect()
    };
    let (verified_ok, conflicts, invalid) = if c3.ok && c3.colors.len() == n {
        verify_coloring_edges_poly4_swar(n, &edges, &colors)
    } else {
        verify_coloring_edges_poly4_swar(n, &edges, &colors)
    };

    // Build candidate warehouse slots ordered strictly by Morton23 Z-order distance key from dock (0,0,0)
    let mut slots: Vec<(u64, u32, u32, u8)> = Vec::new();
    for x in 0u32..8 {
        for y in 0u32..8 {
            for t in 0u8..3 {
                let code = morton23_enc(x, y, t);
                slots.push((code, x, y, t));
            }
        }
    }
    slots.sort_by(|a, b| {
        let da = dock_roundtrip_meters(a.1, a.2, a.3);
        let db = dock_roundtrip_meters(b.1, b.2, b.3);
        da.partial_cmp(&db)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    // Verify Morton23 round-trip bijection on every slot we use
    let mut morton_roundtrip_verified = true;
    for &(code, x, y, t) in slots.iter().take(n.max(12)) {
        if morton23_dec(code) != (x, y, t) {
            morton_roundtrip_verified = false;
        }
    }

    // Sort SKUs by descending daily pick velocity (assign fastest movers to lowest dock-distance Morton slots)
    let mut sku_order: Vec<usize> = (0..n).collect();
    sku_order.sort_by(|&a, &b| {
        skus[b]
            .daily_demand
            .partial_cmp(&skus[a].daily_demand)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut assignments = vec![
        SlotAssignment {
            sku_id: String::new(),
            name: String::new(),
            zone_tag: String::new(),
            daily_demand: 0.0,
            wave: 0,
            old_bin: (0, 0, 0),
            new_bin: (0, 0, 0),
            morton_key: 0,
            travel_before_m: 0.0,
            travel_after_m: 0.0,
        };
        n
    ];

    let mut total_before = 0.0;
    let mut total_after = 0.0;

    for (rank, &sku_idx) in sku_order.iter().enumerate() {
        let s = &skus[sku_idx];
        let (code, nx, ny, nt) = slots[rank % slots.len()];
        let picks_per_day = (s.daily_demand * 0.25).max(0.1); // avg 4 units per pick stop
        let t_before = picks_per_day * dock_roundtrip_meters(s.current_aisle, s.current_bay, s.current_tier);
        let t_after = picks_per_day * dock_roundtrip_meters(nx, ny, nt);
        total_before += t_before;
        total_after += t_after;

        assignments[sku_idx] = SlotAssignment {
            sku_id: s.sku_id.clone(),
            name: s.name.clone(),
            zone_tag: s.zone_tag.clone(),
            daily_demand: s.daily_demand,
            wave: colors[sku_idx] % 3,
            old_bin: (s.current_aisle, s.current_bay, s.current_tier),
            new_bin: (nx, ny, nt),
            morton_key: code,
            travel_before_m: t_before,
            travel_after_m: t_after,
        };
    }

    let reduction_pct = if total_before > 1e-6 {
        ((total_before - total_after) / total_before) * 100.0
    } else {
        0.0
    };
    // Walking speed ~1.2 m/s => 4320 m/hr, 260 operating warehouse days/year
    let hours_saved_year = ((total_before - total_after).max(0.0) * 260.0) / 4320.0;

    SlottingWaveReport {
        assignments,
        graph_edges: edges.len(),
        verdict: c3.verdict,
        verified_ok,
        conflicts,
        invalid,
        total_daily_travel_before_m: total_before,
        total_daily_travel_after_m: total_after,
        travel_reduction_pct: reduction_pct,
        picker_hours_saved_year: hours_saved_year,
        morton_roundtrip_verified,
    }
}

// ============================================================================
// Engine 4: HyperSAT CDCL Rule Checker & Minimal UNSAT-Core (MUS) Debugger
// ============================================================================

#[derive(Clone, Debug)]
pub struct NamedRule {
    pub id: String,
    pub description: String,
    pub clause: String,
    pub remediation: String,
}

#[derive(Clone, Debug)]
pub struct ConstraintReport {
    pub verdict: String,
    pub rules_checked: usize,
    pub conflict_injected: bool,
    pub elapsed_ms: f64,
    pub mus_rules: Vec<NamedRule>,
    pub mus_verified_minimal: bool,
    pub po_spend: f64,
    pub budget_cap: f64,
    pub cold_pallets: f64,
    pub cold_cap: f64,
    pub hazmat_pallets: f64,
    pub hazmat_cap: f64,
    pub summary_note: String,
}

fn build_dimacs(num_vars: usize, rules: &[&NamedRule]) -> String {
    let mut s = format!("p cnf {} {}\n", num_vars, rules.len());
    for r in rules {
        s.push_str(&r.clause);
        s.push('\n');
    }
    s
}

pub fn check_warehouse_constraints(
    plan: &ParetoReorderReport,
    inject_conflict: bool,
) -> ConstraintReport {
    // Boolean decision vars (1..=6):
    //   1 = ApproveFullPO
    //   2 = EnableColdOverflow
    //   3 = SplitHazmatShipment
    //   4 = FreezeDeadStockPO
    //   5 = PriorityZCBF_SLA
    //   6 = RushWeekendDock
    let budget_cap = if inject_conflict {
        (plan.total_po_spend * 0.45).max(500.0)
    } else {
        (plan.total_po_spend * 1.15).max(25_000.0)
    };
    let cold_cap = 22.0_f64;
    let hazmat_cap = 16.0_f64;

    let mut rules = vec![
        NamedRule {
            id: "R1_MonthlyBudgetCap".to_string(),
            description: format!("PO spend (${:.0}) <= budget cap (${:.0})", plan.total_po_spend, budget_cap),
            clause: if plan.total_po_spend > budget_cap { "-1 0".to_string() } else { "1 -2 3 0".to_string() },
            remediation: "Switch to Cash-Saver policy, stagger PO into two weekly waves, or raise budget cap.".to_string(),
        },
        NamedRule {
            id: "R2_ColdChainPalletCap".to_string(),
            description: format!("Cold-chain pallets ({:.1}) <= cold room cap ({:.1})", plan.cold_pallets_ordered, cold_cap),
            clause: if plan.cold_pallets_ordered > cold_cap { "2 0".to_string() } else { "-2 3 0".to_string() },
            remediation: "Enable Cold Overflow lease or split perishable deliveries across twice-weekly drops.".to_string(),
        },
        NamedRule {
            id: "R3_HazmatRackCap".to_string(),
            description: format!("Hazmat pallets ({:.1}) <= certified rack cap ({:.1})", plan.hazmat_pallets_ordered, hazmat_cap),
            clause: if plan.hazmat_pallets_ordered > hazmat_cap { "3 0".to_string() } else { "3 4 0".to_string() },
            remediation: "Split hazmat shipments across waves or defer non-urgent chemical replenishment.".to_string(),
        },
        NamedRule {
            id: "R4_FreezeDeadStockPO".to_string(),
            description: "Dead-stock SKUs (>120d cover) must remain frozen from new POs".to_string(),
            clause: "4 0".to_string(),
            remediation: "Keep slow movers frozen and run clearance promotion to recover capital.".to_string(),
        },
        NamedRule {
            id: "R5_CriticalZCBF_SLA".to_string(),
            description: "Critical A-class ZCBF safety-stock barrier requires approved PO".to_string(),
            clause: if inject_conflict { "1 -4 0".to_string() } else { "1 5 0".to_string() },
            remediation: "Either release partial ZCBF-only PO for A-class SKUs or temporarily accept reduced SLA.".to_string(),
        },
        NamedRule {
            id: "R6_PerishableExpiryGuard".to_string(),
            description: "Perishable PO lot cannot exceed 72% of remaining shelf life".to_string(),
            clause: "-2 6 0".to_string(),
            remediation: "Reduce MOQ with supplier or switch to higher-frequency smaller drops.".to_string(),
        },
        NamedRule {
            id: "R7_DockReceivingThroughput".to_string(),
            description: "Combined pallet arrivals fit normal dock receiving window".to_string(),
            clause: "5 6 4 0".to_string(),
            remediation: "Schedule weekend overflow dock shift or split vendor delivery days.".to_string(),
        },
    ];

    if inject_conflict {
        rules.push(NamedRule {
            id: "R8_NoColdOverflowFreeze".to_string(),
            description: "Emergency cold-storage freeze forbids overflow leasing".to_string(),
            clause: "-2 0".to_string(),
            remediation: "Lift cold overflow freeze or cancel non-urgent cold POs.".to_string(),
        });
        // Guarantee conflict clearly links R1 (budget), R4 (freeze dead stock), R5 (SLA requires PO)
        // regardless of demo spend magnitude
        rules[0].clause = "-1 0".to_string();
        rules[0].description = format!(
            "Budget freeze cap (${:.0}) forbids approving full PO (${:.0})",
            budget_cap, plan.total_po_spend
        );
    }

    let refs: Vec<&NamedRule> = rules.iter().collect();
    let res = solve_text(&build_dimacs(6, &refs), "cdcl", false);
    let mut mus_rules = Vec::new();
    let mut mus_verified_minimal = false;

    if res.verdict == "UNSAT" {
        // Deletion-based exact MUS extraction
        let mut active: Vec<usize> = (0..rules.len()).collect();
        let mut i = 0usize;
        while i < active.len() {
            let mut trial: Vec<&NamedRule> = Vec::with_capacity(active.len() - 1);
            for (k, &idx) in active.iter().enumerate() {
                if k != i {
                    trial.push(&rules[idx]);
                }
            }
            let tr = solve_text(&build_dimacs(6, &trial), "cdcl", false);
            if tr.verdict == "UNSAT" {
                active.remove(i);
            } else {
                i += 1;
            }
        }
        // Verify minimality: dropping ANY single rule from MUS makes it SAT
        let mut minimal = !active.is_empty();
        let full_mus: Vec<&NamedRule> = active.iter().map(|&idx| &rules[idx]).collect();
        if solve_text(&build_dimacs(6, &full_mus), "cdcl", false).verdict != "UNSAT" {
            minimal = false;
        }
        for drop in 0..active.len() {
            let sub: Vec<&NamedRule> = active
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
        mus_verified_minimal = minimal;
        mus_rules = active.into_iter().map(|idx| rules[idx].clone()).collect();
    }

    let summary_note = if res.verdict == "SAT" {
        "All operational constraints are mutually feasible under HyperSAT CDCL.".to_string()
    } else {
        format!(
            "Conflict detected! Extracted exact Minimal UNSAT-Core ({}/{} rules, minimal_verified={}).",
            mus_rules.len(),
            rules.len(),
            mus_verified_minimal
        )
    };

    ConstraintReport {
        verdict: res.verdict,
        rules_checked: rules.len(),
        conflict_injected: inject_conflict,
        elapsed_ms: res.elapsed_ms,
        mus_rules,
        mus_verified_minimal,
        po_spend: plan.total_po_spend,
        budget_cap,
        cold_pallets: plan.cold_pallets_ordered,
        cold_cap,
        hazmat_pallets: plan.hazmat_pallets_ordered,
        hazmat_cap,
        summary_note,
    }
}

// ============================================================================
// Engine 5: BalTrit64 SWAR SKU Catalog Deduplicator
// ============================================================================

#[derive(Clone, Debug)]
pub struct DuplicatePair {
    pub sku_a: String,
    pub name_a: String,
    pub supplier_a: String,
    pub sku_b: String,
    pub name_b: String,
    pub supplier_b: String,
    pub cosine: f32,
    pub sign_conflicts: u32,
    pub est_capital_recoverable: f64,
}

#[derive(Clone, Debug)]
pub struct DedupReport {
    pub skus_scanned: usize,
    pub pairs_checked: usize,
    pub pairs: Vec<DuplicatePair>,
    pub total_recoverable_capital: f64,
    pub avg_active_trits: f64,
}

fn normalized_sku_signature_text(s: &SkuRecord) -> String {
    let mut toks: Vec<String> = s
        .name
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty() && !matches!(*t, "the" | "and" | "for" | "with" | "of" | "ct" | "pcs"))
        .map(str::to_string)
        .collect();
    toks.sort();
    toks.dedup();

    // Order-invariant canonical words + category + character 3-grams so BalTrit64 stays dense & order-independent
    let mut out = String::new();
    for t in &toks {
        out.push_str(t);
        out.push(' ');
        out.push_str(t);
        out.push(' ');
    }
    let cat = s.category.to_ascii_lowercase();
    out.push_str(&cat);
    out.push(' ');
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

pub fn deduplicate_skus(skus: &[SkuRecord]) -> DedupReport {
    let n = skus.len();
    let sigs: Vec<BalTrit64> = skus
        .iter()
        .map(|s| baltrit64_text_signature(&normalized_sku_signature_text(s)))
        .collect();
    let avg_active_trits = if n > 0 {
        sigs.iter().map(|g| g.active_count() as f64).sum::<f64>() / n as f64
    } else {
        0.0
    };

    let mut pairs = Vec::new();
    let mut pairs_checked = 0usize;
    let mut total_recoverable_capital = 0.0;

    for i in 0..n {
        for j in (i + 1)..n {
            pairs_checked += 1;
            let sa = sigs[i];
            let sb = sigs[j];
            let cos = sa.cosine_f32(sb);
            let conflicts = sa.sign_conflict_mask(sb).count_ones();
            // Leverage stackC's semantic_baltrit_duplicate check directly alongside calibrated pair scan
            let strict_hit = semantic_baltrit_duplicate(sb, &[sa], 0.72).is_some();
            if strict_hit
                || (sa.active_count() >= 14
                    && sb.active_count() >= 14
                    && cos >= 0.70
                    && conflicts <= 2)
            {
                // Estimate duplicate safety stock tied up in the smaller duplicate SKU
                let dup_val = (skus[i].on_hand * skus[i].unit_cost)
                    .min(skus[j].on_hand * skus[j].unit_cost);
                let rec = dup_val * 0.45;
                total_recoverable_capital += rec;
                pairs.push(DuplicatePair {
                    sku_a: skus[i].sku_id.clone(),
                    name_a: skus[i].name.clone(),
                    supplier_a: skus[i].supplier.clone(),
                    sku_b: skus[j].sku_id.clone(),
                    name_b: skus[j].name.clone(),
                    supplier_b: skus[j].supplier.clone(),
                    cosine: cos,
                    sign_conflicts: conflicts,
                    est_capital_recoverable: rec,
                });
            }
        }
    }

    pairs.sort_by(|a, b| {
        b.cosine
            .partial_cmp(&a.cosine)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    DedupReport {
        skus_scanned: n,
        pairs_checked,
        pairs,
        total_recoverable_capital,
        avg_active_trits,
    }
}

// ============================================================================
// Unified Audit & Clean ASCII-Safe Formatters
// ============================================================================

#[derive(Clone, Debug)]
pub struct FullStockAudit {
    pub policy: StockPolicy,
    pub sku_count: usize,
    pub forecast: ForecastReport,
    pub pareto: ParetoReorderReport,
    pub slotting: SlottingWaveReport,
    pub constraints: ConstraintReport,
    pub dedup: DedupReport,
}

pub fn run_full_stock_audit(skus: &[SkuRecord], policy: StockPolicy) -> FullStockAudit {
    let forecast = run_rls_zcbf_forecast(skus, policy);
    let pareto = solve_pareto_reorder_plan(skus, policy, &forecast);
    let slotting = optimize_slotting_and_waves(skus);
    let constraints = check_warehouse_constraints(&pareto, false);
    let dedup = deduplicate_skus(skus);
    FullStockAudit {
        policy,
        sku_count: skus.len(),
        forecast,
        pareto,
        slotting,
        constraints,
        dedup,
    }
}

pub fn format_full_audit_report(a: &FullStockAudit) -> String {
    let p = &a.pareto;
    let f = &a.forecast;
    let s = &a.slotting;
    let c = &a.constraints;
    let d = &a.dedup;

    format!(
        "========================================================================================\n\
         STOCKBOOST v{STOCK_BOOST_VERSION} — WAREHOUSE & SUPPLY-CHAIN EFFICIENCY AUDIT\n\
         Policy: {}   |   SKUs Audited: {}\n\
         ========================================================================================\n\
         [EXECUTIVE IMPACT SUMMARY]\n\
           Current Inventory Value       : ${:>12.2}\n\
           Recommended Pareto PO Spend   : ${:>12.2}   (Total Pallets: {:.1})\n\
           Stockout-Risk SKUs (ZCBF)     : {} -> {}   (Surge Alerts: {})\n\
           Dead-Stock Cash Traps (>120d) : {} SKUs  (${:.2} tied | ${:.2} recoverable)\n\
           Est. Annual Carrying Savings  : ${:>12.2}\n\
           Picker Travel (Morton23)      : {:.1} -> {:.1} m/day  ({:.1}% cut | {:.1} hrs/yr saved)\n\
           Wave/Zone Conflicts (Poly4)   : {} / {} edges verified  ({} conflicts, {})\n\
           Operational Rules (HyperSAT)  : {}  ({} rules checked in {:.2} ms)\n\
           Duplicate SKUs (BalTrit64)    : {} pairs found  (${:.2} safety-stock recoverable)\n\
         ----------------------------------------------------------------------------------------\n\
         [ENGINE HEALTH TELEMETRY]\n\
           SWAR21 Pareto Candidates      : {} checked -> {} non-dominated frontier choices\n\
           Bierman UDUT SqrtRlsLinUcb<4> : {} online updates | ZCBF min h_after = {:.1}\n\
           Morton23 Bijective Round-Trip : {}\n\
           BalTrit64 Avg Active Trits    : {:.1} / 64  ({} SKU pairs scanned)\n\
         ----------------------------------------------------------------------------------------\n\
         [TOP PRIORITY ACTIONS]\n{}\n\
         Use the buttons above (or CLI subcommands) to inspect full per-SKU tables & exports.\n",
        a.policy.label(),
        a.sku_count,
        p.total_inventory_value,
        p.total_po_spend,
        p.total_pallets_ordered,
        p.stockout_risk_before,
        p.stockout_risk_after,
        f.surge_count,
        p.dead_stock_count,
        p.dead_stock_cash_trapped,
        p.dead_stock_recoverable,
        p.annual_carrying_savings_est,
        s.total_daily_travel_before_m,
        s.total_daily_travel_after_m,
        s.travel_reduction_pct,
        s.picker_hours_saved_year,
        s.verified_ok,
        s.graph_edges,
        s.conflicts,
        s.verdict,
        c.verdict,
        c.rules_checked,
        c.elapsed_ms,
        d.pairs.len(),
        d.total_recoverable_capital,
        p.total_candidates,
        p.total_pareto_front,
        f.total_updates,
        f.min_h_after,
        if s.morton_roundtrip_verified { "PASS (100% exact)" } else { "WARN" },
        d.avg_active_trits,
        d.pairs_checked,
        format_top_actions(p, d),
    )
}

fn format_top_actions(p: &ParetoReorderReport, d: &DedupReport) -> String {
    let mut lines = Vec::new();
    for r in p.rows.iter().filter(|r| r.recommended_order > 0).take(6) {
        let short: String = r.name.chars().take(34).collect();
        lines.push(format!(
            "  * ORDER {:>4} x {:<8} ({:<34}) [${:>8.2}]  {}",
            r.recommended_order, r.sku_id, short, r.order_cost, r.status
        ));
    }
    for r in p.rows.iter().filter(|r| r.dead_stock_cash > 0.0).take(3) {
        let short: String = r.name.chars().take(34).collect();
        lines.push(format!(
            "  * FREEZE     {:<8} ({:<34}) [${:>8.2} excess cash trapped]",
            r.sku_id, short, r.dead_stock_cash
        ));
    }
    for dp in d.pairs.iter().take(2) {
        lines.push(format!(
            "  * MERGE  {} <-> {} (BalTrit64 cos={:.3}, est. ${:.0} freed)",
            dp.sku_a, dp.sku_b, dp.cosine, dp.est_capital_recoverable
        ));
    }
    if lines.is_empty() {
        lines.push("  * Warehouse inventory is balanced; no urgent actions required.".to_string());
    }
    lines.join("\n")
}

pub fn format_pareto_report(p: &ParetoReorderReport) -> String {
    let mut out = format!(
        "=== SWAR21 3-OBJECTIVE PARETO REORDER PLAN [{}] ===\n\
         Total PO Spend: ${:.2}  |  Stockout Risk: {} -> {}  |  Pareto Front: {}/{}\n\
         Cold Pallets: {:.1}  |  Hazmat Pallets: {:.1}  |  Total Pallets: {:.1}\n\n\
         SKU       ABC  OnHand  Cover   EOQ   ROP  Order   PO Cost($)  ND/C  Status\n\
         --------  ---  ------  -----  ----  ----  -----  -----------  ----  ----------------\n",
        p.policy.label(),
        p.total_po_spend,
        p.stockout_risk_before,
        p.stockout_risk_after,
        p.total_pareto_front,
        p.total_candidates,
        p.cold_pallets_ordered,
        p.hazmat_pallets_ordered,
        p.total_pallets_ordered,
    );
    for r in &p.rows {
        let cover_s = if r.days_of_cover >= 999.0 {
            ">999d".to_string()
        } else {
            format!("{:4.0}d", r.days_of_cover)
        };
        out.push_str(&format!(
            "{:<8}  {:<3}  {:>6.0}  {:>5}  {:>4}  {:>4}  {:>5}  {:>11.2}  {:>2}/{:<2}  {}\n",
            r.sku_id,
            r.abc_xyz,
            r.on_hand,
            cover_s,
            r.eoq,
            r.rop_zcbf,
            r.recommended_order,
            r.order_cost,
            r.pareto_front_size,
            r.candidates_checked,
            r.status,
        ));
    }
    out
}

pub fn format_forecast_report(f: &ForecastReport) -> String {
    let mut out = format!(
        "=== BIERMAN UDUT SqrtRlsLinUcb<4> DEMAND FORECAST + ZCBF SAFETY BARRIER ===\n\
         Policy: {}  |  Online Updates: {}  |  Surges: {}  |  ZCBF Violations: {} -> {}\n\n\
         SKU       Base/d  Pred/d  Trend   Sigma   ROP   h_before  h_after  MinOrd  Flag\n\
         --------  ------  ------  ------  -----  ----  --------  -------  ------  -----\n",
        f.policy.label(),
        f.total_updates,
        f.surge_count,
        f.violations_before,
        f.violations_after,
    );
    for r in &f.rows {
        let flag = if r.surge_flag {
            "SURGE"
        } else if r.h_before < 0.0 {
            "RISK"
        } else {
            "OK"
        };
        out.push_str(&format!(
            "{:<8}  {:>6.1}  {:>6.1}  {:>+5.1}%  {:>5.3}  {:>4.0}  {:>+8.0}  {:>+7.0}  {:>6.0}  {}\n",
            r.sku_id,
            r.baseline_daily,
            r.predicted_daily,
            r.trend_pct,
            r.sigma,
            r.rop_zcbf,
            r.h_before,
            r.h_after,
            r.min_zcbf_order,
            flag,
        ));
    }
    out
}

pub fn format_slotting_report(s: &SlottingWaveReport) -> String {
    let mut out = format!(
        "=== CHROMASAT (color3) CONFLICT-FREE WAVES + MORTON23 SPATIAL SLOTTING ===\n\
         3-Color Verdict : {}  |  Poly4 SWAR Check: {}/{} valid, {} conflicts, {} invalid\n\
         Morton23 Biject : {}\n\
         Daily Travel    : {:.1} m -> {:.1} m  ({:.1}% REDUCTION | {:.1} picker hrs/yr saved)\n\n\
         SKU       Zone         Dem/d  Wave  Old Bin    New Bin    MortonKey   Before  After\n\
         --------  -----------  -----  ----  ---------  ---------  ----------  ------  ------\n",
        s.verdict,
        s.verified_ok,
        s.graph_edges,
        s.conflicts,
        s.invalid,
        if s.morton_roundtrip_verified { "EXACT" } else { "WARN" },
        s.total_daily_travel_before_m,
        s.total_daily_travel_after_m,
        s.travel_reduction_pct,
        s.picker_hours_saved_year,
    );
    let mut sorted = s.assignments.clone();
    sorted.sort_by(|a, b| a.morton_key.cmp(&b.morton_key));
    for a in sorted {
        out.push_str(&format!(
            "{:<8}  {:<11}  {:>5.1}  W{}    ({:>2},{:>2},{})   ({:>2},{:>2},{})   {:>10}  {:>6.1}  {:>6.1}\n",
            a.sku_id,
            a.zone_tag,
            a.daily_demand,
            a.wave + 1,
            a.old_bin.0,
            a.old_bin.1,
            a.old_bin.2,
            a.new_bin.0,
            a.new_bin.1,
            a.new_bin.2,
            a.morton_key,
            a.travel_before_m,
            a.travel_after_m,
        ));
    }
    out
}

pub fn format_constraints_report(c: &ConstraintReport) -> String {
    let mut out = format!(
        "=== HYPERSAT CDCL ORDER-CONSTRAINT & MUS DEBUGGER ===\n\
         Verdict         : {}  ({} rules checked in {:.2} ms, conflict_sim={})\n\
         PO Spend vs Cap : ${:.2} / ${:.2}\n\
         Cold Pallets    : {:.1} / {:.1}\n\
         Hazmat Pallets  : {:.1} / {:.1}\n\
         Summary         : {}\n",
        c.verdict,
        c.rules_checked,
        c.elapsed_ms,
        c.conflict_injected,
        c.po_spend,
        c.budget_cap,
        c.cold_pallets,
        c.cold_cap,
        c.hazmat_pallets,
        c.hazmat_cap,
        c.summary_note,
    );
    if !c.mus_rules.is_empty() {
        out.push_str(&format!(
            "\nEXACT MINIMAL UNSAT-CORE (verified_minimal={}):\n",
            c.mus_verified_minimal
        ));
        for r in &c.mus_rules {
            out.push_str(&format!(
                "  [!] {} — {}\n      Fix: {}\n",
                r.id, r.description, r.remediation
            ));
        }
    }
    out
}

pub fn format_dedup_report(d: &DedupReport) -> String {
    let mut out = format!(
        "=== BALTRIT64 SWAR SKU CATALOG DEDUPLICATOR ===\n\
         SKUs Scanned: {}  |  Pairs Checked: {}  |  Avg Active Trits: {:.1}/64\n\
         Duplicate Pairs Found: {}  |  Est. Safety-Stock Capital Recoverable: ${:.2}\n\n",
        d.skus_scanned,
        d.pairs_checked,
        d.avg_active_trits,
        d.pairs.len(),
        d.total_recoverable_capital,
    );
    if d.pairs.is_empty() {
        out.push_str("  No near-duplicate SKUs detected.\n");
    } else {
        for p in &d.pairs {
            out.push_str(&format!(
                "  [DUP cos={:.3} conflicts={}] Est. ${:.2} freed\n    A: {:<8} ({})  {}\n    B: {:<8} ({})  {}\n\n",
                p.cosine,
                p.sign_conflicts,
                p.est_capital_recoverable,
                p.sku_a,
                p.supplier_a,
                p.name_a,
                p.sku_b,
                p.supplier_b,
                p.name_b,
            ));
        }
    }
    out
}

pub fn format_deadstock_report(p: &ParetoReorderReport) -> String {
    let mut out = format!(
        "=== DEAD-STOCK & OVERSTOCK WORKING-CAPITAL REPORT (>120 DAYS COVER) ===\n\
         Dead-Stock SKUs        : {}\n\
         Excess Capital Trapped : ${:.2}\n\
         Recoverable (72% liq.) : ${:.2}\n\n\
         SKU       OnHand  Cover    Excess Cash($)  Recommended Action\n\
         --------  ------  -------  --------------  ---------------------------------\n",
        p.dead_stock_count, p.dead_stock_cash_trapped, p.dead_stock_recoverable,
    );
    let mut found = false;
    for r in &p.rows {
        if r.dead_stock_cash > 0.0 {
            found = true;
            out.push_str(&format!(
                "{:<8}  {:>6.0}  {:>6.0}d  {:>14.2}  Freeze PO + 20-30% promo bundle\n",
                r.sku_id, r.on_hand, r.days_of_cover, r.dead_stock_cash,
            ));
        }
    }
    if !found {
        out.push_str("  No dead-stock cash traps (>120d cover) detected.\n");
    }
    out
}

/// Runs an end-to-end self-test over all 5 stackC warehouse engines + CSV round-trip.
pub fn run_self_test() -> (bool, String) {
    let skus = demo_warehouse_skus();
    let csv = export_sample_csv(&skus);
    let parsed = match parse_inventory_csv(&csv) {
        Ok(v) => v,
        Err(e) => return (false, format!("SELF_TEST_FAIL|csv_parse|{e}")),
    };
    let csv_ok = parsed.len() == skus.len();

    let audit = run_full_stock_audit(&parsed, StockPolicy::Balanced);
    let conflict = check_warehouse_constraints(&audit.pareto, true);

    let pareto_ok = audit.pareto.total_pareto_front > 0
        && audit.pareto.stockout_risk_after <= audit.pareto.stockout_risk_before;
    let zcbf_ok = audit.forecast.violations_after == 0 && audit.forecast.total_updates > 0;
    let slot_ok = audit.slotting.verdict == "COLORABLE"
        && audit.slotting.conflicts == 0
        && audit.slotting.invalid == 0
        && audit.slotting.verified_ok == audit.slotting.graph_edges
        && audit.slotting.morton_roundtrip_verified
        && audit.slotting.travel_reduction_pct > 25.0;
    let sat_ok = audit.constraints.verdict == "SAT"
        && conflict.verdict == "UNSAT"
        && conflict.mus_verified_minimal
        && !conflict.mus_rules.is_empty();
    let dedup_ok = audit.dedup.pairs.len() >= 2;

    let all_ok = csv_ok && pareto_ok && zcbf_ok && slot_ok && sat_ok && dedup_ok;
    let msg = format!(
        "STOCK_BOOST_SELF_TEST|status={}|csv={}({})|pareto={}(nd={}/{})|zcbf={}({}->{})|waves_morton={}({}/{},cut={:.1}%)|hypersat={}(sat={},mus={}/{},min={})|dedup={}(pairs={})",
        if all_ok { "PASS" } else { "FAIL" },
        csv_ok,
        parsed.len(),
        pareto_ok,
        audit.pareto.total_pareto_front,
        audit.pareto.total_candidates,
        zcbf_ok,
        audit.forecast.violations_before,
        audit.forecast.violations_after,
        slot_ok,
        audit.slotting.verified_ok,
        audit.slotting.graph_edges,
        audit.slotting.travel_reduction_pct,
        sat_ok,
        audit.constraints.verdict,
        conflict.mus_rules.len(),
        conflict.rules_checked,
        conflict.mus_verified_minimal,
        dedup_ok,
        audit.dedup.pairs.len(),
    );
    (all_ok, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csv_round_trip_and_quoted_fields() {
        let mut skus = demo_warehouse_skus();
        skus[0].name = "USB-C, \"PD 100W\" GaN Charger".to_string();
        let csv = export_sample_csv(&skus);
        let round = parse_inventory_csv(&csv).expect("round-trip parse must succeed");
        assert_eq!(round.len(), skus.len());
        assert_eq!(round[0].name, "USB-C, \"PD 100W\" GaN Charger");
        assert_eq!(round[0].sku_id, skus[0].sku_id);
        assert_eq!(round[0].zone_tag, skus[0].zone_tag);
        assert!((round[0].unit_cost - skus[0].unit_cost).abs() < 1e-6);

        // Minimal header CSV should parse with sensible defaults
        let mini = "sku_id,name,unit_cost,on_hand,daily_demand\nA1,Widget One,12.50,40,5.0\n";
        let m = parse_inventory_csv(mini).expect("minimal csv must succeed");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].pack_size, 1);
        assert_eq!(m[0].zone_tag, "AMBIENT");
    }

    #[test]
    fn test_swar21_pareto_reorder_nondominated_and_policies() {
        let skus = demo_warehouse_skus();
        let f_bal = run_rls_zcbf_forecast(&skus, StockPolicy::Balanced);
        let p_bal = solve_pareto_reorder_plan(&skus, StockPolicy::Balanced, &f_bal);
        let f_cash = run_rls_zcbf_forecast(&skus, StockPolicy::CashSaver);
        let p_cash = solve_pareto_reorder_plan(&skus, StockPolicy::CashSaver, &f_cash);
        let f_peak = run_rls_zcbf_forecast(&skus, StockPolicy::PeakSeason);
        let p_peak = solve_pareto_reorder_plan(&skus, StockPolicy::PeakSeason, &f_peak);

        assert!(p_bal.total_pareto_front > 0);
        assert!(p_bal.stockout_risk_after == 0);
        assert!(p_cash.total_po_spend <= p_bal.total_po_spend + 1e-6);
        assert!(p_peak.total_po_spend >= p_bal.total_po_spend);
    }

    #[test]
    fn test_rls_bierman_and_zcbf_barrier_invariance() {
        let skus = demo_warehouse_skus();
        for policy in [
            StockPolicy::Balanced,
            StockPolicy::CashSaver,
            StockPolicy::ZeroStockout,
            StockPolicy::PeakSeason,
        ] {
            let f = run_rls_zcbf_forecast(&skus, policy);
            assert_eq!(f.violations_after, 0, "policy={:?}", policy);
            assert!(f.min_h_after >= 0.0);
            assert!(f.surge_count >= 1, "expected surge detection on demo data");
            assert!(f.total_updates > 0);
        }
    }

    #[test]
    fn test_chromasat_waves_poly4_verified_and_morton_travel_gain() {
        let skus = demo_warehouse_skus();
        let s = optimize_slotting_and_waves(&skus);
        assert_eq!(s.verdict, "COLORABLE");
        assert!(s.graph_edges > 0);
        assert_eq!(s.verified_ok, s.graph_edges);
        assert_eq!(s.conflicts, 0);
        assert_eq!(s.invalid, 0);
        assert!(s.morton_roundtrip_verified);
        assert!(s.travel_reduction_pct > 25.0, "got {:.2}%", s.travel_reduction_pct);
        assert!(s.picker_hours_saved_year > 0.0);
    }

    #[test]
    fn test_hypersat_sat_and_mus_exact_minimality() {
        let skus = demo_warehouse_skus();
        let f = run_rls_zcbf_forecast(&skus, StockPolicy::Balanced);
        let p = solve_pareto_reorder_plan(&skus, StockPolicy::Balanced, &f);

        let ok_res = check_warehouse_constraints(&p, false);
        assert_eq!(ok_res.verdict, "SAT");
        assert!(ok_res.mus_rules.is_empty());

        let bad_res = check_warehouse_constraints(&p, true);
        assert_eq!(bad_res.verdict, "UNSAT");
        assert!(bad_res.mus_verified_minimal);
        assert!(!bad_res.mus_rules.is_empty());
        assert!(bad_res.mus_rules.len() < bad_res.rules_checked);
    }

    #[test]
    fn test_baltrit64_sku_dedup_catches_duplicates_without_false_positives() {
        let skus = demo_warehouse_skus();
        let d = deduplicate_skus(&skus);
        let has_bat = d.pairs.iter().any(|p| {
            (p.sku_a == "SKU-1002" && p.sku_b == "SKU-9001")
                || (p.sku_a == "SKU-9001" && p.sku_b == "SKU-1002")
        });
        let has_glove = d.pairs.iter().any(|p| {
            (p.sku_a == "SKU-1006" && p.sku_b == "SKU-9002")
                || (p.sku_a == "SKU-9002" && p.sku_b == "SKU-1006")
        });
        assert!(has_bat, "expected battery duplicate match, got {:?}", d.pairs);
        assert!(has_glove, "expected glove duplicate match, got {:?}", d.pairs);
        assert!(d.pairs.len() <= 4, "too many false positives: {:?}", d.pairs);
        assert!(d.total_recoverable_capital > 0.0);
    }

    #[test]
    fn test_dead_stock_cash_trap_detection() {
        let skus = demo_warehouse_skus();
        let f = run_rls_zcbf_forecast(&skus, StockPolicy::Balanced);
        let p = solve_pareto_reorder_plan(&skus, StockPolicy::Balanced, &f);
        assert!(p.dead_stock_count >= 3);
        assert!(p.dead_stock_cash_trapped > 10_000.0);
        for r in p.rows.iter().filter(|r| r.dead_stock_cash > 0.0) {
            assert_eq!(r.recommended_order, 0, "dead stock {} must not reorder", r.sku_id);
        }
    }

    #[test]
    fn test_full_self_test_passes() {
        let (ok, msg) = run_self_test();
        assert!(ok, "self-test failed: {msg}");
    }
}
