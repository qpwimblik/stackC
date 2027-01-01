// Self-contained pure-Rust HyperSAT-OMEGA Engine (Zero external crates).
// Embedded by stackC Stage 0 (`src/sae.rs`) and `codegen.rs` native binaries.

pub mod hypersat_rt {
    use std::collections::{BTreeMap, HashMap};
    use std::time::Instant;

    #[derive(Clone, Debug)]
    pub struct ParsedCnf {
        pub num_vars: usize,
        pub clauses: Vec<Vec<i32>>,
    }

    #[derive(Clone, Debug)]
    pub struct SatOutcome {
        pub ok: bool,
        pub verdict: String, // "SAT" | "UNSAT" | "UNKNOWN"
        pub num_vars: usize,
        pub num_clauses: usize,
        pub reduced_vars: usize,
        pub reduced_clauses: usize,
        pub peeled: usize,
        pub sccs_merged: usize,
        pub bve_eliminated: usize,
        pub conflicts: usize,
        pub propagations: usize,
        pub flips: usize,
        pub verified: usize,
        pub mem_bytes: usize,
        pub elapsed_ms: f64,
        pub model: Vec<i8>, // 0 or 1 per variable 0..num_vars
    }

    /// Optional AI-SAT warm-start priors (phase polarities, VSIDS boost, Focused/Stable preference).
    /// Only affects search ordering; propagation, conflict learning, and verification remain 100% exact.
    #[derive(Clone, Debug, Default)]
    pub struct SatSolverPriors {
        pub target_phase: Vec<i8>,       // -1 = unset, 0 = false, 1 = true
        pub act_boost: Vec<f64>,         // non-negative initial VSIDS activity boost
        pub prefer_stable: Option<bool>, // None = default alternating Focused/Stable
        pub restart_scale: f64,          // 0.0 or 1.0 = neutral 1.0; clamped [0.5, 3.0]
    }

    #[derive(Clone, Debug)]
    pub struct XorRow {
        pub vars: Vec<usize>, // sorted active 0-based variable indices
        pub rhs: bool,        // true => XOR(vars) == 1
    }

    #[derive(Clone, Debug)]
    pub struct AssumptionOutcome {
        pub verdict: String, // "SAT" | "UNSAT" | "UNKNOWN"
        pub model: Vec<i8>,
        pub unsat_core: Vec<i32>, // signed 1-based failed assumption literals
        pub conflicts: usize,
    }

    #[inline(always)]
    pub fn enc_lit(raw: i32) -> u32 {
        debug_assert!(raw != 0 && raw != i32::MIN);
        let mag = raw.unsigned_abs();
        let v = mag.saturating_sub(1) << 1;
        if raw < 0 { v | 1 } else { v }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn dec_lit(lit: u32) -> i32 {
        let v = ((lit >> 1) + 1) as i32;
        if (lit & 1) != 0 { -v } else { v }
    }

    // -----------------------------------------------------------------------
    // 1. Streaming DIMACS CNF / Numeric / Symbolic Boolean Parser
    // -----------------------------------------------------------------------

    pub fn parse_formula(text: &str) -> ParsedCnf {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut p_vars = 0usize;
        let mut clauses: Vec<Vec<i32>> = Vec::new();

        let mut is_dimacs = false;
        for line in text.lines() {
            let t = line.trim_start();
            if t.is_empty() || t.starts_with('c') || t.starts_with('%') {
                continue;
            }
            if t.starts_with("p ") || t.starts_with("p\t") {
                let mut parts = t.split_whitespace();
                let _p = parts.next();
                let fmt = parts.next().unwrap_or("");
                if fmt == "cnf" {
                    p_vars = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0).min(16_000_000);
                    let est_c = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                    clauses.reserve(est_c.min(1_000_000));
                    is_dimacs = true;
                }
                break;
            }
            let first = t.as_bytes()[0];
            if first.is_ascii_digit() || first == b'-' {
                is_dimacs = true;
                break;
            } else {
                is_dimacs = false;
                break;
            }
        }

        let mut max_var = p_vars;

        if is_dimacs {
            let mut i = 0usize;
            let mut cur: Vec<i32> = Vec::with_capacity(4);
            let mut has_zero = false;
            while i < len {
                let b = bytes[i];
                if b <= b' ' {
                    i += 1;
                    continue;
                }
                let at_bol = i == 0 || bytes[i - 1] <= b' ';
                if at_bol && b == b'%' {
                    break;
                }
                if at_bol && (b == b'c' || b == b'p') {
                    while i < len && bytes[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                if b.is_ascii_digit() || b == b'-' {
                    let mut sign = 1i32;
                    if b == b'-' {
                        sign = -1;
                        i += 1;
                    }
                    let mut val = 0i32;
                    let mut digits = 0usize;
                    while i < len && bytes[i].is_ascii_digit() {
                        val = val.saturating_mul(10).saturating_add((bytes[i] - b'0') as i32);
                        digits += 1;
                        i += 1;
                    }
                    if digits == 0 {
                        continue;
                    }
                    if val == 0 {
                        has_zero = true;
                        clauses.push(std::mem::take(&mut cur));
                    } else {
                        let uv = (val as usize).min(16_000_000);
                        if uv > max_var {
                            max_var = uv;
                        }
                        cur.push(sign * val);
                    }
                    continue;
                }
                i += 1;
            }
            if !cur.is_empty() && !has_zero {
                clauses.clear();
                max_var = p_vars;
                for line in text.lines() {
                    let s = line.trim();
                    if s.is_empty() || s.starts_with('c') || s.starts_with('p') || s.starts_with('%') {
                        continue;
                    }
                    let mut cl = Vec::new();
                    for tok in s.split_whitespace() {
                        if let Ok(n) = tok.parse::<i32>() {
                            if n != 0 {
                                let uv = n.unsigned_abs() as usize;
                                if uv > max_var {
                                    max_var = uv;
                                }
                                cl.push(n);
                            }
                        }
                    }
                    if !cl.is_empty() {
                        clauses.push(cl);
                    }
                }
            } else if !cur.is_empty() {
                clauses.push(cur);
            }
        } else {
            // Symbolic CNF: "(x1 | ~x2 | x3) & (~x1 | x2 | x4)"
            let mut norm = String::with_capacity(text.len() + 16);
            let mut normalized = text
                .replace("&&", "&")
                .replace("/\\", "&")
                .replace("||", "|")
                .replace("\\/", "|")
                .replace(['!', '\u{00AC}'], "~");
            // Handle word operators cleanly
            for kw in [" AND ", " and ", " & "] {
                normalized = normalized.replace(kw, "&");
            }
            for kw in [" OR ", " or ", " v "] {
                normalized = normalized.replace(kw, "|");
            }
            for kw in ["NOT ", "not "] {
                normalized = normalized.replace(kw, "~");
            }
            norm.push_str(&normalized);

            let mut name_map: HashMap<String, usize> = HashMap::new();
            for raw_cl in norm.split(|c: char| c == '&' || c == ';' || c == '\n' || c == '\r') {
                let s = raw_cl.replace(['(', ')'], " ");
                let s = s.trim();
                if s.is_empty() || s.starts_with("c ") || s.starts_with('#') {
                    continue;
                }
                let mut cl = Vec::new();
                for raw_tok in s.split(|c: char| c == '|' || c == ',' || c.is_whitespace()) {
                    let mut tok = raw_tok.trim();
                    if tok.is_empty() || tok == "0" {
                        continue;
                    }
                    let mut neg = false;
                    while let Some(rest) = tok.strip_prefix('~').or_else(|| tok.strip_prefix('-')) {
                        neg = !neg;
                        tok = rest;
                    }
                    if tok.is_empty() {
                        continue;
                    }
                    let next_id = name_map.len() + 1;
                    let id = *name_map.entry(tok.to_string()).or_insert(next_id);
                    if id > max_var {
                        max_var = id;
                    }
                    cl.push(if neg { -(id as i32) } else { id as i32 });
                }
                if !cl.is_empty() {
                    clauses.push(cl);
                }
            }
        }

        ParsedCnf { num_vars: max_var, clauses }
    }

    pub fn verify_clauses_model(clauses: &[Vec<i32>], model: &[i8]) -> usize {
        let mut sat = 0usize;
        for cl in clauses {
            let mut ok = false;
            for &lit in cl {
                let v = (lit.unsigned_abs() as usize).saturating_sub(1);
                if v < model.len() {
                    let val = model[v];
                    if (lit > 0 && val == 1) || (lit < 0 && val == 0) {
                        ok = true;
                        break;
                    }
                }
            }
            if ok {
                sat += 1;
            }
        }
        sat
    }

    // -----------------------------------------------------------------------
    // 2. Preset Benchmark Generators
    // -----------------------------------------------------------------------

    fn gen_planted_3sat(n: usize, ratio: f64, seed: u32) -> String {
        let mut rng = if seed == 0 { 1337u32 } else { seed };
        let mut next_f = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng as f64) / 4294967296.0
        };
        let m = ((n as f64) * ratio).round().max(1.0) as usize;
        let mut out = String::with_capacity(m * 16 + 64);
        out.push_str(&format!("p cnf {} {}\n", n, m));
        let mut secret = vec![0i8; n + 1];
        for v in 1..=n {
            secret[v] = if next_f() < 0.5 { 1 } else { -1 };
        }
        for _ in 0..m {
            let a = 1 + (next_f() * n as f64) as usize % n;
            let mut b = 1 + (next_f() * n as f64) as usize % n;
            if n > 1 && b == a {
                b = (b % n) + 1;
            }
            let mut d = 1 + (next_f() * n as f64) as usize % n;
            while n > 2 && (d == a || d == b) {
                d = (d % n) + 1;
            }
            let mut s1 = if next_f() < 0.5 { 1i32 } else { -1 };
            let mut s2 = if next_f() < 0.5 { 1i32 } else { -1 };
            let mut s3 = if next_f() < 0.5 { 1i32 } else { -1 };
            if s1 as i8 != secret[a] && s2 as i8 != secret[b] && s3 as i8 != secret[d] {
                let pick = (next_f() * 3.0) as usize % 3;
                match pick {
                    0 => s1 = secret[a] as i32,
                    1 => s2 = secret[b] as i32,
                    _ => s3 = secret[d] as i32,
                }
            }
            out.push_str(&format!("{} {} {} 0\n", s1 * (a as i32), s2 * (b as i32), s3 * (d as i32)));
        }
        out
    }

    fn gen_php(pigeons: usize, holes: usize) -> String {
        let vid = |p: usize, h: usize| -> i32 { (p * holes + h + 1) as i32 };
        let mut cls: Vec<String> = Vec::new();
        for p in 0..pigeons {
            let mut row = Vec::with_capacity(holes + 1);
            for h in 0..holes {
                row.push(vid(p, h).to_string());
            }
            row.push("0".into());
            cls.push(row.join(" "));
        }
        for h in 0..holes {
            for p1 in 0..pigeons {
                for p2 in (p1 + 1)..pigeons {
                    cls.push(format!("{} {} 0", -vid(p1, h), -vid(p2, h)));
                }
            }
        }
        format!("p cnf {} {}\n{}\n", pigeons * holes, cls.len(), cls.join("\n"))
    }

    fn gen_xor_hybrid_3sat(n: usize, seed: u32) -> String {
        let mut rng = if seed == 0 { 4242u32 } else { seed };
        let mut next_f = || -> f64 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng as f64) / 4294967296.0
        };
        let mut secret = vec![0i8; n + 1];
        for v in 1..=n {
            secret[v] = if next_f() < 0.5 { 1 } else { -1 };
        }
        let mut cls: Vec<String> = Vec::new();
        // ~35% XOR chain pairs: (a | b) & (-a | -b)
        // Choosing non-adjacent pairs that agree with secret[a] != secret[b] or secret[a] == secret[b]
        let n_xor = (n / 3).max(2);
        for k in 0..n_xor {
            let a = 1 + ((k * 3) % n);
            let b = 1 + ((k * 3 + 1) % n);
            if a == b { continue; }
            if secret[a] != secret[b] {
                // a != b => (a v b) & (~a v ~b)
                cls.push(format!("{} {} 0", a, b));
                cls.push(format!("{} {} 0", -(a as i32), -(b as i32)));
            } else {
                // a == b => (a v ~b) & (~a v b)
                cls.push(format!("{} {} 0", a, -(b as i32)));
                cls.push(format!("{} {} 0", -(a as i32), b));
            }
        }
        // ~65% shared-pair CSE-friendly 3-SAT clauses anchored on overlapping pairs
        let n_tri = (n * 3).max(12);
        for k in 0..n_tri {
            let base = (k / 3) * 3;
            let a = 1 + (base % n);
            let b = 1 + ((base + 1 + (k % 2)) % n);
            let mut d = 1 + ((k * 7 + 5) % n);
            if d == a || d == b { d = 1 + ((d + 2) % n); }
            let mut s1 = if next_f() < 0.5 { 1i32 } else { -1 };
            let mut s2 = if next_f() < 0.5 { 1i32 } else { -1 };
            let mut s3 = if next_f() < 0.5 { 1i32 } else { -1 };
            if s1 as i8 != secret[a] && s2 as i8 != secret[b] && s3 as i8 != secret[d] {
                match k % 3 {
                    0 => s1 = secret[a] as i32,
                    1 => s2 = secret[b] as i32,
                    _ => s3 = secret[d] as i32,
                }
            }
            cls.push(format!("{} {} {} 0", s1 * (a as i32), s2 * (b as i32), s3 * (d as i32)));
        }
        format!("p cnf {} {}\n{}\n", n, cls.len(), cls.join("\n"))
    }

    fn gen_xor_chain_cnf(n: usize, unsat: bool) -> String {
        let mut cls: Vec<String> = Vec::with_capacity(n * 4 + 16);
        let emit_xor3 = |out: &mut Vec<String>, a: i32, b: i32, c: i32, rhs: bool| {
            for m in 0..8u8 {
                let pa = (m & 1) != 0;
                let pb = (m & 2) != 0;
                let pc = (m & 4) != 0;
                if (pa ^ pb ^ pc) != rhs {
                    let la = if pa { -a } else { a };
                    let lb = if pb { -b } else { b };
                    let lc = if pc { -c } else { c };
                    out.push(format!("{} {} {} 0", la, lb, lc));
                }
            }
        };
        let n_eff = n.max(6);
        let mut secret = vec![false; n_eff + 1];
        for v in 1..=n_eff {
            secret[v] = ((v.wrapping_mul(2654435761) >> 29) & 1) != 0;
        }
        let steps = (n_eff / 2).max(3);
        for k in 0..steps {
            let a = (k * 2) % n_eff + 1;
            let b = (k * 2 + 1) % n_eff + 1;
            let c = (k * 2 + 2) % n_eff + 1;
            if a == b || b == c || a == c { continue; }
            let mut rhs = secret[a] ^ secret[b] ^ secret[c];
            if unsat && k + 1 == steps {
                rhs = !rhs;
            }
            emit_xor3(&mut cls, a as i32, b as i32, c as i32, rhs);
        }
        if unsat {
            let s_val = !(secret[1] ^ secret[2] ^ secret[3]);
            emit_xor3(&mut cls, 1, 2, 3, s_val);
        }
        format!("p cnf {} {}\n{}\n", n_eff, cls.len(), cls.join("\n"))
    }

    fn gen_tseitin_grid(side: usize) -> String {
        let s = side.max(3);
        let n_v = s * s;
        let n_e = n_v * 2;
        let h_edge = |r: usize, c: usize| -> i32 { (r * s + c + 1) as i32 };
        let v_edge = |r: usize, c: usize| -> i32 { (n_v + r * s + c + 1) as i32 };
        let mut cls: Vec<String> = Vec::with_capacity(n_v * 8);
        for r in 0..s {
            for c in 0..s {
                let e = [
                    h_edge(r, c),
                    h_edge(r, (c + s - 1) % s),
                    v_edge(r, c),
                    v_edge((r + s - 1) % s, c),
                ];
                let rhs = r == 0 && c == 0;
                for m in 0..16u8 {
                    let par = (m.count_ones() & 1) != 0;
                    if par != rhs {
                        let mut parts = Vec::with_capacity(5);
                        for b in 0..4usize {
                            parts.push(if ((m >> b) & 1) != 0 { -e[b] } else { e[b] }.to_string());
                        }
                        parts.push("0".to_string());
                        cls.push(parts.join(" "));
                    }
                }
            }
        }
        format!("p cnf {} {}\n{}\n", n_e, cls.len(), cls.join("\n"))
    }

    pub fn generate_preset(name: &str) -> String {
        match name.trim().to_ascii_lowercase().as_str() {
            "rand150" | "random150" | "150" => gen_planted_3sat(150, 4.26, 101),
            "rand1500" | "random1500" | "1500" => gen_planted_3sat(1500, 4.26, 202),
            "rand2000" | "random2000" | "2000" => gen_planted_3sat(2000, 4.26, 252),
            "rand4000" | "random4000" | "4000" => gen_planted_3sat(4000, 4.26, 303),
            "xor120" | "xor_sat" | "xor" => gen_xor_hybrid_3sat(120, 4242),
            "xor512_crypto" | "xor512" => gen_xor_chain_cnf(512, false),
            "xor256_unsat" | "xor256" => gen_xor_chain_cnf(256, true),
            "tseitin_grid" | "tseitin" => gen_tseitin_grid(8),
            "php6" | "php" => gen_php(6, 5),
            "php7" => gen_php(7, 6),
            "php10" => gen_php(11, 10),
            "k4_unsat" | "k4" => "p cnf 5 8\n1 2 0\n-1 -2 0\n1 3 0\n-1 -3 0\n2 3 0\n-2 -3 0\n1 4 5 0\n-4 -5 0\n".to_string(),
            "sym" | "symbolic" => "(x1 | ~x2 | x3) & (~x1 | x2 | x4) & (~x3 | ~x4 | x5) & (x2 | ~x5 | x6) & (~x6 | x1 | x7) & (~x7 | x3 | ~x2) & (x4 | x6 | ~x8) & (x8 | ~x1 | x5) & (~x5 | ~x8 | x1)".to_string(),
            _ => gen_planted_3sat(150, 4.26, 101),
        }
    }

    // -----------------------------------------------------------------------
    // 3. Stage 0: D2C-1 Graph Preprocessing (Peeling + Tarjan SCC + BVE)
    // -----------------------------------------------------------------------

    #[derive(Clone, Debug)]
    pub enum UndoEntry {
        Unit { v: usize, val: i8 },
        SccAliases(Vec<(usize, u32)>),
        Bve { v: usize, pos_clauses: Vec<Vec<u32>> },
    }

    pub struct PreprocResult {
        pub clauses: Vec<Vec<u32>>,
        pub xor_rows: Vec<XorRow>,
        pub undo_stack: Vec<UndoEntry>,
        pub assign: Vec<i8>,
        pub active_var: Vec<bool>,
        pub peeled: usize,
        pub sccs_merged: usize,
        pub bve_eliminated: usize,
        pub unsat_early: bool,
        pub reduced_vars: usize,
        pub reduced_clauses: usize,
    }

    fn extract_and_reduce_xor_rows(
        n_vars: usize,
        clauses: &[Vec<u32>],
        active_var: &[bool],
        assign: &[i8],
    ) -> (bool, Vec<(usize, i8)>, Vec<[u32; 2]>, Vec<XorRow>) {
        if n_vars == 0 || n_vars > 4096 {
            return (false, Vec::new(), Vec::new(), Vec::new());
        }
        let mut groups: BTreeMap<Vec<usize>, (u32, u32)> = BTreeMap::new();
        for cl in clauses {
            let k = cl.len();
            if k != 3 && k != 4 {
                continue;
            }
            let mut vars = Vec::with_capacity(k);
            let mut neg_cnt = 0u32;
            let mut ok = true;
            for &l in cl {
                let v = (l >> 1) as usize;
                if v >= n_vars || !active_var[v] || assign[v] != -1 {
                    ok = false;
                    break;
                }
                vars.push(v);
                if (l & 1) != 0 {
                    neg_cnt += 1;
                }
            }
            if !ok {
                continue;
            }
            vars.sort_unstable();
            vars.dedup();
            if vars.len() != k {
                continue;
            }
            let mut pat = 0u32;
            for &l in cl {
                let v = (l >> 1) as usize;
                if let Ok(pos) = vars.binary_search(&v) {
                    if (l & 1) != 0 {
                        pat |= 1u32 << pos;
                    }
                }
            }
            let ent = groups.entry(vars).or_insert((0, 0));
            if (neg_cnt & 1) == 0 {
                ent.0 |= 1u32 << (pat & 15);
            } else {
                ent.1 |= 1u32 << (pat & 15);
            }
        }
        let mut rows: Vec<(Vec<u64>, bool)> = Vec::new();
        let words = (n_vars + 63) / 64;
        for (vars, (even_m, odd_m)) in groups {
            let need = 1u32 << (vars.len() - 1);
            let mut push_row = |rhs: bool| {
                let mut w = vec![0u64; words];
                for &v in &vars {
                    w[v >> 6] |= 1u64 << (v & 63);
                }
                rows.push((w, rhs));
            };
            if even_m.count_ones() == need {
                push_row(true);
            }
            if odd_m.count_ones() == need {
                push_row(false);
            }
        }
        if rows.is_empty() {
            return (false, Vec::new(), Vec::new(), Vec::new());
        }
        let n_rows = rows.len();
        let mut pivot_row = 0usize;
        for col in 0..n_vars {
            let wi = col >> 6;
            let bm = 1u64 << (col & 63);
            let mut found = None;
            for r in pivot_row..n_rows {
                if (rows[r].0[wi] & bm) != 0 {
                    found = Some(r);
                    break;
                }
            }
            let Some(pr) = found else { continue; };
            rows.swap(pivot_row, pr);
            for r in 0..n_rows {
                if r != pivot_row && (rows[r].0[wi] & bm) != 0 {
                    for wj in 0..words {
                        rows[r].0[wj] ^= rows[pivot_row].0[wj];
                    }
                    rows[r].1 ^= rows[pivot_row].1;
                }
            }
            pivot_row += 1;
            if pivot_row == n_rows {
                break;
            }
        }
        let mut units: Vec<(usize, i8)> = Vec::new();
        let mut bin_eqs: Vec<[u32; 2]> = Vec::new();
        let mut kept: Vec<XorRow> = Vec::new();
        for (w, rhs) in &rows {
            let mut rvars = Vec::new();
            for (wi, &word) in w.iter().enumerate() {
                let mut m = word;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    rvars.push((wi << 6) + b);
                    m &= m - 1;
                }
            }
            match rvars.len() {
                0 => {
                    if *rhs {
                        return (true, Vec::new(), Vec::new(), Vec::new());
                    }
                }
                1 => {
                    units.push((rvars[0], if *rhs { 1 } else { 0 }));
                }
                2 => {
                    let a = (rvars[0] as u32) << 1;
                    let b = (rvars[1] as u32) << 1;
                    if *rhs {
                        bin_eqs.push([a, b]);
                        bin_eqs.push([a | 1, b | 1]);
                    } else {
                        bin_eqs.push([a, b | 1]);
                        bin_eqs.push([a | 1, b]);
                    }
                }
                _ => {
                    if rvars.len() <= 24 {
                        kept.push(XorRow { vars: rvars, rhs: *rhs });
                    }
                }
            }
        }
        (false, units, bin_eqs, kept)
    }

    fn subsumption_and_ssr(clauses: &mut Vec<Vec<u32>>) -> bool {
        if clauses.len() < 2 || clauses.len() > 16000 {
            return true;
        }
        for cl in clauses.iter_mut() {
            cl.sort_unstable();
        }
        clauses.sort_unstable_by_key(|c| c.len());
        let n = clauses.len();
        let mut sigs = vec![0u64; n];
        for (i, cl) in clauses.iter().enumerate() {
            let mut s = 0u64;
            for &l in cl {
                s |= 1u64 << ((l >> 1) & 63);
            }
            sigs[i] = s;
        }
        let mut dead = vec![false; n];
        for i in 0..n {
            if dead[i] { continue; }
            let ci_len = clauses[i].len();
            if ci_len == 0 { return false; }
            if ci_len > 6 { break; }
            let si = sigs[i];
            let max_j = (i + 256).min(n);
            for j in (i + 1)..max_j {
                if dead[j] || (sigs[j] & si) != si { continue; }
                let cj_len = clauses[j].len();
                if cj_len < ci_len || cj_len > 8 { continue; }
                let mut matched = 0usize;
                let mut flip_pos: Option<usize> = None;
                let mut bad = false;
                for &li in &clauses[i] {
                    if clauses[j].binary_search(&li).is_ok() {
                        matched += 1;
                    } else if let Ok(pos) = clauses[j].binary_search(&(li ^ 1)) {
                        if flip_pos.is_some() {
                            bad = true;
                            break;
                        }
                        flip_pos = Some(pos);
                    } else {
                        bad = true;
                        break;
                    }
                }
                if bad { continue; }
                if matched == ci_len {
                    dead[j] = true;
                } else if let Some(fp) = flip_pos {
                    clauses[j].remove(fp);
                    let mut ns = 0u64;
                    for &l in &clauses[j] { ns |= 1u64 << ((l >> 1) & 63); }
                    sigs[j] = ns;
                    if clauses[j].is_empty() { return false; }
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        for (i, cl) in clauses.drain(..).enumerate() {
            if !dead[i] {
                out.push(cl);
            }
        }
        *clauses = out;
        true
    }

    pub fn preprocess_d2c(n_vars: usize, raw_clauses: &[Vec<i32>], enabled: bool) -> PreprocResult {
        let n_vars = n_vars.min(16_000_000);
        let mut active_var = vec![true; n_vars];
        let mut assign = vec![-1i8; n_vars];
        let mut undo_stack: Vec<UndoEntry> = Vec::new();
        let mut peeled = 0usize;
        let mut sccs_merged = 0usize;
        let mut bve_eliminated = 0usize;

        let mut seen_lit = vec![0u32; n_vars * 2];
        let mut stamp = 1u32;
        let mut clauses: Vec<Vec<u32>> = Vec::with_capacity(raw_clauses.len());

        for cl in raw_clauses {
            if cl.is_empty() {
                return PreprocResult {
                    clauses: Vec::new(),
                    xor_rows: Vec::new(),
                    undo_stack,
                    assign,
                    active_var,
                    peeled,
                    sccs_merged,
                    bve_eliminated,
                    unsat_early: true,
                    reduced_vars: 0,
                    reduced_clauses: 0,
                };
            }
            stamp += 1;
            let mut taut = false;
            let mut tmp = Vec::with_capacity(cl.len());
            for &raw in cl {
                if raw == 0 || raw == i32::MIN {
                    continue;
                }
                let lit = enc_lit(raw);
                let li = lit as usize;
                if li >= seen_lit.len() {
                    continue;
                }
                if seen_lit[li ^ 1] == stamp {
                    taut = true;
                    break;
                }
                if seen_lit[li] != stamp {
                    seen_lit[li] = stamp;
                    tmp.push(lit);
                }
            }
            if !taut {
                if tmp.is_empty() {
                    return PreprocResult {
                        clauses: Vec::new(),
                        xor_rows: Vec::new(),
                        undo_stack,
                        assign,
                        active_var,
                        peeled,
                        sccs_merged,
                        bve_eliminated,
                        unsat_early: true,
                        reduced_vars: 0,
                        reduced_clauses: 0,
                    };
                }
                clauses.push(tmp);
            }
        }

        if !enabled {
            let rc = clauses.len();
            return PreprocResult {
                clauses,
                xor_rows: Vec::new(),
                undo_stack,
                assign,
                active_var,
                peeled,
                sccs_merged,
                bve_eliminated,
                unsat_early: false,
                reduced_vars: n_vars,
                reduced_clauses: rc,
            };
        }

        let set_unit = |lit: u32,
                        assign: &mut Vec<i8>,
                        active_var: &mut Vec<bool>,
                        undo_stack: &mut Vec<UndoEntry>,
                        peeled: &mut usize|
         -> bool {
            let v = (lit >> 1) as usize;
            let val = ((lit & 1) ^ 1) as i8;
            if assign[v] != -1 {
                return assign[v] == val;
            }
            assign[v] = val;
            active_var[v] = false;
            *peeled += 1;
            undo_stack.push(UndoEntry::Unit { v, val });
            true
        };

        let simplify_with_assign = |clauses: &mut Vec<Vec<u32>>,
                                    assign: &mut Vec<i8>,
                                    active_var: &mut Vec<bool>,
                                    undo_stack: &mut Vec<UndoEntry>,
                                    peeled: &mut usize,
                                    seen_lit: &mut Vec<u32>,
                                    stamp: &mut u32|
         -> bool {
            let mut changed = true;
            while changed {
                changed = false;
                let mut next_cl = Vec::with_capacity(clauses.len());
                for cl in clauses.iter() {
                    let mut sat = false;
                    *stamp += 1;
                    let mut buf = Vec::with_capacity(cl.len());
                    for &lit in cl {
                        let v = (lit >> 1) as usize;
                        let av = assign[v];
                        if av != -1 {
                            if (((lit & 1) ^ 1) as i8) == av {
                                sat = true;
                                break;
                            }
                            continue;
                        }
                        let li = lit as usize;
                        if seen_lit[li ^ 1] == *stamp {
                            sat = true;
                            break;
                        }
                        if seen_lit[li] != *stamp {
                            seen_lit[li] = *stamp;
                            buf.push(lit);
                        }
                    }
                    if sat {
                        continue;
                    }
                    if buf.is_empty() {
                        return false;
                    }
                    if buf.len() == 1 {
                        if !set_unit(buf[0], assign, active_var, undo_stack, peeled) {
                            return false;
                        }
                        changed = true;
                    } else {
                        next_cl.push(buf);
                    }
                }
                *clauses = next_cl;
            }
            true
        };

        if !simplify_with_assign(
            &mut clauses,
            &mut assign,
            &mut active_var,
            &mut undo_stack,
            &mut peeled,
            &mut seen_lit,
            &mut stamp,
        ) {
            return PreprocResult {
                clauses,
                xor_rows: Vec::new(),
                undo_stack,
                assign,
                active_var,
                peeled,
                sccs_merged,
                bve_eliminated,
                unsat_early: true,
                reduced_vars: 0,
                reduced_clauses: 0,
            };
        }

        // GF(2) XOR Recovery & Bit-Packed Gauss-Jordan Elimination
        let (xor_unsat, xor_units, xor_bins, mut xor_rows) =
            extract_and_reduce_xor_rows(n_vars, &clauses, &active_var, &assign);
        if xor_unsat {
            return PreprocResult {
                clauses,
                xor_rows: Vec::new(),
                undo_stack,
                assign,
                active_var,
                peeled,
                sccs_merged,
                bve_eliminated,
                unsat_early: true,
                reduced_vars: 0,
                reduced_clauses: 0,
            };
        }
        let xor_changed = !xor_units.is_empty();
        for (v, val) in xor_units {
            let lit = ((v as u32) << 1) | if val == 1 { 0 } else { 1 };
            if !set_unit(lit, &mut assign, &mut active_var, &mut undo_stack, &mut peeled) {
                return PreprocResult {
                    clauses,
                    xor_rows: Vec::new(),
                    undo_stack,
                    assign,
                    active_var,
                    peeled,
                    sccs_merged,
                    bve_eliminated,
                    unsat_early: true,
                    reduced_vars: 0,
                    reduced_clauses: 0,
                };
            }
        }
        for pair in xor_bins {
            clauses.push(vec![pair[0], pair[1]]);
        }
        if xor_changed
            && !simplify_with_assign(
                &mut clauses,
                &mut assign,
                &mut active_var,
                &mut undo_stack,
                &mut peeled,
                &mut seen_lit,
                &mut stamp,
            )
        {
            return PreprocResult {
                clauses,
                xor_rows: Vec::new(),
                undo_stack,
                assign,
                active_var,
                peeled,
                sccs_merged,
                bve_eliminated,
                unsat_early: true,
                reduced_vars: 0,
                reduced_clauses: 0,
            };
        }
        if !subsumption_and_ssr(&mut clauses) {
            return PreprocResult {
                clauses,
                xor_rows: Vec::new(),
                undo_stack,
                assign,
                active_var,
                peeled,
                sccs_merged,
                bve_eliminated,
                unsat_early: true,
                reduced_vars: 0,
                reduced_clauses: 0,
            };
        }

        let n_lits = n_vars * 2;
        let mut tarjan_idx = vec![0i32; n_lits];
        let mut tarjan_low = vec![0i32; n_lits];
        let mut on_stack = vec![false; n_lits];
        let mut scc_comp = vec![-1i32; n_lits];
        let mut lit_cnt = vec![0usize; n_lits];

        for _round in 0..2 {
            lit_cnt.fill(0);
            for cl in &clauses {
                for &lit in cl {
                    lit_cnt[lit as usize] += 1;
                }
            }
            let mut did_pure = false;
            for v in 0..n_vars {
                if !active_var[v] {
                    continue;
                }
                let pc = lit_cnt[v << 1];
                let nc = lit_cnt[(v << 1) | 1];
                if pc == 0 && nc == 0 {
                    set_unit((v as u32) << 1, &mut assign, &mut active_var, &mut undo_stack, &mut peeled);
                } else if pc > 0 && nc == 0 {
                    set_unit((v as u32) << 1, &mut assign, &mut active_var, &mut undo_stack, &mut peeled);
                    did_pure = true;
                } else if nc > 0 && pc == 0 {
                    set_unit(((v as u32) << 1) | 1, &mut assign, &mut active_var, &mut undo_stack, &mut peeled);
                    did_pure = true;
                }
            }
            if did_pure
                && !simplify_with_assign(
                    &mut clauses,
                    &mut assign,
                    &mut active_var,
                    &mut undo_stack,
                    &mut peeled,
                    &mut seen_lit,
                    &mut stamp,
                )
            {
                return PreprocResult {
                    clauses,
                    xor_rows: Vec::new(),
                    undo_stack,
                    assign,
                    active_var,
                    peeled,
                    sccs_merged,
                    bve_eliminated,
                    unsat_early: true,
                    reduced_vars: 0,
                    reduced_clauses: 0,
                };
            }

            // Binary Implication Graph Tarjan SCC (iterative)
            let bin_count = clauses.iter().filter(|c| c.len() == 2).count();
            if bin_count > 0 {
                let mut adj_head = vec![-1i32; n_lits];
                let mut edge_to = Vec::with_capacity(bin_count * 2);
                let mut edge_next = Vec::with_capacity(bin_count * 2);
                for cl in &clauses {
                    if cl.len() != 2 {
                        continue;
                    }
                    let a = cl[0];
                    let b = cl[1];
                    let na = (a ^ 1) as usize;
                    edge_to.push(b);
                    edge_next.push(adj_head[na]);
                    adj_head[na] = (edge_to.len() - 1) as i32;
                    let nb = (b ^ 1) as usize;
                    edge_to.push(a);
                    edge_next.push(adj_head[nb]);
                    adj_head[nb] = (edge_to.len() - 1) as i32;
                }

                tarjan_idx.fill(0);
                scc_comp.fill(-1);
                on_stack.fill(false);
                let mut t_stack: Vec<usize> = Vec::new();
                let mut dfs_node: Vec<usize> = Vec::new();
                let mut dfs_edge: Vec<i32> = Vec::new();
                let mut timer = 1i32;
                let mut comp_id = 0usize;

                for root in 0..n_lits {
                    if !active_var[root >> 1] || tarjan_idx[root] != 0 || adj_head[root] == -1 {
                        continue;
                    }
                    dfs_node.push(root);
                    dfs_edge.push(adj_head[root]);
                    tarjan_idx[root] = timer;
                    tarjan_low[root] = timer;
                    timer += 1;
                    on_stack[root] = true;
                    t_stack.push(root);

                    while let Some(&u) = dfs_node.last() {
                        let ei = *dfs_edge.last().unwrap();
                        if ei != -1 {
                            *dfs_edge.last_mut().unwrap() = edge_next[ei as usize];
                            let w = edge_to[ei as usize] as usize;
                            if tarjan_idx[w] == 0 {
                                tarjan_idx[w] = timer;
                                tarjan_low[w] = timer;
                                timer += 1;
                                on_stack[w] = true;
                                t_stack.push(w);
                                dfs_node.push(w);
                                dfs_edge.push(adj_head[w]);
                            } else if on_stack[w] && tarjan_idx[w] < tarjan_low[u] {
                                tarjan_low[u] = tarjan_idx[w];
                            }
                        } else {
                            if tarjan_low[u] == tarjan_idx[u] {
                                while let Some(x) = t_stack.pop() {
                                    on_stack[x] = false;
                                    scc_comp[x] = comp_id as i32;
                                    if x == u {
                                        break;
                                    }
                                }
                                comp_id += 1;
                            }
                            dfs_node.pop();
                            dfs_edge.pop();
                            if let Some(&parent) = dfs_node.last() {
                                if tarjan_low[u] < tarjan_low[parent] {
                                    tarjan_low[parent] = tarjan_low[u];
                                }
                            }
                        }
                    }
                }

                let mut comp_rep = vec![-1i32; comp_id];
                let mut remap: Vec<u32> = (0..n_lits as u32).collect();
                let mut aliases: Vec<(usize, u32)> = Vec::new();
                for v in 0..n_vars {
                    if !active_var[v] {
                        continue;
                    }
                    let lp = v << 1;
                    let ln = lp | 1;
                    let cp = scc_comp[lp];
                    let cn = scc_comp[ln];
                    if cp != -1 && cp == cn {
                        return PreprocResult {
                            clauses,
                            xor_rows: Vec::new(),
                            undo_stack,
                            assign,
                            active_var,
                            peeled,
                            sccs_merged,
                            bve_eliminated,
                            unsat_early: true,
                            reduced_vars: 0,
                            reduced_clauses: 0,
                        };
                    }
                    if cp != -1 && comp_rep[cp as usize] != -1 {
                        let rep = comp_rep[cp as usize] as u32;
                        if (rep >> 1) as usize != v {
                            remap[lp] = rep;
                            remap[ln] = rep ^ 1;
                            active_var[v] = false;
                            sccs_merged += 1;
                            aliases.push((v, rep));
                        }
                    } else if cn != -1 && comp_rep[cn as usize] != -1 {
                        let rep = comp_rep[cn as usize] as u32;
                        if (rep >> 1) as usize != v {
                            remap[ln] = rep;
                            remap[lp] = rep ^ 1;
                            active_var[v] = false;
                            sccs_merged += 1;
                            aliases.push((v, rep ^ 1));
                        }
                    } else {
                        if cp != -1 {
                            comp_rep[cp as usize] = lp as i32;
                        }
                        if cn != -1 {
                            comp_rep[cn as usize] = ln as i32;
                        }
                    }
                }
                if !aliases.is_empty() {
                    undo_stack.push(UndoEntry::SccAliases(aliases));
                    for cl in &mut clauses {
                        for l in cl.iter_mut() {
                            *l = remap[*l as usize];
                        }
                    }
                    if !simplify_with_assign(
                        &mut clauses,
                        &mut assign,
                        &mut active_var,
                        &mut undo_stack,
                        &mut peeled,
                        &mut seen_lit,
                        &mut stamp,
                    ) {
                        return PreprocResult {
                            clauses,
                            xor_rows: Vec::new(),
                            undo_stack,
                            assign,
                            active_var,
                            peeled,
                            sccs_merged,
                            bve_eliminated,
                            unsat_early: true,
                            reduced_vars: 0,
                            reduced_clauses: 0,
                        };
                    }
                }
            }

            // Bounded Variable Elimination (p*n <= p+n and max 4 occurrences/polarity)
            let mut pos_occ: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
            let mut neg_occ: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
            let mut dead_cl = vec![false; clauses.len()];
            for (cid, cl) in clauses.iter().enumerate() {
                for &lit in cl {
                    let v = (lit >> 1) as usize;
                    if (lit & 1) == 0 {
                        pos_occ[v].push(cid);
                    } else {
                        neg_occ[v].push(cid);
                    }
                }
            }

            let mut bve_new: Vec<Vec<u32>> = Vec::new();
            let mut bve_round = 0usize;
            let mut dirty_var = vec![false; n_vars];
            for v in 0..n_vars {
                if !active_var[v] || dirty_var[v] {
                    continue;
                }
                let plist: Vec<usize> = pos_occ[v].iter().copied().filter(|&c| !dead_cl[c]).collect();
                let nlist: Vec<usize> = neg_occ[v].iter().copied().filter(|&c| !dead_cl[c]).collect();
                if plist.is_empty() || nlist.is_empty() || plist.len() > 4 || nlist.len() > 4 {
                    continue;
                }
                if plist.len() * nlist.len() > plist.len() + nlist.len() {
                    continue;
                }

                let mut resolv: Vec<Vec<u32>> = Vec::new();
                let mut abort = false;
                for &pcid in &plist {
                    if abort {
                        break;
                    }
                    let cp = &clauses[pcid];
                    for &ncid in &nlist {
                        let cn = &clauses[ncid];
                        stamp += 1;
                        let mut taut = false;
                        let mut out = Vec::with_capacity(cp.len() + cn.len());
                        for &l in cp {
                            if (l >> 1) as usize == v {
                                continue;
                            }
                            let li = l as usize;
                            if seen_lit[li ^ 1] == stamp {
                                taut = true;
                                break;
                            }
                            if seen_lit[li] != stamp {
                                seen_lit[li] = stamp;
                                out.push(l);
                            }
                        }
                        if taut {
                            continue;
                        }
                        for &l in cn {
                            if (l >> 1) as usize == v {
                                continue;
                            }
                            let li = l as usize;
                            if seen_lit[li ^ 1] == stamp {
                                taut = true;
                                break;
                            }
                            if seen_lit[li] != stamp {
                                seen_lit[li] = stamp;
                                out.push(l);
                            }
                        }
                        if taut {
                            continue;
                        }
                        if out.is_empty() {
                            return PreprocResult {
                                clauses,
                                xor_rows: Vec::new(),
                                undo_stack,
                                assign,
                                active_var,
                                peeled,
                                sccs_merged,
                                bve_eliminated,
                                unsat_early: true,
                                reduced_vars: 0,
                                reduced_clauses: 0,
                            };
                        }
                        if out.len() > 16 {
                            abort = true;
                            break;
                        }
                        resolv.push(out);
                    }
                }
                if abort {
                    continue;
                }
                let mut saved_pos = Vec::with_capacity(plist.len());
                for c in plist {
                    for &l in &clauses[c] {
                        dirty_var[(l >> 1) as usize] = true;
                    }
                    dead_cl[c] = true;
                    saved_pos.push(clauses[c].clone());
                }
                for c in nlist {
                    for &l in &clauses[c] {
                        dirty_var[(l >> 1) as usize] = true;
                    }
                    dead_cl[c] = true;
                }
                active_var[v] = false;
                bve_eliminated += 1;
                bve_round += 1;
                undo_stack.push(UndoEntry::Bve { v, pos_clauses: saved_pos });
                bve_new.extend(resolv);
            }

            if bve_round > 0 {
                let mut surviving = Vec::with_capacity(clauses.len() + bve_new.len());
                for (cid, cl) in clauses.into_iter().enumerate() {
                    if !dead_cl[cid] {
                        surviving.push(cl);
                    }
                }
                surviving.extend(bve_new);
                clauses = surviving;
                if !simplify_with_assign(
                    &mut clauses,
                    &mut assign,
                    &mut active_var,
                    &mut undo_stack,
                    &mut peeled,
                    &mut seen_lit,
                    &mut stamp,
                ) {
                    return PreprocResult {
                        clauses,
                        xor_rows: Vec::new(),
                        undo_stack,
                        assign,
                        active_var,
                        peeled,
                        sccs_merged,
                        bve_eliminated,
                        unsat_early: true,
                        reduced_vars: 0,
                        reduced_clauses: 0,
                    };
                }
            } else {
                break;
            }
        }

        xor_rows.retain(|xr| xr.vars.iter().all(|&v| v < active_var.len() && active_var[v] && assign[v] == -1));
        let reduced_vars = active_var.iter().filter(|&&b| b).count();
        let reduced_clauses = clauses.len();
        PreprocResult {
            clauses,
            xor_rows,
            undo_stack,
            assign,
            active_var,
            peeled,
            sccs_merged,
            bve_eliminated,
            unsat_early: false,
            reduced_vars,
            reduced_clauses,
        }
    }

    pub fn reconstruct_model(
        n_vars: usize,
        base_assign: &[i8],
        active_var: &[bool],
        sub_model: Option<&[i8]>,
        undo_stack: &[UndoEntry],
    ) -> Vec<i8> {
        let mut model = vec![0i8; n_vars];
        for v in 0..n_vars {
            if base_assign[v] != -1 {
                model[v] = base_assign[v];
            } else if active_var[v] {
                if let Some(sm) = sub_model {
                    if sm[v] != -1 {
                        model[v] = sm[v];
                    }
                }
            }
        }
        for rec in undo_stack.iter().rev() {
            match rec {
                UndoEntry::Unit { v, val } => {
                    model[*v] = *val;
                }
                UndoEntry::SccAliases(aliases) => {
                    for &(v, rep) in aliases {
                        let rv = (rep >> 1) as usize;
                        model[v] = model[rv] ^ ((rep & 1) as i8);
                    }
                }
                UndoEntry::Bve { v, pos_clauses } => {
                    let mut need_one = false;
                    for cl in pos_clauses {
                        let mut sat_other = false;
                        for &lit in cl {
                            let lv = (lit >> 1) as usize;
                            if lv == *v {
                                continue;
                            }
                            if model[lv] == (((lit & 1) ^ 1) as i8) {
                                sat_other = true;
                                break;
                            }
                        }
                        if !sat_other {
                            need_one = true;
                            break;
                        }
                    }
                    model[*v] = if need_one { 1 } else { 0 };
                }
            }
        }
        model
    }

    // -----------------------------------------------------------------------
    // 4. Engine A: Cache-Hot Packed-Arena CDCL Solver
    // -----------------------------------------------------------------------

    #[derive(Clone, Copy)]
    struct WatchEntry {
        cid: u32,
        blocker: u32,
    }

    #[derive(Clone, Copy)]
    struct BinEdge {
        other: u32,
        cid: u32,
    }

    pub struct CdclSolver {
        #[allow(dead_code)]
        n_vars: usize,
        pub val: Vec<i8>,
        phase: Vec<i8>,
        level: Vec<i32>,
        reason: Vec<i32>,
        trail: Vec<u32>,
        qhead: usize,
        qhead_bin: usize,
        trail_lim: Vec<usize>,
        act: Vec<f64>,
        act_inc: f64,
        heap: Vec<usize>,
        heap_pos: Vec<i32>,
        lits: Vec<u32>,
        c_off: Vec<u32>,
        c_len: Vec<u16>,
        c_lbd: Vec<u16>,
        c_learnt: Vec<u8>,
        c_del: Vec<u8>,
        c_used: Vec<u8>,
        c_act: Vec<f64>,
        n_orig: usize,
        n_learnts: usize,
        w_list: Vec<Vec<WatchEntry>>,
        bin_w: Vec<Vec<BinEdge>>,
        seen: Vec<u32>,
        seen_stamp: u32,
        poison: Vec<u32>,
        lbd_seen: Vec<u32>,
        lbd_stamp: u32,
        locked_stamp: Vec<u32>,
        locked_gen: u32,
        ana_raw: Vec<u32>,
        ana_out: Vec<u32>,
        ana_stack: Vec<usize>,
        ana_clear: Vec<usize>,
        prop_buf: Vec<WatchEntry>,
        xor_rows: Vec<XorRow>,
        xor_by_var: Vec<Vec<usize>>,
        vmtf_prev: Vec<i32>,
        vmtf_next: Vec<i32>,
        vmtf_stamp: Vec<u64>,
        vmtf_head: i32,
        vmtf_search: i32,
        vmtf_tick: u64,
        stable_mode: bool,
        next_mode_switch: usize,
        restart_scale: f64,
        last_vivify_confl: usize,
        deleted_cnt: usize,
        drat_enabled: bool,
        drat_steps: Vec<(bool, Vec<i32>)>,
        target_phase: Option<Vec<i8>>,
        best_trail_len: usize,
        best_phase: Vec<i8>,
        pub conflicts: usize,
        pub propagations: usize,
        restarts: usize,
        ema_fast: f64,
        ema_slow: f64,
        trail_ema: f64,
        confl_since_restart: usize,
        max_learnts: usize,
        cl_act_inc: f64,
        pub unsat: bool,
        pub sat: bool,
    }

    impl CdclSolver {
        pub fn new(n_vars: usize, clauses: &[Vec<u32>], active_var: &[bool]) -> Self {
            let n_lits = n_vars * 2;
            let est_lits: usize = clauses.iter().map(|c| c.len()).sum::<usize>().max(256);
            let mut s = Self {
                n_vars,
                val: vec![-1i8; n_vars],
                phase: vec![0i8; n_vars],
                level: vec![0i32; n_vars],
                reason: vec![-1i32; n_vars],
                trail: Vec::with_capacity(n_vars),
                qhead: 0,
                qhead_bin: 0,
                trail_lim: Vec::with_capacity(64),
                act: vec![0.0; n_vars],
                act_inc: 1.0,
                heap: Vec::with_capacity(n_vars),
                heap_pos: vec![-1i32; n_vars],
                lits: Vec::with_capacity(est_lits * 2),
                c_off: Vec::with_capacity(clauses.len() * 2 + 64),
                c_len: Vec::with_capacity(clauses.len() * 2 + 64),
                c_lbd: Vec::with_capacity(clauses.len() * 2 + 64),
                c_learnt: Vec::with_capacity(clauses.len() * 2 + 64),
                c_del: Vec::with_capacity(clauses.len() * 2 + 64),
                c_used: Vec::with_capacity(clauses.len() * 2 + 64),
                c_act: Vec::with_capacity(clauses.len() * 2 + 64),
                n_orig: 0,
                n_learnts: 0,
                w_list: vec![Vec::new(); n_lits],
                bin_w: vec![Vec::new(); n_lits],
                seen: vec![0u32; n_vars],
                seen_stamp: 1,
                poison: vec![0u32; n_vars],
                lbd_seen: vec![0u32; n_vars + 2],
                lbd_stamp: 1,
                locked_stamp: Vec::new(),
                locked_gen: 0,
                ana_raw: Vec::with_capacity(32),
                ana_out: Vec::with_capacity(32),
                ana_stack: Vec::with_capacity(32),
                ana_clear: Vec::with_capacity(32),
                prop_buf: Vec::with_capacity(64),
                xor_rows: Vec::new(),
                xor_by_var: vec![Vec::new(); n_vars],
                vmtf_prev: vec![-1i32; n_vars],
                vmtf_next: vec![-1i32; n_vars],
                vmtf_stamp: vec![0u64; n_vars],
                vmtf_head: -1,
                vmtf_search: -1,
                vmtf_tick: 0,
                stable_mode: false,
                next_mode_switch: 800,
                restart_scale: 1.0,
                last_vivify_confl: 0,
                deleted_cnt: 0,
                drat_enabled: false,
                drat_steps: Vec::new(),
                target_phase: None,
                best_trail_len: 0,
                best_phase: vec![-1i8; n_vars],
                conflicts: 0,
                propagations: 0,
                restarts: 0,
                ema_fast: 0.0,
                ema_slow: 0.0,
                trail_ema: 0.0,
                confl_since_restart: 0,
                max_learnts: (clauses.len() / 3 + 64).max(128),
                cl_act_inc: 1.0,
                unsat: false,
                sat: false,
            };
            let mut pos_w = vec![0i32; n_vars];
            let mut neg_w = vec![0i32; n_vars];
            for cl in clauses {
                if cl.is_empty() {
                    s.unsat = true;
                    break;
                }
                if cl.len() == 1 {
                    if !s.enqueue(cl[0], -1) {
                        s.unsat = true;
                        break;
                    }
                } else {
                    let jw_w = if cl.len() == 2 { 2.0 } else if cl.len() == 3 { 0.5 } else { 0.15 };
                    let pol_w = if cl.len() == 2 { 2i32 } else if cl.len() == 3 { 1i32 } else { 0i32 };
                    for &lit in cl {
                        let v = (lit >> 1) as usize;
                        if v < n_vars {
                            s.act[v] += jw_w;
                            if (lit & 1) == 0 {
                                pos_w[v] += pol_w;
                            } else {
                                neg_w[v] += pol_w;
                            }
                        }
                    }
                    s.add_clause(cl, false, cl.len().min(u16::MAX as usize) as u16);
                }
            }
            for (v, &act) in active_var.iter().enumerate() {
                if act {
                    s.phase[v] = if pos_w[v] >= neg_w[v] { 1 } else { 0 };
                    s.heap_insert(v);
                    s.vmtf_move_to_front(v);
                }
            }
            s.n_orig = s.c_off.len();
            if !s.unsat && s.propagate() != -1 {
                s.unsat = true;
            }
            s
        }

        pub fn set_target_phase(&mut self, phase: &[i8]) {
            match self.target_phase {
                Some(ref mut tp) if tp.len() == phase.len() => tp.copy_from_slice(phase),
                _ => self.target_phase = Some(phase.to_vec()),
            }
        }

        pub fn apply_ai_priors(&mut self, priors: &SatSolverPriors) {
            let nv = self.val.len();
            if !priors.target_phase.is_empty() {
                let mut merged = self.phase.clone();
                let mut set_cnt = 0usize;
                let lim = nv.min(priors.target_phase.len());
                for v in 0..lim {
                    let pv = priors.target_phase[v];
                    if pv == 0 || pv == 1 {
                        self.phase[v] = pv;
                        merged[v] = pv;
                        set_cnt += 1;
                    }
                }
                if set_cnt * 2 >= nv && nv > 0 {
                    self.set_target_phase(&merged);
                }
            }
            let alim = self.act.len().min(priors.act_boost.len());
            for v in 0..alim {
                let b = priors.act_boost[v];
                if b.is_finite() && b > 0.0 {
                    self.act[v] += b.clamp(0.0, 4.0);
                    let pos = self.heap_pos[v];
                    if pos >= 0 {
                        self.heap_up(pos as usize);
                    }
                }
            }
            if let Some(pref) = priors.prefer_stable {
                self.stable_mode = pref;
            }
            if priors.restart_scale.is_finite() && priors.restart_scale > 0.0 {
                self.restart_scale = priors.restart_scale.clamp(0.5, 3.0);
            }
        }

        pub fn re_apply_mid_search_priors(&mut self, priors: &SatSolverPriors) {
            let lim = self.val.len().min(priors.target_phase.len());
            if lim > 0 {
                let mut merged = self.phase.clone();
                for v in 0..lim {
                    let pv = priors.target_phase[v];
                    if pv == 0 || pv == 1 {
                        merged[v] = pv;
                    }
                }
                self.set_target_phase(&merged);
            }
            let alim = self.act.len().min(priors.act_boost.len());
            for v in 0..alim {
                let b = priors.act_boost[v];
                if b.is_finite() && b > 0.0 {
                    self.act[v] += (b * 0.25).clamp(0.0, 1.0) * self.act_inc;
                    let pos = self.heap_pos[v];
                    if pos >= 0 {
                        self.heap_up(pos as usize);
                    }
                }
            }
            if priors.restart_scale.is_finite() && priors.restart_scale > 0.0 {
                self.restart_scale = priors.restart_scale.clamp(0.5, 3.0);
            }
        }

        pub fn set_xor_rows(&mut self, rows: Vec<XorRow>) {
            for rlist in &mut self.xor_by_var {
                rlist.clear();
            }
            for (ri, row) in rows.iter().enumerate() {
                for &v in &row.vars {
                    if v < self.xor_by_var.len() {
                        self.xor_by_var[v].push(ri);
                    }
                }
            }
            self.xor_rows = rows;
        }

        pub fn enable_drat_logging(&mut self, enable: bool) {
            self.drat_enabled = enable;
            if !enable {
                self.drat_steps.clear();
            }
        }

        pub fn take_drat_steps(&mut self) -> Vec<(bool, Vec<i32>)> {
            std::mem::take(&mut self.drat_steps)
        }

        pub fn add_runtime_clause(&mut self, raw_lits: &[i32]) -> bool {
            if self.unsat {
                return false;
            }
            self.sat = false;
            if !self.trail_lim.is_empty() {
                self.cancel_until(0);
            }
            let mut lits = Vec::with_capacity(raw_lits.len());
            for &raw in raw_lits {
                if raw == 0 { continue; }
                let uv = raw.unsigned_abs() as usize;
                if uv == 0 || uv > self.n_vars { continue; }
                let lit = enc_lit(raw);
                let v = (lit >> 1) as usize;
                let want = ((lit & 1) ^ 1) as i8;
                let cur = self.val[v];
                if cur == want {
                    return true;
                }
                if cur == -1 && !lits.contains(&lit) {
                    if lits.contains(&(lit ^ 1)) {
                        return true;
                    }
                    lits.push(lit);
                }
            }
            match lits.len() {
                0 => {
                    self.unsat = true;
                    false
                }
                1 => {
                    if !self.enqueue(lits[0], -1) {
                        self.unsat = true;
                        return false;
                    }
                    if self.propagate() != -1 {
                        self.unsat = true;
                        return false;
                    }
                    true
                }
                _ => {
                    let lbd = lits.len().min(u16::MAX as usize) as u16;
                    let cid = self.add_clause(&lits, false, lbd);
                    let _ = cid;
                    true
                }
            }
        }

        fn vmtf_move_to_front(&mut self, v: usize) {
            if v >= self.vmtf_stamp.len() { return; }
            self.vmtf_tick = self.vmtf_tick.wrapping_add(1);
            self.vmtf_stamp[v] = self.vmtf_tick;
            let vi = v as i32;
            if self.vmtf_head == vi {
                if self.val[v] == -1 {
                    self.vmtf_search = vi;
                }
                return;
            }
            let pr = self.vmtf_prev[v];
            let nx = self.vmtf_next[v];
            if pr != -1 {
                self.vmtf_next[pr as usize] = nx;
            }
            if nx != -1 {
                self.vmtf_prev[nx as usize] = pr;
            }
            self.vmtf_prev[v] = -1;
            self.vmtf_next[v] = self.vmtf_head;
            if self.vmtf_head != -1 {
                self.vmtf_prev[self.vmtf_head as usize] = vi;
            }
            self.vmtf_head = vi;
            if self.val[v] == -1 {
                self.vmtf_search = vi;
            }
        }

        fn vmtf_pick(&mut self) -> Option<usize> {
            let mut cur = if self.vmtf_search != -1 { self.vmtf_search } else { self.vmtf_head };
            while cur != -1 {
                let u = cur as usize;
                if self.val[u] == -1 {
                    self.vmtf_search = cur;
                    return Some(u);
                }
                cur = self.vmtf_next[u];
            }
            let mut cur2 = self.vmtf_head;
            while cur2 != -1 {
                let u = cur2 as usize;
                if self.val[u] == -1 {
                    self.vmtf_search = cur2;
                    return Some(u);
                }
                cur2 = self.vmtf_next[u];
            }
            None
        }

        pub fn export_glue_clauses(&self, max_len: usize, cap: usize) -> Vec<Vec<i32>> {
            let mut out = Vec::new();
            let start = self.n_orig.min(self.c_off.len());
            for c in (start..self.c_off.len()).rev() {
                if self.c_del[c] != 0 || self.c_learnt[c] == 0 {
                    continue;
                }
                let len = self.c_len[c] as usize;
                if len >= 1 && len <= max_len && self.c_lbd[c] <= 3 {
                    let off = self.c_off[c] as usize;
                    let mut cl = Vec::with_capacity(len);
                    for k in 0..len {
                        cl.push(dec_lit(self.lits[off + k]));
                    }
                    out.push(cl);
                    if out.len() >= cap {
                        break;
                    }
                }
            }
            out
        }

        fn compact_arena(&mut self) {
            if !self.trail_lim.is_empty() || self.deleted_cnt == 0 {
                return;
            }
            let total = self.c_off.len();
            if self.deleted_cnt * 2 < total {
                return;
            }
            let mut new_lits = Vec::with_capacity(self.lits.len());
            let mut new_off = Vec::with_capacity(total - self.deleted_cnt + 16);
            let mut new_len = Vec::with_capacity(total - self.deleted_cnt + 16);
            let mut new_lbd = Vec::with_capacity(total - self.deleted_cnt + 16);
            let mut new_learnt = Vec::with_capacity(total - self.deleted_cnt + 16);
            let mut new_used = Vec::with_capacity(total - self.deleted_cnt + 16);
            let mut new_act = Vec::with_capacity(total - self.deleted_cnt + 16);
            let mut cid_map = vec![-1i32; total];
            let mut new_n_orig = 0usize;
            let mut new_n_learnts = 0usize;
            for c in 0..total {
                if self.c_del[c] != 0 { continue; }
                let len = self.c_len[c] as usize;
                if len < 2 { continue; }
                let off = self.c_off[c] as usize;
                let ncid = new_off.len() as u32;
                cid_map[c] = ncid as i32;
                new_off.push(new_lits.len() as u32);
                new_len.push(len as u16);
                new_lbd.push(self.c_lbd[c]);
                let is_lr = self.c_learnt[c];
                new_learnt.push(is_lr);
                new_used.push(self.c_used[c]);
                new_act.push(self.c_act[c]);
                new_lits.extend_from_slice(&self.lits[off..off + len]);
                if is_lr != 0 {
                    new_n_learnts += 1;
                } else {
                    new_n_orig += 1;
                }
            }
            for r in &mut self.reason {
                if *r >= 0 && (*r as usize) < cid_map.len() {
                    *r = cid_map[*r as usize];
                }
            }
            self.lits = new_lits;
            let n_new = new_off.len();
            self.c_off = new_off;
            self.c_len = new_len;
            self.c_lbd = new_lbd;
            self.c_learnt = new_learnt;
            self.c_del = vec![0u8; n_new];
            self.c_used = new_used;
            self.c_act = new_act;
            self.n_orig = new_n_orig;
            self.n_learnts = new_n_learnts;
            self.deleted_cnt = 0;
            for w in &mut self.w_list { w.clear(); }
            for b in &mut self.bin_w { b.clear(); }
            for c in 0..n_new {
                let off = self.c_off[c] as usize;
                let len = self.c_len[c] as usize;
                let l0 = self.lits[off];
                let l1 = self.lits[off + 1];
                if len == 2 {
                    self.bin_w[l0 as usize].push(BinEdge { other: l1, cid: c as u32 });
                    self.bin_w[l1 as usize].push(BinEdge { other: l0, cid: c as u32 });
                } else {
                    self.w_list[l0 as usize].push(WatchEntry { cid: c as u32, blocker: l1 });
                    self.w_list[l1 as usize].push(WatchEntry { cid: c as u32, blocker: l0 });
                }
            }
        }

        fn check_xor_for_var(&mut self, v: usize) -> i32 {
            if v >= self.xor_by_var.len() || self.xor_by_var[v].is_empty() {
                return -1;
            }
            let n_ri = self.xor_by_var[v].len();
            for k in 0..n_ri {
                let ri = self.xor_by_var[v][k];
                let mut unass_cnt = 0usize;
                let mut unass_v = 0usize;
                let mut par = self.xor_rows[ri].rhs;
                let rlen = self.xor_rows[ri].vars.len();
                for j in 0..rlen {
                    let xv = self.xor_rows[ri].vars[j];
                    let val = self.val[xv];
                    if val == -1 {
                        unass_cnt += 1;
                        unass_v = xv;
                        if unass_cnt > 1 { break; }
                    } else if val == 1 {
                        par = !par;
                    }
                }
                if unass_cnt == 0 && par {
                    // Synthesize exact conflict clause forbidding current assignment to row vars
                    let mut cl = Vec::with_capacity(rlen);
                    for j in 0..rlen {
                        let xv = self.xor_rows[ri].vars[j];
                        let lit = ((xv as u32) << 1) | if self.val[xv] == 1 { 1 } else { 0 };
                        cl.push(lit);
                    }
                    if cl.len() == 1 {
                        self.unsat = true;
                        return -2;
                    }
                    // Place the two highest-level literals at cl[0], cl[1] for valid 2WL invariants.
                    let mut bi0 = 0usize;
                    for i in 1..cl.len() {
                        if self.level[(cl[i] >> 1) as usize] > self.level[(cl[bi0] >> 1) as usize] {
                            bi0 = i;
                        }
                    }
                    cl.swap(0, bi0);
                    let mut bi1 = 1usize;
                    for i in 2..cl.len() {
                        if self.level[(cl[i] >> 1) as usize] > self.level[(cl[bi1] >> 1) as usize] {
                            bi1 = i;
                        }
                    }
                    cl.swap(1, bi1);
                    let cid = self.add_clause(&cl, true, cl.len().min(u16::MAX as usize) as u16) as i32;
                    return cid;
                } else if unass_cnt == 1 {
                    let want = if par { 1i8 } else { 0i8 };
                    let ulit = ((unass_v as u32) << 1) | if want == 1 { 0 } else { 1 };
                    let mut cl = Vec::with_capacity(rlen);
                    cl.push(ulit);
                    for j in 0..rlen {
                        let xv = self.xor_rows[ri].vars[j];
                        if xv == unass_v { continue; }
                        let lit = ((xv as u32) << 1) | if self.val[xv] == 1 { 1 } else { 0 };
                        cl.push(lit);
                    }
                    if cl.len() == 1 {
                        if !self.enqueue(ulit, -1) {
                            self.unsat = true;
                            return -2;
                        }
                    } else {
                        // Place highest-level falsified literal at cl[1] for valid 2WL invariants.
                        let mut bi1 = 1usize;
                        for i in 2..cl.len() {
                            if self.level[(cl[i] >> 1) as usize] > self.level[(cl[bi1] >> 1) as usize] {
                                bi1 = i;
                            }
                        }
                        cl.swap(1, bi1);
                        let cid = self.add_clause(&cl, true, cl.len().min(u16::MAX as usize) as u16) as i32;
                        self.enqueue(ulit, cid);
                    }
                }
            }
            -1
        }

        fn vivify_clauses(&mut self) {
            if !self.trail_lim.is_empty() || self.c_off.is_empty() {
                return;
            }
            let total = self.c_off.len();
            let mut checked = 0usize;
            for c in (0..total).rev() {
                if checked >= 96 || self.unsat {
                    break;
                }
                if self.c_del[c] != 0 || self.c_lbd[c] > 5 {
                    continue;
                }
                let len = self.c_len[c] as usize;
                if len < 3 || len > 10 {
                    continue;
                }
                checked += 1;
                let off = self.c_off[c] as usize;
                let orig: Vec<u32> = self.lits[off..off + len].to_vec();
                let mut shrunk: Option<Vec<u32>> = None;
                let mut skip_clause = false;
                for i in 0..orig.len() {
                    let lit = orig[i];
                    let v = (lit >> 1) as usize;
                    let want = ((lit & 1) ^ 1) as i8;
                    let cur = self.val[v];
                    if cur == want {
                        skip_clause = true;
                        break;
                    }
                    if cur != -1 {
                        // Already falsified at current prefix: drop literal!
                        let mut cand = orig[..i].to_vec();
                        cand.extend_from_slice(&orig[i + 1..]);
                        shrunk = Some(cand);
                        break;
                    }
                    self.trail_lim.push(self.trail.len());
                    self.enqueue(lit ^ 1, -1);
                    if self.propagate() != -1 {
                        // Contradiction assuming ~orig[0..=i]: prefix+lit is a valid shorter clause!
                        shrunk = Some(orig[..=i].to_vec());
                        break;
                    }
                }
                self.cancel_until(0);
                if skip_clause {
                    continue;
                }
                if let Some(new_cl) = shrunk {
                    if new_cl.len() < orig.len() {
                        self.c_del[c] = 1;
                        self.deleted_cnt = self.deleted_cnt.saturating_add(1);
                        if self.c_learnt[c] != 0 {
                            self.n_learnts = self.n_learnts.saturating_sub(1);
                        }
                        if new_cl.is_empty() {
                            self.unsat = true;
                            return;
                        } else if new_cl.len() == 1 {
                            if !self.enqueue(new_cl[0], -1) || self.propagate() != -1 {
                                self.unsat = true;
                                return;
                            }
                        } else {
                            let nlbd = new_cl.len().min(u16::MAX as usize) as u16;
                            self.add_clause(&new_cl, self.c_learnt[c] != 0, nlbd);
                        }
                    }
                }
            }
        }

        pub fn solve_with_assumptions(&mut self, assumptions: &[i32], max_conflicts: usize) -> AssumptionOutcome {
            if self.unsat {
                return AssumptionOutcome {
                    verdict: "UNSAT".into(),
                    model: Vec::new(),
                    unsat_core: Vec::new(),
                    conflicts: self.conflicts,
                };
            }
            self.cancel_until(0);
            if self.propagate() != -1 {
                self.unsat = true;
                return AssumptionOutcome {
                    verdict: "UNSAT".into(),
                    model: Vec::new(),
                    unsat_core: Vec::new(),
                    conflicts: self.conflicts,
                };
            }
            let start_confl = self.conflicts;
            let mut assump_lits: Vec<u32> = Vec::with_capacity(assumptions.len());
            for &raw in assumptions {
                if raw == 0 { continue; }
                let uv = raw.unsigned_abs() as usize;
                if uv == 0 || uv > self.n_vars { continue; }
                assump_lits.push(enc_lit(raw));
            }
            let mut assump_levels: Vec<(u32, usize)> = Vec::with_capacity(assump_lits.len());
            loop {
                if max_conflicts > 0 && (self.conflicts - start_confl) >= max_conflicts {
                    self.cancel_until(0);
                    return AssumptionOutcome {
                        verdict: "UNKNOWN".into(),
                        model: Vec::new(),
                        unsat_core: Vec::new(),
                        conflicts: self.conflicts,
                    };
                }
                let confl = self.propagate();
                if confl != -1 {
                    self.conflicts += 1;
                    if confl == -2 || self.trail_lim.is_empty() {
                        self.unsat = true;
                        return AssumptionOutcome {
                            verdict: "UNSAT".into(),
                            model: Vec::new(),
                            unsat_core: Vec::new(),
                            conflicts: self.conflicts,
                        };
                    }
                    let (bt_level, lbd) = self.analyze(confl);
                    let out = std::mem::take(&mut self.ana_out);
                    // Extract exact failed assumption core if clause only depends on assumption levels
                    let max_assump_lvl = assump_lits.len();
                    if out.is_empty() || (bt_level == 0 && self.trail_lim.len() <= max_assump_lvl) {
                        let mut core = Vec::new();
                        for &l in &out {
                            for &(al, _) in &assump_levels {
                                if l == (al ^ 1) {
                                    core.push(dec_lit(al));
                                }
                            }
                        }
                        if core.is_empty() {
                            for &(al, _) in &assump_levels {
                                core.push(dec_lit(al));
                            }
                        }
                        self.ana_out = out;
                        self.cancel_until(0);
                        return AssumptionOutcome {
                            verdict: "UNSAT".into(),
                            model: Vec::new(),
                            unsat_core: core,
                            conflicts: self.conflicts,
                        };
                    }
                    self.cancel_until(bt_level);
                    assump_levels.retain(|&(_, lvl)| lvl <= bt_level);
                    if out.len() == 1 {
                        if !self.enqueue(out[0], -1) {
                            self.ana_out = out;
                            let core: Vec<i32> = assump_levels.iter().map(|&(al, _)| dec_lit(al)).collect();
                            self.cancel_until(0);
                            return AssumptionOutcome {
                                verdict: "UNSAT".into(),
                                model: Vec::new(),
                                unsat_core: core,
                                conflicts: self.conflicts,
                            };
                        }
                    } else {
                        let cid = self.add_clause(&out, true, lbd) as i32;
                        self.enqueue(out[0], cid);
                    }
                    self.ana_out = out;
                    self.act_inc /= 0.95;
                    self.cl_act_inc *= 1.001001001;
                } else if self.trail_lim.len() < assump_lits.len() {
                    let next_al = assump_lits[self.trail_lim.len()];
                    let v = (next_al >> 1) as usize;
                    let want = ((next_al & 1) ^ 1) as i8;
                    let cur = self.val[v];
                    if cur == want {
                        self.trail_lim.push(self.trail.len());
                        assump_levels.push((next_al, self.trail_lim.len()));
                        continue;
                    } else if cur != -1 {
                        // Direct conflict between assumption `next_al` and current assignment
                        let mut core = vec![dec_lit(next_al)];
                        if self.level[v] > 0 {
                            self.seen_stamp = self.seen_stamp.wrapping_add(1).max(1);
                            let stmp = self.seen_stamp;
                            let mut stk = vec![v];
                            self.seen[v] = stmp;
                            while let Some(cv) = stk.pop() {
                                let rc = self.reason[cv];
                                if rc < 0 {
                                    for &(al, _) in &assump_levels {
                                        if (al >> 1) as usize == cv {
                                            let dl = dec_lit(al);
                                            if !core.contains(&dl) { core.push(dl); }
                                        }
                                    }
                                    continue;
                                }
                                let roff = self.c_off[rc as usize] as usize;
                                let rlen = self.c_len[rc as usize] as usize;
                                for k in 0..rlen {
                                    let rv = (self.lits[roff + k] >> 1) as usize;
                                    if rv != cv && self.level[rv] > 0 && self.seen[rv] != stmp {
                                        self.seen[rv] = stmp;
                                        stk.push(rv);
                                    }
                                }
                            }
                        }
                        self.cancel_until(0);
                        return AssumptionOutcome {
                            verdict: "UNSAT".into(),
                            model: Vec::new(),
                            unsat_core: core,
                            conflicts: self.conflicts,
                        };
                    }
                    self.trail_lim.push(self.trail.len());
                    assump_levels.push((next_al, self.trail_lim.len()));
                    self.enqueue(next_al, -1);
                } else {
                    let mut next_v = None;
                    while let Some(v) = self.heap_pop() {
                        if self.val[v] == -1 {
                            next_v = Some(v);
                            break;
                        }
                    }
                    let Some(nv) = next_v else {
                        let model: Vec<i8> = self.val.iter().map(|&x| if x == 1 { 1 } else { 0 }).collect();
                        self.cancel_until(0);
                        return AssumptionOutcome {
                            verdict: "SAT".into(),
                            model,
                            unsat_core: Vec::new(),
                            conflicts: self.conflicts,
                        };
                    };
                    self.trail_lim.push(self.trail.len());
                    let ph = self.phase[nv];
                    let lit = ((nv as u32) << 1) | if ph == 1 { 0 } else { 1 };
                    self.enqueue(lit, -1);
                }
            }
        }

        fn mem_bytes(&self) -> usize {
            self.val.capacity()
                + self.phase.capacity()
                + self.level.capacity() * 4
                + self.reason.capacity() * 4
                + self.trail.capacity() * 4
                + self.lits.capacity() * 4
                + self.c_off.capacity() * 4
                + self.c_len.capacity() * 2
                + self.c_lbd.capacity() * 2
                + self.w_list.iter().map(|w| w.capacity() * 8).sum::<usize>()
                + self.bin_w.iter().map(|w| w.capacity() * 8).sum::<usize>()
        }

        #[inline]
        fn heap_up(&mut self, mut i: usize) {
            let v = self.heap[i];
            let va = self.act[v];
            while i > 0 {
                let p = (i - 1) >> 1;
                let pv = self.heap[p];
                if va <= self.act[pv] {
                    break;
                }
                self.heap[i] = pv;
                self.heap_pos[pv] = i as i32;
                i = p;
            }
            self.heap[i] = v;
            self.heap_pos[v] = i as i32;
        }

        #[inline]
        fn heap_down(&mut self, mut i: usize) {
            let n = self.heap.len();
            let v = self.heap[i];
            let va = self.act[v];
            loop {
                let l = (i << 1) + 1;
                if l >= n {
                    break;
                }
                let r = l + 1;
                let mc = if r < n && self.act[self.heap[r]] > self.act[self.heap[l]] { r } else { l };
                let cv = self.heap[mc];
                if va >= self.act[cv] {
                    break;
                }
                self.heap[i] = cv;
                self.heap_pos[cv] = i as i32;
                i = mc;
            }
            self.heap[i] = v;
            self.heap_pos[v] = i as i32;
        }

        fn heap_insert(&mut self, v: usize) {
            if self.heap_pos[v] != -1 {
                return;
            }
            let i = self.heap.len();
            self.heap.push(v);
            self.heap_pos[v] = i as i32;
            self.heap_up(i);
        }

        fn heap_pop(&mut self) -> Option<usize> {
            let top = *self.heap.first()?;
            self.heap_pos[top] = -1;
            let Some(last) = self.heap.pop() else {
                return Some(top);
            };
            if !self.heap.is_empty() {
                self.heap[0] = last;
                self.heap_pos[last] = 0;
                self.heap_down(0);
            }
            Some(top)
        }

        fn bump_var(&mut self, v: usize) {
            self.act[v] += self.act_inc;
            if self.act[v] > 1e100 {
                for a in &mut self.act {
                    *a *= 1e-100;
                }
                self.act_inc *= 1e-100;
            }
            let pos = self.heap_pos[v];
            if pos >= 0 {
                self.heap_up(pos as usize);
            }
            self.vmtf_move_to_front(v);
        }

        fn add_clause(&mut self, arr: &[u32], is_learnt: bool, lbd: u16) -> u32 {
            let cid = self.c_off.len() as u32;
            let off = self.lits.len() as u32;
            self.c_off.push(off);
            self.c_len.push(arr.len().min(u16::MAX as usize) as u16);
            self.c_lbd.push(lbd);
            self.c_learnt.push(if is_learnt { 1 } else { 0 });
            self.c_del.push(0);
            self.c_used.push(0);
            self.c_act.push(if is_learnt { self.cl_act_inc } else { 0.0 });
            self.lits.extend_from_slice(arr);
            let l0 = arr[0];
            let l1 = arr[1];
            if arr.len() == 2 {
                self.bin_w[l0 as usize].push(BinEdge { other: l1, cid });
                self.bin_w[l1 as usize].push(BinEdge { other: l0, cid });
            } else {
                self.w_list[l0 as usize].push(WatchEntry { cid, blocker: l1 });
                self.w_list[l1 as usize].push(WatchEntry { cid, blocker: l0 });
            }
            if is_learnt {
                self.n_learnts += 1;
            }
            cid
        }

        #[inline]
        fn enqueue(&mut self, lit: u32, reason_cid: i32) -> bool {
            let v = (lit >> 1) as usize;
            let desired = ((lit & 1) ^ 1) as i8;
            let cur = self.val[v];
            if cur != -1 {
                return cur == desired;
            }
            self.val[v] = desired;
            self.phase[v] = desired;
            self.level[v] = self.trail_lim.len() as i32;
            self.reason[v] = reason_cid;
            self.trail.push(lit);
            true
        }

        fn cancel_until(&mut self, lvl: usize) {
            if self.trail_lim.len() <= lvl {
                return;
            }
            let target_top = self.trail_lim[lvl];
            while self.trail.len() > target_top {
                let Some(lit) = self.trail.pop() else {
                    break;
                };
                let v = (lit >> 1) as usize;
                if self.val[v] != -1 {
                    self.phase[v] = self.val[v];
                }
                self.val[v] = -1;
                self.reason[v] = -1;
                self.heap_insert(v);
                if v < self.vmtf_stamp.len()
                    && (self.vmtf_search == -1 || self.vmtf_stamp[v] > self.vmtf_stamp[self.vmtf_search as usize])
                {
                    self.vmtf_search = v as i32;
                }
            }
            self.qhead = target_top;
            self.qhead_bin = target_top;
            self.trail_lim.truncate(lvl);
        }

        fn propagate(&mut self) -> i32 {
            while self.qhead < self.trail.len() {
                // 1. Binary-first two-pointer BCP: drain all binary implications first
                while self.qhead_bin < self.trail.len() {
                    let p = self.trail[self.qhead_bin];
                    self.qhead_bin += 1;
                    self.propagations += 1;
                    let fpu = (p ^ 1) as usize;
                    for k in 0..self.bin_w[fpu].len() {
                        let e = self.bin_w[fpu][k];
                        let ovar = (e.other >> 1) as usize;
                        let ov = self.val[ovar];
                        let want = ((e.other & 1) ^ 1) as i8;
                        if ov == -1 {
                            self.val[ovar] = want;
                            self.level[ovar] = self.trail_lim.len() as i32;
                            self.reason[ovar] = e.cid as i32;
                            self.trail.push(e.other);
                        } else if ov != want {
                            return e.cid as i32;
                        }
                    }
                }

                // 2. General >= 3-literal watches with inline blocker (reusable prop_buf, zero alloc)
                let p = self.trail[self.qhead];
                self.qhead += 1;
                let fp = p ^ 1;
                let fpu = fp as usize;
                let mut wc = std::mem::take(&mut self.prop_buf);
                wc.clear();
                std::mem::swap(&mut wc, &mut self.w_list[fpu]);
                let mut j = 0usize;
                let n_w = wc.len();
                let mut conflict_cid = -1i32;

                for i in 0..n_w {
                    let entry = wc[i];
                    let blk = entry.blocker;
                    let bv = self.val[(blk >> 1) as usize];
                    if bv != -1 && ((bv ^ ((blk & 1) as i8)) == 1) {
                        wc[j] = entry;
                        j += 1;
                        continue;
                    }
                    let cid = entry.cid as usize;
                    if self.c_del[cid] != 0 {
                        continue;
                    }
                    let off = self.c_off[cid] as usize;
                    let len = self.c_len[cid] as usize;
                    if self.lits[off] == fp {
                        self.lits.swap(off, off + 1);
                    }
                    let first = self.lits[off];
                    let fv = self.val[(first >> 1) as usize];
                    if fv != -1 && ((fv ^ ((first & 1) as i8)) == 1) {
                        wc[j] = WatchEntry { cid: cid as u32, blocker: first };
                        j += 1;
                        continue;
                    }
                    let mut found = false;
                    for k in 2..len {
                        let lk = self.lits[off + k];
                        let kv = self.val[(lk >> 1) as usize];
                        if kv == -1 || ((kv ^ ((lk & 1) as i8)) == 1) {
                            self.lits[off + 1] = lk;
                            self.lits[off + k] = fp;
                            self.w_list[lk as usize].push(WatchEntry { cid: cid as u32, blocker: first });
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        wc[j] = WatchEntry { cid: cid as u32, blocker: first };
                        j += 1;
                        if fv == -1 {
                            let fvar = (first >> 1) as usize;
                            let want = ((first & 1) ^ 1) as i8;
                            self.val[fvar] = want;
                            self.level[fvar] = self.trail_lim.len() as i32;
                            self.reason[fvar] = cid as i32;
                            self.trail.push(first);
                        } else {
                            for r in (i + 1)..n_w {
                                wc[j] = wc[r];
                                j += 1;
                            }
                            conflict_cid = cid as i32;
                            break;
                        }
                    }
                }
                wc.truncate(j);
                std::mem::swap(&mut wc, &mut self.w_list[fpu]);
                self.prop_buf = wc;
                if conflict_cid != -1 {
                    return conflict_cid;
                }
                if !self.xor_rows.is_empty() {
                    let xc = self.check_xor_for_var((p >> 1) as usize);
                    if xc != -1 {
                        return xc;
                    }
                }
            }
            -1
        }

        fn lit_redundant(&mut self, v: usize, stamp: u32, level_mask: u64) -> bool {
            if self.reason[v] < 0 {
                return false;
            }
            self.ana_stack.clear();
            self.ana_clear.clear();
            self.ana_stack.push(v);
            while let Some(cur) = self.ana_stack.pop() {
                let rcid = self.reason[cur];
                if rcid < 0 {
                    for &tv in &self.ana_clear {
                        self.seen[tv] = 0;
                        self.poison[tv] = stamp;
                    }
                    self.poison[v] = stamp;
                    return false;
                }
                let roff = self.c_off[rcid as usize] as usize;
                let rlen = self.c_len[rcid as usize] as usize;
                for k in 0..rlen {
                    let rl = self.lits[roff + k];
                    let rv = (rl >> 1) as usize;
                    if rv == cur {
                        continue;
                    }
                    let rlv = self.level[rv];
                    if rlv <= 0 || self.seen[rv] == stamp {
                        continue;
                    }
                    if self.reason[rv] < 0
                        || self.poison[rv] == stamp
                        || (level_mask & (1u64 << ((rlv as u32) & 63))) == 0
                    {
                        for &tv in &self.ana_clear {
                            self.seen[tv] = 0;
                            self.poison[tv] = stamp;
                        }
                        self.poison[v] = stamp;
                        return false;
                    }
                    self.seen[rv] = stamp;
                    self.ana_clear.push(rv);
                    self.ana_stack.push(rv);
                }
            }
            true
        }

        fn analyze(&mut self, confl_cid: i32) -> (usize, u16) {
            let cur_level = self.trail_lim.len() as i32;
            self.seen_stamp = self.seen_stamp.wrapping_add(1).max(1);
            let stamp = self.seen_stamp;
            self.ana_raw.clear();
            self.ana_out.clear();
            let mut path_c = 0usize;
            let mut p_opt: Option<u32> = None;
            let mut idx = self.trail.len().saturating_sub(1);
            let mut cid = confl_cid;

            loop {
                let cidu = cid as usize;
                let off = self.c_off[cidu] as usize;
                let len = self.c_len[cidu] as usize;
                if self.c_learnt[cidu] != 0 {
                    self.c_used[cidu] = 1;
                    self.c_act[cidu] += self.cl_act_inc;
                    if self.c_act[cidu] > 1e100 {
                        for k in self.n_orig..self.c_off.len() {
                            self.c_act[k] *= 1e-100;
                        }
                        self.cl_act_inc *= 1e-100;
                    }
                    if self.c_lbd[cidu] > 2 {
                        self.lbd_stamp = self.lbd_stamp.wrapping_add(1).max(1);
                        let ls = self.lbd_stamp;
                        let mut dyn_lbd = 0u16;
                        for k in 0..len {
                            let lv = self.level[(self.lits[off + k] >> 1) as usize];
                            if lv > 0 {
                                let lvu = lv as usize;
                                if self.lbd_seen[lvu] != ls {
                                    self.lbd_seen[lvu] = ls;
                                    dyn_lbd = dyn_lbd.saturating_add(1);
                                }
                            }
                        }
                        if dyn_lbd > 0 && dyn_lbd < self.c_lbd[cidu] {
                            self.c_lbd[cidu] = dyn_lbd;
                        }
                    }
                }
                let skip_var = p_opt.map(|pl| (pl >> 1) as usize);
                for k in 0..len {
                    let q = self.lits[off + k];
                    let qv = (q >> 1) as usize;
                    if Some(qv) == skip_var {
                        continue;
                    }
                    if self.seen[qv] != stamp && self.level[qv] > 0 {
                        self.seen[qv] = stamp;
                        self.bump_var(qv);
                        if self.level[qv] >= cur_level {
                            path_c += 1;
                        } else {
                            self.ana_raw.push(q);
                        }
                    }
                }
                loop {
                    if self.seen[(self.trail[idx] >> 1) as usize] == stamp {
                        break;
                    }
                    if idx == 0 {
                        break;
                    }
                    idx -= 1;
                }
                let p = self.trail[idx];
                p_opt = Some(p);
                if idx > 0 {
                    idx -= 1;
                }
                cid = self.reason[(p >> 1) as usize];
                self.seen[(p >> 1) as usize] = 0;
                path_c = path_c.saturating_sub(1);
                if path_c == 0 {
                    break;
                }
            }

            let Some(p_uip) = p_opt else {
                return (0, 1);
            };
            let uip = p_uip ^ 1;
            let mut level_mask = 0u64;
            for &q in &self.ana_raw {
                let lv = self.level[(q >> 1) as usize];
                if lv > 0 {
                    level_mask |= 1u64 << ((lv as u32) & 63);
                }
            }

            self.ana_out.push(uip);
            let mut max_lvl = 0usize;
            let mut max_idx = 1usize;

            let raw_len = self.ana_raw.len();
            for ri in 0..raw_len {
                let q = self.ana_raw[ri];
                let qv = (q >> 1) as usize;
                if !self.lit_redundant(qv, stamp, level_mask) {
                    let lv = self.level[qv] as usize;
                    if lv > max_lvl {
                        max_lvl = lv;
                        max_idx = self.ana_out.len();
                    }
                    self.ana_out.push(q);
                }
            }
            if self.ana_out.len() > 2 && self.ana_out.len() <= 30 {
                let mut drop_mask = 0u32;
                let bins = &self.bin_w[uip as usize];
                for e in bins {
                    let neg = e.other ^ 1;
                    for i in 1..self.ana_out.len() {
                        if self.ana_out[i] == neg {
                            drop_mask |= 1u32 << i;
                        }
                    }
                }
                if drop_mask != 0 {
                    let mut w = 1usize;
                    let orig_len = self.ana_out.len();
                    for i in 1..orig_len {
                        if (drop_mask & (1u32 << i)) == 0 {
                            self.ana_out[w] = self.ana_out[i];
                            w += 1;
                        }
                    }
                    self.ana_out.truncate(w);
                    max_lvl = 0;
                    max_idx = 1;
                    for i in 1..self.ana_out.len() {
                        let lv = self.level[(self.ana_out[i] >> 1) as usize] as usize;
                        if lv > max_lvl {
                            max_lvl = lv;
                            max_idx = i;
                        }
                    }
                }
            }
            if self.ana_out.len() > 2 && max_idx != 1 {
                self.ana_out.swap(1, max_idx);
            }

            let out_len = self.ana_out.len();
            for i in 1..out_len {
                let qv = (self.ana_out[i] >> 1) as usize;
                let rcid = self.reason[qv];
                if rcid >= 0 {
                    let rcu = rcid as usize;
                    if self.c_learnt[rcu] != 0 && self.c_lbd[rcu] <= 2 {
                        self.bump_var(qv);
                    }
                }
            }

            self.lbd_stamp = self.lbd_stamp.wrapping_add(1).max(1);
            let ls = self.lbd_stamp;
            let mut lbd = 0u16;
            for &l in &self.ana_out {
                let lv = self.level[(l >> 1) as usize] as usize;
                if self.lbd_seen[lv] != ls {
                    self.lbd_seen[lv] = ls;
                    lbd = lbd.saturating_add(1);
                }
            }
            (max_lvl, lbd)
        }

        fn reduce_db(&mut self) {
            let total = self.c_off.len();
            if self.locked_stamp.len() < total {
                self.locked_stamp.resize(total, 0);
            }
            self.locked_gen = self.locked_gen.wrapping_add(1).max(1);
            if self.locked_gen == 1 {
                self.locked_stamp.fill(0);
            }
            let gen = self.locked_gen;
            for &lit in &self.trail {
                let rc = self.reason[(lit >> 1) as usize];
                if rc >= 0 {
                    self.locked_stamp[rc as usize] = gen;
                }
            }
            let mut cands: Vec<usize> = Vec::with_capacity(self.n_learnts);
            for c in self.n_orig..total {
                if self.c_del[c] == 0
                    && self.c_learnt[c] != 0
                    && self.c_len[c] > 2
                    && self.c_lbd[c] > 2
                    && self.locked_stamp[c] != gen
                {
                    if self.c_lbd[c] <= 4 && self.c_used[c] != 0 {
                        self.c_used[c] = 0;
                        continue;
                    }
                    cands.push(c);
                }
            }
            cands.sort_by(|&a, &b| {
                let tier_a = if self.c_lbd[a] <= 3 {
                    0u8
                } else if self.c_lbd[a] <= 5 {
                    1u8
                } else {
                    2u8
                };
                let tier_b = if self.c_lbd[b] <= 3 {
                    0u8
                } else if self.c_lbd[b] <= 5 {
                    1u8
                } else {
                    2u8
                };
                tier_b
                    .cmp(&tier_a)
                    .then_with(|| self.c_lbd[b].cmp(&self.c_lbd[a]))
                    .then_with(|| self.c_act[a].partial_cmp(&self.c_act[b]).unwrap_or(std::cmp::Ordering::Equal))
            });
            for &c in cands.iter().take(cands.len() >> 1) {
                if self.drat_enabled {
                    let off = self.c_off[c] as usize;
                    let len = self.c_len[c] as usize;
                    let dcl: Vec<i32> = (0..len).map(|k| dec_lit(self.lits[off + k])).collect();
                    self.drat_steps.push((false, dcl));
                }
                self.c_del[c] = 1;
                self.deleted_cnt = self.deleted_cnt.saturating_add(1);
                self.n_learnts = self.n_learnts.saturating_sub(1);
            }
        }

        pub fn step_conflicts(&mut self, budget: usize, max_total_conflicts: usize) -> &'static str {
            if self.unsat {
                return "UNSAT";
            }
            if self.sat {
                return "SAT";
            }
            let mut slice_confl = 0usize;
            while slice_confl < budget {
                if max_total_conflicts > 0 && self.conflicts >= max_total_conflicts {
                    return "UNKNOWN";
                }
                let confl = self.propagate();
                if confl != -1 {
                    self.conflicts += 1;
                    slice_confl += 1;
                    self.confl_since_restart += 1;
                    if confl == -2 || self.trail_lim.is_empty() {
                        if self.drat_enabled {
                            self.drat_steps.push((true, Vec::new()));
                        }
                        self.unsat = true;
                        return "UNSAT";
                    }
                    if self.trail.len() > self.best_trail_len {
                        self.best_trail_len = self.trail.len();
                        for &l in &self.trail {
                            let v = (l >> 1) as usize;
                            self.best_phase[v] = self.val[v];
                        }
                    }
                    let (bt_level, lbd) = self.analyze(confl);
                    let lbdf = lbd as f64;
                    let inv_c = 1.0 / (self.conflicts as f64);
                    let a_fast = inv_c.max(0.03125);
                    let a_slow = inv_c.max(0.000244140625);
                    let a_trail = inv_c.max(0.0002);
                    let tlen = self.trail.len() as f64;
                    self.ema_fast += a_fast * (lbdf - self.ema_fast);
                    self.ema_slow += a_slow * (lbdf - self.ema_slow);
                    self.trail_ema += a_trail * (tlen - self.trail_ema);
                    self.cancel_until(bt_level);
                    let out = std::mem::take(&mut self.ana_out);
                    if self.drat_enabled {
                        let dcl: Vec<i32> = out.iter().map(|&l| dec_lit(l)).collect();
                        self.drat_steps.push((true, dcl));
                    }
                    if out.len() <= 1 {
                        if let Some(&uip) = out.first() {
                            if !self.enqueue(uip, -1) {
                                self.ana_out = out;
                                if self.drat_enabled {
                                    self.drat_steps.push((true, Vec::new()));
                                }
                                self.unsat = true;
                                return "UNSAT";
                            }
                        }
                    } else {
                        let cid = self.add_clause(&out, true, lbd) as i32;
                        self.enqueue(out[0], cid);
                    }
                    self.ana_out = out;
                    let decay = (0.88 + (self.conflicts.min(700) as f64) * 0.0001).min(0.95);
                    self.act_inc /= decay;
                    self.cl_act_inc *= 1.001001001;

                    // Focused <-> Stable mode alternation (Kissat-style)
                    if self.conflicts >= self.next_mode_switch {
                        self.stable_mode = !self.stable_mode;
                        let span = ((self.conflicts / 2).max(800)).min(16_000);
                        self.next_mode_switch = self.conflicts + span;
                        if self.stable_mode && self.best_trail_len > 0 {
                            let bp = self.best_phase.clone();
                            self.set_target_phase(&bp);
                        }
                    }

                    let rst_min = ((if self.stable_mode { 120.0 } else { 50.0 }) * self.restart_scale) as usize;
                    let rst_ratio = if self.stable_mode { 0.72 } else { 0.80 };
                    if self.confl_since_restart >= rst_min.max(30) && self.ema_fast * rst_ratio > self.ema_slow {
                        if self.conflicts >= 100
                            && self.trail_ema > 0.0
                            && (self.trail.len() as f64) > 1.40 * self.trail_ema
                        {
                            self.confl_since_restart = 0;
                        } else {
                            self.confl_since_restart = 0;
                            self.restarts += 1;
                            let mut top_act = 0.0_f64;
                            while let Some(&hv) = self.heap.first() {
                                if self.val[hv] == -1 {
                                    top_act = self.act[hv];
                                    break;
                                }
                                self.heap_pop();
                            }
                            let mut reuse_lvl = 0usize;
                            for lvl in 0..self.trail_lim.len() {
                                let dv = (self.trail[self.trail_lim[lvl]] >> 1) as usize;
                                if self.act[dv] >= top_act {
                                    reuse_lvl = lvl + 1;
                                } else {
                                    break;
                                }
                            }
                            self.cancel_until(reuse_lvl);
                            if reuse_lvl == 0 && self.conflicts.saturating_sub(self.last_vivify_confl) >= 1500 {
                                self.last_vivify_confl = self.conflicts;
                                self.vivify_clauses();
                                if self.unsat {
                                    return "UNSAT";
                                }
                            }
                        }
                    }
                    if self.n_learnts >= self.max_learnts {
                        self.reduce_db();
                        if self.trail_lim.is_empty() {
                            self.compact_arena();
                        }
                        self.max_learnts = (self.max_learnts * 11 / 10) + 64;
                    }
                } else {
                    let mut next_v = if self.stable_mode {
                        self.vmtf_pick()
                    } else {
                        None
                    };
                    if next_v.is_none() {
                        while let Some(v) = self.heap_pop() {
                            if self.val[v] == -1 {
                                next_v = Some(v);
                                break;
                            }
                        }
                    }
                    let Some(nv) = next_v else {
                        self.sat = true;
                        return "SAT";
                    };
                    self.trail_lim.push(self.trail.len());
                    let mut ph = self.phase[nv];
                    if (self.conflicts & 3) == 0 {
                        if let Some(ref tp) = self.target_phase {
                            if tp[nv] == 0 || tp[nv] == 1 {
                                ph = tp[nv];
                            }
                        } else if (self.restarts & 1) == 1 && self.best_phase[nv] >= 0 {
                            ph = self.best_phase[nv];
                        }
                    }
                    let lit = ((nv as u32) << 1) | if ph == 1 { 0 } else { 1 };
                    self.enqueue(lit, -1);
                }
            }
            "RUNNING"
        }
    }

    // -----------------------------------------------------------------------
    // 5. Engine B: Incremental-Break ProbSAT Local Search
    // -----------------------------------------------------------------------

    struct ProbSatSolver {
        val: Vec<i8>,
        best_val: Vec<i8>,
        best_unsat: usize,
        flips: usize,
        rng: u32,
        w_tab: [f32; 64],
        cl_off: Vec<u32>,
        cl_lits: Vec<u32>,
        pos_off: Vec<u32>,
        pos_data: Vec<u32>,
        neg_off: Vec<u32>,
        neg_data: Vec<u32>,
        sat_cnt: Vec<u16>,
        sat_xor: Vec<u32>,
        break_cnt: Vec<u16>,
        unsat_list: Vec<u32>,
        unsat_pos: Vec<i32>,
    }

    impl ProbSatSolver {
        #[allow(dead_code)]
        fn new(n_vars: usize, clauses: &[Vec<u32>]) -> Self {
            Self::new_with_phase(n_vars, clauses, None)
        }

        fn new_with_phase(n_vars: usize, clauses: &[Vec<u32>], init_phase: Option<&[i8]>) -> Self {
            let mut rng = 0x9e3779b9u32;
            let mut val = vec![0i8; n_vars];
            for (vi, v) in val.iter_mut().enumerate() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                let prior = init_phase.and_then(|p| p.get(vi).copied()).unwrap_or(-1);
                *v = if prior == 0 || prior == 1 {
                    prior
                } else if (rng & 1) != 0 {
                    1
                } else {
                    0
                };
            }
            let best_val = val.clone();
            let mut w_tab = [0.0f32; 64];
            for (b, slot) in w_tab.iter_mut().enumerate() {
                *slot = (0.9 + b as f64).powf(-2.3) as f32;
            }
            let n_cl = clauses.len();
            let mut pos_cnt = vec![0u32; n_vars];
            let mut neg_cnt = vec![0u32; n_vars];
            let mut tot_lits = 0usize;
            for cl in clauses {
                tot_lits += cl.len();
                for &lit in cl {
                    let v = (lit >> 1) as usize;
                    if (lit & 1) == 0 {
                        pos_cnt[v] += 1;
                    } else {
                        neg_cnt[v] += 1;
                    }
                }
            }
            let mut pos_off = vec![0u32; n_vars + 1];
            let mut neg_off = vec![0u32; n_vars + 1];
            for v in 0..n_vars {
                pos_off[v + 1] = pos_off[v] + pos_cnt[v];
                neg_off[v + 1] = neg_off[v] + neg_cnt[v];
            }
            let mut pos_cur = pos_off[..n_vars].to_vec();
            let mut neg_cur = neg_off[..n_vars].to_vec();
            let mut pos_data = vec![0u32; pos_off[n_vars] as usize];
            let mut neg_data = vec![0u32; neg_off[n_vars] as usize];
            let mut cl_off = Vec::with_capacity(n_cl + 1);
            let mut cl_lits = Vec::with_capacity(tot_lits);
            let mut sat_cnt = vec![0u16; n_cl];
            let mut sat_xor = vec![0u32; n_cl];
            let mut break_cnt = vec![0u16; n_vars];
            let mut unsat_list = Vec::with_capacity(n_cl / 4 + 16);
            let mut unsat_pos = vec![-1i32; n_cl];

            cl_off.push(0);
            for (cid, cl) in clauses.iter().enumerate() {
                let mut sc = 0u16;
                let mut sx = 0u32;
                for &lit in cl {
                    cl_lits.push(lit);
                    let v = (lit >> 1) as usize;
                    if (lit & 1) == 0 {
                        let p = pos_cur[v] as usize;
                        pos_data[p] = cid as u32;
                        pos_cur[v] += 1;
                    } else {
                        let p = neg_cur[v] as usize;
                        neg_data[p] = cid as u32;
                        neg_cur[v] += 1;
                    }
                    if val[v] == (((lit & 1) ^ 1) as i8) {
                        sc += 1;
                        sx ^= v as u32;
                    }
                }
                cl_off.push(cl_lits.len() as u32);
                sat_cnt[cid] = sc;
                sat_xor[cid] = sx;
                if sc == 0 {
                    unsat_pos[cid] = unsat_list.len() as i32;
                    unsat_list.push(cid as u32);
                } else if sc == 1 {
                    break_cnt[sx as usize] = break_cnt[sx as usize].saturating_add(1);
                }
            }
            let best_unsat = unsat_list.len();
            Self {
                val,
                best_val,
                best_unsat,
                flips: 0,
                rng,
                w_tab,
                cl_off,
                cl_lits,
                pos_off,
                pos_data,
                neg_off,
                neg_data,
                sat_cnt,
                sat_xor,
                break_cnt,
                unsat_list,
                unsat_pos,
            }
        }

        #[inline]
        fn next_u32(&mut self) -> u32 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            self.rng
        }

        #[inline]
        fn next_f32(&mut self) -> f32 {
            const INV_2P24: f32 = 1.0 / 16777216.0;
            ((self.next_u32() >> 8) as f32) * INV_2P24
        }

        fn flip_var(&mut self, x: usize) {
            self.flips += 1;
            let new_v = self.val[x] ^ 1;
            self.val[x] = new_v;
            let xi = x as u32;
            let p0 = self.pos_off[x] as usize;
            let p1 = self.pos_off[x + 1] as usize;
            let n0 = self.neg_off[x] as usize;
            let n1 = self.neg_off[x + 1] as usize;
            let (mk_s, mk_e, br_s, br_e) = if new_v == 1 { (p0, p1, n0, n1) } else { (n0, n1, p0, p1) };
            let (mk_buf, br_buf) = if new_v == 1 {
                (&self.pos_data, &self.neg_data)
            } else {
                (&self.neg_data, &self.pos_data)
            };

            for &cid_u in &mk_buf[mk_s..mk_e] {
                let c = cid_u as usize;
                let sc = self.sat_cnt[c];
                if sc == 0 {
                    let pos = self.unsat_pos[c] as usize;
                    if let Some(last) = self.unsat_list.pop() {
                        if pos < self.unsat_list.len() {
                            self.unsat_list[pos] = last;
                            self.unsat_pos[last as usize] = pos as i32;
                        }
                    }
                    self.unsat_pos[c] = -1;
                    self.break_cnt[x] = self.break_cnt[x].saturating_add(1);
                } else if sc == 1 {
                    let sole = self.sat_xor[c] as usize;
                    self.break_cnt[sole] = self.break_cnt[sole].saturating_sub(1);
                }
                self.sat_cnt[c] = sc + 1;
                self.sat_xor[c] ^= xi;
            }
            for &cid_u in &br_buf[br_s..br_e] {
                let c = cid_u as usize;
                let sc = self.sat_cnt[c] - 1;
                let sx = self.sat_xor[c] ^ xi;
                self.sat_cnt[c] = sc;
                self.sat_xor[c] = sx;
                if sc == 0 {
                    self.break_cnt[x] = self.break_cnt[x].saturating_sub(1);
                    self.unsat_pos[c] = self.unsat_list.len() as i32;
                    self.unsat_list.push(c as u32);
                } else if sc == 1 {
                    let sole = sx as usize;
                    self.break_cnt[sole] = self.break_cnt[sole].saturating_add(1);
                }
            }
        }

        fn step_flips(&mut self, budget: usize) -> &'static str {
            if self.unsat_list.is_empty() {
                return "SAT";
            }
            let mut ws = [0.0f32; 16];
            for _ in 0..budget {
                let nu = self.unsat_list.len();
                if nu == 0 {
                    self.best_unsat = 0;
                    self.best_val.copy_from_slice(&self.val);
                    return "SAT";
                }
                let r_idx = (((self.next_u32() as u64) * (nu as u64)) >> 32) as usize;
                let r_unit = self.next_f32();
                let c = self.unsat_list[r_idx] as usize;
                let s = self.cl_off[c] as usize;
                let e = self.cl_off[c + 1] as usize;
                let cl = &self.cl_lits[s..e];
                if cl.is_empty() {
                    return "ERR";
                }
                let mut pick_v = (cl[0] >> 1) as usize;
                if cl.len() == 3 {
                    let v0 = (cl[0] >> 1) as usize;
                    let v1 = (cl[1] >> 1) as usize;
                    let v2 = (cl[2] >> 1) as usize;
                    let w0 = self.w_tab[(self.break_cnt[v0] as usize).min(63)];
                    let w1 = self.w_tab[(self.break_cnt[v1] as usize).min(63)];
                    let w2 = self.w_tab[(self.break_cnt[v2] as usize).min(63)];
                    let r = r_unit * (w0 + w1 + w2);
                    pick_v = if r <= w0 {
                        v0
                    } else if r <= w0 + w1 {
                        v1
                    } else {
                        v2
                    };
                } else if cl.len() > 1 {
                    let mut sum_w = 0.0f32;
                    if cl.len() <= 16 {
                        for (k, &lit) in cl.iter().enumerate() {
                            let b = (self.break_cnt[(lit >> 1) as usize] as usize).min(63);
                            let w = self.w_tab[b];
                            ws[k] = w;
                            sum_w += w;
                        }
                        let mut r = r_unit * sum_w;
                        for (k, &lit) in cl.iter().enumerate() {
                            r -= ws[k];
                            if r <= 0.0 || k + 1 == cl.len() {
                                pick_v = (lit >> 1) as usize;
                                break;
                            }
                        }
                    } else {
                        for &lit in cl {
                            let b = (self.break_cnt[(lit >> 1) as usize] as usize).min(63);
                            sum_w += self.w_tab[b];
                        }
                        let mut r = r_unit * sum_w;
                        for (k, &lit) in cl.iter().enumerate() {
                            let b = (self.break_cnt[(lit >> 1) as usize] as usize).min(63);
                            r -= self.w_tab[b];
                            if r <= 0.0 || k + 1 == cl.len() {
                                pick_v = (lit >> 1) as usize;
                                break;
                            }
                        }
                    }
                }
                self.flip_var(pick_v);
                let nu_after = self.unsat_list.len();
                if nu_after == 0 {
                    self.best_unsat = 0;
                    self.best_val.copy_from_slice(&self.val);
                    return "SAT";
                }
                if nu_after < self.best_unsat && (self.best_unsat <= 32 || nu_after + 4 <= self.best_unsat) {
                    self.best_unsat = nu_after;
                    self.best_val.copy_from_slice(&self.val);
                }
            }
            if self.unsat_list.is_empty() { "SAT" } else { "RUNNING" }
        }
    }

    // -----------------------------------------------------------------------
    // 6. Cooperative Scheduler & Public Rust / Packet APIs
    // -----------------------------------------------------------------------

    /// In-memory DRAT/RUP proof verifier: confirms every derived clause is RUP (Reverse Unit Propagation)
    /// entailed by the active clause database, ending in the empty clause.
    pub fn verify_drat_rup(orig_clauses: &[Vec<i32>], steps: &[(bool, Vec<i32>)]) -> bool {
        let mut max_v = 0usize;
        for cl in orig_clauses {
            for &l in cl {
                max_v = max_v.max(l.unsigned_abs() as usize);
            }
        }
        for (_, cl) in steps {
            for &l in cl {
                max_v = max_v.max(l.unsigned_abs() as usize);
            }
        }
        let mut db: Vec<Option<Vec<i32>>> = orig_clauses.iter().map(|c| Some(c.clone())).collect();
        let mut assign = vec![0i8; max_v + 1]; // 0 = unset, 1 = true, -1 = false
        let mut trail = Vec::with_capacity(max_v + 1);
        let mut proved_empty = false;
        for (is_add, cl) in steps {
            if !*is_add {
                if let Some(slot) = db.iter_mut().find(|entry| entry.as_deref() == Some(cl.as_slice())) {
                    *slot = None;
                }
                continue;
            }
            // Check RUP: assume negation of all literals in `cl`, verify BCP derives a conflict
            for &v in &trail { assign[v] = 0; }
            trail.clear();
            let mut conflict = false;
            for &l in cl {
                let v = l.unsigned_abs() as usize;
                let want_neg = if l > 0 { -1i8 } else { 1i8 };
                if assign[v] == 0 {
                    assign[v] = want_neg;
                    trail.push(v);
                } else if assign[v] != want_neg {
                    conflict = true;
                    break;
                }
            }
            if !conflict {
                let mut changed = true;
                while changed && !conflict {
                    changed = false;
                    for entry in &db {
                        let Some(c) = entry else { continue; };
                        let mut sat = false;
                        let mut unass_cnt = 0usize;
                        let mut unit_lit = 0i32;
                        for &l in c {
                            let v = l.unsigned_abs() as usize;
                            let a = assign[v];
                            if a == 0 {
                                unass_cnt += 1;
                                unit_lit = l;
                                if unass_cnt > 1 { break; }
                            } else if (l > 0 && a == 1) || (l < 0 && a == -1) {
                                sat = true;
                                break;
                            }
                        }
                        if sat { continue; }
                        if unass_cnt == 0 {
                            conflict = true;
                            break;
                        }
                        if unass_cnt == 1 {
                            let uv = unit_lit.unsigned_abs() as usize;
                            assign[uv] = if unit_lit > 0 { 1 } else { -1 };
                            trail.push(uv);
                            changed = true;
                        }
                    }
                }
            }
            if !conflict {
                return false;
            }
            if cl.is_empty() {
                proved_empty = true;
                break;
            }
            db.push(Some(cl.clone()));
        }
        proved_empty
    }

    pub fn solve_clauses(
        n_vars: usize,
        clauses: &[Vec<i32>],
        strategy: &str,
        preproc: bool,
        max_conflicts: usize,
    ) -> SatOutcome {
        solve_clauses_with_priors(n_vars, clauses, strategy, preproc, max_conflicts, None)
    }

    pub fn solve_clauses_with_priors(
        n_vars: usize,
        clauses: &[Vec<i32>],
        strategy: &str,
        preproc: bool,
        max_conflicts: usize,
        priors: Option<&SatSolverPriors>,
    ) -> SatOutcome {
        let t0 = Instant::now();
        let n_cl = clauses.len();
        if n_cl == 0 {
            return SatOutcome {
                ok: true,
                verdict: "SAT".into(),
                num_vars: n_vars,
                num_clauses: 0,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: 0,
                sccs_merged: 0,
                bve_eliminated: 0,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified: 0,
                mem_bytes: n_vars,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: vec![0i8; n_vars],
            };
        }

        let pre = preprocess_d2c(n_vars, clauses, preproc);
        if pre.unsat_early {
            return SatOutcome {
                ok: false,
                verdict: "UNSAT".into(),
                num_vars: n_vars,
                num_clauses: n_cl,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: pre.peeled,
                sccs_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified: 0,
                mem_bytes: n_vars * 12,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: Vec::new(),
            };
        }

        if pre.clauses.is_empty() {
            let model = reconstruct_model(n_vars, &pre.assign, &pre.active_var, None, &pre.undo_stack);
            let verified = verify_clauses_model(clauses, &model);
            return SatOutcome {
                ok: verified == n_cl,
                verdict: "SAT".into(),
                num_vars: n_vars,
                num_clauses: n_cl,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: pre.peeled,
                sccs_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                conflicts: 0,
                propagations: 0,
                flips: 0,
                verified,
                mem_bytes: n_vars * 12,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model,
            };
        }

        let bin_count = pre.clauses.iter().filter(|c| c.len() == 2).count();
        let binary_dense_small =
            strategy == "auto" && pre.reduced_vars < 100 && bin_count * 2 >= pre.reduced_clauses;
        let mut cdcl = if strategy == "probsat" || (strategy == "auto" && !binary_dense_small) {
            None
        } else {
            let mut c = CdclSolver::new(n_vars, &pre.clauses, &pre.active_var);
            if !pre.xor_rows.is_empty() {
                c.set_xor_rows(pre.xor_rows.clone());
            }
            if let Some(pr) = priors {
                c.apply_ai_priors(pr);
            }
            Some(c)
        };

        if let Some(ref mut c) = cdcl {
            if c.unsat {
                return SatOutcome {
                    ok: false,
                    verdict: "UNSAT".into(),
                    num_vars: n_vars,
                    num_clauses: n_cl,
                    reduced_vars: pre.reduced_vars,
                    reduced_clauses: pre.reduced_clauses,
                    peeled: pre.peeled,
                    sccs_merged: pre.sccs_merged,
                    bve_eliminated: pre.bve_eliminated,
                    conflicts: c.conflicts,
                    propagations: c.propagations,
                    flips: 0,
                    verified: 0,
                    mem_bytes: c.mem_bytes(),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    model: Vec::new(),
                };
            }
            if c.sat {
                let model = reconstruct_model(n_vars, &pre.assign, &pre.active_var, Some(&c.val), &pre.undo_stack);
                let verified = verify_clauses_model(clauses, &model);
                return SatOutcome {
                    ok: verified == n_cl,
                    verdict: "SAT".into(),
                    num_vars: n_vars,
                    num_clauses: n_cl,
                    reduced_vars: pre.reduced_vars,
                    reduced_clauses: pre.reduced_clauses,
                    peeled: pre.peeled,
                    sccs_merged: pre.sccs_merged,
                    bve_eliminated: pre.bve_eliminated,
                    conflicts: c.conflicts,
                    propagations: c.propagations,
                    flips: 0,
                    verified,
                    mem_bytes: c.mem_bytes(),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    model,
                };
            }
            if binary_dense_small {
                let cr = c.step_conflicts(256, max_conflicts);
                if cr == "UNSAT" {
                    return SatOutcome {
                        ok: false,
                        verdict: "UNSAT".into(),
                        num_vars: n_vars,
                        num_clauses: n_cl,
                        reduced_vars: pre.reduced_vars,
                        reduced_clauses: pre.reduced_clauses,
                        peeled: pre.peeled,
                        sccs_merged: pre.sccs_merged,
                        bve_eliminated: pre.bve_eliminated,
                        conflicts: c.conflicts,
                        propagations: c.propagations,
                        flips: 0,
                        verified: 0,
                        mem_bytes: c.mem_bytes(),
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        model: Vec::new(),
                    };
                }
                if cr == "SAT" {
                    let model =
                        reconstruct_model(n_vars, &pre.assign, &pre.active_var, Some(&c.val), &pre.undo_stack);
                    let verified = verify_clauses_model(clauses, &model);
                    return SatOutcome {
                        ok: verified == n_cl,
                        verdict: "SAT".into(),
                        num_vars: n_vars,
                        num_clauses: n_cl,
                        reduced_vars: pre.reduced_vars,
                        reduced_clauses: pre.reduced_clauses,
                        peeled: pre.peeled,
                        sccs_merged: pre.sccs_merged,
                        bve_eliminated: pre.bve_eliminated,
                        conflicts: c.conflicts,
                        propagations: c.propagations,
                        flips: 0,
                        verified,
                        mem_bytes: c.mem_bytes(),
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        model,
                    };
                }
                if cr == "UNKNOWN" {
                    return SatOutcome {
                        ok: false,
                        verdict: "UNKNOWN".into(),
                        num_vars: n_vars,
                        num_clauses: n_cl,
                        reduced_vars: pre.reduced_vars,
                        reduced_clauses: pre.reduced_clauses,
                        peeled: pre.peeled,
                        sccs_merged: pre.sccs_merged,
                        bve_eliminated: pre.bve_eliminated,
                        conflicts: c.conflicts,
                        propagations: c.propagations,
                        flips: 0,
                        verified: 0,
                        mem_bytes: c.mem_bytes(),
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        model: Vec::new(),
                    };
                }
            }
        }

        let mut prob = if strategy == "cdcl" {
            None
        } else {
            let init_ph = priors.and_then(|pr| {
                if pr.target_phase.is_empty() { None } else { Some(pr.target_phase.as_slice()) }
            });
            Some(ProbSatSolver::new_with_phase(n_vars, &pre.clauses, init_ph))
        };

        if let Some(ref p) = prob {
            if p.unsat_list.is_empty() {
                let model = reconstruct_model(n_vars, &pre.assign, &pre.active_var, Some(&p.best_val), &pre.undo_stack);
                let verified = verify_clauses_model(clauses, &model);
                return SatOutcome {
                    ok: verified == n_cl,
                    verdict: "SAT".into(),
                    num_vars: n_vars,
                    num_clauses: n_cl,
                    reduced_vars: pre.reduced_vars,
                    reduced_clauses: pre.reduced_clauses,
                    peeled: pre.peeled,
                    sccs_merged: pre.sccs_merged,
                    bve_eliminated: pre.bve_eliminated,
                    conflicts: 0,
                    propagations: 0,
                    flips: p.flips,
                    verified,
                    mem_bytes: pre.reduced_clauses * 20,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    model,
                };
            }
        }

        let verdict: &str;
        let mut winner_val: Option<Vec<i8>> = None;
        let mut iter_round = 0usize;
        let max_prob_only_flips = (n_vars.max(100)) * 2000;

        let base_flip_budget = if pre.reduced_vars >= 400 {
            56_000
        } else if pre.reduced_vars >= 100 {
            8_192
        } else {
            2_048
        };
        let mut prev_best_unsat = prob.as_ref().map(|p| p.best_unsat).unwrap_or(usize::MAX);
        let mut stagnant_rounds = 0usize;
        loop {
            iter_round += 1;
            let small_or_deep_stagnant = pre.reduced_vars < 400 || stagnant_rounds >= 16;
            if let Some(ref mut p) = prob {
                let skip_prob = cdcl.is_some() && small_or_deep_stagnant && stagnant_rounds >= 3 && (iter_round & 1) == 0;
                if !skip_prob {
                    let flip_budget = if cdcl.is_some() && small_or_deep_stagnant && stagnant_rounds > 0 {
                        (base_flip_budget >> stagnant_rounds.min(3)).max(512)
                    } else {
                        base_flip_budget
                    };
                    let pr = p.step_flips(flip_budget);
                    if pr == "SAT" {
                        verdict = "SAT";
                        winner_val = Some(p.best_val.clone());
                        break;
                    }
                    if p.best_unsat < prev_best_unsat {
                        prev_best_unsat = p.best_unsat;
                        stagnant_rounds = 0;
                    } else {
                        stagnant_rounds = stagnant_rounds.saturating_add(1);
                    }
                }
                if let Some(ref mut c) = cdcl {
                    if iter_round <= 4 || (iter_round & 3) == 0 {
                        c.set_target_phase(&p.best_val);
                    }
                } else if strategy == "probsat" && p.flips >= max_prob_only_flips {
                    verdict = "UNKNOWN";
                    break;
                }
            }
            if strategy != "probsat" && cdcl.is_none() {
                let mut c_new = CdclSolver::new(n_vars, &pre.clauses, &pre.active_var);
                if !pre.xor_rows.is_empty() {
                    c_new.set_xor_rows(pre.xor_rows.clone());
                }
                if let Some(pr) = priors {
                    c_new.apply_ai_priors(pr);
                }
                if c_new.unsat {
                    verdict = "UNSAT";
                    cdcl = Some(c_new);
                    break;
                }
                if c_new.sat {
                    verdict = "SAT";
                    winner_val = Some(c_new.val.clone());
                    cdcl = Some(c_new);
                    break;
                }
                if let Some(ref p) = prob {
                    c_new.set_target_phase(&p.best_val);
                }
                cdcl = Some(c_new);
            }
            if let Some(ref mut c) = cdcl {
                let base_cdcl = if iter_round <= 4 { 48 } else if iter_round <= 12 { 128 } else { 400 };
                let cdcl_budget = if small_or_deep_stagnant {
                    (base_cdcl << stagnant_rounds.min(3)).min(1_600)
                } else {
                    base_cdcl
                };
                let cr = c.step_conflicts(cdcl_budget, max_conflicts);
                if cr == "UNSAT" {
                    verdict = "UNSAT";
                    break;
                }
                if cr == "SAT" {
                    verdict = "SAT";
                    winner_val = Some(c.val.clone());
                    break;
                }
                if cr == "UNKNOWN" {
                    verdict = "UNKNOWN";
                    break;
                }
            }
            if iter_round > 20_000 {
                verdict = "UNKNOWN";
                break;
            }
        }

        let conflicts = cdcl.as_ref().map(|c| c.conflicts).unwrap_or(0);
        let propagations = cdcl.as_ref().map(|c| c.propagations).unwrap_or(0);
        let mem_bytes = cdcl.as_ref().map(|c| c.mem_bytes()).unwrap_or(pre.reduced_clauses * 20);
        let flips = prob.as_ref().map(|p| p.flips).unwrap_or(0);

        if verdict == "SAT" {
            let model = reconstruct_model(
                n_vars,
                &pre.assign,
                &pre.active_var,
                winner_val.as_deref(),
                &pre.undo_stack,
            );
            let verified = verify_clauses_model(clauses, &model);
            SatOutcome {
                ok: verified == n_cl,
                verdict: "SAT".into(),
                num_vars: n_vars,
                num_clauses: n_cl,
                reduced_vars: pre.reduced_vars,
                reduced_clauses: pre.reduced_clauses,
                peeled: pre.peeled,
                sccs_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                conflicts,
                propagations,
                flips,
                verified,
                mem_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model,
            }
        } else {
            SatOutcome {
                ok: false,
                verdict: verdict.into(),
                num_vars: n_vars,
                num_clauses: n_cl,
                reduced_vars: pre.reduced_vars,
                reduced_clauses: pre.reduced_clauses,
                peeled: pre.peeled,
                sccs_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                conflicts,
                propagations,
                flips,
                verified: 0,
                mem_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: Vec::new(),
            }
        }
    }

    pub fn solve_text(input: &str, strategy: &str, preproc: bool) -> SatOutcome {
        solve_text_with_priors(input, strategy, preproc, None)
    }

    pub fn solve_text_with_priors(
        input: &str,
        strategy: &str,
        preproc: bool,
        priors: Option<&SatSolverPriors>,
    ) -> SatOutcome {
        let trimmed = input.trim();
        let src = if let Some(rest) = trimmed.strip_prefix("preset=") {
            generate_preset(rest)
        } else if trimmed.starts_with("solve(") && trimmed.ends_with(')') {
            let inner = &trimmed[6..trimmed.len() - 1].trim();
            if let Some(p) = inner.strip_prefix("preset=") {
                generate_preset(p)
            } else {
                (*inner).to_string()
            }
        } else {
            trimmed.to_string()
        };
        let parsed = parse_formula(&src);
        let strat_l = strategy.trim().to_ascii_lowercase();
        if strat_l == "color3" || strat_l == "chromasat" {
            let co = super::color3_rt::solve_3sat_clauses_via_color3(parsed.num_vars, &parsed.clauses, preproc, true);
            return SatOutcome {
                ok: co.ok,
                verdict: co.verdict,
                num_vars: co.orig_vars,
                num_clauses: co.orig_clauses,
                reduced_vars: co.reduced_vars,
                reduced_clauses: co.reduced_clauses,
                peeled: co.peeled,
                sccs_merged: co.scc_merged,
                bve_eliminated: co.bve_eliminated,
                conflicts: co.conflicts,
                propagations: co.decisions,
                flips: co.flips,
                verified: co.verified_clauses,
                mem_bytes: co.graph_n * 16 + co.graph_m * 8,
                elapsed_ms: co.elapsed_ms,
                model: co.model,
            };
        }
        solve_clauses_with_priors(parsed.num_vars, &parsed.clauses, strategy, preproc, 0, priors)
    }

    /// Encode exact graph k-coloring as SAT (or delegate k==3 to Chromatix-OMEGA).
    pub fn sat_k_color_graph(n: usize, edges: &[(usize, usize)], k: usize) -> Option<Vec<usize>> {
        if n == 0 {
            return Some(Vec::new());
        }
        if k == 0 {
            return None;
        }
        if k == 3 {
            let out = super::color3_rt::solve_3color_edges(n, edges);
            return if out.ok && out.verdict == "COLORABLE" {
                Some(out.colors.into_iter().map(|c| c as usize).collect())
            } else {
                None
            };
        }
        let n_vars = n * k;
        let var_of = |v: usize, c: usize| -> i32 { (v * k + c + 1) as i32 };
        let mut clauses: Vec<Vec<i32>> = Vec::with_capacity(n + edges.len() * k + 1);
        clauses.push(vec![var_of(0, 0)]);
        for v in 0..n {
            let mut at_least = Vec::with_capacity(k);
            for c in 0..k {
                at_least.push(var_of(v, c));
            }
            clauses.push(at_least);
        }
        for &(u, v) in edges {
            if u < n && u == v {
                return None;
            }
            if u >= n || v >= n {
                continue;
            }
            for c in 0..k {
                clauses.push(vec![-var_of(u, c), -var_of(v, c)]);
            }
        }
        let out = solve_clauses(n_vars, &clauses, "cdcl", true, 50_000);
        if out.verdict != "SAT" || out.verified != out.num_clauses {
            return None;
        }
        let mut colors = vec![0usize; n];
        for v in 0..n {
            for c in 0..k {
                if out.model[v * k + c] == 1 {
                    colors[v] = c;
                    break;
                }
            }
        }
        Some(colors)
    }

    fn format_packet(res: &SatOutcome) -> String {
        let mut kv: BTreeMap<&str, String> = BTreeMap::new();
        kv.insert("ok", (res.verdict == "SAT" && res.ok).to_string());
        kv.insert("verdict", res.verdict.clone());
        kv.insert("vars", res.num_vars.to_string());
        kv.insert("clauses", res.num_clauses.to_string());
        kv.insert("reduced_vars", res.reduced_vars.to_string());
        kv.insert("reduced_clauses", res.reduced_clauses.to_string());
        kv.insert("peeled", res.peeled.to_string());
        kv.insert("scc", res.sccs_merged.to_string());
        kv.insert("bve", res.bve_eliminated.to_string());
        kv.insert("conflicts", res.conflicts.to_string());
        kv.insert("props", res.propagations.to_string());
        kv.insert("flips", res.flips.to_string());
        kv.insert("verified", res.verified.to_string());
        kv.insert("mem_b", res.mem_bytes.to_string());
        kv.insert("ms", format!("{:.3}", res.elapsed_ms));

        if !res.model.is_empty() {
            let mcap = res.model.len().min(64);
            let mstr: Vec<String> = res.model[..mcap].iter().map(|b| b.to_string()).collect();
            kv.insert("model", mstr.join(","));
        }
        let parts: Vec<String> = kv.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
        let payload = parts.join("; ");
        let mut fnv: u64 = 0xcbf29ce484222325;
        for &b in payload.as_bytes() {
            fnv ^= b as u64;
            fnv = fnv.wrapping_mul(0x100000001b3);
        }
        format!("HSAT1{{{payload}; hash={fnv:016x}}}")
    }

    pub fn sc_sat_solve(spec: &str) -> String {
        let out = solve_text(spec, "auto", true);
        format_packet(&out)
    }

    pub fn sc_sat_solve_opt(cnf: &str, opts: &str) -> String {
        let mut strategy = "auto";
        let mut preproc = true;
        for seg in opts.split([';', ',']) {
            if let Some((k, v)) = seg.trim().split_once('=') {
                match k.trim() {
                    "strategy" | "strat" => strategy = v.trim(),
                    "preproc" | "d2c" => preproc = v.trim() != "0" && v.trim() != "false",
                    _ => {}
                }
            }
        }
        let out = solve_text(cnf, strategy, preproc);
        format_packet(&out)
    }

    pub fn sc_sat_verify(cnf: &str, model_csv: &str) -> i64 {
        let trimmed = cnf.trim();
        let src = if let Some(rest) = trimmed.strip_prefix("preset=") {
            generate_preset(rest)
        } else {
            trimmed.to_string()
        };
        let parsed = parse_formula(&src);
        let model: Vec<i8> = model_csv
            .split([',', ' ', '\t'])
            .filter(|t| !t.trim().is_empty())
            .map(|t| match t.trim().parse::<i32>().unwrap_or(0) {
                x if x > 0 => 1,
                _ => 0,
            })
            .collect();
        if model.len() < parsed.num_vars {
            return -1;
        }
        verify_clauses_model(&parsed.clauses, &model) as i64
    }

    pub fn sc_sat_get(pkt: &str, key: &str) -> String {
        let s = pkt.trim();
        let body = if let Some(rest) = s.strip_prefix("HSAT1{") {
            rest.strip_suffix('}').unwrap_or(rest)
        } else if let Some(rest) = s.strip_prefix("CSAT1{") {
            rest.strip_suffix('}').unwrap_or(rest)
        } else {
            return String::new();
        };
        let target = key.trim();
        for pair in body.split(';') {
            if let Some((k, v)) = pair.trim().split_once('=') {
                if k.trim() == target {
                    return v.trim().to_string();
                }
            }
        }
        String::new()
    }
}

pub fn sc_sat_solve(spec: &str) -> String {
    hypersat_rt::sc_sat_solve(spec)
}

pub fn sc_sat_solve_opt(cnf: &str, opts: &str) -> String {
    hypersat_rt::sc_sat_solve_opt(cnf, opts)
}

pub fn sc_sat_verify(cnf: &str, model_csv: &str) -> i64 {
    hypersat_rt::sc_sat_verify(cnf, model_csv)
}

pub fn sc_sat_get(pkt: &str, key: &str) -> String {
    hypersat_rt::sc_sat_get(pkt, key)
}
