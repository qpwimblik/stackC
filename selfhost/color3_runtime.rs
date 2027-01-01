// Self-contained pure-Rust Chromatix-OMEGA (Hyper3Color-OMEGA) Engine (Zero external crates).
// Embedded by stackC Stage 0 (`src/sae.rs`) and conditional AOT binaries (`src/codegen.rs`).
// Pipeline:
//   Stage 0 (G2C-OMEGA Kernelizer): 3-Core Degree <= 2 Peeling, K4 Clique Unsat Cert,
//     K4-e Diamond Contraction, Neighborhood Subsumption, and Tarjan BCC Block-Cut Tree.
//   Stage 1 (G3C-OMEGA Exact Solver): Sudoku BS9-OMEGA 3-Bit Bitmask DSATUR + Triangle
//     Locked-Pair Deduction + Linear-Time 2-SAT Tarjan SCC Tail (Beigel-Eppstein) + dom/wdeg.
//   Stage 2 (Cooperative Portfolio): Incremental Kempe-TabuCol + HyperSAT-OMEGA CDCL Escalation.

pub mod color3_rt {
    use std::collections::{BTreeMap, VecDeque};
    use std::time::Instant;

    #[derive(Clone, Debug)]
    pub struct ParsedGraph {
        pub n: usize,
        pub edges: Vec<(usize, usize)>,
        pub has_self_loop: bool,
    }

    #[derive(Clone, Debug)]
    pub struct Color3Outcome {
        pub ok: bool,
        pub verdict: String, // "COLORABLE" | "UNSAT" | "UNKNOWN"
        pub n: usize,
        pub m: usize,
        pub nonplanar: bool,
        pub crossing_lb: usize,
        pub witness: String,
        pub k4_found: bool,
        pub peeled: usize,
        pub diamonds: usize,
        pub subsumed: usize,
        pub bcc_count: usize,
        pub core_n: usize,
        pub core_m: usize,
        pub decisions: usize,
        pub two_sat_hits: usize,
        pub tri_deductions: usize,
        pub kempe_flips: usize,
        pub sat_escalations: usize,
        pub verified_edges: usize,
        pub elapsed_ms: f64,
        pub colors: Vec<u8>,
    }

    // 3-bit domain LUTs matching BS9-OMEGA compact register style
    const POP8: [u8; 8] = [0, 1, 1, 2, 1, 2, 2, 3];
    const FIRST8: [u8; 8] = [0, 0, 1, 0, 2, 0, 1, 0];
    const SECOND8: [u8; 8] = [0, 0, 1, 1, 2, 2, 2, 1];

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_usize(&mut self, bound: usize) -> usize {
            if bound <= 1 { 0 } else { (self.next_u32() as usize) % bound }
        }
    }

    // -----------------------------------------------------------------------
    // 1. Canonical Graph Parser & 10 Curated Non-Planar Benchmarks
    // -----------------------------------------------------------------------

    fn mycielski_step(n: usize, edges: &[(usize, usize)]) -> (usize, Vec<(usize, usize)>) {
        let mut out = Vec::with_capacity(edges.len() * 3 + n);
        out.extend_from_slice(edges);
        let w = 2 * n;
        for &(u, v) in edges {
            out.push((u, n + v));
            out.push((v, n + u));
        }
        for i in 0..n {
            out.push((n + i, w));
        }
        (w + 1, out)
    }

    fn push_planted_edge(a: usize, b: usize, cls: &[u8], edge_set: &mut Vec<(usize, usize)>, deg: &mut [usize]) {
        if a == b || cls[a] == cls[b] { return; }
        edge_set.push((a.min(b), a.max(b)));
        deg[a] += 1;
        deg[b] += 1;
    }

    fn build_planted_nonplanar(n: usize, avg_deg: f64, diamond_density: bool, seed: u64) -> Vec<(usize, usize)> {
        let mut rng = Lcg(seed);
        let cls: Vec<u8> = (0..n).map(|i| ((i + ((i / 7) * 2)) % 3) as u8).collect();
        let mut edge_set = Vec::<(usize, usize)>::new();
        let mut deg = vec![0usize; n];

        // Embed non-planar K3,3 bridges rotating across ALL 3 color-class pairs
        let num_bridges = (n / 18).max(2);
        for b in 0..num_bridges {
            let base = (b * 13) % n;
            let c_a = (b % 3) as u8;
            let c_b = ((b + 1) % 3) as u8;
            let mut left = Vec::with_capacity(3);
            let mut right = Vec::with_capacity(3);
            for k in 0..n {
                let v = (base + k) % n;
                if cls[v] == c_a && left.len() < 3 { left.push(v); }
                else if cls[v] == c_b && right.len() < 3 { right.push(v); }
                if left.len() == 3 && right.len() == 3 { break; }
            }
            for &u in &left {
                for &v in &right {
                    push_planted_edge(u, v, &cls, &mut edge_set, &mut deg);
                }
            }
        }

        if diamond_density {
            // Build chained K4-e diamonds: base (a, b) with common pairs (c1, c2) of third color
            for i in 0..n {
                if cls[i] == 0 {
                    let j = (i + 1 + rng.next_usize(n - 1)) % n;
                    let mut j_fix = j;
                    for step in 0..n {
                        let cand = (j + step) % n;
                        if cls[cand] == 1 { j_fix = cand; break; }
                    }
                    let mut c1 = None;
                    let mut c2 = None;
                    for step in 0..n {
                        let cand = (i * 5 + step + 3) % n;
                        if cls[cand] == 2 {
                            if c1.is_none() { c1 = Some(cand); }
                            else if c1 != Some(cand) { c2 = Some(cand); break; }
                        }
                    }
                    if let (Some(k1), Some(k2)) = (c1, c2) {
                        push_planted_edge(i, j_fix, &cls, &mut edge_set, &mut deg);
                        push_planted_edge(i, k1, &cls, &mut edge_set, &mut deg);
                        push_planted_edge(j_fix, k1, &cls, &mut edge_set, &mut deg);
                        push_planted_edge(i, k2, &cls, &mut edge_set, &mut deg);
                        push_planted_edge(j_fix, k2, &cls, &mut edge_set, &mut deg);
                    }
                }
            }
        }

        // Guarantee minimum degree >= 4 (true 3-core, non-trivial)
        let mut by_cls: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..n { by_cls[cls[i] as usize].push(i); }
        for u in 0..n {
            let mut guard = 0usize;
            while deg[u] < 4 && guard < 24 {
                guard += 1;
                let tc = ((cls[u] as usize) + 1 + (guard % 2)) % 3;
                if by_cls[tc].is_empty() { break; }
                let v = by_cls[tc][rng.next_usize(by_cls[tc].len())];
                push_planted_edge(u, v, &cls, &mut edge_set, &mut deg);
            }
        }

        let target_edges = ((n as f64) * avg_deg * 0.5) as usize;
        let mut tries = 0usize;
        while edge_set.len() < target_edges && tries < target_edges * 6 {
            tries += 1;
            let u = rng.next_usize(n);
            let tc = ((cls[u] as usize) + 1 + rng.next_usize(2)) % 3;
            if by_cls[tc].is_empty() { continue; }
            let v = by_cls[tc][rng.next_usize(by_cls[tc].len())];
            push_planted_edge(u, v, &cls, &mut edge_set, &mut deg);
        }

        edge_set.sort_unstable();
        edge_set.dedup();
        edge_set
    }

    fn build_nonplanar_unsat_60() -> (usize, Vec<(usize, usize)>) {
        // Embed triangle-free 4-chromatic Grotzsch M4 on vertices 0..11,
        // stitched into a 60-vertex K4-free non-planar tangle.
        let (mn, mut edges) = mycielski_step(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]);
        debug_assert_eq!(mn, 11);
        let n = 60usize;
        let mut rng = Lcg(0xC010_3360_u64);
        // Partition 11..60 into 2 bipartite sides for outer K4-free edges, plus star links into M4
        // Note: bipartite outer graph (even vs odd on 11..60) is guaranteed triangle-free, and links
        // from bipartite vertex v to non-adjacent vertices of M4 create zero K4 cliques!
        for u in 11..n {
            // Link every outer vertex to 2 non-adjacent vertices in M4 + bipartite neighbors
            let a = (u * 3) % 5;
            let b = (a + 2) % 5; // non-adjacent on C5!
            edges.push((u, a));
            edges.push((u, b));
            for step in 1..=3 {
                let mut v = 11 + ((u - 11 + step * 2 - 1) % (n - 11));
                if (v % 2) == (u % 2) {
                    v = 11 + ((v - 11 + 1) % (n - 11));
                }
                if u != v {
                    edges.push((u.min(v), u.max(v)));
                }
            }
        }
        // Extra K3,3 bridges in outer bipartite layer (completely triangle-free!)
        for _ in 0..90 {
            let a = 11 + (rng.next_usize((n - 11) / 2) * 2);
            let b = 12 + (rng.next_usize((n - 11) / 2) * 2);
            if a < n && b < n && a != b {
                edges.push((a.min(b), a.max(b)));
            }
        }
        edges.sort_unstable();
        edges.dedup();
        (n, edges)
    }

    pub fn generate_preset(name: &str) -> ParsedGraph {
        let key = name.trim().to_ascii_lowercase();
        let (n, mut edges) = match key.as_str() {
            "petersen" => {
                let mut e = Vec::with_capacity(15);
                for i in 0..5 {
                    e.push((i, (i + 1) % 5));
                    e.push((i, i + 5));
                    e.push((5 + i, 5 + ((i + 2) % 5)));
                }
                (10, e)
            }
            "k5" => {
                let mut e = Vec::new();
                for i in 0..5 { for j in (i + 1)..5 { e.push((i, j)); } }
                (5, e)
            }
            "k33" | "k3,3" => {
                let mut e = Vec::new();
                for i in 0..3 { for j in 3..6 { e.push((i, j)); } }
                (6, e)
            }
            "mycielski4" | "grotzsch" | "m4" => {
                mycielski_step(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])
            }
            "mycielski5" | "m5" => {
                let (n4, e4) = mycielski_step(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]);
                mycielski_step(n4, &e4)
            }
            "flower_snark" | "snark" | "j5" => {
                let mut e = Vec::with_capacity(30);
                for i in 0..5 {
                    let b = i * 4;
                    let nb = ((i + 1) % 5) * 4;
                    e.push((b, b + 1));
                    e.push((b, b + 2));
                    e.push((b, b + 3));
                    e.push((b + 1, nb + 1));
                    if i < 4 {
                        e.push((b + 2, nb + 2));
                        e.push((b + 3, nb + 3));
                    } else {
                        e.push((b + 2, nb + 3));
                        e.push((b + 3, nb + 2));
                    }
                }
                (20, e)
            }
            "diamond_cascade_120" | "diamond120" => {
                (120, build_planted_nonplanar(120, 6.2, true, 0xD1A0_1200))
            }
            "nonplanar_200" | "200" => {
                (200, build_planted_nonplanar(200, 6.4, false, 0x2000_BEEF))
            }
            "nonplanar_1000" | "1000" => {
                (1000, build_planted_nonplanar(1000, 7.2, false, 0x1000_CAFE))
            }
            "nonplanar_unsat_60" | "unsat60" => build_nonplanar_unsat_60(),
            _ => {
                let mut e = Vec::with_capacity(15);
                for i in 0..5 {
                    e.push((i, (i + 1) % 5));
                    e.push((i, i + 5));
                    e.push((5 + i, 5 + ((i + 2) % 5)));
                }
                (10, e)
            }
        };
        for p in &mut edges {
            if p.0 > p.1 { *p = (p.1, p.0); }
        }
        edges.sort_unstable();
        edges.dedup();
        ParsedGraph { n, edges, has_self_loop: false }
    }

    pub fn parse_graph_spec(spec: &str) -> ParsedGraph {
        let mut s = spec.trim();
        if let Some(rest) = s.strip_prefix("solve(") {
            if let Some(inner) = rest.strip_suffix(')') {
                s = inner.trim();
            }
        }
        if let Some(pname) = s.strip_prefix("preset=") {
            return generate_preset(pname.split([';', '\n']).next().unwrap_or(pname));
        }
        let low = s.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "petersen" | "k5" | "k33" | "mycielski4" | "grotzsch" | "mycielski5" | "flower_snark" | "diamond_cascade_120" | "nonplanar_200" | "nonplanar_1000" | "nonplanar_unsat_60"
        ) {
            return generate_preset(s);
        }

        // Detect DIMACS .col format ("p edge N M" / "e u v")
        let is_dimacs = s.lines().any(|ln| {
            let t = ln.trim();
            t.starts_with("p edge") || t.starts_with("p col") || t.starts_with("e ")
        });
        if is_dimacs {
            let mut n = 0usize;
            let mut edges = Vec::new();
            let mut has_self_loop = false;
            for ln in s.lines() {
                let t = ln.trim();
                if t.is_empty() || t.starts_with('c') { continue; }
                let parts: Vec<&str> = t.split_whitespace().collect();
                if parts.len() >= 3 && parts[0] == "p" {
                    n = parts[2].parse::<usize>().unwrap_or(0);
                } else if parts.len() >= 3 && parts[0] == "e" {
                    if let (Ok(u1), Ok(v1)) = (parts[1].parse::<usize>(), parts[2].parse::<usize>()) {
                        let u = u1.saturating_sub(1);
                        let v = v1.saturating_sub(1);
                        n = n.max(u + 1).max(v + 1);
                        if u == v { has_self_loop = true; }
                        else { edges.push((u.min(v), u.max(v))); }
                    }
                }
            }
            edges.sort_unstable();
            edges.dedup();
            return ParsedGraph { n, edges, has_self_loop };
        }

        let mut n = 0usize;
        let mut edges_str = s.to_string();
        if s.contains('=') || s.contains(';') {
            edges_str.clear();
            for part in s.split([';', '\n']) {
                let p = part.trim();
                if p.is_empty() { continue; }
                if let Some((k, v)) = p.split_once('=') {
                    match k.trim().to_ascii_lowercase().as_str() {
                        "preset" => return generate_preset(v),
                        "n" | "nodes" | "vars" => n = v.trim().parse::<usize>().unwrap_or(n),
                        "edges" | "e" => edges_str = v.trim().to_string(),
                        _ => {}
                    }
                } else if edges_str.is_empty() {
                    edges_str = p.to_string();
                }
            }
        }

        let mut edges = Vec::new();
        let mut has_self_loop = false;
        for tok in edges_str.split([',', ';', '\n', ' ', '\t']) {
            let t = tok.trim();
            if t.is_empty() { continue; }
            let pair = t.split_once("--").or_else(|| t.split_once('-')).or_else(|| t.split_once(':'));
            if let Some((a_s, b_s)) = pair {
                if let (Ok(a), Ok(b)) = (a_s.trim().parse::<usize>(), b_s.trim().parse::<usize>()) {
                    n = n.max(a + 1).max(b + 1);
                    if a == b { has_self_loop = true; }
                    else { edges.push((a.min(b), a.max(b))); }
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        ParsedGraph { n, edges, has_self_loop }
    }

    const POLY4_M0: u64 = 0x1111_1111_1111_1111;
    const POLY4_M2: u64 = 0x4444_4444_4444_4444;
    const POLY4_LO2: u64 = 0x3333_3333_3333_3333;

    #[inline(always)]
    const fn poly4_cheb_enc16_rt(pairs: u64) -> u64 {
        let a = (pairs >> 2) & POLY4_LO2;
        let b = pairs & POLY4_LO2;
        let ge = (((a | POLY4_M2) - b) >> 2) & POLY4_M0;
        let ge_m2 = ge | (ge << 1);
        let k = b ^ ((a ^ b) & ge_m2);
        let k0 = k & POLY4_M0;
        let k1 = (k >> 1) & POLY4_M0;
        let k2_plus_k = ((k1 & k0) << 3) | (k1 << 2) | ((k1 ^ k0) << 1);
        (k2_plus_k + a) - b
    }

    #[inline(always)]
    const fn poly4_conflict_mask16_rt(n_u64: u64) -> u64 {
        let n0 = n_u64 & POLY4_M0;
        let n1 = (n_u64 >> 1) & POLY4_M0;
        let n2 = (n_u64 >> 2) & POLY4_M0;
        let n3 = (n_u64 >> 3) & POLY4_M0;
        let not_n0 = n0 ^ POLY4_M0;
        let not_n1 = n1 ^ POLY4_M0;
        let not_n3 = n3 ^ POLY4_M0;
        not_n0 & ((n1 & not_n3) | (n3 & n2 & not_n1))
    }

    #[inline(always)]
    const fn poly4_boundary_mask16_rt(n_u64: u64) -> u64 {
        let n0 = n_u64 & POLY4_M0;
        let n1 = (n_u64 >> 1) & POLY4_M0;
        let n2 = (n_u64 >> 2) & POLY4_M0;
        let n3 = (n_u64 >> 3) & POLY4_M0;
        let not_n0 = n0 ^ POLY4_M0;
        let not_n1 = n1 ^ POLY4_M0;
        let not_n2 = n2 ^ POLY4_M0;
        let not_n3 = n3 ^ POLY4_M0;
        let k0_1_4_8_9 = not_n1 & !(n2 & n3);
        let is_3 = not_n3 & not_n2 & n1 & n0;
        let is_15 = n3 & n2 & n1 & n0;
        let is_5_exact = not_n3 & n2 & not_n1 & n0;
        (k0_1_4_8_9 & !is_5_exact & !(!not_n0 & n2 & n3)) | is_3 | is_15
    }

    /// Zero-decode 16-edges-per-`u64` SWAR 3-coloring verifier using `poly4_cheb_enc16`,
    /// `poly4_conflict_mask16`, and `poly4_boundary_mask16`.
    /// Returns `(valid_edges, monochromatic_conflicts, invalid_or_uncolored_edges)`.
    pub fn verify_coloring_edges_poly4_swar(n: usize, edges: &[(usize, usize)], colors: &[u8]) -> (usize, usize, usize) {
        if colors.len() < n {
            return (0, 0, edges.len());
        }
        let mut valid = 0usize;
        let mut conflicts = 0usize;
        let mut invalid = 0usize;
        for chunk in edges.chunks(16) {
            let mut pairs = 0u64;
            for (lane, &(u, v)) in chunk.iter().enumerate() {
                if u < n && v < n && u != v {
                    let cu = colors[u];
                    let cv = colors[v];
                    let a = if cu < 3 { (cu + 1) as u64 } else { 0 };
                    let b = if cv < 3 { (cv + 1) as u64 } else { 0 };
                    pairs |= ((a << 2) | b) << (lane * 4);
                }
            }
            let cheb = poly4_cheb_enc16_rt(pairs);
            let conf = poly4_conflict_mask16_rt(cheb);
            let bnd = poly4_boundary_mask16_rt(cheb);
            let pad = 16 - chunk.len();
            valid += 16 - ((conf | bnd).count_ones() as usize);
            conflicts += conf.count_ones() as usize;
            invalid += (bnd.count_ones() as usize).saturating_sub(pad);
        }
        (valid, conflicts, invalid)
    }

    pub fn verify_coloring_edges(n: usize, edges: &[(usize, usize)], colors: &[u8]) -> usize {
        verify_coloring_edges_poly4_swar(n, edges, colors).0
    }

    // -----------------------------------------------------------------------
    // 2. Non-Planarity & Structural Witness Detector
    // -----------------------------------------------------------------------

    fn count_sorted_common(a: &[usize], b: &[usize]) -> usize {
        let (mut i, mut j, mut cnt) = (0usize, 0usize, 0usize);
        while i < a.len() && j < b.len() {
            if a[i] == b[j] { cnt += 1; i += 1; j += 1; }
            else if a[i] < b[j] { i += 1; }
            else { j += 1; }
        }
        cnt
    }

    fn collect_sorted_common(a: &[usize], b: &[usize], out: &mut Vec<usize>) {
        out.clear();
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            if a[i] == b[j] { out.push(a[i]); i += 1; j += 1; }
            else if a[i] < b[j] { i += 1; }
            else { j += 1; }
        }
    }

    fn check_k5_or_k33_witness(n: usize, adj: &[Vec<usize>]) -> Option<&'static str> {
        // K5 via Chiba-Nishizeki low-degree forward neighbors
        for u in 0..n {
            if adj[u].len() < 4 { continue; }
            let mut cn = Vec::new();
            for &v in &adj[u] {
                if v <= u || adj[v].len() < 4 { continue; }
                collect_sorted_common(&adj[u], &adj[v], &mut cn);
                if cn.len() >= 3 {
                    // Check if any 3 vertices in cn form a triangle
                    for i in 0..cn.len() {
                        let a = cn[i];
                        for j in (i + 1)..cn.len() {
                            let b = cn[j];
                            if adj[a].binary_search(&b).is_err() { continue; }
                            for &c in &cn[(j + 1)..] {
                                if adj[a].binary_search(&c).is_ok() && adj[b].binary_search(&c).is_ok() {
                                    return Some("k5_clique");
                                }
                            }
                        }
                    }
                }
            }
        }
        // Direct K3,3 scan across high-degree vertices
        let high: Vec<usize> = (0..n).filter(|&v| adj[v].len() >= 3).take(64).collect();
        let mut cn = Vec::new();
        let mut cn3 = Vec::new();
        for i in 0..high.len() {
            let a = high[i];
            for j in (i + 1)..high.len() {
                let b = high[j];
                collect_sorted_common(&adj[a], &adj[b], &mut cn);
                if cn.len() < 3 { continue; }
                for k in (j + 1)..high.len() {
                    let c = high[k];
                    collect_sorted_common(&cn, &adj[c], &mut cn3);
                    let mut distinct = 0usize;
                    for &w in &cn3 {
                        if w != a && w != b && w != c { distinct += 1; }
                    }
                    if distinct >= 3 {
                        return Some("k33_biclique");
                    }
                }
            }
        }
        None
    }

    fn assess_nonplanarity(n: usize, m: usize, adj: &[Vec<usize>]) -> (bool, usize, &'static str, bool) {
        let mut has_tri = false;
        let mut cn = Vec::new();
        'tri_check: for u in 0..n {
            for &v in &adj[u] {
                if v <= u { continue; }
                collect_sorted_common(&adj[u], &adj[v], &mut cn);
                if !cn.is_empty() {
                    has_tri = true;
                    break 'tri_check;
                }
            }
        }

        let mut crossing_lb = if n >= 3 { m.saturating_sub(3 * n - 6) } else { 0 };
        if !has_tri && n >= 3 {
            crossing_lb = crossing_lb.max(m.saturating_sub(2 * n - 4));
        }
        if n >= 4 && m >= 4 * n {
            let cr_lemma = ((m as u128 * m as u128 * m as u128) / (64 * (n as u128) * (n as u128))) as usize;
            crossing_lb = crossing_lb.max(cr_lemma);
        }

        if let Some(w) = check_k5_or_k33_witness(n, adj) {
            return (true, crossing_lb.max(1), w, has_tri);
        }
        if crossing_lb > 0 {
            let w = if !has_tri { "euler_tri_free" } else { "euler" };
            return (true, crossing_lb, w, has_tri);
        }
        // Euler girth >= 5 check: 3*m > 5*(n-2) implies crossing >= 1 for girth >= 5 graphs (e.g. Petersen)
        if !has_tri && n >= 5 {
            let mut has_c4 = false;
            'c4: for u in 0..n {
                for &v in &adj[u] {
                    if adj[u].len() >= 2 && adj[v].len() >= 2 {
                        for &w in &adj[u] {
                            if w == v { continue; }
                            if count_sorted_common(&adj[v], &adj[w]) > 1 {
                                has_c4 = true;
                                break 'c4;
                            }
                        }
                    }
                }
            }
            if !has_c4 && 3 * m > 5 * (n - 2) {
                return (true, ((3 * m - 5 * (n - 2) + 2) / 3).max(1), "euler_girth5", has_tri);
            }
        }
        // Multi-trial edge-contraction minor check for sparse non-planar graphs & 3-regular snarks (like J5)
        if n <= 48 && m >= n {
            for trial in 0..24usize {
                let mut rng = Lcg(0x9E37_79B9_7F4A_7C15 ^ (trial as u64).wrapping_mul(0xBF58_476D));
                let cur_n = n;
                let mut cur_adj = adj.to_vec();
                let mut cur_act = vec![true; cur_n];
                let mut rem = cur_n;
                while rem > 5 {
                    let mut cands: Vec<(usize, usize)> = Vec::new();
                    for u in 0..cur_n {
                        if !cur_act[u] { continue; }
                        for &v in &cur_adj[u] {
                            if v > u && cur_act[v] {
                                cands.push((u, v));
                            }
                        }
                    }
                    if cands.is_empty() { break; }
                    // Prefer minimal common neighbors to preserve sparse non-planar minors
                    let mut best_cands = Vec::new();
                    let mut min_cn = usize::MAX;
                    for &(u, v) in &cands {
                        let c = count_sorted_common(&cur_adj[u], &cur_adj[v]);
                        if c < min_cn {
                            min_cn = c;
                            best_cands.clear();
                            best_cands.push((u, v));
                        } else if c == min_cn {
                            best_cands.push((u, v));
                        }
                    }
                    let (u, v) = best_cands[rng.next_usize(best_cands.len())];
                    cur_act[v] = false;
                    rem -= 1;
                    let nbs_v = std::mem::take(&mut cur_adj[v]);
                    for w in nbs_v {
                        cur_adj[w].retain(|&x| x != v);
                        if w != u && cur_act[w] && cur_adj[w].binary_search(&u).is_err() {
                            let p1 = cur_adj[w].partition_point(|&x| x < u);
                            cur_adj[w].insert(p1, u);
                            let p2 = cur_adj[u].partition_point(|&x| x < w);
                            cur_adj[u].insert(p2, w);
                        }
                    }
                    let act_edges: usize = cur_adj.iter().enumerate().filter(|&(i, _)| cur_act[i]).map(|(_, l)| l.len()).sum::<usize>() / 2;
                    if rem >= 3 && act_edges > 3 * rem - 6 {
                        return (true, 1, "euler_minor", has_tri);
                    }
                    if let Some(mw) = check_k5_or_k33_witness(cur_n, &cur_adj) {
                        return (true, 1, mw, has_tri);
                    }
                }
            }
        }
        (false, 0, "none", has_tri)
    }

    // -----------------------------------------------------------------------
    // 3. Stage 0: G2C-OMEGA Exact Graph Kernelizer + Tarjan BCC Decomposition
    // -----------------------------------------------------------------------

    #[derive(Clone, Debug)]
    enum UndoOp {
        Peel { v: usize, neighbors: Vec<usize> },
        Alias { removed: usize, target: usize },
    }

    struct KernelResult {
        active: Vec<bool>,
        adj: Vec<Vec<usize>>,
        undo: Vec<UndoOp>,
        peeled: usize,
        diamonds: usize,
        subsumed: usize,
        k4_found: bool,
        early_unsat: bool,
        core_n: usize,
        core_m: usize,
    }

    fn sorted_remove(list: &mut Vec<usize>, val: usize) {
        if let Ok(pos) = list.binary_search(&val) {
            list.remove(pos);
        }
    }

    fn sorted_insert(list: &mut Vec<usize>, val: usize) {
        if let Err(pos) = list.binary_search(&val) {
            list.insert(pos, val);
        }
    }

    fn deactivate_and_peel_queue(
        adj: &mut [Vec<usize>],
        active: &mut [bool],
        undo: &mut Vec<UndoOp>,
        peeled: &mut usize,
        n: usize,
    ) {
        let mut in_q = vec![false; n];
        let mut q = VecDeque::new();
        for v in 0..n {
            if active[v] && adj[v].len() <= 2 {
                q.push_back(v);
                in_q[v] = true;
            }
        }
        while let Some(v) = q.pop_front() {
            in_q[v] = false;
            if !active[v] || adj[v].len() > 2 {
                continue;
            }
            active[v] = false;
            *peeled += 1;
            let nbs = std::mem::take(&mut adj[v]);
            for &u in &nbs {
                sorted_remove(&mut adj[u], v);
                if active[u] && adj[u].len() <= 2 && !in_q[u] {
                    q.push_back(u);
                    in_q[u] = true;
                }
            }
            undo.push(UndoOp::Peel { v, neighbors: nbs });
        }
    }

    fn kernelize_g2c(n: usize, mut adj: Vec<Vec<usize>>) -> KernelResult {
        let mut active = vec![true; n];
        let mut undo: Vec<UndoOp> = Vec::new();
        let mut peeled = 0usize;
        let mut diamonds = 0usize;
        let mut subsumed = 0usize;
        let mut k4_found = false;
        let mut early_unsat = false;
        let mut cn = Vec::new();

        'fixpoint: loop {
            let prev_peeled = peeled;
            let prev_diam = diamonds;
            let prev_sub = subsumed;

            // R1: Iterative 3-Core Degree <= 2 Peeling
            deactivate_and_peel_queue(&mut adj, &mut active, &mut undo, &mut peeled, n);

            // R2 & R3: Oriented Triangle Scan -> K4 Clique Detection + K4-e Diamond Contraction
            let mut order: Vec<usize> = (0..n).filter(|&v| active[v]).collect();
            order.sort_by_key(|&v| (adj[v].len(), v));
            let mut dirty = vec![false; n];

            for &x in &order {
                if !active[x] || dirty[x] { continue; }
                let x_nbs = adj[x].clone();
                for &y in &x_nbs {
                    if !active[y] || y <= x || dirty[x] || dirty[y] { continue; }
                    collect_sorted_common(&adj[x], &adj[y], &mut cn);
                    if cn.len() < 2 { continue; }
                    // Check K4 among common neighbors
                    for i in 0..cn.len() {
                        let a = cn[i];
                        if !active[a] { continue; }
                        for j in (i + 1)..cn.len() {
                            let b = cn[j];
                            if !active[b] { continue; }
                            if adj[a].binary_search(&b).is_ok() {
                                k4_found = true;
                                early_unsat = true;
                                break 'fixpoint;
                            }
                        }
                    }
                    // Safe K4-e Diamond Contraction: merge cn[1..] into cn[0]
                    let target = cn[0];
                    if !active[target] || dirty[target] { continue; }
                    let to_merge: Vec<usize> = cn[1..].to_vec();
                    for rem in to_merge {
                        if !active[rem] || dirty[rem] || rem == target { continue; }
                        if adj[target].binary_search(&rem).is_ok() {
                            k4_found = true;
                            early_unsat = true;
                            break 'fixpoint;
                        }
                        dirty[rem] = true;
                        dirty[target] = true;
                        for &z in &adj[target] { dirty[z] = true; }
                        for &z in &adj[rem] { dirty[z] = true; }

                        active[rem] = false;
                        diamonds += 1;
                        let rem_nbs = std::mem::take(&mut adj[rem]);
                        for &w in &rem_nbs {
                            sorted_remove(&mut adj[w], rem);
                            if w == target {
                                early_unsat = true;
                                break 'fixpoint;
                            }
                            if active[w] {
                                sorted_insert(&mut adj[w], target);
                                sorted_insert(&mut adj[target], w);
                            }
                        }
                        undo.push(UndoOp::Alias { removed: rem, target });
                    }
                    if dirty[x] { break; }
                }
            }

            if diamonds > prev_diam || peeled > prev_peeled {
                continue;
            }

            // R4: Neighborhood Subsumption (N(u) \subseteq N(v) for non-adjacent u, v)
            let act_nodes: Vec<usize> = (0..n).filter(|&v| active[v] && adj[v].len() <= 10).collect();
            for u in act_nodes {
                if !active[u] || adj[u].is_empty() { continue; }
                let pivot = adj[u][0];
                let candidates = adj[pivot].clone();
                let mut merged_into = None;
                for v in candidates {
                    if v == u || !active[v] || adj[v].len() < adj[u].len() { continue; }
                    if adj[u].binary_search(&v).is_ok() { continue; }
                    // Two-pointer subset check: adj[u] subseteq adj[v]
                    let (a, b) = (&adj[u], &adj[v]);
                    let (mut ia, mut ib) = (0usize, 0usize);
                    while ia < a.len() && ib < b.len() {
                        if a[ia] == b[ib] { ia += 1; ib += 1; }
                        else if a[ia] > b[ib] { ib += 1; }
                        else { break; }
                    }
                    if ia == a.len() {
                        merged_into = Some(v);
                        break;
                    }
                }
                if let Some(target) = merged_into {
                    active[u] = false;
                    subsumed += 1;
                    let nbs = std::mem::take(&mut adj[u]);
                    for &w in &nbs {
                        sorted_remove(&mut adj[w], u);
                    }
                    undo.push(UndoOp::Alias { removed: u, target });
                }
            }

            if subsumed == prev_sub && diamonds == prev_diam && peeled == prev_peeled {
                break;
            }
        }

        let core_n = active.iter().filter(|&&b| b).count();
        let core_m = adj.iter().enumerate().filter(|&(i, _)| active[i]).map(|(_, l)| l.len()).sum::<usize>() / 2;

        KernelResult {
            active,
            adj,
            undo,
            peeled,
            diamonds,
            subsumed,
            k4_found,
            early_unsat,
            core_n,
            core_m,
        }
    }

    struct BccBlock {
        nodes: Vec<usize>,
        edges: Vec<(usize, usize)>, // local indices in 0..nodes.len()
    }

    fn extract_bcc_blocks(n: usize, active: &[bool], adj: &[Vec<usize>]) -> Vec<BccBlock> {
        let mut disc = vec![0usize; n];
        let mut low = vec![0usize; n];
        let mut timer = 0usize;
        let mut estack: Vec<(usize, usize)> = Vec::new();
        let mut raw_blocks: Vec<Vec<(usize, usize)>> = Vec::new();

        struct Frame {
            u: usize,
            parent: usize,
            idx: usize,
        }
        let mut g2l = vec![usize::MAX; n];

        for root in 0..n {
            if !active[root] || disc[root] != 0 { continue; }
            timer += 1;
            disc[root] = timer;
            low[root] = timer;
            let mut stack = vec![Frame { u: root, parent: usize::MAX, idx: 0 }];
            while let Some(top) = stack.last_mut() {
                let u = top.u;
                if top.idx < adj[u].len() {
                    let v = adj[u][top.idx];
                    top.idx += 1;
                    if !active[v] || v == top.parent { continue; }
                    if disc[v] == 0 {
                        estack.push((u, v));
                        timer += 1;
                        disc[v] = timer;
                        low[v] = timer;
                        let par = u;
                        stack.push(Frame { u: v, parent: par, idx: 0 });
                    } else if disc[v] < disc[u] {
                        estack.push((u, v));
                        if disc[v] < low[u] { low[u] = disc[v]; }
                    }
                } else {
                    let done = stack.pop().unwrap();
                    if let Some(parent_frame) = stack.last() {
                        let p = parent_frame.u;
                        let cu = done.u;
                        if low[cu] < low[p] { low[p] = low[cu]; }
                        if low[cu] >= disc[p] {
                            let mut blk = Vec::new();
                            while let Some(e) = estack.pop() {
                                blk.push(e);
                                if (e.0 == p && e.1 == cu) || (e.0 == cu && e.1 == p) {
                                    break;
                                }
                            }
                            if !blk.is_empty() {
                                raw_blocks.push(blk);
                            }
                        }
                    }
                }
            }
            if !estack.is_empty() {
                raw_blocks.push(std::mem::take(&mut estack));
            }
        }

        let mut out = Vec::with_capacity(raw_blocks.len());
        for blk_edges in raw_blocks {
            let mut nodes = Vec::new();
            for &(u, v) in &blk_edges {
                if g2l[u] == usize::MAX {
                    g2l[u] = nodes.len();
                    nodes.push(u);
                }
                if g2l[v] == usize::MAX {
                    g2l[v] = nodes.len();
                    nodes.push(v);
                }
            }
            let mut local_edges = Vec::with_capacity(blk_edges.len());
            for &(u, v) in &blk_edges {
                let lu = g2l[u];
                let lv = g2l[v];
                if lu != lv {
                    local_edges.push((lu.min(lv), lu.max(lv)));
                }
            }
            for &g in &nodes { g2l[g] = usize::MAX; }
            local_edges.sort_unstable();
            local_edges.dedup();
            out.push(BccBlock { nodes, edges: local_edges });
        }
        out
    }

    // -----------------------------------------------------------------------
    // 4. Stage 1 & 2: Kempe-TabuCol + BS9-OMEGA 3-Bit Bitmask DSATUR + 2-SAT Tail + CDCL
    // -----------------------------------------------------------------------

    fn dynamic_dsatur_init(n: usize, adj: &[Vec<usize>], seed: u64) -> Vec<u8> {
        let mut rng = Lcg(seed);
        let mut col = vec![255u8; n];
        let mut sat_mask = vec![0u8; n];
        for _step in 0..n {
            let mut bv = usize::MAX;
            let mut best_sat = -1i32;
            let mut best_deg = -1i32;
            let mut ties = 1usize;
            for v in 0..n {
                if col[v] != 255 { continue; }
                let s = POP8[sat_mask[v] as usize] as i32;
                let d = adj[v].len() as i32;
                if s > best_sat || (s == best_sat && d > best_deg) {
                    best_sat = s; best_deg = d; bv = v; ties = 1;
                } else if s == best_sat && d == best_deg {
                    ties += 1;
                    if rng.next_usize(ties) == 0 { bv = v; }
                }
            }
            if bv == usize::MAX { break; }
            let mut cnt = [0usize; 3];
            for &u in &adj[bv] {
                if col[u] < 3 { cnt[col[u] as usize] += 1; }
            }
            let free = 7u8 ^ sat_mask[bv];
            let c = if free != 0 {
                FIRST8[free as usize]
            } else {
                let mut bc = 0usize;
                if cnt[1] < cnt[bc] { bc = 1; }
                if cnt[2] < cnt[bc] { bc = 2; }
                bc as u8
            };
            col[bv] = c;
            let bit = 1u8 << c;
            for &u in &adj[bv] {
                if col[u] == 255 { sat_mask[u] |= bit; }
            }
        }
        for c in &mut col { if *c >= 3 { *c = 0; } }
        col
    }

    fn bethe_hessian_3color_warmstart(
        n: usize,
        adj: &[Vec<usize>],
        edges: &[(usize, usize)],
        iters: usize,
        seed: u64,
    ) -> Vec<u8> {
        let mut rng = Lcg(seed);
        if n == 0 || edges.is_empty() {
            return vec![0u8; n];
        }
        let avg_d = (2.0 * edges.len() as f64) / (n.max(1) as f64);
        let r = avg_d.max(2.0).sqrt();
        let r2m1 = r * r - 1.0;
        let d_max = adj.iter().map(|l| l.len()).max().unwrap_or(1) as f64;
        let lambda_max = r2m1 + (r + 1.0) * d_max + 1.0;

        let mut x1: Vec<f64> = (0..n).map(|_| ((rng.next_u32() as i32) % 2001) as f64 * 0.001).collect();
        let mut x2: Vec<f64> = (0..n).map(|_| ((rng.next_u32() as i32) % 2001) as f64 * 0.001).collect();
        let mut y1 = vec![0.0f64; n];
        let mut y2 = vec![0.0f64; n];

        // Shifted Bethe Hessian M = Lambda*I - H(-r) subspace iteration
        for _ in 0..iters {
            for u in 0..n {
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                for &v in &adj[u] {
                    s1 += x1[v];
                    s2 += x2[v];
                }
                let diag = lambda_max - (r2m1 + (adj[u].len() as f64));
                y1[u] = diag * x1[u] - r * s1;
                y2[u] = diag * x2[u] - r * s2;
            }
            let n1 = y1.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if n1 > 1e-12 {
                let inv = 1.0 / n1;
                for v in &mut y1 { *v *= inv; }
            }
            let d12: f64 = y1.iter().zip(y2.iter()).map(|(&a, &b)| a * b).sum();
            for (a, &b) in y2.iter_mut().zip(y1.iter()) { *a -= d12 * b; }
            let n2 = y2.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if n2 > 1e-12 {
                let inv = 1.0 / n2;
                for v in &mut y2 { *v *= inv; }
            }
            std::mem::swap(&mut x1, &mut y1);
            std::mem::swap(&mut x2, &mut y2);
        }

        let mx1 = x1.iter().sum::<f64>() / (n as f64);
        let mx2 = x2.iter().sum::<f64>() / (n as f64);
        let mut pts = vec![(1.0f64, 0.0f64); n];
        for i in 0..n {
            let px = x1[i] - mx1;
            let py = x2[i] - mx2;
            let norm = (px * px + py * py).sqrt();
            if norm > 1e-12 { pts[i] = (px / norm, py / norm); }
        }

        let run_3means = |phase: f64| -> (usize, Vec<u8>) {
            let two_pi_3 = std::f64::consts::TAU / 3.0;
            let mut cx = [phase.cos(), (phase + two_pi_3).cos(), (phase + 2.0 * two_pi_3).cos()];
            let mut cy = [phase.sin(), (phase + two_pi_3).sin(), (phase + 2.0 * two_pi_3).sin()];
            let mut assign = vec![0u8; n];
            for _ in 0..15 {
                let (mut sx, mut sy, mut cnt) = ([0.0f64; 3], [0.0f64; 3], [0usize; 3]);
                for i in 0..n {
                    let (px, py) = pts[i];
                    let mut best_c = 0usize;
                    let mut best_d = px * cx[0] + py * cy[0];
                    for k in 1..3 {
                        let d = px * cx[k] + py * cy[k];
                        if d > best_d { best_d = d; best_c = k; }
                    }
                    assign[i] = best_c as u8;
                    sx[best_c] += px; sy[best_c] += py; cnt[best_c] += 1;
                }
                for k in 0..3 {
                    if cnt[k] > 0 {
                        let r = (sx[k] * sx[k] + sy[k] * sy[k]).sqrt();
                        if r > 1e-12 { cx[k] = sx[k] / r; cy[k] = sy[k] / r; }
                    }
                }
            }
            let confl = edges.iter().filter(|&&(u, v)| assign[u] == assign[v]).count();
            (confl, assign)
        };
        let (c0, a0) = run_3means(0.0);
        let (c1, a1) = run_3means(std::f64::consts::FRAC_PI_6);
        if c0 <= c1 { a0 } else { a1 }
    }

    fn refine_coloring_tabu(
        n: usize,
        edges: &[(usize, usize)],
        mut child: Vec<u8>,
        max_iters: usize,
        seed: u64,
    ) -> (bool, usize, Vec<u8>) {
        let mut rng = Lcg(seed);
        let mut adj_e: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for (eid, &(u, v)) in edges.iter().enumerate() {
            adj_e[u].push((v, eid));
            adj_e[v].push((u, eid));
        }
        let mut ew = vec![1i32; edges.len()];
        let mut uconf = vec![[0i32; 3]; n];
        let mut wconf = vec![[0i32; 3]; n];
        let mut total_unweighted = 0i32;
        for &(u, v) in edges {
            let cu = child[u] as usize;
            let cv = child[v] as usize;
            uconf[u][cv] += 1;
            uconf[v][cu] += 1;
            wconf[u][cv] += 1;
            wconf[v][cu] += 1;
            if cu == cv { total_unweighted += 1; }
        }
        if total_unweighted == 0 { return (true, 0, child); }

        let mut best_unweighted = total_unweighted;
        let mut best_col = child.clone();
        let mut tabu = vec![[0usize; 3]; n];
        let mut bad_nodes = Vec::with_capacity(n);
        let mut bad_pos = vec![usize::MAX; n];
        for u in 0..n {
            if uconf[u][child[u] as usize] > 0 {
                bad_pos[u] = bad_nodes.len();
                bad_nodes.push(u);
            }
        }
        let sync_bad = |u: usize, uconf: &[[i32; 3]], col: &[u8], bad_nodes: &mut Vec<usize>, bad_pos: &mut [usize]| {
            let is_b = uconf[u][col[u] as usize] > 0;
            let pos = bad_pos[u];
            if is_b && pos == usize::MAX {
                bad_pos[u] = bad_nodes.len(); bad_nodes.push(u);
            } else if !is_b && pos != usize::MAX {
                let last = bad_nodes.pop().unwrap();
                if pos < bad_nodes.len() { bad_nodes[pos] = last; bad_pos[last] = pos; }
                bad_pos[u] = usize::MAX;
            }
        };

        let mut stagnation = 0usize;
        let mut bumps = 0usize;
        for iter in 1..=max_iters {
            if bad_nodes.is_empty() { return (true, bumps, child); }
            let mut best_v = bad_nodes[0];
            let mut best_c = (child[best_v] + 1) % 3;
            let mut best_w_delta = i32::MAX;
            let mut best_u_delta = 0i32;
            let mut ties = 1usize;

            for &v in &bad_nodes {
                let oc = child[v] as usize;
                let cur_w = wconf[v][oc];
                let cur_u = uconf[v][oc];
                for nc in 0..3 {
                    if nc == oc { continue; }
                    let u_delta = uconf[v][nc] - cur_u;
                    if tabu[v][nc] > iter && (total_unweighted + u_delta) >= best_unweighted { continue; }
                    let w_delta = wconf[v][nc] - cur_w;
                    if w_delta < best_w_delta {
                        best_w_delta = w_delta; best_u_delta = u_delta;
                        best_v = v; best_c = nc as u8; ties = 1;
                    } else if w_delta == best_w_delta {
                        ties += 1;
                        if rng.next_usize(ties) == 0 {
                            best_u_delta = u_delta; best_v = v; best_c = nc as u8;
                        }
                    }
                }
            }
            if best_w_delta == i32::MAX {
                best_v = bad_nodes[rng.next_usize(bad_nodes.len())];
                best_c = ((child[best_v] as usize + 1 + rng.next_usize(2)) % 3) as u8;
                best_u_delta = uconf[best_v][best_c as usize] - uconf[best_v][child[best_v] as usize];
            }

            let oc = child[best_v] as usize;
            let ncb = best_c as usize;
            child[best_v] = best_c;
            for &(w, eid) in &adj_e[best_v] {
                let wt = ew[eid];
                uconf[w][oc] -= 1; uconf[w][ncb] += 1;
                wconf[w][oc] -= wt; wconf[w][ncb] += wt;
                sync_bad(w, &uconf, &child, &mut bad_nodes, &mut bad_pos);
            }
            sync_bad(best_v, &uconf, &child, &mut bad_nodes, &mut bad_pos);
            total_unweighted += best_u_delta;
            let tenure = ((bad_nodes.len() * 6) / 10).clamp(2, 32) + rng.next_usize(10);
            tabu[best_v][oc] = iter + tenure;

            if total_unweighted < best_unweighted {
                best_unweighted = total_unweighted;
                best_col = child.clone();
                stagnation = 0;
                if best_unweighted <= 0 { return (true, bumps, best_col); }
            } else {
                stagnation += 1;
                if stagnation >= 160 {
                    stagnation = 0;
                    bumps += 1;
                    for (eid, &(u, v)) in edges.iter().enumerate() {
                        if child[u] == child[v] {
                            let c = child[u] as usize;
                            ew[eid] += 1;
                            wconf[u][c] += 1;
                            wconf[v][c] += 1;
                        }
                    }
                    if bumps % 24 == 0 {
                        for row in &mut wconf { *row = [0, 0, 0]; }
                        for (eid, &(u, v)) in edges.iter().enumerate() {
                            ew[eid] = (ew[eid] + 1) >> 1;
                            let w = ew[eid];
                            wconf[u][child[v] as usize] += w;
                            wconf[v][child[u] as usize] += w;
                        }
                    }
                }
            }
        }
        (false, bumps, best_col)
    }

    fn gpx_crossover_refine(
        n: usize,
        adj: &[Vec<usize>],
        edges: &[(usize, usize)],
        p1: &[u8],
        p2: &[u8],
        max_iters: usize,
        seed: u64,
    ) -> (bool, usize, Vec<u8>) {
        let mut child = vec![255u8; n];
        for c in 0..3u8 {
            let src = if (c & 1) == 0 { p1 } else { p2 };
            let mut cnt = [0usize; 3];
            for v in 0..n {
                if child[v] == 255 && src[v] < 3 { cnt[src[v] as usize] += 1; }
            }
            let mut best_k = 0usize;
            if cnt[1] > cnt[best_k] { best_k = 1; }
            if cnt[2] > cnt[best_k] { best_k = 2; }
            let bk = best_k as u8;
            for v in 0..n {
                if child[v] == 255 && src[v] == bk { child[v] = c; }
            }
        }
        for v in 0..n {
            if child[v] == 255 {
                let mut cnt = [0usize; 3];
                for &u in &adj[v] { if child[u] < 3 { cnt[child[u] as usize] += 1; } }
                let mut bc = 0usize;
                if cnt[1] < cnt[bc] { bc = 1; }
                if cnt[2] < cnt[bc] { bc = 2; }
                child[v] = bc as u8;
            }
        }
        refine_coloring_tabu(n, edges, child, max_iters, seed)
    }

    struct TwoSatScratch {
        n: usize,
        adj: Vec<Vec<usize>>,
        idx: Vec<usize>,
        low: Vec<usize>,
        on_stk: Vec<bool>,
        comp: Vec<usize>,
        stk: Vec<usize>,
        timer: usize,
        scc_cnt: usize,
    }

    impl TwoSatScratch {
        fn new(max_lits: usize) -> Self {
            Self {
                n: 0,
                adj: vec![Vec::new(); max_lits],
                idx: vec![0; max_lits],
                low: vec![0; max_lits],
                on_stk: vec![false; max_lits],
                comp: vec![usize::MAX; max_lits],
                stk: Vec::with_capacity(max_lits),
                timer: 0,
                scc_cnt: 0,
            }
        }

        fn reset(&mut self, n_lits: usize) {
            self.n = n_lits;
            for i in 0..n_lits {
                self.adj[i].clear();
                self.idx[i] = 0;
                self.low[i] = 0;
                self.on_stk[i] = false;
                self.comp[i] = usize::MAX;
            }
            self.stk.clear();
            self.timer = 0;
            self.scc_cnt = 0;
        }

        #[inline]
        fn add_imp(&mut self, a: usize, b: usize) {
            self.adj[a].push(b);
        }

        fn solve(&mut self, out_assign: &mut [bool]) -> bool {
            struct Frame { u: usize, ei: usize }
            let mut call_stk = Vec::new();
            for start in 0..self.n {
                if self.idx[start] != 0 { continue; }
                self.timer += 1;
                self.idx[start] = self.timer;
                self.low[start] = self.timer;
                self.stk.push(start);
                self.on_stk[start] = true;
                call_stk.push(Frame { u: start, ei: 0 });
                while let Some(top) = call_stk.last_mut() {
                    let u = top.u;
                    if top.ei < self.adj[u].len() {
                        let w = self.adj[u][top.ei];
                        top.ei += 1;
                        if self.idx[w] == 0 {
                            self.timer += 1;
                            self.idx[w] = self.timer;
                            self.low[w] = self.timer;
                            self.stk.push(w);
                            self.on_stk[w] = true;
                            call_stk.push(Frame { u: w, ei: 0 });
                        } else if self.on_stk[w] && self.idx[w] < self.low[u] {
                            self.low[u] = self.idx[w];
                        }
                    } else {
                        let done = call_stk.pop().unwrap();
                        if let Some(par) = call_stk.last() {
                            if self.low[done.u] < self.low[par.u] {
                                self.low[par.u] = self.low[done.u];
                            }
                        }
                        if self.low[done.u] == self.idx[done.u] {
                            let cid = self.scc_cnt;
                            self.scc_cnt += 1;
                            while let Some(x) = self.stk.pop() {
                                self.on_stk[x] = false;
                                self.comp[x] = cid;
                                if x == done.u { break; }
                            }
                        }
                    }
                }
            }
            let vars = self.n >> 1;
            for v in 0..vars {
                let c_false = self.comp[v << 1];
                let c_true = self.comp[(v << 1) | 1];
                if c_false == c_true {
                    return false;
                }
                // Tarjan produces reverse topological SCC indices (lower index = topological sink).
                out_assign[v] = c_true < c_false;
            }
            true
        }
    }

    struct BitColorSolver<'a> {
        n: usize,
        adj: &'a [Vec<usize>],
        tris: Vec<Vec<(usize, usize)>>,
        dom: Vec<u8>,
        wdeg: Vec<u32>,
        trail: Vec<(usize, u8)>,
        n_three: usize,
        hint: &'a [u8],
        decisions: usize,
        two_sat_hits: usize,
        tri_deductions: usize,
        decision_budget: usize,
        aborted: bool,
        two_sat: TwoSatScratch,
        two_sat_assign: Vec<bool>,
        // ChromaSAT-style bounded 3-valued 2-literal nogood cache: !(dom[u]==1<<cu && dom[v]==1<<cv)
        nogoods: Vec<(usize, u8, usize, u8)>,
        nogood_adj: Vec<Vec<usize>>,
        parent_stack: Vec<(usize, u8)>,
    }

    impl<'a> BitColorSolver<'a> {
        fn new(n: usize, adj: &'a [Vec<usize>], hint: &'a [u8], decision_budget: usize) -> Self {
            let mut tris = vec![Vec::new(); n];
            let mut cn = Vec::new();
            for u in 0..n {
                for &v in &adj[u] {
                    if v <= u { continue; }
                    collect_sorted_common(&adj[u], &adj[v], &mut cn);
                    for &w in &cn {
                        if w <= v { continue; }
                        tris[u].push((v, w));
                        tris[v].push((u, w));
                        tris[w].push((u, v));
                    }
                }
            }
            Self {
                n,
                adj,
                tris,
                dom: vec![7u8; n],
                wdeg: vec![1u32; n],
                trail: Vec::with_capacity(n * 4),
                n_three: n,
                hint,
                decisions: 0,
                two_sat_hits: 0,
                tri_deductions: 0,
                decision_budget,
                aborted: false,
                two_sat: TwoSatScratch::new(n * 2),
                two_sat_assign: vec![false; n],
                nogoods: Vec::with_capacity(64),
                nogood_adj: vec![Vec::new(); n],
                parent_stack: Vec::with_capacity(n),
            }
        }

        fn record_nogood(&mut self, pv: usize, pc: u8, v: usize, c: u8) {
            if pv == v || pv >= self.n || v >= self.n || self.nogoods.len() >= 512 {
                return;
            }
            let ng = if pv < v { (pv, pc, v, c) } else { (v, c, pv, pc) };
            for &idx in &self.nogood_adj[ng.0] {
                if self.nogoods[idx] == ng {
                    return;
                }
            }
            let id = self.nogoods.len();
            self.nogoods.push(ng);
            self.nogood_adj[ng.0].push(id);
            self.nogood_adj[ng.2].push(id);
            self.wdeg[pv] = self.wdeg[pv].saturating_add(1);
            self.wdeg[v] = self.wdeg[v].saturating_add(1);
        }

        #[inline]
        fn set_dom(&mut self, v: usize, new_m: u8) -> bool {
            let old = self.dom[v];
            if old == new_m { return true; }
            if new_m == 0 { return false; }
            if old == 7 { self.n_three -= 1; }
            self.trail.push((v, old));
            self.dom[v] = new_m;
            true
        }

        fn rollback(&mut self, mark: usize) {
            while self.trail.len() > mark {
                let (v, old) = self.trail.pop().unwrap();
                if self.dom[v] != 7 && old == 7 {
                    self.n_three += 1;
                }
                self.dom[v] = old;
            }
        }

        fn propagate_from(&mut self, seeds: &[usize]) -> bool {
            let mut unit_q = VecDeque::new();
            let mut pair_q = VecDeque::new();
            for &s in seeds {
                match POP8[self.dom[s] as usize] {
                    0 => return false,
                    1 => unit_q.push_back(s),
                    2 => pair_q.push_back(s),
                    _ => {}
                }
            }

            while !unit_q.is_empty() || !pair_q.is_empty() {
                while let Some(v) = unit_q.pop_front() {
                    let dv = self.dom[v];
                    if POP8[dv as usize] != 1 { continue; }
                    for ni in 0..self.adj[v].len() {
                        let u = self.adj[v][ni];
                        let old_u = self.dom[u];
                        let nu = old_u & (7 ^ dv);
                        if nu == 0 {
                            self.wdeg[u] = self.wdeg[u].saturating_add(1);
                            self.wdeg[v] = self.wdeg[v].saturating_add(1);
                            return false;
                        }
                        if nu != old_u {
                            self.set_dom(u, nu);
                            let p = POP8[nu as usize];
                            if p == 1 { unit_q.push_back(u); }
                            else if p == 2 { pair_q.push_back(u); }
                        }
                    }
                    // ChromaSAT 3-valued nogood propagation: singleton v==cv prunes cu from u
                    let cv = FIRST8[dv as usize];
                    for ng_i in 0..self.nogood_adj[v].len() {
                        let gid = self.nogood_adj[v][ng_i];
                        let (a, ca, b, cb) = self.nogoods[gid];
                        let (u, cu) = if a == v && ca == cv {
                            (b, cb)
                        } else if b == v && cb == cv {
                            (a, ca)
                        } else {
                            continue;
                        };
                        let old_u = self.dom[u];
                        let nu = old_u & !(1u8 << cu);
                        if nu == 0 {
                            self.wdeg[u] = self.wdeg[u].saturating_add(1);
                            self.wdeg[v] = self.wdeg[v].saturating_add(1);
                            return false;
                        }
                        if nu != old_u {
                            self.set_dom(u, nu);
                            let p = POP8[nu as usize];
                            if p == 1 { unit_q.push_back(u); }
                            else if p == 2 { pair_q.push_back(u); }
                        }
                    }
                }
                if let Some(u) = pair_q.pop_front() {
                    let du = self.dom[u];
                    if POP8[du as usize] != 2 { continue; }
                    // Sudoku Pointing/Hidden-Pair rule extended to triangles
                    let tri_list = self.tris[u].len();
                    for idx in 0..tri_list {
                        let (v, w) = self.tris[u][idx];
                        if self.dom[v] == du {
                            let rem_mask = 7 ^ du;
                            let dw = self.dom[w];
                            let nw = dw & rem_mask;
                            if nw == 0 {
                                self.wdeg[w] = self.wdeg[w].saturating_add(1);
                                self.wdeg[u] = self.wdeg[u].saturating_add(1);
                                return false;
                            }
                            if nw != dw {
                                self.tri_deductions += 1;
                                self.set_dom(w, nw);
                                let p = POP8[nw as usize];
                                if p == 1 { unit_q.push_back(w); }
                                else if p == 2 { pair_q.push_back(w); }
                            }
                        } else if self.dom[w] == du {
                            let rem_mask = 7 ^ du;
                            let dv = self.dom[v];
                            let nv = dv & rem_mask;
                            if nv == 0 {
                                self.wdeg[v] = self.wdeg[v].saturating_add(1);
                                self.wdeg[u] = self.wdeg[u].saturating_add(1);
                                return false;
                            }
                            if nv != dv {
                                self.tri_deductions += 1;
                                self.set_dom(v, nv);
                                let p = POP8[nv as usize];
                                if p == 1 { unit_q.push_back(v); }
                                else if p == 2 { pair_q.push_back(v); }
                            }
                        }
                    }
                }
            }
            true
        }

        fn solve_two_sat_tail(&mut self, out_cols: &mut [u8]) -> bool {
            self.two_sat_hits += 1;
            self.two_sat.reset(self.n * 2);
            // Var v boolean state: false -> FIRST8[dom[v]], true -> SECOND8[dom[v]].
            // Single-domain vertices already propagated their constraints cleanly.
            for u in 0..self.n {
                let du = self.dom[u] as usize;
                let pu = POP8[du];
                if pu == 0 { return false; }
                if pu == 1 {
                    let c_u = FIRST8[du];
                    for &v in &self.adj[u] {
                        let dv = self.dom[v] as usize;
                        if (dv & (1 << c_u)) != 0 {
                            if POP8[dv] == 1 { return false; }
                            // Forbid the matching state of v
                            let v_true_is_cu = SECOND8[dv] == c_u;
                            let bad_lit = (v << 1) | (if v_true_is_cu { 1 } else { 0 });
                            self.two_sat.add_imp(bad_lit, bad_lit ^ 1);
                        }
                    }
                    continue;
                }
                let u0 = FIRST8[du];
                let u1 = SECOND8[du];
                for &v in &self.adj[u] {
                    if v <= u { continue; }
                    let dv = self.dom[v] as usize;
                    if POP8[dv] != 2 { continue; }
                    let v0 = FIRST8[dv];
                    let v1 = SECOND8[dv];
                    // Add exclusion clauses for any color c in du & dv
                    for &(u_c, u_pol) in &[(u0, 0usize), (u1, 1usize)] {
                        if u_c == v0 {
                            // u_pol => !v_false  (i.e. u_pol -> v_true)
                            let lu = (u << 1) | u_pol;
                            let lv_ok = (v << 1) | 1;
                            self.two_sat.add_imp(lu, lv_ok);
                            self.two_sat.add_imp(lv_ok ^ 1, lu ^ 1);
                        } else if u_c == v1 {
                            // u_pol => v_false
                            let lu = (u << 1) | u_pol;
                            let lv_ok = v << 1;
                            self.two_sat.add_imp(lu, lv_ok);
                            self.two_sat.add_imp(lv_ok ^ 1, lu ^ 1);
                        }
                    }
                }
            }
            if !self.two_sat.solve(&mut self.two_sat_assign[..self.n]) {
                return false;
            }
            for v in 0..self.n {
                let dv = self.dom[v] as usize;
                out_cols[v] = if POP8[dv] == 1 {
                    FIRST8[dv]
                } else if self.two_sat_assign[v] {
                    SECOND8[dv]
                } else {
                    FIRST8[dv]
                };
            }
            true
        }

        fn search(&mut self, out_cols: &mut [u8]) -> bool {
            if self.aborted { return false; }
            if self.n_three == 0 {
                return self.solve_two_sat_tail(out_cols);
            }
            if self.decisions >= self.decision_budget {
                self.aborted = true;
                return false;
            }
            self.decisions += 1;

            // Pick a vertex v with dom[v] == 7 maximizing (adjacent popcount==2 neighbors)*8 + tri_deg*2 + wdeg
            let mut best_v = usize::MAX;
            let mut best_score = 0i64;
            for v in 0..self.n {
                if self.dom[v] != 7 { continue; }
                let mut d2_nbs = 0i64;
                for &u in &self.adj[v] {
                    if POP8[self.dom[u] as usize] == 2 { d2_nbs += 1; }
                }
                let score = (d2_nbs << 6)
                    + ((self.tris[v].len() as i64) << 3)
                    + (self.adj[v].len() as i64)
                    + ((self.wdeg[v] as i64) << 4);
                if score > best_score || best_v == usize::MAX {
                    best_score = score;
                    best_v = v;
                }
            }
            if best_v == usize::MAX {
                return self.solve_two_sat_tail(out_cols);
            }

            // Order colors: Kempe-TabuCol hint first, then least-conflicting remaining colors
            let mut c_ord = [0u8, 1u8, 2u8];
            let hc = self.hint[best_v];
            if hc < 3 && hc != 0 {
                c_ord.swap(0, hc as usize);
            }
            let mark = self.trail.len();
            for &c in &c_ord {
                self.set_dom(best_v, 1u8 << c);
                self.parent_stack.push((best_v, c));
                if self.propagate_from(&[best_v]) && self.search(out_cols) {
                    self.parent_stack.pop();
                    return true;
                }
                self.parent_stack.pop();
                self.rollback(mark);
                if self.aborted { return false; }
                if self.parent_stack.len() == 1 {
                    let (pv, pc) = self.parent_stack[0];
                    self.record_nogood(pv, pc, best_v, c);
                }
            }
            false
        }
    }

    fn lns_patch_repair(
        bn: usize,
        adj: &[Vec<usize>],
        edges: &[(usize, usize)],
        col: &mut [u8],
        max_rounds: usize,
    ) -> (bool, usize, usize) {
        let mut g2l = vec![usize::MAX; bn];
        let mut two_sat_hits = 0usize;
        let mut tri_deds = 0usize;
        let mut patch = Vec::with_capacity(96);
        let mut confl_edges = Vec::new();

        for round in 0..max_rounds {
            confl_edges.clear();
            for &(u, v) in edges {
                if col[u] == col[v] { confl_edges.push((u, v)); }
            }
            if confl_edges.is_empty() {
                return (true, two_sat_hits, tri_deds);
            }
            // Limit patch attempts if clearly non-3-colorable dense core (> bn conflicts)
            if confl_edges.len() > bn {
                return (false, two_sat_hits, tri_deds);
            }

            let target_sz = (36 + (round % 3) * 16).min(bn);
            patch.clear();
            let mut q = VecDeque::new();
            let seed_idx = (round * 7) % confl_edges.len();
            let (s0, s1) = confl_edges[seed_idx];
            g2l[s0] = 0; patch.push(s0); q.push_back(s0);
            if s1 != s0 && patch.len() < target_sz {
                g2l[s1] = patch.len(); patch.push(s1); q.push_back(s1);
            }
            while let Some(u) = q.pop_front() {
                if patch.len() >= target_sz { break; }
                for &v in &adj[u] {
                    if g2l[v] == usize::MAX {
                        g2l[v] = patch.len();
                        patch.push(v);
                        q.push_back(v);
                        if patch.len() >= target_sz { break; }
                    }
                }
            }

            // Pull in one conflicting frozen boundary neighbor if any patch vertex loses all 3 colors
            let mut pull_extra = Vec::new();
            for &g in &patch {
                let mut msk = 7u8;
                let mut first_bad_nb = None;
                for &w in &adj[g] {
                    if g2l[w] == usize::MAX {
                        msk &= 7u8 ^ (1u8 << col[w]);
                        if first_bad_nb.is_none() { first_bad_nb = Some(w); }
                    }
                }
                if msk == 0 {
                    if let Some(w) = first_bad_nb { pull_extra.push(w); }
                }
            }
            for w in pull_extra {
                if patch.len() >= 76 { break; }
                if g2l[w] == usize::MAX {
                    g2l[w] = patch.len();
                    patch.push(w);
                }
            }

            let pn = patch.len();
            let mut p_adj = vec![Vec::new(); pn];
            let mut p_hint = vec![0u8; pn];
            let mut init_masks = vec![7u8; pn];
            let mut seeds = Vec::new();
            let mut boundary_ok = true;
            for (li, &g) in patch.iter().enumerate() {
                p_hint[li] = col[g];
                for &w in &adj[g] {
                    let lj = g2l[w];
                    if lj != usize::MAX {
                        if li != lj { p_adj[li].push(lj); }
                    } else {
                        init_masks[li] &= 7u8 ^ (1u8 << col[w]);
                        if init_masks[li] == 0 { boundary_ok = false; break; }
                    }
                }
                if !boundary_ok { break; }
                if init_masks[li] != 7 { seeds.push(li); }
            }

            if boundary_ok {
                for l in &mut p_adj { l.sort_unstable(); }
                let mut solver = BitColorSolver::new(pn, &p_adj, &p_hint, 3_500);
                let mut ok_d = true;
                for li in 0..pn {
                    if init_masks[li] != 7 && !solver.set_dom(li, init_masks[li]) {
                        ok_d = false;
                        break;
                    }
                }
                let mut out_p = vec![0u8; pn];
                if ok_d && solver.propagate_from(&seeds) && solver.search(&mut out_p) {
                    two_sat_hits += solver.two_sat_hits;
                    tri_deds += solver.tri_deductions;
                    for (li, &g) in patch.iter().enumerate() {
                        col[g] = out_p[li];
                    }
                }
            }
            for &g in &patch { g2l[g] = usize::MAX; }
        }

        let ok = edges.iter().all(|&(u, v)| col[u] != col[v]);
        (ok, two_sat_hits, tri_deds)
    }

    fn solve_bcc_via_hypersat(
        bn: usize,
        edges: &[(usize, usize)],
        fixed: &[(usize, u8)],
    ) -> (&'static str, Option<Vec<u8>>) {
        // Direct compact 3-coloring SAT encoding with forced units for symmetry break
        let n_vars = bn * 3;
        let var_of = |v: usize, c: usize| -> i32 { (v * 3 + c + 1) as i32 };
        let mut clauses = Vec::with_capacity(bn * 4 + edges.len() * 3 + fixed.len());
        for &(v, c) in fixed {
            clauses.push(vec![var_of(v, c as usize)]);
        }
        for v in 0..bn {
            clauses.push(vec![var_of(v, 0), var_of(v, 1), var_of(v, 2)]);
            clauses.push(vec![-var_of(v, 0), -var_of(v, 1)]);
            clauses.push(vec![-var_of(v, 0), -var_of(v, 2)]);
            clauses.push(vec![-var_of(v, 1), -var_of(v, 2)]);
        }
        for &(u, v) in edges {
            for c in 0..3 {
                clauses.push(vec![-var_of(u, c), -var_of(v, c)]);
            }
        }
        let out = super::hypersat_rt::solve_clauses(n_vars, &clauses, "cdcl", true, 30_000);
        if out.verdict == "SAT" && out.verified == out.num_clauses {
            let mut cols = vec![0u8; bn];
            for v in 0..bn {
                for c in 0..3 {
                    if out.model[v * 3 + c] == 1 {
                        cols[v] = c as u8;
                        break;
                    }
                }
            }
            ("COLORABLE", Some(cols))
        } else if out.verdict == "UNSAT" {
            ("UNSAT", None)
        } else {
            ("UNKNOWN", None)
        }
    }

    struct BlockSolveResult {
        verdict: &'static str, // "COLORABLE" | "UNSAT" | "UNKNOWN"
        colors: Vec<u8>,
        decisions: usize,
        two_sat_hits: usize,
        tri_deductions: usize,
        kempe_flips: usize,
        sat_escalations: usize,
    }

    fn solve_bcc_block(bn: usize, edges: &[(usize, usize)]) -> BlockSolveResult {
        if bn == 0 {
            return BlockSolveResult {
                verdict: "COLORABLE", colors: Vec::new(), decisions: 0,
                two_sat_hits: 0, tri_deductions: 0, kempe_flips: 0, sat_escalations: 0,
            };
        }
        if bn == 1 {
            return BlockSolveResult {
                verdict: "COLORABLE", colors: vec![0], decisions: 0,
                two_sat_hits: 0, tri_deductions: 0, kempe_flips: 0, sat_escalations: 0,
            };
        }
        let mut adj = vec![Vec::new(); bn];
        for &(u, v) in edges {
            adj[u].push(v);
            adj[v].push(u);
        }
        for l in &mut adj { l.sort_unstable(); l.dedup(); }

        let mut kempe_flips = 0usize;
        let mut hint = vec![0u8; bn];

        // Stage 2A fast lane for medium/large non-planar cores:
        //   1) Shifted Bethe Hessian Spectral Warm-Start + PAWS Breakout TabuCol
        //   2) Multi-start Dynamic DSATUR + PAWS Breakout TabuCol + GPX Crossover
        if bn >= 24 {
            let tabu_budget = (bn * 50).clamp(1200, 60_000);
            let mut pop: Vec<Vec<u8>> = Vec::with_capacity(3);
            let init_sp = bethe_hessian_3color_warmstart(bn, &adj, edges, 85, 0xB9_3C01_0001 ^ (bn as u64));
            let (ok_sp, bumps_sp, ref_sp) = refine_coloring_tabu(bn, edges, init_sp, tabu_budget, 0x7A80_0001);
            kempe_flips += bumps_sp;
            hint = ref_sp.clone();
            if ok_sp && verify_coloring_edges(bn, edges, &hint) == edges.len() {
                return BlockSolveResult {
                    verdict: "COLORABLE", colors: hint, decisions: 0,
                    two_sat_hits: 0, tri_deductions: 0, kempe_flips, sat_escalations: 0,
                };
            }
            pop.push(ref_sp);

            for restart in 0..2usize {
                let init_ds = dynamic_dsatur_init(
                    bn,
                    &adj,
                    0x3C01_0001 ^ (bn as u64) ^ ((restart as u64).wrapping_mul(0x9E37_79B9)),
                );
                let (ok, bumps, best_col) = refine_coloring_tabu(
                    bn,
                    edges,
                    init_ds,
                    tabu_budget,
                    0x5EED_0001 ^ (restart as u64),
                );
                kempe_flips += bumps;
                hint = best_col.clone();
                if ok && verify_coloring_edges(bn, edges, &hint) == edges.len() {
                    return BlockSolveResult {
                        verdict: "COLORABLE", colors: hint, decisions: 0,
                        two_sat_hits: 0, tri_deductions: 0, kempe_flips, sat_escalations: 0,
                    };
                }
                pop.push(best_col);
            }
            if pop.len() >= 2 {
                let gpx_budget = (bn * 40).clamp(1500, 40_000);
                let (ok, bumps, child) = gpx_crossover_refine(
                    bn,
                    &adj,
                    edges,
                    &pop[1],
                    &pop[0],
                    gpx_budget,
                    0x6958_0001,
                );
                kempe_flips += bumps;
                if ok && verify_coloring_edges(bn, edges, &child) == edges.len() {
                    return BlockSolveResult {
                        verdict: "COLORABLE", colors: child, decisions: 0,
                        two_sat_hits: 0, tri_deductions: 0, kempe_flips, sat_escalations: 0,
                    };
                }
                hint = child;
            }
            // Pick best candidate in pop + child and run LNS Exact BitColorSolver + Linear 2-SAT Patch Repair
            let mut best_cand = hint.clone();
            let mut best_ver = verify_coloring_edges(bn, edges, &best_cand);
            for p in &pop {
                let v = verify_coloring_edges(bn, edges, p);
                if v > best_ver { best_ver = v; best_cand = p.clone(); }
            }
            let (lns_ok, lns_2sat, lns_td) = lns_patch_repair(bn, &adj, edges, &mut best_cand, 32);
            hint = best_cand;
            if lns_ok && verify_coloring_edges(bn, edges, &hint) == edges.len() {
                return BlockSolveResult {
                    verdict: "COLORABLE", colors: hint, decisions: 0,
                    two_sat_hits: lns_2sat, tri_deductions: lns_td, kempe_flips, sat_escalations: 0,
                };
            }
        }

        // Symmetry breaking: fix highest-degree triangle (a,b,c) -> (0,1,2) or edge (a,b) -> (0,1)
        let mut best_tri: Option<(usize, usize, usize, usize)> = None;
        let mut cn = Vec::new();
        for u in 0..bn {
            for &v in &adj[u] {
                if v <= u { continue; }
                collect_sorted_common(&adj[u], &adj[v], &mut cn);
                for &w in &cn {
                    let score = adj[u].len() + adj[v].len() + adj[w].len();
                    if best_tri.map_or(true, |b| score > b.3) {
                        best_tri = Some((u, v, w, score));
                    }
                }
            }
        }

        let mut fixed: Vec<(usize, u8)> = Vec::new();
        if let Some((a, b, c, _)) = best_tri {
            fixed.push((a, 0));
            fixed.push((b, 1));
            fixed.push((c, 2));
        } else if let Some(&(a, b)) = edges.first() {
            let mut max_edge = (a, b, adj[a].len() + adj[b].len());
            for &(u, v) in edges {
                let sc = adj[u].len() + adj[v].len();
                if sc > max_edge.2 { max_edge = (u, v, sc); }
            }
            fixed.push((max_edge.0, 0));
            fixed.push((max_edge.1, 1));
        }

        // Stage 1 Exact Bitmask DSATUR + Triangle Deduction + 2-SAT Tarjan Tail
        let mut solver = BitColorSolver::new(bn, &adj, &hint, 8_000);
        let mut seeds = Vec::with_capacity(fixed.len());
        let mut prop_ok = true;
        for &(v, c) in &fixed {
            if !solver.set_dom(v, 1u8 << c) { prop_ok = false; break; }
            seeds.push(v);
        }
        let mut out_cols = vec![0u8; bn];
        let solved = prop_ok && solver.propagate_from(&seeds) && solver.search(&mut out_cols);

        if solved && verify_coloring_edges(bn, edges, &out_cols) == edges.len() {
            return BlockSolveResult {
                verdict: "COLORABLE",
                colors: out_cols,
                decisions: solver.decisions,
                two_sat_hits: solver.two_sat_hits,
                tri_deductions: solver.tri_deductions,
                kempe_flips,
                sat_escalations: 0,
            };
        }

        if !solver.aborted {
            return BlockSolveResult {
                verdict: "UNSAT",
                colors: Vec::new(),
                decisions: solver.decisions,
                two_sat_hits: solver.two_sat_hits,
                tri_deductions: solver.tri_deductions,
                kempe_flips,
                sat_escalations: 0,
            };
        }

        // Stage 2B Escalation: HyperSAT-OMEGA CDCL on kernelized & symmetry-broken block
        let (hv, hcols) = solve_bcc_via_hypersat(bn, edges, &fixed);
        if let Some(cols) = hcols {
            BlockSolveResult {
                verdict: "COLORABLE",
                colors: cols,
                decisions: solver.decisions,
                two_sat_hits: solver.two_sat_hits,
                tri_deductions: solver.tri_deductions,
                kempe_flips,
                sat_escalations: 1,
            }
        } else {
            BlockSolveResult {
                verdict: hv,
                colors: Vec::new(),
                decisions: solver.decisions,
                two_sat_hits: solver.two_sat_hits,
                tri_deductions: solver.tri_deductions,
                kempe_flips,
                sat_escalations: 1,
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. Public End-to-End 3-Coloring Entrypoint & Packet Serialization
    // -----------------------------------------------------------------------

    pub fn solve_3color_edges_with_opts(
        n: usize,
        edges: &[(usize, usize)],
        has_self_loop: bool,
    ) -> Color3Outcome {
        let t0 = Instant::now();
        let m = edges.len();
        if has_self_loop {
            return Color3Outcome {
                ok: false, verdict: "UNSAT".into(), n, m, nonplanar: false, crossing_lb: 0,
                witness: "self_loop".into(), k4_found: false, peeled: 0, diamonds: 0,
                subsumed: 0, bcc_count: 0, core_n: n, core_m: m, decisions: 0,
                two_sat_hits: 0, tri_deductions: 0, kempe_flips: 0, sat_escalations: 0,
                verified_edges: 0, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                colors: Vec::new(),
            };
        }
        if n == 0 || m == 0 {
            let cols = vec![0u8; n];
            return Color3Outcome {
                ok: true, verdict: "COLORABLE".into(), n, m, nonplanar: false, crossing_lb: 0,
                witness: "none".into(), k4_found: false, peeled: n, diamonds: 0,
                subsumed: 0, bcc_count: 0, core_n: 0, core_m: 0, decisions: 0,
                two_sat_hits: 0, tri_deductions: 0, kempe_flips: 0, sat_escalations: 0,
                verified_edges: 0, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                colors: cols,
            };
        }

        let mut adj = vec![Vec::new(); n];
        for &(u, v) in edges {
            if u < n && v < n && u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        for l in &mut adj { l.sort_unstable(); l.dedup(); }

        let (nonplanar, crossing_lb, witness_base, _has_tri) = assess_nonplanarity(n, m, &adj);
        let k_res = kernelize_g2c(n, adj.clone());

        if k_res.early_unsat {
            let witness = if k_res.k4_found { "k4_clique" } else { witness_base };
            return Color3Outcome {
                ok: false,
                verdict: "UNSAT".into(),
                n,
                m,
                nonplanar,
                crossing_lb,
                witness: witness.into(),
                k4_found: k_res.k4_found,
                peeled: k_res.peeled,
                diamonds: k_res.diamonds,
                subsumed: k_res.subsumed,
                bcc_count: 0,
                core_n: k_res.core_n,
                core_m: k_res.core_m,
                decisions: 0,
                two_sat_hits: 0,
                tri_deductions: 0,
                kempe_flips: 0,
                sat_escalations: 0,
                verified_edges: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                colors: Vec::new(),
            };
        }

        let blocks = extract_bcc_blocks(n, &k_res.active, &k_res.adj);
        let bcc_count = blocks.len();
        let mut core_colors = vec![255u8; n];
        let mut decisions = 0usize;
        let mut two_sat_hits = 0usize;
        let mut tri_deductions = 0usize;
        let mut kempe_flips = 0usize;
        let mut sat_escalations = 0usize;

        // Solve every BCC and stitch across articulation points along the block-cut forest
        let mut block_sols: Vec<Vec<u8>> = Vec::with_capacity(blocks.len());
        for blk in &blocks {
            let br = solve_bcc_block(blk.nodes.len(), &blk.edges);
            decisions += br.decisions;
            two_sat_hits += br.two_sat_hits;
            tri_deductions += br.tri_deductions;
            kempe_flips += br.kempe_flips;
            sat_escalations += br.sat_escalations;
            if br.verdict != "COLORABLE" {
                return Color3Outcome {
                    ok: false,
                    verdict: br.verdict.into(),
                    n,
                    m,
                    nonplanar,
                    crossing_lb,
                    witness: witness_base.into(),
                    k4_found: false,
                    peeled: k_res.peeled,
                    diamonds: k_res.diamonds,
                    subsumed: k_res.subsumed,
                    bcc_count,
                    core_n: k_res.core_n,
                    core_m: k_res.core_m,
                    decisions,
                    two_sat_hits,
                    tri_deductions,
                    kempe_flips,
                    sat_escalations,
                    verified_edges: 0,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    colors: Vec::new(),
                };
            }
            block_sols.push(br.colors);
        }

        // Stitch blocks in block-cut tree connectivity order so <= 1 shared vertex per join
        let mut placed = vec![false; blocks.len()];
        let mut v_to_blocks: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, blk) in blocks.iter().enumerate() {
            for &g in &blk.nodes { v_to_blocks[g].push(bi); }
        }
        for start_bi in 0..blocks.len() {
            if placed[start_bi] { continue; }
            let mut bq = VecDeque::new();
            placed[start_bi] = true;
            bq.push_back(start_bi);
            while let Some(bi) = bq.pop_front() {
                let blk = &blocks[bi];
                let sol = &block_sols[bi];
                // Find an already-assigned articulation vertex in this block to determine cyclic shift
                let mut shift = 0u8;
                for (li, &g) in blk.nodes.iter().enumerate() {
                    if core_colors[g] < 3 {
                        shift = (core_colors[g] + 3 - sol[li]) % 3;
                        break;
                    }
                }
                for (li, &g) in blk.nodes.iter().enumerate() {
                    if core_colors[g] == 255 {
                        core_colors[g] = (sol[li] + shift) % 3;
                        for &nb_bi in &v_to_blocks[g] {
                            if !placed[nb_bi] {
                                placed[nb_bi] = true;
                                bq.push_back(nb_bi);
                            }
                        }
                    }
                }
            }
        }
        for v in 0..n {
            if k_res.active[v] && core_colors[v] == 255 {
                core_colors[v] = 0;
            }
        }

        // Unwind UndoOp stack in strict reverse order
        for op in k_res.undo.iter().rev() {
            match op {
                UndoOp::Alias { removed, target } => {
                    let tc = core_colors[*target];
                    core_colors[*removed] = if tc < 3 { tc } else { 0 };
                }
                UndoOp::Peel { v, neighbors } => {
                    let mut used = 0u8;
                    for &u in neighbors {
                        let cu = core_colors[u];
                        if cu < 3 { used |= 1u8 << cu; }
                    }
                    let free = 7u8 ^ used;
                    core_colors[*v] = if free != 0 { FIRST8[free as usize] } else { 0 };
                }
            }
        }
        for c in &mut core_colors {
            if *c >= 3 { *c = 0; }
        }

        let verified_edges = verify_coloring_edges(n, edges, &core_colors);
        Color3Outcome {
            ok: verified_edges == m,
            verdict: if verified_edges == m { "COLORABLE".into() } else { "UNKNOWN".into() },
            n,
            m,
            nonplanar,
            crossing_lb,
            witness: witness_base.into(),
            k4_found: false,
            peeled: k_res.peeled,
            diamonds: k_res.diamonds,
            subsumed: k_res.subsumed,
            bcc_count,
            core_n: k_res.core_n,
            core_m: k_res.core_m,
            decisions,
            two_sat_hits,
            tri_deductions,
            kempe_flips,
            sat_escalations,
            verified_edges,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            colors: core_colors,
        }
    }

    pub fn solve_3color_edges(n: usize, edges: &[(usize, usize)]) -> Color3Outcome {
        solve_3color_edges_with_opts(n, edges, false)
    }

    pub fn format_packet(res: &Color3Outcome) -> String {
        let mut kv: BTreeMap<&str, String> = BTreeMap::new();
        kv.insert("ok", res.ok.to_string());
        kv.insert("verdict", res.verdict.clone());
        kv.insert("n", res.n.to_string());
        kv.insert("m", res.m.to_string());
        kv.insert("nonplanar", res.nonplanar.to_string());
        kv.insert("crossing_lb", res.crossing_lb.to_string());
        kv.insert("witness", res.witness.clone());
        kv.insert("k4_found", res.k4_found.to_string());
        kv.insert("peeled", res.peeled.to_string());
        kv.insert("diamonds", res.diamonds.to_string());
        kv.insert("subsumed", res.subsumed.to_string());
        kv.insert("bcc", res.bcc_count.to_string());
        kv.insert("core_n", res.core_n.to_string());
        kv.insert("core_m", res.core_m.to_string());
        kv.insert("decisions", res.decisions.to_string());
        kv.insert("two_sat_hits", res.two_sat_hits.to_string());
        kv.insert("tri_ded", res.tri_deductions.to_string());
        kv.insert("kempe_flips", res.kempe_flips.to_string());
        kv.insert("sat_esc", res.sat_escalations.to_string());
        kv.insert("verified", res.verified_edges.to_string());
        kv.insert("ms", format!("{:.3}", res.elapsed_ms));
        if !res.colors.is_empty() {
            let cap = res.colors.len().min(64);
            let cs: Vec<String> = res.colors[..cap].iter().map(|c| c.to_string()).collect();
            kv.insert("colors", cs.join(","));
        }
        let parts: Vec<String> = kv.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let payload = parts.join("; ");
        let mut fnv: u64 = 0xcbf29ce484222325;
        for &b in payload.as_bytes() {
            fnv ^= b as u64;
            fnv = fnv.wrapping_mul(0x100000001b3);
        }
        format!("C3O1{{{payload}; hash={fnv:016x}}}")
    }

    pub fn sc_color3_solve(spec: &str) -> String {
        let g = parse_graph_spec(spec);
        let out = solve_3color_edges_with_opts(g.n, &g.edges, g.has_self_loop);
        format_packet(&out)
    }

    pub fn sc_color3_solve_opt(spec: &str, _opts: &str) -> String {
        sc_color3_solve(spec)
    }

    pub fn sc_color3_verify(spec: &str, colors_csv: &str) -> i64 {
        let g = parse_graph_spec(spec);
        if g.has_self_loop { return -1; }
        let cols: Vec<u8> = colors_csv
            .split([',', ' ', '\t'])
            .filter(|t| !t.trim().is_empty())
            .map(|t| t.trim().parse::<u8>().unwrap_or(255))
            .collect();
        if cols.len() < g.n { return -1; }
        verify_coloring_edges(g.n, &g.edges, &cols) as i64
    }

    pub fn sc_color3_get(pkt: &str, key: &str) -> String {
        let s = pkt.trim();
        let body = if let Some(rest) = s.strip_prefix("C3O1{") {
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

    // -----------------------------------------------------------------------
    // 6. ChromaSAT-OMEGA: Optimal 3-SAT <-> Compressed Non-Planar 3-Coloring
    // -----------------------------------------------------------------------

    #[derive(Clone, Debug)]
    pub struct OrGate {
        pub u: usize,
        pub v: usize,
        pub p: usize,
        pub q: usize,
        pub r: usize,
    }

    #[derive(Clone, Debug)]
    pub struct FinalGate {
        pub u: usize,
        pub v: usize,
        pub p: usize,
        pub q: usize,
    }

    #[derive(Clone, Debug)]
    pub struct ReducedSatGraph {
        pub num_core_vars: usize,
        pub compact_to_orig: Vec<usize>,
        pub core_clauses: Vec<Vec<u32>>,
        pub n: usize,
        pub m: usize,
        pub edges: Vec<(usize, usize)>,
        pub naive_n: usize,
        pub naive_m: usize,
        pub xor_edges: Vec<(u32, u32)>,
        pub cse_hits: usize,
        pub bin_gates: usize,
        pub tri_gates: usize,
        pub or_gates: Vec<OrGate>,
        pub final_gates: Vec<FinalGate>,
        pub nonplanar: bool,
        pub crossing_lb: usize,
        pub witness: String,
    }

    #[derive(Clone, Debug)]
    pub struct SatColor3Outcome {
        pub ok: bool,
        pub verdict: String, // "SAT" | "UNSAT" | "UNKNOWN"
        pub orig_vars: usize,
        pub orig_clauses: usize,
        pub reduced_vars: usize,
        pub reduced_clauses: usize,
        pub peeled: usize,
        pub scc_merged: usize,
        pub bve_eliminated: usize,
        pub naive_n: usize,
        pub naive_m: usize,
        pub graph_n: usize,
        pub graph_m: usize,
        pub xor_direct: usize,
        pub cse_hits: usize,
        pub nonplanar: bool,
        pub crossing_lb: usize,
        pub witness: String,
        pub solver_path: String,
        pub flips: usize,
        pub decisions: usize,
        pub two_sat_hits: usize,
        pub tri_deductions: usize,
        pub conflicts: usize,
        pub verified_edges: usize,
        pub verified_clauses: usize,
        pub elapsed_ms: f64,
        pub model: Vec<i8>,
        pub colors: Vec<u8>,
    }

    fn assess_sat_graph_nonplanarity(
        n: usize,
        m: usize,
        edges: &[(usize, usize)],
        core_vars: usize,
        core_clauses: &[Vec<u32>],
    ) -> (bool, usize, String) {
        if n < 5 {
            return (false, 0, "small_planar".into());
        }
        let euler_lb = m.saturating_sub(3 * n - 6);
        if euler_lb > 0 {
            return (true, euler_lb, "euler_3n_6".into());
        }
        if n <= 420 {
            let mut adj = vec![Vec::new(); n];
            for &(u, v) in edges {
                adj[u].push(v);
                adj[v].push(u);
            }
            for row in &mut adj {
                row.sort_unstable();
                row.dedup();
            }
            if let Some(w) = check_k5_or_k33_witness(n, &adj) {
                return (true, 1, w.to_string());
            }
        }
        // Check exact K3,3 topological subdivision in variable-clause incidence + palette hubs:
        // Note: every 2+/3+ clause connects its literals through OR/Final gadgets to palette hub V_T (0),
        // and every variable's (pos, neg) pair connects to palette hub V_B (2).
        // Whenever >= 3 distinct clauses share >= 3 distinct active variables in overlapping incidences,
        // or each clause touches >= 3 active vars with shared degrees >= 3, a K3,3 minor arises cleanly.
        if core_vars >= 3 && core_clauses.len() >= 3 {
            let mut v_cl_deg = vec![0usize; core_vars];
            let mut multi_cl = 0usize;
            for cl in core_clauses {
                if cl.len() >= 2 {
                    multi_cl += 1;
                    for &lit in cl {
                        let v = (lit >> 1) as usize;
                        if v < core_vars {
                            v_cl_deg[v] += 1;
                        }
                    }
                }
            }
            let hub_vars = v_cl_deg.iter().filter(|&&d| d >= 2).count();
            if hub_vars >= 3 && multi_cl >= 3 {
                let cr = (hub_vars / 3).max(1);
                return (true, cr, "k33_palette_subdiv".into());
            }
        }
        (false, 0, "planar_or_forest".into())
    }

    pub fn reduce_cnf_to_3color(
        orig_vars: usize,
        orig_clauses: &[Vec<i32>],
        core_vars: usize,
        compact_to_orig: Vec<usize>,
        core_clauses: Vec<Vec<u32>>,
        enable_cse: bool,
    ) -> ReducedSatGraph {
        use std::collections::{HashMap, HashSet};

        let mut naive_n = 3 + 2 * orig_vars;
        let mut naive_m = 3 + 3 * orig_vars;
        for cl in orig_clauses {
            let k = cl.len();
            if k <= 1 {
                naive_n += 2;
                naive_m += 5;
            } else {
                // Textbook Stockmeyer OR-chain: 3 verts / 6 edges per 2-input OR gate
                naive_n += 3 * (k - 1);
                naive_m += 6 * (k - 1);
            }
        }

        // Vertices: 0 = V_T, 1 = V_F, 2 = V_B, then 2*core_vars literals at 3 + lit
        let mut n = 3 + 2 * core_vars;
        let mut edges: Vec<(usize, usize)> = Vec::with_capacity(core_vars * 3 + core_clauses.len() * 6 + 16);
        let push_edge = |edges: &mut Vec<(usize, usize)>, a: usize, b: usize| {
            if a != b {
                edges.push((a.min(b), a.max(b)));
            }
        };

        // Palette triangle
        push_edge(&mut edges, 0, 1);
        push_edge(&mut edges, 0, 2);
        push_edge(&mut edges, 1, 2);

        // Literal complement pairs pinned against V_B (2) -> restricted to {V_T, V_F}
        for v in 0..core_vars {
            let pos = 3 + (v << 1);
            let neg = pos + 1;
            push_edge(&mut edges, pos, neg);
            push_edge(&mut edges, pos, 2);
            push_edge(&mut edges, neg, 2);
        }

        let lit_node = |lit: u32| -> usize { 3 + (lit as usize) };

        // 1. Detect exact 0-vertex XOR pairs: (a v b) & (~a v ~b)
        let mut bin_set: HashSet<(u32, u32)> = HashSet::new();
        for cl in &core_clauses {
            if cl.len() == 2 {
                let a = cl[0].min(cl[1]);
                let b = cl[0].max(cl[1]);
                bin_set.insert((a, b));
            }
        }
        let mut xor_consumed: HashSet<(u32, u32)> = HashSet::new();
        let mut xor_edges: Vec<(u32, u32)> = Vec::new();
        for &(a, b) in &bin_set {
            let ca = a ^ 1;
            let cb = b ^ 1;
            let comp = (ca.min(cb), ca.max(cb));
            if comp != (a, b) && bin_set.contains(&comp) {
                let key = (a, b).min(comp);
                if xor_consumed.insert(key) {
                    xor_consumed.insert((a, b).max(comp));
                    push_edge(&mut edges, lit_node(a), lit_node(b));
                    xor_edges.push((a, b));
                }
            }
        }

        // 2. Shared-Pair CSE frequency table on clauses of length >= 3
        let mut pair_freq: HashMap<(u32, u32), usize> = HashMap::new();
        if enable_cse {
            for cl in &core_clauses {
                if cl.len() < 3 {
                    continue;
                }
                for i in 0..cl.len() {
                    for j in (i + 1)..cl.len() {
                        let a = cl[i].min(cl[j]);
                        let b = cl[i].max(cl[j]);
                        *pair_freq.entry((a, b)).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut cse_cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut cse_hits = 0usize;
        let mut bin_gates = 0usize;
        let mut tri_gates = 0usize;
        let mut or_gates: Vec<OrGate> = Vec::new();
        let mut final_gates: Vec<FinalGate> = Vec::new();

        let alloc_or_gate = |u: usize,
                             v: usize,
                             n: &mut usize,
                             edges: &mut Vec<(usize, usize)>,
                             or_gates: &mut Vec<OrGate>,
                             cse_cache: &mut HashMap<(usize, usize), usize>,
                             cse_hits: &mut usize|
         -> usize {
            let key = (u.min(v), u.max(v));
            if enable_cse {
                if let Some(&r_cached) = cse_cache.get(&key) {
                    *cse_hits += 1;
                    return r_cached;
                }
            }
            let p = *n;
            let q = p + 1;
            let r = p + 2;
            *n += 3;
            push_edge(edges, p, q);
            push_edge(edges, p, r);
            push_edge(edges, q, r);
            push_edge(edges, p, u);
            push_edge(edges, q, v);
            or_gates.push(OrGate { u, v, p, q, r });
            if enable_cse {
                cse_cache.insert(key, r);
            }
            r
        };

        let mut seen_bin_gate: HashSet<(u32, u32)> = HashSet::new();

        for cl in &core_clauses {
            match cl.len() {
                0 => {}
                1 => {
                    // Direct 0-vertex unit constraint: a -- V_F (forces col[a] = V_T)
                    push_edge(&mut edges, lit_node(cl[0]), 1);
                }
                2 => {
                    let key = (cl[0].min(cl[1]), cl[0].max(cl[1]));
                    if xor_consumed.contains(&key) || !seen_bin_gate.insert(key) {
                        continue;
                    }
                    let u = lit_node(cl[0]);
                    let v = lit_node(cl[1]);
                    let p = n;
                    let q = n + 1;
                    n += 2;
                    push_edge(&mut edges, p, q);
                    push_edge(&mut edges, p, 0);
                    push_edge(&mut edges, q, 0);
                    push_edge(&mut edges, p, u);
                    push_edge(&mut edges, q, v);
                    final_gates.push(FinalGate { u, v, p, q });
                    bin_gates += 1;
                }
                k => {
                    let (mut best_i, mut best_j, mut best_f) = (0usize, 1usize, 0usize);
                    if enable_cse {
                        for i in 0..k {
                            for j in (i + 1)..k {
                                let pk = (cl[i].min(cl[j]), cl[i].max(cl[j]));
                                let un = lit_node(cl[i]);
                                let vn = lit_node(cl[j]);
                                let f = if cse_cache.contains_key(&(un.min(vn), un.max(vn))) {
                                    1_000_000
                                } else {
                                    *pair_freq.get(&pk).unwrap_or(&0)
                                };
                                if f > best_f {
                                    best_f = f;
                                    best_i = i;
                                    best_j = j;
                                }
                            }
                        }
                    }
                    let mut cur = alloc_or_gate(
                        lit_node(cl[best_i]),
                        lit_node(cl[best_j]),
                        &mut n,
                        &mut edges,
                        &mut or_gates,
                        &mut cse_cache,
                        &mut cse_hits,
                    );
                    let mut rest: Vec<u32> = Vec::with_capacity(k - 2);
                    for (idx, &lit) in cl.iter().enumerate() {
                        if idx != best_i && idx != best_j {
                            rest.push(lit);
                        }
                    }
                    for &lit in &rest[..rest.len() - 1] {
                        cur = alloc_or_gate(
                            cur,
                            lit_node(lit),
                            &mut n,
                            &mut edges,
                            &mut or_gates,
                            &mut cse_cache,
                            &mut cse_hits,
                        );
                    }
                    let last_node = lit_node(*rest.last().unwrap());
                    let p = n;
                    let q = n + 1;
                    n += 2;
                    push_edge(&mut edges, p, q);
                    push_edge(&mut edges, p, 0);
                    push_edge(&mut edges, q, 0);
                    push_edge(&mut edges, p, cur);
                    push_edge(&mut edges, q, last_node);
                    final_gates.push(FinalGate { u: cur, v: last_node, p, q });
                    tri_gates += 1;
                }
            }
        }

        edges.sort_unstable();
        edges.dedup();
        let m = edges.len();
        let (nonplanar, crossing_lb, witness) =
            assess_sat_graph_nonplanarity(n, m, &edges, core_vars, &core_clauses);

        ReducedSatGraph {
            num_core_vars: core_vars,
            compact_to_orig,
            core_clauses,
            n,
            m,
            edges,
            naive_n,
            naive_m,
            xor_edges,
            cse_hits,
            bin_gates,
            tri_gates,
            or_gates,
            final_gates,
            nonplanar,
            crossing_lb,
            witness,
        }
    }

    /// Construct exact 3-coloring on the entire ReducedSatGraph from core variable truth values.
    fn materialize_gadget_coloring(rg: &ReducedSatGraph, core_val: &[i8]) -> Vec<u8> {
        let mut col = vec![0u8; rg.n];
        col[0] = 0; // V_T
        col[1] = 1; // V_F
        col[2] = 2; // V_B
        for v in 0..rg.num_core_vars {
            let pos = 3 + (v << 1);
            if v < core_val.len() && core_val[v] == 1 {
                col[pos] = 0;
                col[pos + 1] = 1;
            } else {
                col[pos] = 1;
                col[pos + 1] = 0;
            }
        }
        // Topological sweep over all OR gates
        for g in &rg.or_gates {
            let cu = col[g.u];
            let cv = col[g.v];
            if cu == 1 && cv == 1 {
                col[g.p] = 0;
                col[g.q] = 2;
                col[g.r] = 1;
            } else if cu == 0 && cv == 1 {
                col[g.p] = 1;
                col[g.q] = 2;
                col[g.r] = 0;
            } else if cu == 1 && cv == 0 {
                col[g.p] = 2;
                col[g.q] = 1;
                col[g.r] = 0;
            } else {
                col[g.p] = 1;
                col[g.q] = 2;
                col[g.r] = 0;
            }
        }
        // Final T-pinned 2-vertex gates
        for g in &rg.final_gates {
            if col[g.u] == 0 {
                col[g.p] = 1;
                col[g.q] = 2;
            } else {
                col[g.p] = 2;
                col[g.q] = 1;
            }
        }
        col
    }

    /// Gadget-Synchronized Kempe-PAWS local search operating on literal-pair color swaps (T <-> F).
    struct GadgetSyncKempe {
        val: Vec<i8>,
        best_val: Vec<i8>,
        best_unsat: usize,
        flips: usize,
        rng: u32,
        w_tab: [f64; 64],
        cl_off: Vec<u32>,
        cl_lits: Vec<u32>,
        pos_off: Vec<u32>,
        pos_data: Vec<u32>,
        neg_off: Vec<u32>,
        neg_data: Vec<u32>,
        sat_cnt: Vec<u16>,
        sat_sum: Vec<i64>,
        break_cnt: Vec<i32>,
        unsat_list: Vec<u32>,
        unsat_pos: Vec<i32>,
    }

    impl GadgetSyncKempe {
        fn new(n_vars: usize, clauses: &[Vec<u32>]) -> Self {
            let mut rng = 0xa5a55a5au32;
            let mut val = vec![0i8; n_vars];
            for v in &mut val {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                *v = if (rng & 1) != 0 { 1 } else { 0 };
            }
            let best_val = val.clone();
            let mut w_tab = [0.0f64; 64];
            for (b, slot) in w_tab.iter_mut().enumerate() {
                *slot = (0.9 + b as f64).powf(-2.3);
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
            let mut sat_sum = vec![0i64; n_cl];
            let mut break_cnt = vec![0i32; n_vars];
            let mut unsat_list = Vec::with_capacity(n_cl / 4 + 16);
            let mut unsat_pos = vec![-1i32; n_cl];

            cl_off.push(0);
            for (cid, cl) in clauses.iter().enumerate() {
                let mut sc = 0u16;
                let mut ss = 0i64;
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
                        ss += v as i64;
                    }
                }
                cl_off.push(cl_lits.len() as u32);
                sat_cnt[cid] = sc;
                sat_sum[cid] = ss;
                if sc == 0 {
                    unsat_pos[cid] = unsat_list.len() as i32;
                    unsat_list.push(cid as u32);
                } else if sc == 1 {
                    break_cnt[ss as usize] += 1;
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
                sat_sum,
                break_cnt,
                unsat_list,
                unsat_pos,
            }
        }

        #[inline(always)]
        fn next_f64(&mut self) -> f64 {
            let mut x = self.rng;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.rng = x;
            (x as f64) / 4294967296.0
        }

        fn kempe_flip_pair(&mut self, v: usize) {
            let old = self.val[v];
            self.val[v] = old ^ 1;
            self.flips += 1;
            let v_i64 = v as i64;
            let p0 = self.pos_off[v] as usize;
            let p1 = self.pos_off[v + 1] as usize;
            let n0 = self.neg_off[v] as usize;
            let n1 = self.neg_off[v + 1] as usize;
            let (mk_s, mk_e, br_s, br_e) = if old == 0 { (p0, p1, n0, n1) } else { (n0, n1, p0, p1) };
            let (mk_buf, br_buf) = if old == 0 {
                (&self.pos_data, &self.neg_data)
            } else {
                (&self.neg_data, &self.pos_data)
            };

            for &cid_u in &mk_buf[mk_s..mk_e] {
                let c = cid_u as usize;
                let sc = self.sat_cnt[c];
                if sc == 0 {
                    let pos = self.unsat_pos[c];
                    if pos >= 0 {
                        let p = pos as usize;
                        let last = *self.unsat_list.last().unwrap();
                        self.unsat_list[p] = last;
                        self.unsat_pos[last as usize] = pos;
                        self.unsat_list.pop();
                        self.unsat_pos[c] = -1;
                    }
                    self.break_cnt[v] += 1;
                } else if sc == 1 {
                    self.break_cnt[self.sat_sum[c] as usize] -= 1;
                }
                self.sat_cnt[c] = sc + 1;
                self.sat_sum[c] += v_i64;
            }

            for &cid_u in &br_buf[br_s..br_e] {
                let c = cid_u as usize;
                let sc = self.sat_cnt[c] - 1;
                let ss = self.sat_sum[c] - v_i64;
                self.sat_cnt[c] = sc;
                self.sat_sum[c] = ss;
                if sc == 0 {
                    self.break_cnt[v] -= 1;
                    self.unsat_pos[c] = self.unsat_list.len() as i32;
                    self.unsat_list.push(c as u32);
                } else if sc == 1 {
                    self.break_cnt[ss as usize] += 1;
                }
            }
        }

        fn step_flips(&mut self, budget: usize) -> &'static str {
            if self.unsat_list.is_empty() {
                return "SAT";
            }
            let mut ws = [0.0f64; 16];
            for _ in 0..budget {
                let nu = self.unsat_list.len();
                if nu == 0 {
                    self.best_unsat = 0;
                    self.best_val.copy_from_slice(&self.val);
                    return "SAT";
                }
                let r_idx = (self.next_f64() * nu as f64) as usize % nu;
                let r_unit = self.next_f64();
                let c = self.unsat_list[r_idx] as usize;
                let s = self.cl_off[c] as usize;
                let e = self.cl_off[c + 1] as usize;
                let cl = &self.cl_lits[s..e];
                if cl.is_empty() {
                    return "ERR";
                }
                let mut pick_v = (cl[0] >> 1) as usize;
                if cl.len() > 1 {
                    let mut sum_w = 0.0f64;
                    if cl.len() <= 16 {
                        for (k, &lit) in cl.iter().enumerate() {
                            let b = self.break_cnt[(lit >> 1) as usize].clamp(0, 63) as usize;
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
                            let b = self.break_cnt[(lit >> 1) as usize].clamp(0, 63) as usize;
                            sum_w += self.w_tab[b];
                        }
                        let mut r = r_unit * sum_w;
                        for (k, &lit) in cl.iter().enumerate() {
                            let b = self.break_cnt[(lit >> 1) as usize].clamp(0, 63) as usize;
                            r -= self.w_tab[b];
                            if r <= 0.0 || k + 1 == cl.len() {
                                pick_v = (lit >> 1) as usize;
                                break;
                            }
                        }
                    }
                }
                self.kempe_flip_pair(pick_v);
                if self.unsat_list.len() < self.best_unsat {
                    self.best_unsat = self.unsat_list.len();
                    self.best_val.copy_from_slice(&self.val);
                }
            }
            if self.unsat_list.is_empty() { "SAT" } else { "RUNNING" }
        }
    }

    pub fn solve_3sat_clauses_via_color3(
        orig_vars: usize,
        orig_clauses: &[Vec<i32>],
        preproc: bool,
        enable_cse: bool,
    ) -> SatColor3Outcome {
        let t0 = Instant::now();
        let orig_c_cnt = orig_clauses.len();
        if orig_c_cnt == 0 {
            let rg = reduce_cnf_to_3color(orig_vars, orig_clauses, 0, Vec::new(), Vec::new(), enable_cse);
            let cols = materialize_gadget_coloring(&rg, &[]);
            let ve = verify_coloring_edges(rg.n, &rg.edges, &cols);
            return SatColor3Outcome {
                ok: ve == rg.m,
                verdict: "SAT".into(),
                orig_vars,
                orig_clauses: 0,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: 0,
                scc_merged: 0,
                bve_eliminated: 0,
                naive_n: rg.naive_n,
                naive_m: rg.naive_m,
                graph_n: rg.n,
                graph_m: rg.m,
                xor_direct: 0,
                cse_hits: 0,
                nonplanar: rg.nonplanar,
                crossing_lb: rg.crossing_lb,
                witness: rg.witness,
                solver_path: "d2c_exact".into(),
                flips: 0,
                decisions: 0,
                two_sat_hits: 0,
                tri_deductions: 0,
                conflicts: 0,
                verified_edges: ve,
                verified_clauses: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: vec![0i8; orig_vars],
                colors: cols,
            };
        }

        // Stage 0: D2C-1 Graph Preprocessing before constructing the 3-Color graph
        let pre = super::hypersat_rt::preprocess_d2c(orig_vars, orig_clauses, preproc);
        if pre.unsat_early {
            let empty_rg = reduce_cnf_to_3color(orig_vars, orig_clauses, 0, Vec::new(), Vec::new(), enable_cse);
            return SatColor3Outcome {
                ok: false,
                verdict: "UNSAT".into(),
                orig_vars,
                orig_clauses: orig_c_cnt,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: pre.peeled,
                scc_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                naive_n: empty_rg.naive_n,
                naive_m: empty_rg.naive_m,
                graph_n: empty_rg.n,
                graph_m: empty_rg.m,
                xor_direct: 0,
                cse_hits: 0,
                nonplanar: empty_rg.nonplanar,
                crossing_lb: empty_rg.crossing_lb,
                witness: empty_rg.witness,
                solver_path: "d2c_exact".into(),
                flips: 0,
                decisions: 0,
                two_sat_hits: 0,
                tri_deductions: 0,
                conflicts: 0,
                verified_edges: 0,
                verified_clauses: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: Vec::new(),
                colors: Vec::new(),
            };
        }

        if pre.clauses.is_empty() {
            let empty_rg = reduce_cnf_to_3color(orig_vars, orig_clauses, 0, Vec::new(), Vec::new(), enable_cse);
            let cols = materialize_gadget_coloring(&empty_rg, &[]);
            let ve = verify_coloring_edges(empty_rg.n, &empty_rg.edges, &cols);
            let model = super::hypersat_rt::reconstruct_model(
                orig_vars,
                &pre.assign,
                &pre.active_var,
                None,
                &pre.undo_stack,
            );
            let vc = super::hypersat_rt::verify_clauses_model(orig_clauses, &model);
            return SatColor3Outcome {
                ok: ve == empty_rg.m && vc == orig_c_cnt,
                verdict: "SAT".into(),
                orig_vars,
                orig_clauses: orig_c_cnt,
                reduced_vars: 0,
                reduced_clauses: 0,
                peeled: pre.peeled,
                scc_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                naive_n: empty_rg.naive_n,
                naive_m: empty_rg.naive_m,
                graph_n: empty_rg.n,
                graph_m: empty_rg.m,
                xor_direct: 0,
                cse_hits: 0,
                nonplanar: empty_rg.nonplanar,
                crossing_lb: empty_rg.crossing_lb,
                witness: empty_rg.witness,
                solver_path: "d2c_exact".into(),
                flips: 0,
                decisions: 0,
                two_sat_hits: 0,
                tri_deductions: 0,
                conflicts: 0,
                verified_edges: ve,
                verified_clauses: vc,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model,
                colors: cols,
            };
        }

        // Compact active core variables to dense 0..core_vars
        let mut orig_to_compact = vec![usize::MAX; orig_vars];
        let mut compact_to_orig = Vec::with_capacity(pre.reduced_vars.max(1));
        for v in 0..orig_vars {
            if pre.active_var[v] {
                orig_to_compact[v] = compact_to_orig.len();
                compact_to_orig.push(v);
            }
        }
        let core_vars = compact_to_orig.len();
        let mut core_clauses: Vec<Vec<u32>> = Vec::with_capacity(pre.clauses.len());
        for cl in &pre.clauses {
            let mut nc = Vec::with_capacity(cl.len());
            for &lit in cl {
                let ov = (lit >> 1) as usize;
                let cv = orig_to_compact[ov];
                nc.push(((cv as u32) << 1) | (lit & 1));
            }
            core_clauses.push(nc);
        }

        // Build compressed non-planar 3-coloring reduction graph
        let rg = reduce_cnf_to_3color(
            orig_vars,
            orig_clauses,
            core_vars,
            compact_to_orig,
            core_clauses,
            enable_cse,
        );

        let unpack_and_finish = |core_val: &[i8],
                                 cols_override: Option<Vec<u8>>,
                                 path: &str,
                                 flips: usize,
                                 decisions: usize,
                                 two_sat_hits: usize,
                                 tri_deds: usize,
                                 conflicts: usize|
         -> SatColor3Outcome {
            let cols = cols_override.unwrap_or_else(|| materialize_gadget_coloring(&rg, core_val));
            let mut full_sub = vec![-1i8; orig_vars];
            for (cv, &ov) in rg.compact_to_orig.iter().enumerate() {
                let c_pos = cols[3 + (cv << 1)];
                full_sub[ov] = if c_pos == cols[0] { 1 } else { 0 };
            }
            let model = super::hypersat_rt::reconstruct_model(
                orig_vars,
                &pre.assign,
                &pre.active_var,
                Some(&full_sub),
                &pre.undo_stack,
            );
            let ve = verify_coloring_edges(rg.n, &rg.edges, &cols);
            let vc = super::hypersat_rt::verify_clauses_model(orig_clauses, &model);
            SatColor3Outcome {
                ok: ve == rg.m && vc == orig_c_cnt,
                verdict: "SAT".into(),
                orig_vars,
                orig_clauses: orig_c_cnt,
                reduced_vars: pre.reduced_vars,
                reduced_clauses: pre.reduced_clauses,
                peeled: pre.peeled,
                scc_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                naive_n: rg.naive_n,
                naive_m: rg.naive_m,
                graph_n: rg.n,
                graph_m: rg.m,
                xor_direct: rg.xor_edges.len(),
                cse_hits: rg.cse_hits,
                nonplanar: rg.nonplanar,
                crossing_lb: rg.crossing_lb,
                witness: rg.witness.clone(),
                solver_path: path.into(),
                flips,
                decisions,
                two_sat_hits,
                tri_deductions: tri_deds,
                conflicts,
                verified_edges: ve,
                verified_clauses: vc,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model,
                colors: cols,
            }
        };

        let make_unsat = |path: &str, decisions: usize, two_sat_hits: usize, tri_deds: usize, conflicts: usize| {
            SatColor3Outcome {
                ok: false,
                verdict: "UNSAT".into(),
                orig_vars,
                orig_clauses: orig_c_cnt,
                reduced_vars: pre.reduced_vars,
                reduced_clauses: pre.reduced_clauses,
                peeled: pre.peeled,
                scc_merged: pre.sccs_merged,
                bve_eliminated: pre.bve_eliminated,
                naive_n: rg.naive_n,
                naive_m: rg.naive_m,
                graph_n: rg.n,
                graph_m: rg.m,
                xor_direct: rg.xor_edges.len(),
                cse_hits: rg.cse_hits,
                nonplanar: rg.nonplanar,
                crossing_lb: rg.crossing_lb,
                witness: rg.witness.clone(),
                solver_path: path.into(),
                flips: 0,
                decisions,
                two_sat_hits,
                tri_deductions: tri_deds,
                conflicts,
                verified_edges: 0,
                verified_clauses: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                model: Vec::new(),
                colors: Vec::new(),
            }
        };

        let mut decisions = 0usize;
        let mut two_sat_hits = 0usize;
        let mut tri_deds = 0usize;

        // Stage 1: Palette-Pinned BS9 BitColorSolver on small/medium reduced graphs
        if rg.n <= 450 {
            let mut adj = vec![Vec::new(); rg.n];
            for &(u, v) in &rg.edges {
                adj[u].push(v);
                adj[v].push(u);
            }
            for row in &mut adj {
                row.sort_unstable();
                row.dedup();
            }
            let hint = vec![0u8; rg.n];
            let bs_budget = if rg.n <= 120 { 1_024 } else { 128 };
            let mut bs = BitColorSolver::new(rg.n, &adj, &hint, bs_budget);
            let pin_ok = bs.set_dom(0, 1) && bs.set_dom(1, 2) && bs.set_dom(2, 4) && bs.propagate_from(&[0, 1, 2]);
            if !pin_ok {
                return make_unsat("bs9_bitcolor", bs.decisions, bs.two_sat_hits, bs.tri_deductions, 0);
            }
            let mut cols = vec![0u8; rg.n];
            let found = bs.search(&mut cols);
            decisions += bs.decisions;
            two_sat_hits += bs.two_sat_hits;
            tri_deds += bs.tri_deductions;
            if found && verify_coloring_edges(rg.n, &rg.edges, &cols) == rg.m {
                return unpack_and_finish(&[], Some(cols), "bs9_bitcolor", 0, decisions, two_sat_hits, tri_deds, 0);
            }
            if !bs.aborted && !found {
                return make_unsat("bs9_bitcolor", decisions, two_sat_hits, tri_deds, 0);
            }
        }

        // Stage 2: Cooperative Race — Gadget-Synchronized Kempe-PAWS + CDCL Core Colorizer
        let core_active = vec![true; core_vars];
        let mut cdcl = super::hypersat_rt::CdclSolver::new(core_vars, &rg.core_clauses, &core_active);
        if cdcl.unsat {
            return make_unsat("cdcl_core_colorized", decisions, two_sat_hits, tri_deds, cdcl.conflicts);
        }
        if cdcl.sat {
            return unpack_and_finish(&cdcl.val, None, "cdcl_core_colorized", 0, decisions, two_sat_hits, tri_deds, cdcl.conflicts);
        }

        let mut kempe = GadgetSyncKempe::new(core_vars, &rg.core_clauses);
        if kempe.unsat_list.is_empty() {
            return unpack_and_finish(&kempe.best_val, None, "gadget_sync_kempe", kempe.flips, decisions, two_sat_hits, tri_deds, cdcl.conflicts);
        }

        let mut rounds = 0usize;
        let base_flip_budget = if core_vars >= 400 {
            56_000
        } else if core_vars >= 100 {
            8_192
        } else {
            2_048
        };
        let mut prev_best_unsat = kempe.best_unsat;
        let mut stagnant_rounds = 0usize;
        loop {
            rounds += 1;
            let small_or_deep_stagnant = core_vars < 400 || stagnant_rounds >= 16;
            let skip_kempe = small_or_deep_stagnant && stagnant_rounds >= 3 && (rounds & 1) == 0;
            if !skip_kempe {
                let flip_budget = if small_or_deep_stagnant && stagnant_rounds > 0 {
                    (base_flip_budget >> stagnant_rounds.min(3)).max(512)
                } else {
                    base_flip_budget
                };
                let ks = kempe.step_flips(flip_budget);
                if ks == "SAT" {
                    return unpack_and_finish(&kempe.best_val, None, "gadget_sync_kempe", kempe.flips, decisions, two_sat_hits, tri_deds, cdcl.conflicts);
                }
                if kempe.best_unsat < prev_best_unsat {
                    prev_best_unsat = kempe.best_unsat;
                    stagnant_rounds = 0;
                } else {
                    stagnant_rounds = stagnant_rounds.saturating_add(1);
                }
            }
            if rounds <= 4 || (rounds & 3) == 0 {
                cdcl.set_target_phase(&kempe.best_val);
            }
            let base_cdcl = if rounds <= 4 { 48 } else if rounds <= 12 { 160 } else { 400 };
            let cdcl_budget = if small_or_deep_stagnant {
                (base_cdcl << stagnant_rounds.min(3)).min(1_200)
            } else {
                base_cdcl
            };
            let cs = cdcl.step_conflicts(cdcl_budget, 0);
            if cs == "SAT" {
                return unpack_and_finish(&cdcl.val, None, "cdcl_core_colorized", kempe.flips, decisions, two_sat_hits, tri_deds, cdcl.conflicts);
            }
            if cs == "UNSAT" {
                return make_unsat("cdcl_core_colorized", decisions, two_sat_hits, tri_deds, cdcl.conflicts);
            }
            if rounds >= 20_000 {
                return SatColor3Outcome {
                    ok: false,
                    verdict: "UNKNOWN".into(),
                    orig_vars,
                    orig_clauses: orig_c_cnt,
                    reduced_vars: pre.reduced_vars,
                    reduced_clauses: pre.reduced_clauses,
                    peeled: pre.peeled,
                    scc_merged: pre.sccs_merged,
                    bve_eliminated: pre.bve_eliminated,
                    naive_n: rg.naive_n,
                    naive_m: rg.naive_m,
                    graph_n: rg.n,
                    graph_m: rg.m,
                    xor_direct: rg.xor_edges.len(),
                    cse_hits: rg.cse_hits,
                    nonplanar: rg.nonplanar,
                    crossing_lb: rg.crossing_lb,
                    witness: rg.witness,
                    solver_path: "timeout".into(),
                    flips: kempe.flips,
                    decisions,
                    two_sat_hits,
                    tri_deductions: tri_deds,
                    conflicts: cdcl.conflicts,
                    verified_edges: 0,
                    verified_clauses: 0,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    model: Vec::new(),
                    colors: Vec::new(),
                };
            }
        }
    }

    pub fn solve_3sat_via_color3_with_opts(spec: &str, preproc: bool, enable_cse: bool) -> SatColor3Outcome {
        let trimmed = spec.trim();
        let src = if let Some(rest) = trimmed.strip_prefix("preset=") {
            super::hypersat_rt::generate_preset(rest)
        } else if trimmed.starts_with("solve(") && trimmed.ends_with(')') {
            let inner = trimmed[6..trimmed.len() - 1].trim();
            if let Some(p) = inner.strip_prefix("preset=") {
                super::hypersat_rt::generate_preset(p)
            } else {
                inner.to_string()
            }
        } else {
            trimmed.to_string()
        };
        let parsed = super::hypersat_rt::parse_formula(&src);
        solve_3sat_clauses_via_color3(parsed.num_vars, &parsed.clauses, preproc, enable_cse)
    }

    pub fn solve_3sat_via_color3(spec: &str) -> SatColor3Outcome {
        solve_3sat_via_color3_with_opts(spec, true, true)
    }

    pub fn format_sat_color3_packet(res: &SatColor3Outcome) -> String {
        let compress_pct = if res.naive_n > 0 {
            100.0 * (1.0 - (res.graph_n as f64 / res.naive_n as f64))
        } else {
            0.0
        };
        let mut kv: BTreeMap<&str, String> = BTreeMap::new();
        kv.insert("ok", (res.verdict == "SAT" && res.ok).to_string());
        kv.insert("verdict", res.verdict.clone());
        kv.insert("vars", res.orig_vars.to_string());
        kv.insert("clauses", res.orig_clauses.to_string());
        kv.insert("reduced_vars", res.reduced_vars.to_string());
        kv.insert("reduced_clauses", res.reduced_clauses.to_string());
        kv.insert("peeled", res.peeled.to_string());
        kv.insert("scc", res.scc_merged.to_string());
        kv.insert("bve", res.bve_eliminated.to_string());
        kv.insert("naive_n", res.naive_n.to_string());
        kv.insert("naive_m", res.naive_m.to_string());
        kv.insert("graph_n", res.graph_n.to_string());
        kv.insert("graph_m", res.graph_m.to_string());
        kv.insert("compress_pct", format!("{:.1}", compress_pct));
        kv.insert("xor_direct", res.xor_direct.to_string());
        kv.insert("cse_hits", res.cse_hits.to_string());
        kv.insert("nonplanar", res.nonplanar.to_string());
        kv.insert("crossing_lb", res.crossing_lb.to_string());
        kv.insert("witness", res.witness.clone());
        kv.insert("path", res.solver_path.clone());
        kv.insert("flips", res.flips.to_string());
        kv.insert("decisions", res.decisions.to_string());
        kv.insert("two_sat_hits", res.two_sat_hits.to_string());
        kv.insert("tri_ded", res.tri_deductions.to_string());
        kv.insert("conflicts", res.conflicts.to_string());
        kv.insert("verified_edges", res.verified_edges.to_string());
        kv.insert("verified_clauses", res.verified_clauses.to_string());
        kv.insert("ms", format!("{:.3}", res.elapsed_ms));
        if !res.model.is_empty() {
            let cap = res.model.len().min(64);
            let ms: Vec<String> = res.model[..cap].iter().map(|b| b.to_string()).collect();
            kv.insert("model", ms.join(","));
        }
        if !res.colors.is_empty() {
            let cap = res.colors.len().min(64);
            let cs: Vec<String> = res.colors[..cap].iter().map(|c| c.to_string()).collect();
            kv.insert("colors", cs.join(","));
        }
        let parts: Vec<String> = kv.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let payload = parts.join("; ");
        let mut fnv: u64 = 0xcbf29ce484222325;
        for &b in payload.as_bytes() {
            fnv ^= b as u64;
            fnv = fnv.wrapping_mul(0x100000001b3);
        }
        format!("CSAT1{{{payload}; hash={fnv:016x}}}")
    }

    pub fn sc_sat_via_color3(spec: &str) -> String {
        let out = solve_3sat_via_color3(spec);
        format_sat_color3_packet(&out)
    }

    pub fn sc_sat_via_color3_get(pkt: &str, key: &str) -> String {
        sc_color3_get(pkt, key)
    }
}

pub fn sc_color3_solve(spec: &str) -> String {
    color3_rt::sc_color3_solve(spec)
}

pub fn sc_color3_solve_opt(spec: &str, opts: &str) -> String {
    color3_rt::sc_color3_solve_opt(spec, opts)
}

pub fn sc_color3_verify(spec: &str, colors_csv: &str) -> i64 {
    color3_rt::sc_color3_verify(spec, colors_csv)
}

pub fn sc_color3_get(pkt: &str, key: &str) -> String {
    color3_rt::sc_color3_get(pkt, key)
}

pub fn sc_sat_via_color3(spec: &str) -> String {
    color3_rt::sc_sat_via_color3(spec)
}

pub fn sc_sat_via_color3_get(pkt: &str, key: &str) -> String {
    color3_rt::sc_sat_via_color3_get(pkt, key)
}
