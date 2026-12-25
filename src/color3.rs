//! Native Chromatix-OMEGA Non-Planar Graph 3-Coloring Engine for stackC.

pub use crate::sae::color3_rt::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chromasat_satbench_and_graph_presets() {
        for preset in ["rand150", "xor120", "sym"] {
            let cs = solve_3sat_via_color3(&format!("preset={}", preset));
            assert_eq!(cs.verdict, "SAT", "preset={}", preset);
            assert!(cs.ok, "preset={}", preset);
            assert_eq!(cs.verified_edges, cs.graph_m, "preset={}", preset);
            assert_eq!(cs.verified_clauses, cs.orig_clauses, "preset={}", preset);
        }
        let php = solve_3sat_via_color3("preset=php6");
        assert_eq!(php.verdict, "UNSAT");
        let k4 = solve_3sat_via_color3("preset=k4_unsat");
        assert_eq!(k4.verdict, "UNSAT");

        let k4_edges = vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let k4_g = solve_3color_edges(4, &k4_edges);
        assert_eq!(k4_g.verdict, "UNSAT");
        assert!(!k4_g.ok);

        let k33_edges = vec![(0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5)];
        let k33_g = solve_3color_edges(6, &k33_edges);
        assert_eq!(k33_g.verdict, "COLORABLE");
        assert!(k33_g.ok);
        assert_eq!(k33_g.verified_edges, 9);
    }

    #[test]
    fn test_poly4_swar_edge_verifier_exact_parity() {
        let colors = vec![0u8, 1, 2, 0, 1, 2, 3, 255];
        let mut all_edges = vec![
            (0, 1), (1, 2), (2, 0), // valid
            (0, 3), (1, 4), (2, 5), // monochromatic conflicts
            (0, 6), (6, 7), (2, 2), // uncolored + self-loop
            (1, 99),                // out-of-bounds
        ];
        while all_edges.len() < 70 {
            let k = all_edges.len();
            all_edges.push((k % 6, (k + 1 + (k % 2)) % 8));
        }

        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 65, all_edges.len()] {
            let slice = &all_edges[..len];
            let (sw_ok, sw_conf, sw_inv) = verify_coloring_edges_poly4_swar(8, slice, &colors);
            let mut ref_ok = 0usize;
            let mut ref_conf = 0usize;
            let mut ref_inv = 0usize;
            for &(u, v) in slice {
                if u < 8 && v < 8 && u != v && colors[u] < 3 && colors[v] < 3 {
                    if colors[u] == colors[v] {
                        ref_conf += 1;
                    } else {
                        ref_ok += 1;
                    }
                } else {
                    ref_inv += 1;
                }
            }
            assert_eq!((sw_ok, sw_conf, sw_inv), (ref_ok, ref_conf, ref_inv), "len={}", len);
            assert_eq!(sw_ok + sw_conf + sw_inv, len, "len={}", len);
            assert_eq!(verify_coloring_edges(8, slice, &colors), ref_ok);
        }

        // Cross-check crate::poly_swar directly on 16 packed edges
        let mut pairs = 0u64;
        for lane in 0..16usize {
            let (u, v) = all_edges[lane];
            let a = if u < 8 && v < 8 && u != v && colors[u] < 3 { (colors[u] + 1) as u64 } else { 0 };
            let b = if u < 8 && v < 8 && u != v && colors[v] < 3 { (colors[v] + 1) as u64 } else { 0 };
            pairs |= ((a << 2) | b) << (lane * 4);
        }
        let cheb = crate::poly_swar::poly4_cheb_enc16(pairs);
        let conf = crate::poly_swar::poly4_conflict_mask16(cheb);
        let bnd = crate::poly_swar::poly4_boundary_mask16(cheb);
        assert_eq!(16 - (conf | bnd).count_ones() as usize, verify_coloring_edges_poly4_swar(8, &all_edges[..16], &colors).0);
        assert_eq!(conf.count_ones() as usize, verify_coloring_edges_poly4_swar(8, &all_edges[..16], &colors).1);
    }
}
