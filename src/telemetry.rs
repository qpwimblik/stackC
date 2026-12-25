//! Compact AI-first telemetry and diagnostic formatting for stackC.

use std::collections::HashMap;

use crate::components::ComponentResolution;
pub use crate::diag::{escape_json, DiagFormat, Diagnostic};

#[derive(Debug, Clone)]
pub struct DagEdge {
    pub lane: String,
    pub mode: String,
    pub sym: String,
}

#[derive(Debug, Clone)]
pub struct ParGraphInfo {
    pub line: usize,
    pub kind: String, // "par" | "spawn_join" | "par_over"
    pub lanes: usize,
    pub locks: usize,
    pub race_free: bool,
    pub edges: Vec<DagEdge>,
}

#[derive(Debug, Clone)]
pub struct MemSlotInfo {
    pub name: String,
    pub ptype: String,
    pub bytes: usize,
    pub in_cache: bool,
    pub region: usize,
}

#[derive(Debug, Clone)]
pub struct CacheSlotInfo {
    pub name: String,
    pub ptype: String,
    pub bytes: usize,
    pub slot: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CompileReport {
    pub ok: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub mem_peak: usize,
    pub mem_cap: usize,
    pub cache_peak: usize,
    pub cache_cap: usize,
    pub call_peak: usize,
    pub call_cap: usize,
    pub icache_b: usize,
    pub saved_icache_b: usize,
    pub saved_call_b: usize,
    pub pruned_fns: usize,
    pub loaded_fns: usize,
    pub par_lanes: usize,
    pub locks: usize,
    pub pipe_util: f64,
    pub gpu_kernels: usize,
    pub simd_ops: usize,
    pub fma_ops: usize,
    pub warp_eff: f64,
    pub opt_folded: usize,
    pub opt_fma_fused: usize,
    pub opt_strength_red: usize,
    pub opt_dce_stmts: usize,
    pub bottleneck: String,
    pub component_resolution: Option<ComponentResolution>,
    pub par_graphs: Vec<ParGraphInfo>,
    pub mem_slots: Vec<MemSlotInfo>,
    pub cache_slots: Vec<CacheSlotInfo>,
    pub stacks: Vec<(String, usize, usize, usize, usize)>,
    pub files: usize,
    pub gc_stacks: usize,
    pub gc_auto_reclaims: usize,
    pub gc_saved_bytes: usize,
    pub stack_gc_modes: HashMap<String, String>,
    pub call_mode: String,
    pub var_stack_saved_b: usize,
    pub opt_inlined: usize,
    pub opt_tco: usize,
    pub opt_switches: usize,
}

impl CompileReport {
    pub fn apply_opt_stats(&mut self, opt: &crate::optimizer::OptStats) {
        self.opt_folded = opt.folded_exprs;
        self.opt_fma_fused = opt.fma_fused;
        self.opt_strength_red = opt.strength_reduced;
        self.opt_dce_stmts = opt.dce_stmts;
        self.fma_ops += opt.fma_fused;
        self.pruned_fns += opt.pruned_fns;
        self.opt_inlined = opt.inlined_calls;
        self.opt_tco = self.opt_tco.max(opt.tco_fns);
        self.opt_switches = opt.switches_optimized;
    }

    pub fn summary_json(&self) -> String {
        let mut s = format!(
            "{{\"ok\":{},\"files\":{},\"mem\":[{},{}],\"cache\":[{},{}],\"call\":[{},{}],\"call_mode\":\"{}\",\"saved_call_b\":{},\"var_stack_saved_b\":{},\"icache_b\":{},\"pruned_fns\":{},\"par_lanes\":{},\"locks\":{},\"pipe_util\":{:.2},\"gpu_kernels\":{},\"simd_ops\":{},\"fma_ops\":{},\"warp_eff\":{:.2},\"opt_folded\":{},\"opt_fma\":{},\"opt_strength\":{},\"opt_dce\":{},\"opt_inlined\":{},\"opt_tco\":{},\"opt_switches\":{},\"gc_stacks\":{},\"gc_auto_reclaims\":{},\"gc_saved_b\":{},\"bottleneck\":\"{}\"",
            self.ok,
            self.files,
            self.mem_peak,
            self.mem_cap,
            self.cache_peak,
            self.cache_cap,
            self.call_peak,
            self.call_cap,
            escape_json(&self.call_mode),
            self.saved_call_b,
            self.var_stack_saved_b,
            self.icache_b,
            self.pruned_fns,
            self.par_lanes,
            self.locks,
            self.pipe_util,
            self.gpu_kernels,
            self.simd_ops,
            self.fma_ops,
            self.warp_eff,
            self.opt_folded,
            self.opt_fma_fused,
            self.opt_strength_red,
            self.opt_dce_stmts,
            self.opt_inlined,
            self.opt_tco,
            self.opt_switches,
            self.gc_stacks,
            self.gc_auto_reclaims,
            self.gc_saved_bytes,
            escape_json(&self.bottleneck)
        );
        if !self.stacks.is_empty() {
            let st_entries: Vec<String> = self
                .stacks
                .iter()
                .map(|(nm, mp, mc, cp, cc)| {
                    let gcm = self.stack_gc_modes.get(nm).map(|x| x.as_str()).unwrap_or("off");
                    format!("\"{}\":{{\"mem\":[{},{}],\"cache\":[{},{}],\"gc\":\"{}\"}}", escape_json(nm), mp, mc, cp, cc, escape_json(gcm))
                })
                .collect();
            s.push_str(&format!(",\"stacks\":{{{}}}", st_entries.join(",")));
        }
        s.push('}');
        s
    }
}

pub fn format_diagnostics(report: &CompileReport, fmt: DiagFormat, source: &str) -> String {
    match fmt {
        DiagFormat::Jsonl => {
            let mut lines: Vec<String> = report.diagnostics.iter().map(|d| d.to_json_line()).collect();
            lines.push(report.summary_json());
            lines.join("\n")
        }
        DiagFormat::Line => {
            let errs: Vec<String> = report
                .diagnostics
                .iter()
                .filter(|d| d.lvl == "err")
                .map(|d| format!("{}@{}", d.code, d.ln))
                .collect();
            let warns = report.diagnostics.iter().filter(|d| d.lvl == "warn").count();
            let status = if report.ok {
                "OK".to_string()
            } else {
                format!("ERR({})", errs.join(","))
            };
            let w_part = if warns > 0 {
                format!(" warn={}", warns)
            } else {
                String::new()
            };
            format!(
                "{} mem={}/{} cache={}/{} call={}/{} icache={}B pruned={} par={} locks={} pipe={:.2} gpu={} simd={} fma={} warp={:.2} opt=[fold:{},fma:{},str:{},dce:{}] bn={}{}",
                status,
                report.mem_peak,
                report.mem_cap,
                report.cache_peak,
                report.cache_cap,
                report.call_peak,
                report.call_cap,
                report.icache_b,
                report.pruned_fns,
                report.par_lanes,
                report.locks,
                report.pipe_util,
                report.gpu_kernels,
                report.simd_ops,
                report.fma_ops,
                report.warp_eff,
                report.opt_folded,
                report.opt_fma_fused,
                report.opt_strength_red,
                report.opt_dce_stmts,
                report.bottleneck,
                w_part
            )
        }
        DiagFormat::Human => {
            let src_lines: Vec<&str> = source.lines().collect();
            let mut out = Vec::new();
            let status_lbl = if report.ok { "PASS" } else { "FAIL" };
            out.push(format!("=== stackc Verification: {} ===", status_lbl));
            out.push(format!(
                "  @mem   : {} / {} B ({:.1}%)",
                report.mem_peak,
                report.mem_cap,
                100.0 * report.mem_peak as f64 / (report.mem_cap.max(1) as f64)
            ));
            out.push(format!(
                "  @cache : {} / {} B ({:.1}%)",
                report.cache_peak,
                report.cache_cap,
                100.0 * report.cache_peak as f64 / (report.cache_cap.max(1) as f64)
            ));
            out.push(format!(
                "  @call  : {} / {} B ({:.1}%)",
                report.call_peak,
                report.call_cap,
                100.0 * report.call_peak as f64 / (report.call_cap.max(1) as f64)
            ));
            out.push(format!(
                "  I-Cache: {} B loaded (pruned {} fns, saved {} B I-Cache & {} B @call)",
                report.icache_b, report.pruned_fns, report.saved_icache_b, report.saved_call_b
            ));
            out.push(format!(
                "  Parallel: {} lanes, {} locks, pipe_util={:.2}, gpu_kernels={}, simd_ops={}, fma_ops={}, warp_eff={:.2}, opt(fold={},fma={},str={},dce={}), bottleneck={}",
                report.par_lanes, report.locks, report.pipe_util, report.gpu_kernels, report.simd_ops, report.fma_ops, report.warp_eff,
                report.opt_folded, report.opt_fma_fused, report.opt_strength_red, report.opt_dce_stmts, report.bottleneck
            ));
            if !report.diagnostics.is_empty() {
                out.push(String::new());
                for d in &report.diagnostics {
                    let tag = if d.lvl == "err" { "ERROR" } else { "WARN " };
                    let mut extra = String::new();
                    if let (Some(n), Some(c)) = (d.need, d.cap) {
                        extra.push_str(&format!(" [need={}B cap={}B]", n, c));
                    }
                    if let Some(ref fix) = d.fix {
                        extra.push_str(&format!(" [fix: {}]", fix));
                    }
                    out.push(format!(
                        "  [{}] line {} ({}) {}: {}{}",
                        tag, d.ln, d.code, d.sym, d.msg, extra
                    ));
                    if d.ln >= 1 && d.ln <= src_lines.len() {
                        out.push(format!("          | {}", src_lines[d.ln - 1].trim_end()));
                    }
                }
            }
            out.join("\n")
        }
    }
}
