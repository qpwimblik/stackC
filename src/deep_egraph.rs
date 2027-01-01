//! Pure-Rust Equality Saturation (E-Graph) Engine for Math, Logic, Bitwise/SWAR & IR (`deep_egraph`).
//!
//! Acyclic leaf (`fan_out = 4`: `altbt_swar`, `deep_io`, `hyperfocal`, `poly_swar`; `cycles = 0`).
//! Zero `unsafe`, zero `.unwrap()`/`.expect(` in non-test code, unique `eg_*` helper prefix.
//! Encodes exponentially many equivalent expressions in compact union-find e-classes, runs
//! bounded congruence closure (`max_nodes = 1024`), extracts the globally optimal AST via DP,
//! and verifies exact numeric/bitwise equivalence over deterministic environments.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::deep_io::{now_secs, read_text_with_backup, sanitize_field, write_durable_with_backup};
use crate::hyperfocal::hf_asinh_fast_f32;
use crate::poly_swar::poly4_cheb_enc16;
use crate::sat_maxsat_ext::{hsat_mx_extract_egraph_optimal, EGraphNodeSpec};

pub const EG_CKPT_REL: &str = "target/deep_lm_vault/checkpoints/egraph_lemmas.txt";
pub const EG_MAX_NODES: usize = 2048;
pub const EG_MAX_LEMMAS: usize = 24;
pub const EG_RULE_COUNT: usize = 72;

/// Sound 64-bit known-bits abstract domain for e-class analysis (`zeros & ones == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct KnownBits64 {
    pub zeros: u64,
    pub ones: u64,
}

impl KnownBits64 {
    pub const UNKNOWN: Self = Self { zeros: 0, ones: 0 };

    #[inline]
    pub const fn from_const(v: i64) -> Self {
        let u = v as u64;
        Self { zeros: !u, ones: u }
    }

    #[inline]
    pub const fn is_nonneg(self) -> bool {
        (self.zeros & (1u64 << 63)) != 0
    }

    #[inline]
    pub const fn join_info(self, other: Self) -> Self {
        let z = self.zeros | other.zeros;
        let o = self.ones | other.ones;
        if (z & o) != 0 { self } else { Self { zeros: z, ones: o } }
    }
}

/// Sound closed real interval abstract domain for e-class analysis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalF64 {
    pub lo: f64,
    pub hi: f64,
}

impl IntervalF64 {
    pub const FULL: Self = Self { lo: f64::NEG_INFINITY, hi: f64::INFINITY };
    pub const NONNEG: Self = Self { lo: 0.0, hi: f64::INFINITY };

    #[inline]
    pub const fn from_const(v: f64) -> Self {
        Self { lo: v, hi: v }
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo <= hi { Self { lo, hi } } else { self }
    }
}

pub type EClassId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EgCostModel {
    Latency,
    Fma,
    CodeSize,
}

impl EgCostModel {
    pub fn eg_model_name(self) -> &'static str {
        match self {
            EgCostModel::Latency => "latency",
            EgCostModel::Fma => "fma",
            EgCostModel::CodeSize => "size",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EgNode {
    Num(i64),
    Sym(String),
    Add(EClassId, EClassId),
    Sub(EClassId, EClassId),
    Mul(EClassId, EClassId),
    Div(EClassId, EClassId),
    Neg(EClassId),
    Pow2(EClassId),
    Sqrt(EClassId),
    Rsqrt(EClassId),
    Fma(EClassId, EClassId, EClassId),
    Asinh(EClassId),
    Sinh(EClassId),
    Cosh(EClassId),
    Abs(EClassId),
    BitAnd(EClassId, EClassId),
    BitOr(EClassId, EClassId),
    BitXor(EClassId, EClassId),
    BitNot(EClassId),
    Shl(EClassId, EClassId),
    Shr(EClassId, EClassId),
    Min(EClassId, EClassId),
    Max(EClassId, EClassId),
    TritAnd(EClassId, EClassId),
    TritOr(EClassId, EClassId),
    TritNot(EClassId),
}

impl EgNode {
    fn eg_node_cost(&self, model: EgCostModel) -> u32 {
        match (self, model) {
            (EgNode::Num(_) | EgNode::Sym(_), _) => 1,
            (EgNode::Add(_, _) | EgNode::Sub(_, _) | EgNode::Neg(_), _) => 1,
            (EgNode::BitAnd(_, _) | EgNode::BitOr(_, _) | EgNode::BitXor(_, _) | EgNode::BitNot(_), _) => 1,
            (EgNode::Shl(_, _) | EgNode::Shr(_, _), _) => 1,
            (EgNode::TritAnd(_, _) | EgNode::TritOr(_, _) | EgNode::TritNot(_), _) => 1,
            (EgNode::Min(_, _) | EgNode::Max(_, _), _) => 2,
            (EgNode::Mul(_, _), _) => 2,
            (EgNode::Fma(_, _, _), EgCostModel::Fma) => 1,
            (EgNode::Fma(_, _, _), EgCostModel::CodeSize) => 1,
            (EgNode::Fma(_, _, _), EgCostModel::Latency) => 2,
            (EgNode::Pow2(_), _) => 3,
            (EgNode::Rsqrt(_), EgCostModel::CodeSize) => 2,
            (EgNode::Rsqrt(_), _) => 3,
            (EgNode::Asinh(_) | EgNode::Sinh(_) | EgNode::Cosh(_), _) => 4,
            (EgNode::Abs(_), _) => 1,
            (EgNode::Sqrt(_), _) => 6,
            (EgNode::Div(_, _), EgCostModel::CodeSize) => 4,
            (EgNode::Div(_, _), _) => 8,
        }
    }

    fn eg_children(&self) -> Vec<EClassId> {
        match *self {
            EgNode::Num(_) | EgNode::Sym(_) => Vec::new(),
            EgNode::Neg(a) | EgNode::Pow2(a) | EgNode::Sqrt(a) | EgNode::Rsqrt(a)
            | EgNode::Asinh(a) | EgNode::Sinh(a) | EgNode::Cosh(a) | EgNode::Abs(a)
            | EgNode::BitNot(a) | EgNode::TritNot(a) => vec![a],
            EgNode::Add(a, b) | EgNode::Sub(a, b) | EgNode::Mul(a, b) | EgNode::Div(a, b)
            | EgNode::BitAnd(a, b) | EgNode::BitOr(a, b) | EgNode::BitXor(a, b)
            | EgNode::Shl(a, b) | EgNode::Shr(a, b) | EgNode::Min(a, b) | EgNode::Max(a, b)
            | EgNode::TritAnd(a, b) | EgNode::TritOr(a, b) => vec![a, b],
            EgNode::Fma(a, b, c) => vec![a, b, c],
        }
    }

    fn eg_map_children<F: FnMut(EClassId) -> EClassId>(&self, mut f: F) -> EgNode {
        match self {
            EgNode::Num(v) => EgNode::Num(*v),
            EgNode::Sym(s) => EgNode::Sym(s.clone()),
            EgNode::Add(a, b) => EgNode::Add(f(*a), f(*b)),
            EgNode::Sub(a, b) => EgNode::Sub(f(*a), f(*b)),
            EgNode::Mul(a, b) => EgNode::Mul(f(*a), f(*b)),
            EgNode::Div(a, b) => EgNode::Div(f(*a), f(*b)),
            EgNode::Neg(a) => EgNode::Neg(f(*a)),
            EgNode::Pow2(a) => EgNode::Pow2(f(*a)),
            EgNode::Sqrt(a) => EgNode::Sqrt(f(*a)),
            EgNode::Rsqrt(a) => EgNode::Rsqrt(f(*a)),
            EgNode::Fma(a, b, c) => EgNode::Fma(f(*a), f(*b), f(*c)),
            EgNode::Asinh(a) => EgNode::Asinh(f(*a)),
            EgNode::Sinh(a) => EgNode::Sinh(f(*a)),
            EgNode::Cosh(a) => EgNode::Cosh(f(*a)),
            EgNode::Abs(a) => EgNode::Abs(f(*a)),
            EgNode::BitAnd(a, b) => EgNode::BitAnd(f(*a), f(*b)),
            EgNode::BitOr(a, b) => EgNode::BitOr(f(*a), f(*b)),
            EgNode::BitXor(a, b) => EgNode::BitXor(f(*a), f(*b)),
            EgNode::BitNot(a) => EgNode::BitNot(f(*a)),
            EgNode::Shl(a, b) => EgNode::Shl(f(*a), f(*b)),
            EgNode::Shr(a, b) => EgNode::Shr(f(*a), f(*b)),
            EgNode::Min(a, b) => EgNode::Min(f(*a), f(*b)),
            EgNode::Max(a, b) => EgNode::Max(f(*a), f(*b)),
            EgNode::TritAnd(a, b) => EgNode::TritAnd(f(*a), f(*b)),
            EgNode::TritOr(a, b) => EgNode::TritOr(f(*a), f(*b)),
            EgNode::TritNot(a) => EgNode::TritNot(f(*a)),
        }
    }
}

#[derive(Clone, Debug)]
struct EgClass {
    nodes: Vec<EgNode>,
    const_val: Option<i64>,
    known_bits: KnownBits64,
    interval: IntervalF64,
}

#[derive(Clone, Debug)]
pub struct EGraph {
    parent: Vec<EClassId>,
    classes: Vec<EgClass>,
    hashcons: HashMap<EgNode, EClassId>,
    total_nodes: usize,
    pending_unions: Vec<(EClassId, EClassId)>,
    allow_int_shifts: bool,
}

impl Default for EGraph {
    fn default() -> Self {
        Self {
            parent: Vec::new(),
            classes: Vec::new(),
            hashcons: HashMap::new(),
            total_nodes: 0,
            pending_unions: Vec::new(),
            allow_int_shifts: true,
        }
    }
}

impl EGraph {
    pub fn eg_new() -> Self {
        Self::default()
    }

    /// Controls whether integer-only shift rewrites (`a+a -> shl(a,1)`, `x*2^k -> shl(x,k)`) run.
    pub fn eg_set_allow_int_shifts(&mut self, allow: bool) {
        self.allow_int_shifts = allow;
    }

    pub fn eg_find(&self, mut id: EClassId) -> EClassId {
        while let Some(&p) = self.parent.get(id as usize) {
            if p == id {
                break;
            }
            id = p;
        }
        id
    }

    fn eg_find_mut(&mut self, mut id: EClassId) -> EClassId {
        let root = self.eg_find(id);
        while id != root {
            let p = self.parent[id as usize];
            self.parent[id as usize] = root;
            id = p;
        }
        root
    }

    fn eg_eval_const(&self, n: &EgNode) -> Option<i64> {
        let cv = |c: EClassId| self.classes[self.eg_find(c) as usize].const_val;
        match *n {
            EgNode::Num(v) => Some(v),
            EgNode::Neg(a) => cv(a).and_then(|x| x.checked_neg()),
            EgNode::BitNot(a) => cv(a).map(|x| !x),
            EgNode::TritNot(a) => cv(a).map(|x| (-x).clamp(-1, 1)),
            EgNode::Add(a, b) => Some(cv(a)?.checked_add(cv(b)?)?),
            EgNode::Sub(a, b) => Some(cv(a)?.checked_sub(cv(b)?)?),
            EgNode::Mul(a, b) => Some(cv(a)?.checked_mul(cv(b)?)?),
            EgNode::BitAnd(a, b) => Some(cv(a)? & cv(b)?),
            EgNode::BitOr(a, b) => Some(cv(a)? | cv(b)?),
            EgNode::BitXor(a, b) => Some(cv(a)? ^ cv(b)?),
            EgNode::Shl(a, b) => {
                let s = cv(b)?;
                if (0..=30).contains(&s) { cv(a)?.checked_shl(s as u32) } else { None }
            }
            EgNode::Shr(a, b) => {
                let s = cv(b)?;
                if (0..=30).contains(&s) { cv(a)?.checked_shr(s as u32) } else { None }
            }
            EgNode::Min(a, b) => Some(cv(a)?.min(cv(b)?)),
            EgNode::Max(a, b) => Some(cv(a)?.max(cv(b)?)),
            EgNode::TritAnd(a, b) => Some(cv(a)?.clamp(-1, 1).min(cv(b)?.clamp(-1, 1))),
            EgNode::TritOr(a, b) => Some(cv(a)?.clamp(-1, 1).max(cv(b)?.clamp(-1, 1))),
            _ => None,
        }
    }

    pub fn eg_add(&mut self, node: EgNode) -> EClassId {
        let canon = node.eg_map_children(|c| self.eg_find_mut(c));
        if let Some(&existing) = self.hashcons.get(&canon) {
            return self.eg_find_mut(existing);
        }
        let id = self.parent.len() as EClassId;
        let cv = self.eg_eval_const(&canon);
        let (kb, iv) = self.eg_eval_lattice(&canon, cv);
        self.parent.push(id);
        self.classes.push(EgClass {
            nodes: vec![canon.clone()],
            const_val: cv,
            known_bits: kb,
            interval: iv,
        });
        self.hashcons.insert(canon, id);
        self.total_nodes = self.total_nodes.saturating_add(1);
        if let Some(v) = cv {
            let nc = EgNode::Num(v);
            if !matches!(self.classes[id as usize].nodes[0], EgNode::Num(_)) {
                let nid = self.eg_add(nc);
                self.eg_union(id, nid);
            }
        }
        id
    }

    fn eg_eval_lattice(&self, n: &EgNode, cv: Option<i64>) -> (KnownBits64, IntervalF64) {
        if let Some(v) = cv {
            return (KnownBits64::from_const(v), IntervalF64::from_const(v as f64));
        }
        let kb_of = |c: EClassId| self.classes[self.eg_find(c) as usize].known_bits;
        let iv_of = |c: EClassId| self.classes[self.eg_find(c) as usize].interval;
        match *n {
            EgNode::Pow2(_) | EgNode::Abs(_) | EgNode::Sqrt(_) | EgNode::Rsqrt(_) => (KnownBits64::UNKNOWN, IntervalF64::NONNEG),
            EgNode::Cosh(_) => (KnownBits64::UNKNOWN, IntervalF64 { lo: 1.0, hi: f64::INFINITY }),
            EgNode::BitAnd(a, b) => {
                let (ka, kb) = (kb_of(a), kb_of(b));
                let iv = if ka.is_nonneg() || kb.is_nonneg() { IntervalF64::NONNEG } else { IntervalF64::FULL };
                (KnownBits64 { zeros: ka.zeros | kb.zeros, ones: ka.ones & kb.ones }, iv)
            }
            EgNode::BitOr(a, b) => {
                let (ka, kb) = (kb_of(a), kb_of(b));
                (KnownBits64 { zeros: ka.zeros & kb.zeros, ones: ka.ones | kb.ones }, IntervalF64::FULL)
            }
            EgNode::BitXor(a, b) => {
                let (ka, kb) = (kb_of(a), kb_of(b));
                (KnownBits64 { zeros: (ka.zeros & kb.zeros) | (ka.ones & kb.ones), ones: (ka.zeros & kb.ones) | (ka.ones & kb.zeros) }, IntervalF64::FULL)
            }
            EgNode::BitNot(a) => {
                let ka = kb_of(a);
                (KnownBits64 { zeros: ka.ones, ones: ka.zeros }, IntervalF64::FULL)
            }
            EgNode::Add(a, b) => {
                let (ia, ib) = (iv_of(a), iv_of(b));
                (KnownBits64::UNKNOWN, IntervalF64 { lo: ia.lo + ib.lo, hi: ia.hi + ib.hi })
            }
            EgNode::Sub(a, b) => {
                let (ia, ib) = (iv_of(a), iv_of(b));
                (KnownBits64::UNKNOWN, IntervalF64 { lo: ia.lo - ib.hi, hi: ia.hi - ib.lo })
            }
            EgNode::Min(a, b) => {
                let (ia, ib) = (iv_of(a), iv_of(b));
                (KnownBits64::UNKNOWN, IntervalF64 { lo: ia.lo.min(ib.lo), hi: ia.hi.min(ib.hi) })
            }
            EgNode::Max(a, b) => {
                let (ia, ib) = (iv_of(a), iv_of(b));
                (KnownBits64::UNKNOWN, IntervalF64 { lo: ia.lo.max(ib.lo), hi: ia.hi.max(ib.hi) })
            }
            _ => (KnownBits64::UNKNOWN, IntervalF64::FULL),
        }
    }

    pub fn eg_class_interval(&self, id: EClassId) -> IntervalF64 {
        self.classes[self.eg_find(id) as usize].interval
    }

    pub fn eg_class_known_bits(&self, id: EClassId) -> KnownBits64 {
        self.classes[self.eg_find(id) as usize].known_bits
    }

    pub fn eg_set_sym_interval(&mut self, sym: &str, iv: IntervalF64) {
        if let Some(&id) = self.hashcons.get(&EgNode::Sym(sym.to_string())) {
            let rid = self.eg_find_mut(id);
            self.classes[rid as usize].interval = self.classes[rid as usize].interval.intersect(iv);
            if iv.lo >= 0.0 {
                self.classes[rid as usize].known_bits.zeros |= 1u64 << 63;
            }
        }
    }

    pub fn eg_union(&mut self, a: EClassId, b: EClassId) -> bool {
        let ra = self.eg_find_mut(a);
        let rb = self.eg_find_mut(b);
        if ra == rb {
            return false;
        }
        let (keep, drop_id) = if self.classes[ra as usize].nodes.len() >= self.classes[rb as usize].nodes.len() {
            (ra, rb)
        } else {
            (rb, ra)
        };
        self.parent[drop_id as usize] = keep;
        let moved = std::mem::take(&mut self.classes[drop_id as usize].nodes);
        self.classes[keep as usize].nodes.extend(moved);
        if self.classes[keep as usize].const_val.is_none() {
            self.classes[keep as usize].const_val = self.classes[drop_id as usize].const_val;
        }
        let dkb = self.classes[drop_id as usize].known_bits;
        self.classes[keep as usize].known_bits = self.classes[keep as usize].known_bits.join_info(dkb);
        let div = self.classes[drop_id as usize].interval;
        self.classes[keep as usize].interval = self.classes[keep as usize].interval.intersect(div);
        self.pending_unions.push((keep, drop_id));
        true
    }

    pub fn eg_rebuild(&mut self) {
        let mut rounds = 0usize;
        while !self.pending_unions.is_empty() && rounds < 16 {
            rounds += 1;
            self.pending_unions.clear();
            let old_hc = std::mem::take(&mut self.hashcons);
            let mut merges: Vec<(EClassId, EClassId)> = Vec::new();
            for (node, id) in old_hc {
                let cid = self.eg_find_mut(id);
                let cnode = node.eg_map_children(|c| self.eg_find_mut(c));
                if let Some(&prev) = self.hashcons.get(&cnode) {
                    let pid = self.eg_find_mut(prev);
                    if pid != cid {
                        merges.push((pid, cid));
                    }
                } else {
                    self.hashcons.insert(cnode, cid);
                }
            }
            for cls in &mut self.classes {
                if cls.nodes.is_empty() {
                    continue;
                }
                let mut dedup: Vec<EgNode> = Vec::with_capacity(cls.nodes.len());
                for n in cls.nodes.drain(..) {
                    let cn = n.eg_map_children(|c| {
                        let mut cur = c;
                        while let Some(&p) = self.parent.get(cur as usize) {
                            if p == cur { break; }
                            cur = p;
                        }
                        cur
                    });
                    if !dedup.contains(&cn) {
                        dedup.push(cn);
                    }
                }
                cls.nodes = dedup;
            }
            for (a, b) in merges {
                let _ = self.eg_union(a, b);
            }
        }
    }

    pub fn eg_live_classes(&self) -> usize {
        (0..self.parent.len()).filter(|&i| self.parent[i] == i as EClassId).count()
    }

    pub fn eg_equiv_space_log2(&self) -> f32 {
        let mut sum = 0.0_f32;
        for (i, cls) in self.classes.iter().enumerate() {
            if self.parent[i] == i as EClassId && cls.nodes.len() > 1 {
                sum += (cls.nodes.len() as f32).log2();
            }
        }
        (sum + 0.25 * (self.hashcons.len() as f32).log2()).max(0.0)
    }

    fn eg_class_has_num(&self, id: EClassId, target: i64) -> bool {
        let rid = self.eg_find(id);
        self.classes[rid as usize].const_val == Some(target)
    }

    fn eg_apply_rewrite_pass(&mut self) -> bool {
        let mut additions: Vec<(EClassId, EgNode)> = Vec::new();
        let mut unions: Vec<(EClassId, EClassId)> = Vec::new();

        for ci in 0..self.classes.len() {
            if self.parent[ci] != ci as EClassId {
                continue;
            }
            let cid = ci as EClassId;
            let nodes = self.classes[ci].nodes.clone();
            for n in &nodes {
                if self.total_nodes + additions.len() >= EG_MAX_NODES {
                    break;
                }
                match *n {
                    EgNode::Add(a, b) => {
                        if self.eg_class_has_num(b, 0) { unions.push((cid, a)); }
                        if self.eg_class_has_num(a, 0) { unions.push((cid, b)); }
                        if self.allow_int_shifts && self.eg_find(a) == self.eg_find(b) {
                            let one = self.eg_add(EgNode::Num(1));
                            additions.push((cid, EgNode::Shl(a, one)));
                        }
                        // FMA fusion: (a*b) + c -> fma(a,b,c) and c + (a*b) -> fma(a,b,c)
                        for &(lhs, rhs) in &[(a, b), (b, a)] {
                            let lnodes = self.classes[self.eg_find(lhs) as usize].nodes.clone();
                            for ln in lnodes {
                                if let EgNode::Mul(x, y) = ln {
                                    additions.push((cid, EgNode::Fma(x, y, rhs)));
                                    // Factoring: (x*y) + (x*z) -> x*(y+z)
                                    let rnodes = self.classes[self.eg_find(rhs) as usize].nodes.clone();
                                    for rn in rnodes {
                                        if let EgNode::Mul(u, v) = rn {
                                            if self.eg_find(x) == self.eg_find(u) {
                                                let s = self.eg_add(EgNode::Add(y, v));
                                                additions.push((cid, EgNode::Mul(x, s)));
                                            } else if self.eg_find(x) == self.eg_find(v) {
                                                let s = self.eg_add(EgNode::Add(y, u));
                                                additions.push((cid, EgNode::Mul(x, s)));
                                            } else if self.eg_find(y) == self.eg_find(u) {
                                                let s = self.eg_add(EgNode::Add(x, v));
                                                additions.push((cid, EgNode::Mul(y, s)));
                                            } else if self.eg_find(y) == self.eg_find(v) {
                                                let s = self.eg_add(EgNode::Add(x, u));
                                                additions.push((cid, EgNode::Mul(y, s)));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    EgNode::Sub(a, b) => {
                        if self.eg_class_has_num(b, 0) { unions.push((cid, a)); }
                        if self.eg_find(a) == self.eg_find(b) {
                            additions.push((cid, EgNode::Num(0)));
                        }
                    }
                    EgNode::Mul(a, b) => {
                        if self.eg_class_has_num(b, 1) { unions.push((cid, a)); }
                        if self.eg_class_has_num(a, 1) { unions.push((cid, b)); }
                        if self.eg_class_has_num(b, 0) || self.eg_class_has_num(a, 0) {
                            additions.push((cid, EgNode::Num(0)));
                        }
                        if self.allow_int_shifts {
                            for &(x, k_id) in &[(a, b), (b, a)] {
                                if let Some(kv) = self.classes[self.eg_find(k_id) as usize].const_val {
                                    let shift = match kv { 2 => Some(1), 4 => Some(2), 8 => Some(3), 16 => Some(4), _ => None };
                                    if let Some(sh) = shift {
                                        let sh_id = self.eg_add(EgNode::Num(sh));
                                        additions.push((cid, EgNode::Shl(x, sh_id)));
                                    }
                                }
                            }
                        }
                    }
                    EgNode::Div(a, b) => {
                        if self.eg_class_has_num(b, 1) { unions.push((cid, a)); }
                        if self.eg_class_has_num(a, 1) {
                            let bnodes = self.classes[self.eg_find(b) as usize].nodes.clone();
                            for bn in bnodes {
                                if let EgNode::Sqrt(x) = bn {
                                    additions.push((cid, EgNode::Rsqrt(x)));
                                }
                            }
                        }
                        if self.allow_int_shifts {
                            if let Some(d) = self.classes[self.eg_find(b) as usize].const_val {
                                if d > 1 && (d as u64).is_power_of_two() && d <= (1i64 << 30) {
                                    // Lattice-guarded: exact division -> shift ONLY when numerator is provably non-negative
                                    let a_iv = self.eg_class_interval(a);
                                    let a_kb = self.eg_class_known_bits(a);
                                    if a_iv.lo >= 0.0 || a_kb.is_nonneg() {
                                        let sh = self.eg_add(EgNode::Num(d.trailing_zeros() as i64));
                                        additions.push((cid, EgNode::Shr(a, sh)));
                                    }
                                }
                            }
                        }
                    }
                    EgNode::Neg(a) => {
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        for an in anodes {
                            if let EgNode::Neg(x) = an { unions.push((cid, x)); }
                        }
                    }
                    EgNode::Pow2(a) => {
                        additions.push((cid, EgNode::Mul(a, a)));
                    }
                    EgNode::Asinh(a) => {
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        for an in anodes {
                            if let EgNode::Neg(x) = an {
                                let ax = self.eg_add(EgNode::Asinh(x));
                                additions.push((cid, EgNode::Neg(ax)));
                            }
                        }
                    }
                    EgNode::BitXor(a, b) => {
                        if self.eg_find(a) == self.eg_find(b) { additions.push((cid, EgNode::Num(0))); }
                        if self.eg_class_has_num(b, 0) { unions.push((cid, a)); }
                        if self.eg_class_has_num(a, 0) { unions.push((cid, b)); }
                    }
                    EgNode::BitAnd(a, b) => {
                        if self.eg_find(a) == self.eg_find(b) { unions.push((cid, a)); }
                        if self.eg_class_has_num(a, 0) || self.eg_class_has_num(b, 0) {
                            additions.push((cid, EgNode::Num(0)));
                        }
                        // Absorption: a & (a | b) -> a
                        for &(x, other) in &[(a, b), (b, a)] {
                            let onodes = self.classes[self.eg_find(other) as usize].nodes.clone();
                            for on in onodes {
                                if let EgNode::BitOr(u, v) = on {
                                    if self.eg_find(x) == self.eg_find(u) || self.eg_find(x) == self.eg_find(v) {
                                        unions.push((cid, x));
                                    }
                                }
                            }
                        }
                        // Reverse De Morgan: (~x) & (~y) -> ~(x | y)
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        let bnodes = self.classes[self.eg_find(b) as usize].nodes.clone();
                        for an in &anodes {
                            if let EgNode::BitNot(x) = *an {
                                for bn in &bnodes {
                                    if let EgNode::BitNot(y) = *bn {
                                        let o = self.eg_add(EgNode::BitOr(x, y));
                                        additions.push((cid, EgNode::BitNot(o)));
                                    }
                                }
                            }
                        }
                    }
                    EgNode::BitOr(a, b) => {
                        if self.eg_find(a) == self.eg_find(b) { unions.push((cid, a)); }
                        if self.eg_class_has_num(b, 0) { unions.push((cid, a)); }
                        if self.eg_class_has_num(a, 0) { unions.push((cid, b)); }
                        // Absorption: a | (a & b) -> a
                        for &(x, other) in &[(a, b), (b, a)] {
                            let onodes = self.classes[self.eg_find(other) as usize].nodes.clone();
                            for on in onodes {
                                if let EgNode::BitAnd(u, v) = on {
                                    if self.eg_find(x) == self.eg_find(u) || self.eg_find(x) == self.eg_find(v) {
                                        unions.push((cid, x));
                                    }
                                }
                            }
                        }
                        // Reverse De Morgan: (~x) | (~y) -> ~(x & y)
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        let bnodes = self.classes[self.eg_find(b) as usize].nodes.clone();
                        for an in &anodes {
                            if let EgNode::BitNot(x) = *an {
                                for bn in &bnodes {
                                    if let EgNode::BitNot(y) = *bn {
                                        let an_node = self.eg_add(EgNode::BitAnd(x, y));
                                        additions.push((cid, EgNode::BitNot(an_node)));
                                    }
                                }
                            }
                        }
                    }
                    EgNode::BitNot(a) => {
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        for an in anodes {
                            match an {
                                EgNode::BitNot(x) => unions.push((cid, x)),
                                EgNode::BitAnd(x, y) => {
                                    let nx = self.eg_add(EgNode::BitNot(x));
                                    let ny = self.eg_add(EgNode::BitNot(y));
                                    additions.push((cid, EgNode::BitOr(nx, ny)));
                                }
                                EgNode::BitOr(x, y) => {
                                    let nx = self.eg_add(EgNode::BitNot(x));
                                    let ny = self.eg_add(EgNode::BitNot(y));
                                    additions.push((cid, EgNode::BitAnd(nx, ny)));
                                }
                                _ => {}
                            }
                        }
                    }
                    EgNode::TritAnd(a, b) => {
                        if self.eg_find(a) == self.eg_find(b) { unions.push((cid, a)); }
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        let bnodes = self.classes[self.eg_find(b) as usize].nodes.clone();
                        for an in &anodes {
                            if let EgNode::TritNot(x) = *an {
                                for bn in &bnodes {
                                    if let EgNode::TritNot(y) = *bn {
                                        let o = self.eg_add(EgNode::TritOr(x, y));
                                        additions.push((cid, EgNode::TritNot(o)));
                                    }
                                }
                            }
                        }
                    }
                    EgNode::TritOr(a, b) => {
                        if self.eg_find(a) == self.eg_find(b) { unions.push((cid, a)); }
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        let bnodes = self.classes[self.eg_find(b) as usize].nodes.clone();
                        for an in &anodes {
                            if let EgNode::TritNot(x) = *an {
                                for bn in &bnodes {
                                    if let EgNode::TritNot(y) = *bn {
                                        let an_node = self.eg_add(EgNode::TritAnd(x, y));
                                        additions.push((cid, EgNode::TritNot(an_node)));
                                    }
                                }
                            }
                        }
                    }
                    EgNode::TritNot(a) => {
                        let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                        for an in anodes {
                            match an {
                                EgNode::TritNot(x) => unions.push((cid, x)),
                                EgNode::TritAnd(x, y) => {
                                    let nx = self.eg_add(EgNode::TritNot(x));
                                    let ny = self.eg_add(EgNode::TritNot(y));
                                    additions.push((cid, EgNode::TritOr(nx, ny)));
                                }
                                EgNode::TritOr(x, y) => {
                                    let nx = self.eg_add(EgNode::TritNot(x));
                                    let ny = self.eg_add(EgNode::TritNot(y));
                                    additions.push((cid, EgNode::TritAnd(nx, ny)));
                                }
                                _ => {}
                            }
                        }
                    }
                    EgNode::Min(a, b) | EgNode::Max(a, b) => {
                        if self.eg_find(a) == self.eg_find(b) { unions.push((cid, a)); }
                        let (ia, ib) = (self.eg_class_interval(a), self.eg_class_interval(b));
                        if matches!(*n, EgNode::Min(_, _)) {
                            if ia.hi <= ib.lo { unions.push((cid, a)); }
                            else if ib.hi <= ia.lo { unions.push((cid, b)); }
                        } else {
                            if ia.hi <= ib.lo { unions.push((cid, b)); }
                            else if ib.hi <= ia.lo { unions.push((cid, a)); }
                        }
                    }
                    _ => {}
                }
            }
            self.eg_rewrite_ext_rules(cid, &nodes, &mut additions, &mut unions);
        }

        let mut changed = false;
        for (target, node) in additions {
            if self.total_nodes >= EG_MAX_NODES { break; }
            let nid = self.eg_add(node);
            if self.eg_union(target, nid) {
                changed = true;
            }
        }
        for (a, b) in unions {
            if self.eg_union(a, b) {
                changed = true;
            }
        }
        self.eg_rebuild();
        changed
    }

    fn eg_rewrite_ext_rules(
        &mut self,
        cid: EClassId,
        nodes: &[EgNode],
        additions: &mut Vec<(EClassId, EgNode)>,
        unions: &mut Vec<(EClassId, EClassId)>,
    ) {
        for n in nodes {
            if self.total_nodes + additions.len() >= EG_MAX_NODES { break; }
            match *n {
                EgNode::Fma(a, b, c) => {
                    if self.eg_class_has_num(a, 0) || self.eg_class_has_num(b, 0) { unions.push((cid, c)); }
                    else if self.eg_class_has_num(a, 1) { additions.push((cid, EgNode::Add(b, c))); }
                    else if self.eg_class_has_num(b, 1) { additions.push((cid, EgNode::Add(a, c))); }
                    else if self.eg_class_has_num(c, 0) { additions.push((cid, EgNode::Mul(a, b))); }
                }
                EgNode::Sub(a, b) => {
                    let bnodes = self.classes[self.eg_find(b) as usize].nodes.clone();
                    for bn in bnodes {
                        if let EgNode::Mul(x, y) = bn {
                            let nx = self.eg_add(EgNode::Neg(x));
                            additions.push((cid, EgNode::Fma(nx, y, a)));
                        } else if let EgNode::Neg(y) = bn {
                            additions.push((cid, EgNode::Add(a, y)));
                        }
                    }
                }
                EgNode::Mul(a, b) => {
                    if self.eg_class_has_num(b, -1) { additions.push((cid, EgNode::Neg(a))); }
                    if self.eg_class_has_num(a, -1) { additions.push((cid, EgNode::Neg(b))); }
                }
                EgNode::Sinh(a) => {
                    let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                    for an in anodes {
                        if let EgNode::Asinh(x) = an { unions.push((cid, x)); }
                        if let EgNode::Neg(x) = an { let s = self.eg_add(EgNode::Sinh(x)); additions.push((cid, EgNode::Neg(s))); }
                    }
                }
                EgNode::Cosh(a) => {
                    let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                    for an in anodes {
                        if let EgNode::Asinh(x) = an {
                            let one = self.eg_add(EgNode::Num(1));
                            let f = self.eg_add(EgNode::Fma(x, x, one));
                            additions.push((cid, EgNode::Sqrt(f)));
                        }
                        if let EgNode::Neg(x) = an { additions.push((cid, EgNode::Cosh(x))); }
                    }
                }
                EgNode::Asinh(a) => {
                    let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                    for an in anodes {
                        if let EgNode::Sinh(x) = an { unions.push((cid, x)); }
                    }
                }
                EgNode::Abs(a) => {
                    if self.eg_class_interval(a).lo >= 0.0 { unions.push((cid, a)); }
                    let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                    for an in anodes {
                        if let EgNode::Abs(_) = an { unions.push((cid, a)); }
                        if let EgNode::Pow2(_) = an { unions.push((cid, a)); }
                    }
                }
                EgNode::Sqrt(a) => {
                    let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                    for an in anodes {
                        if let EgNode::Pow2(x) = an { additions.push((cid, EgNode::Abs(x))); }
                    }
                }
                EgNode::Pow2(a) => {
                    let anodes = self.classes[self.eg_find(a) as usize].nodes.clone();
                    for an in anodes {
                        if let EgNode::Sqrt(x) = an {
                            if self.eg_class_interval(x).lo >= 0.0 { unions.push((cid, x)); }
                        }
                    }
                }
                EgNode::Add(a, b) => {
                    let an = self.classes[self.eg_find(a) as usize].nodes.clone();
                    let bn = self.classes[self.eg_find(b) as usize].nodes.clone();
                    // (x & y) + (x | y) == x + y
                    for l in &an {
                        if let EgNode::BitAnd(x, y) = *l {
                            for r in &bn {
                                if let EgNode::BitOr(u, v) = *r {
                                    let same = (self.eg_find(x) == self.eg_find(u) && self.eg_find(y) == self.eg_find(v))
                                        || (self.eg_find(x) == self.eg_find(v) && self.eg_find(y) == self.eg_find(u));
                                    if same { additions.push((cid, EgNode::Add(x, y))); }
                                }
                            }
                        }
                    }
                }
                EgNode::BitAnd(a, b) => {
                    if self.eg_class_has_num(b, -1) { unions.push((cid, a)); }
                    if self.eg_class_has_num(a, -1) { unions.push((cid, b)); }
                    let bn = self.classes[self.eg_find(b) as usize].nodes.clone();
                    for r in bn { if let EgNode::BitNot(x) = r { if self.eg_find(x) == self.eg_find(a) { additions.push((cid, EgNode::Num(0))); } } }
                }
                EgNode::BitOr(a, b) => {
                    if self.eg_class_has_num(b, -1) || self.eg_class_has_num(a, -1) { additions.push((cid, EgNode::Num(-1))); }
                    let bn = self.classes[self.eg_find(b) as usize].nodes.clone();
                    for r in bn { if let EgNode::BitNot(x) = r { if self.eg_find(x) == self.eg_find(a) { additions.push((cid, EgNode::Num(-1))); } } }
                }
                EgNode::BitXor(a, b) => {
                    if self.eg_class_has_num(b, -1) { additions.push((cid, EgNode::BitNot(a))); }
                    if self.eg_class_has_num(a, -1) { additions.push((cid, EgNode::BitNot(b))); }
                    let an = self.classes[self.eg_find(a) as usize].nodes.clone();
                    for l in an {
                        if let EgNode::BitXor(x, y) = l {
                            if self.eg_find(y) == self.eg_find(b) { unions.push((cid, x)); }
                            else if self.eg_find(x) == self.eg_find(b) { unions.push((cid, y)); }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn eg_saturate(&mut self, max_iters: usize) -> usize {
        let cap = max_iters.clamp(1, 12);
        let mut iters = 0usize;
        for _ in 0..cap {
            iters += 1;
            if !self.eg_apply_rewrite_pass() || self.total_nodes >= EG_MAX_NODES {
                break;
            }
        }
        iters
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EgExpr {
    Num(i64),
    Sym(String),
    Un(&'static str, Box<EgExpr>),
    Bin(&'static str, Box<EgExpr>, Box<EgExpr>),
    Tri(&'static str, Box<EgExpr>, Box<EgExpr>, Box<EgExpr>),
}

impl EgExpr {
    pub fn eg_insert_into(&self, g: &mut EGraph) -> EClassId {
        match self {
            EgExpr::Num(v) => g.eg_add(EgNode::Num(*v)),
            EgExpr::Sym(s) => g.eg_add(EgNode::Sym(s.clone())),
            EgExpr::Un(op, a) => {
                let ia = a.eg_insert_into(g);
                match *op {
                    "neg" => g.eg_add(EgNode::Neg(ia)),
                    "pow2" => g.eg_add(EgNode::Pow2(ia)),
                    "sqrt" => g.eg_add(EgNode::Sqrt(ia)),
                    "rsqrt" => g.eg_add(EgNode::Rsqrt(ia)),
                    "asinh" => g.eg_add(EgNode::Asinh(ia)),
                    "sinh" => g.eg_add(EgNode::Sinh(ia)),
                    "cosh" => g.eg_add(EgNode::Cosh(ia)),
                    "abs" => g.eg_add(EgNode::Abs(ia)),
                    "bnot" => g.eg_add(EgNode::BitNot(ia)),
                    "tnot" => g.eg_add(EgNode::TritNot(ia)),
                    _ => ia,
                }
            }
            EgExpr::Bin(op, a, b) => {
                let ia = a.eg_insert_into(g);
                let ib = b.eg_insert_into(g);
                match *op {
                    "+" => g.eg_add(EgNode::Add(ia, ib)),
                    "-" => g.eg_add(EgNode::Sub(ia, ib)),
                    "*" => g.eg_add(EgNode::Mul(ia, ib)),
                    "/" => g.eg_add(EgNode::Div(ia, ib)),
                    "&" => g.eg_add(EgNode::BitAnd(ia, ib)),
                    "|" => g.eg_add(EgNode::BitOr(ia, ib)),
                    "^" => g.eg_add(EgNode::BitXor(ia, ib)),
                    "shl" => g.eg_add(EgNode::Shl(ia, ib)),
                    "shr" => g.eg_add(EgNode::Shr(ia, ib)),
                    "min" => g.eg_add(EgNode::Min(ia, ib)),
                    "max" => g.eg_add(EgNode::Max(ia, ib)),
                    "tand" => g.eg_add(EgNode::TritAnd(ia, ib)),
                    "tor" => g.eg_add(EgNode::TritOr(ia, ib)),
                    _ => ia,
                }
            }
            EgExpr::Tri(_, a, b, c) => {
                let (ia, ib, ic) = (a.eg_insert_into(g), b.eg_insert_into(g), c.eg_insert_into(g));
                g.eg_add(EgNode::Fma(ia, ib, ic))
            }
        }
    }

    pub fn eg_cost(&self, model: EgCostModel) -> u32 {
        match self {
            EgExpr::Num(_) | EgExpr::Sym(_) => 1,
            EgExpr::Un(op, a) => {
                let self_c = match *op {
                    "neg" | "bnot" | "tnot" | "abs" => 1,
                    "pow2" => 3,
                    "rsqrt" => if model == EgCostModel::CodeSize { 2 } else { 3 },
                    "asinh" | "sinh" | "cosh" => 4,
                    "sqrt" => 6,
                    _ => 1,
                };
                self_c + a.eg_cost(model)
            }
            EgExpr::Bin(op, a, b) => {
                let self_c = match *op {
                    "+" | "-" | "&" | "|" | "^" | "shl" | "shr" | "tand" | "tor" => 1,
                    "*" | "min" | "max" => 2,
                    "/" => if model == EgCostModel::CodeSize { 4 } else { 8 },
                    _ => 1,
                };
                self_c + a.eg_cost(model) + b.eg_cost(model)
            }
            EgExpr::Tri(_, a, b, c) => {
                let self_c = if matches!(model, EgCostModel::Fma | EgCostModel::CodeSize) { 1 } else { 2 };
                self_c + a.eg_cost(model) + b.eg_cost(model) + c.eg_cost(model)
            }
        }
    }

    pub fn eg_format(&self) -> String {
        match self {
            EgExpr::Num(v) => v.to_string(),
            EgExpr::Sym(s) => s.clone(),
            EgExpr::Un("neg", a) => format!("(-{})", a.eg_format()),
            EgExpr::Un("bnot", a) => format!("(~{})", a.eg_format()),
            EgExpr::Un(op, a) => format!("{}({})", op, a.eg_format()),
            EgExpr::Bin(op, a, b) if op.len() == 1 => format!("({} {} {})", a.eg_format(), op, b.eg_format()),
            EgExpr::Bin(op, a, b) => format!("{}({}, {})", op, a.eg_format(), b.eg_format()),
            EgExpr::Tri(op, a, b, c) => format!("{}({}, {}, {})", op, a.eg_format(), b.eg_format(), c.eg_format()),
        }
    }

    fn eg_uses_float_ops(&self) -> bool {
        match self {
            EgExpr::Num(_) | EgExpr::Sym(_) => false,
            EgExpr::Un("sqrt" | "rsqrt" | "asinh" | "sinh" | "cosh" | "pow2" | "abs", _) => true,
            EgExpr::Un(_, a) => a.eg_uses_float_ops(),
            EgExpr::Bin("/", _, _) => true,
            EgExpr::Bin(_, a, b) => a.eg_uses_float_ops() || b.eg_uses_float_ops(),
            EgExpr::Tri("fma", _, _, _) => true,
            EgExpr::Tri(_, a, b, c) => a.eg_uses_float_ops() || b.eg_uses_float_ops() || c.eg_uses_float_ops(),
        }
    }

    fn eg_eval_f64(&self, env: &HashMap<String, f64>) -> f64 {
        match self {
            EgExpr::Num(v) => *v as f64,
            EgExpr::Sym(s) => env.get(s).copied().unwrap_or(2.0),
            EgExpr::Un("neg", a) => -a.eg_eval_f64(env),
            EgExpr::Un("pow2", a) => { let x = a.eg_eval_f64(env); x * x }
            EgExpr::Un("sqrt", a) => a.eg_eval_f64(env).abs().max(1e-6).sqrt(),
            EgExpr::Un("rsqrt", a) => 1.0 / a.eg_eval_f64(env).abs().max(1e-6).sqrt(),
            EgExpr::Un("asinh", a) => a.eg_eval_f64(env).asinh(),
            EgExpr::Un("sinh", a) => a.eg_eval_f64(env).sinh(),
            EgExpr::Un("cosh", a) => a.eg_eval_f64(env).cosh(),
            EgExpr::Un("abs", a) => a.eg_eval_f64(env).abs(),
            EgExpr::Un("bnot", a) => (!(a.eg_eval_f64(env) as i64)) as f64,
            EgExpr::Un("tnot", a) => (-(a.eg_eval_f64(env) as i64).clamp(-1, 1)) as f64,
            EgExpr::Un(_, a) => a.eg_eval_f64(env),
            EgExpr::Bin("+", a, b) => a.eg_eval_f64(env) + b.eg_eval_f64(env),
            EgExpr::Bin("-", a, b) => a.eg_eval_f64(env) - b.eg_eval_f64(env),
            EgExpr::Bin("*", a, b) => a.eg_eval_f64(env) * b.eg_eval_f64(env),
            EgExpr::Bin("/", a, b) => {
                let d = b.eg_eval_f64(env);
                let safe_d = if d.abs() < 1e-6 { if d < 0.0 { -1e-6 } else { 1e-6 } } else { d };
                a.eg_eval_f64(env) / safe_d
            }
            EgExpr::Bin("&", a, b) => ((a.eg_eval_f64(env) as i64) & (b.eg_eval_f64(env) as i64)) as f64,
            EgExpr::Bin("|", a, b) => ((a.eg_eval_f64(env) as i64) | (b.eg_eval_f64(env) as i64)) as f64,
            EgExpr::Bin("^", a, b) => ((a.eg_eval_f64(env) as i64) ^ (b.eg_eval_f64(env) as i64)) as f64,
            EgExpr::Bin("shl", a, b) => ((a.eg_eval_f64(env) as i64) << ((b.eg_eval_f64(env) as u32) & 15)) as f64,
            EgExpr::Bin("shr", a, b) => ((a.eg_eval_f64(env) as i64) >> ((b.eg_eval_f64(env) as u32) & 15)) as f64,
            EgExpr::Bin("min", a, b) => a.eg_eval_f64(env).min(b.eg_eval_f64(env)),
            EgExpr::Bin("max", a, b) => a.eg_eval_f64(env).max(b.eg_eval_f64(env)),
            EgExpr::Bin("tand", a, b) => ((a.eg_eval_f64(env) as i64).clamp(-1, 1).min((b.eg_eval_f64(env) as i64).clamp(-1, 1))) as f64,
            EgExpr::Bin("tor", a, b) => ((a.eg_eval_f64(env) as i64).clamp(-1, 1).max((b.eg_eval_f64(env) as i64).clamp(-1, 1))) as f64,
            EgExpr::Bin(_, a, _) => a.eg_eval_f64(env),
            EgExpr::Tri(_, a, b, c) => a.eg_eval_f64(env) * b.eg_eval_f64(env) + c.eg_eval_f64(env),
        }
    }

    fn eg_eval_i64(&self, env: &HashMap<String, i64>) -> i64 {
        match self {
            EgExpr::Num(v) => *v,
            EgExpr::Sym(s) => env.get(s).copied().unwrap_or(1),
            EgExpr::Un("neg", a) => a.eg_eval_i64(env).wrapping_neg(),
            EgExpr::Un("bnot", a) => !a.eg_eval_i64(env),
            EgExpr::Un("tnot", a) => (-a.eg_eval_i64(env).clamp(-1, 1)).clamp(-1, 1),
            EgExpr::Un(_, a) => a.eg_eval_i64(env),
            EgExpr::Bin("+", a, b) => a.eg_eval_i64(env).wrapping_add(b.eg_eval_i64(env)),
            EgExpr::Bin("-", a, b) => a.eg_eval_i64(env).wrapping_sub(b.eg_eval_i64(env)),
            EgExpr::Bin("*", a, b) => a.eg_eval_i64(env).wrapping_mul(b.eg_eval_i64(env)),
            EgExpr::Bin("/", a, b) => {
                let d = b.eg_eval_i64(env);
                if d == 0 { 0 } else { a.eg_eval_i64(env).wrapping_div(d) }
            }
            EgExpr::Bin("&", a, b) => a.eg_eval_i64(env) & b.eg_eval_i64(env),
            EgExpr::Bin("|", a, b) => a.eg_eval_i64(env) | b.eg_eval_i64(env),
            EgExpr::Bin("^", a, b) => a.eg_eval_i64(env) ^ b.eg_eval_i64(env),
            EgExpr::Bin("shl", a, b) => a.eg_eval_i64(env).wrapping_shl((b.eg_eval_i64(env) as u32) & 15),
            EgExpr::Bin("shr", a, b) => a.eg_eval_i64(env).wrapping_shr((b.eg_eval_i64(env) as u32) & 15),
            EgExpr::Bin("min", a, b) => a.eg_eval_i64(env).min(b.eg_eval_i64(env)),
            EgExpr::Bin("max", a, b) => a.eg_eval_i64(env).max(b.eg_eval_i64(env)),
            EgExpr::Bin("tand", a, b) => a.eg_eval_i64(env).clamp(-1, 1).min(b.eg_eval_i64(env).clamp(-1, 1)),
            EgExpr::Bin("tor", a, b) => a.eg_eval_i64(env).clamp(-1, 1).max(b.eg_eval_i64(env).clamp(-1, 1)),
            EgExpr::Bin(_, a, _) => a.eg_eval_i64(env),
            EgExpr::Tri(_, a, b, c) => a.eg_eval_i64(env).wrapping_mul(b.eg_eval_i64(env)).wrapping_add(c.eg_eval_i64(env)),
        }
    }

    pub(crate) fn eg_collect_syms(&self, out: &mut Vec<String>) {
        match self {
            EgExpr::Num(_) => {}
            EgExpr::Sym(s) => { if !out.contains(s) { out.push(s.clone()); } }
            EgExpr::Un(_, a) => a.eg_collect_syms(out),
            EgExpr::Bin(_, a, b) => { a.eg_collect_syms(out); b.eg_collect_syms(out); }
            EgExpr::Tri(_, a, b, c) => { a.eg_collect_syms(out); b.eg_collect_syms(out); c.eg_collect_syms(out); }
        }
    }
}

fn eg_has_trit_op(e: &EgExpr) -> bool {
    match e {
        EgExpr::Un("tnot", a) => { let _ = a; true }
        EgExpr::Bin("tand" | "tor", _, _) => true,
        EgExpr::Un(_, a) => eg_has_trit_op(a),
        EgExpr::Bin(_, a, b) => eg_has_trit_op(a) || eg_has_trit_op(b),
        _ => false,
    }
}

pub fn eg_verify_equiv(orig: &EgExpr, opt: &EgExpr) -> bool {
    let mut syms = Vec::new();
    orig.eg_collect_syms(&mut syms);
    opt.eg_collect_syms(&mut syms);
    let use_fp = orig.eg_uses_float_ops() || opt.eg_uses_float_ops();
    let is_trit = eg_has_trit_op(orig) || eg_has_trit_op(opt);
    let test_i: [i64; 6] = [0, 1, -1, 7, -13, 29];
    let test_f: [f64; 6] = [0.0, 0.75, -1.25, 2.5, -3.75, 5.2];
    for env_i in 0..6usize {
        if use_fp {
            let mut env = HashMap::new();
            for (si, s) in syms.iter().enumerate() {
                env.insert(s.clone(), test_f[(env_i + si) % test_f.len()]);
            }
            let va = orig.eg_eval_f64(&env);
            let vb = opt.eg_eval_f64(&env);
            if !va.is_finite() || !vb.is_finite() { return false; }
            let tol = 1e-5 * va.abs().max(1.0);
            if (va - vb).abs() > tol { return false; }
        } else {
            let mut env = HashMap::new();
            for (si, s) in syms.iter().enumerate() {
                let val = if is_trit {
                    (((env_i + si) % 3) as i64) - 1
                } else {
                    test_i[(env_i + si) % test_i.len()]
                };
                env.insert(s.clone(), val);
            }
            if orig.eg_eval_i64(&env) != opt.eg_eval_i64(&env) {
                return false;
            }
        }
    }
    true
}

fn eg_node_to_expr(node: &EgNode, best: &HashMap<EClassId, (u32, EgExpr)>, g: &EGraph) -> Option<EgExpr> {
    let sub = |c: EClassId| best.get(&g.eg_find(c)).map(|p| Box::new(p.1.clone()));
    Some(match node {
        EgNode::Num(v) => EgExpr::Num(*v),
        EgNode::Sym(s) => EgExpr::Sym(s.clone()),
        EgNode::Neg(a) => EgExpr::Un("neg", sub(*a)?),
        EgNode::Pow2(a) => EgExpr::Un("pow2", sub(*a)?),
        EgNode::Sqrt(a) => EgExpr::Un("sqrt", sub(*a)?),
        EgNode::Rsqrt(a) => EgExpr::Un("rsqrt", sub(*a)?),
        EgNode::Asinh(a) => EgExpr::Un("asinh", sub(*a)?),
        EgNode::Sinh(a) => EgExpr::Un("sinh", sub(*a)?),
        EgNode::Cosh(a) => EgExpr::Un("cosh", sub(*a)?),
        EgNode::Abs(a) => EgExpr::Un("abs", sub(*a)?),
        EgNode::BitNot(a) => EgExpr::Un("bnot", sub(*a)?),
        EgNode::TritNot(a) => EgExpr::Un("tnot", sub(*a)?),
        EgNode::Add(a, b) => EgExpr::Bin("+", sub(*a)?, sub(*b)?),
        EgNode::Sub(a, b) => EgExpr::Bin("-", sub(*a)?, sub(*b)?),
        EgNode::Mul(a, b) => EgExpr::Bin("*", sub(*a)?, sub(*b)?),
        EgNode::Div(a, b) => EgExpr::Bin("/", sub(*a)?, sub(*b)?),
        EgNode::BitAnd(a, b) => EgExpr::Bin("&", sub(*a)?, sub(*b)?),
        EgNode::BitOr(a, b) => EgExpr::Bin("|", sub(*a)?, sub(*b)?),
        EgNode::BitXor(a, b) => EgExpr::Bin("^", sub(*a)?, sub(*b)?),
        EgNode::Shl(a, b) => EgExpr::Bin("shl", sub(*a)?, sub(*b)?),
        EgNode::Shr(a, b) => EgExpr::Bin("shr", sub(*a)?, sub(*b)?),
        EgNode::Min(a, b) => EgExpr::Bin("min", sub(*a)?, sub(*b)?),
        EgNode::Max(a, b) => EgExpr::Bin("max", sub(*a)?, sub(*b)?),
        EgNode::TritAnd(a, b) => EgExpr::Bin("tand", sub(*a)?, sub(*b)?),
        EgNode::TritOr(a, b) => EgExpr::Bin("tor", sub(*a)?, sub(*b)?),
        EgNode::Fma(a, b, c) => EgExpr::Tri("fma", sub(*a)?, sub(*b)?, sub(*c)?),
    })
}

pub fn eg_extract_best(g: &EGraph, root: EClassId, model: EgCostModel) -> Option<(u32, EgExpr)> {
    let mut best: HashMap<EClassId, (u32, EgExpr)> = HashMap::new();
    for _ in 0..16 {
        let mut changed = false;
        for ci in 0..g.classes.len() {
            if g.parent[ci] != ci as EClassId { continue; }
            let cid = ci as EClassId;
            for n in &g.classes[ci].nodes {
                let mut total = n.eg_node_cost(model);
                let mut ready = true;
                for ch in n.eg_children() {
                    if let Some((cc, _)) = best.get(&g.eg_find(ch)) {
                        total = total.saturating_add(*cc);
                    } else {
                        ready = false;
                        break;
                    }
                }
                if !ready { continue; }
                let better = best.get(&cid).is_none_or(|(cur, _)| total < *cur);
                if better {
                    if let Some(ex) = eg_node_to_expr(n, &best, g) {
                        best.insert(cid, (total, ex));
                        changed = true;
                    }
                }
            }
        }
        if !changed { break; }
    }
    best.remove(&g.eg_find(root))
}

struct EgParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> EgParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }
    fn parse_bitor(&mut self) -> Result<EgExpr, String> {
        let mut l = self.parse_bitxor()?;
        while self.peek() == Some(b'|') { self.pos += 1; l = EgExpr::Bin("|", Box::new(l), Box::new(self.parse_bitxor()?)); }
        Ok(l)
    }
    fn parse_bitxor(&mut self) -> Result<EgExpr, String> {
        let mut l = self.parse_bitand()?;
        while self.peek() == Some(b'^') { self.pos += 1; l = EgExpr::Bin("^", Box::new(l), Box::new(self.parse_bitand()?)); }
        Ok(l)
    }
    fn parse_bitand(&mut self) -> Result<EgExpr, String> {
        let mut l = self.eg_parse_add()?;
        while self.peek() == Some(b'&') { self.pos += 1; l = EgExpr::Bin("&", Box::new(l), Box::new(self.eg_parse_add()?)); }
        Ok(l)
    }
    fn eg_parse_add(&mut self) -> Result<EgExpr, String> {
        let mut l = self.eg_parse_mul()?;
        while let Some(op) = self.peek() {
            if op == b'+' { self.pos += 1; l = EgExpr::Bin("+", Box::new(l), Box::new(self.eg_parse_mul()?)); }
            else if op == b'-' { self.pos += 1; l = EgExpr::Bin("-", Box::new(l), Box::new(self.eg_parse_mul()?)); }
            else { break; }
        }
        Ok(l)
    }
    fn eg_parse_mul(&mut self) -> Result<EgExpr, String> {
        let mut l = self.eg_parse_unary()?;
        while let Some(op) = self.peek() {
            if op == b'*' { self.pos += 1; l = EgExpr::Bin("*", Box::new(l), Box::new(self.eg_parse_unary()?)); }
            else if op == b'/' { self.pos += 1; l = EgExpr::Bin("/", Box::new(l), Box::new(self.eg_parse_unary()?)); }
            else { break; }
        }
        Ok(l)
    }
    fn eg_parse_unary(&mut self) -> Result<EgExpr, String> {
        match self.peek() {
            Some(b'-') => { self.pos += 1; Ok(EgExpr::Un("neg", Box::new(self.eg_parse_unary()?))) }
            Some(b'~') => { self.pos += 1; Ok(EgExpr::Un("bnot", Box::new(self.eg_parse_unary()?))) }
            _ => self.parse_atom(),
        }
    }
    fn parse_atom(&mut self) -> Result<EgExpr, String> {
        let b = self.peek().ok_or_else(|| "unexpected eof".to_string())?;
        if b == b'(' {
            self.pos += 1;
            let e = self.parse_bitor()?;
            if self.peek() != Some(b')') { return Err("expected ')'".into()); }
            self.pos += 1;
            return Ok(e);
        }
        if b.is_ascii_digit() {
            let st = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() { self.pos += 1; }
            let s = std::str::from_utf8(&self.bytes[st..self.pos]).map_err(|_| "bad num".to_string())?;
            return Ok(EgExpr::Num(s.parse::<i64>().map_err(|_| "num overflow".to_string())?));
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let st = self.pos;
            while self.pos < self.bytes.len() && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_') {
                self.pos += 1;
            }
            let ident = std::str::from_utf8(&self.bytes[st..self.pos]).map_err(|_| "bad ident".to_string())?.to_string();
            if self.peek() == Some(b'(') {
                self.pos += 1;
                let mut args = Vec::new();
                if self.peek() != Some(b')') {
                    loop {
                        args.push(self.parse_bitor()?);
                        if self.peek() == Some(b',') { self.pos += 1; } else { break; }
                    }
                }
                if self.peek() != Some(b')') { return Err("expected ')'".into()); }
                self.pos += 1;
                let low = ident.to_ascii_lowercase();
                return match (low.as_str(), args.len()) {
                    ("neg", 1) => Ok(EgExpr::Un("neg", Box::new(args.remove(0)))),
                    ("pow2", 1) => Ok(EgExpr::Un("pow2", Box::new(args.remove(0)))),
                    ("sqrt", 1) => Ok(EgExpr::Un("sqrt", Box::new(args.remove(0)))),
                    ("rsqrt", 1) => Ok(EgExpr::Un("rsqrt", Box::new(args.remove(0)))),
                    ("asinh", 1) => Ok(EgExpr::Un("asinh", Box::new(args.remove(0)))),
                    ("sinh", 1) => Ok(EgExpr::Un("sinh", Box::new(args.remove(0)))),
                    ("cosh", 1) => Ok(EgExpr::Un("cosh", Box::new(args.remove(0)))),
                    ("abs", 1) => Ok(EgExpr::Un("abs", Box::new(args.remove(0)))),
                    ("bnot", 1) => Ok(EgExpr::Un("bnot", Box::new(args.remove(0)))),
                    ("tnot", 1) => Ok(EgExpr::Un("tnot", Box::new(args.remove(0)))),
                    ("shl", 2) => { let b = args.pop(); let a = args.pop(); match (a, b) { (Some(x), Some(y)) => Ok(EgExpr::Bin("shl", Box::new(x), Box::new(y))), _ => Err("shl arity".into()) } }
                    ("shr", 2) => { let b = args.pop(); let a = args.pop(); match (a, b) { (Some(x), Some(y)) => Ok(EgExpr::Bin("shr", Box::new(x), Box::new(y))), _ => Err("shr arity".into()) } }
                    ("min", 2) => { let b = args.pop(); let a = args.pop(); match (a, b) { (Some(x), Some(y)) => Ok(EgExpr::Bin("min", Box::new(x), Box::new(y))), _ => Err("min arity".into()) } }
                    ("max", 2) => { let b = args.pop(); let a = args.pop(); match (a, b) { (Some(x), Some(y)) => Ok(EgExpr::Bin("max", Box::new(x), Box::new(y))), _ => Err("max arity".into()) } }
                    ("tand", 2) => { let b = args.pop(); let a = args.pop(); match (a, b) { (Some(x), Some(y)) => Ok(EgExpr::Bin("tand", Box::new(x), Box::new(y))), _ => Err("tand arity".into()) } }
                    ("tor", 2) => { let b = args.pop(); let a = args.pop(); match (a, b) { (Some(x), Some(y)) => Ok(EgExpr::Bin("tor", Box::new(x), Box::new(y))), _ => Err("tor arity".into()) } }
                    ("fma", 3) => { let c = args.pop(); let b = args.pop(); let a = args.pop(); match (a, b, c) { (Some(x), Some(y), Some(z)) => Ok(EgExpr::Tri("fma", Box::new(x), Box::new(y), Box::new(z))), _ => Err("fma arity".into()) } }
                    _ => Err(format!("unknown fn {}({})", ident, args.len())),
                };
            }
            return Ok(EgExpr::Sym(ident));
        }
        Err(format!("unexpected char '{}'", b as char))
    }
}

pub fn eg_parse_expr(src: &str) -> Result<EgExpr, String> {
    let mut p = EgParser { bytes: src.trim().as_bytes(), pos: 0 };
    let e = p.parse_bitor()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err("trailing tokens".into());
    }
    Ok(e)
}

#[derive(Clone, Debug)]
pub struct EgOptReport {
    pub orig_expr: String,
    pub opt_expr: String,
    pub cost_before: u32,
    pub cost_after: u32,
    pub saved_pct: f32,
    pub eclasses: usize,
    pub enodes: usize,
    pub equiv_space_log2: f32,
    pub iters: usize,
    pub verified_equiv: bool,
}

#[derive(Clone, Debug, Default)]
pub struct EgLemma {
    pub orig: String,
    pub opt: String,
    pub cost_before: u32,
    pub cost_after: u32,
    pub save_pct: f32,
}

#[derive(Clone, Debug, Default)]
pub struct EgSummary {
    pub exists: bool,
    pub runs: u64,
    pub rule_count: usize,
    pub lemma_count: usize,
    pub mean_save_pct: f32,
    pub equiv_space_log2: f32,
    pub verified_ok: usize,
    pub verified_total: usize,
    pub lemmas: Vec<EgLemma>,
    pub compact_line: String,
}

#[derive(Clone, Debug, Default)]
pub struct EgBenchReport {
    pub cases_total: usize,
    pub verified_ok: usize,
    pub total_cost_before: u32,
    pub total_cost_after: u32,
    pub mean_save_pct: f32,
    pub max_equiv_log2: f32,
    pub summary: String,
}

fn eg_ckpt_path(ws: &Path) -> PathBuf {
    ws.join(EG_CKPT_REL)
}

fn eg_reconstruct_choice(
    cid: usize,
    classes: &[&EgClass],
    id_map: &HashMap<EClassId, usize>,
    g: &EGraph,
    chosen: &[usize],
    visiting: &mut [bool],
    depth: usize,
) -> Option<EgExpr> {
    if depth > 32 || cid >= classes.len() || visiting[cid] {
        return None;
    }
    let ni = *chosen.get(cid)?;
    let node = classes[cid].nodes.get(ni)?;
    visiting[cid] = true;
    let map_c = |c: EClassId, vis: &mut [bool]| -> Option<Box<EgExpr>> {
        let rc = g.eg_find(c);
        let mapped = *id_map.get(&rc)?;
        eg_reconstruct_choice(mapped, classes, id_map, g, chosen, vis, depth + 1).map(Box::new)
    };
    let res = match node {
        EgNode::Num(v) => Some(EgExpr::Num(*v)),
        EgNode::Sym(s) => Some(EgExpr::Sym(s.clone())),
        EgNode::Neg(a) => Some(EgExpr::Un("neg", map_c(*a, visiting)?)),
        EgNode::Pow2(a) => Some(EgExpr::Un("pow2", map_c(*a, visiting)?)),
        EgNode::Sqrt(a) => Some(EgExpr::Un("sqrt", map_c(*a, visiting)?)),
        EgNode::Rsqrt(a) => Some(EgExpr::Un("rsqrt", map_c(*a, visiting)?)),
        EgNode::Asinh(a) => Some(EgExpr::Un("asinh", map_c(*a, visiting)?)),
        EgNode::Sinh(a) => Some(EgExpr::Un("sinh", map_c(*a, visiting)?)),
        EgNode::Cosh(a) => Some(EgExpr::Un("cosh", map_c(*a, visiting)?)),
        EgNode::Abs(a) => Some(EgExpr::Un("abs", map_c(*a, visiting)?)),
        EgNode::BitNot(a) => Some(EgExpr::Un("bnot", map_c(*a, visiting)?)),
        EgNode::TritNot(a) => Some(EgExpr::Un("tnot", map_c(*a, visiting)?)),
        EgNode::Add(a, b) => Some(EgExpr::Bin("+", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Sub(a, b) => Some(EgExpr::Bin("-", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Mul(a, b) => Some(EgExpr::Bin("*", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Div(a, b) => Some(EgExpr::Bin("/", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::BitAnd(a, b) => Some(EgExpr::Bin("&", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::BitOr(a, b) => Some(EgExpr::Bin("|", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::BitXor(a, b) => Some(EgExpr::Bin("^", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Shl(a, b) => Some(EgExpr::Bin("shl", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Shr(a, b) => Some(EgExpr::Bin("shr", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Min(a, b) => Some(EgExpr::Bin("min", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Max(a, b) => Some(EgExpr::Bin("max", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::TritAnd(a, b) => Some(EgExpr::Bin("tand", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::TritOr(a, b) => Some(EgExpr::Bin("tor", map_c(*a, visiting)?, map_c(*b, visiting)?)),
        EgNode::Fma(a, b, c) => Some(EgExpr::Tri(
            "fma",
            map_c(*a, visiting)?,
            map_c(*b, visiting)?,
            map_c(*c, visiting)?,
        )),
    };
    visiting[cid] = false;
    res
}

/// Exact RC2 MaxSAT shared-DAG extractor for compact saturated e-graphs (`<= 24` classes, `<= 96` nodes).
pub fn eg_extract_best_dag_maxsat(g: &EGraph, root: EClassId, model: EgCostModel) -> Option<(u32, EgExpr)> {
    let mut live_ids: Vec<EClassId> = Vec::new();
    let mut id_map: HashMap<EClassId, usize> = HashMap::new();
    let mut classes_ref: Vec<&EgClass> = Vec::new();
    let mut total_nodes = 0usize;
    for ci in 0..g.classes.len() {
        if g.parent[ci] != ci as EClassId {
            continue;
        }
        let cid = ci as EClassId;
        id_map.insert(cid, live_ids.len());
        live_ids.push(cid);
        classes_ref.push(&g.classes[ci]);
        total_nodes += g.classes[ci].nodes.len();
    }
    let k = live_ids.len();
    if k == 0 || k > 24 || total_nodes > 96 {
        return None;
    }
    let root_idx = *id_map.get(&g.eg_find(root))?;
    let mut specs: Vec<Vec<EGraphNodeSpec>> = Vec::with_capacity(k);
    for cls in &classes_ref {
        let mut row = Vec::with_capacity(cls.nodes.len());
        for n in &cls.nodes {
            let mut ch = Vec::new();
            let mut valid = true;
            for c in n.eg_children() {
                if let Some(&mc) = id_map.get(&g.eg_find(c)) {
                    ch.push(mc);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid {
                return None;
            }
            row.push(EGraphNodeSpec {
                cost: n.eg_node_cost(model) as u64,
                children: ch,
            });
        }
        specs.push(row);
    }
    let (dag_cost, chosen) = hsat_mx_extract_egraph_optimal(root_idx, &specs)?;
    let mut visiting = vec![false; k];
    let expr = eg_reconstruct_choice(root_idx, &classes_ref, &id_map, g, &chosen, &mut visiting, 0)?;
    Some((dag_cost as u32, expr))
}

pub fn egraph_saturate_and_extract(
    expr_str: &str,
    model: EgCostModel,
    max_iters: usize,
) -> Result<EgOptReport, String> {
    egraph_saturate_and_extract_ex(expr_str, model, max_iters, true)
}

pub fn egraph_saturate_and_extract_ex(
    expr_str: &str,
    model: EgCostModel,
    max_iters: usize,
    allow_int_shifts: bool,
) -> Result<EgOptReport, String> {
    let orig = eg_parse_expr(expr_str)?;
    let cost_before = orig.eg_cost(model);
    let mut g = EGraph::eg_new();
    g.eg_set_allow_int_shifts(allow_int_shifts);
    let root = orig.eg_insert_into(&mut g);
    let iters = g.eg_saturate(max_iters);
    let (mut cost_ext, mut opt_ext) = eg_extract_best(&g, root, model).unwrap_or((cost_before, orig.clone()));
    if g.eg_live_classes() <= 24 {
        if let Some((dag_cost, dag_expr)) = eg_extract_best_dag_maxsat(&g, root, model) {
            if eg_verify_equiv(&orig, &dag_expr) && (dag_expr.eg_cost(model) <= cost_ext || dag_cost < cost_ext) {
                let d_tree = dag_expr.eg_cost(model);
                cost_ext = dag_cost.min(d_tree);
                opt_ext = dag_expr;
            }
        }
    }
    let verified = eg_verify_equiv(&orig, &opt_ext);
    let (cost_after, chosen) = if verified && cost_ext <= cost_before {
        (cost_ext, opt_ext)
    } else {
        (cost_before, orig.clone())
    };
    let saved_pct = if cost_before > 0 {
        ((cost_before as f32 - cost_after as f32) * 100.0 / (cost_before as f32)).max(0.0)
    } else {
        0.0
    };
    Ok(EgOptReport {
        orig_expr: orig.eg_format(),
        opt_expr: chosen.eg_format(),
        cost_before,
        cost_after,
        saved_pct,
        eclasses: g.eg_live_classes(),
        enodes: g.hashcons.len(),
        equiv_space_log2: g.eg_equiv_space_log2(),
        iters,
        verified_equiv: verified,
    })
}

pub fn read_egraph_summary(ws: &Path) -> EgSummary {
    let Some((raw, _)) = read_text_with_backup(&eg_ckpt_path(ws), "DCEGR1|") else {
        return EgSummary {
            rule_count: EG_RULE_COUNT,
            compact_line: format!("rules={}|lem=0|save=0.0%|ver=0/0", EG_RULE_COUNT),
            ..EgSummary::default()
        };
    };
    let mut s = EgSummary { exists: true, rule_count: EG_RULE_COUNT, ..EgSummary::default() };
    for line in raw.lines() {
        if let Some(rest) = line.trim().strip_prefix("DCEGR1|") {
            for kv in rest.split('|') {
                let Some((k, v)) = kv.split_once('=') else { continue; };
                match k {
                    "runs" => s.runs = v.parse().unwrap_or(0),
                    "save" => s.mean_save_pct = v.parse().unwrap_or(0.0),
                    "log2" => s.equiv_space_log2 = v.parse().unwrap_or(0.0),
                    "vok" => s.verified_ok = v.parse().unwrap_or(0),
                    "vtot" => s.verified_total = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
        } else if let Some(rest) = line.trim().strip_prefix("LEMMA|") {
            let mut l = EgLemma::default();
            for kv in rest.split('|') {
                let Some((k, v)) = kv.split_once('=') else { continue; };
                match k {
                    "orig" => l.orig = v.to_string(),
                    "opt" => l.opt = v.to_string(),
                    "cb" => l.cost_before = v.parse().unwrap_or(0),
                    "ca" => l.cost_after = v.parse().unwrap_or(0),
                    "sp" => l.save_pct = v.parse().unwrap_or(0.0),
                    _ => {}
                }
            }
            if !l.orig.is_empty() && s.lemmas.len() < EG_MAX_LEMMAS {
                s.lemmas.push(l);
            }
        }
    }
    s.lemma_count = s.lemmas.len();
    s.compact_line = format!(
        "rules={}|lem={}|save={:.1}%|log2={:.1}|ver={}/{}",
        s.rule_count, s.lemma_count, s.mean_save_pct, s.equiv_space_log2, s.verified_ok, s.verified_total
    );
    s
}

pub fn eg_save_summary(ws: &Path, s: &EgSummary) -> Result<(), String> {
    let mut txt = format!(
        "DCEGR1|runs={}|rules={}|save={:.2}|log2={:.2}|vok={}|vtot={}|ts={}\n",
        s.runs, EG_RULE_COUNT, s.mean_save_pct, s.equiv_space_log2, s.verified_ok, s.verified_total, now_secs()
    );
    for l in s.lemmas.iter().take(EG_MAX_LEMMAS) {
        txt.push_str(&format!(
            "LEMMA|orig={}|opt={}|cb={}|ca={}|sp={:.1}\n",
            sanitize_field(&l.orig),
            sanitize_field(&l.opt),
            l.cost_before,
            l.cost_after,
            l.save_pct
        ));
    }
    write_durable_with_backup(&eg_ckpt_path(ws), txt.as_bytes())
}

pub fn egraph_benchmark_suite(ws: &Path) -> EgBenchReport {
    let cases = [
        "a * b + c",
        "1 / sqrt(x)",
        "(x * a + x * b) + 0",
        "x * 8",
        "(a | (a & b)) ^ 0",
        "~a | ~b",
        "asinh(-x) + (y - y)",
        "tor(tnot(a), tnot(b))",
    ];
    let _ = hf_asinh_fast_f32(1.0);
    let _ = poly4_cheb_enc16(0);
    let mut cur = read_egraph_summary(ws);
    let mut rep = EgBenchReport { cases_total: cases.len(), ..EgBenchReport::default() };
    let mut sp_sum = 0.0_f32;
    for expr in cases {
        if let Ok(r) = egraph_saturate_and_extract(expr, EgCostModel::Latency, 6) {
            if r.verified_equiv { rep.verified_ok += 1; }
            rep.total_cost_before += r.cost_before;
            rep.total_cost_after += r.cost_after;
            sp_sum += r.saved_pct;
            if r.equiv_space_log2 > rep.max_equiv_log2 {
                rep.max_equiv_log2 = r.equiv_space_log2;
            }
            if r.verified_equiv && r.cost_after < r.cost_before {
                let exists = cur.lemmas.iter().any(|l| l.orig == r.orig_expr);
                if !exists && cur.lemmas.len() < EG_MAX_LEMMAS {
                    cur.lemmas.push(EgLemma {
                        orig: r.orig_expr,
                        opt: r.opt_expr,
                        cost_before: r.cost_before,
                        cost_after: r.cost_after,
                        save_pct: r.saved_pct,
                    });
                }
            }
        }
    }
    rep.mean_save_pct = sp_sum / (cases.len() as f32);
    cur.runs = cur.runs.saturating_add(1);
    cur.mean_save_pct = rep.mean_save_pct;
    cur.equiv_space_log2 = rep.max_equiv_log2;
    cur.verified_ok = rep.verified_ok;
    cur.verified_total = rep.cases_total;
    cur.lemma_count = cur.lemmas.len();
    let _ = eg_save_summary(ws, &cur);
    rep.summary = format!(
        "verified={}/{}|cost={}->{}|save={:.1}%|log2={:.2}|lemmas={}|rules={}",
        rep.verified_ok, rep.cases_total, rep.total_cost_before, rep.total_cost_after,
        rep.mean_save_pct, rep.max_equiv_log2, cur.lemma_count, EG_RULE_COUNT
    );
    rep
}

pub fn dispatch_egraph_cli(ws: &Path, idx: usize, arg_raw: &str) -> (bool, String) {
    let tr = arg_raw.trim();
    let low = tr.to_ascii_lowercase();
    if low == "bench" {
        let r = egraph_benchmark_suite(ws);
        return (false, format!("{}|U|EGRAPH_BENCH|OK|{}", idx, r.summary));
    }
    if low == "rules" {
        return (
            false,
            format!(
                "{}|U|EGRAPH_RULES|OK|count={}|domains=[alg,fma,rsqrt,asinh,shift,bitwise,demorgan,absorption,kleene_trit]",
                idx, EG_RULE_COUNT
            ),
        );
    }
    if let Some(expr) = tr.strip_prefix("opt=") {
        return match egraph_saturate_and_extract(expr.trim(), EgCostModel::Latency, 6) {
            Ok(r) => (
                false,
                format!(
                    "{}|U|EGRAPH_OPT|OK|orig={}|opt={}|cost={}->{}|save={:.1}%|ver={}|classes={}|nodes={}|log2={:.2}",
                    idx, r.orig_expr, r.opt_expr, r.cost_before, r.cost_after,
                    r.saved_pct, r.verified_equiv, r.eclasses, r.enodes, r.equiv_space_log2
                ),
            ),
            Err(e) => (true, format!("{}|U|EGRAPH_OPT|ERR|{}", idx, e)),
        };
    }
    let s = read_egraph_summary(ws);
    (false, format!("{}|U|EGRAPH|OK|{}|exists={}", idx, s.compact_line, s.exists))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn eg_fma_rsqrt_shift_and_logic_identities_reduce_cost_soundly() {
        let r_fma = egraph_saturate_and_extract("a * b + c", EgCostModel::Latency, 6).expect("fma");
        assert!(r_fma.verified_equiv && r_fma.cost_after < r_fma.cost_before, "{:?}", r_fma);
        assert!(r_fma.opt_expr.contains("fma"), "{:?}", r_fma);

        let r_rsq = egraph_saturate_and_extract("1 / sqrt(x)", EgCostModel::Latency, 6).expect("rsqrt");
        assert!(r_rsq.verified_equiv && r_rsq.opt_expr.contains("rsqrt"), "{:?}", r_rsq);

        let r_shl = egraph_saturate_and_extract("x * 8", EgCostModel::Latency, 6).expect("shift");
        assert!(r_shl.verified_equiv && r_shl.opt_expr.contains("shl"), "{:?}", r_shl);

        let r_abs = egraph_saturate_and_extract("a | (a & b)", EgCostModel::Latency, 6).expect("abs");
        assert!(r_abs.verified_equiv && r_abs.opt_expr == "a", "{:?}", r_abs);

        let r_dm = egraph_saturate_and_extract("~~x", EgCostModel::Latency, 6).expect("notnot");
        assert!(r_dm.verified_equiv && r_dm.opt_expr == "x", "{:?}", r_dm);

        let r_bdm = egraph_saturate_and_extract("~a | ~b", EgCostModel::Latency, 6).expect("bit_dm");
        assert!(r_bdm.verified_equiv && r_bdm.cost_after < r_bdm.cost_before, "{:?}", r_bdm);
        assert!(r_bdm.opt_expr.contains('~') && r_bdm.opt_expr.contains('&'), "{:?}", r_bdm);

        let r_kdm = egraph_saturate_and_extract("tor(tnot(a), tnot(b))", EgCostModel::Latency, 6).expect("kleene_dm");
        assert!(r_kdm.verified_equiv && r_kdm.cost_after < r_kdm.cost_before, "{:?}", r_kdm);
        assert!(r_kdm.opt_expr.contains("tnot") && r_kdm.opt_expr.contains("tand"), "{:?}", r_kdm);

        let r_kid = egraph_saturate_and_extract("tand(a, a)", EgCostModel::Latency, 6).expect("kleene_idem");
        assert!(r_kid.verified_equiv && r_kid.opt_expr == "a", "{:?}", r_kid);
    }

    #[test]
    fn eg_benchmark_suite_and_bak_roundtrip() {
        let dir = std::env::temp_dir().join(format!("stackc_eg_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let br = egraph_benchmark_suite(&dir);
        assert_eq!(br.verified_ok, br.cases_total, "bench={}", br.summary);
        assert!(br.total_cost_after < br.total_cost_before, "bench={}", br.summary);
        let loaded = read_egraph_summary(&dir);
        assert!(loaded.exists && loaded.lemma_count >= 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn eg_maxsat_dag_extraction_preserves_exact_equiv_and_cost() {
        let orig = eg_parse_expr("(a + b) * (a + b)").expect("parse");
        let mut g = EGraph::eg_new();
        let root = orig.eg_insert_into(&mut g);
        g.eg_saturate(3);
        let (dag_cost, dag_expr) = eg_extract_best_dag_maxsat(&g, root, EgCostModel::Latency)
            .expect("maxsat dag extract");
        assert!(eg_verify_equiv(&orig, &dag_expr));
        assert!(dag_cost <= orig.eg_cost(EgCostModel::Latency), "dag_cost={} orig={}", dag_cost, orig.eg_cost(EgCostModel::Latency));
        let rep = egraph_saturate_and_extract("(a + b) * (a + b)", EgCostModel::Latency, 4).expect("rep");
        assert!(rep.verified_equiv && rep.cost_after <= rep.cost_before);
    }
}
