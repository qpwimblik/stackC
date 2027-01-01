//! Flat register-based bytecode fast-path VM for pure/loop/list stackC functions.

use std::collections::HashMap;

use crate::ast::{Expr, FnDecl, Stmt};
use crate::tokens::infer_preset_type;
use crate::vm_types::Value;

#[derive(Debug, Clone)]
pub enum BcOp {
    LoadI64(u16, i64),
    LoadF64(u16, f64),
    LoadBool(u16, bool),
    LoadVoid(u16),
    Mov(u16, u16),
    Add(u16, u16, u16),
    Sub(u16, u16, u16),
    Mul(u16, u16, u16),
    Div(u16, u16, u16),
    Mod(u16, u16, u16),
    Eq(u16, u16, u16),
    Ne(u16, u16, u16),
    Lt(u16, u16, u16),
    Le(u16, u16, u16),
    Gt(u16, u16, u16),
    Ge(u16, u16, u16),
    Neg(u16, u16),
    Not(u16, u16),
    BitAnd(u16, u16, u16),
    BitOr(u16, u16, u16),
    BitXor(u16, u16, u16),
    BitShl(u16, u16, u16),
    BitShr(u16, u16, u16),
    Sin(u16, u16),
    Cos(u16, u16),
    Sqrt(u16, u16),
    Rsqrt(u16, u16),
    Abs(u16, u16),
    Floor(u16, u16),
    Ceil(u16, u16),
    Exp(u16, u16),
    Log(u16, u16),
    ToInt(u16, u16),
    ToFloat(u16, u16),
    ToBool(u16, u16),
    Pow(u16, u16, u16),
    Min2(u16, u16, u16),
    Max2(u16, u16, u16),
    Fma(u16, u16, u16, u16),
    Clamp(u16, u16, u16, u16),
    Select(u16, u16, u16, u16),
    ListGet(u16, u16, u16),
    ListSet(u16, u16, u16),
    ListLen(u16, u16),
    Jmp(usize),
    JmpIfFalse(u16, usize),
    JmpIfTrue(u16, usize),
    ForCheck {
        cur: u16,
        end: u16,
        step: u16,
        exit_pc: usize,
    },
    ForStepI64 {
        cur: u16,
        end: u16,
        step: u16,
        body_pc: usize,
    },
    Ret(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumTy {
    I64,
    F64,
    Bool,
}

#[derive(Debug, Clone, Copy)]
pub enum BcNumOp {
    LoadU64(u16, u64),
    Mov(u16, u16),
    AddI64(u16, u16, u16),
    SubI64(u16, u16, u16),
    MulI64(u16, u16, u16),
    ModI64(u16, u16, u16),
    BitAndI64(u16, u16, u16),
    BitOrI64(u16, u16, u16),
    BitXorI64(u16, u16, u16),
    BitShlI64(u16, u16, u16),
    BitShrI64(u16, u16, u16),
    NegI64(u16, u16),
    I64ToF64(u16, u16),
    F64ToI64(u16, u16),
    BoolToF64(u16, u16),
    BoolToI64(u16, u16),
    ToBoolI64(u16, u16),
    ToBoolF64(u16, u16),
    AddF64(u16, u16, u16),
    SubF64(u16, u16, u16),
    MulF64(u16, u16, u16),
    DivF64(u16, u16, u16),
    DivI64ToF64(u16, u16, u16),
    ModF64(u16, u16, u16),
    NegF64(u16, u16),
    FmaF64(u16, u16, u16, u16),
    SinF64(u16, u16),
    CosF64(u16, u16),
    SqrtF64(u16, u16),
    RsqrtF64(u16, u16),
    AbsF64(u16, u16),
    FloorF64(u16, u16),
    CeilF64(u16, u16),
    ExpF64(u16, u16),
    LogF64(u16, u16),
    PowF64(u16, u16, u16),
    MinF64(u16, u16, u16),
    MaxF64(u16, u16, u16),
    ClampF64(u16, u16, u16, u16),
    EqI64(u16, u16, u16),
    NeI64(u16, u16, u16),
    LtI64(u16, u16, u16),
    LeI64(u16, u16, u16),
    GtI64(u16, u16, u16),
    GeI64(u16, u16, u16),
    EqF64(u16, u16, u16),
    NeF64(u16, u16, u16),
    LtF64(u16, u16, u16),
    LeF64(u16, u16, u16),
    GtF64(u16, u16, u16),
    GeF64(u16, u16, u16),
    NotBool(u16, u16),
    Jmp(usize),
    JmpIfFalse(u16, usize),
    JmpIfTrue(u16, usize),
    ForCheckI64 { cur: u16, end: u16, step: u16, exit_pc: usize },
    ForStepI64 { cur: u16, end: u16, step: u16, body_pc: usize },
    RetI64(u16),
    RetF64(u16),
    RetBool(u16),
    RetVoid,
}

#[derive(Debug, Clone)]
pub struct CompiledFastNumFn {
    pub param_tys: Vec<NumTy>,
    pub reg_count: usize,
    pub code: Vec<BcNumOp>,
}

#[derive(Debug, Clone)]
pub struct CompiledBcFn {
    pub param_count: usize,
    pub reg_count: usize,
    pub code: Vec<BcOp>,
    pub fast_num: Option<CompiledFastNumFn>,
}

struct LoopCtx {
    break_patches: Vec<usize>,
    continue_patches: Vec<usize>,
}

struct BcCompiler {
    code: Vec<BcOp>,
    vars: HashMap<String, u16>,
    next_reg: usize,
    loops: Vec<LoopCtx>,
}

impl BcCompiler {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(64),
            vars: HashMap::new(),
            next_reg: 0,
            loops: Vec::new(),
        }
    }

    fn alloc_reg(&mut self) -> Option<u16> {
        if self.next_reg >= u16::MAX as usize {
            return None;
        }
        let r = self.next_reg as u16;
        self.next_reg += 1;
        Some(r)
    }

    fn var_reg(&mut self, name: &str) -> Option<u16> {
        if let Some(&r) = self.vars.get(name) {
            return Some(r);
        }
        let r = self.alloc_reg()?;
        self.vars.insert(name.to_string(), r);
        Some(r)
    }

    fn emit(&mut self, op: BcOp) -> usize {
        let idx = self.code.len();
        self.code.push(op);
        idx
    }

    fn patch_jmp(&mut self, pc: usize, target: usize) {
        if let Some(op) = self.code.get_mut(pc) {
            match op {
                BcOp::Jmp(t) => *t = target,
                BcOp::JmpIfFalse(_, t) => *t = target,
                BcOp::JmpIfTrue(_, t) => *t = target,
                BcOp::ForCheck { exit_pc, .. } => *exit_pc = target,
                BcOp::ForStepI64 { body_pc, .. } => *body_pc = target,
                _ => {}
            }
        }
    }

    fn compile_block(&mut self, stmts: &[Stmt]) -> Option<()> {
        for s in stmts {
            self.compile_stmt(s)?;
        }
        Some(())
    }

    fn compile_stmt(&mut self, st: &Stmt) -> Option<()> {
        match st {
            Stmt::VarAssign {
                name,
                value,
                op,
                in_cache,
                in_shared,
                stack_name,
                explicit_type,
                ..
            } => {
                if *in_cache || *in_shared || stack_name.is_some() {
                    return None;
                }
                if matches!(explicit_type.as_deref(), Some("list" | "mat" | "img" | "str")) {
                    return None;
                }
                let src = self.compile_expr(value)?;
                if op == "=" {
                    let dst = self.var_reg(name)?;
                    if dst != src {
                        self.emit(BcOp::Mov(dst, src));
                    }
                } else {
                    let dst = *self.vars.get(name)?;
                    let bin = match op.as_str() {
                        "+=" => BcOp::Add(dst, dst, src),
                        "-=" => BcOp::Sub(dst, dst, src),
                        "*=" => BcOp::Mul(dst, dst, src),
                        "/=" => BcOp::Div(dst, dst, src),
                        "%=" => BcOp::Mod(dst, dst, src),
                        _ => return None,
                    };
                    self.emit(bin);
                }
                Some(())
            }
            Stmt::IndexAssign {
                target,
                index,
                index2,
                value,
                op,
                ..
            } => {
                if index2.is_some() || op != "=" {
                    return None;
                }
                let list_r = *self.vars.get(target)?;
                let idx_r = self.compile_expr(index)?;
                let val_r = self.compile_expr(value)?;
                self.emit(BcOp::ListSet(list_r, idx_r, val_r));
                Some(())
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let c = self.compile_expr(cond)?;
                let jf = self.emit(BcOp::JmpIfFalse(c, 0));
                self.compile_block(then_body)?;
                if else_body.is_empty() {
                    let end = self.code.len();
                    self.patch_jmp(jf, end);
                } else {
                    let je = self.emit(BcOp::Jmp(0));
                    let else_pc = self.code.len();
                    self.patch_jmp(jf, else_pc);
                    self.compile_block(else_body)?;
                    let end = self.code.len();
                    self.patch_jmp(je, end);
                }
                Some(())
            }
            Stmt::For {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                let s_r = self.compile_expr(start)?;
                let e_r = self.compile_expr(end)?;
                let st_r = if let Some(se) = step {
                    self.compile_expr(se)?
                } else {
                    let tmp = self.alloc_reg()?;
                    self.emit(BcOp::LoadI64(tmp, 1));
                    tmp
                };
                // Normalize start/end/step to i64 matching AST VM.
                let cur_tmp = self.alloc_reg()?;
                self.emit(BcOp::ToInt(cur_tmp, s_r));
                let end_r = self.alloc_reg()?;
                self.emit(BcOp::ToInt(end_r, e_r));
                let step_r = self.alloc_reg()?;
                self.emit(BcOp::ToInt(step_r, st_r));

                let had_var = self.vars.get(var).copied();
                let var_r = match had_var {
                    Some(r) => r,
                    None => {
                        let r = self.alloc_reg()?;
                        self.vars.insert(var.clone(), r);
                        r
                    }
                };

                let check_pc = self.emit(BcOp::ForCheck {
                    cur: cur_tmp,
                    end: end_r,
                    step: step_r,
                    exit_pc: 0,
                });
                let body_pc = self.code.len();
                self.emit(BcOp::Mov(var_r, cur_tmp));
                self.loops.push(LoopCtx {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                self.compile_block(body)?;
                let lctx = self.loops.pop()?;
                let step_pc = self.code.len();
                for cpc in lctx.continue_patches {
                    self.patch_jmp(cpc, step_pc);
                }
                self.emit(BcOp::ForStepI64 {
                    cur: cur_tmp,
                    end: end_r,
                    step: step_r,
                    body_pc,
                });
                let exit_pc = self.code.len();
                self.patch_jmp(check_pc, exit_pc);
                for bpc in lctx.break_patches {
                    self.patch_jmp(bpc, exit_pc);
                }
                if had_var.is_none() {
                    self.vars.remove(var);
                }
                Some(())
            }
            Stmt::While {
                cond,
                bound,
                body,
                ..
            } => {
                let lim = bound.unwrap_or(10_000) as i64;
                let cnt = self.alloc_reg()?;
                let one = self.alloc_reg()?;
                let lim_r = self.alloc_reg()?;
                let ok_r = self.alloc_reg()?;
                self.emit(BcOp::LoadI64(cnt, 0));
                self.emit(BcOp::LoadI64(one, 1));
                self.emit(BcOp::LoadI64(lim_r, lim));
                let head_pc = self.code.len();
                self.emit(BcOp::Lt(ok_r, cnt, lim_r));
                let j_lim = self.emit(BcOp::JmpIfFalse(ok_r, 0));
                let c = self.compile_expr(cond)?;
                let j_cond = self.emit(BcOp::JmpIfFalse(c, 0));
                self.emit(BcOp::Add(cnt, cnt, one));
                self.loops.push(LoopCtx {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                self.compile_block(body)?;
                let lctx = self.loops.pop()?;
                for cpc in lctx.continue_patches {
                    self.patch_jmp(cpc, head_pc);
                }
                self.emit(BcOp::Jmp(head_pc));
                let exit_pc = self.code.len();
                self.patch_jmp(j_lim, exit_pc);
                self.patch_jmp(j_cond, exit_pc);
                for bpc in lctx.break_patches {
                    self.patch_jmp(bpc, exit_pc);
                }
                Some(())
            }
            Stmt::Break { .. } => {
                let pc = self.emit(BcOp::Jmp(0));
                self.loops.last_mut()?.break_patches.push(pc);
                Some(())
            }
            Stmt::Continue { .. } => {
                let pc = self.emit(BcOp::Jmp(0));
                self.loops.last_mut()?.continue_patches.push(pc);
                Some(())
            }
            Stmt::Return { value, .. } => {
                let r = if let Some(e) = value {
                    self.compile_expr(e)?
                } else {
                    let v = self.alloc_reg()?;
                    self.emit(BcOp::LoadVoid(v));
                    v
                };
                self.emit(BcOp::Ret(r));
                Some(())
            }
            Stmt::ExprStmt { expr, .. } => {
                let _ = self.compile_expr(expr)?;
                Some(())
            }
            _ => None,
        }
    }

    fn compile_expr(&mut self, expr: &Expr) -> Option<u16> {
        match expr {
            Expr::Int { val, .. } => {
                let r = self.alloc_reg()?;
                self.emit(BcOp::LoadI64(r, *val));
                Some(r)
            }
            Expr::Float { val, .. } => {
                let r = self.alloc_reg()?;
                self.emit(BcOp::LoadF64(r, *val));
                Some(r)
            }
            Expr::Bool { val, .. } => {
                let r = self.alloc_reg()?;
                self.emit(BcOp::LoadBool(r, *val));
                Some(r)
            }
            Expr::VarRef { name, .. } => self.vars.get(name).copied(),
            Expr::UnaryOp { op, operand, .. } => {
                let a = self.compile_expr(operand)?;
                let dst = self.alloc_reg()?;
                match op.as_str() {
                    "-" => self.emit(BcOp::Neg(dst, a)),
                    "!" => self.emit(BcOp::Not(dst, a)),
                    _ => return None,
                };
                Some(dst)
            }
            Expr::BinOp {
                op, left, right, ..
            } => {
                if op == "&&" {
                    let l = self.compile_expr(left)?;
                    let dst = self.alloc_reg()?;
                    self.emit(BcOp::LoadBool(dst, false));
                    let jf = self.emit(BcOp::JmpIfFalse(l, 0));
                    let r = self.compile_expr(right)?;
                    self.emit(BcOp::ToBool(dst, r));
                    let end = self.code.len();
                    self.patch_jmp(jf, end);
                    return Some(dst);
                }
                if op == "||" {
                    let l = self.compile_expr(left)?;
                    let dst = self.alloc_reg()?;
                    self.emit(BcOp::LoadBool(dst, true));
                    let jt = self.emit(BcOp::JmpIfTrue(l, 0));
                    let r = self.compile_expr(right)?;
                    self.emit(BcOp::ToBool(dst, r));
                    let end = self.code.len();
                    self.patch_jmp(jt, end);
                    return Some(dst);
                }
                let l = self.compile_expr(left)?;
                let r = self.compile_expr(right)?;
                let dst = self.alloc_reg()?;
                let bc = match op.as_str() {
                    "+" => BcOp::Add(dst, l, r),
                    "-" => BcOp::Sub(dst, l, r),
                    "*" => BcOp::Mul(dst, l, r),
                    "/" => BcOp::Div(dst, l, r),
                    "%" => BcOp::Mod(dst, l, r),
                    "==" => BcOp::Eq(dst, l, r),
                    "!=" => BcOp::Ne(dst, l, r),
                    "<" => BcOp::Lt(dst, l, r),
                    "<=" => BcOp::Le(dst, l, r),
                    ">" => BcOp::Gt(dst, l, r),
                    ">=" => BcOp::Ge(dst, l, r),
                    _ => return None,
                };
                self.emit(bc);
                Some(dst)
            }
            Expr::Index {
                target,
                index,
                index2,
                ..
            } => {
                if index2.is_some() {
                    return None;
                }
                let l = self.compile_expr(target)?;
                let i = self.compile_expr(index)?;
                let dst = self.alloc_reg()?;
                self.emit(BcOp::ListGet(dst, l, i));
                Some(dst)
            }
            Expr::MethodCall {
                target,
                method,
                args,
                ..
            } if method == "len" && args.is_empty() => {
                let l = *self.vars.get(target)?;
                let dst = self.alloc_reg()?;
                self.emit(BcOp::ListLen(dst, l));
                Some(dst)
            }
            Expr::Call { name, args, .. } => self.compile_call(name, args),
            _ => None,
        }
    }

    fn compile_call(&mut self, name: &str, args: &[Expr]) -> Option<u16> {
        match (name, args.len()) {
            ("sin", 1) | ("cos", 1) | ("sqrt", 1) | ("rsqrt", 1) | ("abs", 1) | ("floor", 1)
            | ("ceil", 1) | ("exp", 1) | ("log", 1) | ("int", 1) | ("float", 1) | ("len", 1) => {
                let a = self.compile_expr(&args[0])?;
                let dst = self.alloc_reg()?;
                let op = match name {
                    "sin" => BcOp::Sin(dst, a),
                    "cos" => BcOp::Cos(dst, a),
                    "sqrt" => BcOp::Sqrt(dst, a),
                    "rsqrt" => BcOp::Rsqrt(dst, a),
                    "abs" => BcOp::Abs(dst, a),
                    "floor" => BcOp::Floor(dst, a),
                    "ceil" => BcOp::Ceil(dst, a),
                    "exp" => BcOp::Exp(dst, a),
                    "log" => BcOp::Log(dst, a),
                    "int" => BcOp::ToInt(dst, a),
                    "float" => BcOp::ToFloat(dst, a),
                    "len" => BcOp::ListLen(dst, a),
                    _ => return None,
                };
                self.emit(op);
                Some(dst)
            }
            ("pow", 2) | ("min", 2) | ("max", 2) | ("bit_and", 2) | ("bit_or", 2)
            | ("bit_xor", 2) | ("bit_shl", 2) | ("bit_shr", 2) => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let dst = self.alloc_reg()?;
                let op = match name {
                    "pow" => BcOp::Pow(dst, a, b),
                    "min" => BcOp::Min2(dst, a, b),
                    "max" => BcOp::Max2(dst, a, b),
                    "bit_and" => BcOp::BitAnd(dst, a, b),
                    "bit_or" => BcOp::BitOr(dst, a, b),
                    "bit_xor" => BcOp::BitXor(dst, a, b),
                    "bit_shl" => BcOp::BitShl(dst, a, b),
                    "bit_shr" => BcOp::BitShr(dst, a, b),
                    _ => return None,
                };
                self.emit(op);
                Some(dst)
            }
            ("fma", 3) | ("clamp", 3) => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let c = self.compile_expr(&args[2])?;
                let dst = self.alloc_reg()?;
                let op = if name == "fma" {
                    BcOp::Fma(dst, a, b, c)
                } else {
                    BcOp::Clamp(dst, a, b, c)
                };
                self.emit(op);
                Some(dst)
            }
            ("select", 3) => {
                let c = self.compile_expr(&args[0])?;
                let dst = self.alloc_reg()?;
                let jf = self.emit(BcOp::JmpIfFalse(c, 0));
                let a = self.compile_expr(&args[1])?;
                self.emit(BcOp::Mov(dst, a));
                let je = self.emit(BcOp::Jmp(0));
                let else_pc = self.code.len();
                self.patch_jmp(jf, else_pc);
                let b = self.compile_expr(&args[2])?;
                self.emit(BcOp::Mov(dst, b));
                let end = self.code.len();
                self.patch_jmp(je, end);
                Some(dst)
            }
            _ => None,
        }
    }
}

/// Attempts to compile a pure/loop/1D-list stackC function into flat register bytecode.
/// Returns `None` cleanly for functions using unsupported constructs (strings, Win32, par,
/// external calls, `out`/`inout`/`reduce` params, mats/imgs/vecs, reflection, or pipes).
pub fn try_compile_fn(decl: &FnDecl) -> Option<CompiledBcFn> {
    if decl.body.is_empty() {
        return None;
    }
    for p in &decl.params {
        if matches!(p.mode.as_str(), "out" | "inout" | "reduce") {
            return None;
        }
        let pt = p
            .type_name
            .as_deref()
            .or_else(|| infer_preset_type(&p.name))
            .unwrap_or("f64");
        if !matches!(pt, "i64" | "f64" | "bool" | "list") {
            return None;
        }
    }
    let mut comp = BcCompiler::new();
    for p in &decl.params {
        let r = comp.alloc_reg()?;
        comp.vars.insert(p.name.clone(), r);
    }
    comp.compile_block(&decl.body)?;
    if !comp.loops.is_empty() {
        return None;
    }
    let void_r = comp.alloc_reg()?;
    comp.emit(BcOp::LoadVoid(void_r));
    comp.emit(BcOp::Ret(void_r));
    let fast_num = try_specialize_fast_num(decl);
    Some(CompiledBcFn {
        param_count: decl.params.len(),
        reg_count: comp.next_reg,
        code: comp.code,
        fast_num,
    })
}

struct FastNumCompiler {
    code: Vec<BcNumOp>,
    vars: HashMap<String, (u16, NumTy)>,
    next_reg: usize,
    loops: Vec<LoopCtx>,
}

impl FastNumCompiler {
    fn new() -> Self {
        Self { code: Vec::with_capacity(64), vars: HashMap::new(), next_reg: 0, loops: Vec::new() }
    }
    fn alloc_r(&mut self) -> Option<u16> {
        if self.next_reg >= u16::MAX as usize { return None; }
        let r = self.next_reg as u16;
        self.next_reg += 1;
        Some(r)
    }
    fn emit(&mut self, op: BcNumOp) -> usize {
        let idx = self.code.len();
        self.code.push(op);
        idx
    }
    fn patch(&mut self, pc: usize, target: usize) {
        if let Some(op) = self.code.get_mut(pc) {
            match op {
                BcNumOp::Jmp(t) | BcNumOp::JmpIfFalse(_, t) | BcNumOp::JmpIfTrue(_, t) => *t = target,
                BcNumOp::ForCheckI64 { exit_pc, .. } => *exit_pc = target,
                BcNumOp::ForStepI64 { body_pc, .. } => *body_pc = target,
                _ => {}
            }
        }
    }
    fn coerce_f64(&mut self, r: u16, ty: NumTy) -> Option<u16> {
        match ty {
            NumTy::F64 => Some(r),
            NumTy::I64 => { let d = self.alloc_r()?; self.emit(BcNumOp::I64ToF64(d, r)); Some(d) }
            NumTy::Bool => { let d = self.alloc_r()?; self.emit(BcNumOp::BoolToF64(d, r)); Some(d) }
        }
    }
    fn coerce_i64(&mut self, r: u16, ty: NumTy) -> Option<u16> {
        match ty {
            NumTy::I64 => Some(r),
            NumTy::F64 => { let d = self.alloc_r()?; self.emit(BcNumOp::F64ToI64(d, r)); Some(d) }
            NumTy::Bool => { let d = self.alloc_r()?; self.emit(BcNumOp::BoolToI64(d, r)); Some(d) }
        }
    }
    fn coerce_bool(&mut self, r: u16, ty: NumTy) -> Option<u16> {
        match ty {
            NumTy::Bool => Some(r),
            NumTy::I64 => { let d = self.alloc_r()?; self.emit(BcNumOp::ToBoolI64(d, r)); Some(d) }
            NumTy::F64 => { let d = self.alloc_r()?; self.emit(BcNumOp::ToBoolF64(d, r)); Some(d) }
        }
    }
    fn block(&mut self, stmts: &[Stmt]) -> Option<()> {
        for s in stmts { self.stmt(s)?; }
        Some(())
    }
    fn stmt(&mut self, st: &Stmt) -> Option<()> {
        match st {
            Stmt::VarAssign { name, value, op, in_cache, in_shared, stack_name, explicit_type, .. } => {
                if *in_cache || *in_shared || stack_name.is_some() { return None; }
                if matches!(explicit_type.as_deref(), Some("list" | "mat" | "img" | "str")) { return None; }
                let (sr, sty) = self.expr(value)?;
                if op == "=" {
                    if let Some(&(dr, dty)) = self.vars.get(name) {
                        if dty != sty { return None; }
                        if dr != sr { self.emit(BcNumOp::Mov(dr, sr)); }
                    } else {
                        let dr = self.alloc_r()?;
                        self.vars.insert(name.clone(), (dr, sty));
                        self.emit(BcNumOp::Mov(dr, sr));
                    }
                } else {
                    let (dr, dty) = *self.vars.get(name)?;
                    let bin = op.trim_end_matches('=');
                    let (rr, rty) = self.emit_bin(bin, dr, dty, sr, sty)?;
                    if rty != dty { return None; }
                    if rr != dr { self.emit(BcNumOp::Mov(dr, rr)); }
                }
                Some(())
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                let (cr, cty) = self.expr(cond)?;
                let cb = self.coerce_bool(cr, cty)?;
                let jf = self.emit(BcNumOp::JmpIfFalse(cb, 0));
                self.block(then_body)?;
                if else_body.is_empty() {
                    let end = self.code.len();
                    self.patch(jf, end);
                } else {
                    let je = self.emit(BcNumOp::Jmp(0));
                    let ep = self.code.len();
                    self.patch(jf, ep);
                    self.block(else_body)?;
                    let end = self.code.len();
                    self.patch(je, end);
                }
                Some(())
            }
            Stmt::For { var, start, end, step, body, .. } => {
                let (sr, sty) = self.expr(start)?;
                let (er, ety) = self.expr(end)?;
                let (str_r, str_ty) = if let Some(se) = step {
                    self.expr(se)?
                } else {
                    let t = self.alloc_r()?;
                    self.emit(BcNumOp::LoadU64(t, 1));
                    (t, NumTy::I64)
                };
                let cur_tmp = self.coerce_i64(sr, sty)?;
                let cur = self.alloc_r()?;
                self.emit(BcNumOp::Mov(cur, cur_tmp));
                let end_r = self.coerce_i64(er, ety)?;
                let end_c = self.alloc_r()?;
                self.emit(BcNumOp::Mov(end_c, end_r));
                let step_r = self.coerce_i64(str_r, str_ty)?;
                let step_c = self.alloc_r()?;
                self.emit(BcNumOp::Mov(step_c, step_r));

                let had = self.vars.get(var).copied();
                let var_r = match had {
                    Some((r, NumTy::I64)) => r,
                    Some(_) => return None,
                    None => {
                        let r = self.alloc_r()?;
                        self.vars.insert(var.clone(), (r, NumTy::I64));
                        r
                    }
                };
                let ck = self.emit(BcNumOp::ForCheckI64 { cur, end: end_c, step: step_c, exit_pc: 0 });
                let body_pc = self.code.len();
                self.emit(BcNumOp::Mov(var_r, cur));
                self.loops.push(LoopCtx { break_patches: Vec::new(), continue_patches: Vec::new() });
                self.block(body)?;
                let lc = self.loops.pop()?;
                let step_pc = self.code.len();
                for cpc in lc.continue_patches { self.patch(cpc, step_pc); }
                self.emit(BcNumOp::ForStepI64 { cur, end: end_c, step: step_c, body_pc });
                let exit_pc = self.code.len();
                self.patch(ck, exit_pc);
                for bpc in lc.break_patches { self.patch(bpc, exit_pc); }
                if had.is_none() { self.vars.remove(var); }
                Some(())
            }
            Stmt::While { cond, bound, body, .. } => {
                let lim = bound.unwrap_or(10_000) as u64;
                let cnt = self.alloc_r()?;
                let one = self.alloc_r()?;
                let lim_r = self.alloc_r()?;
                let ok_r = self.alloc_r()?;
                self.emit(BcNumOp::LoadU64(cnt, 0));
                self.emit(BcNumOp::LoadU64(one, 1));
                self.emit(BcNumOp::LoadU64(lim_r, lim));
                let head = self.code.len();
                self.emit(BcNumOp::LtI64(ok_r, cnt, lim_r));
                let j_lim = self.emit(BcNumOp::JmpIfFalse(ok_r, 0));
                let (cr, cty) = self.expr(cond)?;
                let cb = self.coerce_bool(cr, cty)?;
                let j_cond = self.emit(BcNumOp::JmpIfFalse(cb, 0));
                self.emit(BcNumOp::AddI64(cnt, cnt, one));
                self.loops.push(LoopCtx { break_patches: Vec::new(), continue_patches: Vec::new() });
                self.block(body)?;
                let lc = self.loops.pop()?;
                for cpc in lc.continue_patches { self.patch(cpc, head); }
                self.emit(BcNumOp::Jmp(head));
                let exit_pc = self.code.len();
                self.patch(j_lim, exit_pc);
                self.patch(j_cond, exit_pc);
                for bpc in lc.break_patches { self.patch(bpc, exit_pc); }
                Some(())
            }
            Stmt::Break { .. } => { let pc = self.emit(BcNumOp::Jmp(0)); self.loops.last_mut()?.break_patches.push(pc); Some(()) }
            Stmt::Continue { .. } => { let pc = self.emit(BcNumOp::Jmp(0)); self.loops.last_mut()?.continue_patches.push(pc); Some(()) }
            Stmt::Return { value, .. } => {
                if let Some(e) = value {
                    let (r, ty) = self.expr(e)?;
                    match ty {
                        NumTy::I64 => self.emit(BcNumOp::RetI64(r)),
                        NumTy::F64 => self.emit(BcNumOp::RetF64(r)),
                        NumTy::Bool => self.emit(BcNumOp::RetBool(r)),
                    };
                } else {
                    self.emit(BcNumOp::RetVoid);
                }
                Some(())
            }
            Stmt::ExprStmt { expr, .. } => { let _ = self.expr(expr)?; Some(()) }
            _ => None,
        }
    }
    fn emit_bin(&mut self, op: &str, l: u16, lt: NumTy, r: u16, rt: NumTy) -> Option<(u16, NumTy)> {
        if op == "/" {
            if lt == NumTy::I64 && rt == NumTy::I64 {
                let d = self.alloc_r()?;
                self.emit(BcNumOp::DivI64ToF64(d, l, r));
                return Some((d, NumTy::F64));
            }
            let lf = self.coerce_f64(l, lt)?;
            let rf = self.coerce_f64(r, rt)?;
            let d = self.alloc_r()?;
            self.emit(BcNumOp::DivF64(d, lf, rf));
            return Some((d, NumTy::F64));
        }
        if lt == NumTy::I64 && rt == NumTy::I64 {
            let d = self.alloc_r()?;
            let (bc, ty) = match op {
                "+" => (BcNumOp::AddI64(d, l, r), NumTy::I64),
                "-" => (BcNumOp::SubI64(d, l, r), NumTy::I64),
                "*" => (BcNumOp::MulI64(d, l, r), NumTy::I64),
                "%" => (BcNumOp::ModI64(d, l, r), NumTy::I64),
                "==" => (BcNumOp::EqI64(d, l, r), NumTy::Bool),
                "!=" => (BcNumOp::NeI64(d, l, r), NumTy::Bool),
                "<" => (BcNumOp::LtI64(d, l, r), NumTy::Bool),
                "<=" => (BcNumOp::LeI64(d, l, r), NumTy::Bool),
                ">" => (BcNumOp::GtI64(d, l, r), NumTy::Bool),
                ">=" => (BcNumOp::GeI64(d, l, r), NumTy::Bool),
                _ => return None,
            };
            self.emit(bc);
            return Some((d, ty));
        }
        let lf = self.coerce_f64(l, lt)?;
        let rf = self.coerce_f64(r, rt)?;
        let d = self.alloc_r()?;
        let (bc, ty) = match op {
            "+" => (BcNumOp::AddF64(d, lf, rf), NumTy::F64),
            "-" => (BcNumOp::SubF64(d, lf, rf), NumTy::F64),
            "*" => (BcNumOp::MulF64(d, lf, rf), NumTy::F64),
            "%" => (BcNumOp::ModF64(d, lf, rf), NumTy::F64),
            "==" => (BcNumOp::EqF64(d, lf, rf), NumTy::Bool),
            "!=" => (BcNumOp::NeF64(d, lf, rf), NumTy::Bool),
            "<" => (BcNumOp::LtF64(d, lf, rf), NumTy::Bool),
            "<=" => (BcNumOp::LeF64(d, lf, rf), NumTy::Bool),
            ">" => (BcNumOp::GtF64(d, lf, rf), NumTy::Bool),
            ">=" => (BcNumOp::GeF64(d, lf, rf), NumTy::Bool),
            _ => return None,
        };
        self.emit(bc);
        Some((d, ty))
    }
    fn expr(&mut self, e: &Expr) -> Option<(u16, NumTy)> {
        match e {
            Expr::Int { val, .. } => { let r = self.alloc_r()?; self.emit(BcNumOp::LoadU64(r, *val as u64)); Some((r, NumTy::I64)) }
            Expr::Float { val, .. } => { let r = self.alloc_r()?; self.emit(BcNumOp::LoadU64(r, val.to_bits())); Some((r, NumTy::F64)) }
            Expr::Bool { val, .. } => { let r = self.alloc_r()?; self.emit(BcNumOp::LoadU64(r, if *val { 1 } else { 0 })); Some((r, NumTy::Bool)) }
            Expr::VarRef { name, .. } => self.vars.get(name).copied(),
            Expr::UnaryOp { op, operand, .. } => {
                let (a, at) = self.expr(operand)?;
                let d = self.alloc_r()?;
                match op.as_str() {
                    "-" if at == NumTy::I64 => { self.emit(BcNumOp::NegI64(d, a)); Some((d, NumTy::I64)) }
                    "-" if at == NumTy::F64 => { self.emit(BcNumOp::NegF64(d, a)); Some((d, NumTy::F64)) }
                    "!" => { let ab = self.coerce_bool(a, at)?; self.emit(BcNumOp::NotBool(d, ab)); Some((d, NumTy::Bool)) }
                    _ => None,
                }
            }
            Expr::BinOp { op, left, right, .. } => {
                if op == "&&" {
                    let (l, lt) = self.expr(left)?;
                    let lb = self.coerce_bool(l, lt)?;
                    let d = self.alloc_r()?;
                    self.emit(BcNumOp::LoadU64(d, 0));
                    let jf = self.emit(BcNumOp::JmpIfFalse(lb, 0));
                    let (r, rt) = self.expr(right)?;
                    let rb = self.coerce_bool(r, rt)?;
                    self.emit(BcNumOp::Mov(d, rb));
                    let end = self.code.len();
                    self.patch(jf, end);
                    return Some((d, NumTy::Bool));
                }
                if op == "||" {
                    let (l, lt) = self.expr(left)?;
                    let lb = self.coerce_bool(l, lt)?;
                    let d = self.alloc_r()?;
                    self.emit(BcNumOp::LoadU64(d, 1));
                    let jt = self.emit(BcNumOp::JmpIfTrue(lb, 0));
                    let (r, rt) = self.expr(right)?;
                    let rb = self.coerce_bool(r, rt)?;
                    self.emit(BcNumOp::Mov(d, rb));
                    let end = self.code.len();
                    self.patch(jt, end);
                    return Some((d, NumTy::Bool));
                }
                let (l, lt) = self.expr(left)?;
                let (r, rt) = self.expr(right)?;
                self.emit_bin(op, l, lt, r, rt)
            }
            Expr::Call { name, args, .. } => self.call(name, args),
            _ => None,
        }
    }
    fn call(&mut self, name: &str, args: &[Expr]) -> Option<(u16, NumTy)> {
        match (name, args.len()) {
            ("int", 1) => { let (a, t) = self.expr(&args[0])?; let d = self.coerce_i64(a, t)?; Some((d, NumTy::I64)) }
            ("float", 1) => { let (a, t) = self.expr(&args[0])?; let d = self.coerce_f64(a, t)?; Some((d, NumTy::F64)) }
            ("sin", 1) | ("cos", 1) | ("sqrt", 1) | ("rsqrt", 1) | ("abs", 1)
            | ("floor", 1) | ("ceil", 1) | ("exp", 1) | ("log", 1) => {
                let (a, t) = self.expr(&args[0])?;
                let af = self.coerce_f64(a, t)?;
                let d = self.alloc_r()?;
                let op = match name {
                    "sin" => BcNumOp::SinF64(d, af),
                    "cos" => BcNumOp::CosF64(d, af),
                    "sqrt" => BcNumOp::SqrtF64(d, af),
                    "rsqrt" => BcNumOp::RsqrtF64(d, af),
                    "abs" => BcNumOp::AbsF64(d, af),
                    "floor" => BcNumOp::FloorF64(d, af),
                    "ceil" => BcNumOp::CeilF64(d, af),
                    "exp" => BcNumOp::ExpF64(d, af),
                    "log" => BcNumOp::LogF64(d, af),
                    _ => return None,
                };
                self.emit(op);
                Some((d, NumTy::F64))
            }
            ("pow", 2) | ("min", 2) | ("max", 2) => {
                let (a, at) = self.expr(&args[0])?;
                let (b, bt) = self.expr(&args[1])?;
                let af = self.coerce_f64(a, at)?;
                let bf = self.coerce_f64(b, bt)?;
                let d = self.alloc_r()?;
                let op = match name {
                    "pow" => BcNumOp::PowF64(d, af, bf),
                    "min" => BcNumOp::MinF64(d, af, bf),
                    "max" => BcNumOp::MaxF64(d, af, bf),
                    _ => return None,
                };
                self.emit(op);
                Some((d, NumTy::F64))
            }
            ("bit_and", 2) | ("bit_or", 2) | ("bit_xor", 2) | ("bit_shl", 2) | ("bit_shr", 2) => {
                let (a, at) = self.expr(&args[0])?;
                let (b, bt) = self.expr(&args[1])?;
                let ai = self.coerce_i64(a, at)?;
                let bi = self.coerce_i64(b, bt)?;
                let d = self.alloc_r()?;
                let op = match name {
                    "bit_and" => BcNumOp::BitAndI64(d, ai, bi),
                    "bit_or" => BcNumOp::BitOrI64(d, ai, bi),
                    "bit_xor" => BcNumOp::BitXorI64(d, ai, bi),
                    "bit_shl" => BcNumOp::BitShlI64(d, ai, bi),
                    "bit_shr" => BcNumOp::BitShrI64(d, ai, bi),
                    _ => return None,
                };
                self.emit(op);
                Some((d, NumTy::I64))
            }
            ("fma", 3) | ("clamp", 3) => {
                let (a, at) = self.expr(&args[0])?;
                let (b, bt) = self.expr(&args[1])?;
                let (c, ct) = self.expr(&args[2])?;
                let (af, bf, cf) = (self.coerce_f64(a, at)?, self.coerce_f64(b, bt)?, self.coerce_f64(c, ct)?);
                let d = self.alloc_r()?;
                self.emit(if name == "fma" { BcNumOp::FmaF64(d, af, bf, cf) } else { BcNumOp::ClampF64(d, af, bf, cf) });
                Some((d, NumTy::F64))
            }
            _ => None,
        }
    }
}

fn try_specialize_fast_num(decl: &FnDecl) -> Option<CompiledFastNumFn> {
    let mut c = FastNumCompiler::new();
    let mut param_tys = Vec::with_capacity(decl.params.len());
    for p in &decl.params {
        let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
        let nty = match pt {
            "i64" | "u64" => NumTy::I64,
            "f64" => NumTy::F64,
            "bool" => NumTy::Bool,
            _ => return None,
        };
        let r = c.alloc_r()?;
        c.vars.insert(p.name.clone(), (r, nty));
        param_tys.push(nty);
    }
    c.block(&decl.body)?;
    if !c.loops.is_empty() { return None; }
    c.emit(BcNumOp::RetVoid);
    Some(CompiledFastNumFn { param_tys, reg_count: c.next_reg, code: c.code })
}

#[inline]
fn exec_fast_num_fn(fnum: &CompiledFastNumFn, args: &[Value]) -> Result<Value, String> {
    let mut regs = vec![0u64; fnum.reg_count];
    for (i, (ty, v)) in fnum.param_tys.iter().zip(args.iter()).enumerate() {
        regs[i] = match (ty, v) {
            (NumTy::I64, Value::Int(x)) => *x as u64,
            (NumTy::F64, Value::Float(x)) => x.to_bits(),
            (NumTy::Bool, Value::Bool(x)) => if *x { 1 } else { 0 },
            _ => return Err("FastNum arity/type mismatch".into()),
        };
    }
    let code = fnum.code.as_slice();
    let mut pc = 0usize;
    while pc < code.len() {
        match code[pc] {
            BcNumOp::LoadU64(d, v) => { regs[d as usize] = v; pc += 1; }
            BcNumOp::Mov(d, s) => { regs[d as usize] = regs[s as usize]; pc += 1; }
            BcNumOp::AddI64(d, a, b) => { regs[d as usize] = (regs[a as usize] as i64).wrapping_add(regs[b as usize] as i64) as u64; pc += 1; }
            BcNumOp::SubI64(d, a, b) => { regs[d as usize] = (regs[a as usize] as i64).wrapping_sub(regs[b as usize] as i64) as u64; pc += 1; }
            BcNumOp::MulI64(d, a, b) => { regs[d as usize] = (regs[a as usize] as i64).wrapping_mul(regs[b as usize] as i64) as u64; pc += 1; }
            BcNumOp::ModI64(d, a, b) => {
                let x = regs[a as usize] as i64;
                let y = regs[b as usize] as i64;
                if y == 0 { return Err("Integer modulo by zero".into()); }
                regs[d as usize] = (if x == i64::MIN && y == -1 { 0 } else { x % y }) as u64;
                pc += 1;
            }
            BcNumOp::BitAndI64(d, a, b) => { regs[d as usize] = regs[a as usize] & regs[b as usize]; pc += 1; }
            BcNumOp::BitOrI64(d, a, b) => { regs[d as usize] = regs[a as usize] | regs[b as usize]; pc += 1; }
            BcNumOp::BitXorI64(d, a, b) => { regs[d as usize] = regs[a as usize] ^ regs[b as usize]; pc += 1; }
            BcNumOp::BitShlI64(d, a, b) => { regs[d as usize] = (regs[a as usize] as i64).wrapping_shl((regs[b as usize] & 63) as u32) as u64; pc += 1; }
            BcNumOp::BitShrI64(d, a, b) => { regs[d as usize] = (regs[a as usize] as i64).wrapping_shr((regs[b as usize] & 63) as u32) as u64; pc += 1; }
            BcNumOp::NegI64(d, a) => {
                let v = (regs[a as usize] as i64).checked_neg().ok_or("Integer overflow in unary '-'")?;
                regs[d as usize] = v as u64;
                pc += 1;
            }
            BcNumOp::I64ToF64(d, a) => { regs[d as usize] = ((regs[a as usize] as i64) as f64).to_bits(); pc += 1; }
            BcNumOp::F64ToI64(d, a) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) as i64) as u64; pc += 1; }
            BcNumOp::BoolToF64(d, a) => { regs[d as usize] = (if regs[a as usize] != 0 { 1.0_f64 } else { 0.0_f64 }).to_bits(); pc += 1; }
            BcNumOp::BoolToI64(d, a) => { regs[d as usize] = if regs[a as usize] != 0 { 1 } else { 0 }; pc += 1; }
            BcNumOp::ToBoolI64(d, a) => { regs[d as usize] = if regs[a as usize] != 0 { 1 } else { 0 }; pc += 1; }
            BcNumOp::ToBoolF64(d, a) => { regs[d as usize] = if f64::from_bits(regs[a as usize]) != 0.0 { 1 } else { 0 }; pc += 1; }
            BcNumOp::AddF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) + f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::SubF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) - f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::MulF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) * f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::DivF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) / f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::DivI64ToF64(d, a, b) => {
                let y = regs[b as usize] as i64;
                if y == 0 { return Err("Division by zero".into()); }
                regs[d as usize] = ((regs[a as usize] as i64) as f64 / y as f64).to_bits();
                pc += 1;
            }
            BcNumOp::ModF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) % f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::NegF64(d, a) => { regs[d as usize] = (-f64::from_bits(regs[a as usize])).to_bits(); pc += 1; }
            BcNumOp::FmaF64(d, a, b, c) => {
                regs[d as usize] = f64::from_bits(regs[a as usize]).mul_add(f64::from_bits(regs[b as usize]), f64::from_bits(regs[c as usize])).to_bits();
                pc += 1;
            }
            BcNumOp::SinF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).sin().to_bits(); pc += 1; }
            BcNumOp::CosF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).cos().to_bits(); pc += 1; }
            BcNumOp::SqrtF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).max(0.0).sqrt().to_bits(); pc += 1; }
            BcNumOp::RsqrtF64(d, a) => { regs[d as usize] = (1.0 / f64::from_bits(regs[a as usize]).max(1e-12).sqrt()).to_bits(); pc += 1; }
            BcNumOp::AbsF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).abs().to_bits(); pc += 1; }
            BcNumOp::FloorF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).floor().to_bits(); pc += 1; }
            BcNumOp::CeilF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).ceil().to_bits(); pc += 1; }
            BcNumOp::ExpF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).exp().to_bits(); pc += 1; }
            BcNumOp::LogF64(d, a) => { regs[d as usize] = f64::from_bits(regs[a as usize]).max(1e-12).ln().to_bits(); pc += 1; }
            BcNumOp::PowF64(d, a, b) => { regs[d as usize] = f64::from_bits(regs[a as usize]).powf(f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::MinF64(d, a, b) => { regs[d as usize] = f64::from_bits(regs[a as usize]).min(f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::MaxF64(d, a, b) => { regs[d as usize] = f64::from_bits(regs[a as usize]).max(f64::from_bits(regs[b as usize])).to_bits(); pc += 1; }
            BcNumOp::ClampF64(d, a, lo, hi) => {
                let x = f64::from_bits(regs[a as usize]);
                let l = f64::from_bits(regs[lo as usize]);
                let h = f64::from_bits(regs[hi as usize]);
                let (lo_v, hi_v) = if l <= h { (l, h) } else if h < l { (h, l) } else { (f64::NEG_INFINITY, f64::INFINITY) };
                regs[d as usize] = x.max(lo_v).min(hi_v).to_bits();
                pc += 1;
            }
            BcNumOp::EqI64(d, a, b) => { regs[d as usize] = (regs[a as usize] == regs[b as usize]) as u64; pc += 1; }
            BcNumOp::NeI64(d, a, b) => { regs[d as usize] = (regs[a as usize] != regs[b as usize]) as u64; pc += 1; }
            BcNumOp::LtI64(d, a, b) => { regs[d as usize] = ((regs[a as usize] as i64) < (regs[b as usize] as i64)) as u64; pc += 1; }
            BcNumOp::LeI64(d, a, b) => { regs[d as usize] = ((regs[a as usize] as i64) <= (regs[b as usize] as i64)) as u64; pc += 1; }
            BcNumOp::GtI64(d, a, b) => { regs[d as usize] = ((regs[a as usize] as i64) > (regs[b as usize] as i64)) as u64; pc += 1; }
            BcNumOp::GeI64(d, a, b) => { regs[d as usize] = ((regs[a as usize] as i64) >= (regs[b as usize] as i64)) as u64; pc += 1; }
            BcNumOp::EqF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) == f64::from_bits(regs[b as usize])) as u64; pc += 1; }
            BcNumOp::NeF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) != f64::from_bits(regs[b as usize])) as u64; pc += 1; }
            BcNumOp::LtF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) < f64::from_bits(regs[b as usize])) as u64; pc += 1; }
            BcNumOp::LeF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) <= f64::from_bits(regs[b as usize])) as u64; pc += 1; }
            BcNumOp::GtF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) > f64::from_bits(regs[b as usize])) as u64; pc += 1; }
            BcNumOp::GeF64(d, a, b) => { regs[d as usize] = (f64::from_bits(regs[a as usize]) >= f64::from_bits(regs[b as usize])) as u64; pc += 1; }
            BcNumOp::NotBool(d, a) => { regs[d as usize] = (regs[a as usize] == 0) as u64; pc += 1; }
            BcNumOp::Jmp(t) => pc = t,
            BcNumOp::JmpIfFalse(c, t) => pc = if regs[c as usize] == 0 { t } else { pc + 1 },
            BcNumOp::JmpIfTrue(c, t) => pc = if regs[c as usize] != 0 { t } else { pc + 1 },
            BcNumOp::ForCheckI64 { cur, end, step, exit_pc } => {
                let (c, e, s) = (regs[cur as usize] as i64, regs[end as usize] as i64, regs[step as usize] as i64);
                if s == 0 { return Err("for step cannot be 0".into()); }
                pc = if (s > 0 && c < e) || (s < 0 && c > e) { pc + 1 } else { exit_pc };
            }
            BcNumOp::ForStepI64 { cur, end, step, body_pc } => {
                let s = regs[step as usize] as i64;
                let e = regs[end as usize] as i64;
                if let Some(next) = (regs[cur as usize] as i64).checked_add(s) {
                    regs[cur as usize] = next as u64;
                    pc = if (s > 0 && next < e) || (s < 0 && next > e) { body_pc } else { pc + 1 };
                } else {
                    pc += 1;
                }
            }
            BcNumOp::RetI64(r) => return Ok(Value::Int(regs[r as usize] as i64)),
            BcNumOp::RetF64(r) => return Ok(Value::Float(f64::from_bits(regs[r as usize]))),
            BcNumOp::RetBool(r) => return Ok(Value::Bool(regs[r as usize] != 0)),
            BcNumOp::RetVoid => return Ok(Value::Void),
        }
    }
    Ok(Value::Void)
}

/// Executes a pre-compiled register bytecode function with zero HashMap overhead.
#[inline]
pub fn exec_compiled_fn(cfn: &CompiledBcFn, args: &[Value]) -> Result<Value, String> {
    if args.len() < cfn.param_count {
        return Err("Bytecode VM arity mismatch".into());
    }
    if let Some(ref fnum) = cfn.fast_num {
        if args.len() >= fnum.param_tys.len()
            && fnum.param_tys.iter().zip(args.iter()).all(|(ty, v)| {
                matches!(
                    (ty, v),
                    (NumTy::I64, Value::Int(_))
                        | (NumTy::F64, Value::Float(_))
                        | (NumTy::Bool, Value::Bool(_))
                )
            })
        {
            return exec_fast_num_fn(fnum, args);
        }
    }
    let mut regs = vec![Value::Void; cfn.reg_count];
    for (i, a) in args.iter().take(cfn.param_count).enumerate() {
        regs[i] = a.clone();
    }
    let code = cfn.code.as_slice();
    let mut pc: usize = 0;
    while pc < code.len() {
        match code[pc] {
            BcOp::LoadI64(d, v) => {
                regs[d as usize] = Value::Int(v);
                pc += 1;
            }
            BcOp::LoadF64(d, v) => {
                regs[d as usize] = Value::Float(v);
                pc += 1;
            }
            BcOp::LoadBool(d, v) => {
                regs[d as usize] = Value::Bool(v);
                pc += 1;
            }
            BcOp::LoadVoid(d) => {
                regs[d as usize] = Value::Void;
                pc += 1;
            }
            BcOp::Mov(d, s) => {
                regs[d as usize] = regs[s as usize].clone();
                pc += 1;
            }
            BcOp::Add(d, a, b) => {
                regs[d as usize] = match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => Value::Int(x.wrapping_add(*y)),
                    (x, y) => Value::Float(x.as_f64() + y.as_f64()),
                };
                pc += 1;
            }
            BcOp::Sub(d, a, b) => {
                regs[d as usize] = match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => Value::Int(x.wrapping_sub(*y)),
                    (x, y) => Value::Float(x.as_f64() - y.as_f64()),
                };
                pc += 1;
            }
            BcOp::Mul(d, a, b) => {
                regs[d as usize] = match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => Value::Int(x.wrapping_mul(*y)),
                    (x, y) => Value::Float(x.as_f64() * y.as_f64()),
                };
                pc += 1;
            }
            BcOp::Div(d, a, b) => {
                match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => {
                        if *y == 0 {
                            return Err("Division by zero".into());
                        }
                        regs[d as usize] = Value::Float(*x as f64 / *y as f64);
                    }
                    (x, y) => {
                        regs[d as usize] = Value::Float(x.as_f64() / y.as_f64());
                    }
                }
                pc += 1;
            }
            BcOp::Mod(d, a, b) => {
                regs[d as usize] = match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => {
                        if *y == 0 {
                            return Err("Integer modulo by zero".into());
                        }
                        Value::Int(if *x == i64::MIN && *y == -1 { 0 } else { x % y })
                    }
                    (x, y) => Value::Float(x.as_f64() % y.as_f64()),
                };
                pc += 1;
            }
            BcOp::Eq(d, a, b) => {
                regs[d as usize] = Value::Bool(match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => x == y,
                    (x, y) => x.as_f64() == y.as_f64(),
                });
                pc += 1;
            }
            BcOp::Ne(d, a, b) => {
                regs[d as usize] = Value::Bool(match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => x != y,
                    (x, y) => x.as_f64() != y.as_f64(),
                });
                pc += 1;
            }
            BcOp::Lt(d, a, b) => {
                regs[d as usize] = Value::Bool(match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => x < y,
                    (x, y) => x.as_f64() < y.as_f64(),
                });
                pc += 1;
            }
            BcOp::Le(d, a, b) => {
                regs[d as usize] = Value::Bool(match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => x <= y,
                    (x, y) => x.as_f64() <= y.as_f64(),
                });
                pc += 1;
            }
            BcOp::Gt(d, a, b) => {
                regs[d as usize] = Value::Bool(match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => x > y,
                    (x, y) => x.as_f64() > y.as_f64(),
                });
                pc += 1;
            }
            BcOp::Ge(d, a, b) => {
                regs[d as usize] = Value::Bool(match (&regs[a as usize], &regs[b as usize]) {
                    (Value::Int(x), Value::Int(y)) => x >= y,
                    (x, y) => x.as_f64() >= y.as_f64(),
                });
                pc += 1;
            }
            BcOp::Neg(d, a) => {
                regs[d as usize] = match regs[a as usize] {
                    Value::Int(x) => Value::Int(x.checked_neg().ok_or("Integer overflow in unary '-'")?),
                    Value::Float(x) => Value::Float(-x),
                    _ => return Err("Bytecode VM unsupported unary '-' operand".into()),
                };
                pc += 1;
            }
            BcOp::Not(d, a) => {
                regs[d as usize] = Value::Bool(!regs[a as usize].as_bool());
                pc += 1;
            }
            BcOp::BitAnd(d, a, b) => {
                regs[d as usize] = Value::Int(regs[a as usize].as_i64() & regs[b as usize].as_i64());
                pc += 1;
            }
            BcOp::BitOr(d, a, b) => {
                regs[d as usize] = Value::Int(regs[a as usize].as_i64() | regs[b as usize].as_i64());
                pc += 1;
            }
            BcOp::BitXor(d, a, b) => {
                regs[d as usize] = Value::Int(regs[a as usize].as_i64() ^ regs[b as usize].as_i64());
                pc += 1;
            }
            BcOp::BitShl(d, a, b) => {
                let x = regs[a as usize].as_i64();
                let s = regs[b as usize].as_i64();
                regs[d as usize] = Value::Int(x.wrapping_shl((s & 63) as u32));
                pc += 1;
            }
            BcOp::BitShr(d, a, b) => {
                let x = regs[a as usize].as_i64();
                let s = regs[b as usize].as_i64();
                regs[d as usize] = Value::Int(x.wrapping_shr((s & 63) as u32));
                pc += 1;
            }
            BcOp::Sin(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().sin());
                pc += 1;
            }
            BcOp::Cos(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().cos());
                pc += 1;
            }
            BcOp::Sqrt(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().max(0.0).sqrt());
                pc += 1;
            }
            BcOp::Rsqrt(d, a) => {
                regs[d as usize] = Value::Float(1.0 / regs[a as usize].as_f64().max(1e-12).sqrt());
                pc += 1;
            }
            BcOp::Abs(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().abs());
                pc += 1;
            }
            BcOp::Floor(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().floor());
                pc += 1;
            }
            BcOp::Ceil(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().ceil());
                pc += 1;
            }
            BcOp::Exp(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().exp());
                pc += 1;
            }
            BcOp::Log(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().max(1e-12).ln());
                pc += 1;
            }
            BcOp::ToInt(d, a) => {
                regs[d as usize] = Value::Int(regs[a as usize].as_i64());
                pc += 1;
            }
            BcOp::ToFloat(d, a) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64());
                pc += 1;
            }
            BcOp::ToBool(d, a) => {
                regs[d as usize] = Value::Bool(regs[a as usize].as_bool());
                pc += 1;
            }
            BcOp::Pow(d, a, b) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().powf(regs[b as usize].as_f64()));
                pc += 1;
            }
            BcOp::Min2(d, a, b) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().min(regs[b as usize].as_f64()));
                pc += 1;
            }
            BcOp::Max2(d, a, b) => {
                regs[d as usize] = Value::Float(regs[a as usize].as_f64().max(regs[b as usize].as_f64()));
                pc += 1;
            }
            BcOp::Fma(d, a, b, c) => {
                let fa = regs[a as usize].as_f64();
                let fb = regs[b as usize].as_f64();
                let fc = regs[c as usize].as_f64();
                regs[d as usize] = Value::Float(fa.mul_add(fb, fc));
                pc += 1;
            }
            BcOp::Clamp(d, a, lo, hi) => {
                let fa = regs[a as usize].as_f64();
                let flo = regs[lo as usize].as_f64();
                let fhi = regs[hi as usize].as_f64();
                let (l, h) = if flo <= fhi { (flo, fhi) } else if fhi < flo { (fhi, flo) } else { (f64::NEG_INFINITY, f64::INFINITY) };
                regs[d as usize] = Value::Float(fa.max(l).min(h));
                pc += 1;
            }
            BcOp::Select(d, c, a, b) => {
                let pick = if regs[c as usize].as_bool() { a } else { b };
                regs[d as usize] = regs[pick as usize].clone();
                pc += 1;
            }
            BcOp::ListGet(d, l, i) => {
                let idx = regs[i as usize].as_i64().max(0) as usize;
                let v = match &regs[l as usize] {
                    Value::List(lst) => lst
                        .data
                        .get(idx)
                        .cloned()
                        .ok_or_else(|| "List index out of bounds".to_string())?,
                    _ => return Err("Bytecode VM ListGet on non-list".into()),
                };
                regs[d as usize] = v;
                pc += 1;
            }
            BcOp::ListSet(l, i, v) => {
                let idx = regs[i as usize].as_i64().max(0) as usize;
                let val = regs[v as usize].clone();
                match &mut regs[l as usize] {
                    Value::List(lst) => {
                        let slot = lst
                            .data
                            .get_mut(idx)
                            .ok_or_else(|| "List index out of bounds".to_string())?;
                        *slot = val;
                    }
                    _ => return Err("Bytecode VM ListSet on non-list".into()),
                }
                pc += 1;
            }
            BcOp::ListLen(d, l) => {
                let len = match &regs[l as usize] {
                    Value::List(lst) => lst.data.len() as i64,
                    Value::Str(s) => s.len() as i64,
                    Value::Mat(m) => (m.rows * m.cols) as i64,
                    _ => 0,
                };
                regs[d as usize] = Value::Int(len);
                pc += 1;
            }
            BcOp::Jmp(t) => pc = t,
            BcOp::JmpIfFalse(c, t) => {
                if !regs[c as usize].as_bool() {
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            BcOp::JmpIfTrue(c, t) => {
                if regs[c as usize].as_bool() {
                    pc = t;
                } else {
                    pc += 1;
                }
            }
            BcOp::ForCheck {
                cur,
                end,
                step,
                exit_pc,
            } => {
                let c = regs[cur as usize].as_i64();
                let e = regs[end as usize].as_i64();
                let s = regs[step as usize].as_i64();
                if s == 0 {
                    return Err("for step cannot be 0".into());
                }
                if (s > 0 && c < e) || (s < 0 && c > e) {
                    pc += 1;
                } else {
                    pc = exit_pc;
                }
            }
            BcOp::ForStepI64 {
                cur,
                end,
                step,
                body_pc,
            } => {
                let s = regs[step as usize].as_i64();
                let e = regs[end as usize].as_i64();
                if let Some(next) = regs[cur as usize].as_i64().checked_add(s) {
                    regs[cur as usize] = Value::Int(next);
                    if (s > 0 && next < e) || (s < 0 && next > e) {
                        pc = body_pc;
                    } else {
                        pc += 1;
                    }
                } else {
                    pc += 1;
                }
            }
            BcOp::Ret(r) => return Ok(regs[r as usize].clone()),
        }
    }
    Ok(Value::Void)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::optimize_program;
    use crate::parser::parse_source;
    use crate::verifier::verify_program;
    use crate::vm::run_program;
    use std::time::Instant;

    #[test]
    fn bytecode_vm_matches_ast_vm_exact_parity_and_is_faster() {
        let src = r#"
@mem(64KB);
@cache(8KB);
@call(4KB);

fn kern(in i_n: i64, in f_base: f64) -> f64 {
  f_acc = 0.0;
  f_seed = f_base * 0.12345 + 1.0;
  for i_k in 0..i_n {
    f_inv = sin(f_seed) * cos(f_seed) + sqrt(abs(f_seed) + 1.0);
    i_b = i_k % 16;
    f_acc = f_acc + f_inv * 0.0001 + float(i_b) * 0.01;
  }
  return f_acc;
}

fn main() -> void {
  print(kern(20000, 2.5));
}
"#;
        let prog = parse_source(src).expect("parse");
        let (prog, _) = optimize_program(&prog);
        let rep = verify_program(&prog, None);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        let decl = prog.functions.iter().find(|f| f.name == "kern").expect("kern");
        let cfn = try_compile_fn(decl).expect("compile bytecode");
        assert!(cfn.fast_num.is_some(), "expected unboxed 64-bit fast_num specialization");

        let t_bc = Instant::now();
        let bc_val = exec_compiled_fn(&cfn, &[Value::Int(20000), Value::Float(2.5)]).expect("exec bc");
        let bc_ms = t_bc.elapsed().as_secs_f64() * 1000.0;

        let boxed_only = CompiledBcFn { param_count: cfn.param_count, reg_count: cfn.reg_count, code: cfn.code.clone(), fast_num: None };
        let boxed_val = exec_compiled_fn(&boxed_only, &[Value::Int(20000), Value::Float(2.5)]).expect("exec boxed");
        assert!((bc_val.as_f64() - boxed_val.as_f64()).abs() < 1e-12, "fast={} boxed={}", bc_val.as_f64(), boxed_val.as_f64());

        let t_vm = Instant::now();
        let res = run_program(&prog, &rep);
        let vm_ms = t_vm.elapsed().as_secs_f64() * 1000.0;
        assert!(res.ok, "vm failed: {:?}", res.error);
        let printed: f64 = res.stdout.trim().parse().expect("float stdout");
        let diff = (bc_val.as_f64() - printed).abs();
        assert!(diff < 1e-12, "bc={} vm={} diff={}", bc_val.as_f64(), printed, diff);
        assert!(bc_ms <= vm_ms + 5.0, "bc_ms={} vm_ms={}", bc_ms, vm_ms);
    }

    #[test]
    fn pass2_bytecode_vm_edge_ops_no_panic() {
        let src = r#"
@mem(16KB);
@cache(4KB);
@call(4KB);

fn mod_edge(in i_a: i64, in i_b: i64) -> i64 {
  return i_a % i_b;
}

fn neg_edge(in i_a: i64) -> i64 {
  return -i_a;
}

fn clamp_edge(in f_x: f64, in f_lo: f64, in f_hi: f64) -> f64 {
  return clamp(f_x, f_lo, f_hi);
}

fn for_overflow_edge(in i_start: i64, in i_end: i64) -> i64 {
  i_cnt = 0;
  for i_k in i_start..i_end step 2 {
    i_cnt = i_cnt + 1;
    if i_cnt > 10 {
      break;
    }
  }
  return i_cnt;
}

fn main() -> void {
  print(mod_edge(7, 3));
}
"#;
        let prog = parse_source(src).expect("parse");
        let rep = verify_program(&prog, None);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

        let f_mod = try_compile_fn(prog.functions.iter().find(|f| f.name == "mod_edge").unwrap()).unwrap();
        assert_eq!(exec_compiled_fn(&f_mod, &[Value::Int(i64::MIN), Value::Int(-1)]).unwrap().as_i64(), 0);

        let f_neg = try_compile_fn(prog.functions.iter().find(|f| f.name == "neg_edge").unwrap()).unwrap();
        assert!(exec_compiled_fn(&f_neg, &[Value::Int(i64::MIN)]).is_err());

        let f_clamp = try_compile_fn(prog.functions.iter().find(|f| f.name == "clamp_edge").unwrap()).unwrap();
        let cv = exec_compiled_fn(&f_clamp, &[Value::Float(3.0), Value::Float(5.0), Value::Float(1.0)]).unwrap();
        assert!(cv.as_f64().is_finite());

        let f_for = try_compile_fn(prog.functions.iter().find(|f| f.name == "for_overflow_edge").unwrap()).unwrap();
        let cnt = exec_compiled_fn(&f_for, &[Value::Int(i64::MAX - 2), Value::Int(i64::MAX)]).unwrap().as_i64();
        assert!(cnt >= 1 && cnt <= 2, "unexpected loop count={cnt}");
    }
}
