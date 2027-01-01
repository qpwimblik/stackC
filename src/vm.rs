//! Deterministic Dual-Stack (@mem + @cache, @call) & Lock-Free Parallel VM for stackC.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::ast::*;
use crate::telemetry::{CacheSlotInfo, CompileReport, MemSlotInfo};
use crate::tokens::{align_up, default_type_size, infer_preset_type};
use crate::verifier::glob_match;
use crate::vm_builtins::{try_eval_builtin_call, vm_call_slice, VmBuiltinHost};
use crate::vm_bytecode::{exec_compiled_fn, try_compile_fn, CompiledBcFn};
use crate::vm_types::{RuntimeVar, VmStackReflect, VmStats};
pub use crate::vm_types::{RunResult, StackImg, StackList, StackMat, Value};

enum Flow {
    None,
    Return(Value),
    Yield(Value),
    Break,
    Continue,
}

struct SpawnedTask {
    handle: std::thread::JoinHandle<Result<(HashMap<String, Value>, HashMap<String, (String, Value)>, VmStats), String>>,
    fn_decl: FnDecl,
    call: ParTaskCall,
}


struct Vm {
    program: Program,
    report: CompileReport,
    user_fns: HashMap<String, FnDecl>,
    compiled_fns: HashMap<String, CompiledBcFn>,
    lib_fns: HashMap<String, FnDecl>,
    stacks: HashMap<String, VmStackReflect>,
    gc_stacks: HashSet<String>,
    fn_sigs: HashMap<String, String>,
    stdout_lines: Vec<String>,
    mem_used: usize,
    mem_peak: usize,
    cache_used: usize,
    cache_peak: usize,
    call_used: usize,
    call_peak: usize,
    cache_hits: usize,
    cache_misses: usize,
    clear_events: usize,
    region_wipes: usize,
    par_lanes_executed: usize,
    next_cache_slot: usize,
    last_framebuffer: Option<(usize, usize, Vec<u8>)>,
    call_ctx: u64,
    call_depth: usize,
    env_pool: Vec<HashMap<String, RuntimeVar>>,
    t0: Instant,
}

impl Vm {
    fn new(program: &Program, report: &CompileReport) -> Self {
        let mut user_fns = HashMap::with_capacity(program.functions.len());
        let mut compiled_fns = HashMap::with_capacity(program.functions.len());
        for f in &program.functions {
            if f.name != "main" {
                if let Some(cfn) = try_compile_fn(f) {
                    compiled_fns.insert(f.name.clone(), cfn);
                }
            }
            user_fns.insert(f.name.clone(), f.clone());
        }
        let lib_fns = report
            .component_resolution
            .as_ref()
            .map(|r| r.resolved_fns.clone())
            .unwrap_or_default();
        let mut stacks = HashMap::with_capacity(program.stacks.len());
        let mut gc_stacks = HashSet::with_capacity(program.stacks.len());
        for sd in &program.stacks {
            if sd.gc_mode != "off" {
                gc_stacks.insert(sd.name.clone());
            }
            stacks.insert(
                sd.name.clone(),
                VmStackReflect {
                    name: sd.name.clone(),
                    gc_mode: sd.gc_mode.clone(),
                    cap_bytes: sd.mem_bytes,
                    live_bytes: 0,
                    peak_bytes: 0,
                    reclaimed_bytes: 0,
                    reclaim_count: 0,
                    live_slots: 0,
                },
            );
        }
        let mut fn_sigs = HashMap::with_capacity(program.functions.len());
        for f in &program.functions {
            let ps: Vec<String> = f
                .params
                .iter()
                .map(|p| {
                    let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
                    format!("{} {}: {}", p.mode, p.name, pt)
                })
                .collect();
            fn_sigs.insert(f.name.clone(), format!("fn {}({}) -> {}", f.name, ps.join(", "), f.return_type));
        }

        let init_mode: u64 = match program.call_cfg.mode.as_str() {
            "standard" => 0,
            "bitframe" => 2,
            "proc" => 3,
            _ => 1,
        };
        let init_stride: u64 = (program.call_cfg.stride.clamp(1, 16)) as u64;
        Self {
            program: program.clone(),
            report: report.clone(),
            user_fns,
            compiled_fns,
            lib_fns,
            stacks,
            gc_stacks,
            fn_sigs,
            stdout_lines: Vec::new(),
            mem_used: 0,
            mem_peak: 0,
            cache_used: 0,
            cache_peak: 0,
            call_used: 0,
            call_peak: 0,
            cache_hits: 0,
            cache_misses: 0,
            clear_events: 0,
            region_wipes: 0,
            par_lanes_executed: 0,
            next_cache_slot: 0,
            last_framebuffer: None,
            call_ctx: (init_stride << 8) | (init_mode << 16),
            call_depth: 0,
            env_pool: Vec::with_capacity(16),
            t0: Instant::now(),
        }
    }

    fn update_peaks(&mut self) {
        self.mem_peak = self.mem_peak.max(self.mem_used);
        self.cache_peak = self.cache_peak.max(self.cache_used);
        self.call_peak = self.call_peak.max(self.call_used);
    }

    fn alloc(
        &mut self,
        env: &mut HashMap<String, RuntimeVar>,
        name: &str,
        val: Value,
        ptype: &str,
        mut cap: Option<usize>,
        in_cache: bool,
    ) {
        let mut cap2 = None;
        if let Value::List(ref l) = val {
            cap = Some(l.capacity);
        } else if let Value::Mat(ref m) = val {
            cap = Some(m.rows);
            cap2 = Some(m.cols);
        } else if let Value::Img(ref g) = val {
            cap = Some(g.width);
            cap2 = Some(g.height);
        }
        let mb = default_type_size(ptype, cap, cap2);
        let cb = if in_cache { align_up(mb, 64) } else { 0 };
        let slot = if in_cache {
            let s = self.next_cache_slot;
            self.next_cache_slot += 1;
            Some(s)
        } else {
            None
        };
        env.insert(
            name.to_string(),
            RuntimeVar {
                name: name.to_string(),
                ptype: ptype.to_string(),
                value: val,
                mem_bytes: mb,
                cache_bytes: cb,
                in_cache,
                cache_slot: slot,
                stack_name: None,
            },
        );
        self.mem_used += mb;
        self.cache_used += cb;
        self.update_peaks();
    }

    fn free_runtime_var(&mut self, env: &mut HashMap<String, RuntimeVar>, name: &str) {
        if let Some(rv) = env.remove(name) {
            self.mem_used = self.mem_used.saturating_sub(rv.mem_bytes);
            self.cache_used = self.cache_used.saturating_sub(rv.cache_bytes);
            if let Some(ref sn) = rv.stack_name {
                if let Some(sr) = self.stacks.get_mut(sn) {
                    let freed = rv.mem_bytes.min(sr.live_bytes);
                    sr.live_bytes -= freed;
                    sr.reclaimed_bytes += rv.mem_bytes;
                    sr.reclaim_count += 1;
                    sr.live_slots = sr.live_slots.saturating_sub(1);
                }
            }
            self.clear_events += 1;
        }
    }

    fn free_all_vars(&mut self, env: &mut HashMap<String, RuntimeVar>) {
        for (_, rv) in env.drain() {
            self.mem_used = self.mem_used.saturating_sub(rv.mem_bytes);
            self.cache_used = self.cache_used.saturating_sub(rv.cache_bytes);
            if let Some(ref sn) = rv.stack_name {
                if let Some(sr) = self.stacks.get_mut(sn) {
                    let freed = rv.mem_bytes.min(sr.live_bytes);
                    sr.live_bytes -= freed;
                    sr.reclaimed_bytes += rv.mem_bytes;
                    sr.reclaim_count += 1;
                    sr.live_slots = sr.live_slots.saturating_sub(1);
                }
            }
            self.clear_events += 1;
        }
    }

    fn root_name(expr: &Expr) -> Option<&str> {
        match expr {
            Expr::VarRef { name, .. } => Some(name.as_str()),
            Expr::Index { target, .. } | Expr::Slice { target, .. } => Self::root_name(target),
            _ => None,
        }
    }

    fn pin(&mut self, env: &mut HashMap<String, RuntimeVar>, target: &Expr, slot: Option<usize>) -> Result<(), String> {
        let Some(root) = Self::root_name(target).map(|s| s.to_string()) else {
            return Ok(());
        };
        let already_cached = env.get(&root).map(|r| r.in_cache).unwrap_or(true);
        if already_cached {
            return Ok(());
        }
        let mem_bytes = env[&root].mem_bytes;
        let mut cb = align_up(mem_bytes, 64);
        if let Expr::Slice { start, end, .. } = target {
            let s = self.eval_expr(start, env)?.as_i64();
            let e = self.eval_expr(end, env)?.as_i64();
            cb = align_up(((e - s).max(1) as usize) * 8, 64);
        }
        let assigned_slot = slot.unwrap_or_else(|| {
            let s = self.next_cache_slot;
            self.next_cache_slot += 1;
            s
        });
        if let Some(rv) = env.get_mut(&root) {
            rv.in_cache = true;
            rv.cache_bytes = cb;
            rv.cache_slot = Some(assigned_slot);
        }
        self.cache_used += cb;
        self.update_peaks();
        Ok(())
    }

    fn evict(&mut self, env: &mut HashMap<String, RuntimeVar>, target: &Expr) {
        let Some(root) = Self::root_name(target).map(|s| s.to_string()) else {
            return;
        };
        if let Some(rv) = env.get_mut(&root) {
            if rv.in_cache {
                self.cache_used = self.cache_used.saturating_sub(rv.cache_bytes);
                rv.in_cache = false;
                rv.cache_bytes = 0;
                rv.cache_slot = None;
            }
        }
    }

    fn exec_program(&mut self) -> RunResult {
        self.t0 = Instant::now();
        let mut global_env = HashMap::new();
        let mut spawns = HashMap::new();
        let mut ret_val = Value::Void;
        let mut ok = true;
        let mut err_msg = None;

        self.call_used += 32;
        self.update_peaks();

        let res: Result<(), String> = (|| {
            if !self.program.top_stmts.is_empty() {
                let top = self.program.top_stmts.clone();
                if let Flow::Return(v) = self.exec_block(&top, &mut global_env, &mut spawns)? {
                    ret_val = v;
                    return Ok(());
                }
            }
            if let Some(main_fn) = self.user_fns.get("main").cloned() {
                ret_val = self.call_fn(&main_fn, &[], &mut global_env)?;
            }
            Ok(())
        })();

        if let Err(e) = res {
            ok = false;
            err_msg = Some(e);
        }

        self.call_used = self.call_used.saturating_sub(32);
        let elapsed_ms = self.t0.elapsed().as_secs_f64() * 1000.0;

        let final_mem_map: Vec<MemSlotInfo> = global_env
            .values()
            .map(|v| MemSlotInfo {
                name: v.name.clone(),
                ptype: v.ptype.clone(),
                bytes: v.mem_bytes,
                in_cache: v.in_cache,
                region: 0,
            })
            .collect();
        let final_cache_map: Vec<CacheSlotInfo> = global_env
            .values()
            .filter(|v| v.in_cache)
            .map(|v| CacheSlotInfo {
                name: v.name.clone(),
                ptype: v.ptype.clone(),
                bytes: v.cache_bytes,
                slot: v.cache_slot,
            })
            .collect();

        if self.last_framebuffer.is_none() {
            for v in global_env.values() {
                if let Value::Img(ref img) = v.value {
                    self.last_framebuffer = Some((img.width, img.height, img.pixels.clone()));
                    break;
                }
            }
        }

        RunResult {
            ok,
            stdout: self.stdout_lines.join("\n"),
            return_value: ret_val,
            mem_peak: self.mem_peak,
            cache_peak: self.cache_peak,
            call_peak: self.call_peak,
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            clear_events: self.clear_events,
            region_wipes: self.region_wipes,
            par_lanes_executed: self.par_lanes_executed,
            elapsed_ms,
            final_mem_map,
            final_cache_map,
            last_framebuffer: self.last_framebuffer.clone(),
            error: err_msg,
        }
    }

    fn exec_block(
        &mut self,
        stmts: &[Stmt],
        env: &mut HashMap<String, RuntimeVar>,
        spawns: &mut HashMap<String, SpawnedTask>,
    ) -> Result<Flow, String> {
        let gc_plan = if self.gc_stacks.is_empty() {
            HashMap::new()
        } else {
            crate::verifier::compute_gc_last_use(stmts, &self.gc_stacks, None)
        };
        for (idx, st) in stmts.iter().enumerate() {
            let fl = self.exec_stmt(st, env, spawns)?;
            if !matches!(fl, Flow::None) {
                return Ok(fl);
            }
            if let Some(drops) = gc_plan.get(&idx) {
                for (var_name, _stk) in drops {
                    self.free_runtime_var(env, var_name);
                }
            }
        }
        Ok(Flow::None)
    }

    fn apply_binop(op: &str, l: Value, r: Value) -> Result<Value, String> {
        match (l, r) {
            (Value::Vec2(a), Value::Vec2(b)) => Ok(Value::Vec2(match op {
                "+" => [a[0] + b[0], a[1] + b[1]],
                "-" => [a[0] - b[0], a[1] - b[1]],
                "*" => [a[0] * b[0], a[1] * b[1]],
                "/" => [a[0] / b[0], a[1] / b[1]],
                _ => return Err(format!("Unsupported vec2 op '{}'", op)),
            })),
            (Value::Vec2(a), s) => {
                let v = s.as_f64();
                Ok(Value::Vec2(match op {
                    "+" => [a[0] + v, a[1] + v],
                    "-" => [a[0] - v, a[1] - v],
                    "*" => [a[0] * v, a[1] * v],
                    "/" => [a[0] / v, a[1] / v],
                    _ => return Err(format!("Unsupported vec2 scalar op '{}'", op)),
                }))
            }
            (Value::Vec3(a), Value::Vec3(b)) => Ok(Value::Vec3(match op {
                "+" => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
                "-" => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
                "*" => [a[0] * b[0], a[1] * b[1], a[2] * b[2]],
                "/" => [a[0] / b[0], a[1] / b[1], a[2] / b[2]],
                _ => return Err(format!("Unsupported vec3 op '{}'", op)),
            })),
            (Value::Vec3(a), s) => {
                let v = s.as_f64();
                Ok(Value::Vec3(match op {
                    "+" => [a[0] + v, a[1] + v, a[2] + v],
                    "-" => [a[0] - v, a[1] - v, a[2] - v],
                    "*" => [a[0] * v, a[1] * v, a[2] * v],
                    "/" => [a[0] / v, a[1] / v, a[2] / v],
                    _ => return Err(format!("Unsupported vec3 scalar op '{}'", op)),
                }))
            }
            (s, Value::Vec3(b)) if matches!(s, Value::Int(_) | Value::Float(_)) => {
                let v = s.as_f64();
                Ok(Value::Vec3(match op {
                    "+" => [v + b[0], v + b[1], v + b[2]],
                    "-" => [v - b[0], v - b[1], v - b[2]],
                    "*" => [v * b[0], v * b[1], v * b[2]],
                    "/" => [v / b[0], v / b[1], v / b[2]],
                    _ => return Err(format!("Unsupported scalar vec3 op '{}'", op)),
                }))
            }
            (Value::Rgba(a), Value::Rgba(b)) => Ok(Value::Rgba(match op {
                "+" => [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
                "-" => [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]],
                "*" => [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]],
                "/" => [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]],
                _ => return Err(format!("Unsupported rgba op '{}'", op)),
            })),
            (Value::Rgba(a), s) => {
                let v = s.as_f64();
                Ok(Value::Rgba(match op {
                    "+" => [a[0] + v, a[1] + v, a[2] + v, a[3] + v],
                    "-" => [a[0] - v, a[1] - v, a[2] - v, a[3] - v],
                    "*" => [a[0] * v, a[1] * v, a[2] * v, a[3]],
                    "/" => [a[0] / v, a[1] / v, a[2] / v, a[3]],
                    _ => return Err(format!("Unsupported rgba scalar op '{}'", op)),
                }))
            }
            (Value::Vec4(a), Value::Vec4(b)) => Ok(Value::Vec4(match op {
                "+" => [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
                "-" => [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]],
                "*" => [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]],
                "/" => [a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]],
                _ => return Err(format!("Unsupported vec4 op '{}'", op)),
            })),
            (Value::Vec4(a), s) => {
                let v = s.as_f64();
                Ok(Value::Vec4(match op {
                    "+" => [a[0] + v, a[1] + v, a[2] + v, a[3] + v],
                    "-" => [a[0] - v, a[1] - v, a[2] - v, a[3] - v],
                    "*" => [a[0] * v, a[1] * v, a[2] * v, a[3] * v],
                    "/" => [a[0] / v, a[1] / v, a[2] / v, a[3] / v],
                    _ => return Err(format!("Unsupported vec4 scalar op '{}'", op)),
                }))
            }
            (Value::Str(a), Value::Str(b)) => Ok(match op {
                "+" => Value::Str(format!("{}{}", a, b)),
                "==" => Value::Bool(a == b),
                "!=" => Value::Bool(a != b),
                _ => return Err(format!("Unsupported str op '{}'", op)),
            }),
            (Value::Int(a), Value::Int(b)) => Ok(match op {
                "+" => Value::Int(a.wrapping_add(b)),
                "-" => Value::Int(a.wrapping_sub(b)),
                "*" => Value::Int(a.wrapping_mul(b)),
                "/" => {
                    if b == 0 {
                        return Err("Division by zero".into());
                    }
                    Value::Float(a as f64 / b as f64)
                }
                "%" => {
                    if b == 0 {
                        return Err("Modulo by zero".into());
                    }
                    if a == i64::MIN && b == -1 {
                        Value::Int(0)
                    } else {
                        Value::Int(a % b)
                    }
                }
                "==" => Value::Bool(a == b),
                "!=" => Value::Bool(a != b),
                "<" => Value::Bool(a < b),
                "<=" => Value::Bool(a <= b),
                ">" => Value::Bool(a > b),
                ">=" => Value::Bool(a >= b),
                _ => return Err(format!("Unsupported int op '{}'", op)),
            }),
            (la, rb) => {
                let a = la.as_f64();
                let b = rb.as_f64();
                Ok(match op {
                    "+" => Value::Float(a + b),
                    "-" => Value::Float(a - b),
                    "*" => Value::Float(a * b),
                    "/" => Value::Float(a / b),
                    "%" => Value::Float(a % b),
                    "==" => Value::Bool(a == b),
                    "!=" => Value::Bool(a != b),
                    "<" => Value::Bool(a < b),
                    "<=" => Value::Bool(a <= b),
                    ">" => Value::Bool(a > b),
                    ">=" => Value::Bool(a >= b),
                    _ => return Err(format!("Unsupported float op '{}'", op)),
                })
            }
        }
    }

    fn exec_clear_stmt(
        &mut self,
        targets: &[ClearTarget],
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<(), String> {
        for t in targets {
            match t {
                ClearTarget::Var { name, .. } => self.free_runtime_var(env, name),
                ClearTarget::Wildcard { pattern, .. } => {
                    let keys: Vec<String> = env.keys().filter(|k| glob_match(pattern, k)).cloned().collect();
                    for k in keys {
                        self.free_runtime_var(env, &k);
                    }
                }
                ClearTarget::Range { prefix, start, end, .. } => {
                    use std::fmt::Write;
                    let mut cand = String::with_capacity(prefix.len() + 12);
                    for idx in *start..=*end {
                        cand.clear();
                        let _ = write!(cand, "{}{}", prefix, idx);
                        if env.contains_key(&cand) {
                            self.free_runtime_var(env, &cand);
                        }
                    }
                }
                ClearTarget::ListSlice { name, start, end, .. } => {
                    let s = self.eval_expr(start, env)?.as_i64().max(0) as usize;
                    let e = self.eval_expr(end, env)?.as_i64().max(0) as usize;
                    if let Some(rv) = env.get_mut(name) {
                        if let Value::List(ref mut l) = rv.value {
                            l.clear_slice(s, e);
                            self.clear_events += 1;
                        }
                    }
                }
                ClearTarget::ListMethod { name, method, arg, .. } => {
                    let k = self.eval_expr(arg, env)?.as_i64().max(0) as usize;
                    if let Some(rv) = env.get_mut(name) {
                        if let Value::List(ref mut l) = rv.value {
                            match method.as_str() {
                                "tail" => l.clear_tail(k),
                                "head" => l.clear_head(k),
                                "keep" => l.clear_keep(k),
                                _ => {}
                            }
                            self.clear_events += 1;
                        }
                    }
                }
                ClearTarget::Stack { name, .. } => {
                    let keys: Vec<String> = env
                        .iter()
                        .filter(|(_, rv)| rv.stack_name.as_deref() == Some(name.as_str()))
                        .map(|(k, _)| k.clone())
                        .collect();
                    for k in keys {
                        self.free_runtime_var(env, &k);
                    }
                    self.clear_events += 1;
                }
            }
        }
        Ok(())
    }

    fn exec_dispatch_stmt(
        &mut self,
        kernel: &str,
        width: &Expr,
        height: &Expr,
        args: &[ParCallArg],
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<(), String> {
        let w = self.eval_expr(width, env)?.as_i64().max(1) as usize;
        let h = self.eval_expr(height, env)?.as_i64().max(1) as usize;
        let fn_decl = self
            .user_fns
            .get(kernel)
            .cloned()
            .ok_or_else(|| format!("Unknown dispatch kernel '{}'", kernel))?;

        let mut base_args = Vec::new();
        let mut img_target_name: Option<String> = None;
        let mut img_param_name: Option<String> = None;
        for (arg, param) in args.iter().zip(fn_decl.params.iter().skip(2)) {
            let val = self.eval_expr(&arg.expr, env)?;
            if matches!(val, Value::Img(_)) && matches!(param.mode.as_str(), "out" | "inout") {
                if let Expr::VarRef { name, .. } = &arg.expr {
                    img_target_name = Some(name.clone());
                    img_param_name = Some(param.name.clone());
                }
            }
            base_args.push((param.name.clone(), val));
        }

        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8).min(h);
        let rows_per_band = (h + workers - 1) / workers;
        let prog_c = &self.program;
        let rep_c = &self.report;

        let bands: Vec<Result<(usize, usize, Vec<u8>, usize, usize), String>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..workers {
                let y0 = tid * rows_per_band;
                let y1 = ((tid + 1) * rows_per_band).min(h);
                if y0 >= y1 {
                    continue;
                }
                let fc = fn_decl.clone();
                let bargs = base_args.clone();
                let ipname = img_param_name.clone();
                handles.push(s.spawn(move || {
                    let mut sub_vm = Vm::new(prog_c, rep_c);
                    let mut sub_env = HashMap::new();
                    let gx_name = fc.params.first().map(|p| p.name.clone()).unwrap_or_else(|| "i_gx".into());
                    let gy_name = fc.params.get(1).map(|p| p.name.clone()).unwrap_or_else(|| "i_gy".into());
                    sub_vm.alloc(&mut sub_env, &gx_name, Value::Int(0), "i64", None, false);
                    sub_vm.alloc(&mut sub_env, &gy_name, Value::Int(0), "i64", None, false);

                    for (p, (pname, pval)) in fc.params.iter().skip(2).zip(bargs.into_iter()) {
                        let val_to_insert = if ipname.as_deref() == Some(pname.as_str()) {
                            Value::Img(Box::new(StackImg::new_band(w, h, y0, y1 - y0)))
                        } else {
                            pval
                        };
                        let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&pname)).unwrap_or("f64");
                        sub_vm.alloc(&mut sub_env, &pname, val_to_insert, pt, p.capacity, false);
                    }

                    let param_keys: HashSet<String> = sub_env.keys().cloned().collect();
                    let mut sp = HashMap::new();
                    for py in y0..y1 {
                        if let Some(slot) = sub_env.get_mut(&gy_name) {
                            slot.value = Value::Int(py as i64);
                        }
                        for px in 0..w {
                            if let Some(slot) = sub_env.get_mut(&gx_name) {
                                slot.value = Value::Int(px as i64);
                            }
                            let _ = sub_vm.exec_block(&fc.body, &mut sub_env, &mut sp)?;
                            let locals: Vec<String> = sub_env.keys().filter(|k| !param_keys.contains(*k)).cloned().collect();
                            for lk in locals {
                                sub_vm.free_runtime_var(&mut sub_env, &lk);
                            }
                        }
                    }
                    let band_pixels = if let Some(ref ipn) = ipname {
                        if let Some(rv) = sub_env.get(ipn) {
                            if let Value::Img(ref bimg) = rv.value { bimg.pixels.clone() } else { Vec::new() }
                        } else { Vec::new() }
                    } else { Vec::new() };
                    Ok((y0, y1, band_pixels, sub_vm.cache_hits, sub_vm.cache_misses))
                }));
            }
            handles
                .into_iter()
                .map(|jh| jh.join().map_err(|_| "dispatch worker panicked".to_string()).and_then(|r| r))
                .collect()
        });

        for bres in bands {
            let (y0, y1, bpixels, ch, cm) = bres?;
            if let Some(ref tname) = img_target_name {
                if let Some(rv) = env.get_mut(tname) {
                    if let Value::Img(ref mut dst) = rv.value {
                        let start = y0 * w * 4;
                        let end = y1 * w * 4;
                        if end <= dst.pixels.len() && bpixels.len() == end - start {
                            dst.pixels[start..end].copy_from_slice(&bpixels);
                        }
                    }
                }
            }
            self.cache_hits += ch;
            self.cache_misses += cm;
        }
        if let Some(ref tname) = img_target_name {
            if let Some(rv) = env.get(tname) {
                if let Value::Img(ref dst) = rv.value {
                    self.last_framebuffer = Some((dst.width, dst.height, dst.pixels.clone()));
                }
            }
        }
        self.par_lanes_executed += workers;
        Ok(())
    }

    fn exec_par_over_stmt(
        &mut self,
        source: &str,
        chunk_size: &Expr,
        slice_var: &str,
        out_var: Option<&String>,
        body: &[Stmt],
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<(), String> {
        let src_data = match &env.get(source).ok_or_else(|| format!("Undefined '{}'", source))?.value {
            Value::List(l) => l.data.clone(),
            _ => return Err("par over requires a list".into()),
        };
        let chunk = (self.eval_expr(chunk_size, env)?.as_i64().max(1)) as usize;
        let max_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 32);
        let eff_chunk = chunk.max(src_data.len().div_ceil(max_workers).max(1));
        let chunks: Vec<Vec<Value>> = src_data.chunks(eff_chunk).map(|c| c.to_vec()).collect();
        let prog_c = &self.program;
        let rep_c = &self.report;

        let mut base_env = HashMap::new();
        for (k, v) in env.iter() {
            if k != source && out_var.map(|o| o.as_str()) != Some(k.as_str()) {
                base_env.insert(k.clone(), v.clone());
            }
        }

        let results: Vec<Result<(Vec<Value>, usize, usize), String>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for ch_data in chunks {
                let mut sub_env = base_env.clone();
                handles.push(s.spawn(move || {
                    let mut sub_vm = Vm::new(prog_c, rep_c);
                    let cap = ch_data.len();
                    sub_vm.alloc(&mut sub_env, slice_var, Value::List(Box::new(StackList::new(cap, ch_data))), "list", Some(cap), true);
                    if let Some(ov) = out_var {
                        sub_vm.alloc(&mut sub_env, ov, Value::List(Box::new(StackList::new(cap, Vec::new()))), "list", Some(cap), false);
                    }
                    let mut sp = HashMap::new();
                    sub_vm.exec_block(body, &mut sub_env, &mut sp)?;
                    let out_items = if let Some(ov) = out_var {
                        match sub_env.get(ov).map(|r| &r.value) {
                            Some(Value::List(l)) => l.data.clone(),
                            _ => Vec::new(),
                        }
                    } else {
                        Vec::new()
                    };
                    Ok((out_items, sub_vm.cache_hits, sub_vm.cache_misses))
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| "par over worker panicked".to_string()).and_then(|r| r))
                .collect()
        });

        for res in results {
            let (out_chunk, ch, cm) = res?;
            if let Some(ov) = out_var {
                if let Some(rv) = env.get_mut(ov) {
                    if let Value::List(ref mut l) = rv.value {
                        l.extend(out_chunk);
                    }
                }
            }
            self.cache_hits += ch;
            self.cache_misses += cm;
            self.par_lanes_executed += 1;
        }
        Ok(())
    }

    fn exec_stmt(
        &mut self,
        st: &Stmt,
        env: &mut HashMap<String, RuntimeVar>,
        spawns: &mut HashMap<String, SpawnedTask>,
    ) -> Result<Flow, String> {
        match st {
            Stmt::VarAssign { name, value, op, capacity, in_cache, stack_name, explicit_type, .. } => {
                let mut val = self.eval_expr(value, env)?;
                if op == "=" {
                    if !env.contains_key(name) {
                        let ptype = explicit_type.as_deref().or_else(|| infer_preset_type(name)).unwrap_or("f64");
                        if ptype == "list" {
                            if let Value::List(ref mut l) = val {
                                if let Some(c) = capacity { l.capacity = l.capacity.max(*c); }
                            } else {
                                val = Value::List(Box::new(StackList::new(capacity.unwrap_or(64), Vec::new())));
                            }
                        }
                        self.alloc(env, name, val, ptype, *capacity, *in_cache);
                        if let (Some(sn), Some(rv)) = (stack_name.as_ref(), env.get_mut(name)) {
                            rv.stack_name = Some(sn.clone());
                            if let Some(sr) = self.stacks.get_mut(sn) {
                                sr.live_bytes += rv.mem_bytes;
                                sr.peak_bytes = sr.peak_bytes.max(sr.live_bytes);
                                sr.live_slots += 1;
                            }
                        }
                    } else {
                        if let Some(rv) = env.get_mut(name) { rv.value = val; }
                        if *in_cache && !env[name].in_cache {
                            self.pin(env, &Expr::VarRef { name: name.clone(), line: 0 }, None)?;
                        }
                    }
                } else {
                    let rv = env.get_mut(name).ok_or_else(|| format!("Undefined variable '{}'", name))?;
                    match (op.as_str(), &mut rv.value, &val) {
                        ("+=", Value::Int(a), Value::Int(b)) => *a = a.wrapping_add(*b),
                        ("-=", Value::Int(a), Value::Int(b)) => *a = a.wrapping_sub(*b),
                        ("*=", Value::Int(a), Value::Int(b)) => *a = a.wrapping_mul(*b),
                        ("+=", Value::Float(a), Value::Float(b)) => *a += *b,
                        ("-=", Value::Float(a), Value::Float(b)) => *a -= *b,
                        ("*=", Value::Float(a), Value::Float(b)) => *a *= *b,
                        _ => {
                            let cur = std::mem::replace(&mut rv.value, Value::Void);
                            rv.value = Self::apply_binop(op.trim_end_matches('='), cur, val)?;
                        }
                    }
                }
            }
            Stmt::IndexAssign { target, index, index2, value, op, .. } => {
                let idx = self.eval_expr(index, env)?.as_i64().max(0) as usize;
                let i2 = if let Some(ix2) = index2 { self.eval_expr(ix2, env)?.as_i64().max(0) as usize } else { 0 };
                let val = self.eval_expr(value, env)?;
                let rv = env.get_mut(target).ok_or_else(|| format!("Undefined '{}'", target))?;
                match &mut rv.value {
                    Value::List(l) => {
                        let slot = l.data.get_mut(idx).ok_or_else(|| "List index out of bounds".to_string())?;
                        if op == "=" { *slot = val; }
                        else {
                            let cur = std::mem::replace(slot, Value::Void);
                            *slot = Self::apply_binop(op.trim_end_matches('='), cur, val)?;
                        }
                    }
                    Value::Mat(m) => {
                        if idx >= m.rows || i2 >= m.cols {
                            return Err("Mat index out of bounds".into());
                        }
                        let flat = idx.checked_mul(m.cols).and_then(|o| o.checked_add(i2))
                            .ok_or_else(|| "Mat index overflow".to_string())?;
                        let slot = m.data.get_mut(flat).ok_or_else(|| "Mat index out of bounds".to_string())?;
                        let cur = Value::Float(*slot);
                        *slot = if op == "=" { val.as_f64() } else { Self::apply_binop(op.trim_end_matches('='), cur, val)?.as_f64() };
                    }
                    Value::Vec4(v) => {
                        let slot = v.get_mut(idx).ok_or_else(|| "Vec4 index out of bounds".to_string())?;
                        let cur = Value::Float(*slot);
                        *slot = if op == "=" { val.as_f64() } else { Self::apply_binop(op.trim_end_matches('='), cur, val)?.as_f64() };
                    }
                    _ => {}
                }
            }
            Stmt::Clear { targets, .. } => self.exec_clear_stmt(targets, env)?,
            Stmt::Cache { op, target, slot, .. } => match op.as_str() {
                "pin" | "prefetch" => self.pin(env, target, *slot)?,
                "evict" => self.evict(env, target),
                "flush" => { let _ = self.eval_expr(target, env)?; }
                _ => {}
            },
            Stmt::Region { body, target_var, .. } => {
                let yval = self.exec_region(body, env, spawns)?;
                if let Some(tv) = target_var {
                    if !env.contains_key(tv) {
                        let pt = infer_preset_type(tv).unwrap_or("f64");
                        self.alloc(env, tv, yval, pt, None, false);
                    } else if let Some(slot) = env.get_mut(tv) {
                        slot.value = yval;
                    }
                }
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                if self.eval_expr(cond, env)?.as_bool() {
                    return self.exec_block(then_body, env, spawns);
                } else if !else_body.is_empty() {
                    return self.exec_block(else_body, env, spawns);
                }
            }
            Stmt::Switch { expr, mode, width, cases, default_body, .. } => {
                let raw = self.eval_expr(expr, env)?.as_i64();
                let key = match mode.as_str() {
                    "call" => vm_call_slice(self.call_ctx, raw, width.unwrap_or(4) as i64),
                    "bit" => if raw == 0 { -1 } else { (raw as u64).trailing_zeros() as i64 },
                    _ => raw,
                };
                let mut matched_body: Option<&[Stmt]> = None;
                for cs in cases {
                    if cs.patterns.iter().any(|&(lo, hi)| match hi { Some(h) => key >= lo && key <= h, None => key == lo }) {
                        matched_body = Some(&cs.body);
                        break;
                    }
                }
                if let Some(body) = matched_body { return self.exec_block(body, env, spawns); }
                else if !default_body.is_empty() { return self.exec_block(default_body, env, spawns); }
            }
            Stmt::For { var, start, end, step, body, .. } => {
                let s = self.eval_expr(start, env)?.as_i64();
                let e = self.eval_expr(end, env)?.as_i64();
                let stp = if let Some(se) = step { self.eval_expr(se, env)?.as_i64() } else { 1 };
                if stp == 0 { return Err("for step cannot be 0".into()); }
                let had_var = env.contains_key(var);
                if !had_var {
                    let pt = infer_preset_type(var).unwrap_or("i64");
                    self.alloc(env, var, Value::Int(s), pt, None, false);
                }
                let mut cur = s;
                while (stp > 0 && cur < e) || (stp < 0 && cur > e) {
                    if let Some(slot) = env.get_mut(var) { slot.value = Value::Int(cur); }
                    match self.exec_block(body, env, spawns)? {
                        Flow::None | Flow::Continue => {}
                        Flow::Break => break,
                        Flow::Return(v) => { if !had_var { self.free_runtime_var(env, var); } return Ok(Flow::Return(v)); }
                        Flow::Yield(v) => { if !had_var { self.free_runtime_var(env, var); } return Ok(Flow::Yield(v)); }
                    }
                    cur = match cur.checked_add(stp) {
                        Some(nx) => nx,
                        None => break,
                    };
                }
                if !had_var { self.free_runtime_var(env, var); }
            }
            Stmt::While { cond, bound, body, .. } => {
                let limit = bound.unwrap_or(10_000);
                let mut iters = 0usize;
                while iters < limit && self.eval_expr(cond, env)?.as_bool() {
                    iters += 1;
                    match self.exec_block(body, env, spawns)? {
                        Flow::None | Flow::Continue => {}
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        Flow::Yield(v) => return Ok(Flow::Yield(v)),
                    }
                }
            }
            Stmt::ParBlock { tasks, .. } => self.exec_par_tasks(tasks, env)?,
            Stmt::Spawn { handle_var, call, .. } => {
                let fn_decl = self.user_fns.get(&call.callee).cloned().ok_or_else(|| format!("Unknown '{}'", call.callee))?;
                let prepared = self.prepare_task_args(&fn_decl, call, env)?;
                let (prog_clone, rep_clone, fn_clone) = (self.program.clone(), self.report.clone(), fn_decl.clone());
                let handle = std::thread::spawn(move || Self::run_worker_task(&prog_clone, &rep_clone, &fn_clone, prepared));
                spawns.insert(handle_var.clone(), SpawnedTask { handle, fn_decl, call: call.clone() });
            }
            Stmt::Join { handles, .. } => {
                for h in handles {
                    if let Some(st) = spawns.remove(h) {
                        let (w_out, red_upd, sub_stats) = st.handle.join().map_err(|_| "Worker thread panicked".to_string())??;
                        self.apply_worker_results(&st.fn_decl, &st.call, w_out, red_upd, env)?;
                        self.merge_sub_stats(sub_stats);
                    }
                }
            }
            Stmt::Dispatch { kernel, width, height, args, .. } => self.exec_dispatch_stmt(kernel, width, height, args, env)?,
            Stmt::ParOver { source, chunk_size, slice_var, out_var, body, .. } => self.exec_par_over_stmt(source, chunk_size, slice_var, out_var.as_ref(), body, env)?,
            Stmt::Return { value, .. } => {
                let v = if let Some(e) = value { self.eval_expr(e, env)? } else { Value::Void };
                return Ok(Flow::Return(v));
            }
            Stmt::Yield { value, .. } => return Ok(Flow::Yield(self.eval_expr(value, env)?)),
            Stmt::Break { .. } => return Ok(Flow::Break),
            Stmt::Continue { .. } => return Ok(Flow::Continue),
            Stmt::ExprStmt { expr, .. } => { let _ = self.eval_expr(expr, env)?; }
        }
        Ok(Flow::None)
    }

    fn exec_region(
        &mut self,
        body: &[Stmt],
        env: &mut HashMap<String, RuntimeVar>,
        spawns: &mut HashMap<String, SpawnedTask>,
    ) -> Result<Value, String> {
        let saved_keys: HashSet<String> = env.keys().cloned().collect();
        let saved_cache: HashMap<String, (bool, usize, Option<usize>)> = env
            .iter()
            .map(|(k, v)| (k.clone(), (v.in_cache, v.cache_bytes, v.cache_slot)))
            .collect();

        let fl = self.exec_block(body, env, spawns)?;
        let yielded = match fl {
            Flow::Yield(v) => v,
            _ => Value::Void,
        };

        let to_remove: Vec<String> = env.keys().filter(|k| !saved_keys.contains(*k)).cloned().collect();
        for k in to_remove {
            self.free_runtime_var(env, &k);
        }
        for (k, (ic, cb, sl)) in saved_cache {
            if let Some(rv) = env.get_mut(&k) {
                if rv.in_cache != ic {
                    self.cache_used = self.cache_used.saturating_sub(rv.cache_bytes) + cb;
                    rv.in_cache = ic;
                    rv.cache_bytes = cb;
                    rv.cache_slot = sl;
                }
            }
        }
        self.region_wipes += 1;
        Ok(yielded)
    }

    fn prepare_task_args(
        &mut self,
        fn_decl: &FnDecl,
        call: &ParTaskCall,
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<Vec<(String, Value)>, String> {
        let mut prepared = Vec::new();
        for (arg, param) in call.args.iter().zip(fn_decl.params.iter()) {
            if matches!(param.mode.as_str(), "out" | "reduce") {
                let mut val = if let Expr::VarRef { name, .. } = &arg.expr {
                    env.get(name).map(|rv| rv.value.clone()).unwrap_or(Value::Void)
                } else {
                    Value::List(Box::new(StackList::new(64, Vec::new())))
                };
                if param.mode == "reduce" {
                    let op = param.reduce_op.as_deref().or(arg.reduce_op.as_deref()).unwrap_or("+");
                    if op == "+" {
                        val = Value::Float(0.0);
                    } else if op == "*" {
                        val = Value::Float(1.0);
                    }
                }
                prepared.push((param.name.clone(), val));
            } else {
                let val = self.eval_expr(&arg.expr, env)?;
                prepared.push((param.name.clone(), val));
            }
        }
        Ok(prepared)
    }

    fn run_worker_task(
        program: &Program,
        report: &CompileReport,
        fn_decl: &FnDecl,
        prepared_args: Vec<(String, Value)>,
    ) -> Result<(HashMap<String, Value>, HashMap<String, (String, Value)>, VmStats), String> {
        let mut sub_vm = Vm::new(program, report);
        let mut sub_env = HashMap::new();
        for (p, (pname, pval)) in fn_decl.params.iter().zip(prepared_args.into_iter()) {
            let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&pname)).unwrap_or("f64");
            sub_vm.alloc(&mut sub_env, &pname, pval, pt, p.capacity, false);
        }
        sub_vm.call_used += 32 + 16 * fn_decl.params.len();
        sub_vm.update_peaks();
        let mut sp = HashMap::new();
        let _ = sub_vm.exec_block(&fn_decl.body, &mut sub_env, &mut sp)?;

        let mut out_vals = HashMap::new();
        let mut red_vals = HashMap::new();
        for p in &fn_decl.params {
            if matches!(p.mode.as_str(), "out" | "inout") {
                if let Some(rv) = sub_env.get(&p.name) {
                    out_vals.insert(p.name.clone(), rv.value.clone());
                }
            } else if p.mode == "reduce" {
                if let Some(rv) = sub_env.get(&p.name) {
                    red_vals.insert(p.name.clone(), (p.reduce_op.clone().unwrap_or_else(|| "+".into()), rv.value.clone()));
                }
            }
        }
        let stats = VmStats {
            mem_peak: sub_vm.mem_peak,
            cache_peak: sub_vm.cache_peak,
            call_peak: sub_vm.call_peak,
            cache_hits: sub_vm.cache_hits,
            cache_misses: sub_vm.cache_misses,
        };
        Ok((out_vals, red_vals, stats))
    }

    fn apply_worker_results(
        &mut self,
        fn_decl: &FnDecl,
        call: &ParTaskCall,
        mut worker_out: HashMap<String, Value>,
        mut reduce_updates: HashMap<String, (String, Value)>,
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<(), String> {
        for (arg, param) in call.args.iter().zip(fn_decl.params.iter()) {
            if matches!(param.mode.as_str(), "out" | "inout") {
                if let Some(val) = worker_out.remove(&param.name) {
                    match &arg.expr {
                        Expr::VarRef { name, .. } => {
                            if let Some(rv) = env.get_mut(name) {
                                rv.value = val;
                            }
                        }
                        Expr::Index { target, index, .. } => {
                            if let Expr::VarRef { name, .. } = target.as_ref() {
                                let idx = self.eval_expr(index, env)?.as_i64().max(0) as usize;
                                if let Some(rv) = env.get_mut(name) {
                                    if let Value::List(ref mut l) = rv.value {
                                        if let Some(slot) = l.data.get_mut(idx) {
                                            *slot = val;
                                        } else {
                                            return Err("Worker list index out of bounds".into());
                                        }
                                    }
                                }
                            }
                        }
                        Expr::Slice { target, start, end, .. } => {
                            if let Expr::VarRef { name, .. } = target.as_ref() {
                                let s = self.eval_expr(start, env)?.as_i64().max(0) as usize;
                                let e = self.eval_expr(end, env)?.as_i64().max(0) as usize;
                                if let Some(rv) = env.get_mut(name) {
                                    if let (Value::List(ref mut dst), Value::List(src)) = (&mut rv.value, val) {
                                        let len = e.saturating_sub(s).min(src.data.len());
                                        let end_dst = s.checked_add(len).ok_or_else(|| "Slice overflow".to_string())?;
                                        if end_dst > dst.data.len() {
                                            return Err("Worker slice out of bounds".into());
                                        }
                                        dst.data[s..end_dst].clone_from_slice(&src.data[..len]);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            } else if param.mode == "reduce" {
                if let Some((op, delta)) = reduce_updates.remove(&param.name) {
                    if let Expr::VarRef { name, .. } = &arg.expr {
                        if let Some(rv) = env.get_mut(name) {
                            let cur = rv.value.clone();
                            rv.value = match op.as_str() {
                                "+" => Self::apply_binop("+", cur, delta)?,
                                "*" => Self::apply_binop("*", cur, delta)?,
                                "min" => Value::Float(cur.as_f64().min(delta.as_f64())),
                                "max" => Value::Float(cur.as_f64().max(delta.as_f64())),
                                _ => cur,
                            };
                        }
                    }
                }
            } else if param.mode == "move" {
                if let Expr::VarRef { name, .. } = &arg.expr {
                    self.free_runtime_var(env, name);
                }
            }
        }
        self.par_lanes_executed += 1;
        Ok(())
    }

    fn merge_sub_stats(&mut self, st: VmStats) {
        self.mem_peak = self.mem_peak.max(self.mem_used + st.mem_peak);
        self.cache_peak = self.cache_peak.max(self.cache_used + st.cache_peak);
        self.call_peak = self.call_peak.max(self.call_used + st.call_peak);
        self.cache_hits += st.cache_hits;
        self.cache_misses += st.cache_misses;
    }

    fn exec_par_tasks(&mut self, tasks: &[ParTaskCall], env: &mut HashMap<String, RuntimeVar>) -> Result<(), String> {
        let mut jobs = Vec::new();
        for task in tasks {
            let fn_decl = self.user_fns.get(&task.callee).cloned().ok_or_else(|| format!("Unknown '{}'", task.callee))?;
            let pargs = self.prepare_task_args(&fn_decl, task, env)?;
            jobs.push((fn_decl, task.clone(), pargs));
        }

        let prog_c = &self.program;
        let rep_c = &self.report;

        let results: Vec<Result<(HashMap<String, Value>, HashMap<String, (String, Value)>, VmStats), String>> =
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (fn_decl, _, pargs) in &jobs {
                    let fc = fn_decl.clone();
                    let pc = pargs.clone();
                    handles.push(s.spawn(move || Self::run_worker_task(prog_c, rep_c, &fc, pc)));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().map_err(|_| "Worker thread panicked".to_string()).and_then(|r| r))
                    .collect()
            });

        for ((fn_decl, call, _), res) in jobs.into_iter().zip(results.into_iter()) {
            let (w_out, red_upd, sub_stats) = res?;
            self.apply_worker_results(&fn_decl, &call, w_out, red_upd, env)?;
            self.merge_sub_stats(sub_stats);
        }
        Ok(())
    }

    fn call_fn(
        &mut self,
        fn_decl: &FnDecl,
        arg_exprs: &[Expr],
        caller_env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<Value, String> {
        const MAX_CALL_DEPTH: usize = if cfg!(debug_assertions) { 24 } else { 512 };
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(format!("Call stack depth limit ({MAX_CALL_DEPTH}) exceeded"));
        }
        self.call_depth += 1;
        let res = self.call_fn_inner(fn_decl, arg_exprs, caller_env);
        self.call_depth = self.call_depth.saturating_sub(1);
        res
    }

    fn call_fn_inner(
        &mut self,
        fn_decl: &FnDecl,
        arg_exprs: &[Expr],
        caller_env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<Value, String> {
        let mut eval_args = Vec::with_capacity(arg_exprs.len());
        for a in arg_exprs {
            eval_args.push(self.eval_expr(a, caller_env)?);
        }
        if let Some(cfn) = self.compiled_fns.get(&fn_decl.name) {
            if eval_args
                .iter()
                .all(|v| matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_) | Value::List(_)))
            {
                let frame_call = 32 + 16 * fn_decl.params.len();
                let res = exec_compiled_fn(cfn, &eval_args);
                self.call_peak = self.call_peak.max(self.call_used + frame_call);
                return res;
            }
        }
        let mut fn_env = self
            .env_pool
            .pop()
            .unwrap_or_else(|| HashMap::with_capacity(fn_decl.params.len() + 8));
        fn_env.clear();
        for (p, val) in fn_decl.params.iter().zip(eval_args.into_iter()) {
            let pt = p.type_name.as_deref().or_else(|| infer_preset_type(&p.name)).unwrap_or("f64");
            self.alloc(&mut fn_env, &p.name, val, pt, p.capacity, false);
        }

        let frame_call = 32 + 16 * fn_decl.params.len();
        self.call_used += frame_call;
        self.update_peaks();
        let prev_ctx = self.call_ctx;
        if fn_decl.name != "main" {
            let depth = (prev_ctx & 0xFF).saturating_add(1).min(255);
            let cfg = prev_ctx & 0x00FF_FFFF_00;
            let mut tag: u32 = 2166136261;
            for b in fn_decl.name.as_bytes() { tag = (tag ^ (*b as u32)).wrapping_mul(16777619); }
            let mix = ((prev_ctx >> 32) ^ (tag as u64)).wrapping_mul(0x9E37_79B1) & 0xFFFF_FFFF;
            self.call_ctx = depth | cfg | (mix << 32);
        }

        let mut sp = HashMap::new();
        let block_res = self.exec_block(&fn_decl.body, &mut fn_env, &mut sp);
        self.call_ctx = prev_ctx;
        let fl = block_res?;
        let ret = match fl {
            Flow::Return(v) => v,
            _ => Value::Void,
        };

        for (p, a_expr) in fn_decl.params.iter().zip(arg_exprs.iter()) {
            if matches!(p.mode.as_str(), "out" | "inout") {
                if let Expr::VarRef { name, .. } = a_expr {
                    if let Some(val) = fn_env.get_mut(&p.name).map(|r| std::mem::replace(&mut r.value, Value::Void)) {
                        if let Some(cv) = caller_env.get_mut(name) {
                            cv.value = val;
                        }
                    }
                }
            }
        }
        self.free_all_vars(&mut fn_env);
        if self.env_pool.len() < 64 {
            self.env_pool.push(fn_env);
        }
        self.call_used = self.call_used.saturating_sub(frame_call);
        Ok(ret)
    }

    fn eval_expr(&mut self, expr: &Expr, env: &mut HashMap<String, RuntimeVar>) -> Result<Value, String> {
        match expr {
            Expr::Int { val, .. } => Ok(Value::Int(*val)),
            Expr::Float { val, .. } => Ok(Value::Float(*val)),
            Expr::Bool { val, .. } => Ok(Value::Bool(*val)),
            Expr::Str { val, .. } => Ok(Value::Str(val.clone())),
            Expr::VarRef { name, .. } => env
                .get(name)
                .map(|r| r.value.clone())
                .ok_or_else(|| format!("Undefined variable '{}'", name)),
            Expr::ListLit { elements, .. } => {
                let mut vals = Vec::with_capacity(elements.len());
                for el in elements {
                    vals.push(self.eval_expr(el, env)?);
                }
                Ok(Value::List(Box::new(StackList::new(vals.len().max(64), vals))))
            }
            Expr::VecLit { elements, .. } => {
                let mut vals = Vec::with_capacity(elements.len().min(4));
                for el in elements.iter().take(4) {
                    vals.push(self.eval_expr(el, env)?.as_f64());
                }
                match vals.len() {
                    2 => Ok(Value::Vec2([vals[0], vals[1]])),
                    3 => Ok(Value::Vec3([vals[0], vals[1], vals[2]])),
                    _ => {
                        let mut v = [0.0; 4];
                        for (i, &x) in vals.iter().enumerate() {
                            v[i] = x;
                        }
                        Ok(Value::Vec4(v))
                    }
                }
            }
            Expr::MatLit { rows, cols, fill, .. } => {
                let r = self.eval_expr(rows, env)?.as_i64().max(1) as usize;
                let c = self.eval_expr(cols, env)?.as_i64().max(1) as usize;
                let f = if let Some(fe) = fill {
                    self.eval_expr(fe, env)?.as_f64()
                } else {
                    0.0
                };
                Ok(Value::Mat(Box::new(StackMat::try_new(r, c, f, crate::vm_types::MAX_STACK_ALLOC_BYTES)?)))
            }
            Expr::Pipe { target, .. } => {
                if let Some(root) = Self::root_name(target) {
                    if env.get(root).map(|r| r.in_cache).unwrap_or(false) {
                        self.cache_hits += 1;
                    } else {
                        self.cache_misses += 1;
                    }
                }
                self.eval_expr(target, env)
            }
            Expr::UnaryOp { op, operand, .. } => {
                let val = self.eval_expr(operand, env)?;
                match op.as_str() {
                    "-" => match val {
                        Value::Int(i) => Ok(Value::Int(i.checked_neg().ok_or("Integer overflow in unary '-'")?)),
                        Value::Float(f) => Ok(Value::Float(-f)),
                        Value::Vec2(v) => Ok(Value::Vec2([-v[0], -v[1]])),
                        Value::Vec3(v) => Ok(Value::Vec3([-v[0], -v[1], -v[2]])),
                        Value::Vec4(v) => Ok(Value::Vec4([-v[0], -v[1], -v[2], -v[3]])),
                        Value::Quat(v) => Ok(Value::Quat([-v[0], -v[1], -v[2], -v[3]])),
                        Value::Rgba(v) => Ok(Value::Rgba([-v[0], -v[1], -v[2], -v[3]])),
                        _ => Err("Invalid unary '-'".into()),
                    },
                    "!" => Ok(Value::Bool(!val.as_bool())),
                    _ => Err(format!("Unknown unary op '{}'", op)),
                }
            }
            Expr::BinOp { op, left, right, .. } => {
                if op == "&&" {
                    return Ok(Value::Bool(
                        self.eval_expr(left, env)?.as_bool() && self.eval_expr(right, env)?.as_bool(),
                    ));
                }
                if op == "||" {
                    return Ok(Value::Bool(
                        self.eval_expr(left, env)?.as_bool() || self.eval_expr(right, env)?.as_bool(),
                    ));
                }
                let l = self.eval_expr(left, env)?;
                let r = self.eval_expr(right, env)?;
                Self::apply_binop(op, l, r)
            }
            Expr::Index { target, index, index2, .. } => {
                let obj = self.eval_expr(target, env)?;
                let i1 = self.eval_expr(index, env)?.as_i64().max(0) as usize;
                match obj {
                    Value::List(l) => l.data.get(i1).cloned().ok_or_else(|| "List index out of bounds".into()),
                    Value::Vec2(v) => Ok(Value::Float(*v.get(i1).ok_or_else(|| "Vec2 index out of bounds".to_string())?)),
                    Value::Vec3(v) => Ok(Value::Float(*v.get(i1).ok_or_else(|| "Vec3 index out of bounds".to_string())?)),
                    Value::Vec4(v) => Ok(Value::Float(*v.get(i1).ok_or_else(|| "Vec4 index out of bounds".to_string())?)),
                    Value::Quat(q) => Ok(Value::Float(*q.get(i1).ok_or_else(|| "Quat index out of bounds".to_string())?)),
                    Value::Rgba(c) => Ok(Value::Float(*c.get(i1).ok_or_else(|| "Rgba index out of bounds".to_string())?)),
                    Value::Mat(m) => {
                        let i2 = if let Some(ix2) = index2 {
                            self.eval_expr(ix2, env)?.as_i64().max(0) as usize
                        } else {
                            0
                        };
                        if i1 >= m.rows || i2 >= m.cols {
                            return Err("Mat index out of bounds".into());
                        }
                        let flat = i1.checked_mul(m.cols).and_then(|o| o.checked_add(i2))
                            .ok_or_else(|| "Mat index overflow".to_string())?;
                        Ok(Value::Float(*m.data.get(flat).ok_or_else(|| "Mat index out of bounds".to_string())?))
                    }
                    _ => Err("Indexing unsupported type".into()),
                }
            }
            Expr::Slice { target, start, end, .. } => {
                let obj = self.eval_expr(target, env)?;
                let s = self.eval_expr(start, env)?.as_i64().max(0) as usize;
                let e = self.eval_expr(end, env)?.as_i64().max(0) as usize;
                if let Value::List(l) = obj {
                    let hi = e.min(l.data.len());
                    let lo = s.min(hi);
                    Ok(Value::List(Box::new(StackList::new((hi - lo).max(64), l.data[lo..hi].to_vec()))))
                } else {
                    Err("Slicing unsupported type".into())
                }
            }
            Expr::RegionExpr { body, .. } => {
                let mut sp = HashMap::new();
                self.exec_region(body, env, &mut sp)
            }
            Expr::MethodCall { target, method, args, .. } => {
                let full = format!("{}.{}", target, method);
                if let Some(lf) = self.lib_fns.get(&full).cloned() {
                    return self.call_fn(&lf, args, env);
                }
                let mut eval_args = Vec::new();
                for a in args {
                    eval_args.push(self.eval_expr(a, env)?);
                }
                let rv = env.get_mut(target).ok_or_else(|| format!("Undefined '{}'", target))?;
                match &mut rv.value {
                    Value::List(l) => match method.as_str() {
                        "push" => {
                            l.push(eval_args.into_iter().next().unwrap_or(Value::Float(0.0)));
                            Ok(Value::Void)
                        }
                        "pop" => l.pop(),
                        "extend" => {
                            if let Some(Value::List(other)) = eval_args.into_iter().next() {
                                l.extend(other.data);
                            }
                            Ok(Value::Void)
                        }
                        "len" => Ok(Value::Int(l.data.len() as i64)),
                        "cap" => Ok(Value::Int(l.capacity as i64)),
                        "clear" => {
                            l.data.clear();
                            Ok(Value::Void)
                        }
                        _ => Err(format!("Unknown list method '.{}'", method)),
                    },
                    Value::Mat(m) => match method.as_str() {
                        "rows" => Ok(Value::Int(m.rows as i64)),
                        "cols" => Ok(Value::Int(m.cols as i64)),
                        "len" => Ok(Value::Int((m.rows * m.cols) as i64)),
                        _ => Err(format!("Unknown mat method '.{}'", method)),
                    },
                    Value::Img(g) => match method.as_str() {
                        "width" => Ok(Value::Int(g.width as i64)),
                        "height" => Ok(Value::Int(g.height as i64)),
                        "set" => {
                            if eval_args.len() < 3 { return Err("img.set expects 3 arguments".into()); }
                            let x = eval_args[0].as_i64();
                            let y = eval_args[1].as_i64();
                            let c = match eval_args[2] {
                                Value::Rgba(c) | Value::Vec4(c) | Value::Quat(c) => c,
                                Value::Vec3(v) => [v[0], v[1], v[2], 1.0],
                                _ => [0.0, 0.0, 0.0, 1.0],
                            };
                            g.set(x, y, c);
                            Ok(Value::Void)
                        }
                        "get" => {
                            if eval_args.len() < 2 { return Err("img.get expects 2 arguments".into()); }
                            let x = eval_args[0].as_i64();
                            let y = eval_args[1].as_i64();
                            Ok(Value::Rgba(g.get(x, y)))
                        }
                        "clear_img" => {
                            if eval_args.is_empty() { return Err("img.clear_img expects 1 argument".into()); }
                            let c = match eval_args[0] {
                                Value::Rgba(c) | Value::Vec4(c) => c,
                                Value::Vec3(v) => [v[0], v[1], v[2], 1.0],
                                _ => [0.0, 0.0, 0.0, 1.0],
                            };
                            g.clear_img(c);
                            Ok(Value::Void)
                        }
                        "save_bmp" => {
                            if eval_args.is_empty() { return Err("img.save_bmp expects 1 argument".into()); }
                            let path = eval_args[0].to_string();
                            g.save_bmp(&path)?;
                            self.last_framebuffer = Some((g.width, g.height, g.pixels.clone()));
                            Ok(Value::Int(1))
                        }
                        "save_ppm" => {
                            if eval_args.is_empty() { return Err("img.save_ppm expects 1 argument".into()); }
                            let path = eval_args[0].to_string();
                            g.save_ppm(&path)?;
                            self.last_framebuffer = Some((g.width, g.height, g.pixels.clone()));
                            Ok(Value::Int(1))
                        }
                        _ => Err(format!("Unknown img method '.{}'", method)),
                    },
                    _ => Err(format!("Unknown method '{}.{}'", target, method)),
                }
            }
            Expr::FieldAccess { target, field, .. } => {
                let obj = self.eval_expr(target, env)?;
                let comps: [f64; 4] = match obj {
                    Value::Vec2(v) => [v[0], v[1], 0.0, 0.0],
                    Value::Vec3(v) => [v[0], v[1], v[2], 0.0],
                    Value::Vec4(v) | Value::Quat(v) | Value::Rgba(v) => v,
                    _ => return Err(format!("Unknown field '.{}'", field)),
                };
                match field.as_str() {
                    "x" | "r" => Ok(Value::Float(comps[0])),
                    "y" | "g" => Ok(Value::Float(comps[1])),
                    "z" | "b" => Ok(Value::Float(comps[2])),
                    "w" | "a" => Ok(Value::Float(comps[3])),
                    "xy" | "rg" => Ok(Value::Vec2([comps[0], comps[1]])),
                    "xz" | "rb" => Ok(Value::Vec2([comps[0], comps[2]])),
                    "yz" | "gb" => Ok(Value::Vec2([comps[1], comps[2]])),
                    "yx" => Ok(Value::Vec2([comps[1], comps[0]])),
                    "zy" => Ok(Value::Vec2([comps[2], comps[1]])),
                    "zx" => Ok(Value::Vec2([comps[2], comps[0]])),
                    "xx" => Ok(Value::Vec2([comps[0], comps[0]])),
                    "yy" => Ok(Value::Vec2([comps[1], comps[1]])),
                    "zz" => Ok(Value::Vec2([comps[2], comps[2]])),
                    "xyz" | "rgb" => Ok(Value::Vec3([comps[0], comps[1], comps[2]])),
                    "xzy" => Ok(Value::Vec3([comps[0], comps[2], comps[1]])),
                    "yxz" => Ok(Value::Vec3([comps[1], comps[0], comps[2]])),
                    "zyx" | "bgr" => Ok(Value::Vec3([comps[2], comps[1], comps[0]])),
                    "xyzw" | "rgba" => Ok(Value::Vec4(comps)),
                    "bgra" => Ok(Value::Vec4([comps[2], comps[1], comps[0], comps[3]])),
                    _ => Err(format!("Unknown field '.{}'", field)),
                }
            }
            Expr::Call { name, args, .. } => self.eval_call_expr(name, args, env),
        }
    }

    #[inline(never)]
    fn eval_call_expr(
        &mut self,
        name: &String,
        args: &[Expr],
        env: &mut HashMap<String, RuntimeVar>,
    ) -> Result<Value, String> {
        if let Some(v) = try_eval_builtin_call(self, name, args, env)? {
            return Ok(v);
        }
        if let Some(uf) = self.user_fns.get(name).cloned() {
            return self.call_fn(&uf, args, env);
        }
        let suffix = format!(".{}", name);
        if let Some(lf) = self.lib_fns.iter().find(|(k, _)| k.ends_with(&suffix)).map(|(_, v)| v.clone()) {
            return self.call_fn(&lf, args, env);
        }
        Err(format!("Unknown function \x27{}\x27", name))
    }
}

impl VmBuiltinHost for Vm {
    fn eval_arg(&mut self, expr: &Expr, env: &mut HashMap<String, RuntimeVar>) -> Result<Value, String> {
        self.eval_expr(expr, env)
    }
    fn call_ctx(&self) -> u64 { self.call_ctx }
    fn set_call_ctx(&mut self, val: u64) { self.call_ctx = val; }
    fn push_stdout(&mut self, line: String) { self.stdout_lines.push(line); }
    fn elapsed_ms(&self) -> f64 { self.t0.elapsed().as_secs_f64() * 1000.0 }
    fn stacks(&self) -> &HashMap<String, VmStackReflect> { &self.stacks }
    fn stacks_mut(&mut self) -> &mut HashMap<String, VmStackReflect> { &mut self.stacks }
    fn fn_sigs(&self) -> &HashMap<String, String> { &self.fn_sigs }
}

pub fn run_program(program: &Program, report: &CompileReport) -> RunResult {
    Vm::new(program, report).exec_program()
}

#[cfg(test)]
mod regression_tests {
    use super::*;
    use crate::parser::parse_source;
    use crate::verifier::verify_program;

    fn eval_src(src: &str) -> RunResult {
        let prog = parse_source(src).expect("parse");
        let rep = verify_program(&prog, None);
        assert!(rep.ok, "verify={:?}", rep.diagnostics);
        run_program(&prog, &rep)
    }

    #[test]
    fn vm_arithmetic_utf8_str_find_and_mat4_bounds_guards() {
        // Modulo by zero returns Err instead of panicking.
        let r_mod0 = eval_src("@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void { i_x = 10 % 0; print(i_x); }");
        assert!(!r_mod0.ok);

        // i64::MIN % -1 returns 0 cleanly instead of panicking.
        let r_min = eval_src("@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void { i_m = (-9223372036854775807) - 1; print(i_m % (-1)); }");
        assert!(r_min.ok && r_min.stdout.trim() == "0", "res={:?}", r_min);

        // Unary minus on i64::MIN returns Err cleanly instead of panicking.
        let r_neg = eval_src("@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void { i_m = (-9223372036854775807) - 1; print(-i_m); }");
        assert!(!r_neg.ok);

        // str_find starting mid-UTF-8 codepoint must not panic.
        let r_utf8 = eval_src("@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void { print(str_find(\"éok\", \"ok\", 1)); }");
        assert!(r_utf8.ok && r_utf8.stdout.trim() == "2", "res={:?}", r_utf8);

        // mat4_mul on undersized matrix returns Err cleanly.
        let mut m2 = StackMat::new(2, 2, 1.0);
        m2.data[0] = 2.0;
        let prog = parse_source("@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void {}").expect("parse");
        let rep = verify_program(&prog, None);
        let mut vm = Vm::new(&prog, &rep);
        let mut env = HashMap::new();
        vm.alloc(&mut env, "a", Value::Mat(Box::new(m2.clone())), "mat", None, false);
        vm.alloc(&mut env, "b", Value::Mat(Box::new(m2)), "mat", None, false);
        let args = vec![Expr::VarRef { name: "a".into(), line: 1 }, Expr::VarRef { name: "b".into(), line: 1 }];
        assert!(try_eval_builtin_call(&mut vm, "mat4_mul", &args, &mut env).is_err());
    }

    #[test]
    fn vm_oob_index_assign_and_deep_recursion_return_err() {
        let r_oob = eval_src("@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void { l_a = [1, 2]; l_a[5] = 9; }");
        assert!(!r_oob.ok, "OOB IndexAssign must return Err");

        let rec_prog = parse_source("@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn boom(i_n: i64) -> i64 { return boom(i_n + 1); }\nfn main() -> void { print(boom(0)); }").expect("parse boom");
        let rec_rep = verify_program(&rec_prog, None);
        let r_rec = run_program(&rec_prog, &rec_rep);
        assert!(!r_rec.ok, "deep recursion must return Err");
    }
}
