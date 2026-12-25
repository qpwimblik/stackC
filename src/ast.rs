//! AST node definitions for stackC programs and .sclib libraries.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct StackDecl {
    pub name: String,
    pub mem_bytes: usize,
    pub cache_bytes: Option<usize>,
    pub gc_mode: String,
    pub bit_pack: bool,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct CallConfig {
    pub mode: String,      // "standard" | "compact" | "bitframe" | "proc"
    pub stride: usize,     // 1..=16
    pub inline_max: usize, // 0 = off, >0 = max stmts to auto-inline
    pub tail_opt: bool,
    pub bit_pack: bool,
}

impl Default for CallConfig {
    fn default() -> Self {
        Self {
            mode: "compact".into(),
            stride: 4,
            inline_max: 4,
            tail_opt: false,
            bit_pack: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BudgetSpec {
    pub mem_bytes: Option<usize>,
    pub cache_bytes: Option<usize>,
    pub call_bytes: Option<usize>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct IncludeDecl {
    pub path: String,
    pub alias: String,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct ComponentRule {
    pub alias: String,
    pub picks: Vec<String>,
    pub drops: Vec<String>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct ComponentsManifest {
    pub rules: Vec<ComponentRule>,
    pub placement: String, // "top" | "bottom"
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct IOParam {
    pub mode: String, // "in", "out", "inout", "move", "reduce", "val"
    pub name: String,
    pub type_name: Option<String>,
    pub capacity: Option<usize>,
    pub cap2: Option<usize>,
    pub reduce_op: Option<String>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<IOParam>,
    pub return_type: String,
    pub body: Vec<Stmt>,
    pub budget: Option<BudgetSpec>,
    pub max_depth: Option<usize>,
    pub gpu_workgroup: Option<(usize, usize)>,
    pub shared_budget: Option<usize>,
    pub target_hint: Option<String>,
    pub is_functio: bool,
    pub is_exported: bool,
    pub component_name: Option<String>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct LibraryModule {
    pub module_name: String,
    pub components: HashMap<String, Vec<FnDecl>>,
    pub component_order: Vec<String>,
    pub private_fns: HashMap<String, FnDecl>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct AppMeta {
    pub name: String,
    pub version: String,
    pub kind: String,
    pub icon: String,
    pub ai_actions: String,
    pub is_set: bool,
    pub line: usize,
}

impl Default for AppMeta {
    fn default() -> Self {
        Self {
            name: String::new(),
            version: "1.0".into(),
            kind: "app".into(),
            icon: "proc:default".into(),
            ai_actions: String::new(),
            is_set: false,
            line: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SandboxConfig {
    pub offline: bool,
    pub strict_files: bool,
    pub max_file_mb: usize,
    pub is_set: bool,
    pub line: usize,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            offline: false,
            strict_files: false,
            max_file_mb: 64,
            is_set: false,
            line: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Program {
    pub mem_cap: usize,
    pub cache_cap: usize,
    pub call_cap: usize,
    pub mem_set: bool,
    pub cache_set: bool,
    pub call_set: bool,
    pub app_meta: AppMeta,
    pub sandbox: SandboxConfig,
    pub call_cfg: CallConfig,
    pub stacks: Vec<StackDecl>,
    pub source_files: Vec<String>,
    pub includes: Vec<IncludeDecl>,
    pub manifests: Vec<ComponentsManifest>,
    pub functions: Vec<FnDecl>,
    pub top_stmts: Vec<Stmt>,
}

impl Default for Program {
    fn default() -> Self {
        Self {
            mem_cap: 64 * 1024,
            cache_cap: 8 * 1024,
            call_cap: 4 * 1024,
            mem_set: false,
            cache_set: false,
            call_set: false,
            app_meta: AppMeta::default(),
            sandbox: SandboxConfig::default(),
            call_cfg: CallConfig::default(),
            stacks: Vec::new(),
            source_files: Vec::new(),
            includes: Vec::new(),
            manifests: Vec::new(),
            functions: Vec::new(),
            top_stmts: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ClearTarget {
    Var {
        name: String,
        line: usize,
    },
    Wildcard {
        pattern: String,
        line: usize,
    },
    Range {
        prefix: String,
        start: usize,
        end: usize,
        line: usize,
    },
    ListSlice {
        name: String,
        start: Expr,
        end: Expr,
        line: usize,
    },
    ListMethod {
        name: String,
        method: String,
        arg: Expr,
        line: usize,
    },
    Stack {
        name: String,
        line: usize,
    },
}

#[derive(Debug, Clone)]
pub struct ParCallArg {
    pub mode: String,
    pub expr: Expr,
    pub reduce_op: Option<String>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct ParTaskCall {
    pub callee: String,
    pub args: Vec<ParCallArg>,
    pub is_functio_kw: bool,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct SwitchCase {
    pub patterns: Vec<(i64, Option<i64>)>,
    pub body: Vec<Stmt>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    VarAssign {
        name: String,
        value: Expr,
        op: String,
        capacity: Option<usize>,
        cap2: Option<usize>,
        in_cache: bool,
        in_shared: bool,
        stack_name: Option<String>,
        is_let: bool,
        explicit_type: Option<String>,
        line: usize,
    },
    IndexAssign {
        target: String,
        index: Expr,
        index2: Option<Expr>,
        value: Expr,
        op: String,
        line: usize,
    },
    Clear {
        targets: Vec<ClearTarget>,
        line: usize,
    },
    Cache {
        op: String, // "pin", "prefetch", "flush", "evict"
        target: Expr,
        slot: Option<usize>,
        dst: Option<Expr>,
        line: usize,
    },
    Region {
        body: Vec<Stmt>,
        cache_budget: Option<usize>,
        stack_name: Option<String>,
        wipe: bool,
        target_var: Option<String>,
        is_let: bool,
        line: usize,
    },
    ParBlock {
        tasks: Vec<ParTaskCall>,
        line: usize,
    },
    ParOver {
        source: String,
        chunk_size: Expr,
        slice_var: String,
        out_var: Option<String>,
        body: Vec<Stmt>,
        line: usize,
    },
    Spawn {
        handle_var: String,
        call: ParTaskCall,
        line: usize,
    },
    Join {
        handles: Vec<String>,
        line: usize,
    },
    Dispatch {
        kernel: String,
        width: Expr,
        height: Expr,
        args: Vec<ParCallArg>,
        line: usize,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
        line: usize,
    },
    Switch {
        expr: Expr,
        mode: String, // "val" | "call" | "bit"
        width: Option<usize>,
        cases: Vec<SwitchCase>,
        default_body: Vec<Stmt>,
        line: usize,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        step: Option<Expr>,
        body: Vec<Stmt>,
        line: usize,
    },
    While {
        cond: Expr,
        bound: Option<usize>,
        body: Vec<Stmt>,
        line: usize,
    },
    Return {
        value: Option<Expr>,
        line: usize,
    },
    Yield {
        value: Expr,
        line: usize,
    },
    Break {
        line: usize,
    },
    Continue {
        line: usize,
    },
    ExprStmt {
        expr: Expr,
        line: usize,
    },
}

#[derive(Debug, Clone)]
pub enum Expr {
    Int {
        val: i64,
        line: usize,
    },
    Float {
        val: f64,
        line: usize,
    },
    Bool {
        val: bool,
        line: usize,
    },
    Str {
        val: String,
        line: usize,
    },
    VarRef {
        name: String,
        line: usize,
    },
    BinOp {
        op: String,
        left: Box<Expr>,
        right: Box<Expr>,
        line: usize,
    },
    UnaryOp {
        op: String,
        operand: Box<Expr>,
        line: usize,
    },
    Pipe {
        target: Box<Expr>,
        line: usize,
    },
    ListLit {
        elements: Vec<Expr>,
        line: usize,
    },
    VecLit {
        elements: Vec<Expr>,
        line: usize,
    },
    MatLit {
        rows: Box<Expr>,
        cols: Box<Expr>,
        fill: Option<Box<Expr>>,
        line: usize,
    },
    Index {
        target: Box<Expr>,
        index: Box<Expr>,
        index2: Option<Box<Expr>>,
        line: usize,
    },
    Slice {
        target: Box<Expr>,
        start: Box<Expr>,
        end: Box<Expr>,
        line: usize,
    },
    Call {
        name: String,
        args: Vec<Expr>,
        line: usize,
    },
    MethodCall {
        target: String,
        method: String,
        args: Vec<Expr>,
        line: usize,
    },
    FieldAccess {
        target: Box<Expr>,
        field: String,
        line: usize,
    },
    RegionExpr {
        body: Vec<Stmt>,
        cache_budget: Option<usize>,
        wipe: bool,
        line: usize,
    },
}

impl Expr {
    pub fn line(&self) -> usize {
        match self {
            Expr::Int { line, .. }
            | Expr::Float { line, .. }
            | Expr::Bool { line, .. }
            | Expr::Str { line, .. }
            | Expr::VarRef { line, .. }
            | Expr::BinOp { line, .. }
            | Expr::UnaryOp { line, .. }
            | Expr::Pipe { line, .. }
            | Expr::ListLit { line, .. }
            | Expr::VecLit { line, .. }
            | Expr::MatLit { line, .. }
            | Expr::Index { line, .. }
            | Expr::Slice { line, .. }
            | Expr::Call { line, .. }
            | Expr::MethodCall { line, .. }
            | Expr::FieldAccess { line, .. }
            | Expr::RegionExpr { line, .. } => *line,
        }
    }
}
