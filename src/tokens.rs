//! Token definitions, preset variable label rules, and size parsing for stackC.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Kw,
    Ident,
    Directive,
    Int,
    Float,
    Size,
    Str,
    DotDot,
    Arrow,
    FatArrow,
    PipeGt,
    Question,
    EqEq,
    Neq,
    Le,
    Ge,
    And,
    Or,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Semi,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Eq,
    Lt,
    Gt,
    Bang,
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub value: String,
    pub line: usize,
    pub col: usize,
}

impl Token {
    pub fn end_col(&self) -> usize {
        self.col + self.value.chars().count()
    }
}

pub const PRESET_TYPES: &[(&str, &str, usize)] = &[
    ("i_", "i64", 8),
    ("u_", "u64", 8),
    ("f_", "f64", 8),
    ("b_", "bool", 8),
    ("s_", "str", 64),
    ("l_", "list", 16 + 64 * 8),
    ("p_", "vec2", 16),
    ("w_", "vec3", 32),
    ("v_", "vec4", 32),
    ("q_", "quat", 32),
    ("c_", "rgba", 32),
    ("m_", "mat", 16 + 64 * 8),
    ("g_", "img", 16 + 64 * 64 * 4),
];

pub fn is_keyword(word: &str) -> bool {
    matches!(
        word,
        "include"
            | "as"
            | "module"
            | "export"
            | "component"
            | "fn"
            | "functio"
            | "let"
            | "clear"
            | "pin"
            | "prefetch"
            | "flush"
            | "evict"
            | "unpin"
            | "pipe"
            | "region"
            | "yield"
            | "par"
            | "over"
            | "chunk"
            | "spawn"
            | "join"
            | "dispatch"
            | "in"
            | "out"
            | "inout"
            | "move"
            | "reduce"
            | "if"
            | "else"
            | "switch"
            | "case"
            | "default"
            | "for"
            | "step"
            | "while"
            | "return"
            | "break"
            | "continue"
            | "true"
            | "false"
            | "void"
            | "i64"
            | "u64"
            | "f64"
            | "bool"
            | "str"
            | "list"
            | "vec2"
            | "vec3"
            | "vec4"
            | "quat"
            | "rgba"
            | "mat"
            | "img"
    )
}

pub fn infer_preset_type(name: &str) -> Option<&'static str> {
    for &(prefix, ptype, _) in PRESET_TYPES {
        if name.starts_with(prefix) && name.len() > prefix.len() {
            return Some(ptype);
        }
    }
    None
}

pub fn is_tmp_var(name: &str) -> bool {
    name.contains("_tmp") || name.starts_with("tmp_")
}

pub fn align_up(n: usize, alignment: usize) -> usize {
    if alignment <= 1 {
        return n;
    }
    (n.saturating_add(alignment - 1) / alignment).saturating_mul(alignment)
}

pub fn default_type_size(ptype: &str, cap: Option<usize>, cap2: Option<usize>) -> usize {
    match ptype {
        "list" => {
            let c = cap.unwrap_or(64);
            16usize.saturating_add(c.saturating_mul(8))
        }
        "mat" => {
            let r = cap.unwrap_or(8);
            let cols = cap2.unwrap_or(r);
            16usize.saturating_add(r.saturating_mul(cols).saturating_mul(8))
        }
        "str" => align_up(cap.unwrap_or(64).max(8), 8),
        "vec2" => 16,
        "vec3" | "vec4" | "quat" | "rgba" => 32,
        "img" => {
            let w = cap.unwrap_or(64);
            let h = cap2.unwrap_or(64);
            16usize.saturating_add(w.saturating_mul(h).saturating_mul(4))
        }
        "i64" | "u64" | "f64" | "bool" => 8,
        "thread" => 16,
        _ => 8,
    }
}

pub fn parse_size_literal(text: &str) -> Result<usize, String> {
    let s = text.trim().to_ascii_uppercase();
    let multipliers: &[(&str, f64)] = &[
        ("GIB", (1024_usize * 1024 * 1024) as f64),
        ("GB", (1024_usize * 1024 * 1024) as f64),
        ("MIB", (1024_usize * 1024) as f64),
        ("MB", (1024_usize * 1024) as f64),
        ("KIB", 1024.0),
        ("KB", 1024.0),
        ("B", 1.0),
    ];
    for &(suffix, mult) in multipliers {
        if let Some(num_part) = s.strip_suffix(suffix) {
            let val: f64 = num_part
                .trim()
                .parse()
                .map_err(|_| format!("Invalid size literal '{text}'"))?;
            return Ok((val * mult) as usize);
        }
    }
    if let Some(hex) = s.strip_prefix("0X") {
        usize::from_str_radix(hex, 16).map_err(|_| format!("Invalid hex size '{text}'"))
    } else {
        s.parse::<usize>()
            .map_err(|_| format!("Invalid integer size '{text}'"))
    }
}
