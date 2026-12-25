//! Pure-leaf diagnostic and JSON-escaping types (`DiagFormat`, `Diagnostic`) shared
//! across `components`, `parser`, `verifier`, `telemetry`, and binaries without cycles.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagFormat {
    Jsonl,
    Line,
    Human,
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub lvl: String, // "err" | "warn"
    pub code: String,
    pub ln: usize,
    pub sym: String,
    pub msg: String,
    pub need: Option<usize>,
    pub cap: Option<usize>,
    pub fix: Option<String>,
}

pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

impl Diagnostic {
    pub fn to_json_line(&self) -> String {
        let mut s = format!(
            "{{\"lvl\":\"{}\",\"code\":\"{}\",\"ln\":{},\"sym\":\"{}\"",
            escape_json(&self.lvl),
            escape_json(&self.code),
            self.ln,
            escape_json(&self.sym)
        );
        if let Some(n) = self.need {
            s.push_str(&format!(",\"need\":{}", n));
        }
        if let Some(c) = self.cap {
            s.push_str(&format!(",\"cap\":{}", c));
        }
        if let Some(ref fix) = self.fix {
            s.push_str(&format!(",\"fix\":\"{}\"", escape_json(fix)));
        } else {
            s.push_str(&format!(",\"msg\":\"{}\"", escape_json(&self.msg)));
        }
        s.push('}');
        s
    }
}
