//! Core parser types, token cursor helpers, and top-level directive/parameter parsers
//! extracted from `src/parser.rs` for acyclic monolith headroom (`fan_out = 2`, `cycles = 0`).

use std::fmt;
use std::path::Path;

use crate::ast::*;
use crate::tokens::{infer_preset_type, parse_size_literal, Token, TokenKind};

#[derive(Debug, Clone)]
pub struct ParseError {
    pub message: String,
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.line, self.col, self.message)
    }
}

pub(crate) fn is_type_name(s: &str) -> bool {
    matches!(
        s,
        "void"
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
            | "thread"
    )
}

pub(crate) fn is_io_mode(s: &str) -> bool {
    matches!(s, "in" | "out" | "inout" | "move" | "reduce")
}

pub struct Parser {
    pub(crate) tokens: Vec<Token>,
    pub(crate) pos: usize,
    pub(crate) depth: usize,
}

impl Parser {
    pub fn new(mut tokens: Vec<Token>) -> Self {
        if tokens.is_empty() {
            tokens.push(Token { kind: TokenKind::Eof, value: String::new(), line: 1, col: 1 });
        }
        Self { tokens, pos: 0, depth: 0 }
    }

    pub(crate) fn cur(&self, offset: usize) -> &Token {
        let idx = self.pos + offset;
        if idx >= self.tokens.len() {
            &self.tokens[self.tokens.len() - 1]
        } else {
            &self.tokens[idx]
        }
    }

    pub(crate) fn advance(&mut self) -> Token {
        let tok = self.cur(0).clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    pub(crate) fn check(&self, kind: TokenKind, val: Option<&str>, offset: usize) -> bool {
        let tok = self.cur(offset);
        if tok.kind != kind {
            return false;
        }
        if let Some(v) = val {
            if tok.value != v {
                return false;
            }
        }
        true
    }

    pub(crate) fn match_tok(&mut self, kind: TokenKind, val: Option<&str>) -> Option<Token> {
        if self.check(kind, val, 0) {
            Some(self.advance())
        } else {
            None
        }
    }

    pub(crate) fn expect(
        &mut self,
        kind: TokenKind,
        val: Option<&str>,
        msg: Option<&str>,
    ) -> Result<Token, ParseError> {
        let tok = self.cur(0).clone();
        if tok.kind == kind && val.map_or(true, |v| tok.value == v) {
            return Ok(self.advance());
        }
        let message = match msg {
            Some(m) => m.to_string(),
            None => match val {
                Some(v) => format!("Expected {:?}, got {:?} ({:?})", v, tok.kind, tok.value),
                None => format!("Expected {:?}, got {:?} ({:?})", kind, tok.kind, tok.value),
            },
        };
        Err(ParseError {
            message,
            line: tok.line,
            col: tok.col,
        })
    }

    pub(crate) fn consume_optional_semi(&mut self) {
        self.match_tok(TokenKind::Semi, None);
    }

    pub(crate) fn parse_named_stack_decl(&mut self) -> Result<StackDecl, ParseError> {
        let dtok = self.expect(TokenKind::Directive, Some("@stack"), None)?;
        let name_tok = self.expect(TokenKind::Ident, None, None)?;
        self.expect(TokenKind::LParen, None, None)?;
        let mem_bytes = self.parse_size_or_int()?;
        let mut cache_bytes = None;
        let mut gc_mode = "off".to_string();
        let mut bit_pack = false;
        while self.match_tok(TokenKind::Comma, None).is_some() {
            let key = self.cur(0).value.clone();
            if self.cur(1).kind == TokenKind::Colon {
                self.advance();
                self.expect(TokenKind::Colon, None, None)?;
                match key.as_str() {
                    "cache" => {
                        cache_bytes = Some(self.parse_size_or_int()?);
                    }
                    "gc" => {
                        let val_tok = self.advance();
                        gc_mode = match val_tok.value.as_str() {
                            "reflect" => "reflect".to_string(),
                            "auto" | "true" | "on" => "auto".to_string(),
                            _ => "off".to_string(),
                        };
                    }
                    "reflect" => {
                        let val_tok = self.advance();
                        if matches!(val_tok.value.as_str(), "true" | "on" | "1") {
                            gc_mode = "reflect".to_string();
                        }
                    }
                    "pack" => {
                        let val_tok = self.advance();
                        bit_pack = matches!(val_tok.value.as_str(), "bit" | "true" | "on" | "1");
                    }
                    _ => {
                        let _ = self.advance();
                    }
                }
            } else if cache_bytes.is_none() {
                cache_bytes = Some(self.parse_size_or_int()?);
            } else {
                break;
            }
        }
        self.expect(TokenKind::RParen, None, None)?;
        self.consume_optional_semi();
        Ok(StackDecl {
            name: name_tok.value,
            mem_bytes,
            cache_bytes,
            gc_mode,
            bit_pack,
            line: dtok.line,
        })
    }

    pub(crate) fn parse_top_stack_directive(&mut self, prog: &mut Program) -> Result<(), ParseError> {
        let dtok = self.advance();
        self.expect(TokenKind::LParen, None, None)?;
        let sz = self.parse_size_or_int()?;
        if dtok.value == "@call" {
            while self.match_tok(TokenKind::Comma, None).is_some() {
                let key = self.advance().value;
                self.expect(TokenKind::Colon, None, None)?;
                match key.as_str() {
                    "mode" => {
                        let val = self.advance().value;
                        if matches!(val.as_str(), "standard" | "compact" | "bitframe" | "proc") {
                            if matches!(val.as_str(), "bitframe" | "proc") {
                                prog.call_cfg.tail_opt = true;
                            } else if val == "standard" {
                                prog.call_cfg.tail_opt = false;
                                prog.call_cfg.inline_max = 0;
                            }
                            prog.call_cfg.mode = val;
                        }
                    }
                    "stride" => {
                        let s = self.parse_int_val()?;
                        prog.call_cfg.stride = s.clamp(1, 16);
                    }
                    "inline" => {
                        if self.check(TokenKind::Int, None, 0) {
                            prog.call_cfg.inline_max = self.parse_int_val()?.min(32);
                        } else {
                            let val = self.advance().value;
                            prog.call_cfg.inline_max = match val.as_str() {
                                "off" | "false" | "0" => 0,
                                _ => 4,
                            };
                        }
                    }
                    "tail" => {
                        let val = self.advance().value;
                        prog.call_cfg.tail_opt = matches!(val.as_str(), "auto" | "true" | "on" | "1");
                    }
                    "pack" => {
                        let val = self.advance().value;
                        prog.call_cfg.bit_pack = matches!(val.as_str(), "bit" | "true" | "on" | "1");
                    }
                    _ => {
                        let _ = self.advance();
                    }
                }
            }
        }
        self.expect(TokenKind::RParen, None, None)?;
        self.consume_optional_semi();
        match dtok.value.as_str() {
            "@mem" => {
                prog.mem_cap = sz;
                prog.mem_set = true;
            }
            "@cache" => {
                prog.cache_cap = sz;
                prog.cache_set = true;
            }
            "@call" => {
                prog.call_cap = sz;
                prog.call_set = true;
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn parse_app_directive(&mut self, prog: &mut Program) -> Result<(), ParseError> {
        let dtok = self.advance();
        prog.app_meta.is_set = true;
        prog.app_meta.line = dtok.line;
        self.expect(TokenKind::LParen, None, None)?;
        while !self.check(TokenKind::RParen, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            let key = self.advance().value;
            self.expect(TokenKind::Colon, None, None)?;
            let val = self.advance().value;
            match key.as_str() {
                "name" => prog.app_meta.name = val,
                "version" => prog.app_meta.version = val,
                "kind" => prog.app_meta.kind = val,
                "icon" => prog.app_meta.icon = val,
                "ai_actions" | "ai" => prog.app_meta.ai_actions = val,
                _ => {}
            }
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::RParen, None, None)?;
        self.consume_optional_semi();
        Ok(())
    }

    pub(crate) fn parse_sandbox_directive(&mut self, prog: &mut Program) -> Result<(), ParseError> {
        let dtok = self.advance();
        prog.sandbox.is_set = true;
        prog.sandbox.line = dtok.line;
        self.expect(TokenKind::LParen, None, None)?;
        while !self.check(TokenKind::RParen, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            let key = self.advance().value;
            if self.match_tok(TokenKind::Colon, None).is_some() {
                let val_tok = self.advance();
                match key.as_str() {
                    "offline" => prog.sandbox.offline = matches!(val_tok.value.as_str(), "true" | "on" | "1"),
                    "strict_files" | "strict" => prog.sandbox.strict_files = matches!(val_tok.value.as_str(), "true" | "on" | "1"),
                    "max_file_mb" => {
                        if let Ok(mb) = val_tok.value.parse::<usize>() {
                            prog.sandbox.max_file_mb = mb.clamp(1, 512);
                        }
                    }
                    _ => {}
                }
            } else {
                match key.as_str() {
                    "offline" => prog.sandbox.offline = true,
                    "strict_files" | "strict" => prog.sandbox.strict_files = true,
                    _ => {}
                }
            }
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::RParen, None, None)?;
        self.consume_optional_semi();
        Ok(())
    }

    pub(crate) fn parse_size_or_int(&mut self) -> Result<usize, ParseError> {
        let tok = self.cur(0).clone();
        if matches!(tok.kind, TokenKind::Size | TokenKind::Int) {
            self.advance();
            parse_size_literal(&tok.value).map_err(|m| ParseError {
                message: m,
                line: tok.line,
                col: tok.col,
            })
        } else {
            Err(ParseError {
                message: format!("Expected byte size or integer, got {:?}", tok.value),
                line: tok.line,
                col: tok.col,
            })
        }
    }

    pub(crate) fn parse_int_val(&mut self) -> Result<usize, ParseError> {
        let tok = self.expect(TokenKind::Int, None, None)?;
        if let Some(hex) = tok.value.strip_prefix("0x").or_else(|| tok.value.strip_prefix("0X")) {
            usize::from_str_radix(hex, 16).map_err(|_| ParseError {
                message: format!("Invalid hex integer {:?}", tok.value),
                line: tok.line,
                col: tok.col,
            })
        } else {
            tok.value.parse::<usize>().map_err(|_| ParseError {
                message: format!("Invalid integer {:?}", tok.value),
                line: tok.line,
                col: tok.col,
            })
        }
    }

    pub(crate) fn parse_include(&mut self) -> Result<IncludeDecl, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("include"), None)?;
        let path_tok = self.expect(TokenKind::Str, None, None)?;
        let mut alias = Path::new(&path_tok.value)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("mod")
            .to_string();
        if self.match_tok(TokenKind::Kw, Some("as")).is_some() {
            alias = self.expect(TokenKind::Ident, None, None)?.value;
        }
        self.expect(TokenKind::Semi, None, None)?;
        Ok(IncludeDecl {
            path: path_tok.value,
            alias,
            line: kw.line,
        })
    }

    pub(crate) fn parse_components_manifest(
        &mut self,
        placement: &str,
    ) -> Result<ComponentsManifest, ParseError> {
        let dtok = self.expect(TokenKind::Directive, Some("@components"), None)?;
        self.expect(TokenKind::LBrace, None, None)?;
        let mut rules = Vec::new();
        while !self.check(TokenKind::RBrace, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            let alias_tok = self.expect(TokenKind::Ident, None, None)?;
            self.expect(TokenKind::Colon, None, None)?;
            let mut picks = Vec::new();
            let mut drops = Vec::new();
            while !self.check(TokenKind::Semi, None, 0) && !self.check(TokenKind::RBrace, None, 0) {
                if self.match_tok(TokenKind::Plus, None).is_some() {
                    picks.extend(self.parse_ident_bracket_list()?);
                } else if self.match_tok(TokenKind::Minus, None).is_some() {
                    drops.extend(self.parse_ident_bracket_list()?);
                } else if self.match_tok(TokenKind::Comma, None).is_some() {
                    continue;
                } else {
                    let t = self.cur(0);
                    return Err(ParseError {
                        message: format!("Expected +[...] or -[...] in @components rule, got {:?}", t.value),
                        line: t.line,
                        col: t.col,
                    });
                }
            }
            self.consume_optional_semi();
            rules.push(ComponentRule {
                alias: alias_tok.value,
                picks,
                drops,
                line: alias_tok.line,
            });
        }
        self.expect(TokenKind::RBrace, None, None)?;
        self.consume_optional_semi();
        Ok(ComponentsManifest {
            rules,
            placement: placement.into(),
            line: dtok.line,
        })
    }

    pub(crate) fn parse_ident_bracket_list(&mut self) -> Result<Vec<String>, ParseError> {
        self.expect(TokenKind::LBracket, None, None)?;
        let mut items = Vec::new();
        while !self.check(TokenKind::RBracket, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            items.push(self.expect(TokenKind::Ident, None, None)?.value);
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::RBracket, None, None)?;
        Ok(items)
    }

    pub(crate) fn parse_budget_args(&mut self, line: usize) -> Result<BudgetSpec, ParseError> {
        self.expect(TokenKind::LParen, None, None)?;
        let mut spec = BudgetSpec {
            mem_bytes: None,
            cache_bytes: None,
            call_bytes: None,
            line,
        };
        while !self.check(TokenKind::RParen, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            let key_tok = self.expect(TokenKind::Ident, None, None)?;
            self.expect(TokenKind::Colon, None, None)?;
            let val = self.parse_size_or_int()?;
            match key_tok.value.as_str() {
                "mem" => spec.mem_bytes = Some(val),
                "cache" => spec.cache_bytes = Some(val),
                "call" => spec.call_bytes = Some(val),
                _ => {
                    return Err(ParseError {
                        message: format!("Unknown @budget key {:?}", key_tok.value),
                        line: key_tok.line,
                        col: key_tok.col,
                    });
                }
            }
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::RParen, None, None)?;
        Ok(spec)
    }

    pub(crate) fn parse_io_param(&mut self) -> Result<IOParam, ParseError> {
        let tok = self.cur(0).clone();
        let mut mode = "val".to_string();
        let mut reduce_op = None;
        if tok.kind == TokenKind::Kw && is_io_mode(&tok.value) {
            mode = self.advance().value;
            if mode == "reduce" {
                self.expect(TokenKind::LParen, None, None)?;
                let op_tok = self.cur(0).clone();
                if op_tok.kind == TokenKind::Plus {
                    reduce_op = Some("+".into());
                    self.advance();
                } else if op_tok.kind == TokenKind::Star {
                    reduce_op = Some("*".into());
                    self.advance();
                } else if op_tok.kind == TokenKind::Ident && matches!(op_tok.value.as_str(), "min" | "max") {
                    reduce_op = Some(op_tok.value);
                    self.advance();
                } else {
                    return Err(ParseError {
                        message: "reduce() expects +, *, min, or max".into(),
                        line: op_tok.line,
                        col: op_tok.col,
                    });
                }
                self.expect(TokenKind::RParen, None, None)?;
            }
        }

        let name_tok = self.expect(TokenKind::Ident, None, None)?;
        let mut cap = None;
        let mut cap2 = None;
        if self.match_tok(TokenKind::LBracket, None).is_some() {
            cap = Some(self.parse_int_val()?);
            if self.match_tok(TokenKind::Comma, None).is_some() {
                cap2 = Some(self.parse_int_val()?);
            }
            self.expect(TokenKind::RBracket, None, None)?;
        }

        let mut explicit_type = None;
        if self.match_tok(TokenKind::Colon, None).is_some() {
            let ttok = self.cur(0).clone();
            if matches!(ttok.kind, TokenKind::Kw | TokenKind::Ident) && is_type_name(&ttok.value) {
                self.advance();
                explicit_type = Some(ttok.value);
            } else {
                return Err(ParseError {
                    message: format!("Expected type name, got {:?}", ttok.value),
                    line: ttok.line,
                    col: ttok.col,
                });
            }
            if self.match_tok(TokenKind::LBracket, None).is_some() {
                cap = Some(self.parse_int_val()?);
                if self.match_tok(TokenKind::Comma, None).is_some() {
                    cap2 = Some(self.parse_int_val()?);
                }
                self.expect(TokenKind::RBracket, None, None)?;
            }
        }

        let inferred = explicit_type.or_else(|| infer_preset_type(&name_tok.value).map(|s| s.to_string()));
        Ok(IOParam {
            mode,
            name: name_tok.value,
            type_name: inferred,
            capacity: cap,
            cap2,
            reduce_op,
            line: name_tok.line,
        })
    }
}
