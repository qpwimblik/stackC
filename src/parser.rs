//! Recursive-descent LL(2) parser for stackC programs and .sclib libraries.

use std::collections::HashMap;

use crate::ast::*;
use crate::lexer::tokenize;
use crate::parser_core::{is_io_mode, is_type_name};
pub use crate::parser_core::{ParseError, Parser};
use crate::tokens::TokenKind;

impl Parser {
    pub fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut prog = Program::default();
        let mut seen_code = false;

        while !self.check(TokenKind::Eof, None, 0) {
            let tok = self.cur(0).clone();
            if tok.kind == TokenKind::Directive && matches!(tok.value.as_str(), "@mem" | "@cache" | "@call") {
                self.parse_top_stack_directive(&mut prog)?;
                continue;
            }
            if tok.kind == TokenKind::Directive && tok.value == "@stack" {
                prog.stacks.push(self.parse_named_stack_decl()?);
                continue;
            }
            if tok.kind == TokenKind::Directive && tok.value == "@app" {
                self.parse_app_directive(&mut prog)?;
                continue;
            }
            if tok.kind == TokenKind::Directive && tok.value == "@sandbox" {
                self.parse_sandbox_directive(&mut prog)?;
                continue;
            }
            if tok.kind == TokenKind::Kw && tok.value == "include" {
                prog.includes.push(self.parse_include()?);
                continue;
            }
            if tok.kind == TokenKind::Directive && tok.value == "@components" {
                let placement = if seen_code { "bottom" } else { "top" };
                prog.manifests.push(self.parse_components_manifest(placement)?);
                continue;
            }
            if tok.kind == TokenKind::Kw && tok.value == "export" {
                seen_code = true;
                self.advance();
                let mut f = if self.cur(0).kind == TokenKind::Directive {
                    self.parse_attributed_fn()?
                } else {
                    self.parse_fn_decl(None, None, None, None, None)?
                };
                f.is_exported = true;
                prog.functions.push(f);
                continue;
            }
            if tok.kind == TokenKind::Directive
                && matches!(
                    tok.value.as_str(),
                    "@budget" | "@max_depth" | "@gpu" | "@shared" | "@target"
                )
            {
                seen_code = true;
                prog.functions.push(self.parse_attributed_fn()?);
                continue;
            }
            if tok.kind == TokenKind::Kw && matches!(tok.value.as_str(), "fn" | "functio") {
                seen_code = true;
                prog.functions.push(self.parse_fn_decl(None, None, None, None, None)?);
                continue;
            }
            seen_code = true;
            self.parse_stmt_into(&mut prog.top_stmts)?;
        }

        Ok(prog)
    }

    pub fn parse_library(&mut self) -> Result<LibraryModule, ParseError> {
        self.expect(TokenKind::Kw, Some("module"), Some("Library .sclib must start with 'module \"...\";'"))?;
        let mod_tok = self.expect(TokenKind::Str, None, None)?;
        self.consume_optional_semi();

        let mut lib = LibraryModule {
            module_name: mod_tok.value,
            components: HashMap::new(),
            component_order: Vec::new(),
            private_fns: HashMap::new(),
            line: mod_tok.line,
        };

        while !self.check(TokenKind::Eof, None, 0) {
            if self.check(TokenKind::Kw, Some("export"), 0) {
                self.advance();
                if self.check(TokenKind::Kw, Some("component"), 0) {
                    self.advance();
                    let comp_tok = self.expect(TokenKind::Ident, None, None)?;
                    self.expect(TokenKind::LBrace, None, None)?;
                    let mut fns = Vec::new();
                    while !self.check(TokenKind::RBrace, None, 0) && !self.check(TokenKind::Eof, None, 0) {
                        let mut fn_decl = if self.cur(0).kind == TokenKind::Directive {
                            self.parse_attributed_fn()?
                        } else {
                            self.parse_fn_decl(None, None, None, None, None)?
                        };
                        fn_decl.is_exported = true;
                        fn_decl.component_name = Some(comp_tok.value.clone());
                        fns.push(fn_decl);
                    }
                    self.expect(TokenKind::RBrace, None, None)?;
                    if !lib.components.contains_key(&comp_tok.value) {
                        lib.component_order.push(comp_tok.value.clone());
                    }
                    lib.components.insert(comp_tok.value, fns);
                } else {
                    let mut fn_decl = if self.cur(0).kind == TokenKind::Directive {
                        self.parse_attributed_fn()?
                    } else {
                        self.parse_fn_decl(None, None, None, None, None)?
                    };
                    let cname = fn_decl.name.clone();
                    fn_decl.is_exported = true;
                    fn_decl.component_name = Some(cname.clone());
                    if !lib.components.contains_key(&cname) {
                        lib.component_order.push(cname.clone());
                    }
                    lib.components.insert(cname, vec![fn_decl]);
                }
            } else {
                let mut fn_decl = if self.cur(0).kind == TokenKind::Directive {
                    self.parse_attributed_fn()?
                } else {
                    self.parse_fn_decl(None, None, None, None, None)?
                };
                fn_decl.is_exported = false;
                lib.private_fns.insert(fn_decl.name.clone(), fn_decl);
            }
        }

        Ok(lib)
    }

    fn parse_attributed_fn(&mut self) -> Result<FnDecl, ParseError> {
        let mut budget = None;
        let mut max_depth = None;
        let mut gpu_workgroup = None;
        let mut shared_budget = None;
        let mut target_hint = None;
        while self.cur(0).kind == TokenKind::Directive {
            let dtok = self.advance();
            if dtok.value == "@budget" {
                budget = Some(self.parse_budget_args(dtok.line)?);
            } else if dtok.value == "@max_depth" {
                self.expect(TokenKind::LParen, None, None)?;
                max_depth = Some(self.parse_int_val()?);
                self.expect(TokenKind::RParen, None, None)?;
            } else if dtok.value == "@gpu" {
                self.expect(TokenKind::LParen, None, None)?;
                if self.check(TokenKind::Ident, Some("workgroup"), 0) {
                    self.advance();
                    self.expect(TokenKind::Colon, None, None)?;
                }
                let wx = self.parse_int_val()?;
                let wy = if self.match_tok(TokenKind::Comma, None).is_some() {
                    self.parse_int_val()?
                } else {
                    1
                };
                self.expect(TokenKind::RParen, None, None)?;
                gpu_workgroup = Some((wx, wy));
            } else if dtok.value == "@shared" {
                self.expect(TokenKind::LParen, None, None)?;
                shared_budget = Some(self.parse_size_or_int()?);
                self.expect(TokenKind::RParen, None, None)?;
            } else if dtok.value == "@target" {
                self.expect(TokenKind::LParen, None, None)?;
                target_hint = Some(self.expect(TokenKind::Ident, None, None)?.value);
                self.expect(TokenKind::RParen, None, None)?;
            } else {
                return Err(ParseError {
                    message: format!("Unexpected function attribute {}", dtok.value),
                    line: dtok.line,
                    col: dtok.col,
                });
            }
        }
        self.parse_fn_decl(budget, max_depth, gpu_workgroup, shared_budget, target_hint)
    }

    fn parse_fn_decl(
        &mut self,
        budget: Option<BudgetSpec>,
        max_depth: Option<usize>,
        gpu_workgroup: Option<(usize, usize)>,
        shared_budget: Option<usize>,
        target_hint: Option<String>,
    ) -> Result<FnDecl, ParseError> {
        let kw = self.cur(0).clone();
        let is_functio = if kw.kind == TokenKind::Kw && (kw.value == "fn" || kw.value == "functio") {
            self.advance();
            kw.value == "functio"
        } else {
            return Err(ParseError {
                message: format!("Expected 'fn' or 'functio', got {:?}", kw.value),
                line: kw.line,
                col: kw.col,
            });
        };

        let name_tok = self.expect(TokenKind::Ident, None, None)?;
        self.expect(TokenKind::LParen, None, None)?;
        let mut params = Vec::new();
        while !self.check(TokenKind::RParen, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            params.push(self.parse_io_param()?);
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::RParen, None, None)?;

        let mut return_type = "void".to_string();
        if self.match_tok(TokenKind::Arrow, None).is_some() {
            let rt = self.cur(0).clone();
            if matches!(rt.kind, TokenKind::Kw | TokenKind::Ident) && is_type_name(&rt.value) {
                self.advance();
                return_type = rt.value;
            } else {
                return Err(ParseError {
                    message: format!("Expected return type, got {:?}", rt.value),
                    line: rt.line,
                    col: rt.col,
                });
            }
        }

        let body = if self.match_tok(TokenKind::FatArrow, None).is_some() {
            let expr = self.parse_expr()?;
            let eln = expr.line();
            self.expect(TokenKind::Semi, None, None)?;
            if return_type == "void" {
                vec![Stmt::ExprStmt { expr, line: eln }]
            } else {
                vec![Stmt::Return { value: Some(expr), line: eln }]
            }
        } else {
            self.parse_block()?
        };
        Ok(FnDecl {
            name: name_tok.value,
            params,
            return_type,
            body,
            budget,
            max_depth,
            gpu_workgroup,
            shared_budget,
            target_hint,
            is_functio,
            is_exported: true,
            component_name: None,
            line: kw.line,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ParseError> {
        if self.depth >= 64 {
            let t = self.cur(0);
            return Err(ParseError { message: "nesting depth limit exceeded".into(), line: t.line, col: t.col });
        }
        self.depth += 1;
        let res = (|| {
            self.expect(TokenKind::LBrace, None, None)?;
            let mut stmts = Vec::new();
            while !self.check(TokenKind::RBrace, None, 0) && !self.check(TokenKind::Eof, None, 0) {
                self.parse_stmt_into(&mut stmts)?;
            }
            self.expect(TokenKind::RBrace, None, None)?;
            Ok(stmts)
        })();
        self.depth -= 1;
        res
    }

    fn parse_stmt_into(&mut self, out: &mut Vec<Stmt>) -> Result<(), ParseError> {
        // Multi-variable initialization/assignment: `let? v1, v2, ... [@stack(s)] = expr;` or `v1, v2 = e1, e2;`
        let mut off = 0usize;
        let is_let_multi = self.check(TokenKind::Kw, Some("let"), 0);
        if is_let_multi {
            off = 1;
        }
        if self.check(TokenKind::Ident, None, off) && self.check(TokenKind::Comma, None, off + 1) {
            let mut k = off + 1;
            let mut valid_lhs = true;
            while self.check(TokenKind::Comma, None, k) {
                if !self.check(TokenKind::Ident, None, k + 1) {
                    valid_lhs = false;
                    break;
                }
                k += 2;
            }
            if valid_lhs
                && (matches!(
                    self.cur(k).kind,
                    TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq | TokenKind::SlashEq
                ) || (self.cur(k).kind == TokenKind::Directive
                    && matches!(self.cur(k).value.as_str(), "@cache" | "@shared" | "@stack")))
            {
                if is_let_multi {
                    self.advance();
                }
                let mut names = Vec::new();
                let first_tok = self.expect(TokenKind::Ident, None, None)?;
                let line = first_tok.line;
                names.push(first_tok.value);
                while self.match_tok(TokenKind::Comma, None).is_some() {
                    names.push(self.expect(TokenKind::Ident, None, None)?.value);
                }
                let mut in_cache = false;
                let mut in_shared = false;
                let mut stack_name = None;
                while self.cur(0).kind == TokenKind::Directive
                    && matches!(self.cur(0).value.as_str(), "@cache" | "@shared" | "@stack")
                {
                    let d = self.advance();
                    if d.value == "@cache" {
                        in_cache = true;
                    } else if d.value == "@shared" {
                        in_shared = true;
                    } else if d.value == "@stack" {
                        self.expect(TokenKind::LParen, None, None)?;
                        stack_name = Some(self.expect(TokenKind::Ident, None, None)?.value);
                        self.expect(TokenKind::RParen, None, None)?;
                    }
                }
                let op_tok = self.cur(0).clone();
                if !matches!(
                    op_tok.kind,
                    TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq | TokenKind::SlashEq
                ) {
                    return Err(ParseError {
                        message: format!("Expected assignment operator in multi-assign, got {:?}", op_tok.value),
                        line: op_tok.line,
                        col: op_tok.col,
                    });
                }
                self.advance();
                let mut vals = Vec::new();
                vals.push(self.parse_expr()?);
                while self.match_tok(TokenKind::Comma, None).is_some() {
                    vals.push(self.parse_expr()?);
                }
                self.expect(TokenKind::Semi, None, None)?;
                if vals.len() != 1 && vals.len() != names.len() {
                    return Err(ParseError {
                        message: format!(
                            "Multi-assignment mismatch: {} targets on LHS but {} values on RHS",
                            names.len(),
                            vals.len()
                        ),
                        line,
                        col: op_tok.col,
                    });
                }
                for (idx, nm) in names.into_iter().enumerate() {
                    let v = if vals.len() == 1 { vals[0].clone() } else { vals[idx].clone() };
                    out.push(Stmt::VarAssign {
                        name: nm,
                        value: v,
                        op: op_tok.value.clone(),
                        capacity: None,
                        cap2: None,
                        in_cache,
                        in_shared,
                        stack_name: stack_name.clone(),
                        is_let: is_let_multi,
                        explicit_type: None,
                        line,
                    });
                }
                return Ok(());
            }
        }
        let st = self.parse_stmt()?;
        out.push(st);
        Ok(())
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        let tok = self.cur(0).clone();

        if tok.kind == TokenKind::Kw {
            match tok.value.as_str() {
                "clear" => return self.parse_clear_stmt(),
                "pin" | "prefetch" | "flush" | "evict" | "unpin" => return self.parse_cache_stmt(),
                "region" => return self.parse_region_stmt(None, false),
                "par" => return self.parse_par_stmt(),
                "join" => return self.parse_join_stmt(),
                "dispatch" => return self.parse_dispatch_stmt(),
                "if" => return self.parse_if_stmt(),
                "switch" => return self.parse_switch_stmt(),
                "for" => return self.parse_for_stmt(),
                "while" => return self.parse_while_stmt(),
                "return" => {
                    self.advance();
                    let val = if self.check(TokenKind::Semi, None, 0) {
                        None
                    } else {
                        Some(self.parse_expr()?)
                    };
                    self.expect(TokenKind::Semi, None, None)?;
                    return Ok(Stmt::Return {
                        value: val,
                        line: tok.line,
                    });
                }
                "yield" => {
                    self.advance();
                    let val = self.parse_expr()?;
                    self.expect(TokenKind::Semi, None, None)?;
                    return Ok(Stmt::Yield {
                        value: val,
                        line: tok.line,
                    });
                }
                "break" => {
                    self.advance();
                    self.expect(TokenKind::Semi, None, None)?;
                    return Ok(Stmt::Break { line: tok.line });
                }
                "continue" => {
                    self.advance();
                    self.expect(TokenKind::Semi, None, None)?;
                    return Ok(Stmt::Continue { line: tok.line });
                }
                "let" => return self.parse_var_assign(true),
                _ => {}
            }
        }

        if tok.kind == TokenKind::Ident {
            let nxt = self.cur(1).clone();

            if nxt.kind == TokenKind::LBracket {
                let saved = self.pos;
                let ident_tok = self.advance();
                self.advance(); // '['
                let first_expr = self.parse_expr()?;
                let second_expr = if self.match_tok(TokenKind::Comma, None).is_some() {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                if self.match_tok(TokenKind::RBracket, None).is_some() {
                    let is_cap_decl = self.check(TokenKind::Directive, Some("@cache"), 0)
                        || self.check(TokenKind::Directive, Some("@shared"), 0)
                        || self.check(TokenKind::Directive, Some("@stack"), 0)
                        || (self.check(TokenKind::Eq, None, 0)
                            && matches!(first_expr, Expr::Int { .. })
                            && (self.check(TokenKind::LBracket, None, 1)
                                || self.check(TokenKind::Str, None, 1)
                                || self.check(TokenKind::Ident, Some("mat"), 1)
                                || self.check(TokenKind::Ident, Some("img"), 1)));
                    if is_cap_decl {
                        let mut in_cache = false;
                        let mut in_shared = false;
                        let mut stack_name = None;
                        while self.cur(0).kind == TokenKind::Directive {
                            let d = self.advance();
                            if d.value == "@cache" { in_cache = true; }
                            else if d.value == "@shared" { in_shared = true; }
                            else if d.value == "@stack" {
                                self.expect(TokenKind::LParen, None, None)?;
                                stack_name = Some(self.expect(TokenKind::Ident, None, None)?.value);
                                self.expect(TokenKind::RParen, None, None)?;
                            }
                        }
                        self.expect(TokenKind::Eq, None, None)?;
                        let val = self.parse_expr()?;
                        self.expect(TokenKind::Semi, None, None)?;
                        let cap1 = match first_expr {
                            Expr::Int { val, .. } => Some(val.max(0) as usize),
                            _ => None,
                        };
                        let cap2 = match second_expr {
                            Some(Expr::Int { val, .. }) => Some(val.max(0) as usize),
                            _ => None,
                        };
                        return Ok(Stmt::VarAssign {
                            name: ident_tok.value,
                            value: val,
                            op: "=".into(),
                            capacity: cap1,
                            cap2,
                            in_cache,
                            in_shared,
                            stack_name,
                            is_let: false,
                            explicit_type: None,
                            line: ident_tok.line,
                        });
                    }
                    if matches!(
                        self.cur(0).kind,
                        TokenKind::Eq
                            | TokenKind::PlusEq
                            | TokenKind::MinusEq
                            | TokenKind::StarEq
                            | TokenKind::SlashEq
                    ) {
                        let op_tok = self.advance();
                        let val = self.parse_expr()?;
                        self.expect(TokenKind::Semi, None, None)?;
                        return Ok(Stmt::IndexAssign {
                            target: ident_tok.value,
                            index: first_expr,
                            index2: second_expr,
                            value: val,
                            op: op_tok.value,
                            line: ident_tok.line,
                        });
                    }
                }
                self.pos = saved;
            }

            if (nxt.kind == TokenKind::Directive && matches!(nxt.value.as_str(), "@cache" | "@shared" | "@stack"))
                || nxt.kind == TokenKind::Colon
                || matches!(
                    nxt.kind,
                    TokenKind::Eq
                        | TokenKind::PlusEq
                        | TokenKind::MinusEq
                        | TokenKind::StarEq
                        | TokenKind::SlashEq
                )
            {
                if nxt.kind == TokenKind::Eq && self.check(TokenKind::Kw, Some("spawn"), 2) {
                    let ident_tok = self.advance();
                    self.advance(); // '='
                    self.advance(); // 'spawn'
                    let call = self.parse_par_task_call()?;
                    self.expect(TokenKind::Semi, None, None)?;
                    return Ok(Stmt::Spawn {
                        handle_var: ident_tok.value,
                        call,
                        line: ident_tok.line,
                    });
                }
                if nxt.kind == TokenKind::Eq && self.check(TokenKind::Kw, Some("region"), 2) {
                    let ident_tok = self.advance();
                    self.advance(); // '='
                    return self.parse_region_stmt(Some(ident_tok.value), false);
                }
                return self.parse_var_assign(false);
            }
        }

        let expr = self.parse_expr()?;
        self.expect(TokenKind::Semi, None, None)?;
        Ok(Stmt::ExprStmt {
            expr,
            line: tok.line,
        })
    }

    fn parse_var_assign(&mut self, is_let: bool) -> Result<Stmt, ParseError> {
        let start_line = self.cur(0).line;
        if is_let {
            self.expect(TokenKind::Kw, Some("let"), None)?;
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

        let mut in_cache = false;
        let mut in_shared = false;
        let mut stack_name = None;
        while self.cur(0).kind == TokenKind::Directive
            && matches!(self.cur(0).value.as_str(), "@cache" | "@shared" | "@stack")
        {
            let d = self.advance();
            if d.value == "@cache" {
                in_cache = true;
            } else if d.value == "@shared" {
                in_shared = true;
            } else if d.value == "@stack" {
                self.expect(TokenKind::LParen, None, None)?;
                stack_name = Some(self.expect(TokenKind::Ident, None, None)?.value);
                self.expect(TokenKind::RParen, None, None)?;
            }
        }
        let op_tok = self.cur(0).clone();
        if !matches!(
            op_tok.kind,
            TokenKind::Eq | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq | TokenKind::SlashEq
        ) {
            return Err(ParseError {
                message: format!("Expected assignment operator, got {:?}", op_tok.value),
                line: op_tok.line,
                col: op_tok.col,
            });
        }
        self.advance();

        if op_tok.kind == TokenKind::Eq && self.check(TokenKind::Kw, Some("region"), 0) {
            return self.parse_region_stmt(Some(name_tok.value), is_let);
        }
        if op_tok.kind == TokenKind::Eq && self.check(TokenKind::Kw, Some("spawn"), 0) {
            self.advance();
            let call = self.parse_par_task_call()?;
            self.expect(TokenKind::Semi, None, None)?;
            return Ok(Stmt::Spawn {
                handle_var: name_tok.value,
                call,
                line: start_line,
            });
        }

        let val = self.parse_expr()?;
        self.expect(TokenKind::Semi, None, None)?;
        Ok(Stmt::VarAssign {
            name: name_tok.value,
            value: val,
            op: op_tok.value,
            capacity: cap,
            cap2,
            in_cache,
            in_shared,
            stack_name,
            is_let,
            explicit_type,
            line: start_line,
        })
    }

    fn parse_clear_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("clear"), None)?;
        let mut targets = Vec::new();

        while !self.check(TokenKind::Semi, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            if self.match_tok(TokenKind::Comma, None).is_some() {
                continue;
            }
            let tok = self.cur(0).clone();
            if tok.kind == TokenKind::Directive && tok.value == "@stack" {
                self.advance();
                self.expect(TokenKind::LParen, None, None)?;
                let st_tok = self.expect(TokenKind::Ident, None, None)?;
                self.expect(TokenKind::RParen, None, None)?;
                targets.push(ClearTarget::Stack {
                    name: st_tok.value,
                    line: tok.line,
                });
                continue;
            }
            if tok.kind == TokenKind::Star {
                let pat = self.consume_adjacent_pattern();
                targets.push(ClearTarget::Wildcard {
                    pattern: pat,
                    line: tok.line,
                });
                continue;
            }
            if tok.kind == TokenKind::Ident {
                if self.cur(1).kind == TokenKind::Star && self.cur(1).col == tok.end_col() {
                    let pat = self.consume_adjacent_pattern();
                    targets.push(ClearTarget::Wildcard {
                        pattern: pat,
                        line: tok.line,
                    });
                    continue;
                }

                let ident_tok = self.advance();
                if self.match_tok(TokenKind::Dot, None).is_some() {
                    let m_tok = self.expect(TokenKind::Ident, None, None)?;
                    if !matches!(m_tok.value.as_str(), "tail" | "head" | "keep") {
                        return Err(ParseError {
                            message: format!(
                                "Unknown clear list method '.{}'; expected tail, head, or keep",
                                m_tok.value
                            ),
                            line: m_tok.line,
                            col: m_tok.col,
                        });
                    }
                    self.expect(TokenKind::LParen, None, None)?;
                    let arg = self.parse_expr()?;
                    self.expect(TokenKind::RParen, None, None)?;
                    targets.push(ClearTarget::ListMethod {
                        name: ident_tok.value,
                        method: m_tok.value,
                        arg,
                        line: ident_tok.line,
                    });
                    continue;
                }

                if self.match_tok(TokenKind::LBracket, None).is_some() {
                    let start_expr = self.parse_expr()?;
                    self.expect(TokenKind::DotDot, None, None)?;
                    let end_expr = self.parse_expr()?;
                    self.expect(TokenKind::RBracket, None, None)?;
                    if !ident_tok.value.starts_with("l_") {
                        if let (Expr::Int { val: s, .. }, Expr::Int { val: e, .. }) = (&start_expr, &end_expr) {
                            targets.push(ClearTarget::Range {
                                prefix: ident_tok.value,
                                start: (*s).max(0) as usize,
                                end: (*e).max(0) as usize,
                                line: ident_tok.line,
                            });
                            continue;
                        }
                    }
                    targets.push(ClearTarget::ListSlice {
                        name: ident_tok.value,
                        start: start_expr,
                        end: end_expr,
                        line: ident_tok.line,
                    });
                    continue;
                }

                targets.push(ClearTarget::Var {
                    name: ident_tok.value,
                    line: ident_tok.line,
                });
                continue;
            }

            return Err(ParseError {
                message: format!("Unexpected token {:?} in clear statement", tok.value),
                line: tok.line,
                col: tok.col,
            });
        }

        if targets.is_empty() {
            return Err(ParseError {
                message: "clear statement requires at least one variable or pattern".into(),
                line: kw.line,
                col: kw.col,
            });
        }
        self.expect(TokenKind::Semi, None, None)?;
        Ok(Stmt::Clear {
            targets,
            line: kw.line,
        })
    }

    fn consume_adjacent_pattern(&mut self) -> String {
        let mut pat = String::new();
        let first = self.advance();
        let mut prev_end = first.end_col();
        let prev_line = first.line;
        pat.push_str(&first.value);
        while self.cur(0).line == prev_line
            && self.cur(0).col == prev_end
            && matches!(self.cur(0).kind, TokenKind::Ident | TokenKind::Star | TokenKind::Int)
        {
            let nxt = self.advance();
            prev_end = nxt.end_col();
            pat.push_str(&nxt.value);
        }
        pat
    }

    fn parse_cache_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.advance();
        let op = if kw.value == "unpin" {
            "evict".to_string()
        } else {
            kw.value.clone()
        };
        let target = self.parse_expr()?;
        let mut slot = None;
        let mut dst = None;
        if matches!(op.as_str(), "pin" | "prefetch") {
            self.expect(TokenKind::Arrow, None, None)?;
            self.expect(TokenKind::Directive, Some("@cache"), None)?;
            if self.match_tok(TokenKind::LBracket, None).is_some() {
                slot = Some(self.parse_int_val()?);
                self.expect(TokenKind::RBracket, None, None)?;
            }
        } else if op == "flush" {
            if self.match_tok(TokenKind::Arrow, None).is_some() {
                dst = Some(self.parse_expr()?);
            }
        }
        self.expect(TokenKind::Semi, None, None)?;
        Ok(Stmt::Cache {
            op,
            target,
            slot,
            dst,
            line: kw.line,
        })
    }

    fn parse_region_stmt(
        &mut self,
        target_var: Option<String>,
        is_let: bool,
    ) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("region"), None)?;
        let mut cache_budget = None;
        let mut stack_name = None;
        let mut wipe = false;
        while self.cur(0).kind == TokenKind::Directive {
            let dtok = self.advance();
            if dtok.value == "@cache" {
                self.expect(TokenKind::LParen, None, None)?;
                cache_budget = Some(self.parse_size_or_int()?);
                self.expect(TokenKind::RParen, None, None)?;
            } else if dtok.value == "@stack" {
                self.expect(TokenKind::LParen, None, None)?;
                stack_name = Some(self.expect(TokenKind::Ident, None, None)?.value);
                self.expect(TokenKind::RParen, None, None)?;
            } else if dtok.value == "@wipe" {
                wipe = true;
            } else {
                return Err(ParseError {
                    message: format!("Unexpected region attribute {}", dtok.value),
                    line: dtok.line,
                    col: dtok.col,
                });
            }
        }
        let body = self.parse_block()?;
        self.consume_optional_semi();
        Ok(Stmt::Region {
            body,
            cache_budget,
            stack_name,
            wipe,
            target_var,
            is_let,
            line: kw.line,
        })
    }

    fn parse_par_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("par"), None)?;
        if self.match_tok(TokenKind::Kw, Some("over")).is_some() {
            let src = self.expect(TokenKind::Ident, None, None)?.value;
            self.expect(TokenKind::Kw, Some("chunk"), None)?;
            let chunk_size = self.parse_expr()?;
            self.expect(TokenKind::Kw, Some("as"), None)?;
            let slice_var = self.expect(TokenKind::Ident, None, None)?.value;
            let mut out_var = None;
            if self.match_tok(TokenKind::Arrow, None).is_some() {
                self.match_tok(TokenKind::Kw, Some("out"));
                out_var = Some(self.expect(TokenKind::Ident, None, None)?.value);
            }
            let body = self.parse_block()?;
            self.consume_optional_semi();
            return Ok(Stmt::ParOver {
                source: src,
                chunk_size,
                slice_var,
                out_var,
                body,
                line: kw.line,
            });
        }

        self.expect(TokenKind::LBrace, None, None)?;
        let mut tasks = Vec::new();
        while !self.check(TokenKind::RBrace, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            tasks.push(self.parse_par_task_call()?);
            self.expect(TokenKind::Semi, None, None)?;
        }
        self.expect(TokenKind::RBrace, None, None)?;
        self.consume_optional_semi();
        Ok(Stmt::ParBlock {
            tasks,
            line: kw.line,
        })
    }

    fn parse_par_task_call(&mut self) -> Result<ParTaskCall, ParseError> {
        let is_functio_kw = self.match_tok(TokenKind::Kw, Some("functio")).is_some();
        let callee = self.expect(TokenKind::Ident, None, None)?;
        self.expect(TokenKind::LParen, None, None)?;
        let mut args = Vec::new();
        while !self.check(TokenKind::RParen, None, 0) && !self.check(TokenKind::Eof, None, 0) {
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
            let expr = self.parse_expr()?;
            args.push(ParCallArg {
                mode,
                expr,
                reduce_op,
                line: tok.line,
            });
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::RParen, None, None)?;
        Ok(ParTaskCall {
            callee: callee.value,
            args,
            is_functio_kw,
            line: callee.line,
        })
    }

    fn parse_join_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("join"), None)?;
        let mut handles = Vec::new();
        while !self.check(TokenKind::Semi, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            handles.push(self.expect(TokenKind::Ident, None, None)?.value);
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::Semi, None, None)?;
        Ok(Stmt::Join {
            handles,
            line: kw.line,
        })
    }

    fn parse_dispatch_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("dispatch"), None)?;
        self.expect(TokenKind::LParen, None, None)?;
        let kernel = self.expect(TokenKind::Ident, None, None)?.value;
        self.expect(TokenKind::Comma, None, None)?;
        let width = self.parse_expr()?;
        self.expect(TokenKind::Comma, None, None)?;
        let height = self.parse_expr()?;
        let mut args = Vec::new();
        while self.match_tok(TokenKind::Comma, None).is_some() {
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
            let expr = self.parse_expr()?;
            args.push(ParCallArg {
                mode,
                expr,
                reduce_op,
                line: tok.line,
            });
        }
        self.expect(TokenKind::RParen, None, None)?;
        self.expect(TokenKind::Semi, None, None)?;
        Ok(Stmt::Dispatch {
            kernel,
            width,
            height,
            args,
            line: kw.line,
        })
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ParseError> {
        let mut arms: Vec<(Expr, Vec<Stmt>, usize)> = Vec::new();
        let mut else_body: Vec<Stmt> = Vec::new();
        loop {
            let kw = self.expect(TokenKind::Kw, Some("if"), None)?;
            let cond = self.parse_expr()?;
            let then_body = self.parse_block()?;
            arms.push((cond, then_body, kw.line));
            if self.match_tok(TokenKind::Kw, Some("else")).is_some() {
                if self.check(TokenKind::Kw, Some("if"), 0) {
                    continue;
                }
                else_body = self.parse_block()?;
            }
            break;
        }
        let mut tail: Option<Stmt> = None;
        while let Some((cond, then_body, line)) = arms.pop() {
            let eb = match tail.take() {
                Some(s) => vec![s],
                None => std::mem::take(&mut else_body),
            };
            tail = Some(Stmt::If {
                cond,
                then_body,
                else_body: eb,
                line,
            });
        }
        tail.ok_or_else(|| ParseError {
            message: "empty if chain".into(),
            line: 0,
            col: 0,
        })
    }

    fn parse_signed_int_val(&mut self) -> Result<i64, ParseError> {
        let neg = self.match_tok(TokenKind::Minus, None).is_some();
        let tok = self.expect(TokenKind::Int, None, None)?;
        let raw = if let Some(hex) = tok.value.strip_prefix("0x").or_else(|| tok.value.strip_prefix("0X")) {
            i64::from_str_radix(hex, 16)
        } else {
            tok.value.parse::<i64>()
        }
        .map_err(|_| ParseError {
            message: format!("Invalid integer {:?}", tok.value),
            line: tok.line,
            col: tok.col,
        })?;
        Ok(if neg { -raw } else { raw })
    }

    fn parse_switch_arm_body(&mut self) -> Result<Vec<Stmt>, ParseError> {
        if self.check(TokenKind::LBrace, None, 0) {
            let b = self.parse_block()?;
            self.consume_optional_semi();
            Ok(b)
        } else {
            let mut body = Vec::new();
            self.parse_stmt_into(&mut body)?;
            self.consume_optional_semi();
            Ok(body)
        }
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("switch"), None)?;
        let mut mode = "val".to_string();
        let mut width: Option<usize> = None;
        if self.match_tok(TokenKind::Directive, Some("@call")).is_some() {
            mode = "call".to_string();
            if self.match_tok(TokenKind::LParen, None).is_some() {
                width = Some(self.parse_int_val()?.clamp(1, 63));
                self.expect(TokenKind::RParen, None, None)?;
            } else {
                width = Some(4);
            }
        } else if self.match_tok(TokenKind::Directive, Some("@bit")).is_some() {
            mode = "bit".to_string();
            if self.match_tok(TokenKind::LParen, None).is_some() {
                width = Some(self.parse_int_val()?.clamp(1, 63));
                self.expect(TokenKind::RParen, None, None)?;
            }
        }
        let expr = self.parse_expr()?;
        self.expect(TokenKind::LBrace, None, None)?;
        let mut cases = Vec::new();
        let mut default_body = Vec::new();
        while !self.check(TokenKind::RBrace, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            if self.match_tok(TokenKind::Kw, Some("case")).is_some() {
                let cln = self.cur(0).line;
                let mut patterns = Vec::new();
                loop {
                    let lo = self.parse_signed_int_val()?;
                    let hi = if self.match_tok(TokenKind::DotDot, None).is_some() {
                        Some(self.parse_signed_int_val()?)
                    } else {
                        None
                    };
                    patterns.push((lo, hi));
                    if self.match_tok(TokenKind::Comma, None).is_none() {
                        break;
                    }
                }
                self.expect(TokenKind::FatArrow, None, None)?;
                let body = self.parse_switch_arm_body()?;
                cases.push(SwitchCase {
                    patterns,
                    body,
                    line: cln,
                });
            } else if self.match_tok(TokenKind::Kw, Some("default")).is_some() {
                self.expect(TokenKind::FatArrow, None, None)?;
                default_body = self.parse_switch_arm_body()?;
            } else {
                let bad = self.cur(0).clone();
                return Err(ParseError {
                    message: format!("Expected 'case' or 'default' in switch, got {:?}", bad.value),
                    line: bad.line,
                    col: bad.col,
                });
            }
        }
        self.expect(TokenKind::RBrace, None, None)?;
        self.consume_optional_semi();
        Ok(Stmt::Switch {
            expr,
            mode,
            width,
            cases,
            default_body,
            line: kw.line,
        })
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("for"), None)?;
        let var = self.expect(TokenKind::Ident, None, None)?.value;
        if self.check(TokenKind::Ident, Some("in"), 0) {
            self.advance();
        } else {
            self.expect(TokenKind::Kw, Some("in"), None)?;
        }
        let start = self.parse_expr()?;
        self.expect(TokenKind::DotDot, None, None)?;
        let end = self.parse_expr()?;
        let step = if self.match_tok(TokenKind::Kw, Some("step")).is_some() {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let body = self.parse_block()?;
        Ok(Stmt::For {
            var,
            start,
            end,
            step,
            body,
            line: kw.line,
        })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        let kw = self.expect(TokenKind::Kw, Some("while"), None)?;
        let bound = if self.match_tok(TokenKind::Directive, Some("@bound")).is_some() {
            self.expect(TokenKind::LParen, None, None)?;
            let b = self.parse_int_val()?;
            self.expect(TokenKind::RParen, None, None)?;
            Some(b)
        } else {
            None
        };
        let cond = self.parse_expr()?;
        let body = self.parse_block()?;
        Ok(Stmt::While {
            cond,
            bound,
            body,
            line: kw.line,
        })
    }

    // --- Expressions ---

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        if self.depth >= 64 {
            let t = self.cur(0);
            return Err(ParseError { message: "expression nesting depth limit exceeded".into(), line: t.line, col: t.col });
        }
        self.depth += 1;
        let res = self.parse_ternary();
        self.depth -= 1;
        res
    }

    fn parse_ternary(&mut self) -> Result<Expr, ParseError> {
        let cond = self.parse_pipe()?;
        if let Some(q) = self.match_tok(TokenKind::Question, None) {
            let then_e = self.parse_ternary()?;
            self.expect(TokenKind::Colon, None, Some("Expected ':' in ternary expression"))?;
            let else_e = self.parse_ternary()?;
            return Ok(Expr::Call {
                name: "select".into(),
                args: vec![cond, then_e, else_e],
                line: q.line,
            });
        }
        Ok(cond)
    }

    fn parse_pipe(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_or()?;
        while let Some(op) = self.match_tok(TokenKind::PipeGt, None) {
            let first = if matches!(self.cur(0).kind, TokenKind::Ident | TokenKind::Kw) {
                self.advance()
            } else {
                self.expect(TokenKind::Ident, None, Some("Expected function or module.fn after '|>'"))?
            };
            if self.match_tok(TokenKind::Dot, None).is_some() {
                let m_tok = if matches!(self.cur(0).kind, TokenKind::Ident | TokenKind::Kw) {
                    self.advance()
                } else {
                    self.expect(TokenKind::Ident, None, None)?
                };
                let mut args = vec![node];
                if self.match_tok(TokenKind::LParen, None).is_some() {
                    args.extend(self.parse_arg_list()?);
                }
                node = Expr::MethodCall {
                    target: first.value,
                    method: m_tok.value,
                    args,
                    line: op.line,
                };
            } else {
                let mut args = vec![node];
                if self.match_tok(TokenKind::LParen, None).is_some() {
                    args.extend(self.parse_arg_list()?);
                }
                node = Expr::Call {
                    name: first.value,
                    args,
                    line: op.line,
                };
            }
        }
        Ok(node)
    }

    fn parse_or(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_and()?;
        while let Some(op) = self.match_tok(TokenKind::Or, None) {
            let right = self.parse_and()?;
            node = Expr::BinOp {
                op: "||".into(),
                left: Box::new(node),
                right: Box::new(right),
                line: op.line,
            };
        }
        Ok(node)
    }

    fn parse_and(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_eq()?;
        while let Some(op) = self.match_tok(TokenKind::And, None) {
            let right = self.parse_eq()?;
            node = Expr::BinOp {
                op: "&&".into(),
                left: Box::new(node),
                right: Box::new(right),
                line: op.line,
            };
        }
        Ok(node)
    }

    fn parse_eq(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_rel()?;
        while matches!(self.cur(0).kind, TokenKind::EqEq | TokenKind::Neq) {
            let op = self.advance();
            let right = self.parse_rel()?;
            node = Expr::BinOp {
                op: op.value,
                left: Box::new(node),
                right: Box::new(right),
                line: op.line,
            };
        }
        Ok(node)
    }

    fn parse_rel(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_add()?;
        while matches!(
            self.cur(0).kind,
            TokenKind::Lt | TokenKind::Le | TokenKind::Gt | TokenKind::Ge
        ) {
            let op = self.advance();
            let right = self.parse_add()?;
            node = Expr::BinOp {
                op: op.value,
                left: Box::new(node),
                right: Box::new(right),
                line: op.line,
            };
        }
        Ok(node)
    }

    fn parse_add(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_mul()?;
        while matches!(self.cur(0).kind, TokenKind::Plus | TokenKind::Minus) {
            let op = self.advance();
            let right = self.parse_mul()?;
            node = Expr::BinOp {
                op: op.value,
                left: Box::new(node),
                right: Box::new(right),
                line: op.line,
            };
        }
        Ok(node)
    }

    fn parse_mul(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_unary()?;
        while matches!(
            self.cur(0).kind,
            TokenKind::Star | TokenKind::Slash | TokenKind::Percent
        ) {
            let op = self.advance();
            let right = self.parse_unary()?;
            node = Expr::BinOp {
                op: op.value,
                left: Box::new(node),
                right: Box::new(right),
                line: op.line,
            };
        }
        Ok(node)
    }

    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        let tok = self.cur(0).clone();
        if matches!(tok.kind, TokenKind::Minus | TokenKind::Bang) {
            if self.depth >= 64 {
                return Err(ParseError { message: "unary nesting depth limit exceeded".into(), line: tok.line, col: tok.col });
            }
            self.advance();
            self.depth += 1;
            let res = self.parse_unary();
            self.depth -= 1;
            let operand = res?;
            return Ok(Expr::UnaryOp {
                op: tok.value,
                operand: Box::new(operand),
                line: tok.line,
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut node = self.parse_primary()?;
        loop {
            if self.match_tok(TokenKind::Dot, None).is_some() {
                let m_tok = if matches!(self.cur(0).kind, TokenKind::Ident | TokenKind::Kw) {
                    self.advance()
                } else {
                    self.expect(TokenKind::Ident, None, None)?
                };
                if self.match_tok(TokenKind::LParen, None).is_some() {
                    let args = self.parse_arg_list()?;
                    if let Expr::VarRef { name, .. } = node {
                        node = Expr::MethodCall {
                            target: name,
                            method: m_tok.value,
                            args,
                            line: m_tok.line,
                        };
                    } else {
                        return Err(ParseError {
                            message: "Method/module call requires an identifier target".into(),
                            line: m_tok.line,
                            col: m_tok.col,
                        });
                    }
                } else {
                    node = Expr::FieldAccess {
                        target: Box::new(node),
                        field: m_tok.value,
                        line: m_tok.line,
                    };
                }
                continue;
            }
            if self.match_tok(TokenKind::LBracket, None).is_some() {
                let first = self.parse_expr()?;
                if self.match_tok(TokenKind::DotDot, None).is_some() {
                    let end = self.parse_expr()?;
                    let rb = self.expect(TokenKind::RBracket, None, None)?;
                    node = Expr::Slice {
                        target: Box::new(node),
                        start: Box::new(first),
                        end: Box::new(end),
                        line: rb.line,
                    };
                } else if self.match_tok(TokenKind::Comma, None).is_some() {
                    let second = self.parse_expr()?;
                    let rb = self.expect(TokenKind::RBracket, None, None)?;
                    node = Expr::Index {
                        target: Box::new(node),
                        index: Box::new(first),
                        index2: Some(Box::new(second)),
                        line: rb.line,
                    };
                } else {
                    let rb = self.expect(TokenKind::RBracket, None, None)?;
                    node = Expr::Index {
                        target: Box::new(node),
                        index: Box::new(first),
                        index2: None,
                        line: rb.line,
                    };
                }
                continue;
            }
            break;
        }
        Ok(node)
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let tok = self.cur(0).clone();
        match tok.kind {
            TokenKind::Int => {
                self.advance();
                let val = if let Some(hex) = tok.value.strip_prefix("0x").or_else(|| tok.value.strip_prefix("0X")) {
                    u64::from_str_radix(hex, 16)
                        .map(|u| u as i64)
                        .map_err(|_| ParseError {
                            message: format!("invalid hex integer literal '{}'", tok.value),
                            line: tok.line,
                            col: tok.col,
                        })?
                } else {
                    tok.value.parse::<i64>().map_err(|_| ParseError {
                        message: format!("invalid integer literal '{}'", tok.value),
                        line: tok.line,
                        col: tok.col,
                    })?
                };
                Ok(Expr::Int { val, line: tok.line })
            }
            TokenKind::Float => {
                self.advance();
                let val = tok.value.parse::<f64>().unwrap_or(0.0);
                Ok(Expr::Float { val, line: tok.line })
            }
            TokenKind::Str => {
                self.advance();
                Ok(Expr::Str {
                    val: tok.value,
                    line: tok.line,
                })
            }
            TokenKind::Kw if tok.value == "true" || tok.value == "false" => {
                self.advance();
                Ok(Expr::Bool {
                    val: tok.value == "true",
                    line: tok.line,
                })
            }
            TokenKind::Directive if tok.value == "@pipe" => {
                self.advance();
                self.expect(TokenKind::LParen, None, None)?;
                let target = self.parse_expr()?;
                self.expect(TokenKind::RParen, None, None)?;
                Ok(Expr::Pipe {
                    target: Box::new(target),
                    line: tok.line,
                })
            }
            TokenKind::Kw if tok.value == "pipe" => {
                self.advance();
                self.expect(TokenKind::LParen, None, None)?;
                let target = self.parse_expr()?;
                self.expect(TokenKind::RParen, None, None)?;
                Ok(Expr::Pipe {
                    target: Box::new(target),
                    line: tok.line,
                })
            }
            TokenKind::Kw if tok.value == "region" => {
                if let Stmt::Region {
                    body,
                    cache_budget,
                    wipe,
                    line,
                    ..
                } = self.parse_region_stmt(None, false)?
                {
                    Ok(Expr::RegionExpr {
                        body,
                        cache_budget,
                        wipe,
                        line,
                    })
                } else {
                    unreachable!()
                }
            }
            TokenKind::LBracket => {
                self.advance();
                let mut elements = Vec::new();
                while !self.check(TokenKind::RBracket, None, 0) && !self.check(TokenKind::Eof, None, 0) {
                    elements.push(self.parse_expr()?);
                    if self.match_tok(TokenKind::Comma, None).is_none() {
                        break;
                    }
                }
                self.expect(TokenKind::RBracket, None, None)?;
                Ok(Expr::ListLit {
                    elements,
                    line: tok.line,
                })
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(TokenKind::RParen, None, None)?;
                Ok(expr)
            }
            TokenKind::Kw if tok.value == "mat" && self.check(TokenKind::LParen, None, 1) => {
                self.advance();
                self.expect(TokenKind::LParen, None, None)?;
                let mut args = self.parse_arg_list()?;
                if args.len() < 2 {
                    return Err(ParseError {
                        message: "mat(rows, cols[, fill]) expects at least 2 arguments".into(),
                        line: tok.line,
                        col: tok.col,
                    });
                }
                let rows = args.remove(0);
                let cols = args.remove(0);
                let fill = if !args.is_empty() { Some(Box::new(args.remove(0))) } else { None };
                Ok(Expr::MatLit {
                    rows: Box::new(rows),
                    cols: Box::new(cols),
                    fill,
                    line: tok.line,
                })
            }
            TokenKind::Kw if tok.value == "vec" && self.check(TokenKind::LParen, None, 1) => {
                self.advance();
                self.expect(TokenKind::LParen, None, None)?;
                let elements = self.parse_arg_list()?;
                Ok(Expr::VecLit {
                    elements,
                    line: tok.line,
                })
            }
            TokenKind::Kw if matches!(tok.value.as_str(), "vec2" | "vec3" | "vec4" | "quat" | "rgba" | "img" | "step" | "str") && self.check(TokenKind::LParen, None, 1) => {
                self.advance();
                self.expect(TokenKind::LParen, None, None)?;
                let args = self.parse_arg_list()?;
                Ok(Expr::Call {
                    name: tok.value,
                    args,
                    line: tok.line,
                })
            }
            TokenKind::Ident => {
                self.advance();
                if tok.value == "vec" && self.match_tok(TokenKind::LParen, None).is_some() {
                    let elements = self.parse_arg_list()?;
                    return Ok(Expr::VecLit {
                        elements,
                        line: tok.line,
                    });
                }
                if tok.value == "mat" && self.match_tok(TokenKind::LParen, None).is_some() {
                    let mut args = self.parse_arg_list()?;
                    if args.len() < 2 {
                        return Err(ParseError {
                            message: "mat(rows, cols[, fill]) expects at least 2 arguments".into(),
                            line: tok.line,
                            col: tok.col,
                        });
                    }
                    let rows = args.remove(0);
                    let cols = args.remove(0);
                    let fill = if !args.is_empty() {
                        Some(Box::new(args.remove(0)))
                    } else {
                        None
                    };
                    return Ok(Expr::MatLit {
                        rows: Box::new(rows),
                        cols: Box::new(cols),
                        fill,
                        line: tok.line,
                    });
                }
                if self.match_tok(TokenKind::LParen, None).is_some() {
                    let args = self.parse_arg_list()?;
                    return Ok(Expr::Call {
                        name: tok.value,
                        args,
                        line: tok.line,
                    });
                }
                Ok(Expr::VarRef {
                    name: tok.value,
                    line: tok.line,
                })
            }
            _ => Err(ParseError {
                message: format!("Unexpected token {:?} ({:?}) in expression", tok.kind, tok.value),
                line: tok.line,
                col: tok.col,
            }),
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, ParseError> {
        let mut args = Vec::new();
        while !self.check(TokenKind::RParen, None, 0) && !self.check(TokenKind::Eof, None, 0) {
            if self.cur(0).kind == TokenKind::Kw
                && matches!(self.cur(0).value.as_str(), "in" | "out" | "inout" | "move")
            {
                self.advance();
            }
            args.push(self.parse_expr()?);
            if self.match_tok(TokenKind::Comma, None).is_none() {
                break;
            }
        }
        self.expect(TokenKind::RParen, None, None)?;
        Ok(args)
    }
}

pub fn parse_source(source: &str) -> Result<Program, ParseError> {
    let tokens = tokenize(source).map_err(|e| ParseError {
        message: e.message,
        line: e.line,
        col: e.col,
    })?;
    Parser::new(tokens).parse_program()
}

pub fn parse_library_source(source: &str) -> Result<LibraryModule, ParseError> {
    let tokens = tokenize(source).map_err(|e| ParseError {
        message: e.message,
        line: e.line,
        col: e.col,
    })?;
    Parser::new(tokens).parse_library()
}

/// Parses either a `.sclib` (`module "...";`) or a `.rc`/`.sc` unit into a componentized `LibraryModule`.
pub fn parse_library_or_unit_source(source: &str, fallback_mod_name: &str) -> Result<LibraryModule, ParseError> {
    let tokens = tokenize(source).map_err(|e| ParseError {
        message: e.message,
        line: e.line,
        col: e.col,
    })?;
    if tokens.first().map_or(false, |t| t.kind == TokenKind::Kw && t.value == "module") {
        return Parser::new(tokens).parse_library();
    }
    let prog = Parser::new(tokens).parse_program()?;
    let mut components = HashMap::new();
    let mut component_order = Vec::new();
    let mut private_fns = HashMap::new();
    let any_explicit_export = prog.functions.iter().any(|f| {
        // Note: parse_fn_decl sets is_exported=true by default unless set false;
        // if an include has `export fn`, expose all fns or check private. Keep all unit fns exported cleanly!
        let _ = f;
        true
    });
    let _ = any_explicit_export;
    for mut f in prog.functions {
        if f.name == "main" {
            private_fns.insert(f.name.clone(), f);
            continue;
        }
        let cname = f.name.clone();
        f.is_exported = true;
        f.component_name = Some(cname.clone());
        if !components.contains_key(&cname) {
            component_order.push(cname.clone());
        }
        components.insert(cname, vec![f]);
    }
    Ok(LibraryModule {
        module_name: fallback_mod_name.to_string(),
        components,
        component_order,
        private_fns,
        line: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_hex_64bit_and_depth_limit_regressions() {
        let p = parse_source("fn main() -> void { i_a = 0x8000000000000000; i_b = 0xFFFFFFFFFFFFFFFF; }")
            .expect("parse valid 64-bit hex");
        let body = &p.functions[0].body;
        let get_i = |s: &Stmt| match s {
            Stmt::VarAssign { value: Expr::Int { val, .. }, .. } => *val,
            _ => panic!("expected int assign"),
        };
        assert_eq!(get_i(&body[0]), i64::MIN);
        assert_eq!(get_i(&body[1]), -1);

        assert!(parse_source("fn main() -> void { i_x = 0x1_0000_0000_0000_0000; }").is_err());

        let deep_open: String = "(".repeat(300);
        let deep_close: String = ")".repeat(300);
        let deep_src = format!("fn main() -> void {{ i_x = {deep_open}1{deep_close}; }}");
        assert!(parse_source(&deep_src).is_err(), "deep nesting must return ParseError");
    }
}
