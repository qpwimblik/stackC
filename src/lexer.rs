//! Lexer for stackC programs and .sclib libraries.

use std::fmt;

use crate::tokens::{is_keyword, Token, TokenKind};

#[derive(Debug, Clone)]
pub struct LexError {
    pub message: String,
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.line, self.col, self.message)
    }
}

const SIZE_SUFFIXES: &[&str] = &["GIB", "MIB", "KIB", "GB", "MB", "KB", "B"];

pub fn tokenize(source: &str) -> Result<Vec<Token>, LexError> {
    let chars: Vec<char> = source.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();

    let advance = |count: usize, i: &mut usize, line: &mut usize, col: &mut usize| {
        for _ in 0..count {
            if *i >= n {
                return;
            }
            let ch = chars[*i];
            *i += 1;
            if ch == '\n' {
                *line += 1;
                *col = 1;
            } else {
                *col += 1;
            }
        }
    };

    while i < n {
        let ch = chars[i];

        if matches!(ch, ' ' | '\t' | '\r' | '\n') {
            advance(1, &mut i, &mut line, &mut col);
            continue;
        }

        // Line comment
        if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
            while i < n && chars[i] != '\n' {
                advance(1, &mut i, &mut line, &mut col);
            }
            continue;
        }

        // Block comment
        if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
            let (sln, scol) = (line, col);
            advance(2, &mut i, &mut line, &mut col);
            let mut closed = false;
            while i < n {
                if chars[i] == '*' && i + 1 < n && chars[i + 1] == '/' {
                    advance(2, &mut i, &mut line, &mut col);
                    closed = true;
                    break;
                }
                advance(1, &mut i, &mut line, &mut col);
            }
            if !closed {
                return Err(LexError {
                    message: "Unterminated block comment".into(),
                    line: sln,
                    col: scol,
                });
            }
            continue;
        }

        let (sln, scol) = (line, col);

        // String literal
        if ch == '"' {
            advance(1, &mut i, &mut line, &mut col);
            let mut s = String::new();
            let mut closed = false;
            while i < n {
                let c = chars[i];
                if c == '"' {
                    advance(1, &mut i, &mut line, &mut col);
                    closed = true;
                    break;
                }
                if c == '\\' {
                    advance(1, &mut i, &mut line, &mut col);
                    if i >= n {
                        return Err(LexError {
                            message: "Unterminated escape sequence".into(),
                            line: sln,
                            col: scol,
                        });
                    }
                    let esc = chars[i];
                    let mapped = match esc {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        '"' => '"',
                        '\\' => '\\',
                        other => other,
                    };
                    s.push(mapped);
                    advance(1, &mut i, &mut line, &mut col);
                } else if c == '\n' {
                    return Err(LexError {
                        message: "Unterminated string literal".into(),
                        line: sln,
                        col: scol,
                    });
                } else {
                    s.push(c);
                    advance(1, &mut i, &mut line, &mut col);
                }
            }
            if !closed {
                return Err(LexError {
                    message: "Unterminated string literal".into(),
                    line: sln,
                    col: scol,
                });
            }
            tokens.push(Token {
                kind: TokenKind::Str,
                value: s,
                line: sln,
                col: scol,
            });
            continue;
        }

        // @directive
        if ch == '@' {
            let mut j = i + 1;
            while j < n && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            if j == i + 1 {
                return Err(LexError {
                    message: "Expected directive name after '@'".into(),
                    line: sln,
                    col: scol,
                });
            }
            let val: String = chars[i..j].iter().collect();
            tokens.push(Token {
                kind: TokenKind::Directive,
                value: val,
                line: sln,
                col: scol,
            });
            advance(j - i, &mut i, &mut line, &mut col);
            continue;
        }

        // Numbers & size literals
        if ch.is_ascii_digit() {
            let mut j = i;
            if j + 1 < n && chars[j] == '0' && (chars[j + 1] == 'x' || chars[j + 1] == 'X') {
                j += 2;
                while j < n && (chars[j].is_ascii_hexdigit() || chars[j] == '_') {
                    j += 1;
                }
                let raw: String = chars[i..j].iter().filter(|&&c| c != '_').collect();
                tokens.push(Token {
                    kind: TokenKind::Int,
                    value: raw,
                    line: sln,
                    col: scol,
                });
                advance(j - i, &mut i, &mut line, &mut col);
                continue;
            }

            let mut is_float = false;
            while j < n && (chars[j].is_ascii_digit() || chars[j] == '_') {
                j += 1;
            }
            if j < n && chars[j] == '.' && !(j + 1 < n && chars[j + 1] == '.') {
                if j + 1 < n && chars[j + 1].is_ascii_digit() {
                    is_float = true;
                    j += 1;
                    while j < n && (chars[j].is_ascii_digit() || chars[j] == '_') {
                        j += 1;
                    }
                }
            }
            if j < n && (chars[j] == 'e' || chars[j] == 'E') {
                is_float = true;
                j += 1;
                if j < n && (chars[j] == '+' || chars[j] == '-') {
                    j += 1;
                }
                while j < n && chars[j].is_ascii_digit() {
                    j += 1;
                }
            }

            let mut is_size = false;
            let rem: String = chars[j..].iter().take(4).collect();
            let rem_upper = rem.to_ascii_uppercase();
            for &suf in SIZE_SUFFIXES {
                if rem_upper.starts_with(suf) {
                    let after = j + suf.len();
                    if after >= n || (!chars[after].is_ascii_alphanumeric() && chars[after] != '_') {
                        j = after;
                        is_size = true;
                        break;
                    }
                }
            }

            let raw: String = chars[i..j].iter().filter(|&&c| c != '_').collect();
            let kind = if is_size {
                TokenKind::Size
            } else if is_float {
                TokenKind::Float
            } else {
                TokenKind::Int
            };
            tokens.push(Token {
                kind,
                value: raw,
                line: sln,
                col: scol,
            });
            advance(j - i, &mut i, &mut line, &mut col);
            continue;
        }

        // Identifiers / Keywords
        if ch.is_ascii_alphabetic() || ch == '_' {
            let mut j = i + 1;
            while j < n && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            let word: String = chars[i..j].iter().collect();
            let kind = if is_keyword(&word) {
                TokenKind::Kw
            } else {
                TokenKind::Ident
            };
            tokens.push(Token {
                kind,
                value: word,
                line: sln,
                col: scol,
            });
            advance(j - i, &mut i, &mut line, &mut col);
            continue;
        }

        // Two-character tokens
        if i + 1 < n {
            let two = [chars[i], chars[i + 1]];
            let kind_opt = match two {
                ['.', '.'] => Some((TokenKind::DotDot, "..")),
                ['-', '>'] => Some((TokenKind::Arrow, "->")),
                ['=', '>'] => Some((TokenKind::FatArrow, "=>")),
                ['|', '>'] => Some((TokenKind::PipeGt, "|>")),
                ['=', '='] => Some((TokenKind::EqEq, "==")),
                ['!', '='] => Some((TokenKind::Neq, "!=")),
                ['<', '='] => Some((TokenKind::Le, "<=")),
                ['>', '='] => Some((TokenKind::Ge, ">=")),
                ['&', '&'] => Some((TokenKind::And, "&&")),
                ['|', '|'] => Some((TokenKind::Or, "||")),
                ['+', '='] => Some((TokenKind::PlusEq, "+=")),
                ['-', '='] => Some((TokenKind::MinusEq, "-=")),
                ['*', '='] => Some((TokenKind::StarEq, "*=")),
                ['/', '='] => Some((TokenKind::SlashEq, "/=")),
                _ => None,
            };
            if let Some((kind, s)) = kind_opt {
                tokens.push(Token {
                    kind,
                    value: s.into(),
                    line: sln,
                    col: scol,
                });
                advance(2, &mut i, &mut line, &mut col);
                continue;
            }
        }

        // Single-character tokens
        let one_opt = match ch {
            '{' => Some(TokenKind::LBrace),
            '}' => Some(TokenKind::RBrace),
            '(' => Some(TokenKind::LParen),
            ')' => Some(TokenKind::RParen),
            '[' => Some(TokenKind::LBracket),
            ']' => Some(TokenKind::RBracket),
            ',' => Some(TokenKind::Comma),
            ':' => Some(TokenKind::Colon),
            ';' => Some(TokenKind::Semi),
            '.' => Some(TokenKind::Dot),
            '+' => Some(TokenKind::Plus),
            '-' => Some(TokenKind::Minus),
            '*' => Some(TokenKind::Star),
            '/' => Some(TokenKind::Slash),
            '%' => Some(TokenKind::Percent),
            '=' => Some(TokenKind::Eq),
            '<' => Some(TokenKind::Lt),
            '>' => Some(TokenKind::Gt),
            '!' => Some(TokenKind::Bang),
            '?' => Some(TokenKind::Question),
            _ => None,
        };
        if let Some(kind) = one_opt {
            tokens.push(Token {
                kind,
                value: ch.to_string(),
                line: sln,
                col: scol,
            });
            advance(1, &mut i, &mut line, &mut col);
            continue;
        }

        return Err(LexError {
            message: format!("Unexpected character {:?}", ch),
            line: sln,
            col: scol,
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        value: String::new(),
        line,
        col,
    });
    Ok(tokens)
}
