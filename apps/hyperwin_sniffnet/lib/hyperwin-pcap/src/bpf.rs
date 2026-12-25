//! Pure-Rust BPF subset compiler & evaluator for native Windows / offline captures.
//! Supports: `tcp`, `udp`, `icmp`, `icmp6`, `arp`, `ip`, `ip6`,
//! `[src|dst] port N`, `[src|dst] portrange A-B`, `[src|dst] host <ip>`,
//! `[src|dst] net <cidr>`, `less N`, `greater N`, `and`/`&&`, `or`/`||`,
//! `not`/`!`, and parentheses `(...)`.

use crate::types::{Error, Linktype};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

#[derive(Clone, Debug)]
enum Dir {
    Any,
    Src,
    Dst,
}

#[derive(Clone, Debug)]
enum Atom {
    Proto(ProtoKind),
    Port(Dir, u16),
    PortRange(Dir, u16, u16),
    Host(Dir, IpAddr),
    Net(Dir, IpAddr, u8),
    Less(usize),
    Greater(usize),
}

#[derive(Clone, Copy, Debug)]
enum ProtoKind {
    Ip,
    Ip6,
    Arp,
    Tcp,
    Udp,
    Icmp,
    Icmp6,
}

#[derive(Clone, Debug)]
enum Expr {
    True,
    Atom(Atom),
    Not(Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
}

/// Compiled BPF expression.
#[derive(Clone, Debug)]
pub struct BpfFilter {
    expr: Expr,
}

impl BpfFilter {
    pub fn compile(filter: &str) -> Result<Self, Error> {
        let trimmed = filter.trim();
        if trimmed.is_empty() {
            return Ok(Self { expr: Expr::True });
        }
        let tokens = tokenize(trimmed)?;
        let mut p = Parser { toks: &tokens, pos: 0 };
        let expr = p.parse_or()?;
        if p.pos != p.toks.len() {
            return Err(Error::PcapError(format!(
                "BPF syntax error near '{}'",
                p.toks[p.pos]
            )));
        }
        Ok(Self { expr })
    }

    pub fn matches(&self, data: &[u8], orig_len: usize, link: Linktype) -> bool {
        if matches!(self.expr, Expr::True) {
            return true;
        }
        let meta = parse_meta(data, orig_len, link);
        eval(&self.expr, &meta)
    }
}

struct PktMeta {
    len: usize,
    is_ip4: bool,
    is_ip6: bool,
    is_arp: bool,
    l4_proto: u8,
    src_ip: Option<IpAddr>,
    dst_ip: Option<IpAddr>,
    src_port: Option<u16>,
    dst_port: Option<u16>,
}

fn parse_meta(data: &[u8], orig_len: usize, link: Linktype) -> PktMeta {
    let mut m = PktMeta {
        len: orig_len.max(data.len()),
        is_ip4: false,
        is_ip6: false,
        is_arp: false,
        l4_proto: 0,
        src_ip: None,
        dst_ip: None,
        src_port: None,
        dst_port: None,
    };
    let (l3, force_et): (&[u8], Option<u16>) = match link.0 {
        1 => {
            if data.len() < 14 {
                return m;
            }
            let mut et = u16::from_be_bytes([data[12], data[13]]);
            let mut off = 14;
            while (et == 0x8100 || et == 0x88A8) && data.len() >= off + 4 {
                et = u16::from_be_bytes([data[off + 2], data[off + 3]]);
                off += 4;
            }
            (&data[off..], Some(et))
        }
        0 | 108 => {
            if data.len() < 4 {
                return m;
            }
            (&data[4..], None)
        }
        113 => {
            if data.len() < 16 {
                return m;
            }
            let et = u16::from_be_bytes([data[14], data[15]]);
            (&data[16..], Some(et))
        }
        276 => {
            if data.len() < 20 {
                return m;
            }
            let et = u16::from_be_bytes([data[0], data[1]]);
            (&data[20..], Some(et))
        }
        12 | 101 | 228 | 229 => (data, None),
        _ => {
            if data.len() >= 14 {
                let et = u16::from_be_bytes([data[12], data[13]]);
                (&data[14..], Some(et))
            } else {
                (data, None)
            }
        }
    };

    if force_et == Some(0x0806) {
        m.is_arp = true;
        return m;
    }
    if l3.is_empty() {
        return m;
    }
    let ver = l3[0] >> 4;
    if ver == 4 && l3.len() >= 20 {
        m.is_ip4 = true;
        let ihl = ((l3[0] & 0x0F) as usize) * 4;
        if ihl < 20 || l3.len() < ihl {
            return m;
        }
        m.l4_proto = l3[9];
        m.src_ip = Some(IpAddr::V4(Ipv4Addr::new(l3[12], l3[13], l3[14], l3[15])));
        m.dst_ip = Some(IpAddr::V4(Ipv4Addr::new(l3[16], l3[17], l3[18], l3[19])));
        let l4 = &l3[ihl..];
        if (m.l4_proto == 6 || m.l4_proto == 17) && l4.len() >= 4 {
            m.src_port = Some(u16::from_be_bytes([l4[0], l4[1]]));
            m.dst_port = Some(u16::from_be_bytes([l4[2], l4[3]]));
        }
    } else if ver == 6 && l3.len() >= 40 {
        m.is_ip6 = true;
        m.l4_proto = l3[6];
        let mut s = [0u8; 16];
        let mut d = [0u8; 16];
        s.copy_from_slice(&l3[8..24]);
        d.copy_from_slice(&l3[24..40]);
        m.src_ip = Some(IpAddr::V6(Ipv6Addr::from(s)));
        m.dst_ip = Some(IpAddr::V6(Ipv6Addr::from(d)));
        let l4 = &l3[40..];
        if (m.l4_proto == 6 || m.l4_proto == 17) && l4.len() >= 4 {
            m.src_port = Some(u16::from_be_bytes([l4[0], l4[1]]));
            m.dst_port = Some(u16::from_be_bytes([l4[2], l4[3]]));
        }
    }
    m
}

fn eval(expr: &Expr, m: &PktMeta) -> bool {
    match expr {
        Expr::True => true,
        Expr::Not(inner) => !eval(inner, m),
        Expr::And(a, b) => eval(a, m) && eval(b, m),
        Expr::Or(a, b) => eval(a, m) || eval(b, m),
        Expr::Atom(atom) => match atom {
            Atom::Proto(ProtoKind::Ip) => m.is_ip4,
            Atom::Proto(ProtoKind::Ip6) => m.is_ip6,
            Atom::Proto(ProtoKind::Arp) => m.is_arp,
            Atom::Proto(ProtoKind::Tcp) => m.l4_proto == 6,
            Atom::Proto(ProtoKind::Udp) => m.l4_proto == 17,
            Atom::Proto(ProtoKind::Icmp) => m.l4_proto == 1,
            Atom::Proto(ProtoKind::Icmp6) => m.l4_proto == 58,
            Atom::Port(dir, p) => match_port(dir, *p, *p, m),
            Atom::PortRange(dir, a, b) => match_port(dir, *a, *b, m),
            Atom::Host(dir, ip) => match_ip(dir, |cand| cand == *ip, m),
            Atom::Net(dir, net, prefix) => match_ip(dir, |cand| ip_in_cidr(cand, *net, *prefix), m),
            Atom::Less(n) => m.len <= *n,
            Atom::Greater(n) => m.len >= *n,
        },
    }
}

fn match_port(dir: &Dir, lo: u16, hi: u16, m: &PktMeta) -> bool {
    let in_rng = |opt: Option<u16>| opt.is_some_and(|p| p >= lo && p <= hi);
    match dir {
        Dir::Src => in_rng(m.src_port),
        Dir::Dst => in_rng(m.dst_port),
        Dir::Any => in_rng(m.src_port) || in_rng(m.dst_port),
    }
}

fn match_ip<F: Fn(IpAddr) -> bool>(dir: &Dir, pred: F, m: &PktMeta) -> bool {
    match dir {
        Dir::Src => m.src_ip.is_some_and(pred),
        Dir::Dst => m.dst_ip.is_some_and(pred),
        Dir::Any => m.src_ip.is_some_and(&pred) || m.dst_ip.is_some_and(pred),
    }
}

fn ip_in_cidr(ip: IpAddr, net: IpAddr, prefix: u8) -> bool {
    match (ip, net) {
        (IpAddr::V4(a), IpAddr::V4(b)) => {
            if prefix == 0 {
                return true;
            }
            if prefix >= 32 {
                return a == b;
            }
            let mask = u32::MAX << (32 - prefix);
            (u32::from(a) & mask) == (u32::from(b) & mask)
        }
        (IpAddr::V6(a), IpAddr::V6(b)) => {
            if prefix == 0 {
                return true;
            }
            if prefix >= 128 {
                return a == b;
            }
            let mask = u128::MAX << (128 - prefix);
            (u128::from(a) & mask) == (u128::from(b) & mask)
        }
        _ => false,
    }
}

fn tokenize(s: &str) -> Result<Vec<String>, Error> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            i += 1;
        } else if ch == '(' || ch == ')' || ch == '!' {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(ch.to_string());
            i += 1;
        } else if i + 1 < bytes.len()
            && ((ch == '&' && bytes[i + 1] == b'&') || (ch == '|' && bytes[i + 1] == b'|'))
        {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(format!("{ch}{ch}"));
            i += 2;
        } else {
            cur.push(ch);
            i += 1;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

struct Parser<'a> {
    toks: &'a [String],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a str> {
        self.toks.get(self.pos).map(String::as_str)
    }
    fn next(&mut self) -> Option<&'a str> {
        let t = self.peek()?;
        self.pos += 1;
        Some(t)
    }
    fn parse_or(&mut self) -> Result<Expr, Error> {
        let mut left = self.parse_and()?;
        while matches!(self.peek(), Some(t) if t.eq_ignore_ascii_case("or") || t == "||") {
            self.next();
            let right = self.parse_and()?;
            left = Expr::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_and(&mut self) -> Result<Expr, Error> {
        let mut left = self.parse_unary()?;
        while let Some(t) = self.peek() {
            if t.eq_ignore_ascii_case("and") || t == "&&" {
                self.next();
                let right = self.parse_unary()?;
                left = Expr::And(Box::new(left), Box::new(right));
            } else if t == ")" || t.eq_ignore_ascii_case("or") || t == "||" {
                break;
            } else {
                // BPF allows implicit AND between adjacent terms (e.g., `tcp port 443`).
                let right = self.parse_unary()?;
                left = Expr::And(Box::new(left), Box::new(right));
            }
        }
        Ok(left)
    }
    fn parse_unary(&mut self) -> Result<Expr, Error> {
        if matches!(self.peek(), Some(t) if t.eq_ignore_ascii_case("not") || t == "!") {
            self.next();
            return Ok(Expr::Not(Box::new(self.parse_unary()?)));
        }
        if self.peek() == Some("(") {
            self.next();
            let inner = self.parse_or()?;
            if self.next() != Some(")") {
                return Err(Error::PcapError("unmatched '(' in BPF filter".into()));
            }
            return Ok(inner);
        }
        self.parse_atom()
    }
    fn parse_atom(&mut self) -> Result<Expr, Error> {
        let mut dir = Dir::Any;
        let first = self
            .next()
            .ok_or_else(|| Error::PcapError("unexpected end of BPF filter".into()))?;
        let tok = if first.eq_ignore_ascii_case("src") {
            dir = Dir::Src;
            if let Some(next_t) = self.peek() {
                if next_t.eq_ignore_ascii_case("port")
                    || next_t.eq_ignore_ascii_case("portrange")
                    || next_t.eq_ignore_ascii_case("host")
                    || next_t.eq_ignore_ascii_case("net")
                {
                    self.next().unwrap_or(first)
                } else {
                    "host"
                }
            } else {
                return Err(Error::PcapError("missing operand after 'src'".into()));
            }
        } else if first.eq_ignore_ascii_case("dst") {
            dir = Dir::Dst;
            if let Some(next_t) = self.peek() {
                if next_t.eq_ignore_ascii_case("port")
                    || next_t.eq_ignore_ascii_case("portrange")
                    || next_t.eq_ignore_ascii_case("host")
                    || next_t.eq_ignore_ascii_case("net")
                {
                    self.next().unwrap_or(first)
                } else {
                    "host"
                }
            } else {
                return Err(Error::PcapError("missing operand after 'dst'".into()));
            }
        } else {
            first
        };

        let lower = tok.to_ascii_lowercase();
        let atom = match lower.as_str() {
            "ip" => Atom::Proto(ProtoKind::Ip),
            "ip6" => Atom::Proto(ProtoKind::Ip6),
            "arp" => Atom::Proto(ProtoKind::Arp),
            "tcp" => Atom::Proto(ProtoKind::Tcp),
            "udp" => Atom::Proto(ProtoKind::Udp),
            "icmp" => Atom::Proto(ProtoKind::Icmp),
            "icmp6" => Atom::Proto(ProtoKind::Icmp6),
            "less" => {
                let n = self.parse_usize("less")?;
                Atom::Less(n)
            }
            "greater" => {
                let n = self.parse_usize("greater")?;
                Atom::Greater(n)
            }
            "port" => {
                let v = self
                    .next()
                    .ok_or_else(|| Error::PcapError("missing port number".into()))?;
                let p = v
                    .parse::<u16>()
                    .map_err(|_| Error::PcapError(format!("invalid port '{v}'")))?;
                Atom::Port(dir, p)
            }
            "portrange" => {
                let v = self
                    .next()
                    .ok_or_else(|| Error::PcapError("missing portrange".into()))?;
                let (a, b) = v
                    .split_once('-')
                    .ok_or_else(|| Error::PcapError(format!("invalid portrange '{v}'")))?;
                let lo = a
                    .parse::<u16>()
                    .map_err(|_| Error::PcapError(format!("invalid port '{a}'")))?;
                let hi = b
                    .parse::<u16>()
                    .map_err(|_| Error::PcapError(format!("invalid port '{b}'")))?;
                Atom::PortRange(dir, lo.min(hi), lo.max(hi))
            }
            "host" => {
                let v = self
                    .next()
                    .ok_or_else(|| Error::PcapError("missing host address".into()))?;
                let ip = v
                    .parse::<IpAddr>()
                    .map_err(|_| Error::PcapError(format!("invalid host IP '{v}'")))?;
                Atom::Host(dir, ip)
            }
            "net" => {
                let v = self
                    .next()
                    .ok_or_else(|| Error::PcapError("missing net CIDR".into()))?;
                let (ip_s, pfx_s) = v
                    .split_once('/')
                    .ok_or_else(|| Error::PcapError(format!("invalid CIDR '{v}'")))?;
                let ip = ip_s
                    .parse::<IpAddr>()
                    .map_err(|_| Error::PcapError(format!("invalid net IP '{ip_s}'")))?;
                let pfx = pfx_s
                    .parse::<u8>()
                    .map_err(|_| Error::PcapError(format!("invalid prefix '{pfx_s}'")))?;
                Atom::Net(dir, ip, pfx)
            }
            _ => {
                return Err(Error::PcapError(format!(
                    "unsupported or invalid BPF expression '{tok}'"
                )));
            }
        };
        Ok(Expr::Atom(atom))
    }

    fn parse_usize(&mut self, kw: &str) -> Result<usize, Error> {
        let v = self
            .next()
            .ok_or_else(|| Error::PcapError(format!("missing length after '{kw}'")))?;
        v.parse::<usize>()
            .map_err(|_| Error::PcapError(format!("invalid length '{v}'")))
    }
}
