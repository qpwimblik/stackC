//! Runtime Value & Dual-Stack Container Types for the stackC VM.

use std::fmt;

use crate::telemetry::{CacheSlotInfo, MemSlotInfo};

#[derive(Debug, Clone)]
pub struct StackList {
    pub capacity: usize,
    pub data: Vec<Value>,
}

impl StackList {
    pub fn new(capacity: usize, items: Vec<Value>) -> Self {
        let cap = capacity.max(items.len()).max(1);
        Self { capacity: cap, data: items }
    }

    pub fn push(&mut self, val: Value) {
        if self.data.len() >= self.capacity {
            self.capacity = (self.capacity * 2).max(self.data.len() + 1);
        }
        self.data.push(val);
    }

    pub fn pop(&mut self) -> Result<Value, String> {
        self.data.pop().ok_or_else(|| "pop() on empty stack list".into())
    }

    pub fn extend(&mut self, items: Vec<Value>) {
        if self.data.len() + items.len() > self.capacity {
            self.capacity = (self.capacity * 2).max(self.data.len() + items.len());
        }
        self.data.extend(items);
    }

    pub fn clear_slice(&mut self, start: usize, end: usize) {
        let e = end.min(self.data.len());
        if start < e {
            self.data.drain(start..e);
        }
    }

    pub fn clear_tail(&mut self, count: usize) {
        let keep = self.data.len().saturating_sub(count);
        self.data.truncate(keep);
    }

    pub fn clear_head(&mut self, count: usize) {
        let k = count.min(self.data.len());
        self.data.drain(0..k);
    }

    pub fn clear_keep(&mut self, keep_count: usize) {
        if keep_count < self.data.len() {
            self.data.truncate(keep_count);
        }
    }
}

#[derive(Debug, Clone)]
pub struct StackMat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

pub const MAX_STACK_ALLOC_BYTES: usize = 256 * 1024 * 1024;

impl StackMat {
    pub fn new(rows: usize, cols: usize, fill: f64) -> Self {
        let r = rows.max(1);
        let c = cols.max(1);
        let n = r.checked_mul(c).unwrap_or(0);
        Self {
            rows: if n == 0 { 1 } else { r },
            cols: if n == 0 { 1 } else { c },
            data: vec![fill; n.max(1)],
        }
    }

    pub fn try_new(rows: usize, cols: usize, fill: f64, max_bytes: usize) -> Result<Self, String> {
        let r = rows.max(1);
        let c = cols.max(1);
        let elems = r.checked_mul(c).ok_or_else(|| "Matrix dimensions overflow usize".to_string())?;
        let bytes = elems.checked_mul(std::mem::size_of::<f64>()).ok_or_else(|| "Matrix byte size overflow".to_string())?;
        if bytes > max_bytes {
            return Err(format!("Matrix allocation ({bytes} bytes) exceeds limit ({max_bytes} bytes)"));
        }
        Ok(Self {
            rows: r,
            cols: c,
            data: vec![fill; elems],
        })
    }
}

#[derive(Debug, Clone)]
pub struct StackImg {
    pub width: usize,
    pub height: usize,
    pub y_offset: usize,
    pub band_height: usize,
    pub pixels: Vec<u8>,
}

impl StackImg {
    pub fn new(width: usize, height: usize) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let bytes = w.checked_mul(h).and_then(|v| v.checked_mul(4)).unwrap_or(4);
        Self {
            width: if bytes == 4 && (w != 1 || h != 1) { 1 } else { w },
            height: if bytes == 4 && (w != 1 || h != 1) { 1 } else { h },
            y_offset: 0,
            band_height: if bytes == 4 && (w != 1 || h != 1) { 1 } else { h },
            pixels: vec![0; bytes],
        }
    }

    pub fn try_new(width: usize, height: usize, max_bytes: usize) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let bytes = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "Image dimensions overflow usize".to_string())?;
        if bytes > max_bytes {
            return Err(format!("Image allocation ({bytes} bytes) exceeds limit ({max_bytes} bytes)"));
        }
        Ok(Self {
            width: w,
            height: h,
            y_offset: 0,
            band_height: h,
            pixels: vec![0; bytes],
        })
    }

    pub fn new_band(width: usize, height: usize, y_offset: usize, band_height: usize) -> Self {
        Self {
            width,
            height,
            y_offset,
            band_height,
            pixels: vec![0; width * band_height * 4],
        }
    }

    #[inline]
    pub fn set(&mut self, x: i64, y: i64, c: [f64; 4]) {
        if x < 0 || y < 0 {
            return;
        }
        let ux = x as usize;
        let uy = y as usize;
        if ux >= self.width || uy < self.y_offset || uy >= self.y_offset + self.band_height {
            return;
        }
        let idx = ((uy - self.y_offset) * self.width + ux) * 4;
        self.pixels[idx] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        self.pixels[idx + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        self.pixels[idx + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        self.pixels[idx + 3] = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }

    #[inline]
    pub fn get(&self, x: i64, y: i64) -> [f64; 4] {
        if x < 0 || y < 0 {
            return [0.0; 4];
        }
        let ux = x as usize;
        let uy = y as usize;
        if ux >= self.width || uy < self.y_offset || uy >= self.y_offset + self.band_height {
            return [0.0; 4];
        }
        let idx = ((uy - self.y_offset) * self.width + ux) * 4;
        [
            self.pixels[idx] as f64 / 255.0,
            self.pixels[idx + 1] as f64 / 255.0,
            self.pixels[idx + 2] as f64 / 255.0,
            self.pixels[idx + 3] as f64 / 255.0,
        ]
    }

    pub fn clear_img(&mut self, c: [f64; 4]) {
        let r = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let g = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let b = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let a = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        for px in self.pixels.chunks_exact_mut(4) {
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = a;
        }
    }

    pub fn save_bmp(&self, path: &str) -> Result<(), String> {
        let w = self.width;
        let h = self.height;
        let needed = w
            .checked_mul(h)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "BMP dimensions overflow".to_string())?;
        if self.pixels.len() < needed {
            return Err(format!("Cannot save BMP: image buffer too small ({} < {needed} bytes; band image?)", self.pixels.len()));
        }
        let row_bytes = w * 3;
        let pad = (4 - (row_bytes % 4)) % 4;
        let pixel_data_size = (row_bytes + pad) * h;
        let file_size = 54 + pixel_data_size;
        let mut buf = Vec::with_capacity(file_size);
        buf.extend_from_slice(b"BM");
        buf.extend_from_slice(&(file_size as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&54u32.to_le_bytes());
        buf.extend_from_slice(&40u32.to_le_bytes());
        buf.extend_from_slice(&(w as i32).to_le_bytes());
        buf.extend_from_slice(&(h as i32).to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&24u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(pixel_data_size as u32).to_le_bytes());
        buf.extend_from_slice(&2835u32.to_le_bytes());
        buf.extend_from_slice(&2835u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        for y in (0..h).rev() {
            for x in 0..w {
                let i = (y * w + x) * 4;
                buf.push(self.pixels[i + 2]);
                buf.push(self.pixels[i + 1]);
                buf.push(self.pixels[i]);
            }
            for _ in 0..pad {
                buf.push(0);
            }
        }
        std::fs::write(path, buf).map_err(|e| format!("Failed to write BMP '{}': {}", path, e))
    }

    pub fn save_ppm(&self, path: &str) -> Result<(), String> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.reserve(self.width * self.height * 3);
        for px in self.pixels.chunks_exact(4) {
            out.push(px[0]);
            out.push(px[1]);
            out.push(px[2]);
        }
        std::fs::write(path, out).map_err(|e| format!("Failed to write PPM '{}': {}", path, e))
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Box<StackList>),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Vec4([f64; 4]),
    Quat([f64; 4]),
    Rgba([f64; 4]),
    Mat(Box<StackMat>),
    Img(Box<StackImg>),
    Void,
}

impl Value {
    pub fn as_f64(&self) -> f64 {
        match self {
            Value::Int(i) => *i as f64,
            Value::Float(f) => *f,
            Value::Bool(b) => if *b { 1.0 } else { 0.0 },
            _ => 0.0,
        }
    }

    pub fn as_i64(&self) -> i64 {
        match self {
            Value::Int(i) => *i,
            Value::Float(f) => *f as i64,
            Value::Bool(b) => if *b { 1 } else { 0 },
            _ => 0,
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.data.is_empty(),
            _ => false,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Int(i) => write!(f, "{}", i),
            Value::Float(v) => {
                if v.fract() == 0.0 {
                    write!(f, "{:.1}", v)
                } else {
                    write!(f, "{}", v)
                }
            }
            Value::Bool(b) => write!(f, "{}", b),
            Value::Str(s) => write!(f, "{}", s),
            Value::List(l) => {
                f.write_str("[")?;
                for (i, x) in l.data.iter().enumerate() {
                    if i > 0 { f.write_str(", ")?; }
                    write!(f, "{}", x)?;
                }
                f.write_str("]")
            }
            Value::Vec2(v) => write!(f, "vec2({}, {})", v[0], v[1]),
            Value::Vec3(v) => write!(f, "vec3({}, {}, {})", v[0], v[1], v[2]),
            Value::Vec4(v) => write!(f, "vec({}, {}, {}, {})", v[0], v[1], v[2], v[3]),
            Value::Quat(q) => write!(f, "quat({}, {}, {}, {})", q[0], q[1], q[2], q[3]),
            Value::Rgba(c) => write!(f, "rgba({}, {}, {}, {})", c[0], c[1], c[2], c[3]),
            Value::Mat(m) => write!(f, "mat({}x{})", m.rows, m.cols),
            Value::Img(g) => write!(f, "img({}x{})", g.width, g.height),
            Value::Void => write!(f, "void"),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RuntimeVar {
    pub(crate) name: String,
    pub(crate) ptype: String,
    pub(crate) value: Value,
    pub(crate) mem_bytes: usize,
    pub(crate) cache_bytes: usize,
    pub(crate) in_cache: bool,
    pub(crate) cache_slot: Option<usize>,
    pub(crate) stack_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub ok: bool,
    pub stdout: String,
    pub return_value: Value,
    pub mem_peak: usize,
    pub cache_peak: usize,
    pub call_peak: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub clear_events: usize,
    pub region_wipes: usize,
    pub par_lanes_executed: usize,
    pub elapsed_ms: f64,
    pub final_mem_map: Vec<MemSlotInfo>,
    pub final_cache_map: Vec<CacheSlotInfo>,
    pub last_framebuffer: Option<(usize, usize, Vec<u8>)>,
    pub error: Option<String>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct VmStats {
    pub(crate) mem_peak: usize,
    pub(crate) cache_peak: usize,
    pub(crate) call_peak: usize,
    pub(crate) cache_hits: usize,
    pub(crate) cache_misses: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct VmStackReflect {
    pub(crate) name: String,
    pub(crate) gc_mode: String,
    pub(crate) cap_bytes: usize,
    pub(crate) live_bytes: usize,
    pub(crate) peak_bytes: usize,
    pub(crate) reclaimed_bytes: usize,
    pub(crate) reclaim_count: usize,
    pub(crate) live_slots: usize,
}
