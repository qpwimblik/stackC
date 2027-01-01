#[derive(Clone, Debug)]
struct ScList {
    data: Vec<f64>,
    cap: usize,
}
impl ScList {
    #[inline(always)]
    fn new(cap: usize, mut items: Vec<f64>) -> Self {
        let c = cap.max(items.len()).max(1);
        if items.capacity() < c { items.reserve(c - items.len()); }
        Self { data: items, cap: c }
    }
    #[inline(always)]
    fn push(&mut self, v: f64) { if self.data.len() >= self.cap { self.cap = (self.cap * 2).max(self.data.len() + 1); } self.data.push(v); }
    #[inline(always)]
    fn pop(&mut self) -> f64 { self.data.pop().unwrap_or(0.0) }
    #[inline(always)]
    fn extend(&mut self, other: &ScList) { self.data.extend_from_slice(&other.data); }
    #[inline(always)]
    fn len(&self) -> i64 { self.data.len() as i64 }
    #[inline(always)]
    fn cap(&self) -> i64 { self.cap as i64 }
    #[inline(always)]
    fn clear(&mut self) { self.data.clear(); }
    fn clear_slice(&mut self, s: usize, e: usize) {
        let e = e.min(self.data.len());
        if s < e { self.data.drain(s..e); }
    }
    fn clear_tail(&mut self, k: usize) { let n = self.data.len().saturating_sub(k); self.data.truncate(n); }
    fn clear_head(&mut self, k: usize) { let k = k.min(self.data.len()); self.data.drain(0..k); }
    fn clear_keep(&mut self, k: usize) { if k < self.data.len() { self.data.truncate(k); } }
}
impl fmt::Display for ScList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts: Vec<String> = self.data.iter().map(|v| format!("{}", v)).collect();
        write!(f, "[{}]", parts.join(", "))
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct ScVec2([f64; 2]);
impl ScVec2 {
    #[inline(always)] fn new(x: f64, y: f64) -> Self { Self([x, y]) }
    #[inline(always)] fn splat(v: f64) -> Self { Self([v, v]) }
}
impl Add for ScVec2 { type Output = Self; #[inline(always)] fn add(self, o: Self) -> Self { Self([self.0[0]+o.0[0], self.0[1]+o.0[1]]) } }
impl Sub for ScVec2 { type Output = Self; #[inline(always)] fn sub(self, o: Self) -> Self { Self([self.0[0]-o.0[0], self.0[1]-o.0[1]]) } }
impl Mul for ScVec2 { type Output = Self; #[inline(always)] fn mul(self, o: Self) -> Self { Self([self.0[0]*o.0[0], self.0[1]*o.0[1]]) } }
impl Div for ScVec2 { type Output = Self; #[inline(always)] fn div(self, o: Self) -> Self { Self([self.0[0]/o.0[0], self.0[1]/o.0[1]]) } }
impl Add<f64> for ScVec2 { type Output = Self; #[inline(always)] fn add(self, s: f64) -> Self { Self([self.0[0]+s, self.0[1]+s]) } }
impl Sub<f64> for ScVec2 { type Output = Self; #[inline(always)] fn sub(self, s: f64) -> Self { Self([self.0[0]-s, self.0[1]-s]) } }
impl Mul<f64> for ScVec2 { type Output = Self; #[inline(always)] fn mul(self, s: f64) -> Self { Self([self.0[0]*s, self.0[1]*s]) } }
impl Div<f64> for ScVec2 { type Output = Self; #[inline(always)] fn div(self, s: f64) -> Self { Self([self.0[0]/s, self.0[1]/s]) } }
impl Add<ScVec2> for f64 { type Output = ScVec2; #[inline(always)] fn add(self, v: ScVec2) -> ScVec2 { ScVec2([self+v.0[0], self+v.0[1]]) } }
impl Sub<ScVec2> for f64 { type Output = ScVec2; #[inline(always)] fn sub(self, v: ScVec2) -> ScVec2 { ScVec2([self-v.0[0], self-v.0[1]]) } }
impl Mul<ScVec2> for f64 { type Output = ScVec2; #[inline(always)] fn mul(self, v: ScVec2) -> ScVec2 { ScVec2([self*v.0[0], self*v.0[1]]) } }
impl Neg for ScVec2 { type Output = Self; #[inline(always)] fn neg(self) -> Self { Self([-self.0[0], -self.0[1]]) } }
impl std::ops::AddAssign for ScVec2 { #[inline(always)] fn add_assign(&mut self, o: Self) { self.0[0] += o.0[0]; self.0[1] += o.0[1]; } }
impl std::ops::SubAssign for ScVec2 { #[inline(always)] fn sub_assign(&mut self, o: Self) { self.0[0] -= o.0[0]; self.0[1] -= o.0[1]; } }
impl std::ops::MulAssign<f64> for ScVec2 { #[inline(always)] fn mul_assign(&mut self, s: f64) { self.0[0] *= s; self.0[1] *= s; } }
impl std::ops::DivAssign<f64> for ScVec2 { #[inline(always)] fn div_assign(&mut self, s: f64) { self.0[0] /= s; self.0[1] /= s; } }
impl fmt::Display for ScVec2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "vec2({}, {})", self.0[0], self.0[1]) }
}

#[derive(Clone, Copy, Debug)]
struct ScVec3([f64; 3]);
impl ScVec3 {
    #[inline(always)] fn new(x: f64, y: f64, z: f64) -> Self { Self([x, y, z]) }
    #[inline(always)] fn splat(v: f64) -> Self { Self([v, v, v]) }
}
impl Add for ScVec3 { type Output = Self; #[inline(always)] fn add(self, o: Self) -> Self { Self([self.0[0]+o.0[0], self.0[1]+o.0[1], self.0[2]+o.0[2]]) } }
impl Sub for ScVec3 { type Output = Self; #[inline(always)] fn sub(self, o: Self) -> Self { Self([self.0[0]-o.0[0], self.0[1]-o.0[1], self.0[2]-o.0[2]]) } }
impl Mul for ScVec3 { type Output = Self; #[inline(always)] fn mul(self, o: Self) -> Self { Self([self.0[0]*o.0[0], self.0[1]*o.0[1], self.0[2]*o.0[2]]) } }
impl Div for ScVec3 { type Output = Self; #[inline(always)] fn div(self, o: Self) -> Self { Self([self.0[0]/o.0[0], self.0[1]/o.0[1], self.0[2]/o.0[2]]) } }
impl Add<f64> for ScVec3 { type Output = Self; #[inline(always)] fn add(self, s: f64) -> Self { Self([self.0[0]+s, self.0[1]+s, self.0[2]+s]) } }
impl Sub<f64> for ScVec3 { type Output = Self; #[inline(always)] fn sub(self, s: f64) -> Self { Self([self.0[0]-s, self.0[1]-s, self.0[2]-s]) } }
impl Mul<f64> for ScVec3 { type Output = Self; #[inline(always)] fn mul(self, s: f64) -> Self { Self([self.0[0]*s, self.0[1]*s, self.0[2]*s]) } }
impl Div<f64> for ScVec3 { type Output = Self; #[inline(always)] fn div(self, s: f64) -> Self { Self([self.0[0]/s, self.0[1]/s, self.0[2]/s]) } }
impl Add<ScVec3> for f64 { type Output = ScVec3; #[inline(always)] fn add(self, v: ScVec3) -> ScVec3 { ScVec3([self+v.0[0], self+v.0[1], self+v.0[2]]) } }
impl Sub<ScVec3> for f64 { type Output = ScVec3; #[inline(always)] fn sub(self, v: ScVec3) -> ScVec3 { ScVec3([self-v.0[0], self-v.0[1], self-v.0[2]]) } }
impl Mul<ScVec3> for f64 { type Output = ScVec3; #[inline(always)] fn mul(self, v: ScVec3) -> ScVec3 { ScVec3([self*v.0[0], self*v.0[1], self*v.0[2]]) } }
impl Neg for ScVec3 { type Output = Self; #[inline(always)] fn neg(self) -> Self { Self([-self.0[0], -self.0[1], -self.0[2]]) } }
impl std::ops::AddAssign for ScVec3 { #[inline(always)] fn add_assign(&mut self, o: Self) { self.0[0] += o.0[0]; self.0[1] += o.0[1]; self.0[2] += o.0[2]; } }
impl std::ops::SubAssign for ScVec3 { #[inline(always)] fn sub_assign(&mut self, o: Self) { self.0[0] -= o.0[0]; self.0[1] -= o.0[1]; self.0[2] -= o.0[2]; } }
impl std::ops::MulAssign<f64> for ScVec3 { #[inline(always)] fn mul_assign(&mut self, s: f64) { self.0[0] *= s; self.0[1] *= s; self.0[2] *= s; } }
impl std::ops::DivAssign<f64> for ScVec3 { #[inline(always)] fn div_assign(&mut self, s: f64) { self.0[0] /= s; self.0[1] /= s; self.0[2] /= s; } }
impl fmt::Display for ScVec3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "vec3({}, {}, {})", self.0[0], self.0[1], self.0[2]) }
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct ScVec4([f64; 4]);
impl ScVec4 {
    #[inline(always)] fn new(a: f64, b: f64, c: f64, d: f64) -> Self { Self([a, b, c, d]) }
    #[inline(always)] fn splat(v: f64) -> Self { Self([v, v, v, v]) }
}
impl Add for ScVec4 { type Output = Self; #[inline(always)] fn add(self, o: Self) -> Self { Self([self.0[0]+o.0[0], self.0[1]+o.0[1], self.0[2]+o.0[2], self.0[3]+o.0[3]]) } }
impl Sub for ScVec4 { type Output = Self; #[inline(always)] fn sub(self, o: Self) -> Self { Self([self.0[0]-o.0[0], self.0[1]-o.0[1], self.0[2]-o.0[2], self.0[3]-o.0[3]]) } }
impl Mul for ScVec4 { type Output = Self; #[inline(always)] fn mul(self, o: Self) -> Self { Self([self.0[0]*o.0[0], self.0[1]*o.0[1], self.0[2]*o.0[2], self.0[3]*o.0[3]]) } }
impl Div for ScVec4 { type Output = Self; #[inline(always)] fn div(self, o: Self) -> Self { Self([self.0[0]/o.0[0], self.0[1]/o.0[1], self.0[2]/o.0[2], self.0[3]/o.0[3]]) } }
impl Add<f64> for ScVec4 { type Output = Self; #[inline(always)] fn add(self, s: f64) -> Self { Self([self.0[0]+s, self.0[1]+s, self.0[2]+s, self.0[3]+s]) } }
impl Sub<f64> for ScVec4 { type Output = Self; #[inline(always)] fn sub(self, s: f64) -> Self { Self([self.0[0]-s, self.0[1]-s, self.0[2]-s, self.0[3]-s]) } }
impl Mul<f64> for ScVec4 { type Output = Self; #[inline(always)] fn mul(self, s: f64) -> Self { Self([self.0[0]*s, self.0[1]*s, self.0[2]*s, self.0[3]*s]) } }
impl Div<f64> for ScVec4 { type Output = Self; #[inline(always)] fn div(self, s: f64) -> Self { Self([self.0[0]/s, self.0[1]/s, self.0[2]/s, self.0[3]/s]) } }
impl Add<ScVec4> for f64 { type Output = ScVec4; #[inline(always)] fn add(self, v: ScVec4) -> ScVec4 { ScVec4([self+v.0[0], self+v.0[1], self+v.0[2], self+v.0[3]]) } }
impl Sub<ScVec4> for f64 { type Output = ScVec4; #[inline(always)] fn sub(self, v: ScVec4) -> ScVec4 { ScVec4([self-v.0[0], self-v.0[1], self-v.0[2], self-v.0[3]]) } }
impl Mul<ScVec4> for f64 { type Output = ScVec4; #[inline(always)] fn mul(self, v: ScVec4) -> ScVec4 { ScVec4([self*v.0[0], self*v.0[1], self*v.0[2], self*v.0[3]]) } }
impl Neg for ScVec4 { type Output = Self; #[inline(always)] fn neg(self) -> Self { Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]]) } }
impl std::ops::AddAssign for ScVec4 { #[inline(always)] fn add_assign(&mut self, o: Self) { self.0[0] += o.0[0]; self.0[1] += o.0[1]; self.0[2] += o.0[2]; self.0[3] += o.0[3]; } }
impl std::ops::SubAssign for ScVec4 { #[inline(always)] fn sub_assign(&mut self, o: Self) { self.0[0] -= o.0[0]; self.0[1] -= o.0[1]; self.0[2] -= o.0[2]; self.0[3] -= o.0[3]; } }
impl std::ops::MulAssign<f64> for ScVec4 { #[inline(always)] fn mul_assign(&mut self, s: f64) { self.0[0] *= s; self.0[1] *= s; self.0[2] *= s; self.0[3] *= s; } }
impl std::ops::DivAssign<f64> for ScVec4 { #[inline(always)] fn div_assign(&mut self, s: f64) { self.0[0] /= s; self.0[1] /= s; self.0[2] /= s; self.0[3] /= s; } }
impl fmt::Display for ScVec4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "vec({}, {}, {}, {})", self.0[0], self.0[1], self.0[2], self.0[3])
    }
}

trait ScNum: Copy {
    fn sc_abs(self) -> Self;
    fn sc_floor(self) -> Self;
    fn sc_ceil(self) -> Self;
    fn sc_fract(self) -> Self;
    fn sc_sign(self) -> Self;
    fn sc_sqrt(self) -> Self;
    fn sc_rsqrt(self) -> Self;
    fn sc_saturate(self) -> Self;
    fn sc_sin(self) -> Self;
    fn sc_cos(self) -> Self;
    fn sc_tan(self) -> Self;
    fn sc_sinh(self) -> Self;
    fn sc_cosh(self) -> Self;
    fn sc_tanh(self) -> Self;
    fn sc_asinh(self) -> Self;
    fn sc_acosh(self) -> Self;
    fn sc_atanh(self) -> Self;
    fn sc_exp(self) -> Self;
    fn sc_log(self) -> Self;
    fn sc_min(self, o: Self) -> Self;
    fn sc_max(self, o: Self) -> Self;
    fn sc_min_s(self, s: f64) -> Self;
    fn sc_max_s(self, s: f64) -> Self;
    fn sc_pow(self, o: Self) -> Self;
    fn sc_pow_s(self, s: f64) -> Self;
    fn sc_modf(self, o: Self) -> Self;
    fn sc_modf_s(self, s: f64) -> Self;
    fn sc_fma(self, b: Self, c: Self) -> Self;
    fn sc_clamp_s(self, lo: f64, hi: f64) -> Self;
    fn sc_clamp_v(self, lo: Self, hi: Self) -> Self;
    fn sc_mix_s(self, b: Self, t: f64) -> Self;
    fn sc_mix_v(self, b: Self, t: Self) -> Self;
    fn sc_dot(self, o: Self) -> f64;
    fn sc_len(self) -> f64;
    fn sc_norm(self) -> Self;
    fn sc_dist(self, o: Self) -> f64;
}

#[inline(always)] fn sc_clamp_safe(x: f64, lo: f64, hi: f64) -> f64 { let (l, h) = if lo <= hi { (lo, hi) } else if hi < lo { (hi, lo) } else { (f64::NEG_INFINITY, f64::INFINITY) }; x.max(l).min(h) }
impl ScNum for f64 {
    #[inline(always)] fn sc_abs(self) -> Self { self.abs() }
    #[inline(always)] fn sc_floor(self) -> Self { self.floor() }
    #[inline(always)] fn sc_ceil(self) -> Self { self.ceil() }
    #[inline(always)] fn sc_fract(self) -> Self { self - self.floor() }
    #[inline(always)] fn sc_sign(self) -> Self { if self > 0.0 { 1.0 } else if self < 0.0 { -1.0 } else { 0.0 } }
    #[inline(always)] fn sc_sqrt(self) -> Self { self.max(0.0).sqrt() }
    #[inline(always)] fn sc_rsqrt(self) -> Self { 1.0 / self.max(1e-12).sqrt() }
    #[inline(always)] fn sc_saturate(self) -> Self { self.clamp(0.0, 1.0) }
    #[inline(always)] fn sc_sin(self) -> Self { self.sin() }
    #[inline(always)] fn sc_cos(self) -> Self { self.cos() }
    #[inline(always)] fn sc_tan(self) -> Self { self.tan() }
    #[inline(always)] fn sc_sinh(self) -> Self { self.sinh() }
    #[inline(always)] fn sc_cosh(self) -> Self { self.cosh() }
    #[inline(always)] fn sc_tanh(self) -> Self { self.tanh() }
    #[inline(always)] fn sc_asinh(self) -> Self { self.asinh() }
    #[inline(always)] fn sc_acosh(self) -> Self { self.max(1.0).acosh() }
    #[inline(always)] fn sc_atanh(self) -> Self { self.clamp(-0.999999999999, 0.999999999999).atanh() }
    #[inline(always)] fn sc_exp(self) -> Self { self.exp() }
    #[inline(always)] fn sc_log(self) -> Self { self.max(1e-12).ln() }
    #[inline(always)] fn sc_min(self, o: Self) -> Self { self.min(o) }
    #[inline(always)] fn sc_max(self, o: Self) -> Self { self.max(o) }
    #[inline(always)] fn sc_min_s(self, s: f64) -> Self { self.min(s) }
    #[inline(always)] fn sc_max_s(self, s: f64) -> Self { self.max(s) }
    #[inline(always)] fn sc_pow(self, o: Self) -> Self { self.powf(o) }
    #[inline(always)] fn sc_pow_s(self, s: f64) -> Self { self.powf(s) }
    #[inline(always)] fn sc_modf(self, o: Self) -> Self { if o == 0.0 { 0.0 } else { self - o * (self / o).floor() } }
    #[inline(always)] fn sc_modf_s(self, s: f64) -> Self { self.sc_modf(s) }
    #[inline(always)] fn sc_fma(self, b: Self, c: Self) -> Self { self.mul_add(b, c) }
    #[inline(always)] fn sc_clamp_s(self, lo: f64, hi: f64) -> Self { sc_clamp_safe(self, lo, hi) }
    #[inline(always)] fn sc_clamp_v(self, lo: Self, hi: Self) -> Self { sc_clamp_safe(self, lo, hi) }
    #[inline(always)] fn sc_mix_s(self, b: Self, t: f64) -> Self { (b - self).mul_add(t, self) }
    #[inline(always)] fn sc_mix_v(self, b: Self, t: Self) -> Self { (b - self).mul_add(t, self) }
    #[inline(always)] fn sc_dot(self, o: Self) -> f64 { self * o }
    #[inline(always)] fn sc_len(self) -> f64 { self.abs() }
    #[inline(always)] fn sc_norm(self) -> Self { self.sc_sign() }
    #[inline(always)] fn sc_dist(self, o: Self) -> f64 { (self - o).abs() }
}
impl ScNum for ScVec2 {
    #[inline(always)] fn sc_abs(self) -> Self { Self([self.0[0].abs(), self.0[1].abs()]) }
    #[inline(always)] fn sc_floor(self) -> Self { Self([self.0[0].floor(), self.0[1].floor()]) }
    #[inline(always)] fn sc_ceil(self) -> Self { Self([self.0[0].ceil(), self.0[1].ceil()]) }
    #[inline(always)] fn sc_fract(self) -> Self { Self([self.0[0].sc_fract(), self.0[1].sc_fract()]) }
    #[inline(always)] fn sc_sign(self) -> Self { Self([self.0[0].sc_sign(), self.0[1].sc_sign()]) }
    #[inline(always)] fn sc_sqrt(self) -> Self { Self([self.0[0].sc_sqrt(), self.0[1].sc_sqrt()]) }
    #[inline(always)] fn sc_rsqrt(self) -> Self { Self([self.0[0].sc_rsqrt(), self.0[1].sc_rsqrt()]) }
    #[inline(always)] fn sc_saturate(self) -> Self { Self([self.0[0].clamp(0.0,1.0), self.0[1].clamp(0.0,1.0)]) }
    #[inline(always)] fn sc_sin(self) -> Self { Self([self.0[0].sin(), self.0[1].sin()]) }
    #[inline(always)] fn sc_cos(self) -> Self { Self([self.0[0].cos(), self.0[1].cos()]) }
    #[inline(always)] fn sc_tan(self) -> Self { Self([self.0[0].tan(), self.0[1].tan()]) }
    #[inline(always)] fn sc_sinh(self) -> Self { Self([self.0[0].sinh(), self.0[1].sinh()]) }
    #[inline(always)] fn sc_cosh(self) -> Self { Self([self.0[0].cosh(), self.0[1].cosh()]) }
    #[inline(always)] fn sc_tanh(self) -> Self { Self([self.0[0].tanh(), self.0[1].tanh()]) }
    #[inline(always)] fn sc_asinh(self) -> Self { Self([self.0[0].asinh(), self.0[1].asinh()]) }
    #[inline(always)] fn sc_acosh(self) -> Self { Self([self.0[0].sc_acosh(), self.0[1].sc_acosh()]) }
    #[inline(always)] fn sc_atanh(self) -> Self { Self([self.0[0].sc_atanh(), self.0[1].sc_atanh()]) }
    #[inline(always)] fn sc_exp(self) -> Self { Self([self.0[0].exp(), self.0[1].exp()]) }
    #[inline(always)] fn sc_log(self) -> Self { Self([self.0[0].sc_log(), self.0[1].sc_log()]) }
    #[inline(always)] fn sc_min(self, o: Self) -> Self { Self([self.0[0].min(o.0[0]), self.0[1].min(o.0[1])]) }
    #[inline(always)] fn sc_max(self, o: Self) -> Self { Self([self.0[0].max(o.0[0]), self.0[1].max(o.0[1])]) }
    #[inline(always)] fn sc_min_s(self, s: f64) -> Self { Self([self.0[0].min(s), self.0[1].min(s)]) }
    #[inline(always)] fn sc_max_s(self, s: f64) -> Self { Self([self.0[0].max(s), self.0[1].max(s)]) }
    #[inline(always)] fn sc_pow(self, o: Self) -> Self { Self([self.0[0].powf(o.0[0]), self.0[1].powf(o.0[1])]) }
    #[inline(always)] fn sc_pow_s(self, s: f64) -> Self { Self([self.0[0].powf(s), self.0[1].powf(s)]) }
    #[inline(always)] fn sc_modf(self, o: Self) -> Self { Self([self.0[0].sc_modf(o.0[0]), self.0[1].sc_modf(o.0[1])]) }
    #[inline(always)] fn sc_modf_s(self, s: f64) -> Self { Self([self.0[0].sc_modf(s), self.0[1].sc_modf(s)]) }
    #[inline(always)] fn sc_fma(self, b: Self, c: Self) -> Self { Self([self.0[0].mul_add(b.0[0], c.0[0]), self.0[1].mul_add(b.0[1], c.0[1])]) }
    #[inline(always)] fn sc_clamp_s(self, lo: f64, hi: f64) -> Self { Self([sc_clamp_safe(self.0[0], lo, hi), sc_clamp_safe(self.0[1], lo, hi)]) }
    #[inline(always)] fn sc_clamp_v(self, lo: Self, hi: Self) -> Self { Self([sc_clamp_safe(self.0[0], lo.0[0], hi.0[0]), sc_clamp_safe(self.0[1], lo.0[1], hi.0[1])]) }
    #[inline(always)] fn sc_mix_s(self, b: Self, t: f64) -> Self { Self([self.0[0].sc_mix_s(b.0[0], t), self.0[1].sc_mix_s(b.0[1], t)]) }
    #[inline(always)] fn sc_mix_v(self, b: Self, t: Self) -> Self { Self([self.0[0].sc_mix_s(b.0[0], t.0[0]), self.0[1].sc_mix_s(b.0[1], t.0[1])]) }
    #[inline(always)] fn sc_dot(self, o: Self) -> f64 { self.0[0].mul_add(o.0[0], self.0[1]*o.0[1]) }
    #[inline(always)] fn sc_len(self) -> f64 { self.sc_dot(self).sqrt() }
    #[inline(always)] fn sc_norm(self) -> Self { let inv = 1.0 / self.sc_len().max(1e-12); Self([self.0[0]*inv, self.0[1]*inv]) }
    #[inline(always)] fn sc_dist(self, o: Self) -> f64 { (self - o).sc_len() }
}
impl ScNum for ScVec3 {
    #[inline(always)] fn sc_abs(self) -> Self { Self([self.0[0].abs(), self.0[1].abs(), self.0[2].abs()]) }
    #[inline(always)] fn sc_floor(self) -> Self { Self([self.0[0].floor(), self.0[1].floor(), self.0[2].floor()]) }
    #[inline(always)] fn sc_ceil(self) -> Self { Self([self.0[0].ceil(), self.0[1].ceil(), self.0[2].ceil()]) }
    #[inline(always)] fn sc_fract(self) -> Self { Self([self.0[0].sc_fract(), self.0[1].sc_fract(), self.0[2].sc_fract()]) }
    #[inline(always)] fn sc_sign(self) -> Self { Self([self.0[0].sc_sign(), self.0[1].sc_sign(), self.0[2].sc_sign()]) }
    #[inline(always)] fn sc_sqrt(self) -> Self { Self([self.0[0].sc_sqrt(), self.0[1].sc_sqrt(), self.0[2].sc_sqrt()]) }
    #[inline(always)] fn sc_rsqrt(self) -> Self { Self([self.0[0].sc_rsqrt(), self.0[1].sc_rsqrt(), self.0[2].sc_rsqrt()]) }
    #[inline(always)] fn sc_saturate(self) -> Self { Self([self.0[0].clamp(0.0,1.0), self.0[1].clamp(0.0,1.0), self.0[2].clamp(0.0,1.0)]) }
    #[inline(always)] fn sc_sin(self) -> Self { Self([self.0[0].sin(), self.0[1].sin(), self.0[2].sin()]) }
    #[inline(always)] fn sc_cos(self) -> Self { Self([self.0[0].cos(), self.0[1].cos(), self.0[2].cos()]) }
    #[inline(always)] fn sc_tan(self) -> Self { Self([self.0[0].tan(), self.0[1].tan(), self.0[2].tan()]) }
    #[inline(always)] fn sc_sinh(self) -> Self { Self([self.0[0].sinh(), self.0[1].sinh(), self.0[2].sinh()]) }
    #[inline(always)] fn sc_cosh(self) -> Self { Self([self.0[0].cosh(), self.0[1].cosh(), self.0[2].cosh()]) }
    #[inline(always)] fn sc_tanh(self) -> Self { Self([self.0[0].tanh(), self.0[1].tanh(), self.0[2].tanh()]) }
    #[inline(always)] fn sc_asinh(self) -> Self { Self([self.0[0].asinh(), self.0[1].asinh(), self.0[2].asinh()]) }
    #[inline(always)] fn sc_acosh(self) -> Self { Self([self.0[0].sc_acosh(), self.0[1].sc_acosh(), self.0[2].sc_acosh()]) }
    #[inline(always)] fn sc_atanh(self) -> Self { Self([self.0[0].sc_atanh(), self.0[1].sc_atanh(), self.0[2].sc_atanh()]) }
    #[inline(always)] fn sc_exp(self) -> Self { Self([self.0[0].exp(), self.0[1].exp(), self.0[2].exp()]) }
    #[inline(always)] fn sc_log(self) -> Self { Self([self.0[0].sc_log(), self.0[1].sc_log(), self.0[2].sc_log()]) }
    #[inline(always)] fn sc_min(self, o: Self) -> Self { Self([self.0[0].min(o.0[0]), self.0[1].min(o.0[1]), self.0[2].min(o.0[2])]) }
    #[inline(always)] fn sc_max(self, o: Self) -> Self { Self([self.0[0].max(o.0[0]), self.0[1].max(o.0[1]), self.0[2].max(o.0[2])]) }
    #[inline(always)] fn sc_min_s(self, s: f64) -> Self { Self([self.0[0].min(s), self.0[1].min(s), self.0[2].min(s)]) }
    #[inline(always)] fn sc_max_s(self, s: f64) -> Self { Self([self.0[0].max(s), self.0[1].max(s), self.0[2].max(s)]) }
    #[inline(always)] fn sc_pow(self, o: Self) -> Self { Self([self.0[0].powf(o.0[0]), self.0[1].powf(o.0[1]), self.0[2].powf(o.0[2])]) }
    #[inline(always)] fn sc_pow_s(self, s: f64) -> Self { Self([self.0[0].powf(s), self.0[1].powf(s), self.0[2].powf(s)]) }
    #[inline(always)] fn sc_modf(self, o: Self) -> Self { Self([self.0[0].sc_modf(o.0[0]), self.0[1].sc_modf(o.0[1]), self.0[2].sc_modf(o.0[2])]) }
    #[inline(always)] fn sc_modf_s(self, s: f64) -> Self { Self([self.0[0].sc_modf(s), self.0[1].sc_modf(s), self.0[2].sc_modf(s)]) }
    #[inline(always)] fn sc_fma(self, b: Self, c: Self) -> Self { Self([self.0[0].mul_add(b.0[0], c.0[0]), self.0[1].mul_add(b.0[1], c.0[1]), self.0[2].mul_add(b.0[2], c.0[2])]) }
    #[inline(always)] fn sc_clamp_s(self, lo: f64, hi: f64) -> Self { Self([sc_clamp_safe(self.0[0], lo, hi), sc_clamp_safe(self.0[1], lo, hi), sc_clamp_safe(self.0[2], lo, hi)]) }
    #[inline(always)] fn sc_clamp_v(self, lo: Self, hi: Self) -> Self { Self([sc_clamp_safe(self.0[0], lo.0[0], hi.0[0]), sc_clamp_safe(self.0[1], lo.0[1], hi.0[1]), sc_clamp_safe(self.0[2], lo.0[2], hi.0[2])]) }
    #[inline(always)] fn sc_mix_s(self, b: Self, t: f64) -> Self { Self([self.0[0].sc_mix_s(b.0[0], t), self.0[1].sc_mix_s(b.0[1], t), self.0[2].sc_mix_s(b.0[2], t)]) }
    #[inline(always)] fn sc_mix_v(self, b: Self, t: Self) -> Self { Self([self.0[0].sc_mix_s(b.0[0], t.0[0]), self.0[1].sc_mix_s(b.0[1], t.0[1]), self.0[2].sc_mix_s(b.0[2], t.0[2])]) }
    #[inline(always)] fn sc_dot(self, o: Self) -> f64 { self.0[0].mul_add(o.0[0], self.0[1].mul_add(o.0[1], self.0[2]*o.0[2])) }
    #[inline(always)] fn sc_len(self) -> f64 { self.sc_dot(self).sqrt() }
    #[inline(always)] fn sc_norm(self) -> Self { let inv = 1.0 / self.sc_len().max(1e-12); Self([self.0[0]*inv, self.0[1]*inv, self.0[2]*inv]) }
    #[inline(always)] fn sc_dist(self, o: Self) -> f64 { (self - o).sc_len() }
}
impl ScNum for ScVec4 {
    #[inline(always)] fn sc_abs(self) -> Self { Self([self.0[0].abs(), self.0[1].abs(), self.0[2].abs(), self.0[3].abs()]) }
    #[inline(always)] fn sc_floor(self) -> Self { Self([self.0[0].floor(), self.0[1].floor(), self.0[2].floor(), self.0[3].floor()]) }
    #[inline(always)] fn sc_ceil(self) -> Self { Self([self.0[0].ceil(), self.0[1].ceil(), self.0[2].ceil(), self.0[3].ceil()]) }
    #[inline(always)] fn sc_fract(self) -> Self { Self([self.0[0].sc_fract(), self.0[1].sc_fract(), self.0[2].sc_fract(), self.0[3].sc_fract()]) }
    #[inline(always)] fn sc_sign(self) -> Self { Self([self.0[0].sc_sign(), self.0[1].sc_sign(), self.0[2].sc_sign(), self.0[3].sc_sign()]) }
    #[inline(always)] fn sc_sqrt(self) -> Self { Self([self.0[0].sc_sqrt(), self.0[1].sc_sqrt(), self.0[2].sc_sqrt(), self.0[3].sc_sqrt()]) }
    #[inline(always)] fn sc_rsqrt(self) -> Self { Self([self.0[0].sc_rsqrt(), self.0[1].sc_rsqrt(), self.0[2].sc_rsqrt(), self.0[3].sc_rsqrt()]) }
    #[inline(always)] fn sc_saturate(self) -> Self { Self([self.0[0].clamp(0.0,1.0), self.0[1].clamp(0.0,1.0), self.0[2].clamp(0.0,1.0), self.0[3].clamp(0.0,1.0)]) }
    #[inline(always)] fn sc_sin(self) -> Self { Self([self.0[0].sin(), self.0[1].sin(), self.0[2].sin(), self.0[3].sin()]) }
    #[inline(always)] fn sc_cos(self) -> Self { Self([self.0[0].cos(), self.0[1].cos(), self.0[2].cos(), self.0[3].cos()]) }
    #[inline(always)] fn sc_tan(self) -> Self { Self([self.0[0].tan(), self.0[1].tan(), self.0[2].tan(), self.0[3].tan()]) }
    #[inline(always)] fn sc_sinh(self) -> Self { Self([self.0[0].sinh(), self.0[1].sinh(), self.0[2].sinh(), self.0[3].sinh()]) }
    #[inline(always)] fn sc_cosh(self) -> Self { Self([self.0[0].cosh(), self.0[1].cosh(), self.0[2].cosh(), self.0[3].cosh()]) }
    #[inline(always)] fn sc_tanh(self) -> Self { Self([self.0[0].tanh(), self.0[1].tanh(), self.0[2].tanh(), self.0[3].tanh()]) }
    #[inline(always)] fn sc_asinh(self) -> Self { Self([self.0[0].asinh(), self.0[1].asinh(), self.0[2].asinh(), self.0[3].asinh()]) }
    #[inline(always)] fn sc_acosh(self) -> Self { Self([self.0[0].sc_acosh(), self.0[1].sc_acosh(), self.0[2].sc_acosh(), self.0[3].sc_acosh()]) }
    #[inline(always)] fn sc_atanh(self) -> Self { Self([self.0[0].sc_atanh(), self.0[1].sc_atanh(), self.0[2].sc_atanh(), self.0[3].sc_atanh()]) }
    #[inline(always)] fn sc_exp(self) -> Self { Self([self.0[0].exp(), self.0[1].exp(), self.0[2].exp(), self.0[3].exp()]) }
    #[inline(always)] fn sc_log(self) -> Self { Self([self.0[0].sc_log(), self.0[1].sc_log(), self.0[2].sc_log(), self.0[3].sc_log()]) }
    #[inline(always)] fn sc_min(self, o: Self) -> Self { Self([self.0[0].min(o.0[0]), self.0[1].min(o.0[1]), self.0[2].min(o.0[2]), self.0[3].min(o.0[3])]) }
    #[inline(always)] fn sc_max(self, o: Self) -> Self { Self([self.0[0].max(o.0[0]), self.0[1].max(o.0[1]), self.0[2].max(o.0[2]), self.0[3].max(o.0[3])]) }
    #[inline(always)] fn sc_min_s(self, s: f64) -> Self { Self([self.0[0].min(s), self.0[1].min(s), self.0[2].min(s), self.0[3].min(s)]) }
    #[inline(always)] fn sc_max_s(self, s: f64) -> Self { Self([self.0[0].max(s), self.0[1].max(s), self.0[2].max(s), self.0[3].max(s)]) }
    #[inline(always)] fn sc_pow(self, o: Self) -> Self { Self([self.0[0].powf(o.0[0]), self.0[1].powf(o.0[1]), self.0[2].powf(o.0[2]), self.0[3].powf(o.0[3])]) }
    #[inline(always)] fn sc_pow_s(self, s: f64) -> Self { Self([self.0[0].powf(s), self.0[1].powf(s), self.0[2].powf(s), self.0[3].powf(s)]) }
    #[inline(always)] fn sc_modf(self, o: Self) -> Self { Self([self.0[0].sc_modf(o.0[0]), self.0[1].sc_modf(o.0[1]), self.0[2].sc_modf(o.0[2]), self.0[3].sc_modf(o.0[3])]) }
    #[inline(always)] fn sc_modf_s(self, s: f64) -> Self { Self([self.0[0].sc_modf(s), self.0[1].sc_modf(s), self.0[2].sc_modf(s), self.0[3].sc_modf(s)]) }
    #[inline(always)] fn sc_fma(self, b: Self, c: Self) -> Self { Self([self.0[0].mul_add(b.0[0], c.0[0]), self.0[1].mul_add(b.0[1], c.0[1]), self.0[2].mul_add(b.0[2], c.0[2]), self.0[3].mul_add(b.0[3], c.0[3])]) }
    #[inline(always)] fn sc_clamp_s(self, lo: f64, hi: f64) -> Self { Self([sc_clamp_safe(self.0[0], lo, hi), sc_clamp_safe(self.0[1], lo, hi), sc_clamp_safe(self.0[2], lo, hi), sc_clamp_safe(self.0[3], lo, hi)]) }
    #[inline(always)] fn sc_clamp_v(self, lo: Self, hi: Self) -> Self { Self([sc_clamp_safe(self.0[0], lo.0[0], hi.0[0]), sc_clamp_safe(self.0[1], lo.0[1], hi.0[1]), sc_clamp_safe(self.0[2], lo.0[2], hi.0[2]), sc_clamp_safe(self.0[3], lo.0[3], hi.0[3])]) }
    #[inline(always)] fn sc_mix_s(self, b: Self, t: f64) -> Self { Self([self.0[0].sc_mix_s(b.0[0], t), self.0[1].sc_mix_s(b.0[1], t), self.0[2].sc_mix_s(b.0[2], t), self.0[3].sc_mix_s(b.0[3], t)]) }
    #[inline(always)] fn sc_mix_v(self, b: Self, t: Self) -> Self { Self([self.0[0].sc_mix_s(b.0[0], t.0[0]), self.0[1].sc_mix_s(b.0[1], t.0[1]), self.0[2].sc_mix_s(b.0[2], t.0[2]), self.0[3].sc_mix_s(b.0[3], t.0[3])]) }
    #[inline(always)] fn sc_dot(self, o: Self) -> f64 { self.0[0].mul_add(o.0[0], self.0[1].mul_add(o.0[1], self.0[2].mul_add(o.0[2], self.0[3]*o.0[3]))) }
    #[inline(always)] fn sc_len(self) -> f64 { self.sc_dot(self).sqrt() }
    #[inline(always)] fn sc_norm(self) -> Self { let inv = 1.0 / self.sc_len().max(1e-12); Self([self.0[0]*inv, self.0[1]*inv, self.0[2]*inv, self.0[3]*inv]) }
    #[inline(always)] fn sc_dist(self, o: Self) -> f64 { (self - o).sc_len() }
}

#[inline(always)] fn sc_step(e: f64, x: f64) -> f64 { if x < e { 0.0 } else { 1.0 } }
#[inline(always)] fn sc_smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let d = e1 - e0;
    let denom = if d >= 0.0 { d.max(1e-12) } else { d.min(-1e-12) };
    let t = ((x - e0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
#[inline(always)] fn sc_cross(a: ScVec3, b: ScVec3) -> ScVec3 { ScVec3([a.0[1]*b.0[2]-a.0[2]*b.0[1], a.0[2]*b.0[0]-a.0[0]*b.0[2], a.0[0]*b.0[1]-a.0[1]*b.0[0]]) }
#[inline(always)] fn sc_reflect(i: ScVec3, n: ScVec3) -> ScVec3 { let d = 2.0 * i.sc_dot(n); ScVec3([i.0[0]-d*n.0[0], i.0[1]-d*n.0[1], i.0[2]-d*n.0[2]]) }
#[inline(always)]
fn sc_refract(i: ScVec3, n: ScVec3, eta: f64) -> ScVec3 {
    let d = i.sc_dot(n);
    let k = 1.0 - eta * eta * (1.0 - d * d);
    if k < 0.0 { return ScVec3([0.0; 3]); }
    let c = eta * d + k.sqrt();
    ScVec3([eta*i.0[0] - c*n.0[0], eta*i.0[1] - c*n.0[1], eta*i.0[2] - c*n.0[2]])
}
#[inline(always)]
fn sc_quat_axis_angle(ax: ScVec3, ang: f64) -> ScVec4 {
    let h = ang * 0.5;
    let l = ax.sc_len().max(1e-12);
    let s = h.sin() / l;
    ScVec4([ax.0[0]*s, ax.0[1]*s, ax.0[2]*s, h.cos()])
}
#[inline(always)]
fn sc_quat_mul(a: ScVec4, b: ScVec4) -> ScVec4 {
    ScVec4([
        a.0[3]*b.0[0] + a.0[0]*b.0[3] + a.0[1]*b.0[2] - a.0[2]*b.0[1],
        a.0[3]*b.0[1] - a.0[0]*b.0[2] + a.0[1]*b.0[3] + a.0[2]*b.0[0],
        a.0[3]*b.0[2] + a.0[0]*b.0[1] - a.0[1]*b.0[0] + a.0[2]*b.0[3],
        a.0[3]*b.0[3] - a.0[0]*b.0[0] - a.0[1]*b.0[1] - a.0[2]*b.0[2],
    ])
}
#[inline(always)]
fn sc_quat_rotate(q: ScVec4, v: ScVec3) -> ScVec3 {
    let u = ScVec3([q.0[0], q.0[1], q.0[2]]);
    let s = q.0[3];
    let c1 = 2.0 * u.sc_dot(v);
    let c2 = s*s - u.sc_dot(u);
    let c3 = 2.0 * s;
    let cr = sc_cross(u, v);
    ScVec3([c1*u.0[0]+c2*v.0[0]+c3*cr.0[0], c1*u.0[1]+c2*v.0[1]+c3*cr.0[1], c1*u.0[2]+c2*v.0[2]+c3*cr.0[2]])
}
#[inline(always)]
fn sc_quat_slerp(a: ScVec4, mut b: ScVec4, t: f64) -> ScVec4 {
    let mut dot = a.sc_dot(b);
    if dot < 0.0 { b = -b; dot = -dot; }
    if dot > 0.9995 { return (a + (b - a) * t).sc_norm(); }
    let th = dot.clamp(-1.0, 1.0).acos();
    let s0 = ((1.0 - t) * th).sin() / th.sin();
    let s1 = (t * th).sin() / th.sin();
    (a * s0 + b * s1).sc_norm()
}

#[derive(Clone, Debug)]
struct ScMat { rows: usize, cols: usize, data: Vec<f64> }
impl ScMat {
    fn new(r: usize, c: usize, fill: f64) -> Self { Self { rows: r, cols: c, data: vec![fill; r * c] } }
    fn rows(&self) -> i64 { self.rows as i64 }
    fn cols(&self) -> i64 { self.cols as i64 }
    fn len(&self) -> i64 { (self.rows * self.cols) as i64 }
}
fn sc_mat4_identity() -> ScMat {
    let mut m = ScMat::new(4, 4, 0.0);
    for i in 0..4 { m.data[i * 4 + i] = 1.0; }
    m
}
fn sc_mat4_mul(a: &ScMat, b: &ScMat) -> ScMat {
    let mut out = ScMat::new(4, 4, 0.0);
    for r in 0..4 { for c in 0..4 { let mut s = 0.0; for k in 0..4 { s += a.data[r*4+k]*b.data[k*4+c]; } out.data[r*4+c] = s; } }
    out
}
fn sc_mat4_mul_vec(m: &ScMat, v: ScVec4) -> ScVec4 {
    let mut out = [0.0; 4];
    for r in 0..4 { out[r] = m.data[r*4]*v.0[0] + m.data[r*4+1]*v.0[1] + m.data[r*4+2]*v.0[2] + m.data[r*4+3]*v.0[3]; }
    ScVec4(out)
}
fn sc_mat4_perspective(fov: f64, aspect: f64, near: f64, far: f64) -> ScMat {
    let f = 1.0 / (fov * 0.5).tan();
    let mut m = ScMat::new(4, 4, 0.0);
    m.data[0] = f / aspect; m.data[5] = f; m.data[10] = (far + near) / (near - far); m.data[11] = (2.0 * far * near) / (near - far); m.data[14] = -1.0;
    m
}
fn sc_mat4_lookat(eye: ScVec3, tgt: ScVec3, up: ScVec3) -> ScMat {
    let f = (tgt - eye).sc_norm();
    let s = sc_cross(f, up).sc_norm();
    let u = sc_cross(s, f);
    let mut m = ScMat::new(4, 4, 0.0);
    m.data[0]=s.0[0]; m.data[1]=s.0[1]; m.data[2]=s.0[2]; m.data[3]=-s.sc_dot(eye);
    m.data[4]=u.0[0]; m.data[5]=u.0[1]; m.data[6]=u.0[2]; m.data[7]=-u.sc_dot(eye);
    m.data[8]=-f.0[0]; m.data[9]=-f.0[1]; m.data[10]=-f.0[2]; m.data[11]=f.sc_dot(eye);
    m.data[15]=1.0;
    m
}
fn sc_mat4_rotate_x(r: f64) -> ScMat {
    let (s, c) = r.sin_cos(); let mut m = ScMat::new(4, 4, 0.0);
    m.data[0]=1.0; m.data[5]=c; m.data[6]=-s; m.data[9]=s; m.data[10]=c; m.data[15]=1.0; m
}
fn sc_mat4_rotate_y(r: f64) -> ScMat {
    let (s, c) = r.sin_cos(); let mut m = ScMat::new(4, 4, 0.0);
    m.data[0]=c; m.data[2]=s; m.data[5]=1.0; m.data[8]=-s; m.data[10]=c; m.data[15]=1.0; m
}
fn sc_mat4_translate(x: f64, y: f64, z: f64) -> ScMat {
    let mut m = sc_mat4_identity(); m.data[3]=x; m.data[7]=y; m.data[11]=z; m
}
fn sc_mat4_scale(x: f64, y: f64, z: f64) -> ScMat {
    let mut m = ScMat::new(4, 4, 0.0); m.data[0]=x; m.data[5]=y; m.data[10]=z; m.data[15]=1.0; m
}

#[derive(Debug)]
struct ScImg {
    width: usize,
    height: usize,
    y_offset: usize,
    band_h: usize,
    pixels: Vec<u8>,
    band_ptr: *mut u8,
    band_len: usize,
}
unsafe impl Send for ScImg {}
unsafe impl Sync for ScImg {}
impl Clone for ScImg {
    fn clone(&self) -> Self {
        let px = if self.band_len > 0 {
            unsafe { std::slice::from_raw_parts(self.band_ptr, self.band_len) }.to_vec()
        } else {
            self.pixels.clone()
        };
        Self {
            width: self.width,
            height: self.height,
            y_offset: self.y_offset,
            band_h: self.band_h,
            pixels: px,
            band_ptr: std::ptr::null_mut(),
            band_len: 0,
        }
    }
}
impl ScImg {
    fn new(width: usize, height: usize) -> Self {
        Self { width, height, y_offset: 0, band_h: height, pixels: vec![0u8; width * height * 4], band_ptr: std::ptr::null_mut(), band_len: 0 }
    }
    fn new_band(width: usize, height: usize, y_offset: usize, band_h: usize) -> Self {
        Self { width, height, y_offset, band_h, pixels: vec![0u8; width * band_h * 4], band_ptr: std::ptr::null_mut(), band_len: 0 }
    }
    #[inline(always)]
    fn from_band_slice(width: usize, height: usize, y_offset: usize, band_h: usize, slice: &mut [u8]) -> Self {
        Self { width, height, y_offset, band_h, pixels: Vec::new(), band_ptr: slice.as_mut_ptr(), band_len: slice.len() }
    }
    #[inline(always)]
    fn buf(&self) -> &[u8] {
        if self.band_len > 0 {
            unsafe { std::slice::from_raw_parts(self.band_ptr, self.band_len) }
        } else {
            &self.pixels
        }
    }
    #[inline(always)]
    fn buf_mut(&mut self) -> &mut [u8] {
        if self.band_len > 0 {
            unsafe { std::slice::from_raw_parts_mut(self.band_ptr, self.band_len) }
        } else {
            &mut self.pixels
        }
    }
    #[inline(always)]
    fn width(&self) -> i64 { self.width as i64 }
    #[inline(always)]
    fn height(&self) -> i64 { self.height as i64 }
    #[inline(always)]
    fn set(&mut self, x: i64, y: i64, c: ScVec4) {
        if x < 0 || y < 0 { return; }
        let px = x as usize;
        let dy = (y as usize).wrapping_sub(self.y_offset);
        if px >= self.width || dy >= self.band_h { return; }
        let idx = (dy * self.width + px) * 4;
        let (ptr, len) = if self.band_len > 0 {
            (self.band_ptr, self.band_len)
        } else {
            (self.pixels.as_mut_ptr(), self.pixels.len())
        };
        if idx + 3 < len {
            let rgba = u32::from_le_bytes([
                (c.0[0].max(0.0).min(1.0) * 255.0 + 0.5) as u8,
                (c.0[1].max(0.0).min(1.0) * 255.0 + 0.5) as u8,
                (c.0[2].max(0.0).min(1.0) * 255.0 + 0.5) as u8,
                (c.0[3].max(0.0).min(1.0) * 255.0 + 0.5) as u8,
            ]);
            unsafe {
                std::ptr::write_unaligned(ptr.add(idx) as *mut u32, rgba);
            }
        }
    }
    #[inline(always)]
    fn get(&self, x: i64, y: i64) -> ScVec4 {
        if self.width == 0 || self.height == 0 { return ScVec4([0.0; 4]); }
        let px = x.clamp(0, self.width as i64 - 1) as usize;
        let py = y.clamp(0, self.height as i64 - 1) as usize;
        if py < self.y_offset || py >= self.y_offset + self.band_h { return ScVec4([0.0; 4]); }
        let idx = ((py - self.y_offset) * self.width + px) * 4;
        let b = self.buf();
        if idx + 3 >= b.len() { return ScVec4([0.0; 4]); }
        const INV255: f64 = 1.0 / 255.0;
        ScVec4([b[idx] as f64 * INV255, b[idx+1] as f64 * INV255, b[idx+2] as f64 * INV255, b[idx+3] as f64 * INV255])
    }
    fn clear_img(&mut self, c: ScVec4) {
        let px = [
            (c.0[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c.0[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c.0[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c.0[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        ];
        for ch in self.buf_mut().chunks_exact_mut(4) { ch.copy_from_slice(&px); }
    }
    fn copy_band_from(&mut self, y0: usize, band: &[u8]) {
        let off = y0 * self.width * 4;
        if off + band.len() <= self.pixels.len() { self.pixels[off..off+band.len()].copy_from_slice(band); }
    }
    fn save_bmp(&self, path: &str) -> i64 {
        if SC_SANDBOX_STRICT && (sc_sae_rt::check_path_safe(path).is_err() || sc_sae_rt::extract_ext_lower(path) != "bmp") {
            return 0;
        }
        let px = self.buf();
        if self.width == 0 || self.height == 0 || px.len() < self.width * self.height * 4 {
            return 0;
        }
        let row_bytes = (self.width * 3 + 3) & !3;
        let img_size = (row_bytes * self.height) as u32;
        let file_size = 54u32 + img_size;
        let mut buf = Vec::with_capacity(file_size as usize);
        buf.extend_from_slice(b"BM");
        buf.extend_from_slice(&file_size.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&54u32.to_le_bytes());
        buf.extend_from_slice(&40u32.to_le_bytes());
        buf.extend_from_slice(&(self.width as i32).to_le_bytes());
        buf.extend_from_slice(&(self.height as i32).to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&24u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&img_size.to_le_bytes());
        buf.extend_from_slice(&2835u32.to_le_bytes());
        buf.extend_from_slice(&2835u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let pad = row_bytes - self.width * 3;
        let row_rgba = self.width * 4;
        for y in (0..self.height).rev() {
            let row = &px[y * row_rgba..(y + 1) * row_rgba];
            for p in row.chunks_exact(4) {
                buf.extend_from_slice(&[p[2], p[1], p[0]]);
            }
            if pad > 0 { buf.resize(buf.len() + pad, 0); }
        }
        if let Ok(mut f) = File::create(path) { if f.write_all(&buf).is_ok() { return 1; } }
        0
    }
    fn save_ppm(&self, path: &str) -> i64 {
        if SC_SANDBOX_STRICT {
            return 0;
        }
        let px = self.buf();
        if self.width == 0 || self.height == 0 || px.len() < self.width * self.height * 4 {
            return 0;
        }
        let mut buf = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        for p in px[..self.width * self.height * 4].chunks_exact(4) { buf.push(p[0]); buf.push(p[1]); buf.push(p[2]); }
        if let Ok(mut f) = File::create(path) { if f.write_all(&buf).is_ok() { return 1; } }
        0
    }
}
fn sc_clock_ms() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64() * 1000.0).unwrap_or(0.0)
}

// Persistent lock-free work-stealing parallel tile dispatcher (8-row dynamic tiles, 60fps+)
mod sc_pool_rt {
    use super::ScImg;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};

    #[derive(Clone, Copy)]
    pub struct Task {
        pub epoch: usize,
        pub fun: fn(*const (), usize, usize, &mut ScImg),
        pub ctx: *const (),
        pub ptr: *mut u8,
        pub w: usize,
        pub h: usize,
        pub workers: usize,
    }
    unsafe impl Send for Task {}
    unsafe impl Sync for Task {}

    struct Shared {
        lock: Mutex<Task>,
        wake: Condvar,
        done_lock: Mutex<()>,
        done_cv: Condvar,
        epoch_atomic: AtomicUsize,
        next_row: AtomicUsize,
        remaining: AtomicUsize,
    }

    pub struct Pool {
        workers: usize,
        dispatch_guard: Mutex<()>,
        shared: std::sync::Arc<Shared>,
    }

    static POOL: OnceLock<Pool> = OnceLock::new();

    fn noop(_: *const (), _: usize, _: usize, _: &mut ScImg) {}

    #[inline(always)]
    fn run_tiles(
        fun: fn(*const (), usize, usize, &mut ScImg),
        ctx: *const (),
        ptr: *mut u8,
        w: usize,
        h: usize,
        next_row: &AtomicUsize,
    ) {
        const TILE_ROWS: usize = 4;
        loop {
            let y0 = next_row.fetch_add(TILE_ROWS, Ordering::Relaxed);
            if y0 >= h { break; }
            let y1 = (y0 + TILE_ROWS).min(h);
            let off = y0 * w * 4;
            let len = (y1 - y0) * w * 4;
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(off), len) };
            let mut band = ScImg::from_band_slice(w, h, y0, y1 - y0, slice);
            fun(ctx, y0, y1, &mut band);
        }
    }

    fn get_pool() -> &'static Pool {
        POOL.get_or_init(|| {
            let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 24);
            let shared = std::sync::Arc::new(Shared {
                lock: Mutex::new(Task {
                    epoch: 0,
                    fun: noop,
                    ctx: std::ptr::null(),
                    ptr: std::ptr::null_mut(),
                    w: 0, h: 0, workers,
                }),
                wake: Condvar::new(),
                done_lock: Mutex::new(()),
                done_cv: Condvar::new(),
                epoch_atomic: AtomicUsize::new(0),
                next_row: AtomicUsize::new(0),
                remaining: AtomicUsize::new(0),
            });
            for tid in 1..workers {
                let sh = shared.clone();
                std::thread::spawn(move || {
                    let mut seen_epoch = 0usize;
                    loop {
                        let mut spun = false;
                        for _ in 0..1024 {
                            if sh.epoch_atomic.load(Ordering::Acquire) != seen_epoch {
                                spun = true;
                                break;
                            }
                            std::hint::spin_loop();
                        }
                        let task = {
                            let mut g = sh.lock.lock().unwrap();
                            if !spun {
                                while g.epoch == seen_epoch {
                                    g = sh.wake.wait(g).unwrap();
                                }
                            } else {
                                while g.epoch == seen_epoch {
                                    g = sh.wake.wait(g).unwrap();
                                }
                            }
                            seen_epoch = g.epoch;
                            *g
                        };
                        if tid < task.workers {
                            struct WorkerDoneGuard<'a> {
                                sh: &'a Shared,
                            }
                            impl Drop for WorkerDoneGuard<'_> {
                                fn drop(&mut self) {
                                    if self.sh.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                        if let Ok(_dg) = self.sh.done_lock.lock() {
                                            self.sh.done_cv.notify_all();
                                        }
                                    }
                                }
                            }
                            let _wg = WorkerDoneGuard { sh: &sh };
                            run_tiles(task.fun, task.ctx, task.ptr, task.w, task.h, &sh.next_row);
                        }
                    }
                });
            }
            Pool { workers, dispatch_guard: Mutex::new(()), shared }
        })
    }

    pub fn dispatch_img<F: Fn(usize, usize, &mut ScImg) + Sync>(img: &mut ScImg, w: usize, h: usize, f: &F) {
        if w == 0 || h == 0 || img.pixels.len() < w * h * 4 { return; }
        let pool = get_pool();
        let active = pool.workers.min((h + 3) / 4).max(1);
        if active <= 1 {
            let mut band = ScImg::from_band_slice(w, h, 0, h, &mut img.pixels[..w * h * 4]);
            f(0, h, &mut band);
            return;
        }
        fn trampoline<F: Fn(usize, usize, &mut ScImg) + Sync>(ctx: *const (), y0: usize, y1: usize, band: &mut ScImg) {
            unsafe { (&*(ctx as *const F))(y0, y1, band) }
        }
        let _dg = pool.dispatch_guard.lock().unwrap();
        let ptr = img.pixels.as_mut_ptr();
        pool.shared.next_row.store(0, Ordering::Release);
        pool.shared.remaining.store(active - 1, Ordering::Release);
        {
            let mut g = pool.shared.lock.lock().unwrap();
            let next_epoch = g.epoch.wrapping_add(1);
            g.epoch = next_epoch;
            g.fun = trampoline::<F>;
            g.ctx = (f as *const F) as *const ();
            g.ptr = ptr;
            g.w = w;
            g.h = h;
            g.workers = active;
            pool.shared.epoch_atomic.store(next_epoch, Ordering::Release);
            pool.shared.wake.notify_all();
        }
        struct WaitWorkersGuard<'a>(&'a Shared);
        impl Drop for WaitWorkersGuard<'_> {
            fn drop(&mut self) {
                for _ in 0..4096 {
                    if self.0.remaining.load(Ordering::Acquire) == 0 { return; }
                    std::hint::spin_loop();
                }
                let mut dg = match self.0.done_lock.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                while self.0.remaining.load(Ordering::Acquire) != 0 {
                    dg = match self.0.done_cv.wait(dg) {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                }
            }
        }
        let _wait = WaitWorkersGuard(&pool.shared);
        run_tiles(trampoline::<F>, (f as *const F) as *const (), ptr, w, h, &pool.shared.next_row);
    }
}

#[inline(always)]
fn sc_dispatch_img<F: Fn(usize, usize, &mut ScImg) + Sync>(img: &mut ScImg, w: usize, h: usize, f: F) {
    sc_pool_rt::dispatch_img(img, w, h, &f);
}

// --- Systems, CLI, File, Process & String Builtins for Self-Hosting ---
fn sc_args_len() -> i64 { std::env::args().count() as i64 }
fn sc_arg_at(idx: i64) -> String {
    if idx < 0 { return String::new(); }
    std::env::args().nth(idx as usize).unwrap_or_default()
}
fn sc_pid() -> i64 { std::process::id() as i64 }
fn sc_exit_code(code: i64) -> i64 { std::process::exit(code as i32) }
fn sc_read_file(p: &str) -> String {
    if SC_SANDBOX_STRICT {
        return sc_sae_safe_read_text(p);
    }
    std::fs::read_to_string(p).unwrap_or_default()
}
fn sc_write_file(p: &str, c: &str) -> i64 {
    if SC_SANDBOX_STRICT {
        return sc_sae_safe_write_text(p, c);
    }
    if let Some(parent) = std::path::Path::new(p).parent() {
        if !parent.as_os_str().is_empty() { let _ = std::fs::create_dir_all(parent); }
    }
    if std::fs::write(p, c).is_ok() { 1 } else { 0 }
}
fn sc_file_exists(p: &str) -> bool {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(p).is_err() {
        return false;
    }
    std::path::Path::new(p).exists()
}
fn sc_remove_file(p: &str) -> i64 {
    if SC_SANDBOX_STRICT {
        if sc_sae_rt::check_path_safe(p).is_err() || !sc_sae_rt::is_allowed_ext(&sc_sae_rt::extract_ext_lower(p)) {
            return 0;
        }
    }
    if std::fs::remove_file(p).is_ok() { 1 } else { 0 }
}
fn sc_list_dir(d: &str) -> String {
    if SC_SANDBOX_STRICT && sc_sae_rt::check_path_safe(d).is_err() {
        return String::new();
    }
    let Ok(rd) = std::fs::read_dir(d) else { return String::new(); };
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|nm| !SC_SANDBOX_STRICT || sc_sae_rt::is_allowed_ext(&sc_sae_rt::extract_ext_lower(nm)))
        .collect();
    names.sort();
    names.join("\n")
}
fn sc_path_dir(p: &str) -> String {
    std::path::Path::new(p).parent().and_then(|x| x.to_str()).unwrap_or("").to_string()
}
fn sc_path_name(p: &str) -> String {
    std::path::Path::new(p).file_name().and_then(|x| x.to_str()).unwrap_or("").to_string()
}
fn sc_exe_dir() -> String {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_string_lossy().to_string())).unwrap_or_default()
}
fn sc_temp_dir() -> String { std::env::temp_dir().to_string_lossy().to_string() }
fn sc_exec_cmd(prog: &str, args_nl: &str) -> i64 {
    if SC_SANDBOX_STRICT {
        return -1;
    }
    let mut detach = false;
    let rest = if let Some(r) = args_nl.strip_prefix("__SC_DETACH__\n") {
        detach = true;
        r
    } else if args_nl == "__SC_DETACH__" {
        detach = true;
        ""
    } else {
        args_nl
    };
    let mut cmd = std::process::Command::new(prog);
    for a in rest.split('\n') {
        if !a.is_empty() { cmd.arg(a); }
    }
    if detach {
        return match cmd.spawn() {
            Ok(_) => 0,
            Err(_) => -1,
        };
    }
    match cmd.status() {
        Ok(st) => st.code().unwrap_or(if st.success() { 0 } else { 1 }) as i64,
        Err(_) => -1,
    }
}
fn sc_exec_capture(prog: &str, args_nl: &str) -> String {
    if SC_SANDBOX_STRICT {
        return "ERR:SANDBOX_EXEC_DENIED".into();
    }
    let mut cmd = std::process::Command::new(prog);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    for a in args_nl.split('\n') {
        if !a.is_empty() { cmd.arg(a); }
    }
    match cmd.output() {
        Ok(out) => {
            let mut s = String::from_utf8_lossy(&out.stdout).to_string();
            let err = String::from_utf8_lossy(&out.stderr);
            if !err.is_empty() {
                if !s.is_empty() && !s.ends_with('\n') { s.push('\n'); }
                s.push_str(&err);
            }
            s
        }
        Err(e) => format!("ERR_SPAWN: {}", e),
    }
}
fn sc_str_len(s: &str) -> i64 { s.len() as i64 }
fn sc_str_byte(s: &str, i: i64) -> i64 {
    if i < 0 { return -1; }
    s.as_bytes().get(i as usize).copied().map(|b| b as i64).unwrap_or(-1)
}
fn sc_str_slice(s: &str, a: i64, b: i64) -> String {
    let len = s.len();
    let lo = (a.max(0) as usize).min(len);
    let hi = (b.max(0) as usize).min(len);
    if lo >= hi { return String::new(); }
    let bytes = &s.as_bytes()[lo..hi];
    String::from_utf8_lossy(bytes).to_string()
}
#[inline(always)]
fn sc_str_find(h: &str, n: &str, from: i64) -> i64 {
    let start = (from.max(0) as usize).min(h.len());
    if n.is_empty() { return start as i64; }
    if h.is_char_boundary(start) {
        return h[start..].find(n).map(|o| (start + o) as i64).unwrap_or(-1);
    }
    let hb = h.as_bytes();
    let nb = n.as_bytes();
    if nb.len() > hb.len().saturating_sub(start) { return -1; }
    match hb[start..].windows(nb.len()).position(|w| w == nb) {
        Some(pos) => (start + pos) as i64,
        None => -1,
    }
}
fn sc_str_starts_with(s: &str, p: &str) -> bool { s.starts_with(p) }
fn sc_str_ends_with(s: &str, p: &str) -> bool { s.ends_with(p) }
fn sc_str_contains(s: &str, p: &str) -> bool { s.contains(p) }
fn sc_str_replace(s: &str, from: &str, to: &str) -> String { if from.is_empty() { s.to_string() } else { s.replace(from, to) } }
fn sc_str_trim(s: &str) -> String { s.trim().to_string() }
fn sc_str_from_byte(b: i64) -> String {
    let ch = (b.clamp(0, 127) as u8) as char;
    ch.to_string()
}
fn sc_str_to_int(s: &str) -> i64 { s.trim().parse::<i64>().unwrap_or(0) }
fn sc_str_to_float(s: &str) -> f64 { s.trim().parse::<f64>().unwrap_or(0.0) }
fn sc_str_split_count(s: &str, sep: &str) -> i64 {
    if s.is_empty() || sep.is_empty() { return if s.is_empty() { 0 } else { 1 }; }
    s.split(sep).count() as i64
}
fn sc_str_split_at(s: &str, sep: &str, idx: i64) -> String {
    if idx < 0 || sep.is_empty() { return String::new(); }
    s.split(sep).nth(idx as usize).unwrap_or("").to_string()
}
fn sc_str_escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
fn sc_str_quote(s: &str) -> String { format!("{:?}", s) }

#[inline(always)]
fn sc_select<T>(c: bool, a: T, b: T) -> T { if c { a } else { b } }

#[inline(always)] fn sc_bit_and(a: i64, b: i64) -> i64 { a & b }
#[inline(always)] fn sc_bit_or(a: i64, b: i64) -> i64 { a | b }
#[inline(always)] fn sc_bit_xor(a: i64, b: i64) -> i64 { a ^ b }
#[inline(always)] fn sc_bit_shl(a: i64, s: i64) -> i64 { a.wrapping_shl((s & 63) as u32) }
#[inline(always)] fn sc_bit_shr(a: i64, s: i64) -> i64 { a.wrapping_shr((s & 63) as u32) }

thread_local! {
    static SC_CALL_CTX: std::cell::Cell<u64> = const { std::cell::Cell::new(4u64 << 8) };
}

#[allow(dead_code)]
struct ScCallGuard(u64);
impl ScCallGuard {
    #[inline(always)]
    #[allow(dead_code)]
    fn enter(tag: u32) -> Self {
        let prev = SC_CALL_CTX.with(|c| c.get());
        let depth = (prev & 0xFF).saturating_add(1).min(255);
        let cfg = prev & 0x00FF_FFFF_00;
        let mix = ((prev >> 32) ^ (tag as u64)).wrapping_mul(0x9E37_79B1) & 0xFFFF_FFFF;
        let next = depth | cfg | (mix << 32);
        SC_CALL_CTX.with(|c| c.set(next));
        Self(prev)
    }
}
impl Drop for ScCallGuard {
    #[inline(always)]
    fn drop(&mut self) {
        SC_CALL_CTX.with(|c| c.set(self.0));
    }
}

#[inline(always)] #[allow(dead_code)]
fn sc_call_depth() -> i64 { SC_CALL_CTX.with(|c| (c.get() & 0xFF) as i64) }
#[inline(always)] #[allow(dead_code)]
fn sc_call_ctx() -> i64 { SC_CALL_CTX.with(|c| c.get() as i64) }
#[inline(always)] #[allow(dead_code)]
fn sc_call_set_stride(s: i64) -> i64 {
    let ns = (s.clamp(1, 16)) as u64;
    SC_CALL_CTX.with(|c| {
        let cur = c.get();
        let old = ((cur >> 8) & 0xFF) as i64;
        c.set((cur & !0xFF00) | (ns << 8));
        old
    })
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_set_mode(m: i64) -> i64 {
    let nm = (m.clamp(0, 3)) as u64;
    SC_CALL_CTX.with(|c| {
        let cur = c.get();
        let old = ((cur >> 16) & 0xF) as i64;
        c.set((cur & !(0xFu64 << 16)) | (nm << 16));
        old
    })
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_rel_shift(base_k: i64) -> u32 {
    SC_CALL_CTX.with(|c| {
        let v = c.get();
        let depth = (v & 0xFF) as i64;
        let stride = (((v >> 8) & 0xFF).max(1)) as i64;
        ((base_k.wrapping_add(depth.wrapping_mul(stride))) & 63) as u32
    })
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_shl(x: i64, base_k: i64) -> i64 {
    ((x as u64).wrapping_shl(sc_call_rel_shift(base_k))) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_shr(x: i64, base_k: i64) -> i64 {
    ((x as u64).wrapping_shr(sc_call_rel_shift(base_k))) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_ror(x: i64, base_k: i64) -> i64 {
    ((x as u64).rotate_right(sc_call_rel_shift(base_k))) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_mask(width: i64) -> i64 {
    let w = width.clamp(1, 63) as u32;
    let m = (1u64 << w) - 1;
    m.wrapping_shl(sc_call_rel_shift(0)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_slice(x: i64, width: i64) -> i64 {
    let w = width.clamp(1, 63) as u32;
    let m = (1u64 << w) - 1;
    (((x as u64).wrapping_shr(sc_call_rel_shift(0))) & m) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_pack_frame(parent: i64, val: i64, width: i64) -> i64 {
    let w = width.clamp(1, 63) as u32;
    let sh = sc_call_rel_shift(0);
    let m = (1u64 << w) - 1;
    (((parent as u64) & !(m.wrapping_shl(sh))) | (((val as u64) & m).wrapping_shl(sh))) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_bit_hash(x: i64) -> i64 {
    let ctx = SC_CALL_CTX.with(|c| c.get());
    let depth = ctx & 0xFF;
    let mut z = (x as u64) ^ ctx ^ depth.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_call_switch_key(packed: i64, width: i64) -> i64 { sc_call_slice(packed, width) }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_switch_idx(mask: i64) -> i64 {
    if mask == 0 { -1 } else { (mask as u64).trailing_zeros() as i64 }
}

#[inline(always)] #[allow(dead_code)] fn sc_bit_not(x: i64) -> i64 { !x }
#[inline(always)] #[allow(dead_code)] fn sc_bit_popcnt(x: i64) -> i64 { (x as u64).count_ones() as i64 }
#[inline(always)] #[allow(dead_code)] fn sc_bit_clz(x: i64) -> i64 { (x as u64).leading_zeros() as i64 }
#[inline(always)] #[allow(dead_code)] fn sc_bit_ctz(x: i64) -> i64 { (x as u64).trailing_zeros() as i64 }
#[inline(always)] #[allow(dead_code)] fn sc_bit_rol(x: i64, n: i64) -> i64 { (x as u64).rotate_left((n & 63) as u32) as i64 }
#[inline(always)] #[allow(dead_code)] fn sc_bit_ror(x: i64, n: i64) -> i64 { (x as u64).rotate_right((n & 63) as u32) as i64 }
#[inline(always)] #[allow(dead_code)] fn sc_bit_rev(x: i64) -> i64 { (x as u64).reverse_bits() as i64 }
#[inline(always)] #[allow(dead_code)] fn sc_bit_bswap(x: i64) -> i64 { (x as u64).swap_bytes() as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_pdep(src: i64, mask: i64) -> i64 {
    let mut s = src as u64;
    let mut m = mask as u64;
    let mut res = 0u64;
    while m != 0 {
        let lsb = m & m.wrapping_neg();
        if (s & 1) != 0 { res |= lsb; }
        s >>= 1;
        m &= m - 1;
    }
    res as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_pext(src: i64, mask: i64) -> i64 {
    let s = src as u64;
    let mut m = mask as u64;
    let mut res = 0u64;
    let mut k = 0u32;
    while m != 0 {
        let lsb = m & m.wrapping_neg();
        if (s & lsb) != 0 { res |= 1u64 << k; }
        k += 1;
        m &= m - 1;
    }
    res as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_blend(a: i64, b: i64, mask: i64) -> i64 { (a & !mask) | (b & mask) }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_field_get(x: i64, off: i64, len: i64) -> i64 {
    let o = (off & 63) as u32;
    let l = len.clamp(1, 64) as u32;
    let m = if l >= 64 { u64::MAX } else { (1u64 << l) - 1 };
    (((x as u64) >> o) & m) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_field_set(dst: i64, val: i64, off: i64, len: i64) -> i64 {
    let o = (off & 63) as u32;
    let l = len.clamp(1, 64) as u32;
    let m = if l >= 64 { u64::MAX } else { (1u64 << l) - 1 };
    let sm = m.wrapping_shl(o);
    (((dst as u64) & !sm) | (((val as u64) & m).wrapping_shl(o))) as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_bit_gray_enc(x: i64) -> i64 { ((x as u64) ^ ((x as u64) >> 1)) as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_gray_dec(g: i64) -> i64 {
    let mut v = g as u64;
    v ^= v >> 1;
    v ^= v >> 2;
    v ^= v >> 4;
    v ^= v >> 8;
    v ^= v >> 16;
    v ^= v >> 32;
    v as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_zigzag_enc(x: i64) -> i64 { (x << 1) ^ (x >> 63) }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_zigzag_dec(u: i64) -> i64 { (((u as u64) >> 1) as i64) ^ -(u & 1) }

#[inline(always)]
fn sc_part1by1_64(n: i64) -> u64 {
    let mut x = (n as u64) & 0x0000_0000_FFFF_FFFF;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8))  & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4))  & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2))  & 0x3333_3333_3333_3333;
    x = (x | (x << 1))  & 0x5555_5555_5555_5555;
    x
}
#[inline(always)]
fn sc_compact1by1_64(mut x: u64) -> i64 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1))  & 0x3333_3333_3333_3333;
    x = (x | (x >> 2))  & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4))  & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8))  & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    x as i64
}
#[inline(always)]
fn sc_part1by2_64(n: i64) -> u64 {
    let mut x = (n as u64) & 0x1F_FFFF;
    x = (x | (x << 32)) & 0x001F_0000_0000_FFFF;
    x = (x | (x << 16)) & 0x001F_0000_FF00_00FF;
    x = (x | (x << 8))  & 0x100F_00F0_0F00_F00F;
    x = (x | (x << 4))  & 0x10C3_0C30_C30C_30C3;
    x = (x | (x << 2))  & 0x1249_2492_4924_9249;
    x
}
#[inline(always)]
fn sc_compact1by2_64(mut x: u64) -> i64 {
    x &= 0x1249_2492_4924_9249;
    x = (x | (x >> 2))  & 0x10C3_0C30_C30C_30C3;
    x = (x | (x >> 4))  & 0x100F_00F0_0F00_F00F;
    x = (x | (x >> 8))  & 0x001F_0000_FF00_00FF;
    x = (x | (x >> 16)) & 0x001F_0000_0000_FFFF;
    x = (x | (x >> 32)) & 0x1F_FFFF;
    x as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_morton2_enc(x: i64, y: i64) -> i64 { (sc_part1by1_64(x) | (sc_part1by1_64(y) << 1)) as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_morton2_dec_x(m: i64) -> i64 { sc_compact1by1_64(m as u64) }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_morton2_dec_y(m: i64) -> i64 { sc_compact1by1_64((m as u64) >> 1) }
#[inline(always)] #[allow(dead_code)]
fn sc_bit_morton3_enc(x: i64, y: i64, z: i64) -> i64 {
    (sc_part1by2_64(x) | (sc_part1by2_64(y) << 1) | (sc_part1by2_64(z) << 2)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_morton3_dec(m: i64, axis: i64) -> i64 {
    sc_compact1by2_64((m as u64) >> (axis.clamp(0, 2) as u32))
}

#[inline(always)] #[allow(dead_code)]
fn sc_swar_pack4(a: i64, b: i64, c: i64, d: i64) -> i64 {
    (((a as u64) & 0xFFFF)
        | (((b as u64) & 0xFFFF) << 16)
        | (((c as u64) & 0xFFFF) << 32)
        | (((d as u64) & 0xFFFF) << 48)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_swar_unpack4(p: i64, lane: i64) -> i64 {
    (((p as u64) >> ((lane & 3) * 16)) & 0xFFFF) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_swar_add4(a: i64, b: i64) -> i64 {
    let au = a as u64;
    let bu = b as u64;
    let m = 0x7FFF_7FFF_7FFF_7FFFu64;
    (((au & m).wrapping_add(bu & m)) ^ ((au ^ bu) & 0x8000_8000_8000_8000u64)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_swar_sub4(a: i64, b: i64) -> i64 {
    let au = a as u64;
    let bu = b as u64;
    let m = 0x7FFF_7FFF_7FFF_7FFFu64;
    let hi = 0x8000_8000_8000_8000u64;
    ((((au | hi).wrapping_sub(bu & m)) ^ ((au ^ !bu) & hi))) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_swar_avg4(a: i64, b: i64) -> i64 {
    let au = a as u64;
    let bu = b as u64;
    ((au & bu).wrapping_add(((au ^ bu) & 0xFFFE_FFFE_FFFE_FFFEu64) >> 1)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_swar_shl4(p: i64, k: i64) -> i64 {
    let sh = k.clamp(0, 15) as u32;
    let mask = ((0xFFFFu64 >> sh) & 0xFFFF) * 0x0001_0001_0001_0001u64;
    (((p as u64) & mask) << sh) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_swar_shr4(p: i64, k: i64) -> i64 {
    let sh = k.clamp(0, 15) as u32;
    let mask = (0xFFFFu64 << sh & 0xFFFF) * 0x0001_0001_0001_0001u64;
    (((p as u64) & mask) >> sh) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_swar_rgba_lerp(c0: i64, c1: i64, t8: i64) -> i64 {
    let t = t8.clamp(0, 256) as u64;
    let inv = 256u64 - t;
    let a = c0 as u64;
    let b = c1 as u64;
    let rb = (((a & 0x00FF_00FFu64) * inv + (b & 0x00FF_00FFu64) * t) >> 8) & 0x00FF_00FFu64;
    let ga = ((((a >> 8) & 0x00FF_00FFu64) * inv + ((b >> 8) & 0x00FF_00FFu64) * t) & 0xFF00_FF00u64);
    (rb | ga) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_bayer4(x: i64, y: i64) -> f64 {
    let xi = (x & 3) as u32;
    let yi = (y & 3) as u32;
    let xxy = xi ^ yi;
    let b = ((yi & 1) << 3) | ((xxy & 1) << 2) | ((yi & 2) << 0) | ((xxy & 2) >> 1);
    (b as f64 + 0.5) * 0.0625
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_hash_f01(x: i64, y: i64, z: i64) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 11) as f64) * (1.0 / 9007199254740992.0)
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_pack_sdf64(op: i64, mat: i64, v: ScVec3, lo: f64, hi: f64) -> i64 {
    let inv = 1.0 / (hi - lo).abs().max(1e-12);
    let qx = ((((v.0[0] - lo) * inv).clamp(0.0, 1.0)) * 262143.0 + 0.5) as u64 & 0x3_FFFF;
    let qy = ((((v.0[1] - lo) * inv).clamp(0.0, 1.0)) * 262143.0 + 0.5) as u64 & 0x3_FFFF;
    let qz = ((((v.0[2] - lo) * inv).clamp(0.0, 1.0)) * 262143.0 + 0.5) as u64 & 0x3_FFFF;
    let kop = (op as u64) & 0xF;
    let kmat = (mat as u64) & 0x3F;
    (kop | (kmat << 4) | (qx << 10) | (qy << 28) | (qz << 46)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_bit_unpack_sdf_pos(p: i64, lo: f64, hi: f64) -> ScVec3 {
    let scale = (hi - lo) / 262143.0;
    let pu = p as u64;
    ScVec3([
        lo + (((pu >> 10) & 0x3_FFFF) as f64) * scale,
        lo + (((pu >> 28) & 0x3_FFFF) as f64) * scale,
        lo + (((pu >> 46) & 0x3_FFFF) as f64) * scale,
    ])
}

#[inline(always)] #[allow(dead_code)]
fn sc_isqrt_u128(n: u128) -> u128 {
    if n < 2 { return n; }
    let sh = ((128 - n.leading_zeros() + 1) / 2).min(63);
    let mut x = 1u128 << sh;
    if x * x <= n && sh == 63 {
        // Handle numbers close to u128::MAX safely if ever reached
        x = 1u128 << 64;
    }
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x { return x; }
        x = nx;
    }
}
#[inline(always)] #[allow(dead_code)]
fn sc_icbrt_u128(n: u128) -> u128 {
    if n == 0 { return 0; }
    let bits = 128 - n.leading_zeros();
    let mut lo = 1u128;
    let mut hi = 1u128 << ((bits + 2) / 3).min(42);
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if mid.checked_mul(mid).and_then(|sq| sq.checked_mul(mid)).map_or(false, |cb| cb <= n) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_num_i128(s: i64, k: i128) -> i128 {
    if k <= 0 { return 0; }
    let d = (s.max(3) - 2) as i128;
    k * (d * k - (d - 2)) / 2
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_num(s: i64, k: i64) -> i64 { sc_poly_num_i128(s, k as i128) as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly_shell(s: i64, n: i64) -> i64 {
    if n <= 1 { return 1; }
    let d = (s.max(3) - 2) as i128;
    let disc = 8 * d * (n as i128 - 1) + (d - 2) * (d - 2);
    let r = sc_isqrt_u128(disc.max(0) as u128) as i128;
    ((r + d - 2) / (2 * d) + 1) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_enc(s: i64, a: i64, b: i64) -> i64 {
    let aa = a.max(1) as i64;
    let bb = b.max(1) as i64;
    let d = s.max(3) - 2;
    match d {
        1 => {
            let k = aa + bb - 1;
            k.wrapping_mul(k + 1) / 2 + 1 - bb
        }
        2 => {
            let k = aa + (bb >> 1);
            k.wrapping_mul(k) + 1 - bb
        }
        4 => {
            let k = aa + ((bb + 2) >> 2);
            (k.wrapping_mul(4 * k - 2) >> 1) + 1 - bb
        }
        8 => {
            let k = aa + ((bb + 6) >> 3);
            (k.wrapping_mul(8 * k - 6) >> 1) + 1 - bb
        }
        16 => {
            let k = aa + ((bb + 14) >> 4);
            (k.wrapping_mul(16 * k - 14) >> 1) + 1 - bb
        }
        32 => {
            let k = aa + ((bb + 30) >> 5);
            (k.wrapping_mul(32 * k - 30) >> 1) + 1 - bb
        }
        _ => {
            let d128 = d as i128;
            let k = (aa as i128) + ((bb as i128) + d128 - 2) / d128;
            (sc_poly_num_i128(s, k) + 1 - (bb as i128)) as i64
        }
    }
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_dec_a(s: i64, n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let d = (s.max(3) - 2) as i128;
    let k = sc_poly_shell(s, n.max(1)) as i128;
    let r = nn - sc_poly_num_i128(s, k - 1);
    ((r - 1) / d + 1) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_dec_b(s: i64, n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = sc_poly_shell(s, n.max(1)) as i128;
    (sc_poly_num_i128(s, k) + 1 - nn) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_tri_enc(a: i64, b: i64) -> i64 {
    let aa = a.max(1) as i128;
    let bb = b.max(1) as i128;
    let k = aa + bb - 1;
    (k * (k + 1) / 2 + 1 - bb) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_tri_dec_a(n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = ((sc_isqrt_u128((8 * nn - 7) as u128) as i128) - 1) / 2 + 1;
    (nn - (k - 1) * k / 2) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_tri_dec_b(n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = ((sc_isqrt_u128((8 * nn - 7) as u128) as i128) - 1) / 2 + 1;
    (k * (k + 1) / 2 + 1 - nn) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_sq_enc(a: i64, b: i64) -> i64 {
    let aa = a.max(1) as i128;
    let bb = b.max(1) as i128;
    let k = aa + (bb >> 1);
    (k * k + 1 - bb) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_sq_dec_a(n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = (sc_isqrt_u128((nn - 1) as u128) as i128) + 1;
    (((nn - (k - 1) * (k - 1)) + 1) >> 1) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_sq_dec_b(n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = (sc_isqrt_u128((nn - 1) as u128) as i128) + 1;
    (k * k + 1 - nn) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_cheb_enc(a: i64, b: i64) -> i64 {
    let aa = a.max(1) as i128;
    let bb = b.max(1) as i128;
    let k = aa.max(bb);
    if aa < k { ((k - 1) * (k - 1) + aa) as i64 } else { (k * k + 1 - bb) as i64 }
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_cheb_dec_a(n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = (sc_isqrt_u128((nn - 1) as u128) as i128) + 1;
    let r = nn - (k - 1) * (k - 1);
    (if r <= k { r } else { k }) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_cheb_dec_b(n: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = (sc_isqrt_u128((nn - 1) as u128) as i128) + 1;
    let r = nn - (k - 1) * (k - 1);
    (if r <= k { k } else { 2 * k - r }) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_hex_enc(q: i64, r: i64) -> i64 {
    let qq = q as i128;
    let rr = r as i128;
    let rad = qq.abs().max(rr.abs()).max((qq + rr).abs());
    if rad == 0 { return 1; }
    let base = 2 + 3 * rad * (rad - 1);
    let (side, u) = if rr >= 0 && qq > 0 && qq + rr == rad {
        (0, rr)
    } else if rr == rad && qq <= 0 && -qq < rad {
        (1, -qq)
    } else if qq == -rad && rr > 0 {
        (2, rad - rr)
    } else if rr <= 0 && qq < 0 && qq + rr == -rad {
        (3, -rr)
    } else if rr == -rad && qq >= 0 && qq < rad {
        (4, qq)
    } else {
        (5, rad + rr)
    };
    (base + side * rad + u) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_hex_dec(n: i64) -> (i64, i64) {
    if n <= 1 { return (0, 0); }
    let nn = n as i128;
    let rad = ((sc_isqrt_u128((12 * nn - 15) as u128) as i128) + 3) / 6;
    let t = nn - (2 + 3 * rad * (rad - 1));
    let side = t / rad;
    let u = t % rad;
    match side {
        0 => ((rad - u) as i64, u as i64),
        1 => ((-u) as i64, rad as i64),
        2 => ((-rad) as i64, (rad - u) as i64),
        3 => ((-rad + u) as i64, (-u) as i64),
        4 => (u as i64, (-rad) as i64),
        _ => (rad as i64, (-rad + u) as i64),
    }
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_hex_dec_q(n: i64) -> i64 { sc_poly_hex_dec(n).0 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly_hex_dec_r(n: i64) -> i64 { sc_poly_hex_dec(n).1 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly_dia_enc(x: i64, y: i64) -> i64 {
    let xx = x as i128;
    let yy = y as i128;
    let rad = xx.abs() + yy.abs();
    if rad == 0 { return 1; }
    let base = 2 + 2 * rad * (rad - 1);
    let (side, u) = if xx > 0 && yy >= 0 {
        (0, yy)
    } else if xx <= 0 && yy > 0 {
        (1, -xx)
    } else if xx < 0 && yy <= 0 {
        (2, -yy)
    } else {
        (3, xx)
    };
    (base + side * rad + u) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_dia_dec(n: i64) -> (i64, i64) {
    if n <= 1 { return (0, 0); }
    let nn = n as i128;
    let rad = ((sc_isqrt_u128((8 * nn - 12) as u128) as i128) + 2) / 4;
    let t = nn - (2 + 2 * rad * (rad - 1));
    let side = t / rad;
    let u = t % rad;
    match side {
        0 => ((rad - u) as i64, u as i64),
        1 => ((-u) as i64, (rad - u) as i64),
        2 => ((-rad + u) as i64, (-u) as i64),
        _ => (u as i64, (-rad + u) as i64),
    }
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_dia_dec_x(n: i64) -> i64 { sc_poly_dia_dec(n).0 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly_dia_dec_y(n: i64) -> i64 { sc_poly_dia_dec(n).1 }
#[inline(always)] #[allow(dead_code)]
fn sc_tet_num(k: i128) -> i128 { if k <= 0 { 0 } else { k * (k + 1) * (k + 2) / 6 } }
#[inline(always)] #[allow(dead_code)]
fn sc_poly_tet_enc(a: i64, b: i64, c: i64) -> i64 {
    let (aa, bb, cc) = (a.max(1) as i128, b.max(1) as i128, c.max(1) as i128);
    let k = aa + bb + cc - 2;
    (sc_tet_num(k - 1) + (sc_poly_tri_enc(aa as i64, bb as i64) as i128)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_tet_dec(n: i64, axis: i64) -> i64 {
    let nn = n.max(1) as i128;
    let mut k = (sc_icbrt_u128((6 * nn) as u128) as i128).max(1);
    while sc_tet_num(k) < nn { k += 1; }
    while k > 1 && sc_tet_num(k - 1) >= nn { k -= 1; }
    let rem = (nn - sc_tet_num(k - 1)) as i64;
    let a = sc_poly_tri_dec_a(rem);
    let b = sc_poly_tri_dec_b(rem);
    match axis { 0 => a, 1 => b, _ => (k as i64) + 2 - a - b }
}
#[inline(always)] #[allow(dead_code)]
fn sc_pyr_num(k: i128) -> i128 { if k <= 0 { 0 } else { k * (k + 1) * (2 * k + 1) / 6 } }
#[inline(always)] #[allow(dead_code)]
fn sc_poly_pyr_enc(a: i64, b: i64, c: i64) -> i64 {
    let (aa, bb, cc) = (a.max(1) as i128, b.max(1) as i128, c.max(1) as i128);
    let k = aa.max(bb) + cc - 1;
    (sc_pyr_num(k - 1) + (sc_poly_cheb_enc(aa as i64, bb as i64) as i128)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_pyr_dec(n: i64, axis: i64) -> i64 {
    let nn = n.max(1) as i128;
    let mut k = (sc_icbrt_u128((3 * nn) as u128) as i128).max(1);
    while sc_pyr_num(k) < nn { k += 1; }
    while k > 1 && sc_pyr_num(k - 1) >= nn { k -= 1; }
    let rem = (nn - sc_pyr_num(k - 1)) as i64;
    let a = sc_poly_cheb_dec_a(rem);
    let b = sc_poly_cheb_dec_b(rem);
    match axis { 0 => a, 1 => b, _ => (k as i64) + 1 - a.max(b) }
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_cube_enc(a: i64, b: i64, c: i64) -> i64 {
    let (aa, bb, cc) = (a.max(1) as i128, b.max(1) as i128, c.max(1) as i128);
    let m = aa.max(bb).max(cc);
    let base = (m - 1) * (m - 1) * (m - 1);
    if cc == m {
        (base + (aa - 1) * m + bb) as i64
    } else if bb == m {
        (base + m * m + (aa - 1) * (m - 1) + cc) as i64
    } else {
        (base + m * m + m * (m - 1) + (bb - 1) * (m - 1) + cc) as i64
    }
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_cube_dec(n: i64, axis: i64) -> i64 {
    let nn = n.max(1) as i128;
    let k = (sc_icbrt_u128((nn - 1) as u128) as i128) + 1;
    let mut r = nn - 1 - (k - 1) * (k - 1) * (k - 1);
    let (a, b, c) = if r < k * k {
        (r / k + 1, r % k + 1, k)
    } else {
        r -= k * k;
        if r < k * (k - 1) {
            (r / (k - 1) + 1, k, r % (k - 1) + 1)
        } else {
            r -= k * (k - 1);
            (k, r / (k - 1) + 1, r % (k - 1) + 1)
        }
    };
    match axis { 0 => a as i64, 1 => b as i64, _ => c as i64 }
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_proc_f01(s: i64, a: i64, b: i64) -> f64 {
    let za = sc_bit_zigzag_enc(a) + 1;
    let zb = sc_bit_zigzag_enc(b) + 1;
    let n = sc_poly_enc(s, za, zb) as u64;
    let mut z = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (s as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / 9007199254740992.0)
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly_call_enc(a: i64, b: i64) -> i64 {
    let d = sc_call_depth();
    let s = 3 + (d % 14);
    let za = sc_bit_zigzag_enc(a) + 1;
    let zb = sc_bit_zigzag_enc(b) + 1;
    sc_poly_enc(s, za, zb)
}

const SC_P4_M0: u64 = 0x1111_1111_1111_1111;
const SC_P4_M2: u64 = 0x4444_4444_4444_4444;
const SC_P4_M3: u64 = 0x8888_8888_8888_8888;
const SC_P4_LO2: u64 = 0x3333_3333_3333_3333;
const SC_P8_B0: u64 = 0x0101_0101_0101_0101;
const SC_P8_BL4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
const SC_P8_BM4: u64 = 0x1010_1010_1010_1010;
const SC_P8_BL5: u64 = 0x2020_2020_2020_2020;
const SC_P8_MSB: u64 = 0x8080_8080_8080_8080;
const SC_P8_LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;

#[inline(always)] #[allow(dead_code)]
fn sc_p4_expand(b0: u64) -> u64 { let m = b0 | (b0 << 1); m | (m << 2) }
#[inline(always)] #[allow(dead_code)]
fn sc_p4_kbits(n: u64) -> (u64, u64) {
    let n0 = n & SC_P4_M0;
    let n1 = (n >> 1) & SC_P4_M0;
    let n2 = (n >> 2) & SC_P4_M0;
    let n3 = (n >> 3) & SC_P4_M0;
    let k1 = n3 | n2;
    (k1, (n3 & (n2 | n1 | n0)) | (!k1 & (n1 | n0)))
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_cheb_enc16(pairs: i64) -> i64 {
    let p = pairs as u64;
    let a = (p >> 2) & SC_P4_LO2;
    let b = p & SC_P4_LO2;
    let gm = sc_p4_expand((((a | SC_P4_M2) - b) >> 2) & SC_P4_M0);
    let k = (a & gm) | (b & !gm);
    let (k0, k1) = (k & SC_P4_M0, (k >> 1) & SC_P4_M0);
    let k2 = ((k1 & k0) << 3) | ((k1 & !k0) << 2) | k0;
    ((k2 + k + a) - b) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_cheb_dec16(n: i64) -> i64 {
    let nv = n as u64;
    let (k1, k0) = sc_p4_kbits(nv);
    let k = (k1 << 1) | k0;
    let k2 = ((k1 & k0) << 3) | ((k1 & !k0) << 2) | k0;
    let r = nv - k2;
    let gm = sc_p4_expand((((r | SC_P4_M3) - k) >> 3) & SC_P4_M0);
    let a = (k & gm) | (r & !gm);
    let b = (((k & gm) << 1) - (r & gm)) | (k & !gm);
    ((a << 2) | b) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_snake_enc16(pairs: i64) -> i64 {
    let p = pairs as u64;
    let a = (p >> 2) & SC_P4_LO2;
    let b = p & SC_P4_LO2;
    let gm = sc_p4_expand((((a | SC_P4_M2) - b) >> 2) & SC_P4_M0);
    let k = (a & gm) | (b & !gm);
    let sm = sc_p4_expand(k & SC_P4_M0);
    let sw = ((p >> 2) & SC_P4_LO2) | ((p & SC_P4_LO2) << 2);
    sc_poly4_cheb_enc16(((sw & sm) | (p & !sm)) as i64)
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_snake_dec16(n: i64) -> i64 {
    let nv = n as u64;
    let (_, k0) = sc_p4_kbits(nv);
    let sm = sc_p4_expand(k0);
    let c = sc_poly4_cheb_dec16(n) as u64;
    let sw = ((c >> 2) & SC_P4_LO2) | ((c & SC_P4_LO2) << 2);
    ((sw & sm) | (c & !sm)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_p4_gather(mut x: u64) -> u64 {
    x &= SC_P4_LO2;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
}
#[inline(always)] #[allow(dead_code)]
fn sc_p4_scatter(v: u64) -> u64 {
    let mut x = v & 0x0000_0000_FFFF_FFFF;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    (x | (x << 2)) & SC_P4_LO2
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_split_a16(pairs: i64) -> i64 { sc_p4_gather((pairs as u64) >> 2) as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_split_b16(pairs: i64) -> i64 { sc_p4_gather(pairs as u64) as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_fuse16(a: i64, b: i64) -> i64 { ((sc_p4_scatter(a as u64) << 2) | sc_p4_scatter(b as u64)) as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly4_conflict_mask16(n: i64) -> i64 {
    let nv = n as u64;
    let (n0, n1, n2, n3) = (nv & SC_P4_M0, (nv >> 1) & SC_P4_M0, (nv >> 2) & SC_P4_M0, (nv >> 3) & SC_P4_M0);
    ((n0 ^ SC_P4_M0) & ((n1 & (n3 ^ SC_P4_M0)) | (n3 & n2 & (n1 ^ SC_P4_M0)))) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly2_cheb_enc32(pairs: i64) -> i64 { let p = pairs as u64; (p ^ ((p >> 1) & 0x5555_5555_5555_5555)) as i64 }
#[inline(always)] #[allow(dead_code)]
fn sc_poly2_cheb_dec32(n: i64) -> i64 { sc_poly2_cheb_enc32(n) }
#[inline(always)] #[allow(dead_code)]
fn sc_p8_u8_ge(x: u64, y: u64) -> u64 {
    let (xb, yb) = (x & SC_P8_MSB, y & SC_P8_MSB);
    let d7 = ((x & SC_P8_LO7) | SC_P8_MSB) - (y & SC_P8_LO7);
    (((xb & !yb) | (!(xb ^ yb) & d7)) >> 7) & SC_P8_B0
}
#[inline(always)] #[allow(dead_code)]
fn sc_p8_sqrt(n: u64) -> (u64, u64) {
    let (mut k, mut k2) = (0u64, 0u64);
    for (s_bit, add_k2, sh) in [(8u64, SC_P8_B0 << 6, 0u32), (4, SC_P8_B0 << 4, 3), (2, SC_P8_B0 << 2, 2), (1, SC_P8_B0, 1)] {
        let tk2 = if sh == 0 { add_k2 } else { k2 + (k << sh) + add_k2 };
        let m = sc_p8_u8_ge(n, tk2).wrapping_mul(0xFF);
        k += m & (SC_P8_B0 * s_bit);
        k2 = (tk2 & m) | (k2 & !m);
    }
    (k, k2)
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly8_snake_enc8(pairs: i64) -> i64 {
    let p0 = pairs as u64;
    let (a0, b0) = ((p0 >> 4) & SC_P8_BL4, p0 & SC_P8_BL4);
    let gm0 = ((((a0 | SC_P8_BM4) - b0) >> 4) & SC_P8_B0).wrapping_mul(0xFF);
    let k = (a0 & gm0) | (b0 & !gm0);
    let sm = (k & SC_P8_B0).wrapping_mul(0xFF);
    let sw = ((p0 >> 4) & SC_P8_BL4) | ((p0 & SC_P8_BL4) << 4);
    let p = (sw & sm) | (p0 & !sm);
    let (a, b) = ((p >> 4) & SC_P8_BL4, p & SC_P8_BL4);
    let (k0, k1, k2, k3) = (k & SC_P8_B0, (k >> 1) & SC_P8_B0, (k >> 2) & SC_P8_B0, (k >> 3) & SC_P8_B0);
    let diag = (k3 << 6) | (k2 << 4) | (k1 << 2) | k0;
    let cross = ((k3 & k2) << 6) + ((k3 & k1) << 5) + (((k3 & k0) + (k2 & k1)) << 4) + ((k2 & k0) << 3) + ((k1 & k0) << 2);
    (((diag + cross) + k + a) - b) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_poly8_snake_dec8(n: i64) -> i64 {
    let nv = n as u64;
    let (k, k2) = sc_p8_sqrt(nv);
    let r = nv - k2;
    let gm = ((((r | SC_P8_BL5) - k) >> 5) & SC_P8_B0).wrapping_mul(0xFF);
    let a = (k & gm) | (r & !gm);
    let b = (((k & gm) << 1) - (r & gm)) | (k & !gm);
    let c = (a << 4) | b;
    let sm = (k & SC_P8_B0).wrapping_mul(0xFF);
    let sw = ((c >> 4) & SC_P8_BL4) | ((c & SC_P8_BL4) << 4);
    ((sw & sm) | (c & !sm)) as i64
}

const SC_ALTBT_M0: u64 = 0x1249_2492_4924_9249;
const SC_ALTBT_M1: u64 = 0x2492_4924_9249_2492;
const SC_ALTBT_M2: u64 = 0x4924_9249_2492_4924;
const SC_ALTBT_M01: u64 = 0x36DB_6DB6_DB6D_B6DB;
const SC_ALTBT_M12: u64 = 0x6DB6_DB6D_B6DB_6DB6;
const SC_ALTBT_ALL63: u64 = 0x7FFF_FFFF_FFFF_FFFF;

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_radix(mode: i64, pos: i64) -> i64 {
    let m = mode.clamp(0, 3);
    let p = pos.max(0);
    if ((m + p) & 1) == 0 { 2 } else { 3 }
}

#[allow(dead_code)]
fn sc_altbt_digits_lsb(mode: i64, n: i64) -> Vec<u8> {
    let m = mode.clamp(0, 3);
    let mut v = n.max(0) as u64;
    let mut out = Vec::new();
    if m < 2 {
        if v == 0 {
            out.push(0);
            return out;
        }
        let mut pos = 0i64;
        while v > 0 {
            let r = if ((m + pos) & 1) == 0 { 2u64 } else { 3u64 };
            out.push((v % r) as u8);
            v /= r;
            pos += 1;
        }
    } else {
        let mut pos = 0i64;
        while v > 0 {
            let r = if ((m + pos) & 1) == 0 { 2u64 } else { 3u64 };
            let vm1 = v - 1;
            out.push(((vm1 % r) + 1) as u8);
            v = vm1 / r;
            pos += 1;
        }
    }
    out
}

#[allow(dead_code)]
fn sc_altbt_len(mode: i64, n: i64) -> i64 {
    sc_altbt_digits_lsb(mode, n).len() as i64
}

#[allow(dead_code)]
fn sc_altbt_str(mode: i64, n: i64) -> String {
    let ds = sc_altbt_digits_lsb(mode, n);
    let mut s = String::with_capacity(ds.len());
    for &d in ds.iter().rev() {
        s.push((b'0' + d) as char);
    }
    s
}

#[allow(dead_code)]
fn sc_altbt_digit(mode: i64, n: i64, pos: i64) -> i64 {
    if pos < 0 { return 0; }
    let ds = sc_altbt_digits_lsb(mode, n);
    ds.get(pos as usize).copied().unwrap_or(0) as i64
}

#[allow(dead_code)]
fn sc_altbt_pack(mode: i64, n: i64) -> i64 {
    let m = mode.clamp(0, 3);
    let ds = sc_altbt_digits_lsb(m, n);
    let is_bij = m >= 2;
    let max_lanes = if is_bij { 19usize } else { 21usize };
    let mut packed = 0u64;
    let is_tb = (m & 1) == 1;
    let len = ds.len().min(max_lanes * 2);
    let mut k = 0usize;
    while k * 2 < len && k < max_lanes {
        let d0 = (ds[k * 2] as u64).saturating_sub(if is_bij { 1 } else { 0 });
        let d1 = if k * 2 + 1 < len {
            (ds[k * 2 + 1] as u64).saturating_sub(if is_bij { 1 } else { 0 })
        } else {
            0
        };
        let lane = if is_tb {
            (d0 & 3) | ((d1 & 1) << 2)
        } else {
            (d0 & 1) | ((d1 & 3) << 1)
        };
        packed |= lane << (k * 3);
        k += 1;
    }
    if is_bij {
        packed |= ((len as u64) & 0x3F) << 57;
    }
    packed as i64
}

#[allow(dead_code)]
fn sc_altbt_unpack(mode: i64, packed: i64) -> i64 {
    let m = mode.clamp(0, 3);
    let pu = packed as u64;
    let is_bij = m >= 2;
    let is_tb = (m & 1) == 1;
    if !is_bij {
        let mut acc = 0u64;
        for k in (0..21).rev() {
            let lane = (pu >> (k * 3)) & 7;
            let val = if is_tb {
                let t = (lane & 3).min(2);
                let b = (lane >> 2) & 1;
                t + 3 * b
            } else {
                let b = lane & 1;
                let t = ((lane >> 1) & 3).min(2);
                b + 2 * t
            };
            acc = acc.wrapping_mul(6).wrapping_add(val);
        }
        acc as i64
    } else {
        let len = (((pu >> 57) & 0x3F) as usize).min(38);
        let mut acc = 0u64;
        for pos in (0..len).rev() {
            let k = pos / 2;
            let lane = (pu >> (k * 3)) & 7;
            let norm = if (pos & 1) == 0 {
                if is_tb { (lane & 3).min(2) } else { lane & 1 }
            } else if is_tb {
                (lane >> 2) & 1
            } else {
                ((lane >> 1) & 3).min(2)
            };
            let r = if ((m + (pos as i64)) & 1) == 0 { 2u64 } else { 3u64 };
            acc = acc.wrapping_mul(r).wrapping_add(norm + 1);
        }
        acc as i64
    }
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_add(a: i64, b: i64) -> i64 {
    let au = (a as u64) & SC_ALTBT_ALL63;
    let bu = (b as u64) & SC_ALTBT_ALL63;
    let lo = (au & SC_ALTBT_M01).wrapping_add(bu & SC_ALTBT_M01);
    let hi_xor = (au ^ bu) & SC_ALTBT_M2;
    let hi_both = (au & bu) & SC_ALTBT_M2;
    let c_lo_hi = lo & hi_xor;
    let raw3 = lo ^ hi_xor;
    let ov8 = (hi_both | c_lo_hi) >> 2;
    let ov6 = ((raw3 >> 2) & (raw3 >> 1)) & SC_ALTBT_M0 & !ov8;
    let res = raw3.wrapping_add(ov8 << 1) ^ ov6.wrapping_mul(6);
    (res & SC_ALTBT_ALL63) as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_sub(a: i64, b: i64) -> i64 {
    let bu = (b as u64) & SC_ALTBT_ALL63;
    let nz = (bu | (bu >> 1) | (bu >> 2)) & SC_ALTBT_M0;
    let neg_b = nz.wrapping_mul(6).wrapping_sub(bu);
    sc_altbt_swar_add(a, neg_b as i64)
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_xor(a: i64, b: i64) -> i64 {
    let au = (a as u64) & SC_ALTBT_ALL63;
    let bu = (b as u64) & SC_ALTBT_ALL63;
    let rb = (au ^ bu) & SC_ALTBT_M0;
    let a0 = (au & SC_ALTBT_M1) >> 1;
    let a1 = (au & SC_ALTBT_M2) >> 2;
    let b0 = (bu & SC_ALTBT_M1) >> 1;
    let b1 = (bu & SC_ALTBT_M2) >> 2;
    let az = !(a0 | a1) & SC_ALTBT_M0;
    let bz = !(b0 | b1) & SC_ALTBT_M0;
    let r0 = (az & b0) | (a0 & bz) | (a1 & b1);
    let r1 = (az & b1) | (a1 & bz) | (a0 & b0);
    (rb | (r0 << 1) | (r1 << 2)) as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_rot_trit(x: i64, dir: i64) -> i64 {
    let xu = (x as u64) & SC_ALTBT_ALL63;
    let t0 = (xu & SC_ALTBT_M1) >> 1;
    let t1 = (xu & SC_ALTBT_M2) >> 2;
    let (nt0, nt1) = if dir >= 0 {
        (!(t0 | t1) & SC_ALTBT_M0, t0)
    } else {
        (t1, !(t0 | t1) & SC_ALTBT_M0)
    };
    ((xu & SC_ALTBT_M0) | (nt0 << 1) | (nt1 << 2)) as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_flip_bit(x: i64) -> i64 {
    (((x as u64) ^ SC_ALTBT_M0) & SC_ALTBT_ALL63) as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_swap(x: i64, to_tb: i64) -> i64 {
    let xu = (x as u64) & SC_ALTBT_ALL63;
    if to_tb != 0 {
        ((((xu & SC_ALTBT_M0) << 2) | ((xu & SC_ALTBT_M12) >> 1)) & SC_ALTBT_ALL63) as i64
    } else {
        ((((xu & SC_ALTBT_M2) >> 2) | ((xu & SC_ALTBT_M01) << 1)) & SC_ALTBT_ALL63) as i64
    }
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_bits_pext(x: i64, is_tb: i64) -> i64 {
    let s = if is_tb != 0 { ((x as u64) & SC_ALTBT_ALL63) >> 2 } else { (x as u64) & SC_ALTBT_ALL63 };
    sc_compact1by2_64(s)
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_trits_eq(a: i64, b: i64) -> i64 {
    let d = ((a as u64) ^ (b as u64)) & SC_ALTBT_M12;
    let eq = (!((d >> 1) | (d >> 2))) & SC_ALTBT_M0;
    sc_compact1by2_64(eq)
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_level_info(mode: i64, node: i64) -> Option<(i128, i128, i128, i128, i128)> {
    if node < 0 { return None; }
    let n = node as i128;
    let m = (mode & 1) as i128;
    let mut prev_start = 0i128;
    let mut prev_r = 2i128;
    let mut start = 0i128;
    let mut count = 1i128;
    let mut d = 0i128;
    loop {
        let r = if ((m + d) & 1) == 0 { 2i128 } else { 3i128 };
        if n < start + count {
            return Some((start, count, r, prev_start, prev_r));
        }
        prev_start = start;
        prev_r = r;
        start += count;
        count = match count.checked_mul(r) {
            Some(v) if start <= (i64::MAX as i128) => v,
            _ => return None,
        };
        d += 1;
    }
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bij_child(mode: i64, node: i64, digit: i64) -> i64 {
    if digit < 1 { return -1; }
    let Some((start, count, r, _, _)) = sc_altbt_level_info(mode, node) else { return -1; };
    if (digit as i128) > r { return -1; }
    let res = (start + count) + ((node as i128) - start) * r + ((digit as i128) - 1);
    if res > (i64::MAX as i128) { -1 } else { res as i64 }
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bij_parent(mode: i64, node: i64) -> i64 {
    if node <= 0 { return -1; }
    let Some((start, _, _, prev_start, prev_r)) = sc_altbt_level_info(mode, node) else { return -1; };
    (prev_start + ((node as i128) - start) / prev_r) as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bij_dual_step(mode: i64, n: i64) -> i64 {
    if n <= 0 { return -1; }
    let r = if (mode & 1) == 0 { 2 } else { 3 };
    (n - 1) / r
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_btb64_subtree(node: i64) -> i64 {
    let m = match node {
        0 => u64::MAX,
        1..=3 => {
            let j = (node - 1) as u32;
            (1u64 << node) | (0b11u64 << (4 + 2 * j)) | (0x3Fu64 << (10 + 6 * j)) | (0xFFFu64 << (28 + 12 * j))
        }
        4..=9 => {
            let j = (node - 4) as u32;
            (1u64 << node) | (0b111u64 << (10 + 3 * j)) | (0x3Fu64 << (28 + 6 * j))
        }
        10..=27 => {
            let j = (node - 10) as u32;
            (1u64 << node) | (0b11u64 << (28 + 2 * j))
        }
        28..=63 => 1u64 << node,
        _ => 0u64,
    };
    m as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_btb64_propagate(leaves36: i64) -> i64 {
    let l4 = (leaves36 as u64) & 0x0000_000F_FFFF_FFFFu64;
    let d3 = sc_compact1by1_64((l4 | (l4 >> 1)) & 0x0000_0005_5555_5555u64) as u64;
    let d2 = sc_compact1by2_64((d3 | (d3 >> 1) | (d3 >> 2)) & 0x0000_0000_0000_9249u64) as u64;
    let d1 = sc_compact1by1_64((d2 | (d2 >> 1)) & 0x15u64) as u64;
    let d0 = if d1 != 0 { 1u64 } else { 0u64 };
    (d0 | (d1 << 1) | (d2 << 4) | (d3 << 10) | (l4 << 28)) as i64
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_call_step(mode: i64, n: i64) -> i64 {
    sc_altbt_digit(mode, n, sc_call_depth())
}

#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_gt_lanes_m0(a: i64, b: i64) -> u64 {
    let au = (a as u64) & SC_ALTBT_ALL63;
    let bu = (b as u64) & SC_ALTBT_ALL63;
    let a2 = (au & SC_ALTBT_M2) >> 2;
    let b2 = (bu & SC_ALTBT_M2) >> 2;
    let a1 = (au & SC_ALTBT_M1) >> 1;
    let b1 = (bu & SC_ALTBT_M1) >> 1;
    let a0 = au & SC_ALTBT_M0;
    let b0 = bu & SC_ALTBT_M0;
    let gt2 = a2 & !b2;
    let eq2 = !(a2 ^ b2);
    let gt1 = a1 & !b1;
    let eq1 = !(a1 ^ b1);
    let gt0 = a0 & !b0;
    (gt2 | (eq2 & (gt1 | (eq1 & gt0)))) & SC_ALTBT_M0
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_gt_mask(a: i64, b: i64) -> i64 {
    sc_compact1by2_64(sc_altbt_swar_gt_lanes_m0(a, b))
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_max(a: i64, b: i64) -> i64 {
    let au = (a as u64) & SC_ALTBT_ALL63;
    let bu = (b as u64) & SC_ALTBT_ALL63;
    let m3 = sc_altbt_swar_gt_lanes_m0(a, b).wrapping_mul(7);
    (bu ^ ((au ^ bu) & m3)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_min(a: i64, b: i64) -> i64 {
    let au = (a as u64) & SC_ALTBT_ALL63;
    let bu = (b as u64) & SC_ALTBT_ALL63;
    let m3 = sc_altbt_swar_gt_lanes_m0(a, b).wrapping_mul(7);
    (au ^ ((au ^ bu) & m3)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_gray_enc(x: i64) -> i64 {
    let xu = (x as u64) & SC_ALTBT_ALL63;
    let refl = (xu >> 3) & SC_ALTBT_M0;
    let m3 = refl.wrapping_mul(7);
    let r5 = refl.wrapping_mul(5);
    ((xu & !m3) | (r5.wrapping_sub(xu & m3) & m3)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_swar_gray_dec(g: i64) -> i64 {
    let gu = (g as u64) & SC_ALTBT_ALL63;
    let mut lsb = gu & SC_ALTBT_M0;
    lsb ^= (lsb >> 3) & SC_ALTBT_M0;
    lsb ^= (lsb >> 6) & SC_ALTBT_M0;
    lsb ^= (lsb >> 12) & SC_ALTBT_M0;
    lsb ^= (lsb >> 24) & SC_ALTBT_M0;
    lsb ^= (lsb >> 48) & SC_ALTBT_M0;
    let refl = (lsb >> 3) & SC_ALTBT_M0;
    let m3 = refl.wrapping_mul(7);
    let r5 = refl.wrapping_mul(5);
    ((gu & !m3) | (r5.wrapping_sub(gu & m3) & m3)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_gray_enc(mode: i64, n: i64) -> i64 {
    if n <= 0 { return 0; }
    let m = (mode & 1) as u64;
    let mut rem = n as u64;
    let mut d = 0u64;
    let mut digits = [0u8; 56];
    let mut radices = [2u8; 56];
    let mut powers = [1u64; 56];
    let mut k = 0usize;
    while rem > 0 && k < 56 {
        let r = if ((m + d) & 1) == 0 { 2u64 } else { 3u64 };
        digits[k] = (rem % r) as u8;
        radices[k] = r as u8;
        if k > 0 { powers[k] = powers[k - 1] * (radices[k - 1] as u64); }
        rem /= r;
        d += 1;
        k += 1;
    }
    let mut sum_above = 0u8;
    let mut final_val = 0u64;
    for idx in (0..k).rev() {
        let g = if (sum_above & 1) == 1 { radices[idx] - 1 - digits[idx] } else { digits[idx] };
        final_val += (g as u64) * powers[idx];
        sum_above ^= g & 1;
    }
    final_val as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_gray_dec(mode: i64, g: i64) -> i64 {
    if g <= 0 { return 0; }
    let m = (mode & 1) as u64;
    let mut rem = g as u64;
    let mut d = 0u64;
    let mut gdigits = [0u8; 56];
    let mut radices = [2u8; 56];
    let mut powers = [1u64; 56];
    let mut k = 0usize;
    while rem > 0 && k < 56 {
        let r = if ((m + d) & 1) == 0 { 2u64 } else { 3u64 };
        gdigits[k] = (rem % r) as u8;
        radices[k] = r as u8;
        if k > 0 { powers[k] = powers[k - 1] * (radices[k - 1] as u64); }
        rem /= r;
        d += 1;
        k += 1;
    }
    let mut sum_above = 0u8;
    let mut n = 0u64;
    for idx in (0..k).rev() {
        let gd = gdigits[idx];
        let x = if (sum_above & 1) == 1 { radices[idx] - 1 - gd } else { gd };
        n += (x as u64) * powers[idx];
        sum_above ^= gd & 1;
    }
    n as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_morton23_enc(x: i64, y: i64, tier: i64) -> i64 {
    let m2 = sc_part1by1_64(x & 0xFFFF) | (sc_part1by1_64(y & 0xFFFF) << 1);
    let t = (tier.rem_euclid(3)) as u64;
    m2.wrapping_mul(3).wrapping_add(t) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_morton23_dec(code: i64, axis: i64) -> i64 {
    let u = code as u64;
    let tier = (u % 3) as i64;
    let m2 = u / 3;
    match axis {
        0 => sc_compact1by1_64(m2),
        1 => sc_compact1by1_64(m2 >> 1),
        _ => tier,
    }
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bij_depth(mode: i64, node: i64) -> i64 {
    if node < 0 { return -1; }
    let m = (mode & 1) as i128;
    let n = node as i128;
    let mut start = 0i128;
    let mut count = 1i128;
    let mut d = 0i64;
    loop {
        if n < start + count { return d; }
        let r = if ((m + (d as i128)) & 1) == 0 { 2i128 } else { 3i128 };
        start += count;
        count *= r;
        d += 1;
        if start > (i64::MAX as i128) { return d; }
    }
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_pack(pos32: i64, neg32: i64) -> i64 {
    let p = (pos32 as u32) & !(neg32 as u32);
    let n = (neg32 as u32) & !(pos32 as u32);
    (((p as u64) << 32) | (n as u64)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_not(a: i64) -> i64 {
    let u = a as u64;
    let p = (u >> 32) as u32;
    let n = u as u32;
    sc_altbt_bal32_pack(n as i64, p as i64)
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_and(a: i64, b: i64) -> i64 {
    let (au, bu) = (a as u64, b as u64);
    let (ap, an) = ((au >> 32) as u32 & !(au as u32), (au as u32) & !((au >> 32) as u32));
    let (bp, bn) = ((bu >> 32) as u32 & !(bu as u32), (bu as u32) & !((bu >> 32) as u32));
    (((ap & bp) as u64) << 32 | ((an | bn) as u64)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_or(a: i64, b: i64) -> i64 {
    let (au, bu) = (a as u64, b as u64);
    let (ap, an) = ((au >> 32) as u32 & !(au as u32), (au as u32) & !((au >> 32) as u32));
    let (bp, bn) = ((bu >> 32) as u32 & !(bu as u32), (bu as u32) & !((bu >> 32) as u32));
    (((ap | bp) as u64) << 32 | ((an & bn) as u64)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_mul(a: i64, b: i64) -> i64 {
    let (au, bu) = (a as u64, b as u64);
    let (ap, an) = ((au >> 32) as u32 & !(au as u32), (au as u32) & !((au >> 32) as u32));
    let (bp, bn) = ((bu >> 32) as u32 & !(bu as u32), (bu as u32) & !((bu >> 32) as u32));
    let p = (ap & bp) | (an & bn);
    let n = (ap & bn) | (an & bp);
    (((p as u64) << 32) | (n as u64)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_dot(a: i64, b: i64) -> i64 {
    let m = sc_altbt_bal32_mul(a, b) as u64;
    (((m >> 32) as u32).count_ones() as i64) - ((m as u32).count_ones() as i64)
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_add_sum(a: i64, b: i64) -> i64 {
    let (au, bu) = (a as u64, b as u64);
    let (ap, an) = ((au >> 32) as u32 & !(au as u32), (au as u32) & !((au >> 32) as u32));
    let (bp, bn) = ((bu >> 32) as u32 & !(bu as u32), (bu as u32) & !((bu >> 32) as u32));
    let (cp, cn) = (ap & bp, an & bn);
    let (z1, z2) = (!(ap | an), !(bp | bn));
    let sp = (ap & z2) | (z1 & bp) | cn;
    let sn = (an & z2) | (z1 & bn) | cp;
    (((sp as u64) << 32) | (sn as u64)) as i64
}
#[inline(always)] #[allow(dead_code)]
fn sc_altbt_bal32_add_carry(a: i64, b: i64) -> i64 {
    let (au, bu) = (a as u64, b as u64);
    let (ap, an) = ((au >> 32) as u32 & !(au as u32), (au as u32) & !((au >> 32) as u32));
    let (bp, bn) = ((bu >> 32) as u32 & !(bu as u32), (bu as u32) & !((bu >> 32) as u32));
    ((((ap & bp) as u64) << 32) | ((an & bn) as u64)) as i64
}

#[inline(always)]
fn sc_pack_q16(a: f64, b: f64, lo: f64, hi: f64) -> i64 {
    let span = (hi - lo).abs().max(1e-12);
    let na = ((a - lo) / span).clamp(0.0, 1.0);
    let nb = ((b - lo) / span).clamp(0.0, 1.0);
    let qa = (na * 65535.0 + 0.5) as i64;
    let qb = (nb * 65535.0 + 0.5) as i64;
    (qa & 0xFFFF) | ((qb & 0xFFFF) << 16)
}
#[inline(always)]
fn sc_unpack_q16_x(p: i64, lo: f64, hi: f64) -> f64 {
    let qa = (p & 0xFFFF) as f64;
    lo + (qa / 65535.0) * (hi - lo)
}
#[inline(always)]
fn sc_unpack_q16_y(p: i64, lo: f64, hi: f64) -> f64 {
    let qb = ((p >> 16) & 0xFFFF) as f64;
    lo + (qb / 65535.0) * (hi - lo)
}

#[inline(always)]
fn sc_pack_q10(v: ScVec3, lo: f64, hi: f64) -> i64 {
    let inv = 1.0 / (hi - lo).abs().max(1e-12);
    let qx = ((((v.0[0] - lo) * inv).clamp(0.0, 1.0)) * 1023.0 + 0.5) as i64;
    let qy = ((((v.0[1] - lo) * inv).clamp(0.0, 1.0)) * 1023.0 + 0.5) as i64;
    let qz = ((((v.0[2] - lo) * inv).clamp(0.0, 1.0)) * 1023.0 + 0.5) as i64;
    (qx & 0x3FF) | ((qy & 0x3FF) << 10) | ((qz & 0x3FF) << 20)
}
#[inline(always)]
fn sc_unpack_q10(p: i64, lo: f64, hi: f64) -> ScVec3 {
    let scale = (hi - lo) / 1023.0;
    ScVec3([
        lo + ((p & 0x3FF) as f64) * scale,
        lo + (((p >> 10) & 0x3FF) as f64) * scale,
        lo + (((p >> 20) & 0x3FF) as f64) * scale,
    ])
}

#[inline(always)]
fn sc_oct_encode(n: ScVec3) -> ScVec2 {
    let l1 = (n.0[0].abs() + n.0[1].abs() + n.0[2].abs()).max(1e-12);
    let mut px = n.0[0] / l1;
    let mut py = n.0[1] / l1;
    if n.0[2] < 0.0 {
        let ox = px;
        let oy = py;
        px = (1.0 - oy.abs()) * (if ox >= 0.0 { 1.0 } else { -1.0 });
        py = (1.0 - ox.abs()) * (if oy >= 0.0 { 1.0 } else { -1.0 });
    }
    ScVec2([px, py])
}
#[inline(always)]
fn sc_oct_decode(e: ScVec2) -> ScVec3 {
    let mut x = e.0[0];
    let mut y = e.0[1];
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let ox = x;
        let oy = y;
        x = (1.0 - oy.abs()) * (if ox >= 0.0 { 1.0 } else { -1.0 });
        y = (1.0 - ox.abs()) * (if oy >= 0.0 { 1.0 } else { -1.0 });
    }
    ScVec3([x, y, z]).sc_norm()
}

#[inline(always)]
fn sc_hash1(x: f64) -> f64 {
    let s = (x * 127.1).sin() * 43758.5453123;
    s - s.floor()
}
#[inline(always)]
fn sc_hash2(ix: f64, iy: f64) -> f64 {
    let s = (ix * 127.1 + iy * 311.7).sin() * 43758.5453123;
    s - s.floor()
}
#[inline(always)]
fn sc_hash3(ix: f64, iy: f64, iz: f64) -> f64 {
    let s = (ix * 127.1 + iy * 311.7 + iz * 74.7).sin() * 43758.5453123;
    s - s.floor()
}
#[inline(always)]
fn sc_noise2(p: ScVec2) -> f64 {
    let ix = p.0[0].floor();
    let iy = p.0[1].floor();
    let fx = p.0[0] - ix;
    let fy = p.0[1] - iy;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = sc_hash2(ix, iy);
    let b = sc_hash2(ix + 1.0, iy);
    let c = sc_hash2(ix, iy + 1.0);
    let d = sc_hash2(ix + 1.0, iy + 1.0);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}
#[inline(always)]
fn sc_noise3(p: ScVec3) -> f64 {
    let ix = p.0[0].floor();
    let iy = p.0[1].floor();
    let iz = p.0[2].floor();
    let fx = p.0[0] - ix;
    let fy = p.0[1] - iy;
    let fz = p.0[2] - iz;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let n000 = sc_hash3(ix, iy, iz);
    let n100 = sc_hash3(ix + 1.0, iy, iz);
    let n010 = sc_hash3(ix, iy + 1.0, iz);
    let n110 = sc_hash3(ix + 1.0, iy + 1.0, iz);
    let n001 = sc_hash3(ix, iy, iz + 1.0);
    let n101 = sc_hash3(ix + 1.0, iy, iz + 1.0);
    let n011 = sc_hash3(ix, iy + 1.0, iz + 1.0);
    let n111 = sc_hash3(ix + 1.0, iy + 1.0, iz + 1.0);
    let x00 = n000 + (n100 - n000) * ux;
    let x10 = n010 + (n110 - n010) * ux;
    let x01 = n001 + (n101 - n001) * ux;
    let x11 = n011 + (n111 - n011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}
#[inline(always)]
fn sc_fbm2(mut p: ScVec2, oct: i64) -> f64 {
    let n = oct.clamp(1, 8);
    let mut sum: f64 = 0.0;
    let mut amp: f64 = 0.5;
    for _ in 0..n {
        sum = amp.mul_add(sc_noise2(p), sum);
        p = ScVec2([p.0[0] * 2.03 + 17.1, p.0[1] * 2.01 + 31.7]);
        amp *= 0.5;
    }
    sum
}
#[inline(always)]
fn sc_fbm3(mut p: ScVec3, oct: i64) -> f64 {
    let n = oct.clamp(1, 8);
    let mut sum: f64 = 0.0;
    let mut amp: f64 = 0.5;
    for _ in 0..n {
        sum = amp.mul_add(sc_noise3(p), sum);
        p = ScVec3([p.0[0] * 2.03 + 17.1, p.0[1] * 2.01 + 31.7, p.0[2] * 2.05 + 11.3]);
        amp *= 0.5;
    }
    sum
}
#[inline(always)]
fn sc_list_sum(l: &ScList) -> f64 {
    l.data.iter().copied().sum()
}
#[inline(always)]
fn sc_list_dot(a: &ScList, b: &ScList) -> f64 {
    a.data.iter().zip(b.data.iter()).fold(0.0, |acc, (x, y)| x.mul_add(*y, acc))
}

#[derive(Clone, Debug)]
struct ScReflectStack {
    name: String,
    gc_mode: u8,
    cap_bytes: i64,
    live_bytes: i64,
    peak_bytes: i64,
    reclaimed_bytes: i64,
    reclaim_count: i64,
    live_slots: i64,
}

#[derive(Clone, Debug)]
struct ScFnMeta {
    name: String,
    sig: String,
}

#[derive(Default)]
struct ScReflectState {
    stacks: Vec<ScReflectStack>,
    fns: Vec<ScFnMeta>,
}

std::thread_local! {
    static SC_REFLECT: std::cell::RefCell<ScReflectState> =
        std::cell::RefCell::new(ScReflectState::default());
}

fn sc_reflect_init_stack(name: &str, cap: i64, gc_mode: u8) {
    SC_REFLECT.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(s) = st.stacks.iter_mut().find(|s| s.name == name) {
            if cap > s.cap_bytes { s.cap_bytes = cap; }
            if gc_mode > s.gc_mode { s.gc_mode = gc_mode; }
        } else {
            st.stacks.push(ScReflectStack {
                name: name.to_string(),
                gc_mode,
                cap_bytes: cap,
                live_bytes: 0,
                peak_bytes: 0,
                reclaimed_bytes: 0,
                reclaim_count: 0,
                live_slots: 0,
            });
        }
    });
}

fn sc_reflect_init_fn(name: &str, sig: &str) {
    SC_REFLECT.with(|cell| {
        let mut st = cell.borrow_mut();
        if !st.fns.iter().any(|f| f.name == name) {
            st.fns.push(ScFnMeta { name: name.to_string(), sig: sig.to_string() });
        }
    });
}

#[inline(always)]
fn sc_reflect_alloc(stack: &str, bytes: i64) {
    if bytes <= 0 || stack.is_empty() { return; }
    SC_REFLECT.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(s) = st.stacks.iter_mut().find(|s| s.name == stack) {
            s.live_bytes += bytes;
            if s.live_bytes > s.peak_bytes { s.peak_bytes = s.live_bytes; }
            s.live_slots += 1;
        }
    });
}

#[inline(always)]
fn sc_reflect_reclaim(stack: &str, bytes: i64) {
    if bytes <= 0 || stack.is_empty() { return; }
    SC_REFLECT.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(s) = st.stacks.iter_mut().find(|s| s.name == stack) {
            let freed = bytes.min(s.live_bytes);
            s.live_bytes -= freed;
            s.reclaimed_bytes += bytes;
            s.reclaim_count += 1;
            if s.live_slots > 0 { s.live_slots -= 1; }
        }
    });
}

fn sc_list_gc_drop(l: &mut ScList, stack: &str, bytes: i64) {
    l.data.clear();
    sc_reflect_reclaim(stack, bytes);
}

fn sc_reflect_clear_stack(stack: &str) -> i64 {
    SC_REFLECT.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(s) = st.stacks.iter_mut().find(|s| s.name == stack) {
            let freed = s.live_bytes;
            s.live_bytes = 0;
            s.live_slots = 0;
            s.reclaimed_bytes += freed;
            s.reclaim_count += 1;
            freed
        } else {
            0
        }
    })
}

fn sc_reflect_stack_live(stack: &str) -> i64 {
    SC_REFLECT.with(|cell| {
        cell.borrow().stacks.iter().find(|s| s.name == stack).map(|s| s.live_bytes).unwrap_or(0)
    })
}

fn sc_reflect_stack_reclaimed(stack: &str) -> i64 {
    SC_REFLECT.with(|cell| {
        cell.borrow().stacks.iter().find(|s| s.name == stack).map(|s| s.reclaimed_bytes).unwrap_or(0)
    })
}

fn sc_reflect_stack_cap(stack: &str) -> i64 {
    SC_REFLECT.with(|cell| {
        cell.borrow().stacks.iter().find(|s| s.name == stack).map(|s| s.cap_bytes).unwrap_or(0)
    })
}

fn sc_reflect_gc_efficiency(stack: &str) -> f64 {
    SC_REFLECT.with(|cell| {
        if let Some(s) = cell.borrow().stacks.iter().find(|s| s.name == stack) {
            let total = s.peak_bytes + s.reclaimed_bytes;
            if total <= 0 { 0.0 } else { (s.reclaimed_bytes as f64) / (s.peak_bytes.max(1) as f64) }
        } else {
            0.0
        }
    })
}

fn sc_reflect_gc_sweep(stack: &str) -> i64 {
    SC_REFLECT.with(|cell| {
        let mut st = cell.borrow_mut();
        if let Some(s) = st.stacks.iter_mut().find(|s| s.name == stack) {
            if s.gc_mode == 0 { return 0; }
            s.reclaim_count += 1;
            if s.gc_mode >= 2 && s.live_slots > 0 && s.live_bytes > s.cap_bytes {
                let slack = s.live_bytes - s.cap_bytes;
                s.live_bytes = s.cap_bytes;
                s.reclaimed_bytes += slack;
                return slack;
            }
            0
        } else {
            0
        }
    })
}

fn sc_reflect_stack_info(stack: &str) -> String {
    SC_REFLECT.with(|cell| {
        if let Some(s) = cell.borrow().stacks.iter().find(|s| s.name == stack) {
            let gcm = match s.gc_mode { 1 => "auto", 2 => "reflect", _ => "off" };
            let eff = (s.reclaimed_bytes as f64) / (s.peak_bytes.max(1) as f64);
            format!(
                "{{\"name\":\"{}\",\"gc\":\"{}\",\"live\":{},\"peak\":{},\"cap\":{},\"reclaimed\":{},\"reclaims\":{},\"efficiency\":{:.2}}}",
                s.name, gcm, s.live_bytes, s.peak_bytes, s.cap_bytes, s.reclaimed_bytes, s.reclaim_count, eff
            )
        } else {
            format!("{{\"name\":\"{}\",\"gc\":\"off\",\"live\":0,\"peak\":0,\"cap\":0,\"reclaimed\":0,\"reclaims\":0,\"efficiency\":0.00}}", stack)
        }
    })
}

fn sc_reflect_fn_sig(name: &str) -> String {
    SC_REFLECT.with(|cell| {
        cell.borrow().fns.iter().find(|f| f.name == name).map(|f| f.sig.clone()).unwrap_or_default()
    })
}

fn sc_reflect_fields_count() -> i64 {
    SC_REFLECT.with(|cell| {
        let st = cell.borrow();
        (st.stacks.len() + st.fns.len()) as i64
    })
}
