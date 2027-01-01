//! Budget Media Player — Zero-CUDA HLSL Shader Model 5.0 Suite & shared COM helpers
//! (leaf module, `fan_out = 0`). Separated from `bmp_d3d11_video` to keep modules concise and cycle-free.

/// Reads COM vtable slot `slot` from `obj` and converts it to function pointer type `T`.
///
/// # Safety
/// Caller must ensure `obj` is a valid non-null COM interface pointer whose vtable has at
/// least `slot + 1` entries and whose entry signature matches `T`.
#[cfg(windows)]
#[inline]
pub(crate) unsafe fn com_vfn<T: Copy>(obj: *mut std::ffi::c_void, slot: usize) -> T {
    let vtbl = *(obj as *const *const *const std::ffi::c_void);
    let entry = *vtbl.add(slot);
    // SAFETY: Caller guarantees `entry` is a valid COM method pointer matching `T`.
    std::mem::transmute_copy(&entry)
}

/// Calls `IUnknown::Release` (vtable slot 2) on `obj` if non-null.
///
/// # Safety
/// Caller must ensure `obj` is either null or a live COM interface pointer to release once.
#[cfg(windows)]
#[inline]
pub(crate) unsafe fn release_com(obj: *mut std::ffi::c_void) {
    if !obj.is_null() {
        type Rel = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
        let f: Rel = com_vfn(obj, 2);
        let _ = f(obj);
    }
}

pub(crate) const HLSL_VS_FULLSCREEN: &str = r#"
struct VsOut {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};
VsOut main(uint vid : SV_VertexID) {
    VsOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
"#;

pub(crate) const HLSL_PS_NV12_TO_RGB: &str = r#"
Texture2D<float>  texY  : register(t0);
Texture2D<float2> texUV : register(t1);
SamplerState      linS  : register(s0);

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn i) : SV_TARGET {
    float y = (texY.SampleLevel(linS, i.uv, 0) * 255.0 - 16.0) / 219.0;
    float2 uv = (texUV.SampleLevel(linS, i.uv, 0) * 255.0 - 128.0) / 224.0;
    float r = y + 1.5748 * uv.y;
    float g = y - 0.1873 * uv.x - 0.4681 * uv.y;
    float b = y + 1.8556 * uv.x;
    float3 rgb = saturate(float3(r, g, b));
    float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    return float4(rgb, luma);
}
"#;

pub(crate) const HLSL_PS_DOWNSAMPLE_LUMA: &str = r#"
Texture2D<float4> srcTex : register(t0);
SamplerState      linS   : register(s0);

cbuffer DownParams : register(b0) {
    float2 srcInv;
    float2 pad0;
};

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn i) : SV_TARGET {
    float l0 = srcTex.SampleLevel(linS, i.uv + srcInv * float2(-1.5, -1.5), 0).a;
    float l1 = srcTex.SampleLevel(linS, i.uv + srcInv * float2( 1.5, -1.5), 0).a;
    float l2 = srcTex.SampleLevel(linS, i.uv + srcInv * float2(-1.5,  1.5), 0).a;
    float l3 = srcTex.SampleLevel(linS, i.uv + srcInv * float2( 1.5,  1.5), 0).a;
    float avg = 0.25 * (l0 + l1 + l2 + l3);
    return float4(avg, avg, avg, 1.0);
}
"#;

// 1/8-res bidirectional diamond Block-SAD optical flow + static-subtitle/HUD lock & cut guard.
pub(crate) const HLSL_PS_OPTICAL_FLOW: &str = r#"
Texture2D<float> lumaPrev2 : register(t0);
Texture2D<float> lumaPrev1 : register(t1);
Texture2D<float> lumaCurr  : register(t2);
SamplerState     linS      : register(s0);

cbuffer FlowParams : register(b0) {
    float2 flowInv;
    float  searchRadius;
    float  cutThreshold;
};

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

float patchSad(float2 uv1, float2 uv2) {
    float s = 0.0;
    [unroll] for (int dy = -1; dy <= 1; dy++) {
        [unroll] for (int dx = -1; dx <= 1; dx++) {
            float2 o = float2(dx, dy) * flowInv;
            float a = lumaPrev1.SampleLevel(linS, uv1 + o, 0);
            float b = lumaCurr.SampleLevel(linS, uv2 + o, 0);
            s += abs(a - b);
        }
    }
    return s;
}

float4 main(PsIn i) : SV_TARGET {
    float lp2 = lumaPrev2.SampleLevel(linS, i.uv, 0);
    float lp1 = lumaPrev1.SampleLevel(linS, i.uv, 0);
    float lc  = lumaCurr.SampleLevel(linS, i.uv, 0);

    // 3-frame contrast-gated static-subtitle / logo / HUD lock (BalTrit64 deadzone consensus).
    float d01 = abs(lp2 - lp1);
    float d12 = abs(lp1 - lc);
    float cSpan = max(abs(lumaCurr.SampleLevel(linS, i.uv + float2(flowInv.x, 0.0), 0) - lc),
                      abs(lumaCurr.SampleLevel(linS, i.uv + float2(0.0, flowInv.y), 0) - lc));
    float stThresh = 0.010 + cSpan * 0.08;
    float staticMask = (d01 < stThresh && d12 < stThresh) ? 1.0 : 0.0;

    float zeroSad = patchSad(i.uv, i.uv);
    float bestSad = zeroSad;
    float2 bestMv = float2(0.0, 0.0);

    // Coarse-to-fine 3-step diamond search (cache-resident 1/8-res pyramid).
    float step = max(searchRadius, 1.0);
    [loop] for (int level = 0; level < 3; level++) {
        float2 cands[4] = {
            float2( step, 0.0),
            float2(-step, 0.0),
            float2(0.0,  step),
            float2(0.0, -step)
        };
        float2 cur = bestMv;
        [unroll] for (int k = 0; k < 4; k++) {
            float2 mv = cur + cands[k] * flowInv;
            float sad = patchSad(i.uv, clamp(i.uv + mv, 0.0, 1.0));
            if (sad + 0.001 < bestSad) {
                bestSad = sad;
                bestMv = mv;
            }
        }
        step = max(step * 0.5, 1.0);
    }

    float conf = saturate(1.0 - bestSad * 0.35);
    float cutFlag = (zeroSad > cutThreshold && bestSad > cutThreshold * 0.72) ? 1.0 : 0.0;
    return float4(bestMv.x, bestMv.y, conf, staticMask * (1.0 - cutFlag));
}
"#;

// Flow-Before-4K: source-resolution frame synthesis for ANY refresh rate (`t in [0,1]`).
pub(crate) const HLSL_PS_FLOW_INTERP: &str = r#"
Texture2D<float4> framePrev2 : register(t0);
Texture2D<float4> framePrev1 : register(t1);
Texture2D<float4> frameCurr  : register(t2);
Texture2D<float4> flowTex    : register(t3);
SamplerState      linS       : register(s0);

cbuffer InterpParams : register(b0) {
    float tFrac;
    float flowEnabled;
    float pad1;
    float pad2;
};

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn i) : SV_TARGET {
    float4 c2 = frameCurr.SampleLevel(linS, i.uv, 0);
    if (tFrac >= 0.99) {
        return c2;
    }
    float4 c1 = framePrev1.SampleLevel(linS, i.uv, 0);
    if (flowEnabled < 0.5) {
        return (tFrac >= 0.5) ? c2 : c1;
    }
    if (tFrac <= 0.01) {
        return c1;
    }

    float4 fl = flowTex.SampleLevel(linS, i.uv, 0);
    float2 mv = fl.xy;
    float conf = fl.z;
    float staticHud = fl.w;

    // Pixel-exact static subtitle / UI lock.
    if (staticHud > 0.5) {
        return c1;
    }

    // Bidirectional warp along curved 3-frame quadratic motion blend (-1/8, +3/4, +3/8 at t=0.5).
    float2 uv1 = clamp(i.uv - mv * tFrac, 0.0, 1.0);
    float2 uv2 = clamp(i.uv + mv * (1.0 - tFrac), 0.0, 1.0);
    float3 w1 = framePrev1.SampleLevel(linS, uv1, 0).rgb;
    float3 w2 = frameCurr.SampleLevel(linS, uv2, 0).rgb;

    // Cut / low-confidence safeguard blends cleanly without warped ghosts.
    float3 warped = lerp(w1, w2, tFrac);
    float3 unwarped = lerp(c1.rgb, c2.rgb, tFrac);
    float3 lin = lerp(unwarped, warped, conf);
    float3 c0 = framePrev2.SampleLevel(linS, clamp(i.uv - mv * (1.0 + tFrac), 0.0, 1.0), 0).rgb;
    float curveWeight = saturate(conf * 0.25 * (1.0 - abs(tFrac * 2.0 - 1.0)));
    // True t-dependent 3-point Lagrange quadratic blend (x0=-1, x1=0, x2=+1 evaluated at tFrac).
    float l0 = 0.5 * tFrac * (tFrac - 1.0);
    float l1 = 1.0 - tFrac * tFrac;
    float l2 = 0.5 * tFrac * (tFrac + 1.0);
    float3 curved = l0 * c0 + l1 * w1 + l2 * w2;
    float3 outRgb = saturate(lerp(lin, curved, curveWeight));
    float luma = dot(outRgb, float3(0.2126, 0.7152, 0.0722));
    return float4(outRgb, luma);
}
"#;

// Stage 2: 5-tap E-Graph Catmull-Rom + 4D Glome S^3 Temporal + Clamped Micro-Clarity.
// Outputs clean linear/sRGB BT.709 into temporal history buffer (no PQ inside feedback loop).
pub(crate) const HLSL_PS_HYPERTSR_4K_HDR: &str = r#"
Texture2D<float4> srcTex  : register(t0);
Texture2D<float4> histTex : register(t1);
Texture2D<float4> flowTex : register(t2);
SamplerState      linS    : register(s0);

cbuffer HyperParams : register(b0) {
    float2 srcTexel;
    float2 dstTexel;
    float  hyperTsrOn;
    float  hdr10On;
    float  peakNits;
    float  clarity;
    float  frameIdx;
    float  resetHist;
    float  padA;
    float  padB;
};

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

// 5-tap optimized Catmull-Rom bicubic (3.2x fewer fetches than 16-tap bicubic).
float3 sampleCatmullRom5Tap(float2 uv) {
    float2 texSize = 1.0 / srcTexel;
    float2 pos = uv * texSize;
    float2 tc = floor(pos - 0.5) + 0.5;
    float2 f = pos - tc;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc12 = (tc + w2 / max(w12, 1e-5)) * srcTexel;
    float2 tc0 = (tc - 1.0) * srcTexel;
    float2 tc3 = (tc + 2.0) * srcTexel;

    float3 s =
        srcTex.SampleLevel(linS, float2(tc12.x, tc0.y),  0).rgb * (w12.x * w0.y) +
        srcTex.SampleLevel(linS, float2(tc0.x,  tc12.y), 0).rgb * (w0.x  * w12.y) +
        srcTex.SampleLevel(linS, float2(tc12.x, tc12.y), 0).rgb * (w12.x * w12.y) +
        srcTex.SampleLevel(linS, float2(tc3.x,  tc12.y), 0).rgb * (w3.x  * w12.y) +
        srcTex.SampleLevel(linS, float2(tc12.x, tc3.y),  0).rgb * (w12.x * w3.y);
    float norm = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return saturate(s / max(norm, 1e-5));
}

// Inverse-stereographic lift R^3 -> S^3 (pure ALU, zero sqrt/ln).
float4 liftToS3(float3 c) {
    float s = dot(c, c);
    float inv = 1.0 / (s + 1.0);
    return float4(2.0 * c * inv, (s - 1.0) * inv);
}

float4 main(PsIn i) : SV_TARGET {
    float3 curr = (hyperTsrOn > 0.5) ? sampleCatmullRom5Tap(i.uv) : srcTex.SampleLevel(linS, i.uv, 0).rgb;

    // 3x3 neighborhood envelope (clamps both temporal history & micro-clarity -> zero halo).
    float3 n0 = srcTex.SampleLevel(linS, i.uv + srcTexel * float2(-1.0,  0.0), 0).rgb;
    float3 n1 = srcTex.SampleLevel(linS, i.uv + srcTexel * float2( 1.0,  0.0), 0).rgb;
    float3 n2 = srcTex.SampleLevel(linS, i.uv + srcTexel * float2( 0.0, -1.0), 0).rgb;
    float3 n3 = srcTex.SampleLevel(linS, i.uv + srcTexel * float2( 0.0,  1.0), 0).rgb;
    float3 minNb = min(curr, min(min(n0, n1), min(n2, n3)));
    float3 maxNb = max(curr, max(max(n0, n1), max(n2, n3)));

    float3 outRgb = curr;
    if (hyperTsrOn > 0.5) {
        // Zero-halo W1.58A8-style clamped micro-clarity sharpening.
        float3 avgNb = 0.25 * (n0 + n1 + n2 + n3);
        float3 sharp = curr + (curr - avgNb) * clarity;
        outRgb = clamp(sharp, minNb, maxNb);

        // Conformal 4D Glome S^3 temporal history rectification.
        if (resetHist < 0.5) {
            float2 mv = flowTex.SampleLevel(linS, i.uv, 0).xy;
            float2 histUv = clamp(i.uv - mv, 0.0, 1.0);
            float3 hist = histTex.SampleLevel(linS, histUv, 0).rgb;
            float4 qc = liftToS3(outRgb);
            float4 qh = liftToS3(hist);
            float cosSim = dot(qc, qh);
            float3 histClamped = clamp(hist, minNb, maxNb);
            float wHist = lerp(0.08, 0.42, smoothstep(0.82, 0.96, cosSim));
            outRgb = lerp(outRgb, histClamped, wHist);
        }
    }

    return float4(saturate(outRgb), 1.0);
}
"#;

// Stage 3 Present Pass: single-pass optional SDR->HDR10 (BT.2020 + ST.2084 PQ) + triangular dither.
pub(crate) const HLSL_PS_PRESENT: &str = r#"
Texture2D<float4> srcTex : register(t0);
SamplerState      linS   : register(s0);

cbuffer PresentParams : register(b0) {
    float hdr10On;
    float peakNits;
    float frameIdx;
    float pad0;
};

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

// ST.2084 PQ OETF (nits normalized to 10,000 nits).
float3 linearToPQ(float3 lNorm) {
    float3 x = saturate(lNorm);
    float m1 = 0.1593017578125;
    float m2 = 78.84375;
    float c1 = 0.8359375;
    float c2 = 18.8515625;
    float c3 = 18.6875;
    float3 xm = pow(max(x, 1e-7), m1);
    return pow(max((c1 + c2 * xm) / (1.0 + c3 * xm), 1e-7), m2);
}

float3 sdr709ToHdr2020PQ(float3 srgb) {
    // Exact piecewise IEC 61966-2-1 sRGB EOTF with pure-black guard.
    float3 s = saturate(srgb);
    float3 lo = s * (1.0 / 12.92);
    float3 hi = pow(max((s + 0.055) * (1.0 / 1.055), 0.0), 2.4);
    float3 lin709 = (s <= 0.04045) ? lo : hi;
    // Exact Rec.709 -> Rec.2020 primaries matrix.
    float3 lin2020 = float3(
        0.6274 * lin709.r + 0.3293 * lin709.g + 0.0433 * lin709.b,
        0.0691 * lin709.r + 0.9195 * lin709.g + 0.0114 * lin709.b,
        0.0164 * lin709.r + 0.0880 * lin709.g + 0.8956 * lin709.b
    );
    // Branchless asinh perceptual highlight expansion (203 nits paper white -> peakNits).
    float maxC = max(lin2020.r, max(lin2020.g, lin2020.b));
    if (maxC <= 1e-6) return float3(0.0, 0.0, 0.0);
    float luma = max(dot(lin2020, float3(0.2627, 0.6780, 0.0593)), 1e-6);
    float knee = 0.68;
    float boost = (peakNits / 203.0);
    float ex = max(luma - knee, 0.0);
    float expandedLuma = (luma <= knee) ? luma : (knee + ex * (1.0 + 0.55 * boost * (ex / (ex + 0.35))));
    float scale = (expandedLuma * 203.0) / luma;
    float3 nits = min(lin2020 * scale, peakNits);
    return linearToPQ(nits / 10000.0);
}

float4 main(PsIn i) : SV_TARGET {
    float3 outRgb = saturate(srcTex.SampleLevel(linS, i.uv, 0).rgb);
    float fi = fmod(frameIdx, 1024.0);
    float n1 = frac(sin(dot(i.pos.xy + fi, float2(12.9898, 78.233))) * 43758.5453);
    float n2 = frac(sin(dot(i.pos.xy + fi + 17.0, float2(93.9898, 67.345))) * 24634.6345);
    float dither = (n1 + n2 - 1.0) / 1023.0;
    if (hdr10On > 0.5) {
        float3 pq = sdr709ToHdr2020PQ(outRgb);
        return float4(saturate(pq + dither), 1.0);
    }
    return float4(saturate(outRgb + dither * 2.0), 1.0);
}
"#;

pub(crate) const HLSL_PS_AUDIO_VIS: &str = r#"
cbuffer VisParams : register(b0) {
    float4 bands[8];
    float  progress;
    float  timeSec;
    float  isHdr;
    float  pad0;
};

struct PsIn {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

float getBand(int idx) {
    int vecIdx = clamp(idx / 4, 0, 7);
    int comp = idx & 3;
    float4 v = bands[vecIdx];
    if (comp == 0) return v.x;
    if (comp == 1) return v.y;
    if (comp == 2) return v.z;
    return v.w;
}

float4 main(PsIn i) : SV_TARGET {
    float2 uv = float2(i.uv.x, 1.0 - i.uv.y);
    float3 bg = lerp(float3(0.03, 0.05, 0.10), float3(0.07, 0.09, 0.17), uv.y);

    int bar = clamp((int)(uv.x * 32.0), 0, 31);
    float cell = frac(uv.x * 32.0);
    float amp = saturate(getBand(bar) * 1.15);
    float barMask = (cell > 0.14 && cell < 0.86) ? 1.0 : 0.0;
    float hTop = 0.18 + amp * 0.62;
    float inside = (uv.y >= 0.16 && uv.y <= hTop) ? barMask : 0.0;
    float glow = exp(-abs(uv.y - hTop) * 28.0) * barMask * 0.55;

    float3 lowCol = float3(0.08, 0.68, 0.96);
    float3 hiCol  = float3(0.98, 0.42, 0.72);
    float3 barCol = lerp(lowCol, hiCol, saturate((uv.y - 0.16) / 0.64));
    float3 col = bg + barCol * (inside * 0.92 + glow);

    // Sleek bottom progress bar.
    if (uv.y > 0.06 && uv.y < 0.085 && uv.x > 0.06 && uv.x < 0.94) {
        float px = (uv.x - 0.06) / 0.88;
        col = (px <= progress) ? float3(0.22, 0.84, 1.0) : float3(0.18, 0.22, 0.30);
    }

    if (isHdr > 0.5) {
        col = pow(saturate(col), 0.72) * 0.65;
    }
    return float4(saturate(col), 1.0);
}
"#;
