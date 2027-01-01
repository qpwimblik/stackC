//! OpenGL 3.30 Core GLSL shaders for Solis Drift (`EcstaticaHF` v12.0).
//! Full 1:1 parity with `CpuEcstaticaRenderer` in `src/ecstatica_engine.rs`:
//! 4,800u full view distance, exact `0.05..4800.0u` (`96,000:1`) frustum clipping + macro close-up relief,
//! coastal mountains, physically-based Rayleigh+Ozone+Mie sky + 3D self-shadowed multi-layer clouds,
//! converging translucent exhaust plumes & embedded multi-particulate fluid glow,
//! 3-tier `smin_hyperfocal` LOD, dual-lobe clearcoat, and Beer-Lambert caustics.

pub const QUAD_VS: &str = r#"#version 330 core
layout(location = 0) in vec2 inPos;
out vec2 vUv;
out vec2 vNdc;
void main() {
    vNdc = inPos;
    vUv = inPos * 0.5 + 0.5;
    gl_Position = vec4(inPos, 0.0, 1.0);
}
"#;

pub const ECSTATICA_FS: &str = r#"#version 330 core
in vec2 vUv;
in vec2 vNdc;
out vec4 FragColor;

uniform vec2 uRes;
uniform ivec2 uTileDim;
uniform vec3 uCamEye;
uniform vec3 uCamFwd;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform float uTanHalfFov;
uniform float uAspect;

uniform float uMoodId;
uniform vec3 uSunDir;
uniform vec3 uSunCol;
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform vec3 uSunGlowCol;
uniform vec3 uFogCol;
uniform vec3 uWaterShallow;
uniform vec3 uWaterDeep;
uniform float uStarIntensity;
uniform float uFogDensity;
uniform float uMistShafts;
uniform float uEcc;
uniform float uFocus;
uniform float uInvAsinhFocus;
uniform float uSminScale;
uniform float uFocalDist;
uniform float uApertureFstop;
uniform float uDofStrength;
uniform float uTime;
uniform float uTrackSKart;
uniform float uHarmonyPulse;

uniform int uLanternCount;
uniform vec4 uLanternPosRad[8];
uniform vec4 uLanternColInt[8];

uniform int uPlumeCount;
uniform vec4 uPlumePosLen[12];
uniform vec4 uPlumeDirRad[12];
uniform vec4 uPlumeColInt[12];
uniform vec4 uPlumeOutMach[12];

uniform int uMoteCount;
uniform vec4 uMotePosRad[48];
uniform vec4 uMoteColAlpha[48];

uniform sampler2D uEllipTex;
uniform sampler2D uTrackTex;
uniform sampler2D uTileHdrTex;
uniform sampler2D uTileEllipTex;
uniform sampler2D uTileTrackTex;
uniform sampler2D uShadowTex;

float hash21(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float hash31(vec3 p) {
    return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453);
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i);
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

float fbm2(vec2 p) {
    return noise2(p) * 0.65 + noise2(p * 2.07 + vec2(13.1, -7.3)) * 0.35;
}

float fbm3(vec3 p) {
    return noise3(p) * 0.65 + noise3(p * 2.13 + vec3(7.1, -3.7, 11.4)) * 0.35;
}

int fetchTileEllipId(int tx, int ty, int k) {
    vec4 v = texelFetch(uTileEllipTex, ivec2(tx * 8 + (k >> 2), ty), 0);
    vec4 sel = vec4(equal(ivec4(0, 1, 2, 3), ivec4(k & 3)));
    return int(dot(v, sel) + 0.5);
}

int fetchTileTrackId(int tx, int ty, int k) {
    vec4 v = texelFetch(uTileTrackTex, ivec2(tx * 4 + (k >> 2), ty), 0);
    vec4 sel = vec4(equal(ivec4(0, 1, 2, 3), ivec4(k & 3)));
    return int(dot(v, sel) + 0.5);
}

mat3 fetchEllipQ(int id) {
    vec3 r0 = texelFetch(uEllipTex, ivec2(1, id), 0).xyz;
    vec3 r1 = texelFetch(uEllipTex, ivec2(2, id), 0).xyz;
    vec3 r2 = texelFetch(uEllipTex, ivec2(3, id), 0).xyz;
    return mat3(
        r0.x, r1.x, r2.x,
        r0.y, r1.y, r2.y,
        r0.z, r1.z, r2.z
    );
}

vec2 rayEllipInterval(int id, vec3 ro, vec3 rd) {
    vec4 cb = texelFetch(uEllipTex, ivec2(0, id), 0);
    mat3 Q = fetchEllipQ(id);
    vec3 o = Q * (ro - cb.xyz);
    vec3 d = Q * rd;
    float a = dot(d, d);
    float b = dot(o, d);
    float c = dot(o, o) - 1.0;
    float disc = b * b - a * c;
    if (disc < 0.0 || a < 1e-12) return vec2(-1.0);
    float sq = sqrt(disc);
    float invA = 1.0 / a;
    float t0 = (-b - sq) * invA;
    float t1 = (-b + sq) * invA;
    if (t1 <= 0.02) return vec2(-1.0);
    return vec2(t0, t1);
}

vec4 ellipSdNormal(int id, vec3 p) {
    vec4 cb = texelFetch(uEllipTex, ivec2(0, id), 0);
    mat3 Q = fetchEllipQ(id);
    vec3 q = Q * (p - cb.xyz);
    float k0 = max(length(q), 1e-6);
    vec3 g = transpose(Q) * q;
    float gLen = max(length(g), 1e-6);
    float k1 = gLen / k0;
    float sd = (k0 - 1.0) / max(k1, 1e-5);
    return vec4(g / gLen, sd);
}

vec2 sminHyperfocal(float a, float b, float k) {
    float hk = max(k * uSminScale, 1e-4);
    float h = clamp(0.5 + 0.5 * (b - a) / hk, 0.0, 1.0);
    float d = mix(b, a, h) - hk * h * (1.0 - h);
    return vec2(d, h);
}

vec3 rayTri(vec3 ro, vec3 rd, vec3 v0, vec3 v1, vec3 v2) {
    vec3 e1 = v1 - v0;
    vec3 e2 = v2 - v0;
    vec3 pvec = cross(rd, e2);
    float det = dot(e1, pvec);
    if (abs(det) < 1e-7) return vec3(-1.0);
    float invDet = 1.0 / det;
    vec3 tvec = ro - v0;
    float u = dot(tvec, pvec) * invDet;
    if (u < -1e-4 || u > 1.0001) return vec3(-1.0);
    vec3 qvec = cross(tvec, e1);
    float v = dot(rd, qvec) * invDet;
    if (v < -1e-4 || (u + v) > 1.0002) return vec3(-1.0);
    float t = dot(e2, qvec) * invDet;
    if (t <= 0.04) return vec3(-1.0);
    return vec3(t, clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0));
}

void intersectTrackSeg(int si, vec3 ro, vec3 rd, inout float bestT, inout vec3 bestN, inout vec3 meta, inout bool hitCurb, inout bool anyHit) {
    int n = 384;
    int s0 = si % n;
    int s1 = (si + 1) % n;
    vec4 p0w = texelFetch(uTrackTex, ivec2(s0, 0), 0);
    vec4 p1w = texelFetch(uTrackTex, ivec2(s1, 0), 0);
    vec3 r0 = texelFetch(uTrackTex, ivec2(s0, 1), 0).xyz;
    vec3 r1 = texelFetch(uTrackTex, ivec2(s1, 1), 0).xyz;
    vec3 u0 = texelFetch(uTrackTex, ivec2(s0, 2), 0).xyz;
    vec3 u1 = texelFetch(uTrackTex, ivec2(s1, 2), 0).xyz;

    vec3 aL = p0w.xyz - r0 * p0w.w;
    vec3 aR = p0w.xyz + r0 * p0w.w;
    vec3 bL = p1w.xyz - r1 * p1w.w;
    vec3 bR = p1w.xyz + r1 * p1w.w;

    vec3 aLd = p0w.xyz - r0 * (p0w.w + 0.58) - u0 * 0.82;
    vec3 aRd = p0w.xyz + r0 * (p0w.w + 0.58) - u0 * 0.82;
    vec3 bLd = p1w.xyz - r1 * (p1w.w + 0.58) - u1 * 0.82;
    vec3 bRd = p1w.xyz + r1 * (p1w.w + 0.58) - u1 * 0.82;

    vec3 h = rayTri(ro, rd, aL, aR, bR);
    if (h.x > 0.0 && h.x < bestT) {
        bestT = h.x;
        bestN = normalize(mix(u0, u1, h.z));
        meta = vec3(clamp(h.y + h.z, 0.0, 1.0), (float(si) + h.z) / 384.0, 0.0);
        hitCurb = false;
        anyHit = true;
    }
    h = rayTri(ro, rd, aL, bR, bL);
    if (h.x > 0.0 && h.x < bestT) {
        bestT = h.x;
        float along = clamp(h.y + h.z, 0.0, 1.0);
        bestN = normalize(mix(u0, u1, along));
        meta = vec3(h.y, (float(si) + along) / 384.0, 0.0);
        hitCurb = false;
        anyHit = true;
    }

    vec3 lnA = normalize(-r0 * 0.82 + u0 * 0.57);
    vec3 lnB = normalize(-r1 * 0.82 + u1 * 0.57);
    h = rayTri(ro, rd, aL, bL, bLd);
    if (h.x > 0.0 && h.x < bestT) {
        bestT = h.x;
        float along = clamp(h.y + h.z, 0.0, 1.0);
        bestN = normalize(mix(lnA, lnB, along));
        meta = vec3(0.0, (float(si) + along) / 384.0, 1.0);
        hitCurb = true;
        anyHit = true;
    }
    h = rayTri(ro, rd, aL, bLd, aLd);
    if (h.x > 0.0 && h.x < bestT) {
        bestT = h.x;
        bestN = normalize(mix(lnA, lnB, h.y));
        meta = vec3(0.0, (float(si) + h.y) / 384.0, 1.0);
        hitCurb = true;
        anyHit = true;
    }

    vec3 rnA = normalize(r0 * 0.82 + u0 * 0.57);
    vec3 rnB = normalize(r1 * 0.82 + u1 * 0.57);
    h = rayTri(ro, rd, aR, bRd, bR);
    if (h.x > 0.0 && h.x < bestT) {
        bestT = h.x;
        float along = clamp(h.y + h.z, 0.0, 1.0);
        bestN = normalize(mix(rnA, rnB, along));
        meta = vec3(1.0, (float(si) + along) / 384.0, 1.0);
        hitCurb = true;
        anyHit = true;
    }
    h = rayTri(ro, rd, aR, aRd, bRd);
    if (h.x > 0.0 && h.x < bestT) {
        bestT = h.x;
        bestN = normalize(mix(rnA, rnB, h.z));
        meta = vec3(1.0, (float(si) + h.z) / 384.0, 1.0);
        hitCurb = true;
        anyHit = true;
    }
}

vec3 evalSky(vec3 rd) {
    float mu = clamp(rd.y, 0.0, 1.0);
    float om = 1.0 - mu;
    float airmass = 1.0 / (mu + 0.028 * om * om * om + 0.026);
    float ee = clamp(uEcc, 0.0, 2.5);
    float foc = max(abs(uFocus), 0.25);
    float rayT = clamp(exp(-0.095 * airmass * (1.0 + 0.06 * ee)), 0.0, 1.0);
    float ozoneHz = clamp(1.0 - exp(-0.062 * airmass * (0.85 + 0.10 * min(foc, 2.5))), 0.0, 1.0);

    float dotSun = dot(rd, uSunDir);
    float sd = max(dotSun, 0.0);
    float sd2 = sd * sd;
    float sd4 = sd2 * sd2;
    float nightK = clamp(uStarIntensity, 0.0, 1.0);

    float dF = max(1.0 + 0.76 * 0.76 - 2.0 * 0.76 * dotSun, 0.025);
    float hgF = (1.0 - 0.76 * 0.76) / (12.56637 * dF * sqrt(dF));
    float dB = max(1.0 + 0.36 * 0.36 + 2.0 * 0.36 * dotSun, 0.06);
    float hgB = (1.0 - 0.36 * 0.36) / (12.56637 * dB * sqrt(dB));
    float miePh = clamp(0.78 * hgF + 0.22 * hgB, 0.0, 6.0);

    float hzT = (1.0 - rayT) * (0.76 + 0.24 * (1.0 - rayT));
    vec3 col = mix(uSkyZenith, uSkyHorizon, hzT);
    col = mix(col, uFogCol, ozoneHz * 0.42);
    float antiSun = clamp(-dotSun, 0.0, 1.0);
    float venus = antiSun * antiSun * smoothstep(0.24, 0.0, mu) * ozoneHz * (0.20 * (1.0 - nightK * 0.65));
    col += vec3(1.0, 0.62, 0.56) * venus;
    col += uSunGlowCol * (miePh * (0.16 + 0.14 * (1.0 - mu * 0.65)) * (1.0 - nightK * 0.55));

    if (nightK > 0.25 && mu > 0.10) {
        float mwBand = pow(1.0 - clamp(abs(rd.x * 0.65 + rd.z * 0.76) * 2.2, 0.0, 1.0), 2.0);
        float mwTex = fbm2(rd.xz * 3.8 + vec2(4.1, -2.7));
        float mw = mwBand * smoothstep(0.38, 0.78, mwTex) * nightK * 0.16;
        col += vec3(0.46, 0.58, 0.84) * mw;
    }

    float cloudA = 0.0;
    if (rd.y > 0.018) {
        float proj = 285.0 / (rd.y + 0.058);
        vec2 w = rd.xz * proj + vec2(uTime * 1.4, uTime * 0.6);
        float wx = noise2(w * 0.0022 + vec2(-1.4, 3.7)) * 42.0;
        float wz = noise2(w * 0.0022 + vec2(5.1, -2.2)) * 42.0;
        vec2 p = (w + vec2(wx, wz)) * 0.0045 + vec2(2.3, -1.7);
        float dBase = fbm2(p) * 0.78 + noise2(p * 3.9 + vec2(-2.1, 1.5)) * 0.22;
        float cov = clamp((dBase - 0.49) * 3.8, 0.0, 1.0);
        if (cov > 0.004) {
            vec2 sSt = uSunDir.xz * 0.055;
            float s1 = clamp((fbm2(p + sSt) - 0.49) * 3.4, 0.0, 1.0);
            float s2 = clamp((fbm2(p + sSt * 2.4) - 0.49) * 3.4, 0.0, 1.0);
            float s3 = clamp((noise2(p + sSt * 4.2) - 0.49) * 3.2, 0.0, 1.0);
            float tauSun = s1 * 0.55 + s2 * 0.85 + s3 * 1.15;
            float sunTrans = exp(-tauSun * 0.85);
            float powder = 1.0 - exp(-cov * 2.8);
            float silver = 0.28 + 0.72 * sd4 + 0.42 * min(miePh * 0.35, 1.0);
            vec3 topLit = uSunCol * (0.36 * (0.28 + 0.72 * sunTrans) * (0.45 + 0.55 * powder) * (0.42 + 0.58 * silver));
            vec3 ambTop = uSkyZenith * (0.52 + 0.25 * mu);
            vec3 botBounce = mix(uFogCol * 0.68, uWaterShallow * 0.44, 0.35);
            vec3 cloudCol = mix(botBounce, ambTop, 0.45 + 0.55 * sunTrans) + topLit;
            float fade = smoothstep(0.018, 0.22, rd.y);
            cloudA = cov * fade * 0.86;
            col = mix(col, cloudCol, cloudA);
        }
        if (rd.y > 0.07) {
            float cirProj = 540.0 / (rd.y + 0.13);
            vec2 cirP = vec2(rd.x * cirProj * 0.34 + uTime * 0.5, rd.z * cirProj * 1.18 - uTime * 0.2);
            float cirR = noise2(cirP * 0.0058 + vec2(7.1, -3.4)) * 0.65 + noise2(cirP * 0.014 + vec2(-1.9, 4.8)) * 0.35;
            float cir = clamp((cirR - 0.56) * 2.7, 0.0, 1.0);
            if (cir > 0.01) {
                float cFade = smoothstep(0.07, 0.34, rd.y) * 0.26 * (1.0 - cloudA * 0.6);
                vec3 cirCol = mix(uSkyZenith, uSunCol, 0.42 + 0.36 * sd2);
                col = mix(col, cirCol, cir * cFade);
                cloudA = clamp(cloudA + cir * cFade * (1.0 - cloudA), 0.0, 0.94);
            }
        }
    }

    if (sd > 0.992) {
        float disk = smoothstep(0.9965, 0.9997, sd) * (1.0 - cloudA * 0.72);
        float corona = pow(smoothstep(0.992, 0.9992, sd), 2.0) * (1.0 - cloudA * 0.45);
        float diskGain = (uStarIntensity > 0.4) ? 1.4 : 2.8;
        col += uSunCol * (disk * diskGain) + uSunGlowCol * (corona * 0.55);
    }

    if (uStarIntensity > 0.01 && rd.y > 0.05 && cloudA < 0.78) {
        float su = atan(rd.z, rd.x) * 44.0 + uTime * 0.01;
        float sv = rd.y * 86.0;
        vec2 fl = floor(vec2(su, sv));
        vec2 fr = fract(vec2(su, sv)) - 0.5;
        float d = length(fr);
        float h = hash21(fl);
        if (h > 0.915) {
            float tw = 0.72 + 0.28 * sin(uTime * 2.1 + h * 40.0);
            float vis = max(1.0 - cloudA * 0.92, 0.0);
            float s = (1.0 - smoothstep(0.03, 0.16, d)) * uStarIntensity * smoothstep(0.05, 0.35, rd.y) * tw * vis;
            vec3 tempCol = mix(vec3(1.0, 0.88, 0.76), vec3(0.80, 0.92, 1.0), (h - 0.915) * 11.7);
            col += tempCol * (s * 1.45);
        }
    }
    return col;
}

vec2 hfAerialPerspective(float dist, float worldY, float fogDensity, float ecc, float focus) {
    float d = max(dist, 0.0);
    float y = max(worldY, 0.0);
    float foc = max(abs(focus), 0.25);
    float ee = clamp(ecc, 0.0, 2.5);
    float hFac = exp(-y * (1.0 / 56.0));
    float effDens = max(fogDensity, 0.0) * (0.24 + 0.96 * hFac);
    float valleyCap = min(0.76 * hFac + 0.12, 0.84);
    float valleyMist = clamp(1.0 - exp(-d * effDens), 0.0, valleyCap);

    float invMax = 1.0 / max(asinh(4800.0 * 0.0014 * foc), 1e-4);
    float af = clamp(asinh(d * 0.0014 * foc) * invMax, 0.0, 1.0);
    float altClear = 1.0 - clamp(y * (1.0 / 540.0), 0.0, 0.58);
    float aerialBlue = clamp(af * (0.34 + 0.06 * ee) * (0.48 + 0.52 * altClear), 0.0, 0.44);
    return vec2(valleyMist, aerialBlue);
}

float hfTerrainStep(float dist, float clearance, float focus) {
    float foc = max(abs(focus), 0.25);
    float d = max(dist, 0.0);
    float hfCurve = asinh(d * 0.0020 * foc) * 14.0;
    float farAccel = max(d - 1000.0, 0.0) * 0.080;
    float base = 16.0 + hfCurve + d * 0.055 + farAccel;
    return max(base, max(clearance, 0.0) * 0.65);
}

float distantTerrainHeight(vec2 xz) {
    float r = length(xz);
    if (r < 250.0) return -6.0;
    float ang = atan(xz.y, xz.x);
    float innerEnv = smoothstep(255.0, 420.0, r) * (1.0 - smoothstep(760.0, 1080.0, r) * 0.72);
    float bay = clamp(0.48 + 0.52 * sin(ang * 2.0 - 0.4), 0.16, 1.0);
    float nBroad = fbm2(xz * 0.0042 + vec2(4.1, -2.9));
    float rv = 2.0 * noise2(xz * 0.0095 + vec2(-1.7, 6.3)) - 1.0;
    float nRidge = max(1.0 - sqrt(rv * rv + 0.035), 0.0);
    float dv = 2.0 * noise2(xz * 0.021 + vec2(3.3, -5.1)) - 1.0;
    float nDet = max(1.0 - sqrt(dv * dv + 0.04), 0.0);
    float hInner = (nBroad * 64.0 + nRidge * nRidge * 58.0 + nDet * nDet * 18.0 - 14.0) * innerEnv * bay;
    float outerEnv = smoothstep(840.0, 1320.0, r) * (1.0 - smoothstep(2020.0, 2380.0, r));
    float hOuter = 0.0;
    if (outerEnv > 0.001) {
        float oBroad = fbm2(xz * 0.0021 + vec2(-6.7, 3.1));
        float orv = 2.0 * noise2(xz * 0.0048 + vec2(2.5, -4.9)) - 1.0;
        float oRidge = max(1.0 - sqrt(orv * orv + 0.04), 0.0);
        float odv = 2.0 * noise2(xz * 0.011 + vec2(-4.2, 1.8)) - 1.0;
        float oDet = max(1.0 - sqrt(odv * odv + 0.04), 0.0);
        float oBay = clamp(0.48 + 0.52 * abs(sin(ang * 3.0 + 0.9)), 0.34, 1.0);
        hOuter = (oBroad * 182.0 + oRidge * oRidge * 142.0 + oDet * oDet * 34.0 - 15.0) * outerEnv * oBay;
    }
    float farEnv = smoothstep(2150.0, 2980.0, r) * (1.0 - smoothstep(4180.0, 4720.0, r));
    float hFar = 0.0;
    if (farEnv > 0.001) {
        float fBroad = fbm2(xz * 0.00105 + vec2(11.3, -7.8));
        float frv = 2.0 * noise2(xz * 0.0024 + vec2(-4.1, 8.7)) - 1.0;
        float fRidge = max(1.0 - sqrt(frv * frv + 0.045), 0.0);
        float fdv = 2.0 * noise2(xz * 0.0052 + vec2(7.4, -3.6)) - 1.0;
        float fDet = max(1.0 - sqrt(fdv * fdv + 0.045), 0.0);
        float fBay = clamp(0.50 + 0.50 * cos(ang * 2.0 + 1.35), 0.44, 1.0);
        hFar = (fBroad * 470.0 + fRidge * fRidge * 340.0 + fDet * fDet * 85.0 - 16.0) * farEnv * fBay;
    }
    return max(max(hInner, hOuter), hFar) - (1.0 - max(max(innerEnv, outerEnv), farEnv)) * 4.0;
}

vec3 distantTerrainNormal(vec2 xz) {
    float e = (abs(xz.x) < 1160.0 && abs(xz.y) < 1160.0) ? 5.0 : 18.0;
    float hx = distantTerrainHeight(xz + vec2(e, 0.0)) - distantTerrainHeight(xz - vec2(e, 0.0));
    float hz = distantTerrainHeight(xz + vec2(0.0, e)) - distantTerrainHeight(xz - vec2(0.0, e));
    return normalize(vec3(-hx, 2.0 * e, -hz));
}

bool evalDistantTerrain(vec3 ro, vec3 rd, float maxT, out float hitT, out vec3 outCol) {
    hitT = maxT;
    outCol = vec3(0.0);
    if (rd.y > 0.44 || rd.y < -0.12 || ro.y < 0.0) return false;
    float t = max(248.0 - length(ro.xz), 32.0);
    float endT = min(maxT, 4800.0);
    if (t >= endT) return false;
    float prevT = t;
    for (int stp = 0; stp < 30; stp++) {
        vec3 p = ro + rd * t;
        if (p.y < -4.0 || (rd.y > 0.0 && p.y > 660.0)) return false;
        float h = distantTerrainHeight(p.xz);
        float d = p.y - h;
        if (d <= 0.0) {
            float ta = prevT, tb = t;
            for (int bs = 0; bs < 3; bs++) {
                float tm = 0.5 * (ta + tb);
                vec3 pm = ro + rd * tm;
                if (pm.y - distantTerrainHeight(pm.xz) > 0.0) ta = tm;
                else tb = tm;
            }
            float th = 0.5 * (ta + tb);
            vec3 ph = ro + rd * th;
            vec3 n = distantTerrainNormal(ph.xz);
            float slope = n.y;
            float strata = 0.5 + 0.5 * sin(ph.y * 0.22 + ph.x * 0.018 + ph.z * 0.014);
            vec3 rockCol = mix(vec3(0.36, 0.37, 0.39), vec3(0.57, 0.53, 0.46), strata * (1.0 - smoothstep(0.62, 0.90, slope)));
            float treeVar = 0.5 + 0.5 * sin(ph.x * 0.032 - ph.z * 0.028);
            vec3 forestCol = mix(vec3(0.14, 0.31, 0.19), vec3(0.22, 0.39, 0.23), treeVar);
            vec3 alb = mix(rockCol, forestCol,
                smoothstep(0.50, 0.80, slope) * (1.0 - smoothstep(48.0, 92.0, ph.y)));
            float snowCov = clamp(
                smoothstep(108.0, 175.0, ph.y) * smoothstep(0.36, 0.78, slope) + smoothstep(220.0, 340.0, ph.y) * 0.78,
                0.0,
                0.96
            );
            alb = mix(alb, vec3(0.90, 0.93, 0.98), snowCov);
            float ndl = max(dot(n, uSunDir), 0.0);
            float hemi = 0.5 + 0.5 * n.y;
            vec3 amb = mix(uWaterDeep * 0.56, uSkyZenith, hemi * 0.82);
            float valAo = 0.64 + 0.36 * smoothstep(0.0, 140.0, ph.y);
            float crest = ndl * smoothstep(95.0, 260.0, ph.y) * 0.24;
            hitT = th;
            vec3 rawCol = alb * (uSunCol * (ndl * 0.86 + crest) + amb * (0.48 * valAo));
            float shoreMist = smoothstep(14.0, 0.0, ph.y) * 0.42;
            outCol = mix(rawCol, uFogCol, shoreMist);
            return true;
        }
        prevT = t;
        t += hfTerrainStep(t, d, uFocus);
        if (t >= endT) break;
    }
    return false;
}

float pbrCurvatureRoughnessAA(float rough, float curv) {
    float r = clamp(rough, 0.04, 1.0);
    float a2 = r * r;
    float kv = clamp(abs(curv) * (0.14 + 0.04 * clamp(uEcc, 0.0, 3.0)), 0.0, 0.65);
    return clamp(sqrt(min(a2 + kv * kv * 0.35, 1.0)), 0.04, 1.0);
}

float aoHyperfocalSeamFillet(float seamW, float curv, float baseAO) {
    float s = clamp(seamW, 0.0, 1.0);
    float bell = 4.0 * s * (1.0 - s);
    float foc = max(abs(uFocus), 0.20);
    float conc = clamp(asinh(abs(curv) / foc) * 0.24, 0.0, 0.30);
    return clamp(baseAO * (1.0 - bell * conc), 0.32, 1.0);
}

float hfZEncode(float t, float nearC, float farC, float focus) {
    float n = max(nearC, 0.0001);
    float f = max(farC, n + 1.0);
    float s = 0.04 * max(abs(focus), 0.25);
    float d = clamp(t, n, f) - n;
    return clamp(asinh(d * s) / max(asinh((f - n) * s), 1e-6), 0.0, 1.0);
}

float hfZToCoc(float zCam, float focalDist, float fstop, float dofStrength) {
    float z = max(zCam, 0.05);
    float fLen = 0.042;
    float coc = ((z - focalDist) / z) * (fLen * fLen / (max(fstop, 0.5) * 0.036 * max(focalDist - fLen, 0.1)));
    return clamp(coc * 95.0 * dofStrength, -1.0, 1.0);
}

vec3 hfFullviewCascade(float dist, float nearC, float farC, float ecc, float focus) {
    float d = max(dist, max(nearC, 0.01));
    float foc = max(abs(focus), 0.25);
    float macroN = asinh(max(d - nearC, 0.0) * 0.24 * foc) / max(asinh(max(14.0 - nearC, 1.0) * 0.24 * foc), 1e-4);
    float macroW = pow(1.0 - clamp(macroN, 0.0, 1.0), 2.0);
    float farU = clamp(max(d - 240.0, 0.0) / max(farC - 240.0, 100.0), 0.0, 1.0);
    float farClarity = clamp((asinh(farU * foc * 2.1) / max(asinh(foc * 2.1), 1e-4)) * (0.86 + 0.14 * clamp(ecc, 0.0, 2.5) * 0.4), 0.0, 1.0);
    float balTier = (d < 14.0) ? -1.0 : ((d >= 260.0) ? 1.0 : 0.0);
    return vec3(macroW, farClarity, balTier);
}

float hfMacroRelief(vec3 p, float dist, float nearC) {
    if (dist >= 14.0) return 0.0;
    float t = clamp(max(dist - nearC, 0.0) / max(14.0 - nearC, 1.0), 0.0, 1.0);
    float att = (1.0 - t) * (1.0 - t);
    float s1 = sin(p.x * 14.5 + p.z * 11.2) * cos(p.y * 13.7 - p.z * 9.4);
    float s2 = sin(p.x * 29.0 - p.y * 23.0 + p.z * 26.0) * 0.45;
    return (s1 + s2) * 0.55 * att;
}

float hfFiberAnisoGrain(vec3 p, vec3 tang, float lineiness, float focus) {
    float lin = clamp(lineiness, 0.0, 1.0);
    vec3 t = normalize(tang);
    vec3 up = (abs(t.y) < 0.85) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 b1 = normalize(cross(up, t));
    vec3 b2 = cross(t, b1);
    float fAlong = 14.0 * (1.0 - 0.86 * lin);
    float fPerp = 14.0 * (1.0 + 1.55 * lin);
    vec3 q = t * (dot(p, t) * fAlong) + b1 * (dot(p, b1) * fPerp) + b2 * (dot(p, b2) * fPerp);
    float n = noise3(q) * 0.65 + noise3(q * 1.9 + vec3(2.3, -4.1, 1.7)) * 0.35;
    float foc = max(abs(focus), 0.25);
    return clamp(asinh(max(n - 0.28, 0.0) * 2.2 * foc) / max(asinh(foc * 2.2), 1e-4), 0.0, 1.0);
}

vec3 hfConfocalCaustic(float ndv, vec3 p, float clearcoat) {
    float om = clamp(1.0 - ndv, 0.0, 1.0);
    float ph = om * 4.2 + p.y * 0.85 + 0.35 * asinh(max(abs(uFocus), 0.25) * (1.0 + 0.25 * clamp(uEcc, 0.0, 2.5)));
    vec3 tint = vec3(0.55) + 0.45 * vec3(cos(ph), cos(ph + 2.094), cos(ph + 4.188));
    return tint * (pow(om, 4.0) * 0.10 * (0.4 + 0.6 * clearcoat));
}

vec2 evalShadowAndAO(vec3 p, vec3 n, int skipGroup) {
    if (abs(p.x) > 256.0 || abs(p.z) > 256.0) return vec2(1.0);
    int gx = clamp(int(floor((p.x + 256.0) / 16.0)), 0, 31);
    int gz = clamp(int(floor((p.z + 256.0) / 16.0)), 0, 31);
    float sh = 1.0;
    float ao = 1.0;
    vec3 ro = p + n * 0.075;
    for (int b = 0; b < 4; b++) {
        vec4 pack = texelFetch(uShadowTex, ivec2(gx * 4 + b, gz), 0);
        float ids[4] = float[4](pack.x, pack.y, pack.z, pack.w);
        for (int j = 0; j < 4; j++) {
            if (ids[j] < -0.5) return vec2(sh, clamp(ao, 0.32, 1.0));
            int ei = int(ids[j] + 0.5);
            vec4 gm = texelFetch(uEllipTex, ivec2(6, ei), 0);
            if (skipGroup != 0 && int(gm.x + 0.5) == skipGroup) continue;
            vec4 cb = texelFetch(uEllipTex, ivec2(0, ei), 0);
            vec3 rel = cb.xyz - ro;
            float d2 = dot(rel, rel);
            float br = cb.w;
            float maxAO = br * 3.8 + 2.0;
            if (d2 < maxAO * maxAO) {
                float d = max(sqrt(d2), 1e-4);
                float ndl = max(dot(n, rel / d), 0.0);
                float occ = clamp(br * br / (d2 + br * br * 0.35), 0.0, 1.0) * ndl;
                ao *= clamp(1.0 - occ * 0.42, 0.35, 1.0);
            }
            float tProj = dot(rel, uSunDir);
            if (tProj > 0.02 && tProj < 85.0) {
                vec3 closest = rel - uSunDir * tProj;
                float pad = br + 0.12 * tProj + 0.25;
                if (dot(closest, closest) < pad * pad) {
                    mat3 Q = fetchEllipQ(ei);
                    vec3 o = Q * (-rel);
                    if (dot(o, o) < 1.02) continue;
                    vec3 d = Q * uSunDir;
                    float a = max(dot(d, d), 1e-8);
                    float tU = max(-dot(o, d) / a, 0.0);
                    float rU = length(o + d * tU);
                    float pen = smoothstep(0.88, 0.88 + 0.18 + 0.022 * tProj, rU);
                    sh = min(sh, 0.18 + 0.82 * pen);
                    if (sh < 0.20) return vec2(sh, clamp(ao, 0.32, 1.0));
                }
            }
        }
    }
    return vec2(sh, clamp(ao, 0.32, 1.0));
}

void applyPhotorealMaterial(int matId, vec3 p, vec3 n, vec3 alb, float rough, float hitT,
    out vec3 outN, out vec3 outAlb, out float outRough, out float clearcoat)
{
    float fade = 1.0 / (1.0 + hitT * 0.024);
    outN = n;
    outAlb = alb;
    outRough = rough;
    clearcoat = 0.0;
    if (fade < 0.06) {
        if (matId == 0) clearcoat = 0.55;
        return;
    }
    if (matId == 0) {
        clearcoat = 0.85;
        float fl = (noise3(p * 18.0) - 0.5) * 0.04 * fade;
        outAlb = clamp(alb + vec3(fl), 0.02, 1.0);
    } else if (matId == 4) {
        float strata = fbm3(vec3(p.x * 0.65, p.y * 2.1, p.z * 0.65));
        float grain = noise3(p * 4.5);
        float bump = ((strata - 0.5) * 0.28 + (grain - 0.5) * 0.14) * fade;
        outN = normalize(vec3(n.x + bump, n.y, n.z - bump * 0.7));
        outAlb = clamp(alb * (0.86 + 0.28 * strata), 0.03, 0.98);
        if (p.y > 0.75 && p.y < 4.5 && n.y > 0.72 && alb.g > alb.r * 0.92) {
            vec3 grass = mix(vec3(0.24, 0.44, 0.24), vec3(0.36, 0.55, 0.30), grain);
            outAlb = mix(outAlb, grass, smoothstep(0.72, 0.88, n.y) * 0.55);
        }
        float wet = 1.0 - smoothstep(0.15, 0.85, p.y);
        if (p.y < 0.78 && rough > 0.45) {
            outAlb *= (1.0 - 0.32 * wet);
            outRough = rough * (1.0 - 0.62 * wet) + 0.12 * wet;
            clearcoat = wet * 0.55;
        }
    } else if (matId == 5) {
        float leaf = fbm3(p * 2.8);
        float g2 = noise3(p * 7.5);
        outN = normalize(vec3(n.x + (leaf - 0.5) * 0.42 * fade, n.y + (leaf - 0.5) * 0.22 * fade, n.z + (g2 - 0.5) * 0.42 * fade));
        outAlb = clamp(alb * (0.80 + 0.42 * leaf), 0.02, 1.0);
    } else if (matId == 2) {
        float weave = sin(p.x * 38.0) * cos(p.z * 38.0) * 0.04 * fade;
        outAlb = clamp(alb + vec3(weave), 0.02, 1.0);
    } else if (matId == 9) {
        float groove = sin((p.x + p.z) * 42.0 + p.y * 18.0) * 0.14 * fade;
        outN = normalize(vec3(n.x + groove, n.y, n.z - groove * 0.65));
        float mel = 0.88 + 0.24 * noise3(p * 12.0);
        outAlb = clamp(alb * mel, 0.02, 1.0);
    }
}

vec3 hfExhaustBlackbody(float tempNorm) {
    float t = clamp(tempNorm, 0.0, 2.4);
    vec3 c0 = vec3(0.24, 0.28, 0.34);
    vec3 c1 = vec3(0.62, 0.36, 0.24);
    vec3 c2 = vec3(1.32, 0.66, 0.20);
    vec3 c3 = vec3(1.62, 1.42, 1.04);
    vec3 c4 = vec3(1.12, 1.52, 1.92);
    if (t < 0.28) return mix(c0, c1, t / 0.28);
    if (t < 0.78) return mix(c1, c2, (t - 0.28) / 0.50);
    if (t < 1.35) return mix(c2, c3, (t - 0.78) / 0.57);
    return mix(c3, c4, (t - 1.35) / 1.05);
}

vec3 evalHyperfocalPBR(
    vec3 p, vec3 n, vec3 v, vec3 alb, float rough, float metal, float sss, float emit,
    float curv, float seamW, int matId, float hitT, int skipGrp
) {
    if (emit > 0.01) {
        float fres = pow(1.0 - max(dot(n, v), 0.0), 2.0);
        return alb * (emit * (1.0 + 0.35 * fres));
    }
    vec3 mn, malb;
    float mrough, clearcoat;
    applyPhotorealMaterial(matId, p, n, alb, rough, hitT, mn, malb, mrough, clearcoat);
    vec3 fvCascade = hfFullviewCascade(hitT, 0.05, 4800.0, uEcc, uFocus);
    float macRel = hfMacroRelief(p, hitT, 0.05) * fvCascade.x;
    malb = clamp(malb * (1.0 + macRel * 0.06), 0.02, 1.0);
    if (matId == 9 || matId == 2) {
        vec3 upF = (abs(mn.y) > 0.90) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        vec3 tangF = normalize(cross(mn, upF));
        float fGrain = hfFiberAnisoGrain(p, tangF, (matId == 9) ? 0.88 : 0.58, uFocus);
        malb = clamp(malb * (0.86 + 0.26 * fGrain), 0.02, 1.0);
    }

    float rAA = pbrCurvatureRoughnessAA(mrough, curv);
    vec2 shAo = evalShadowAndAO(p, mn, skipGrp);
    float sh = shAo.x;
    float ao = aoHyperfocalSeamFillet(seamW, curv, shAo.y);

    float ndl = max(dot(mn, uSunDir), 0.0);
    float ndv = max(dot(mn, v), 0.001);
    vec3 h = normalize(v + uSunDir);
    float ndh = max(dot(mn, h), 0.0);
    float vdh = clamp(dot(v, h), 0.0, 1.0);

    float a = rAA * rAA;
    float a2 = a * a;
    float den = (ndh * ndh) * (a2 - 1.0) + 1.0;
    float dGGX = a2 / max(3.14159265 * den * den, 1e-5);
    float om = 1.0 - vdh;
    float om5 = om * om * om * om * om;
    vec3 f0 = mix(vec3(0.04), malb, metal);
    vec3 fres = f0 + (1.0 - f0) * om5;
    float kG = (rAA + 1.0) * (rAA + 1.0) * 0.125;
    float g = (ndv / (ndv * (1.0 - kG) + kG)) * (ndl / (ndl * (1.0 - kG) + kG));
    vec3 kulla = 1.0 + f0 * (rAA * 0.45);
    vec3 spec = (fres * dGGX * g / max(4.0 * ndv * ndl, 0.001)) * kulla;

    if (clearcoat > 0.02) {
        float ccA2 = 0.055 * 0.055 * 0.055 * 0.055;
        float ccDen = (ndh * ndh) * (ccA2 - 1.0) + 1.0;
        float ccD = ccA2 / max(3.14159265 * ccDen * ccDen, 1e-5);
        float ccF = 0.04 + 0.96 * om5;
        spec += vec3(min(ccD * ccF * 0.25 * clearcoat, 6.0));
    }

    if (matId == 9) {
        vec3 upH = (abs(mn.y) > 0.94) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        vec3 hairT = normalize(cross(mn, upH));
        float th = dot(hairT, h);
        float thR = clamp(th - 0.08, -1.0, 1.0);
        float sr = max(1.0 - thR * thR, 0.0);
        float sr8 = pow(sr, 16.0);
        float primR = clamp(sr8 * 0.92, 0.0, 1.8);
        float thT = clamp(th + 0.12, -1.0, 1.0);
        float st = max(1.0 - thT * thT, 0.0);
        float rimH = 1.0 / (1.0 + ndv * max(abs(uFocus), 0.25) * 0.95);
        float secT = clamp(pow(st, 4.0) * (0.42 + 0.14 * clamp(uEcc, 0.0, 2.0)) * (0.45 + 0.55 * rimH), 0.0, 1.4);
        spec += vec3(0.42, 0.38, 0.34) * primR + malb * vec3(0.65, 0.45, 0.28) * secT;
    }

    vec3 direct = (((1.0 - fres) * (1.0 - metal) * malb * 0.31830988 + spec) * uSunCol * ndl) * sh;

    float foc = max(abs(uFocus), 0.20);
    float hWarp = clamp(0.5 + 0.5 * asinh(mn.y * foc) * uInvAsinhFocus, 0.0, 1.0);
    vec3 gndCol = uWaterShallow * 0.26;
    vec3 skyAmb = mix(uSkyHorizon, uSkyZenith, clamp(hWarp * 0.82, 0.0, 1.0));
    if (clearcoat > 0.20) {
        direct += hfConfocalCaustic(ndv, p, clearcoat);
    }
    vec3 amb = mix(gndCol, skyAmb, smoothstep(-0.15, 0.85, hWarp));

    vec3 reflDir = reflect(-v, mn);
    float rWarp = clamp(0.5 + 0.5 * asinh(reflDir.y * foc) * uInvAsinhFocus, 0.0, 1.0);
    vec3 envRefl = mix(uSkyHorizon, uSkyZenith, rWarp);
    float fEnv = pow(1.0 - ndv, 4.0);
    float ccBoost = 1.0 + clearcoat * 0.65;
    vec3 ibl = (malb * amb * (1.0 - 0.62 * metal) + (f0 + envRefl * 0.42 * ccBoost) * fEnv * (1.05 - 0.68 * rAA)) * kulla * ao;

    vec3 sssCol = vec3(0.0);
    float effSss = clamp(sss + seamW * 0.14, 0.0, 2.0);
    if (effSss > 0.01) {
        float wrap = max((dot(mn, uSunDir) + 0.48) / 1.48, 0.0);
        float back = pow(max(dot(v, -(uSunDir + mn * 0.35)), 0.0), 3.0);
        float sStr = effSss * (wrap * 0.24 + back * 0.50) * (0.45 + 0.55 * sh);
        sssCol = malb * uSunCol * vec3(1.18, 0.86, 0.68) * sStr;
    }

    vec3 bounce = vec3(0.0);
    for (int li = 0; li < uLanternCount; li++) {
        vec4 lp = uLanternPosRad[li];
        vec4 lc = uLanternColInt[li];
        vec3 dl = lp.xyz - p;
        float d2 = dot(dl, dl);
        if (d2 < lp.w * lp.w) {
            float d = max(sqrt(d2), 0.1);
            float att = pow(1.0 - d / lp.w, 2.0) * lc.w / (1.0 + 0.08 * d2);
            float lNdl = max(dot(mn, dl / d) + 0.30, 0.0) / 1.30;
            bounce += malb * lc.rgb * (att * lNdl * 0.58);
        }
    }
    return direct + ibl + sssCol + bounce;
}

void main() {
    float sx = vNdc.x * uAspect * uTanHalfFov;
    float sy = vNdc.y * uTanHalfFov;
    vec3 ro = uCamEye;
    vec3 rd = normalize(uCamFwd + uCamRight * sx + uCamUp * sy);

    int tx = clamp(int(floor(gl_FragCoord.x / 16.0)), 0, uTileDim.x - 1);
    int ty = clamp(int(floor((uRes.y - gl_FragCoord.y) / 16.0)), 0, uTileDim.y - 1);
    vec4 thdr = texelFetch(uTileHdrTex, ivec2(tx, ty), 0);
    int ec = int(thdr.x + 0.5);
    int tc = int(thdr.y + 0.5);

    float bestT = 4900.0;
    int hitKind = 0;
    vec3 hitN = vec3(0.0, 1.0, 0.0);
    vec3 hitAlb = vec3(0.8);
    float hitRough = 0.5;
    float hitMetal = 0.0;
    float hitSss = 0.0;
    float hitEmit = 0.0;
    float hitCurv = 0.2;
    float hitSeam = 0.0;
    int hitMat = 0;
    int hitSkipGrp = 0;
    vec3 trackMeta = vec3(0.5, 0.0, 0.0);
    bool trackCurb = false;

    for (int k = 0; k < tc; k++) {
        int si = fetchTileTrackId(tx, ty, k);
        bool anyT = false;
        intersectTrackSeg(si, ro, rd, bestT, hitN, trackMeta, trackCurb, anyT);
        if (anyT) hitKind = 2;
    }

    float bestET = bestT;
    int bestEId = -1;
    int bestGrp = 0;
    for (int k = 0; k < ec; k++) {
        int ei = fetchTileEllipId(tx, ty, k);
        vec4 cb = texelFetch(uEllipTex, ivec2(0, ei), 0);
        vec3 rel = cb.xyz - ro;
        float tcProj = dot(rel, rd);
        float br = cb.w;
        if (tcProj - br > bestET || tcProj + br < 0.05) continue;
        float rPad = br + 0.04;
        if (dot(rel, rel) - tcProj * tcProj > rPad * rPad) continue;
        vec2 iv = rayEllipInterval(ei, ro, rd);
        if (iv.y > 0.0) {
            float tHit = max(iv.x, 0.05);
            if (tHit < bestET) {
                bestET = tHit;
                bestEId = ei;
                bestGrp = int(texelFetch(uEllipTex, ivec2(6, ei), 0).x + 0.5);
            }
        }
    }

    if (bestEId >= 0 && bestET < bestT) {
        int sminSteps = (bestGrp == 0 || bestET >= 85.0) ? 0 : ((bestET < 38.0) ? 8 : 4);
        int members[12];
        int mc = 0;
        float maxK = texelFetch(uEllipTex, ivec2(5, bestEId), 0).w;
        if (sminSteps > 0) {
            for (int k = 0; k < ec && mc < 12; k++) {
                int ei = fetchTileEllipId(tx, ty, k);
                int g = int(texelFetch(uEllipTex, ivec2(6, ei), 0).x + 0.5);
                if (g == bestGrp) {
                    vec4 cb = texelFetch(uEllipTex, ivec2(0, ei), 0);
                    float tcProj = dot(cb.xyz - ro, rd);
                    if (abs(tcProj - bestET) < cb.w + maxK * 1.1) {
                        members[mc++] = ei;
                    }
                }
            }
        }
        if (mc <= 1) {
            vec3 p = ro + rd * bestET;
            vec4 cb = texelFetch(uEllipTex, ivec2(0, bestEId), 0);
            mat3 Q = fetchEllipQ(bestEId);
            vec3 q = Q * (p - cb.xyz);
            hitKind = 3;
            bestT = bestET;
            hitN = normalize(transpose(Q) * q);
            vec4 ar = texelFetch(uEllipTex, ivec2(4, bestEId), 0);
            vec4 msek = texelFetch(uEllipTex, ivec2(5, bestEId), 0);
            vec4 gm = texelFetch(uEllipTex, ivec2(6, bestEId), 0);
            hitAlb = ar.rgb;
            hitRough = ar.a;
            hitMetal = msek.x;
            hitSss = msek.y;
            hitEmit = msek.z;
            hitCurv = gm.w * 0.42;
            hitSeam = 0.0;
            hitMat = int(gm.y + 0.5);
            hitSkipGrp = (hitMat == 3) ? bestGrp : 0;
        } else {
            float tMarch = max(bestET - maxK * 0.42, 0.05);
            float brBest = texelFetch(uEllipTex, ivec2(0, bestEId), 0).w;
            float tLimit = min(bestET + brBest * 1.2, bestT);
            for (int stp = 0; stp < sminSteps; stp++) {
                vec3 p = ro + rd * tMarch;
                float dAcc = ellipSdNormal(members[0], p).w;
                for (int mi = 1; mi < mc; mi++) {
                    int ei = members[mi];
                    float di = ellipSdNormal(ei, p).w;
                    float bk = texelFetch(uEllipTex, ivec2(5, ei), 0).w;
                    dAcc = sminHyperfocal(dAcc, di, bk).x;
                }
                if (dAcc < 0.0025) break;
                tMarch += dAcc * 0.92;
                if (tMarch > tLimit) break;
            }
            float finalT = min(tMarch, bestET);
            if (finalT < bestT) {
                bestT = finalT;
                hitKind = 3;
                vec3 p = ro + rd * finalT;
                float tau = max(maxK * 0.16, 0.025);
                float dMin = 1e9;
                vec4 dn[12];
                for (int mi = 0; mi < mc; mi++) {
                    dn[mi] = ellipSdNormal(members[mi], p);
                    dMin = min(dMin, dn[mi].w);
                }
                float wSum = 0.0;
                float maxW = 0.0;
                vec3 nAcc = vec3(0.0);
                vec3 cAcc = vec3(0.0);
                float rAcc = 0.0, mAcc = 0.0, sAcc = 0.0, eAcc = 0.0, cvAcc = 0.0;
                for (int mi = 0; mi < mc; mi++) {
                    int ei = members[mi];
                    float w = exp(-max(dn[mi].w - dMin, 0.0) / tau);
                    wSum += w;
                    maxW = max(maxW, w);
                    nAcc += dn[mi].xyz * w;
                    vec4 ar = texelFetch(uEllipTex, ivec2(4, ei), 0);
                    vec4 msek = texelFetch(uEllipTex, ivec2(5, ei), 0);
                    vec4 gm = texelFetch(uEllipTex, ivec2(6, ei), 0);
                    cAcc += ar.rgb * w;
                    rAcc += ar.a * w;
                    mAcc += msek.x * w;
                    sAcc += msek.y * w;
                    eAcc += msek.z * w;
                    cvAcc += gm.w * 0.42 * w;
                }
                float invW = 1.0 / max(wSum, 1e-6);
                hitN = normalize(nAcc);
                hitAlb = cAcc * invW;
                hitRough = rAcc * invW;
                hitMetal = mAcc * invW;
                hitSss = sAcc * invW;
                hitEmit = eAcc * invW;
                hitCurv = cvAcc * invW;
                hitMat = int(texelFetch(uEllipTex, ivec2(6, bestEId), 0).y + 0.5);
                float dom = clamp(maxW * invW, 0.0, 1.0);
                hitSeam = clamp((1.0 - dom) * 2.2, 0.0, 1.0);
                hitSkipGrp = (hitMat == 3) ? bestGrp : 0;
            }
        }
    }

    float waterT = (rd.y < -1e-4 && ro.y > 0.0) ? (-ro.y / rd.y) : 1e9;
    if (waterT > 0.25 && waterT < bestT && waterT < 4800.0) {
        bestT = waterT;
        hitKind = 1;
    }

    float distHitT = 0.0;
    vec3 distHitCol = vec3(0.0);
    bool hasDistTerr = false;
    if (hitKind == 0 || (hitKind == 1 && bestT > 255.0)) {
        if (evalDistantTerrain(ro, rd, bestT, distHitT, distHitCol)) {
            bestT = distHitT;
            hitKind = 0;
            hasDistTerr = true;
        }
    }

    vec3 viewDir = -rd;
    vec3 hdrRgb = hasDistTerr ? distHitCol : evalSky(rd);
    float depthZ = hasDistTerr ? bestT : 4800.0;

    if (hitKind == 1) {
        depthZ = bestT;
        vec3 p = ro + rd * bestT;
        float rAaAmp = 1.0 / (1.0 + bestT * 0.032 + bestT * bestT * 0.00055);
        float waveFade = smoothstep(110.0, 74.0, bestT);
        float nx = (0.024 * cos(p.x * 0.34 + uTime * 1.15) + 0.015 * sin(p.z * 0.58 - uTime * 0.92)
            + 0.010 * cos((p.x + p.z) * 0.85 + uTime * 1.65)) * rAaAmp * waveFade;
        float nz = (0.024 * sin(p.z * 0.32 + uTime * 1.02) + 0.015 * cos(p.x * 0.54 + uTime * 1.08)
            + 0.010 * sin((p.x - p.z) * 0.82 - uTime * 1.55)) * rAaAmp * waveFade;
        vec3 wn = normalize(vec3(nx, 1.0, nz));
        float f1 = clamp(1.0 - max(dot(viewDir, wn), 0.0), 0.0, 1.0);
        float fres = 0.03 + 0.62 * (f1 * f1 * f1 * f1);
        vec3 reflDir = normalize(reflect(rd, wn));

        float rHitT = 0.0;
        vec3 rHitC = vec3(0.0);
        vec3 reflCol = evalSky(reflDir);
        if (reflDir.y > -0.02 && reflDir.y < 0.34 && evalDistantTerrain(p, reflDir, 1800.0, rHitT, rHitC)) {
            vec2 rFog = hfAerialPerspective(rHitT, max(p.y + reflDir.y * rHitT, 0.0), uFogDensity, uEcc, uFocus);
            vec3 aerialCol = mix(uFogCol, uSkyZenith, 0.40);
            reflCol = mix(mix(rHitC, aerialCol, rFog.y), uFogCol, rFog.x);
        }

        float depthFac = smoothstep(28.0, 215.0, length(p.xz));
        vec3 waterBase = mix(uWaterShallow, uWaterDeep, depthFac);
        if (depthFac < 0.55 && bestT < 82.0) {
            float shoalFade = smoothstep(82.0, 56.0, bestT);
            float shoal = noise2(p.xz * 0.045 + vec2(3.1, -1.9));
            waterBase = mix(waterBase, uWaterShallow * 1.12, (0.55 - depthFac) * shoal * 0.45 * shoalFade);
        }

        if (depthFac < 0.78 && bestT < 68.0) {
            float caustFade = smoothstep(68.0, 46.0, bestT);
            float caustRaw = abs(noise2(p.xz * 0.55 + vec2(uTime * 0.65, -uTime * 0.55))
                - noise2(p.xz * 0.85 + vec2(-uTime * 0.48, uTime * 0.72)));
            float caust = pow(1.0 - min(caustRaw * 4.5, 1.0), 3.0) * (1.0 - depthFac) * rAaAmp * caustFade;
            waterBase += uSunCol * (caust * 0.14);
        }

        vec2 shAo = vec2(1.0);
        if (bestT < 58.0) {
            vec2 rawShAo = evalShadowAndAO(p, vec3(0.0, 1.0, 0.0), 0);
            float sFade = smoothstep(58.0, 38.0, bestT);
            shAo = mix(vec2(1.0), rawShAo, sFade);
        }
        float foam = smoothstep(0.88, 0.45, shAo.y) * (0.4 + 0.6 * noise2(p.xz * 1.4)) * rAaAmp;
        waterBase = mix(waterBase, vec3(0.88, 0.94, 0.96), foam * 0.45);
        if (bestT < 88.0 && depthFac < 0.42) {
            float rSh = length(p.xz);
            float sw = 0.5 + 0.5 * sin(rSh * 0.52 - uTime * 1.65);
            float sFoamFade = smoothstep(88.0, 62.0, bestT);
            float shoreFoam = smoothstep(0.42, 0.06, depthFac) * sw * sw * rAaAmp * sFoamFade * 0.24;
            waterBase = mix(waterBase, vec3(0.88, 0.94, 0.96), shoreFoam);
        }

        vec3 sunH = normalize(uSunDir + viewDir);
        float distF = smoothstep(20.0, 260.0, bestT);
        float alpha = mix(0.042, 0.22, distF);
        float a2 = alpha * alpha;
        float ndh = max(dot(wn, sunH), 0.0);
        float denom = ndh * ndh * (a2 - 1.0) + 1.0;
        float specGlint = min((a2 / (3.14159265 * denom * denom)) * 0.045 * (1.0 - 0.55 * distF), 3.5) * shAo.x;
        vec3 glowRefl = vec3(0.0);
        if (bestT < 240.0) {
            for (int li = 0; li < uLanternCount; li++) {
                vec4 lp = uLanternPosRad[li];
                vec4 lc = uLanternColInt[li];
                vec2 dv = p.xz - lp.xz;
                float d2 = dot(dv, dv);
                float rMax = lp.w * 1.45;
                if (d2 < rMax * rMax) {
                    float g = pow(1.0 - sqrt(d2) / rMax, 2.0) * lc.w * 0.30;
                    glowRefl += lc.rgb * g;
                }
            }
        }
        reflCol += glowRefl;
        hdrRgb = mix(waterBase, reflCol, fres * 0.76) * ((0.72 + 0.28 * shAo.x) * shAo.y) + uSunCol * specGlint;
    } else if (hitKind == 2) {
        depthZ = bestT;
        vec3 p = ro + rd * bestT;
        float across = trackMeta.x;
        float sAlong = trackMeta.y;
        float distC = abs(across - 0.5) * 2.0;
        float focR = max(abs(uFocus), 0.25);
        float aggAtt = clamp(1.0 / (1.0 + asinh(bestT * 0.032 * focR) * uInvAsinhFocus * 2.2), 0.0, 1.0);
        float dlR = (across - 0.28) / 0.13;
        float drR = (across - 0.72) / 0.13;
        float tirePolish = clamp(clamp(exp(-dlR * dlR) + exp(-drR * drR), 0.0, 1.0) * (0.85 + 0.08 * clamp(uEcc, 0.0, 2.5)), 0.0, 1.0);
        float kM = clamp((distC - 0.82) / 0.14, 0.0, 1.0);
        float curbH = kM * sin(sAlong * 1850.0) * aggAtt;

        float aggC = noise2(p.xz * 1.6);
        float agg = (bestT < 58.0) ? (aggC * 0.62 + noise2(p.xz * 9.5) * 0.38) : aggC;
        float aaHi = 1.0 / (1.0 + bestT * 0.045);

        vec3 roadAlb;
        float roadRough;
        float roadMetal;
        vec3 roadN = hitN;
        float roadEmit = 0.0;
        if (trackCurb) {
            float ju = fract(sAlong * 340.0);
            float seam = smoothstep(0.06, 0.0, min(ju, 1.0 - ju)) * aaHi;
            float gv = 0.88 + 0.20 * aggC;
            roadAlb = mix(vec3(0.46, 0.44, 0.40) * gv, vec3(0.28, 0.27, 0.25), seam * 0.55);
            roadRough = 0.58;
            roadMetal = 0.04;
        } else {
            float gShade = 1.0 - 0.14 * tirePolish;
            float baseG = (0.21 + 0.09 * agg) * gShade;
            roadAlb = vec3(baseG * 0.96, baseG * 0.99, baseG * 1.06);
            roadRough = mix(0.56, 0.22, tirePolish);
            roadMetal = 0.03 + 0.05 * tirePolish;
            if (aggAtt > 0.08) {
                float bump = (agg - 0.5) * 0.09 * aggAtt;
                roadN = normalize(vec3(roadN.x + bump, roadN.y, roadN.z - bump * 0.7));
            }
            float jf = fract(sAlong * 96.0);
            float expJ = smoothstep(0.022, 0.005, min(jf, 1.0 - jf)) * aaHi;
            if (expJ > 0.01) {
                roadAlb = mix(roadAlb, vec3(0.15, 0.16, 0.18), expJ * 0.85);
                roadRough = mix(roadRough, 0.26, expJ * 0.5);
                roadMetal = max(roadMetal, 0.32 * expJ);
            }
            if (distC > 0.83) {
                float kb = smoothstep(0.83, 0.86, distC);
                float sf = abs(fract(sAlong * 260.0) - 0.5) * 2.0;
                vec3 redK = mix(vec3(0.55, 0.52, 0.46), mix(vec3(0.74, 0.23, 0.17), vec3(0.86, 0.83, 0.76), smoothstep(0.42, 0.58, sf)), aaHi);
                roadAlb = mix(roadAlb, redK, kb);
                roadRough = mix(roadRough, 0.52, kb);
                roadN = normalize(vec3(roadN.x + curbH * 0.16, roadN.y, roadN.z - curbH * 0.10));
            }
            float shL = smoothstep(0.028, 0.008, abs(distC - 0.795)) * aaHi;
            if (shL > 0.01) {
                roadAlb = mix(roadAlb, vec3(0.86, 0.84, 0.78), shL * 0.88);
                roadRough = mix(roadRough, 0.36, shL * 0.35);
            }
            float dashU = fract(sAlong * 175.0);
            float dashM = smoothstep(0.024, 0.007, distC) * smoothstep(0.58, 0.50, dashU) * aaHi;
            if (dashM > 0.01) {
                roadAlb = mix(roadAlb, vec3(0.88, 0.84, 0.70), dashM * 0.90);
                roadRough = mix(roadRough, 0.34, dashM * 0.3);
            }
            float catM = smoothstep(0.018, 0.004, distC) * smoothstep(0.08, 0.02, abs(dashU - 0.04)) * aaHi;
            if (catM > 0.04) {
                float pulse = (0.75 + 0.35 * max(cos((sAlong - uTrackSKart) * 138.23007), 0.0)) * (1.0 + uHarmonyPulse * 0.9);
                vec3 gCol = (uMoodId > 2.5) ? vec3(0.36, 1.08, 1.18) : vec3(1.18, 0.92, 0.42);
                roadAlb = mix(roadAlb, gCol, catM);
                roadEmit = catM * pulse * 0.92;
            }
        }
        vec3 col = evalHyperfocalPBR(p, roadN, viewDir, roadAlb, roadRough, roadMetal, 0.0, 0.0, 0.15, 0.0, 255, bestT, 0);
        if (!trackCurb) {
            float ndv = max(dot(roadN, viewDir), 0.001);
            float f1w = clamp(1.0 - ndv, 0.0, 1.0);
            float focW = max(abs(uFocus), 0.25);
            float wetF = clamp((0.04 + 0.44 * f1w * f1w * f1w * f1w) * (0.32 + 0.68 * tirePolish)
                * (0.88 + 0.08 * clamp(uEcc, 0.0, 2.5)) * (1.0 + 0.05 * asinh(focW)), 0.0, 0.54);
            vec3 reflDirR = reflect(-viewDir, roadN);
            float rWarpR = clamp(0.5 + 0.5 * (asinh(reflDirR.y * focW) * uInvAsinhFocus), 0.0, 1.0);
            vec3 envReflR = mix(uSkyHorizon, uSkyZenith, rWarpR);
            float rAaR = pbrCurvatureRoughnessAA(roadRough, 0.15);
            vec3 f0R = mix(vec3(0.04), roadAlb, roadMetal);
            vec3 kullaR = 1.0 + f0R * (rAaR * 0.45);
            vec2 shAoR = (bestT < 36.0) ? evalShadowAndAO(p, roadN, 0) : vec2(1.0);
            col += envReflR * (wetF * (0.28 + 0.16 * shAoR.x) * (1.0 - rAaR * 0.55) * shAoR.y) * kullaR;
        }
        if (roadEmit > 0.01) {
            vec3 gCol = (uMoodId > 2.5) ? vec3(0.36, 1.08, 1.18) : vec3(1.18, 0.92, 0.42);
            col += gCol * roadEmit;
        }
        if (!trackCurb && distC < 0.70) {
            float padStr = 0.0;
            float padHalf = 0.0045;
            float pads[8] = float[8](0.06, 0.17, 0.30, 0.43, 0.56, 0.69, 0.82, 0.94);
            for (int pi = 0; pi < 8; pi++) {
                float ds = sAlong - pads[pi];
                if (ds > 0.5) ds -= 1.0; else if (ds < -0.5) ds += 1.0;
                if (abs(ds) < padHalf) {
                    float chev = (ds / padHalf) - distC * 0.65 - fract(uTime * 1.4) * 2.0;
                    float wave = sin(chev * 9.424778);
                    float bars = smoothstep(0.28, 0.72, wave);
                    float env = (1.0 - abs(ds) / padHalf) * (1.0 - distC / 0.70);
                    padStr = max(padStr, bars * env);
                }
            }
            if (padStr > 0.01) {
                vec3 padCol = mix(vec3(0.24, 1.10, 1.25), vec3(1.28, 0.98, 0.42), padStr);
                col += padCol * (padStr * 0.95);
            }
        }
        hdrRgb = col;
    } else if (hitKind == 3) {
        depthZ = bestT;
        vec3 p = ro + rd * bestT;
        hdrRgb = evalHyperfocalPBR(p, hitN, viewDir, hitAlb, hitRough, hitMetal, hitSss, hitEmit, hitCurv, hitSeam, hitMat, bestT, hitSkipGrp);
    }

    // Converging Venturi Exhaust Plumes & Embedded Multi-Particulate Beer-Lambert Compositing
    if (uPlumeCount > 0 || uMoteCount > 0) {
        vec3 vAccum = vec3(0.0);
        float vTrans = 1.0;
        float focP = max(abs(uFocus), 0.25);
        float eeP = clamp(uEcc, 0.0, 2.5);
        for (int pi = 0; pi < uPlumeCount; pi++) {
            vec4 posLen = uPlumePosLen[pi];
            vec4 dirRad = uPlumeDirRad[pi];
            vec4 colInt = uPlumeColInt[pi];
            vec4 outMach = uPlumeOutMach[pi];
            vec3 dir = dirRad.xyz;
            vec3 oc = ro - posLen.xyz;
            float dOd = dot(rd, dir);
            float ocD = dot(oc, dir);
            float den = max(1.0 - dOd * dOd, 1e-4);
            float tPerp = (dOd * ocD - dot(oc, rd)) / den;
            float lenP = max(posLen.w, 0.2);
            float radP = max(dirRad.w, 0.12);
            float padT = (radP * 1.48) / sqrt(den);
            float tAx0 = (abs(dOd) > 1e-4) ? (-ocD / dOd) : 0.0;
            float tAx1 = (abs(dOd) > 1e-4) ? ((lenP - ocD) / dOd) : lenP;
            float axLo = min(tAx0, tAx1);
            float axHi = max(tAx0, tAx1);
            float tEnter = max(max(axLo - padT, tPerp - padT * 1.25), 0.25);
            float tExit = min(min(axHi + padT, tPerp + padT * 1.25), depthZ);
            if (tExit > tEnter) {
                float span = tExit - tEnter;
                float dtS = span * 0.25;
                float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
                for (int si = 0; si < 4; si++) {
                    float ts = tEnter + (float(si) + 0.5 + jitter * 0.45) * dtS;
                    vec3 p = ro + rd * ts;
                    vec3 rel = p - posLen.xyz;
                    float ax = dot(rel, dir);
                    if (ax < -0.15 || ax > lenP + 0.15) continue;
                    vec3 rVec = rel - dir * ax;
                    float rn = length(rVec) / radP;
                    float u = clamp(ax / lenP, 0.0, 1.0);
                    float du = u - 0.16;
                    float localR = clamp(1.0 - 0.58 * exp(-du * du * 24.0) + 0.48 * (asinh(u * focP * 0.90) * uInvAsinhFocus), 0.22, 1.72);
                    float rrn = rn / localR;
                    float axEnv = smoothstep(0.0, 1.0, u * 10.0) * (1.0 - u) * exp(-u * 1.10);
                    float sigma = clamp(exp(-rrn * rrn * (2.25 + 0.25 * eeP)) * axEnv * (1.0 + 0.52 * exp(-du * du * 22.0)) * 1.62, 0.0, 2.5);
                    float mWave = max(cos((u - 0.16) * (2.6 + 2.1 * clamp(outMach.w, 0.5, 3.2)) * 6.2831853), 0.0);
                    float coreR = exp(-rrn * rrn * 5.8);
                    float machEmit = clamp((mWave * mWave * mWave) * coreR * smoothstep(0.0, 1.0, u * 10.0) * max(1.0 - u * 0.72, 0.0) * (0.50 + 0.55 * outMach.w), 0.0, 3.2);
                    float tempNorm = clamp((1.75 - 1.45 * u) * (0.45 + 0.55 * coreR) + machEmit * 0.65, 0.08, 2.35);
                    float shearEx = clamp(sigma * (0.35 + 0.65 * u) + exp(-pow(rrn - 0.55, 2.0) * 5.5) * axEnv * 0.52 + machEmit * 0.20, 0.0, 2.2);
                    float swirl = sin(ax * 5.2 - uTime * 11.0 + rVec.x * 6.0) * sin(ax * 8.4 - uTime * 14.8 - rVec.y * 6.8);
                    float sparkH = max(swirl - 0.14, 0.0) * 2.05 * shearEx;
                    float locA = 1.0 - exp(-sigma * dtS * 1.40);
                    float emitS = colInt.w * (0.44 + 0.56 * (1.0 - u));
                    vec3 bbCol = hfExhaustBlackbody(tempNorm);
                    vec3 tintCol = mix(outMach.rgb, colInt.rgb, clamp(machEmit * 0.65 + (1.0 - u) * 0.45, 0.0, 1.0));
                    vec3 cMix = mix(bbCol, tintCol, 0.34);
                    vAccum += cMix * (vTrans * emitS * (locA * 0.85 + (machEmit * 0.72 + sparkH * 1.35) * dtS));
                    vTrans *= 1.0 - clamp(locA * 0.68, 0.0, 0.68);
                    if (vTrans < 0.08) break;
                }
            }
        }
        for (int mi = 0; mi < uMoteCount; mi++) {
            vec4 pr = uMotePosRad[mi];
            vec4 ca = uMoteColAlpha[mi];
            vec3 oc = ro - pr.xyz;
            float b = dot(oc, rd);
            float rEff = max(pr.w * 2.15, 0.06);
            float disc = b * b - (dot(oc, oc) - rEff * rEff);
            if (disc > 0.0) {
                float sq = sqrt(disc);
                float t0 = max(-b - sq, 0.25);
                float t1 = min(-b + sq, depthZ);
                if (t1 > t0) {
                    float chord = clamp((t1 - t0) / (2.0 * rEff), 0.0, 1.0);
                    vec3 pm = ro + rd * (0.5 * (t0 + t1));
                    float grain = (sin(pm.x * 9.0 + pm.z * 9.0) * 0.5 + 0.5);
                    float a = clamp(ca.a * chord * chord * (0.52 + 0.58 * grain), 0.0, 0.72);
                    vec3 sparkC = mix(ca.rgb, hfExhaustBlackbody(clamp(0.75 + grain, 0.2, 2.2)), 0.55);
                    vAccum += sparkC * (vTrans * a * (0.75 + 1.15 * grain * chord));
                    vTrans *= 1.0 - a * 0.65;
                    if (vTrans < 0.08) break;
                }
            }
        }
        hdrRgb = hdrRgb * vTrans + vAccum;
    }

    float sunAlign = max(dot(rd, uSunDir), 0.0);
    float s2 = sunAlign * sunAlign;
    float s4 = s2 * s2;
    float s12 = s4 * s4 * s4;
    vec3 fogged;
    if (hitKind != 0 || hasDistTerr) {
        float fogDist = min(depthZ, 4800.0);
        float hitY = max(ro.y + rd.y * fogDist, 0.0);
        vec2 ap = hfAerialPerspective(fogDist, hitY, uFogDensity, uEcc, uFocus);
        vec3 aerialCol = mix(uFogCol, uSkyZenith, 0.40);
        float shaft = s12 * uMistShafts * (1.0 - exp(-fogDist * 0.008));
        fogged = mix(mix(hdrRgb, aerialCol, ap.y), uFogCol, ap.x) + uSunGlowCol * shaft;
    } else {
        float hzMist = smoothstep(0.075, 0.0, max(rd.y, 0.0)) * 0.44;
        float shaft = s12 * uMistShafts * 0.45;
        fogged = mix(hdrRgb, uFogCol, hzMist) + uSunGlowCol * shaft;
    }

    float zEnc = hfZEncode(max(depthZ * dot(rd, uCamFwd), 0.4), 0.05, 4800.0, uFocus);
    float zCam = max(depthZ * dot(rd, uCamFwd), 0.4);
    float signedCoc = hfZToCoc(zCam * (0.999999 + 0.000001 * zEnc), uFocalDist, uApertureFstop, uDofStrength);
    FragColor = vec4(fogged, signedCoc);
}
"#;

pub const DOF_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;

uniform sampler2D uHdrTex;
uniform vec2 uTexel;
uniform float uDofStrength;

void main() {
    vec4 c = texture(uHdrTex, vUv);
    float cocC = abs(c.a);
    if (cocC < 0.08 || uDofStrength < 0.02) {
        FragColor = vec4(c.rgb, 1.0);
        return;
    }
    vec2 vogel[12] = vec2[12](
        vec2(0.20, 0.00), vec2(-0.26, 0.24), vec2(0.03, -0.45), vec2(0.42, 0.37),
        vec2(-0.63, -0.11), vec2(0.38, -0.59), vec2(0.22, 0.72), vec2(-0.73, 0.36),
        vec2(0.75, -0.35), vec2(-0.41, -0.78), vec2(-0.14, 0.92), vec2(0.91, 0.24)
    );
    float rad = cocC * 4.2;
    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ang = ign * 6.2831853;
    mat2 rot = mat2(cos(ang), -sin(ang), sin(ang), cos(ang));
    bool cBg = c.a >= 0.0;
    vec3 acc = c.rgb;
    float wTot = 1.0;
    for (int i = 0; i < 12; i++) {
        vec2 uv = clamp(vUv + (rot * vogel[i]) * rad * uTexel, vec2(0.0), vec2(1.0));
        vec4 sc = texture(uHdrTex, uv);
        float tw = cBg
            ? ((sc.a < 0.0) ? min(-sc.a, 1.0) * 1.25 : ((sc.a >= c.a - 0.05) ? (0.25 + 0.75 * min(sc.a, 1.0)) : 0.0))
            : (0.20 + 0.80 * clamp(-sc.a, 0.0, 1.0));
        acc += sc.rgb * tw;
        wTot += tw;
    }
    FragColor = vec4(acc / wTot, 1.0);
}
"#;

pub const BRIGHT_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uHdrTex;
void main() {
    vec3 c = texture(uHdrTex, vUv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float ex = max(lum - 0.88, 0.0);
    float w = max((ex * ex) / max(ex + 0.32, 1e-4), 0.0) / max(lum, 1e-4);
    FragColor = vec4(c * w, 1.0);
}
"#;

pub const BLUR_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uSrc;
uniform vec2 uTexel;
void main() {
    float wt[5] = float[5](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 acc = texture(uSrc, vUv).rgb * wt[0];
    for (int k = 1; k < 5; k++) {
        vec2 off = uTexel * float(k);
        acc += (texture(uSrc, vUv + off).rgb + texture(uSrc, vUv - off).rgb) * wt[k];
    }
    FragColor = vec4(acc, 1.0);
}
"#;

pub const COMP_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uHdrTex;
uniform sampler2D uBloomTex;
uniform float uBloomStrength;
uniform float uExposure;

vec3 agxAsinh(vec3 x) {
    vec3 v = max(x, vec3(0.0));
    const mat3 inset = mat3(
        0.842479, 0.042328, 0.042375,
        0.078433, 0.878468, 0.078433,
        0.079223, 0.079166, 0.879143
    );
    const mat3 outset = mat3(
        1.196879, -0.052897, -0.052972,
       -0.098021,  1.151903, -0.098043,
       -0.099030, -0.098961,  1.151074
    );
    vec3 iv = inset * v;
    float invN = 1.0 / asinh(4.0);
    vec3 mapped = log(iv + sqrt(iv * iv + 1.0)) * invN;
    return clamp(outset * mapped, 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    vec3 x = clamp(c, 0.0, 1.0);
    vec3 lo = x * 12.92;
    vec3 hi = 1.055 * pow(max(x, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(hi, lo, vec3(lessThanEqual(x, vec3(0.0031308))));
}

void main() {
    vec2 d = vUv - vec2(0.5);
    float vig = clamp(1.0 - dot(d, d) * 0.34, 0.74, 1.0);
    vec3 hdr = texture(uHdrTex, vUv).rgb + texture(uBloomTex, vUv).rgb * uBloomStrength;
    vec3 col = linearToSrgb(agxAsinh(hdr * uExposure * vig));
    float ign0 = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ign1 = fract(52.9829189 * fract(dot(gl_FragCoord.xy + vec2(5.0, 3.0), vec2(0.06711056, 0.00583715))));
    float dither = (ign0 + ign1 - 1.0) / 255.0;
    FragColor = vec4(clamp(col + vec3(dither), 0.0, 1.0), 1.0);
}
"#;

pub const HUD_VS: &str = r#"#version 330 core
layout(location = 0) in vec2 inPos;
out vec2 vUv;
void main() {
    vUv = vec2(inPos.x * 0.5 + 0.5, 0.5 - inPos.y * 0.5);
    gl_Position = vec4(inPos, 0.0, 1.0);
}
"#;

pub const HUD_FS: &str = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
uniform sampler2D uHudTex;
void main() {
    FragColor = texture(uHudTex, vUv);
}
"#;
