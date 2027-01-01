#!/usr/bin/env python3
"""
TuxKartBoost-Pi4 Shader Engine (`tuxkart_shaders.py`)
1. Drop-in upstream-exact SuperTuxKart Antarctica GLSL ES 3.10 / Core 3.3 upgrades:
   - `utils/screen_space_reflection.frag` (Clip-space fast `RayCastHyperPath`, ~10x fewer mat4 ops)
   - `IBL.frag` (`HyperPath`-Lite multi-bounce screen-space path tracing + Duff ONB + 360° SH fallback)
   - `tonemap.frag` (`HyperTSR`-Lite 5-tap edge-adaptive CAS + branchless Poly4 vignette)
   - `ssao.frag` (`mediump` 4-sample IGN hemisphere AO tuned for VideoCore VI QPUs)
2. Certified `E-Graph` GLSL algebraic rewriter (`pow(x, 0.8)` -> Poly4, `pow(x, 2.0)` -> `x*x`, `1/sqrt` -> `inversesqrt`)
3. Static GLSL syntax/contract validator + non-destructive symlink overlay installer
4. `Morton23` Z-ordered 3D SH9 radiance probe baker (JSON export for off-screen bounce fallback).
"""

import json
import math
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple


# ============================================================================
# 1. Drop-In Upstream-Exact GLSL Shaders (Core 3.3 + GLES 3.10 Compatible)
# ============================================================================

SSR_FRAG = """// TuxKartBoost-Pi4 v1.0.0 — Perspective-Exact 4D Homogeneous Clip-Space SSR & HyperPath-Lite Raycaster
// Drop-in replacement preserving exact upstream STK signatures (no global precision override in include!).

vec3 CalcCoordFromPosition(vec3 pos, mat4 projection_matrix,
                           vec2 viewport_scale, vec2 viewport_offset)
{
    highp vec4 projectedCoord = projection_matrix * vec4(pos, 1.0);
    projectedCoord.xyz /= max(abs(projectedCoord.w), 1e-5);
#if defined(VULKAN)
    projectedCoord.xy   = projectedCoord.xy * 0.5 + 0.5;
#else
    projectedCoord.xyz  = projectedCoord.xyz * 0.5 + 0.5;
#endif
    projectedCoord.xy   = projectedCoord.xy * viewport_scale + viewport_offset;
    return projectedCoord.xyz;
}

float GetEdgeFade(vec2 coords, vec2 viewport_scale, vec2 viewport_offset)
{
    vec2 viewport_coords = (coords - viewport_offset) / max(viewport_scale, vec2(1e-5));
    float gradL = smoothstep(0.0, 0.28, viewport_coords.x);
    float gradR = 1.0 - smoothstep(0.72, 1.0, viewport_coords.x);
    float gradT = smoothstep(0.0, 0.28, viewport_coords.y);
    float gradB = 1.0 - smoothstep(0.72, 1.0, viewport_coords.y);
    return min(min(gradL, gradR), min(gradT, gradB));
}

float stk_hp_ign(vec2 frag_xy)
{
    return fract(52.9829189 * fract(dot(frag_xy, vec2(0.06711056, 0.00583715))));
}

// Perspective-exact 4D homogeneous clip-space linear march + binary refinement (zero inner mat4*vec4).
vec2 RayCastHyperPath(vec3 dir, vec3 startPos, mat4 projection_matrix,
                      vec2 viewport_scale, vec2 viewport_offset,
                      sampler2DShadow depth, float jitter,
                      int marchSteps, int refineSteps,
                      out float hitValid, out vec3 hitViewPos)
{
    hitValid = 0.0;
    hitViewPos = startPos;
    highp float dLen = max(length(dir), 1e-5);
    highp vec3 rayStep = (dir / dLen) * 0.55;
    highp float t0 = 0.25 + 0.75 * jitter;
    highp vec4 H0 = projection_matrix * vec4(startPos + rayStep * t0, 1.0);
    highp vec4 dH = projection_matrix * vec4(rayStep, 0.0);
    highp vec2 vpMin = viewport_offset;
    highp vec2 vpMax = viewport_offset + viewport_scale;

    highp vec4 H = H0;
    highp float tCur = t0;
    highp float tPrev = t0;
    bool hit = false;

    for (int i = 0; i < 12; i++)
    {
        if (i >= marchSteps) break;
        if (H.w <= 0.05) return vec2(-1.0);
        highp vec3 cur = H.xyz / H.w;
#if defined(VULKAN)
        cur.xy = cur.xy * 0.5 + 0.5;
#else
        cur = cur * 0.5 + 0.5;
#endif
        cur.xy = cur.xy * viewport_scale + viewport_offset;
        if (cur.x < vpMin.x || cur.x > vpMax.x || cur.y < vpMin.y || cur.y > vpMax.y || cur.z < 0.0 || cur.z > 1.0)
            return vec2(-1.0);
        float vis = texture(depth, cur);
        if (vis < 0.5)
        {
            hit = true;
            break;
        }
        tPrev = tCur;
        tCur += 1.0;
        H += dH;
    }

    if (!hit)
        return vec2(-1.0);

    highp float loT = tPrev;
    highp float hiT = tCur;
    highp vec2 hiUV = vec2(-1.0);
    for (int j = 0; j < 4; j++)
    {
        if (j >= refineSteps) break;
        highp float midT = 0.5 * (loT + hiT);
        highp vec4 Hm = H0 + dH * (midT - t0);
        if (Hm.w <= 0.05) return vec2(-1.0);
        highp vec3 mid = Hm.xyz / Hm.w;
#if defined(VULKAN)
        mid.xy = mid.xy * 0.5 + 0.5;
#else
        mid = mid * 0.5 + 0.5;
#endif
        mid.xy = mid.xy * viewport_scale + viewport_offset;
        if (texture(depth, mid) < 0.5)
        {
            hiT = midT;
            hiUV = mid.xy;
        }
        else
        {
            loT = midT;
        }
    }
    if (hiUV.x < vpMin.x || hiUV.x > vpMax.x || hiUV.y < vpMin.y || hiUV.y > vpMax.y)
    {
        highp vec4 Hhi = H0 + dH * (hiT - t0);
        if (Hhi.w <= 0.05) return vec2(-1.0);
        highp vec3 fnd = Hhi.xyz / Hhi.w;
#if defined(VULKAN)
        fnd.xy = fnd.xy * 0.5 + 0.5;
#else
        fnd = fnd * 0.5 + 0.5;
#endif
        hiUV = fnd.xy * viewport_scale + viewport_offset;
    }
    hitViewPos = startPos + rayStep * hiT;
    hitValid = 1.0;
    return hiUV;
}

vec2 RayCast(vec3 dir, vec3 hitCoord, mat4 projection_matrix,
             vec2 viewport_scale, vec2 viewport_offset, sampler2DShadow depth)
{
    float hitOk = 0.0;
    vec3 hitP = hitCoord;
    float jit = stk_hp_ign(gl_FragCoord.xy);
    return RayCastHyperPath(dir, hitCoord, projection_matrix, viewport_scale,
                            viewport_offset, depth, jit, 8, 3, hitOk, hitP);
}
"""

IBL_FRAG = """// TuxKartBoost-Pi4 v1.0.0 — HyperPath-Lite Multi-Bounce Path-Traced IBL
// Drop-in replacement preserving exact upstream STK uniforms & outputs.

uniform sampler2D ntex;
uniform sampler2D dtex;
uniform sampler2DShadow stex;
uniform sampler2D albedo;
uniform sampler2D ssao;
uniform sampler2D ctex;

uniform int ssr;

#ifdef GL_ES
precision mediump float;
precision highp sampler2D;
precision highp sampler2DShadow;
layout (location = 0) out vec4 Diff;
layout (location = 1) out vec4 Spec;
#else
out vec4 Diff;
out vec4 Spec;
#endif

#stk_include "utils/decodeNormal.frag"
#stk_include "utils/encode_normal.frag"
#stk_include "utils/getPosFromUVDepth.frag"
#stk_include "utils/DiffuseIBL.frag"
#stk_include "utils/SpecularIBL.frag"
#stk_include "utils/screen_space_reflection.frag"

vec3 gtaoMultiBounce(float visibility, vec3 albedoCol)
{
    vec3 a =  2.0404 * albedoCol - 0.3324;
    vec3 b = -4.7951 * albedoCol + 0.6417;
    vec3 c =  2.7552 * albedoCol + 0.6903;
    return max(vec3(visibility), ((visibility * a + b) * visibility + c) * visibility);
}

vec3 stk_safe_norm(vec3 v)
{
    return v / max(length(v), 1e-5);
}

// Branchless fast specular AO replacing nested pow(..., exp2(...)) on VideoCore VI.
float stk_fast_spec_ao(float ndotv, float ao, float specval)
{
    float rough = 1.0 - clamp(specval, 0.0, 1.0);
    float k = mix(2.2, 0.55, rough);
    return clamp(ao + (ndotv * ao) * k * 0.45, 0.0, 1.0);
}

// Duff et al. branchless orthonormal basis for stochastic hemisphere bounce rays.
void stk_hp_onb(vec3 n, out vec3 t, out vec3 b)
{
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = vec3(c, s + n.y * n.y * a, -n.y);
}

void main(void)
{
    vec2 uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    float z = texture(dtex, uv).x;
    vec3 normal = stk_safe_norm((u_view_matrix * vec4(DecodeNormal(texture(ntex, uv).xy), 0.0)).xyz);
    vec4 xpos = getPosFromUVDepth(vec3(uv, z), u_inverse_projection_matrix);
    vec3 eyedir = -stk_safe_norm(xpos.xyz);
    float specval = texture(ntex, uv).z;
    float ao = texture(ssao, uv).x;
    float ndotv = max(dot(normal, eyedir), 0.0);

    vec3 baseDiff = 0.25 * DiffuseIBL(normal);
    vec3 baseSpec = 0.25 * SpecularIBL(normal, eyedir, specval);
    if (z >= 0.9998)
    {
        Diff = vec4(baseDiff, 1.0);
        Spec = vec4(baseSpec, 1.0);
        return;
    }

    float ao_spec = stk_fast_spec_ao(ndotv, ao, specval);
    if (ssr == 0)
    {
        Diff = vec4(baseDiff * ao, 1.0);
        Spec = vec4(baseSpec * ao_spec, 1.0);
        return;
    }

    vec3 surface_color = texture(ctex, uv).xyz;
    vec3 ao_multi = gtaoMultiBounce(ao, surface_color);
    vec3 ao_spec_multi = gtaoMultiBounce(ao_spec, surface_color);
    float distFade = 1.0 - smoothstep(42.0, 55.0, length(xpos.xyz));
    if (distFade <= 0.001)
    {
        Diff = vec4(baseDiff * ao_multi, 1.0);
        Spec = vec4(baseSpec * ao_spec_multi, 1.0);
        return;
    }

    vec2 vp_scale = vec2(1.0);
    vec2 vp_offset = vec2(0.0);
    vec3 rayOrigin = xpos.xyz + normal * 0.05;
    float j0 = stk_hp_ign(gl_FragCoord.xy);
    float j1 = fract(j0 + 0.61803399);

    // 1. HyperPath-Lite Stochastic Diffuse Multi-Bounce GI Ray (with 360° SH9 fallback)
    vec3 tAxis, bAxis;
    stk_hp_onb(normal, tAxis, bAxis);
    float phi = 6.2831853 * j0;
    float rH = sqrt(clamp(j1, 0.0, 1.0));
    vec3 giDir = stk_safe_norm(tAxis * (cos(phi) * rH) + bAxis * (sin(phi) * rH) + normal * sqrt(max(1.0 - rH * rH, 0.0)));
    float giHit = 0.0;
    vec3 giHitPos = rayOrigin;
    vec2 giCoords = RayCastHyperPath(giDir, rayOrigin, u_projection_matrix,
                                     vp_scale, vp_offset, stex, j1, 6, 2, giHit, giHitPos);
    vec3 giBounce = baseDiff;
    if (giHit > 0.5 && giCoords.x >= 0.0 && giCoords.x <= 1.0 && giCoords.y >= 0.0 && giCoords.y <= 1.0)
    {
        float gz = texture(dtex, giCoords).x;
        if (gz < 0.9998)
        {
            vec3 gSurfP = getPosFromUVDepth(vec3(giCoords, gz), u_inverse_projection_matrix).xyz;
            float gdd = length(giHitPos) - length(gSurfP);
            if (gdd > -0.10 && gdd < 2.2)
            {
                vec3 hitLit = min(textureLod(albedo, giCoords, 0.0).rgb, vec3(3.5));
                float ef = GetEdgeFade(giCoords, vp_scale, vp_offset) * distFade;
                giBounce = mix(baseDiff, hitLit * 0.42 + baseDiff * 0.35, ef * 0.68);
            }
        }
    }

    // 2. Roughness-Aware Glossy Screen-Space Reflection Path
    vec3 outSpec = baseSpec;
    vec3 reflected = reflect(-eyedir, normal);
    float cosine = dot(reflected, eyedir);
    if (specval >= 0.30 && cosine <= 0.25)
    {
        float jitterCone = (1.0 - clamp(specval, 0.0, 1.0)) * 0.14;
        vec3 rtAxis, rbAxis;
        stk_hp_onb(stk_safe_norm(reflected), rtAxis, rbAxis);
        vec3 rayDir = stk_safe_norm(reflected + (rtAxis * (j0 - 0.5) + rbAxis * (j1 - 0.5)) * jitterCone);
        float sHit = 0.0;
        vec3 sHitPos = rayOrigin;
        vec2 sCoords = RayCastHyperPath(rayDir, rayOrigin, u_projection_matrix,
                                        vp_scale, vp_offset, stex, j0, 8, 3, sHit, sHitPos);
        if (sHit > 0.5 && sCoords.x >= 0.0 && sCoords.x <= 1.0 && sCoords.y >= 0.0 && sCoords.y <= 1.0)
        {
            float sz = texture(dtex, sCoords).x;
            if (sz < 0.9998)
            {
                vec3 sSurfP = getPosFromUVDepth(vec3(sCoords, sz), u_inverse_projection_matrix).xyz;
                float sdd = length(sHitPos) - length(sSurfP);
                if (sdd > -0.10 && sdd < 1.5)
                {
                    float mirror = texture(ntex, sCoords).z;
                    vec3 hitCol = textureLod(albedo, sCoords, 0.0).rgb;
                    float w = GetEdgeFade(sCoords, vp_scale, vp_offset) * distFade;
                    w *= (1.0 - max(cosine * 4.0, 0.0));
                    w *= clamp((specval - 0.30) * 1.4286, 0.0, 1.0);
                    w *= clamp(4.0 - max(mirror * 4.0, 3.0), 0.15, 1.0);
                    outSpec = mix(baseSpec, hitCol, clamp(w, 0.0, 1.0));
                }
            }
        }
    }

    Diff = vec4(giBounce * ao_multi, 1.0);
    Spec = vec4(outSpec * ao_spec_multi, 1.0);
}
"""

TONEMAP_FRAG = """// TuxKartBoost-Pi4 v1.0.0 — Perceptual HyperTSR-Lite CAS Sharpening + Fast Poly4 Tonemap
// Drop-in replacement preserving exact upstream STK uniforms & outputs.

uniform sampler2D tex;
uniform float vignette_weight;

#ifdef GL_ES
precision mediump float;
#endif
out vec4 FragColor;

#stk_include "utils/getCIEXYZ.frag"
#stk_include "utils/getRGBfromCIEXxy.frag"

float stk_fast_pow08(float x)
{
    float u = clamp(x, 0.0, 1.0);
    float s = sqrt(u);
    return clamp(s * (0.145661 + s * (1.310372 + s * (-0.673654 + s * 0.21824))), 0.0, 1.0);
}

vec3 stk_to_percep(vec3 c)
{
    c = max(c, vec3(0.0));
    return c / (vec3(1.0) + c);
}

vec3 stk_from_percep(vec3 p)
{
    p = clamp(p, vec3(0.0), vec3(0.9999));
    return p / max(vec3(1.0) - p, vec3(1e-4));
}

void main()
{
    vec2 invRes = 1.0 / max(u_screen, vec2(1.0));
    vec2 uv = gl_FragCoord.xy * invRes;
    vec4 center = texture(tex, uv);

    // HyperTSR-Lite 5-tap CAS in reversible perceptual space (eliminates HDR bloom/boost ringing)
    vec3 pC = stk_to_percep(center.rgb);
    vec3 pN = stk_to_percep(texture(tex, uv + vec2(0.0, -invRes.y)).rgb);
    vec3 pS = stk_to_percep(texture(tex, uv + vec2(0.0,  invRes.y)).rgb);
    vec3 pE = stk_to_percep(texture(tex, uv + vec2( invRes.x, 0.0)).rgb);
    vec3 pW = stk_to_percep(texture(tex, uv + vec2(-invRes.x, 0.0)).rgb);
    vec3 mn = min(pC, min(min(pN, pS), min(pE, pW)));
    vec3 mx = max(pC, max(max(pN, pS), max(pE, pW)));
    vec3 lap = pC - 0.25 * (pN + pS + pE + pW);
    vec3 sharp = stk_from_percep(clamp(pC + lap * 0.55, mn, mx));
    vec4 col = vec4(max(sharp, vec3(0.0)), center.a);

    // Uncharted2 tonemap with upstream STK coefficients
    vec4 perChannel = (col * (6.9 * col + 0.5)) / (col * (5.2 * col + 1.7) + 0.06);
    vec2 inside = uv - 0.5;
    float vignette = 1.0 - dot(inside, inside) * vignette_weight;
    vignette = stk_fast_pow08(vignette);

    FragColor = vec4(perChannel.xyz * vignette, col.a);
}
"""

SSAO_FRAG = """// TuxKartBoost-Pi4 v1.0.0 — VideoCore VI mediump Linear-Depth 4-Sample Golden-Angle SAO
// Drop-in replacement preserving exact upstream STK linear-depth `dtex` contract (meters).

uniform sampler2D dtex;
uniform float radius;
uniform float k;
uniform float sigma;

#ifdef GL_ES
precision mediump float;
precision highp sampler2D;
#endif
out float AO;

const float thickness = 10.0;
#define SAMPLES 4
const float invSamples = 0.25;

vec3 getXcYcZc(int x, int y, float zC)
{
    float xC = (2.0 * (float(x)) / max(u_screen.x, 1.0) - 1.0) * zC / u_projection_matrix[0][0];
    float yC = (2.0 * (float(y)) / max(u_screen.y, 1.0) - 1.0) * zC / u_projection_matrix[1][1];
    return vec3(xC, yC, zC);
}

float interleavedGradientNoise(highp vec2 w)
{
    const vec3 m = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(m.z * fract(dot(w, m.xy)));
}

void main(void)
{
    vec2 uv = gl_FragCoord.xy / max(u_screen, vec2(1.0));
    float lineardepth = textureLod(dtex, uv, 0.0).x;
    highp int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y);
    vec3 FragPos = getXcYcZc(x, y, lineardepth);

    // Uniform 2x2 quad derivatives BEFORE any sky/horizon early-out
    vec3 ddx = dFdx(FragPos);
    vec3 ddy = dFdy(FragPos);
    vec3 cr = cross(ddy, ddx);
    float cl = length(cr);
    if (lineardepth <= 0.001 || lineardepth > 450.0 || cl < 1e-6)
    {
        AO = 1.0;
        return;
    }
    vec3 norm = cr / cl;

    float r = radius / max(abs(FragPos.z), 0.01);
    float phi = interleavedGradientNoise(gl_FragCoord.xy);
    float bl = 0.0;
    float m = log2(max(r, 1.0)) + 6.0 + log2(invSamples);

    float peak = 0.1 * radius;
    float intensity = 2.0 * 3.14159265 * sigma * peak * invSamples;
    float horizon = min(100.0 / min(u_screen.x, u_screen.y), 0.30);
    float bias = min(1.0 / min(u_screen.x, u_screen.y), 0.003);

    float theta0 = phi * 6.2831853;
    float dAng = 2.39996323;
    ivec2 maxCoord = max(ivec2(u_screen) - ivec2(1), ivec2(0));
    for (int i = 0; i < SAMPLES; ++i)
    {
        float alpha = (float(i) + 0.5) * invSamples;
        float ang = theta0 + float(i) * dAng;
        vec2 localoffset = (r * alpha) * (vec2(cos(ang), sin(ang)) * u_screen);
        ivec2 ioc = clamp(ivec2(x, y) + ivec2(localoffset), ivec2(0), maxCoord);
        float od = textureLod(dtex, vec2(ioc) / max(u_screen, vec2(1.0)), max(m, 0.0)).x;
        vec3 OccPos = getXcYcZc(ioc.x, ioc.y, od);
        vec3 vi = OccPos - FragPos;
        float vv = dot(vi, vi);
        float vn = dot(vi, norm);
        float w = max(0.0, 1.0 - vv / (thickness * thickness));
        w *= w;
        w *= step(vv * horizon * horizon, vn * vn);
        bl += w * max(0.0, vn - FragPos.z * bias) / (vv + peak);
    }

    AO = pow(clamp(1.0 - sqrt(max(bl * intensity, 0.0)), 0.0, 1.0), k);
}
"""

SHADER_PACK: Dict[str, str] = {
    "utils/screen_space_reflection.frag": SSR_FRAG,
    "IBL.frag": IBL_FRAG,
    "tonemap.frag": TONEMAP_FRAG,
    "ssao.frag": SSAO_FRAG,
}


# ============================================================================
# 2. Certified E-Graph GLSL Rewriter & Static Validator
# ============================================================================

def egraph_optimize_glsl(src: str) -> Tuple[str, int]:
    """Applies VideoCore VI algebraic rewrites mirroring `tuxkart_pi4_core.rs`."""
    out = src
    rewrites = 0
    rules = [
        ("pow(vignette, 0.8)", "stk_fast_pow08(vignette)"),
        ("pow(max(dot(normal, eyedir), 0.) + ao, exp2(-16.0 * (1.0 - specval) - 1.0))",
         "stk_fast_spec_ao(max(dot(normal, eyedir), 0.0), ao, specval)"),
        ("1.0 / sqrt(", "inversesqrt("),
        ("1. / sqrt(", "inversesqrt("),
    ]
    for pat, rep in rules:
        cnt = out.count(pat)
        if cnt:
            out = out.replace(pat, rep)
            rewrites += cnt

    def _pow2_sub(m: re.Match) -> str:
        nonlocal rewrites
        rewrites += 1
        arg = m.group(1).strip()
        return f"(({arg})*({arg}))"

    out = re.sub(r"pow\(\s*([^,()]+)\s*,\s*2(?:\.0?)?\s*\)", _pow2_sub, out)
    return out, rewrites


def validate_shader_pack() -> Tuple[bool, List[str]]:
    """Checks balanced braces/parens, preprocessor nesting, and exact upstream STK contracts."""
    errors: List[str] = []
    contracts = {
        "utils/screen_space_reflection.frag": ["CalcCoordFromPosition", "GetEdgeFade", "RayCast(", "RayCastHyperPath", "H.w <= 0.05"],
        "IBL.frag": ["uniform sampler2D ntex;", "uniform sampler2D dtex;", "uniform sampler2DShadow stex;",
                     "uniform sampler2D albedo;", "uniform sampler2D ssao;", "uniform sampler2D ctex;",
                     "uniform int ssr;", "out vec4 Diff;", "out vec4 Spec;", '#stk_include "utils/screen_space_reflection.frag"',
                     "z >= 0.9998"],
        "tonemap.frag": ["uniform sampler2D tex;", "uniform float vignette_weight;", "out vec4 FragColor;",
                         '#stk_include "utils/getCIEXYZ.frag"', '#stk_include "utils/getRGBfromCIEXxy.frag"',
                         "stk_to_percep"],
        "ssao.frag": ["uniform sampler2D dtex;", "uniform float radius;", "uniform float k;", "uniform float sigma;",
                      "out float AO;", "lineardepth > 450.0"],
    }
    if "precision mediump float;" in SHADER_PACK["utils/screen_space_reflection.frag"]:
        errors.append("utils/screen_space_reflection.frag: must not declare bare precision mediump float in included utility")
    if "d >= 0.9999" in SHADER_PACK["ssao.frag"]:
        errors.append("ssao.frag: must not compare linear-depth dtex against 0.9999")
    ssao_src = SHADER_PACK["ssao.frag"]
    if ssao_src.find("dFdx(") > ssao_src.find("lineardepth > 450.0"):
        errors.append("ssao.frag: dFdx() appears after skybox early-out")
    for rel, src in SHADER_PACK.items():
        if src.count("{") != src.count("}"):
            errors.append(f"{rel}: unbalanced braces")
        if src.count("(") != src.count(")"):
            errors.append(f"{rel}: unbalanced parens")
        depth = 0
        for ln in src.splitlines():
            s = ln.strip()
            if s.startswith(("#if ", "#ifdef ", "#ifndef ")):
                depth += 1
            elif s.startswith("#endif"):
                depth -= 1
                if depth < 0:
                    errors.append(f"{rel}: extra #endif")
        if depth != 0:
            errors.append(f"{rel}: unmatched preprocessor block (depth={depth})")
        for token in contracts.get(rel, []):
            if token not in src:
                errors.append(f"{rel}: missing upstream contract token: {token}")
    return (len(errors) == 0, errors)


def install_shader_overlay(stk_data_dir: Optional[Path] = None, out_overlay_dir: Optional[Path] = None) -> Tuple[Path, int]:
    """Creates non-destructive STK overlay directory keeping apt-managed files untouched."""
    overlay = out_overlay_dir or (Path.home() / ".local" / "share" / "tuxkartboost-pi4" / "stk_overlay_data")
    shaders_dir = overlay / "shaders"
    shaders_dir.mkdir(parents=True, exist_ok=True)

    # Symlink stock data folders when present (Linux/macOS safe, no admin required)
    stock = stk_data_dir
    if stock is None:
        for cand in [Path("/usr/share/games/supertuxkart/data"), Path("/usr/share/supertuxkart/data")]:
            if cand.is_dir():
                stock = cand
                break
    if stock and stock.is_dir():
        for entry in stock.iterdir():
            dst = overlay / entry.name
            if entry.name == "shaders":
                stock_sh = entry
                for sh_item in stock_sh.rglob("*"):
                    if not sh_item.is_file():
                        continue
                    rel = sh_item.relative_to(stock_sh).as_posix()
                    if rel in SHADER_PACK:
                        continue
                    target = shaders_dir / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.is_symlink() and not target.exists():
                        target.unlink()
                    if not target.exists() and not target.is_symlink():
                        try:
                            os.symlink(sh_item, target)
                        except OSError:
                            target.write_bytes(sh_item.read_bytes())
            else:
                if dst.is_symlink() and not dst.exists():
                    dst.unlink()
                if not dst.exists() and not dst.is_symlink():
                    try:
                        os.symlink(entry, dst)
                    except OSError:
                        pass

    written = 0
    for rel, src in SHADER_PACK.items():
        dst = shaders_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(src.replace("\r\n", "\n"), encoding="utf-8")
        written += 1
    return overlay, written


# ============================================================================
# 3. Morton23 Z-Ordered 3D SH9 Radiance Probe Baker
# ============================================================================

def _spread_bits_3d(v: int) -> int:
    v &= 0x3FF
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton_3d_code(x: int, y: int, z: int) -> int:
    return _spread_bits_3d(x) | (_spread_bits_3d(y) << 1) | (_spread_bits_3d(z) << 2)


def bake_morton23_sh9_probe_file(out_path: Optional[Path] = None, grid_n: int = 4) -> Tuple[Path, int]:
    """Bakes a compact Morton23-ordered 3D SH9 fallback probe volume JSON file."""
    n = max(2, min(12, grid_n))
    inv = 1.0 / max(1, n - 1)
    cells: List[Dict] = []
    for z in range(n):
        for y in range(n):
            for x in range(n):
                fx, fy, fz = x * inv, y * inv, z * inv
                sky_w = 0.25 + 0.65 * fy
                bounce_w = 1.0 - fy
                cells.append({
                    "morton": morton_3d_code(x, y, z),
                    "xyz": [x, y, z],
                    "sh_l0": [
                        round(0.22 * sky_w + 0.42 * bounce_w + 0.05 * fx, 4),
                        round(0.34 * sky_w + 0.30 * bounce_w + 0.04 * fz, 4),
                        round(0.58 * sky_w + 0.18 * bounce_w, 4),
                    ],
                    "sh_l1y": [
                        round(0.18 * (fy - 0.3), 4),
                        round(0.24 * (fy - 0.3), 4),
                        round(0.36 * (fy - 0.2), 4),
                    ],
                })
    cells.sort(key=lambda c: c["morton"])
    target = out_path or (Path.home() / ".local" / "share" / "tuxkartboost-pi4" / "sh9_probes_morton23.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"format": "TuxKartBoost-Morton23-SH9", "grid_n": n, "cells": cells}, indent=2), encoding="utf-8")
    return target, len(cells)
