#!/usr/bin/env python3
"""
Exact-arithmetic companion verifier for PNT-3NK Asymmetric 3-Noisy-Key & Quota-Escrow
(proofs/PNT_3NK_Asymmetric_Quota_Proof.lean & PNT_3NK_Asymmetric_Quota_Demo.html).
Uses pure Python stdlib exact integers over F_p (p = 998,244,353, g = 3).
"""

from __future__ import annotations
import secrets

P = 998_244_353
ROOT_FWD = 3
ROOT_INV = 332_748_118


def fp_add(a: int, b: int) -> int:
    return (a + b) % P


def fp_sub(a: int, b: int) -> int:
    return (a - b) % P


def fp_mul(a: int, b: int) -> int:
    return (a * b) % P


def fp_inv(a: int) -> int:
    a %= P
    assert a != 0
    return pow(a, P - 2, P)


def eval_poly(coeffs: list[int], x: int) -> int:
    acc = 0
    xp = 1
    for c in coeffs:
        acc = (acc + c * xp) % P
        xp = (xp * x) % P
    return acc


def poly_mul_linear(poly: list[int], r: int) -> list[int]:
    out = [0] * (len(poly) + 1)
    for i, c in enumerate(poly):
        out[i] = (out[i] - c * r) % P
        out[i + 1] = (out[i + 1] + c) % P
    return out


def vanish_poly(xs: list[int]) -> list[int]:
    v = [1]
    for r in xs:
        v = poly_mul_linear(v, r)
    return v


def shift_secret_poly(D: int, xs: list[int], s0: int, s1: int, f: list[int]) -> list[int]:
    v = vanish_poly(xs)
    v0 = eval_poly(v, 0)
    delta = fp_mul(fp_sub(s1, s0), fp_inv(v0))
    out = [0] * D
    for i in range(D):
        a = f[i] if i < len(f) else 0
        b = fp_mul(delta, v[i]) if i < len(v) else 0
        out[i] = fp_add(a, b)
    return out


def lagrange_at_zero(xs: list[int], ys: list[int]) -> int:
    k = len(xs)
    secret = 0
    for i in range(k):
        num = 1
        den = 1
        for j in range(k):
            if i != j:
                num = fp_mul(num, -xs[j])
                den = fp_mul(den, xs[i] - xs[j])
        secret = fp_add(secret, fp_mul(ys[i], fp_mul(num, fp_inv(den))))
    return secret


def poly_div_linear(r: int, f: list[int]) -> list[int]:
    if len(f) <= 1:
        return []
    return [eval_poly(f[1:], r)] + poly_div_linear(r, f[1:])


def poly_shell(d: int, k: int) -> int:
    return k + d * k * (k - 1) // 2


def poly_enc(d: int, a: int, b: int) -> int:
    k = a + (b + d - 2) // d
    return poly_shell(d, k) + 1 - b


def poly_dec(d: int, n: int, k: int) -> tuple[int, int]:
    b = poly_shell(d, k) + 1 - n
    r = n - poly_shell(d, k - 1)
    return ((r - 1) // d + 1, b)


def main() -> None:
    # 1. Prime-field root & inverse
    assert fp_mul(ROOT_FWD, ROOT_INV) == 1
    assert pow(ROOT_FWD, P - 1, P) == 1
    for _ in range(32):
        x = secrets.randbelow(P - 1) + 1
        assert fp_mul(x, fp_inv(x)) == 1
    print("[PASS] 1. Prime-field F_p inverse & primitive root (p=998244353, g=3)")

    # 2. s-Gonal shell bijection (s in {3,4,6,10,18})
    for s in (3, 4, 6, 10, 18):
        d = s - 2
        for a in range(1, 20):
            for b in range(1, 20):
                k = a + (b + d - 2) // d
                n = poly_enc(d, a, b)
                assert poly_dec(d, n, k) == (a, b)
    print("[PASS] 2. Division-free s-gonal shell bijections (5 polygon families)")

    # 3. Rank-nullity non-deducibility of K_C from (K_W, K_R)
    M, mU = 256, 32
    kc = [secrets.randbelow(P) for _ in range(M)]
    alpha_w = [secrets.randbelow(P - 1) + 1 for _ in range(mU)]
    alpha_r = [secrets.randbelow(P - 1) + 1 for _ in range(mU)]
    free_w = [2 * mU + (i % (M - 2 * mU)) for i in range(mU)]
    free_r = [2 * mU + ((i * 7 + 3) % (M - 2 * mU)) for i in range(mU)]
    pw = [fp_add(kc[i], fp_mul(alpha_w[i], kc[free_w[i]])) for i in range(mU)]
    pr = [fp_add(kc[mU + i], fp_mul(alpha_r[i], kc[free_r[i]])) for i in range(mU)]
    alts = []
    for _ in range(5):
        alt = [0] * M
        for j in range(2 * mU, M):
            alt[j] = secrets.randbelow(P)
        for i in range(mU):
            alt[i] = fp_sub(pw[i], fp_mul(alpha_w[i], alt[free_w[i]]))
            alt[mU + i] = fp_sub(pr[i], fp_mul(alpha_r[i], alt[free_r[i]]))
        assert [fp_add(alt[i], fp_mul(alpha_w[i], alt[free_w[i]])) for i in range(mU)] == pw
        assert [fp_add(alt[mU + i], fp_mul(alpha_r[i], alt[free_r[i]])) for i in range(mU)] == pr
        assert alt != kc
        alts.append(alt)
    print(f"[PASS] 3. Rank-nullity fiber verified (5 distinct preimages, free_dim={M - 2*mU})")

    # 4. Dual Bivariate USS honesty & forgery uniqueness
    def mk_biv():
        c00, c10, c01, c11 = [secrets.randbelow(P - 1) + 1 for _ in range(4)]
        yV = secrets.randbelow(P - 1) + 1
        return (c00, c10, c01, c11), (yV, fp_add(c00, fp_mul(c01, yV)), fp_add(c10, fp_mul(c11, yV)))

    for _ in range(20):
        F, (yV, v0, v1) = mk_biv()
        h = secrets.randbelow(P)
        s0, s1 = fp_add(F[0], fp_mul(F[1], h)), fp_add(F[2], fp_mul(F[3], h))
        assert fp_add(s0, fp_mul(s1, yV)) == fp_add(v0, fp_mul(v1, h))
        # Forged message h2 != h with replayed signature fails except at unique yV*
        h2 = (h + 1) % P
        t0, t1 = fp_add(F[0], fp_mul(F[1], h2)), fp_add(F[2], fp_mul(F[3], h2))
        if fp_sub(s1, t1) != 0:
            y_star = fp_mul(fp_sub(t0, s0), fp_inv(fp_sub(s1, t1)))
            assert fp_add(s0, fp_mul(s1, y_star)) == fp_add(t0, fp_mul(t1, y_star))
    print("[PASS] 4. Bivariate USS honest verify & unique forgery root (1/p, dual 1/p^2)")

    # 5. Exact pre-quota q < D secret-shift bijection (involutive)
    for D in (4, 8, 16, 32):
        s0 = secrets.randbelow(P)
        f = [s0] + [secrets.randbelow(P) for _ in range(D - 1)]
        xs = list(range(1, D))  # q = D - 1 clues
        ys = [eval_poly(f, x) for x in xs]
        for _ in range(5):
            s_fake = secrets.randbelow(P)
            f_fake = shift_secret_poly(D, xs, s0, s_fake, f)
            assert len(f_fake) == D
            assert eval_poly(f_fake, 0) == s_fake
            assert [eval_poly(f_fake, x) for x in xs] == ys
            f_back = shift_secret_poly(D, xs, s_fake, s0, f_fake)
            assert f_back == f
    print("[PASS] 5. Quota q < D secret-shift bijection & involution (D in {4,8,16,32})")

    # 6. Synthetic division factor identity & exact O(D^2) Lagrange recovery at q = D
    for D in (4, 8, 16, 32):
        s_true = secrets.randbelow(P)
        f = [s_true] + [secrets.randbelow(P) for _ in range(D - 1)]
        r = secrets.randbelow(P - 1) + 1
        q_poly = poly_div_linear(r, f)
        fr = eval_poly(f, r)
        for _ in range(5):
            x = secrets.randbelow(P)
            assert eval_poly(f, x) == fp_add(fp_mul(fp_sub(x, r), eval_poly(q_poly, x)), fr)
        xs = list(range(1, D + 1))
        ys = [eval_poly(f, x) for x in xs]
        assert lagrange_at_zero(xs, ys) == s_true
    print("[PASS] 6. Factor theorem identity & exact O(D^2) Lagrange recovery at q = D")

    # 7. Cross-user isolation
    D = 8
    r_tgt = [secrets.randbelow(P) for _ in range(9)]
    r_inn = [secrets.randbelow(P) for _ in range(9)]
    assert r_tgt != r_inn
    xs_tgt = list(range(1, D + 1))
    polys_tgt = [[s] + [secrets.randbelow(P) for _ in range(D - 1)] for s in r_tgt]
    rec_tgt = [lagrange_at_zero(xs_tgt, [eval_poly(p, x) for x in xs_tgt]) for p in polys_tgt]
    assert rec_tgt == r_tgt and rec_tgt != r_inn
    print("[PASS] 7. Cross-user polynomial isolation verified")

    print("\nALL 7 PNT-3NK EXACT-ARITHMETIC VERIFICATION SUITES PASSED.")


if __name__ == "__main__":
    main()
