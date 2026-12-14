"""Additional implementable / open-source attack methods for the demo.

Everything here runs against toy or self-generated parameters, or as a
bounded attempt against the demo's own RSA-2048 modulus:

* RSA toolbox ..... trial division / Fermat / Pollard p-1 / Pollard rho /
                    ECM (sympy) — the same family as msieve, YAFU, GMP-ECM
* ECDLP toy ....... baby-step giant-step on a small curve, showing why
                    Pollard-rho needs ~sqrt(n) steps (P-256 -> 2^128)
* Lattice toy ..... LLL reduction (fpylll / fplll) on a small q-ary lattice:
                    the core subroutine of BKZ / lattice sieving used
                    against ML-KEM, at a dimension that finishes instantly
* Shor toy ........ classical simulation of Shor's period finding on toy
                    moduli (15, 21, 33, ...), with resource estimates for
                    RSA-2048 from the literature
* Grover toy ...... Qiskit-Aer Grover search over a small key space,
                    showing the quadratic (not exponential) speedup
"""
from __future__ import annotations

import math
import random
import time
from math import gcd, isqrt

try:  # must be imported on the main thread (cysignals); threads reuse it
    from fpylll import GSO, IntegerMatrix, LLL
    _FPYLLL = True
except Exception:
    _FPYLLL = False


# --------------------------------------------------------------------- RSA --

def _trial_division(n: int, limit: int = 1_000_000):
    from sympy import primerange
    for p in primerange(2, limit):
        if n % p == 0:
            return p
    return None


def _fermat(n: int, max_iter: int = 200_000):
    a = isqrt(n)
    if a * a == n:
        return a
    for _ in range(max_iter):
        a += 1
        b2 = a * a - n
        b = isqrt(b2)
        if b * b == b2 and a - b > 1:
            return a - b
    return None


def _pollard_p1(n: int, B: int = 50_000):
    from sympy import primerange
    a = 2
    for p in primerange(2, B):
        e = int(math.log(B) / math.log(p))
        a = pow(a, p ** e, n)
        d = gcd(a - 1, n)
        if 1 < d < n:
            return d
        if d == n:
            return None
    return None


def _pollard_rho(n: int, seconds: float):
    if n % 2 == 0:
        return 2
    deadline = time.time() + seconds
    rnd = random.Random(1234)
    while time.time() < deadline:
        x = rnd.randrange(2, n)
        y, c, d = x, rnd.randrange(1, n), 1
        while d == 1 and time.time() < deadline:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = gcd(abs(x - y), n)
        if 1 < d < n:
            return d
    return None


def _ecm(n: int, seconds: float, b1_start: int = 2000):
    try:
        from sympy.ntheory.ecm import ecm_one_factor
    except Exception:
        return None
    deadline = time.time() + seconds
    B1 = b1_start
    while time.time() < deadline:
        f = ecm_one_factor(n, B1, 100 * B1, num_curves=3)
        if f and 1 < f < n:
            return f
        B1 *= 4
    return None


def rsa_toolbox(n: int, fermat_iters: int = 200_000, p1_bound: int = 50_000,
                ecm_b1: int = 2000) -> list[dict]:
    """Bounded real factoring attempts. Returns per-method report rows."""
    steps = [
        ("試除法（小質數篩）", lambda: _trial_division(n), 10),
        (f"Fermat 分解（AI 上限 {fermat_iters:,}）", lambda: _fermat(n, fermat_iters), 10),
        (f"Pollard p-1（AI B={p1_bound:,}）", lambda: _pollard_p1(n, p1_bound), 15),
        ("Pollard rho", lambda: _pollard_rho(n, 20), 25),
        (f"橢圓曲線法 ECM（AI B1={ecm_b1:,}／sympy）", lambda: _ecm(n, 20, ecm_b1), 25),
    ]
    rows = []
    for name, fn, _budget in steps:
        t = time.perf_counter()
        try:
            f = fn()
        except Exception as e:
            f = None
            rows.append({"method": name, "found": None,
                         "seconds": round(time.perf_counter() - t, 2),
                         "detail": f"執行錯誤：{e}"})
            continue
        rows.append({"method": name, "found": str(f) if f else None,
                     "seconds": round(time.perf_counter() - t, 2),
                     "detail": (f"分解成功：{f}" if f else
                                "未找到因數（2048-bit 模數遠超這些方法的古典能力；"
                                "實務大數分解需 GNFS：CADO-NFS／msieve／YAFU）")})
        if f:
            break
    return rows


# ------------------------------------------------------------------- ECDLP --

def _ec_add(P, Q, a, p):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P == Q:
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return x3, (lam * (x1 - x3) - y1) % p


def _ec_mul(k, P, a, p):
    R = None
    while k:
        if k & 1:
            R = _ec_add(R, P, a, p)
        P = _ec_add(P, P, a, p)
        k >>= 1
    return R


def ecdlp_toy() -> dict:
    """BSGS discrete log on a small curve (~30-bit field). Same algorithm
    family as Pollard rho; cost grows as sqrt(group order)."""
    p, a, b = 2147483647, 2, 3  # 2^31-1 (Mersenne prime, p % 4 == 3)
    # find a point
    x = 5
    while True:
        rhs = (x * x * x + a * x + b) % p
        y = pow(rhs, (p + 1) // 4, p) if p % 4 == 3 else None
        if y is not None and (y * y) % p == rhs:
            break
        x += 1
    G = (x, y)
    k_secret = random.Random(7).randrange(2, 500_000_000)
    Q = _ec_mul(k_secret, G, a, p)
    t = time.perf_counter()
    m = isqrt(500_000_000) + 1
    table = {}
    cur = None
    for j in range(m):
        table[cur] = j
        cur = _ec_add(cur, G, a, p)
    neg_mG = _ec_mul(m, G, a, p)
    neg_mG = (neg_mG[0], (-neg_mG[1]) % p) if neg_mG else None
    cur = Q
    found = None
    for i in range(m + 1):
        if cur in table:
            found = i * m + table[cur]
            break
        cur = _ec_add(cur, neg_mG, a, p)
    ok = found is not None and _ec_mul(found, G, a, p) == Q
    return {"curve": f"y²=x³+2x+3 over F_{p}（約 30-bit，縮小版）",
            "secret_k": k_secret, "recovered_k": found,
            "ok": ok,
            "seconds": round(time.perf_counter() - t, 3),
            "steps": m,
            "note": "BSGS／Pollard rho 成本約 √群階：30-bit 需約 3 萬步；"
                    "P-256 需 2^128 步 — 古典不可行，但 Shor 為多項式時間"}


# ----------------------------------------------------------------- lattice --

def lattice_toy() -> dict:
    """LLL (fpylll/fplll) on a small q-ary lattice like ML-KEM's.

    Shows the core subroutine of BKZ/sieving: finding short vectors.
    Full ML-KEM-768 needs BKZ block size beta~384 (Core-SVP ~2^112)."""
    if not _FPYLLL:
        return {"ok": False, "detail": "fpylll 不可用"}
    q, n = 3329, 6
    rnd = random.Random(42)
    A = [[rnd.randrange(q) for _ in range(n)] for _ in range(n)]
    dim = 2 * n
    B = IntegerMatrix(dim, dim)
    for i in range(n):
        B[i, i] = q
        for j in range(n):
            B[n + i, j] = A[j][i]
        B[n + i, n + i] = 1

    def shortest(M):
        return min(math.sqrt(sum(int(M[i, j]) ** 2 for j in range(dim)))
                   for i in range(dim))

    before = shortest(B)
    t = time.perf_counter()
    M = GSO.Mat(B)
    LLL.Reduction(M)()
    after = shortest(B)
    return {"ok": True, "q": q, "dim": dim,
            "shortest_before": round(before, 1),
            "shortest_after": round(after, 1),
            "seconds": round(time.perf_counter() - t, 3),
            "note": "LLL 在毫秒內把 12 維格的短向量找出；ML-KEM-768 是數百維、"
                    "需 BKZ β≈384＋格篩，Core-SVP 成本約 2^112 — 維度就是防線。"
                    "開源工具：fplll/fpylll、g6k、lattice-estimator"}


# -------------------------------------------------------------------- Shor --

def shor_toy() -> dict:
    """Classical simulation of Shor's period-finding on toy moduli."""
    out = []
    for N in (15, 21, 33, 35, 51, 77, 187, 703):
        t = time.perf_counter()
        f = None
        for _try in range(50):
            a = random.Random(N * 100 + _try).randrange(2, N)
            g = gcd(a, N)
            if 1 < g < N:
                f = g
                break
            r, x = 1, a % N
            while x != 1:
                x = x * a % N
                r += 1
                if r > 10000:
                    break
            if r % 2 == 0:
                d = gcd(pow(a, r // 2) - 1, N)
                if 1 < d < N:
                    f = d
                    break
        out.append({"N": N, "factor": f, "other": N // f if f else None,
                    "ms": round((time.perf_counter() - t) * 1000, 2)})
    return {"results": out,
            "note": "模擬的是 Shor 的『找週期』核心：量子電腦用 QFT 一次得到週期，"
                    "古典模擬需逐步累乘。RSA-2048 估計需約 4,096 個邏輯量子位元"
                    "（實體約百萬級、含糾錯），目前尚不存在 — 但資料先被存走就有風險。"
                    "開源工具：Qiskit"}


# ------------------------------------------------------- continuous tries --

def pollard_rho_count(n: int, seconds: float, progress=None, should_stop=None):
    """Continuous Pollard-rho factoring attempts with an iteration counter."""
    deadline = time.time() + seconds
    rnd = random.Random()
    iters = 0
    last = 0
    while time.time() < deadline:
        if should_stop and should_stop():
            break
        x = rnd.randrange(2, n)
        y, c = x, rnd.randrange(1, n)
        d = 1
        while d == 1 and time.time() < deadline:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = gcd(abs(x - y), n)
            iters += 1
            if progress and iters - last >= 2000:
                last = iters
                progress(iters)
        if 1 < d < n:
            return d, iters
    return None, iters


# NIST P-256 domain parameters
_P256 = (0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
         0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFC,
         0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
         0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551)
# Bitcoin secp256k1 domain parameters
_SECP256K1 = (0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F,
              0,
              7,
              0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141)
_CURVES = {"p256": _P256, "secp256k1": _SECP256K1}
_GENERATORS = {
    "p256": (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
             0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5),
    "secp256k1": (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
                  0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8),
}
def _p256_add(P, Q, curve=_P256):
    p, a = curve[0], curve[1]
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P == Q:
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(Q[0] - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return x3, (lam * (x1 - x3) - y1) % p


def _p256_mul(k, P, curve=_P256):
    R = None
    while k:
        if k & 1:
            R = _p256_add(R, P, curve)
        P = _p256_add(P, P, curve)
        k >>= 1
    return R


def ecdlp_rho_count(pub_xy, seconds: float, progress=None, should_stop=None,
                    curve: str = "p256"):
    """Continuous Pollard-rho steps against a real public key (P-256 or
    Bitcoin secp256k1). Each step is one group operation counted as one
    attempt. Solving needs ~2^128 steps for either curve."""
    CP_ = _CURVES[curve]
    n_order = CP_[3]
    G = _GENERATORS[curve]
    Q = pub_xy

    def step(state):
        (X, a, b) = state
        if X is None:
            return (G, (a + 1) % n_order, b)
        r = X[0] % 3
        if r == 0:
            return (_p256_add(X, G, CP_), (a + 1) % n_order, b)
        if r == 1:
            return (_p256_add(X, X, CP_), (2 * a) % n_order, (2 * b) % n_order)
        return (_p256_add(X, Q, CP_), a, (b + 1) % n_order)

    rnd = random.Random()
    a0, b0 = rnd.randrange(n_order), rnd.randrange(n_order)
    start = (_p256_add(_p256_mul(a0, G, CP_), _p256_mul(b0, Q, CP_), CP_), a0, b0)
    tortoise = step(start)
    hare = step(step(start))
    steps = 3
    last = 0
    deadline = time.time() + seconds
    while time.time() < deadline:
        if should_stop and should_stop():
            break
        tortoise = step(tortoise)
        hare = step(step(hare))
        steps += 3
        if progress and steps - last >= 3000:
            last = steps
            progress(steps)
        if tortoise[0] is not None and tortoise[0] == hare[0]:
            # collision: (a_t - a_h) = (b_h - b_t) * k  (mod n)
            db = (hare[2] - tortoise[2]) % n_order
            da = (tortoise[1] - hare[1]) % n_order
            if db:
                k = da * pow(db, -1, n_order) % n_order
                if _p256_mul(k, G, CP_) == Q:
                    return k, steps
            a0, b0 = rnd.randrange(n_order), rnd.randrange(n_order)
            start = (_p256_add(_p256_mul(a0, G, CP_), _p256_mul(b0, Q, CP_), CP_), a0, b0)
            tortoise = step(start)
            hare = step(step(start))
    return None, steps


def lattice_rounds(ek_bytes: bytes, seconds: float, progress=None, should_stop=None):
    """Continuous randomized lattice-reduction attempts (scaled projections).

    A single full-dimension BKZ on ML-KEM-768 is itself astronomically
    expensive, so the continuous loop performs randomized LLL reductions
    on q-ary projections seeded from the intercepted public key and counts
    every candidate short vector examined."""
    import hashlib
    if not _FPYLLL:
        return 0, 0
    q = 3329
    deadline = time.time() + seconds
    rounds, candidates = 0, 0
    dims = [8, 12, 16, 20, 24]
    while time.time() < deadline:
        if should_stop and should_stop():
            break
        n = dims[rounds % len(dims)]
        seed = hashlib.shake_256(ek_bytes + rounds.to_bytes(4, "big")).digest(16 * n)
        rnd = random.Random(int.from_bytes(seed[:8], "big"))
        dim = 2 * n
        B = IntegerMatrix(dim, dim)
        for i in range(n):
            B[i, i] = q
            for j in range(n):
                B[n + i, j] = rnd.randrange(q)
            B[n + i, n + i] = 1
        M = GSO.Mat(B)
        LLL.Reduction(M)()
        rounds += 1
        candidates += dim
        if progress and rounds % 20 == 0:
            progress(candidates)
    return rounds, candidates


# ------------------------------------------------- worker-process entries --

_NICED = False


def _cpu_nice():
    """Lower CPU compute worker priority slightly so uvicorn/GPU stay responsive at 100% CPU."""
    global _NICED
    if not _NICED:
        _NICED = True
        try:
            import os
            os.nice(5)
        except Exception:
            pass


def pollard_rho_brent_chunk(n: int, batch_size: int, c_start: int, seconds: float):
    """Process entry point: AI-tuned Brent Pollard-rho with batch GCD."""
    _cpu_nice()
    if n % 2 == 0:
        return 2, 1
    import os
    deadline = time.time() + seconds
    rnd = random.Random(c_start * 1000003 ^ os.getpid() ^ time.time_ns())
    m = max(16, min(512, int(batch_size)))
    iters = 0
    attempt = 0
    while time.time() < deadline:
        c = ((c_start + attempt) if attempt < 4 else rnd.randrange(1, n)) % n
        if c == 0:
            c = 1
        attempt += 1
        y = rnd.randrange(2, n)
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        while g == 1 and time.time() < deadline:
            x = y
            rem = r
            while rem > 0 and time.time() < deadline:
                adv = min(m, rem)
                for _ in range(adv):
                    y = (y * y + c) % n
                iters += adv
                rem -= adv
            if time.time() >= deadline:
                break
            k = 0
            while k < r and g == 1 and time.time() < deadline:
                ys = y
                step_limit = min(m, r - k)
                for _ in range(step_limit):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                iters += step_limit
                g = gcd(q, n)
                k += step_limit
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                iters += 1
                g = gcd(abs(x - ys), n)
                if g > 1 or time.time() >= deadline:
                    break
        if 1 < g < n:
            return g, iters
    return None, iters


def ecdlp_rwalk_chunk(pub_xy, curve: str, partitions: int, seed_offset: int,
                      seconds: float):
    """Process entry point: AI-tuned r-adding walk Pollard-rho for ECDLP."""
    _cpu_nice()
    import os
    CP_ = _CURVES[curve]
    n_order = CP_[3]
    G = _GENERATORS[curve]
    Q = pub_xy
    r = 1 << max(3, min(6, int(round(math.log2(max(8, partitions))))))
    mask = r - 1
    rnd = random.Random(seed_offset * 1000003 ^ os.getpid() ^ time.time_ns())
    # Precompute r pseudorandom additive steps R_i = u_i*G + v_i*Q
    u_tab = [rnd.randrange(1, n_order) for _ in range(r)]
    v_tab = [rnd.randrange(1, n_order) for _ in range(r)]
    R_tab = [
        _p256_add(_p256_mul(u_tab[i], G, CP_), _p256_mul(v_tab[i], Q, CP_), CP_)
        for i in range(r)
    ]

    def step(state):
        X, a, b = state
        if X is None:
            return (R_tab[0], (a + u_tab[0]) % n_order, (b + v_tab[0]) % n_order)
        idx = X[0] & mask
        return (
            _p256_add(X, R_tab[idx], CP_),
            (a + u_tab[idx]) % n_order,
            (b + v_tab[idx]) % n_order,
        )

    a0, b0 = rnd.randrange(n_order), rnd.randrange(n_order)
    start = (_p256_add(_p256_mul(a0, G, CP_), _p256_mul(b0, Q, CP_), CP_), a0, b0)
    tortoise = step(start)
    hare = step(step(start))
    steps = 3
    deadline = time.time() + seconds
    while time.time() < deadline:
        tortoise = step(tortoise)
        hare = step(step(hare))
        steps += 3
        if tortoise[0] is not None and tortoise[0] == hare[0]:
            db = (hare[2] - tortoise[2]) % n_order
            da = (tortoise[1] - hare[1]) % n_order
            if db:
                k = da * pow(db, -1, n_order) % n_order
                if _p256_mul(k, G, CP_) == Q:
                    return k, steps
            a0, b0 = rnd.randrange(n_order), rnd.randrange(n_order)
            start = (_p256_add(_p256_mul(a0, G, CP_), _p256_mul(b0, Q, CP_), CP_), a0, b0)
            tortoise = step(start)
            hare = step(step(start))
    return None, steps


def lattice_rounds_tuned_chunk(ek_bytes: bytes, delta: float, dims: list[int],
                               seconds: float):
    """Process entry point: AI-tuned LLL projection rounds with custom delta/dims."""
    _cpu_nice()
    import hashlib
    import os
    if not _FPYLLL:
        return 0, 0
    q = 3329
    deadline = time.time() + seconds
    rounds, candidates = 0, 0
    schedule = [int(d) for d in (dims or [8, 12, 16, 20, 24]) if 4 <= int(d) <= 28]
    if not schedule:
        schedule = [8, 12, 16, 20, 24]
    d_val = max(0.75, min(0.99, float(delta)))
    salt = (time.time_ns() ^ (os.getpid() << 16)) & 0xFFFFFFFFFFFFFFFF
    while time.time() < deadline:
        n = schedule[rounds % len(schedule)]
        seed = hashlib.shake_256(
            ek_bytes + salt.to_bytes(8, "big") + rounds.to_bytes(4, "big")
        ).digest(16 * n)
        rnd = random.Random(int.from_bytes(seed[:8], "big"))
        dim = 2 * n
        B = IntegerMatrix(dim, dim)
        for i in range(n):
            B[i, i] = q
            for j in range(n):
                B[n + i, j] = rnd.randrange(q)
            B[n + i, n + i] = 1
        M = GSO.Mat(B)
        LLL.Reduction(M, delta=d_val)()
        rounds += 1
        candidates += dim
    return rounds, candidates


def ai_classical_worker(mode: str, ct_hex: str, strategy: dict):
    """Process entry point: execute AI/ML classical cryptanalysis benchmarks."""
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import ai_cryptanalysis as aic

    return aic.ai_classical_assessment(mode, ct_hex, strategy)


def ai_pin_prior_worker(iv_hex: str, ct_hex: str, key_bytes: int, limit: int = 4096):
    """Process entry point: AI-prioritized weak PIN candidates before GPU scan."""
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import ai_cryptanalysis as aic

    return aic.ai_pin_prior_attack(iv_hex, ct_hex, key_bytes, limit=limit)


def ecdlp_p256_chunk(pub_xy, seconds: float):
    """Process entry point: P-256 Pollard-rho for one bounded chunk."""
    return ecdlp_rho_count(pub_xy, seconds, curve="p256")


def ecdlp_secp256k1_chunk(pub_xy, seconds: float):
    """Process entry point: Bitcoin secp256k1 Pollard-rho for one chunk."""
    return ecdlp_rho_count(pub_xy, seconds, curve="secp256k1")


def _load_gpu_modules():
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import aes_gpu
    import crypto_proto

    return aes_gpu, crypto_proto


def gpu_aes_search_range(iv_hex: str, ct_hex: str, key_bytes: int, bits: int,
                         start: int, count: int):
    """Process entry point: scan one AES candidate range on the GPU."""
    aes_gpu, crypto_proto = _load_gpu_modules()
    iv = bytes.fromhex(iv_hex)
    ct = bytes.fromhex(ct_hex)
    if key_bytes == 16:
        key, tried, sec = aes_gpu.search(
            iv, ct[:16], crypto_proto.HEADER, bytes(16), bits,
            start=start, limit=count)
    else:
        key, tried, sec = aes_gpu.search256(
            iv, ct[:16], crypto_proto.HEADER, bytes(32), bits,
            start=start, limit=count)
    return (key.hex() if key is not None else None), tried, sec


def gpu_aes256_scan_chunk(iv_hex: str, ct_hex: str, base_hex: str):
    """Process entry point: scan one 2^30 window of the AES-256 key space."""
    aes_gpu, crypto_proto = _load_gpu_modules()
    key, tried, sec = aes_gpu.search256(
        bytes.fromhex(iv_hex), bytes.fromhex(ct_hex)[:16], crypto_proto.HEADER,
        bytes.fromhex(base_hex), 30)
    return (key.hex() if key is not None else None), tried, sec


# ------------------------------------------------------------------ Grover --

def grover_toy(n: int = 5) -> dict:
    """Grover search on a tiny key space with Qiskit-Aer (optional)."""
    try:
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
    except Exception as e:
        return {"ok": False, "detail": f"Qiskit 不可用：{e}"}
    target = random.Random(3).randrange(2 ** n)
    bits = format(target, f"0{n}b")
    oracle = QuantumCircuit(n)
    # mark |target> with a phase flip via X gates + MCZ
    for i, ch in enumerate(reversed(bits)):
        if ch == "0":
            oracle.x(i)
    oracle.h(n - 1)
    oracle.mcx(list(range(n - 1)), n - 1)
    oracle.h(n - 1)
    for i, ch in enumerate(reversed(bits)):
        if ch == "0":
            oracle.x(i)
    diffuser = QuantumCircuit(n)
    diffuser.h(range(n))
    diffuser.x(range(n))
    diffuser.h(n - 1)
    diffuser.mcx(list(range(n - 1)), n - 1)
    diffuser.h(n - 1)
    diffuser.x(range(n))
    diffuser.h(range(n))
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    iters = max(1, int((math.pi / 4) * math.sqrt(2 ** n)))
    for _ in range(iters):
        qc.compose(oracle, inplace=True)
        qc.compose(diffuser, inplace=True)
    qc.measure(range(n), range(n))
    counts = AerSimulator().run(qc, shots=512).result().get_counts()
    found = int(max(counts, key=counts.get), 2)
    return {"ok": True, "space_bits": n, "target": target, "found": found,
            "hit": found == target, "iterations": iters,
            "note": f"Grover 以約 √N 次迭代找到目標（古典平均 N/2 次）："
                    f"這是平方加速，所以 AES 只需加倍長度（128→256）即可抵擋，"
                    f"不像 RSA/ECC 被 Shor 指數攻破。開源工具：Qiskit-Aer"}


# ------------------------------------------------------- non-classical path --

def quantum_resource_estimate(mode: str) -> dict:
    """Order-of-magnitude non-classical (quantum) attack resource estimate.

    These are teaching estimates from the standard algorithms and published
    resource-estimation ranges. They are not executed against the real key
    and never count as a breach by themselves.
    """
    table = {
        "rsa": {
            "target": "RSA-2048 integer factoring",
            "classical_security": "GNFS，約 2^112 等效安全",
            "quantum_algorithm": "Shor 週期尋找",
            "quantum_effect": "多項式時間分解；量子電腦夠大時 RSA 直接失守",
            "logical_qubits": "約 4,096",
            "physical_qubits": "約 10^6–10^7（視錯誤率與糾錯架構）",
            "quantum_cost_scale": "poly(2048) 模冪運算；大量容錯邏輯閘",
            "quantum_status": "原理上量子可破，目前硬體尚未達到",
        },
        "ecdh": {
            "target": "ECDH P-256 elliptic-curve discrete logarithm",
            "classical_security": "Pollard rho，約 2^128 群運算",
            "quantum_algorithm": "Shor 離散對數",
            "quantum_effect": "多項式時間還原私鑰；TLS 的 ECDH 會失守",
            "logical_qubits": "約 2,330",
            "physical_qubits": "約 10^5–10^7（視錯誤率與糾錯架構）",
            "quantum_cost_scale": "poly(256) 橢圓曲線點運算的量子電路",
            "quantum_status": "原理上量子可破，目前硬體尚未達到",
        },
        "bitcoin": {
            "target": "Bitcoin secp256k1 elliptic-curve discrete logarithm",
            "classical_security": "Pollard rho，約 2^128 群運算",
            "quantum_algorithm": "Shor 離散對數",
            "quantum_effect": "多項式時間反推已暴露公鑰的私鑰",
            "logical_qubits": "約 1,200–1,450",
            "physical_qubits": "<50 萬至數百萬（視估計模型）",
            "quantum_cost_scale": "poly(256)；文獻估計容錯硬體可在分鐘–小時級完成",
            "quantum_status": "原理上量子可破，目前硬體尚未達到",
        },
        "aesweak": {
            "target": "Weak PIN-derived AES-128 key search（自動化設定 32-bit PIN 熵）",
            "classical_security": "有效金鑰熵 32-bit，GPU 可窮舉",
            "quantum_algorithm": "Grover 搜尋",
            "quantum_effect": "只需約 2^16 次 oracle 迭代即可搜完 2^32 空間，但古典 GPU 已更快且實際",
            "logical_qubits": "小型 AES oracle 約數百–數千（視實作）",
            "physical_qubits": "取決於容錯 AES oracle；本示範不需要量子硬體",
            "quantum_cost_scale": "Grover 平方加速；不是指數破解",
            "quantum_status": "古典已可破，量子只是再加速",
        },
        "aes256weak": {
            "target": "AES-256 algorithm with 32-bit PIN-derived key",
            "classical_security": "演算法 256-bit，但有效金鑰熵只有 32-bit",
            "quantum_algorithm": "Grover 搜尋",
            "quantum_effect": "約 2^16 次 oracle 迭代可搜 2^32 PIN 空間；弱點仍是熵不足",
            "logical_qubits": "AES-256 oracle 約數百–數千（視實作）",
            "physical_qubits": "取決於容錯 AES oracle；本示範不需要量子硬體",
            "quantum_cost_scale": "Grover 平方加速；救不了低熵金鑰",
            "quantum_status": "古典已可破，問題在 PIN 熵",
        },
        "aes256": {
            "target": "Full random AES-256 key search",
            "classical_security": "窮舉 2^256",
            "quantum_algorithm": "Grover 搜尋",
            "quantum_effect": "平方加速後仍需約 2^128 次 oracle 迭代",
            "logical_qubits": "AES oracle 約數百–數千（視實作），但深度天文數字",
            "physical_qubits": "需容錯量子電腦且串列深度不可行",
            "quantum_cost_scale": "約 2^128 次 Grover 迭代",
            "quantum_status": "量子仍不可行；AES-256 被視為抗量子對稱加密",
        },
        "mlkem": {
            "target": "ML-KEM-768 Module-LWE / lattice problem",
            "classical_security": "BKZ/Core-SVP，β≈384，約 2^112",
            "quantum_algorithm": "量子格篩（quantum lattice sieving）",
            "quantum_effect": "只有多項式/小常數級加速，沒有 Shor 式多項式破解",
            "logical_qubits": "不適用 Shor 型估算；格篩需大量量子記憶體與運算",
            "physical_qubits": "無可行的近期估計；成本仍由約 2^100 級格篩主導",
            "quantum_cost_scale": "約 2^100 級量子格篩運算（模型相關）",
            "quantum_status": "古典與量子目前皆不可行",
        },
        "hybrid": {
            "target": "X25519 + ML-KEM-768 hybrid key establishment",
            "classical_security": "需同時破 X25519 2^128 與 ML-KEM 約 2^112",
            "quantum_algorithm": "Shor 破 X25519；量子格篩嘗試 ML-KEM",
            "quantum_effect": "量子可移除 X25519 一層，但 ML-KEM 仍留下約 2^100 級障礙",
            "logical_qubits": "X25519 部分與 ECDLP 同級；ML-KEM 部分不適用 Shor",
            "physical_qubits": "即使有破 X25519 的容錯量子電腦，仍需面對格問題",
            "quantum_cost_scale": "整體由 ML-KEM 量子格篩成本主導",
            "quantum_status": "量子下仍防守；兩道防線需同時失守才算破",
        },
    }
    est = dict(table[mode])
    est["mode"] = mode
    est["counts_as_breach"] = False
    est["rule"] = "非古典模擬或資源估算不列入攻破；只有還原真實金鑰/明文、私鑰或 RSA 因數並通過驗證才列入攻破。"
    return est


def lattice_scaling_demo() -> dict:
    """Run LLL on increasing q-ary lattice dimensions to show scaling."""
    if not _FPYLLL:
        return {"ok": False, "detail": "fpylll 不可用"}
    q = 3329
    rows = []
    for n in (4, 6, 8, 10, 12):
        rnd = random.Random(1000 + n)
        dim = 2 * n
        B = IntegerMatrix(dim, dim)
        for i in range(n):
            B[i, i] = q
            for j in range(n):
                B[n + i, j] = rnd.randrange(q)
            B[n + i, n + i] = 1

        def shortest(M):
            return min(math.sqrt(sum(int(M[r, c]) ** 2 for c in range(dim)))
                       for r in range(dim))

        before = shortest(B)
        t = time.perf_counter()
        M = GSO.Mat(B)
        LLL.Reduction(M)()
        rows.append({"n": n, "dim": dim,
                     "shortest_before": round(before, 1),
                     "shortest_after": round(shortest(B), 1),
                     "ms": round((time.perf_counter() - t) * 1000, 2)})
    return {"ok": True, "rows": rows,
            "note": "縮小維度可用 LLL 快速找短向量；ML-KEM-768 的安全來自數百維格與 "
                    "BKZ β≈384/Core-SVP 約 2^112 成本，量子格篩也只剩約 2^100 級障礙。"}


def nonclassical_assessment(mode: str) -> dict:
    """Execute scaled non-classical demos and attach a resource estimate.

    The executed pieces are intentionally scaled down (Shor period finding on
    toy moduli, Grover on a 5-bit space, LLL on small lattices). They prove
    the method and scaling direction; they do not attack the real key.
    """
    est = quantum_resource_estimate(mode)
    result = {"estimate": est, "counts_as_breach": False,
              "backend": "classical/Qiskit fallback"}
    # Preferred path: CUDA-Q quantum kernels on the NVIDIA GPU target.
    try:
        import quantum_cudaq as qc

        result["cudaq_available"] = qc.available()
        if qc.available().get("ok"):
            if mode in ("rsa", "ecdh", "bitcoin", "hybrid"):
                result["cudaq_shor"] = qc.shor_cudaq_demo()
                result["backend"] = "CUDA-Q nvidia (cuStateVec GPU)"
            if mode in ("aesweak", "aes256weak", "aes256"):
                result["cudaq_grover"] = qc.grover_cudaq_demo()
                result["backend"] = "CUDA-Q nvidia (cuStateVec GPU)"
    except Exception as exc:
        result["cudaq_error"] = f"{type(exc).__name__}: {exc}"

    if mode in ("rsa", "ecdh", "bitcoin", "hybrid") and "cudaq_shor" not in result:
        result["shor_scaled"] = shor_toy()
    if mode in ("aesweak", "aes256weak", "aes256") and "cudaq_grover" not in result:
        result["grover_scaled"] = grover_toy()
    if mode in ("mlkem", "hybrid"):
        result["lattice_scaling"] = lattice_scaling_demo()

    demo_bits = []
    cudaq_shor = result.get("cudaq_shor")
    if cudaq_shor and cudaq_shor.get("ok"):
        demo_bits.append("CUDA-Q GPU Shor N=15：" + "、".join(
            f"a={r['a']} 週期 {r['period']}→因數 {r['factors']}"
            for r in cudaq_shor["results"]))
    shor = result.get("shor_scaled")
    if shor:
        demo_bits.append("Shor 縮小模數：" + "、".join(
            f"{r['N']}={r['factor']}×{r['other']}" for r in shor["results"] if r.get("factor")))
    cudaq_grover = result.get("cudaq_grover")
    if cudaq_grover and cudaq_grover.get("ok"):
        demo_bits.append(
            f"CUDA-Q GPU Grover {cudaq_grover['space_bits']}-bit："
            f"{cudaq_grover['iterations']} 次迭代命中（機率 {cudaq_grover['top_probability']}）")
    grover = result.get("grover_scaled")
    if grover and grover.get("ok"):
        demo_bits.append(f"Grover {grover['space_bits']}-bit：{grover['iterations']} 次迭代命中")
    lattice = result.get("lattice_scaling")
    if lattice and lattice.get("ok"):
        last = lattice["rows"][-1]
        demo_bits.append(f"格縮放 LLL 至 {last['dim']} 維，最短向量 {last['shortest_before']}→{last['shortest_after']}")
    result["summary"] = (
        f"非古典評估（不列入攻破；後端 {result['backend']}）：{est['quantum_algorithm']}；{est['quantum_effect']}；"
        f"邏輯量子位元：{est['logical_qubits']}；實體估計：{est['physical_qubits']}；"
        f"成本尺度：{est['quantum_cost_scale']}；狀態：{est['quantum_status']}。"
        + ("實際縮放模擬：" + "；".join(demo_bits) + "。" if demo_bits else ""))
    return result
