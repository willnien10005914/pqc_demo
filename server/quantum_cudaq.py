"""CUDA-Q (NVIDIA) GPU quantum-circuit simulations for the demo.

These kernels run on CUDA-Q's `nvidia` target (cuStateVec on the local GPU).
They are scaled-down teaching circuits:

* Grover search on a small key space.
* Shor period finding for factoring 15 with a=2 (period 4) and a=4
  (period 2), using controlled modular-multiplication circuits specialised
  to multiplication modulo 15 (bit rotations of the work register).

They never touch the real RSA/ECC/ML-KEM keys and never count as a breach.
"""
from __future__ import annotations

import math
from fractions import Fraction
from math import gcd

try:
    import cudaq

    cudaq.set_target("nvidia")
    _AVAILABLE = True
    _ERROR = None
except Exception as exc:  # CUDA-Q/GPU unavailable: caller falls back
    cudaq = None
    _AVAILABLE = False
    _ERROR = f"{type(exc).__name__}: {exc}"


if _AVAILABLE:

    @cudaq.kernel
    def _grover_kernel(n: int, target: int, iterations: int):
        q = cudaq.qvector(n)
        h(q)
        for _ in range(iterations):
            for i in range(n):
                if ((target >> i) & 1) == 0:
                    x(q[i])
            h(q[n - 1])
            if n == 2:
                x.ctrl(q[0], q[1])
            elif n == 3:
                x.ctrl([q[0], q[1]], q[2])
            elif n == 4:
                x.ctrl([q[0], q[1], q[2]], q[3])
            elif n == 5:
                x.ctrl([q[0], q[1], q[2], q[3]], q[4])
            elif n == 6:
                x.ctrl([q[0], q[1], q[2], q[3], q[4]], q[5])
            elif n == 7:
                x.ctrl([q[0], q[1], q[2], q[3], q[4], q[5]], q[6])
            elif n == 8:
                x.ctrl([q[0], q[1], q[2], q[3], q[4], q[5], q[6]], q[7])
            h(q[n - 1])
            for i in range(n):
                if ((target >> i) & 1) == 0:
                    x(q[i])

            h(q)
            x(q)
            h(q[n - 1])
            if n == 2:
                x.ctrl(q[0], q[1])
            elif n == 3:
                x.ctrl([q[0], q[1]], q[2])
            elif n == 4:
                x.ctrl([q[0], q[1], q[2]], q[3])
            elif n == 5:
                x.ctrl([q[0], q[1], q[2], q[3]], q[4])
            elif n == 6:
                x.ctrl([q[0], q[1], q[2], q[3], q[4]], q[5])
            elif n == 7:
                x.ctrl([q[0], q[1], q[2], q[3], q[4], q[5]], q[6])
            elif n == 8:
                x.ctrl([q[0], q[1], q[2], q[3], q[4], q[5], q[6]], q[7])
            h(q[n - 1])
            x(q)
            h(q)
        mz(q)

    @cudaq.kernel
    def _shor15_a2_kernel(t: int):
        c = cudaq.qvector(t)
        w = cudaq.qvector(4)
        h(c)
        x(w[3])
        # Multiplication by 2 mod 15 is a left rotation of the 4 work bits.
        for j in range(t):
            rot = (1 << (t - 1 - j)) % 4
            if rot == 1:
                swap.ctrl(c[j], w[0], w[3])
                swap.ctrl(c[j], w[0], w[2])
                swap.ctrl(c[j], w[0], w[1])
            elif rot == 2:
                swap.ctrl(c[j], w[0], w[2])
                swap.ctrl(c[j], w[1], w[3])
            elif rot == 3:
                swap.ctrl(c[j], w[0], w[1])
                swap.ctrl(c[j], w[0], w[2])
                swap.ctrl(c[j], w[0], w[3])
        # Inverse QFT on the counting register.
        for i in range(t):
            h(c[i])
            for j in range(i + 1, t):
                r1.ctrl(-math.pi / (2 ** (j - i)), c[j], c[i])
        for i in range(t // 2):
            swap(c[i], c[t - 1 - i])
        mz(c)

    @cudaq.kernel
    def _shor15_a4_kernel(t: int):
        c = cudaq.qvector(t)
        w = cudaq.qvector(4)
        h(c)
        x(w[3])
        # Multiplication by 4 mod 15 is a rotation of the work bits by 2.
        for j in range(t):
            power = 1 << (t - 1 - j)
            if power % 2 == 1:
                swap.ctrl(c[j], w[0], w[2])
                swap.ctrl(c[j], w[1], w[3])
        for i in range(t):
            h(c[i])
            for j in range(i + 1, t):
                r1.ctrl(-math.pi / (2 ** (j - i)), c[j], c[i])
        for i in range(t // 2):
            swap(c[i], c[t - 1 - i])
        mz(c)


def available() -> dict:
    return {"ok": _AVAILABLE, "backend": "CUDA-Q nvidia (cuStateVec GPU)",
            "error": _ERROR}


def _top_counts(counts, limit: int = 6):
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    total = sum(v for _, v in items) or 1
    return [{"bits": str(k), "count": int(v), "prob": round(v / total, 4)}
            for k, v in items[:limit]]


def grover_cudaq_demo(n: int = 6, target: int = 42, shots: int = 1024) -> dict:
    """Grover search executed with CUDA-Q on the NVIDIA GPU target."""
    if not _AVAILABLE:
        return {"ok": False, "backend": "CUDA-Q nvidia (cuStateVec GPU)",
                "detail": _ERROR}
    iterations = max(1, int((math.pi / 4) * math.sqrt(2 ** n)))
    counts = cudaq.sample(_grover_kernel, n, target, iterations, shots_count=shots)
    top = _top_counts(counts, 1)[0]
    # CUDA-Q returns q[0] first; our oracle used q[i] as bit i.
    found = int(top["bits"][::-1], 2)
    return {"ok": True, "backend": "CUDA-Q nvidia (cuStateVec GPU)",
            "space_bits": n, "target": target, "found": found,
            "hit": found == target, "iterations": iterations,
            "shots": shots, "top_probability": top["prob"],
            "note": "Grover 以約 √N 次迭代放大目標振幅；對 AES-256 仍需約 2^128 次迭代。"}


def _period_and_factors(a: int, counts, t: int, N: int = 15):
    rows = _top_counts(counts, 8)
    period = None
    measured = None
    for row in rows:
        value = int(row["bits"], 2)
        if value == 0:
            continue
        frac = Fraction(value, 2 ** t).limit_denominator(N)
        if frac.denominator > 1:
            period = frac.denominator
            measured = {"bits": row["bits"], "phase": f"{value}/{2 ** t}",
                        "probability": row["prob"]}
            break
    factors = []
    if period and period % 2 == 0:
        for cand in (gcd(pow(a, period // 2) - 1, N),
                     gcd(pow(a, period // 2) + 1, N)):
            if 1 < cand < N and cand not in factors:
                factors.append(cand)
    return period, measured, sorted(factors), rows


def shor_cudaq_demo(shots: int = 4096) -> dict:
    """Shor period finding for N=15 executed with CUDA-Q on the GPU."""
    if not _AVAILABLE:
        return {"ok": False, "backend": "CUDA-Q nvidia (cuStateVec GPU)",
                "detail": _ERROR}
    out = []
    counts = cudaq.sample(_shor15_a2_kernel, 5, shots_count=shots)
    period, measured, factors, rows = _period_and_factors(2, counts, 5)
    out.append({"N": 15, "a": 2, "counting_qubits": 5, "work_qubits": 4,
                "period": period, "measured": measured, "factors": factors,
                "top": rows[:4]})
    counts = cudaq.sample(_shor15_a4_kernel, 4, shots_count=shots)
    period, measured, factors, rows = _period_and_factors(4, counts, 4)
    out.append({"N": 15, "a": 4, "counting_qubits": 4, "work_qubits": 4,
                "period": period, "measured": measured, "factors": factors,
                "top": rows[:4]})
    ok = all(r["period"] and len(r["factors"]) == 2 for r in out)
    return {"ok": bool(ok), "backend": "CUDA-Q nvidia (cuStateVec GPU)",
            "results": out, "shots": shots,
            "note": "CUDA-Q 在 GPU 上模擬 Shor 週期尋找電路；此為 N=15 縮放電路，"
                    "RSA-2048 需約 4,096 個邏輯量子位元的容錯量子電腦。"}
