"""Root of Trust secure-boot chain simulation.

BootROM (immutable root key) -> BL1 -> BL2 -> OS kernel -> application.
Each stage is accepted only if the previous stage's signature over its
SHA-384 digest verifies. Three signature schemes are compared:

* classical : ECDSA P-256 (what most devices ship today, quantum-vulnerable)
* pqc       : ML-DSA-65  (FIPS 204 lattice signature)
* hybrid    : both signatures must verify (either one alone is not enough
              to boot, so a break of one algorithm does not open the chain)

`tamper=True` flips one byte of the OS payload after signing; the chain must
refuse to boot at that stage.
"""
from __future__ import annotations

import hashlib
import os
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from dilithium_py.ml_dsa import ML_DSA_65

STAGES = ["BootROM", "BL1 引導程式", "BL2 載入器", "OS 核心", "應用程式"]


def _digest(payload: bytes) -> bytes:
    return hashlib.sha384(payload).digest()


class _Classical:
    name = "ECDSA P-256"

    def __init__(self):
        self.sk = ec.generate_private_key(ec.SECP256R1())

    def sign(self, msg: bytes) -> bytes:
        return self.sk.sign(msg, ec.ECDSA(hashes.SHA256()))

    def verify(self, msg: bytes, sig: bytes) -> bool:
        try:
            self.sk.public_key().verify(sig, msg, ec.ECDSA(hashes.SHA256()))
            return True
        except InvalidSignature:
            return False

    @property
    def pk_size(self):
        return 64

    @property
    def sig_hint(self):
        return 71  # DER encoded, approximate


class _PQC:
    name = "ML-DSA-65"

    def __init__(self):
        self.pk, self.sk = ML_DSA_65.keygen()

    def sign(self, msg: bytes) -> bytes:
        return ML_DSA_65.sign(self.sk, msg)

    def verify(self, msg: bytes, sig: bytes) -> bool:
        return ML_DSA_65.verify(self.pk, msg, sig)

    @property
    def pk_size(self):
        return len(self.pk)

    @property
    def sig_hint(self):
        return 3309


def run_chain(scheme: str, tamper: bool = False) -> dict:
    """Simulate one secure boot. Returns a JSON-serialisable report."""
    signers: dict[str, object] = {}
    if scheme in ("classical", "hybrid"):
        signers["classical"] = _Classical()
    if scheme in ("pqc", "hybrid"):
        signers["pqc"] = _PQC()

    payloads = {s: os.urandom(4096) for s in STAGES[1:]}
    if tamper:
        b = bytearray(payloads["OS 核心"])
        b[123] ^= 0xFF
        payloads["OS 核心"] = bytes(b)

    # The stage *after* signing sees a possibly tampered payload: sign the
    # pristine image, then tamper before verification.
    pristine = dict(payloads)
    if tamper:
        b = bytearray(pristine["OS 核心"])
        b[123] ^= 0xFF  # undo, so signatures are over the original image
        pristine["OS 核心"] = bytes(b)

    steps = []
    booted = True
    halted_at = None
    t0 = time.perf_counter()
    for i, stage in enumerate(STAGES[1:], start=1):
        signer_stage = STAGES[i - 1]
        msg = _digest(pristine[stage])
        sigs, detail = {}, []
        ok_all = True
        for kind, s in signers.items():
            ts = time.perf_counter()
            sig = s.sign(msg)
            sign_ms = (time.perf_counter() - ts) * 1000
            tv = time.perf_counter()
            ok = s.verify(_digest(payloads[stage]), sig)
            verify_ms = (time.perf_counter() - tv) * 1000
            ok_all &= ok
            sigs[kind] = len(sig)
            detail.append({
                "scheme": s.name, "pk_bytes": s.pk_size, "sig_bytes": len(sig),
                "sign_ms": round(sign_ms, 2), "verify_ms": round(verify_ms, 2),
                "ok": ok,
            })
        steps.append({
            "stage": stage, "verified_by": signer_stage, "ok": ok_all,
            "image_sha384": hashlib.sha384(payloads[stage]).hexdigest()[:24] + "…",
            "checks": detail,
        })
        if not ok_all:
            booted, halted_at = False, stage
            break

    return {
        "scheme": scheme, "tamper": tamper, "booted": booted, "halted_at": halted_at,
        "total_ms": round((time.perf_counter() - t0) * 1000, 2),
        "steps": steps,
        "note": (
            "OS 影像被竄改 1 byte → 簽章驗證失敗 → 信任鏈在此中斷，拒絕開機。"
            if tamper and not booted else
            "每一層都由上一層的金鑰驗證，源頭是燒在 BootROM 的根公鑰（Root of Trust）。"
        ),
    }
