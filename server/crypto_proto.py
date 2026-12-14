"""Shared cryptographic building blocks for the PQC teaching demo.

Design notes
------------
* Every application message is encrypted with AES-GCM. Only the *key
  establishment* differs between modes, which is exactly the part quantum
  computers threaten.
* Plaintexts start with a fixed 16 byte header. A real protocol has known
  structure too (TLS record headers, JSON field names...), and a known
  plaintext is what makes a key-search verifiable.
"""
from __future__ import annotations

import hashlib
import json
import os

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

HEADER = b"PQCDEMO-MSG-v01:"  # exactly 16 known bytes
assert len(HEADER) == 16

MODES = {
    "bitcoin": {
        "name": "Bitcoin secp256k1（ECDSA 簽章／錢包）",
        "family": "classical",
        "kem": "secp256k1 ECDH 派生（示範通訊）＋ ECDSA 簽章認證",
        "cipher": "AES-256-GCM",
        "quantum_safe": False,
        "summary": "比特幣以 secp256k1 的 ECDSA（及 Schnorr/Taproot）保護錢包：安全性等於「無法從公鑰反推私鑰」（ECDLP）。地址用 Hash160 藏公鑰直到花費，但已花費／重用地址與 Taproot 公鑰已暴露，量子電腦成熟後可被 Shor 反推私鑰。",
    },
    "aesweak": {
        "name": "弱 PIN 派生 AES-128（教學弱化）",
        "family": "classical",
        "kem": "出廠 PIN 派生（熵 24–36 bit）",
        "cipher": "AES-128-GCM",
        "quantum_safe": False,
        "summary": "裝置以短 PIN 派生 AES 金鑰。AES 本身沒壞，但金鑰熵太低，GPU 幾秒就能窮舉。",
    },
    "aes256weak": {
        "name": "弱 PIN 派生 AES-256（教學弱化）",
        "family": "classical",
        "kem": "出廠 PIN 派生（熵 32 bit）→ AES-256",
        "cipher": "AES-256-GCM",
        "quantum_safe": True,
        "summary": "演算法升級到 AES-256 也救不了弱金鑰：金鑰由 32-bit PIN 派生時，GPU 幾秒一樣窮舉完。對照組證明問題在金鑰熵。",
    },
    "aes256": {
        "name": "AES-256 完整隨機金鑰（預共享）",
        "family": "classical",
        "kem": "出廠預共享隨機 256-bit 金鑰",
        "cipher": "AES-256-GCM",
        "quantum_safe": True,
        "summary": "金鑰為完整 256-bit 隨機數時，古典窮舉 2^256、Grover 量子搜尋 2^128 皆不可行；對稱加密只需把長度加倍即可抵擋量子。",
    },
    "rsa": {
        "name": "RSA-2048 金鑰傳輸 + AES-128-GCM",
        "family": "classical",
        "kem": "RSA-2048 OAEP 金鑰傳輸",
        "cipher": "AES-128-GCM",
        "quantum_safe": False,
        "summary": "PC 隨機產生 AES 會話金鑰，用 Jetson 的 RSA 公鑰包起來傳送。古典分解 2048-bit 模數不可行，但 Shor 演算法在量子電腦上可多項式時間分解。",
    },
    "ecdh": {
        "name": "ECDH P-256 + AES-256-GCM（今日 TLS 做法）",
        "family": "classical",
        "kem": "ECDH P-256 + HKDF-SHA256",
        "cipher": "AES-256-GCM",
        "quantum_safe": False,
        "summary": "橢圓曲線 Diffie-Hellman 協商共享祕密再 HKDF 派生 AES-256。古典離散對數約 2^128 難度，Shor 可破。",
    },
    "mlkem": {
        "name": "ML-KEM-768 格密碼 + AES-256-GCM（PQC）",
        "family": "pqc",
        "kem": "ML-KEM-768（FIPS 203，Module-LWE）",
        "cipher": "AES-256-GCM",
        "quantum_safe": True,
        "summary": "以格問題 Module-LWE 建立共享祕密。Jetson 端封裝使用 NVIDIA cuPQC 在 Orin GPU 上執行；目前已知最佳攻擊是格篩法（BKZ/Core-SVP），量子也沒有指數加速。",
    },
    "hybrid": {
        "name": "混合 X25519 + ML-KEM-768 + AES-256-GCM",
        "family": "hybrid",
        "kem": "X25519 與 ML-KEM-768 雙共享祕密 HKDF 合併",
        "cipher": "AES-256-GCM",
        "quantum_safe": True,
        "summary": "過渡期推薦做法：傳統與 PQC 任一被破，另一邊仍守住。Google/Cloudflare 的 TLS 混合金鑰交換即採此路線。",
    },
}


def hkdf(secret: bytes, info: bytes, length: int = 32, salt: bytes | None = None) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(secret)


def make_plaintext(sender: str, text: str, seq: int) -> bytes:
    body = json.dumps({"from": sender, "text": text, "seq": seq}, ensure_ascii=False).encode()
    return HEADER + body


def parse_plaintext(pt: bytes) -> dict:
    if not pt.startswith(HEADER):
        raise ValueError("header mismatch")
    return json.loads(pt[len(HEADER):].decode())


def encrypt(key: bytes, sender: str, text: str, seq: int) -> dict:
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, make_plaintext(sender, text, seq), None)
    return {"nonce": nonce.hex(), "ct": ct.hex(), "seq": seq, "sender": sender}


def decrypt(key: bytes, env: dict) -> dict:
    pt = AESGCM(key).decrypt(bytes.fromhex(env["nonce"]), bytes.fromhex(env["ct"]), None)
    return parse_plaintext(pt)


# ----- keypair helpers (PEM / raw hex transport over the control websocket) -----

def rsa_keypair():
    sk = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = sk.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return sk, pem.decode()


def load_rsa_public(pem: str):
    return serialization.load_pem_public_key(pem.encode())


def ec_keypair():
    sk = ec.generate_private_key(ec.SECP256R1())
    pem = sk.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return sk, pem.decode()


def load_ec_public(pem: str):
    return serialization.load_pem_public_key(pem.encode())


def x25519_keypair():
    sk = x25519.X25519PrivateKey.generate()
    raw = sk.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return sk, raw.hex()


def load_x25519_public(raw_hex: str):
    return x25519.X25519PublicKey.from_public_bytes(bytes.fromhex(raw_hex))


def rsa_wrap(pub, data: bytes) -> bytes:
    return pub.encrypt(data, padding.OAEP(
        mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))


def rsa_unwrap(sk, blob: bytes) -> bytes:
    return sk.decrypt(blob, padding.OAEP(
        mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))


def weak_key_from_pin(pin: int) -> bytes:
    """Deliberately weak teaching key: high 64 bits are zero, PIN in low bits."""
    return bytes(8) + pin.to_bytes(8, "big")


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---- Bitcoin helpers: pure-python RIPEMD-160 (OpenSSL 3 lacks it) + Base58Check

_R1 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
       7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
       3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
       1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
       4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13]
_R2 = [5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
       6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
       15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
       8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
       12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11]
_S1 = [11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
       7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
       11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
       11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
       9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6]
_S2 = [8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
       9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
       9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
       15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
       8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11]
_K1 = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
_K2 = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]


def _rol(x, n):
    return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF


def _rf(j, x, y, z):
    if j < 16:
        return x ^ y ^ z
    if j < 32:
        return (x & y) | (~x & z)
    if j < 48:
        return (x | ~y) ^ z
    if j < 64:
        return (x & z) | (y & ~z)
    return x ^ (y | ~z)


def ripemd160(data: bytes) -> bytes:
    msg = bytearray(data)
    ml = len(msg) * 8
    msg.append(0x80)
    while len(msg) % 64 != 56:
        msg.append(0)
    msg += ml.to_bytes(8, "little")
    h = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0]
    for off in range(0, len(msg), 64):
        X = [int.from_bytes(msg[off + 4 * i: off + 4 * i + 4], "little") for i in range(16)]
        A, B, C, D, E = h
        A2, B2, C2, D2, E2 = h
        for j in range(80):
            g = j // 16
            T = (_rol((A + _rf(j, B, C, D) + X[_R1[j]] + _K1[g]) & 0xFFFFFFFF, _S1[j]) + E) & 0xFFFFFFFF
            A, E, D, C, B = E, D, _rol(C, 10), B, T
            T = (_rol((A2 + _rf(79 - j, B2, C2, D2) + X[_R2[j]] + _K2[g]) & 0xFFFFFFFF, _S2[j]) + E2) & 0xFFFFFFFF
            A2, E2, D2, C2, B2 = E2, D2, _rol(C2, 10), B2, T
        T = (h[1] + C + D2) & 0xFFFFFFFF
        h[1] = (h[2] + D + E2) & 0xFFFFFFFF
        h[2] = (h[3] + E + A2) & 0xFFFFFFFF
        h[3] = (h[4] + A + B2) & 0xFFFFFFFF
        h[4] = (h[0] + B + C2) & 0xFFFFFFFF
        h[0] = T
    return b"".join(x.to_bytes(4, "little") for x in h)


_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def base58check(payload: bytes) -> str:
    full = payload + hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    n = int.from_bytes(full, "big")
    s = ""
    while n:
        n, r = divmod(n, 58)
        s = _B58[r] + s
    return "1" * (len(full) - len(full.lstrip(b"\0"))) + s


def btc_address(pubkey_compressed: bytes) -> str:
    """Legacy P2PKH address: Base58Check(0x00 || RIPEMD160(SHA256(pubkey)))."""
    h160 = ripemd160(hashlib.sha256(pubkey_compressed).digest())
    return base58check(b"\x00" + h160)


def secp256k1_keypair():
    sk = ec.generate_private_key(ec.SECP256K1())
    pem = sk.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return sk, pem.decode()


def compressed_pubkey(pub) -> bytes:
    n = pub.public_numbers()
    return (b"\x03" if n.y & 1 else b"\x02") + n.x.to_bytes(32, "big")
