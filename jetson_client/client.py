"""Jetson Orin client for the PQC teaching demo.

Connects to the PC server over the USB-C link (192.168.55.x), performs the
selected key establishment, and exchanges AES-GCM encrypted messages.
ML-KEM encapsulation towards the PC runs on the Orin GPU through NVIDIA
cuPQC when the compiled helper is present, falling back to kyber-py (CPU).
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time

import websockets
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from kyber_py.ml_kem import ML_KEM_768

SERVER = os.environ.get("PQC_SERVER", "ws://192.168.55.100:8770/ws/client")
HERE = os.path.dirname(os.path.abspath(__file__))
GPU_BIN = os.path.join(HERE, "cupqc", "cupqc_mlkem")
HEADER = b"PQCDEMO-MSG-v01:"


def hkdf(secret: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(secret)


def gpu_encaps(ek: bytes):
    """Run cuPQC ML-KEM-768 encapsulation on the Orin GPU. Returns (ct, ss, ms)."""
    out = subprocess.run([GPU_BIN, "encaps", ek.hex()],
                         capture_output=True, text=True, timeout=120)
    r = json.loads(out.stdout.strip().splitlines()[-1])
    if "ct" not in r:
        raise RuntimeError(r.get("error", out.stderr[-300:]))
    return bytes.fromhex(r["ct"]), bytes.fromhex(r["ss"]), r.get("encaps_ms")


class Client:
    def __init__(self):
        self.keys: dict[str, bytes] = {}
        self.rsa_sk = None
        self.kem_dk = None
        self.x_shared = b""

    # -- RPC actions ---------------------------------------------------------
    def rsa_keygen(self, p):
        self.rsa_sk = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pub = self.rsa_sk.public_key()
        pem = pub.public_bytes(serialization.Encoding.PEM,
                               serialization.PublicFormat.SubjectPublicKeyInfo).decode()
        return {"public_pem": pem, "modulus_hex": format(pub.public_numbers().n, "x")}

    def rsa_unwrap(self, p):
        blob = self.rsa_sk.decrypt(bytes.fromhex(p["wrapped_hex"]), padding.OAEP(
            mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
        self.keys = {"p2j": blob[:16], "j2p": blob[16:32]}
        return {"ok": True}

    def ecdh_keygen(self, p):
        sk = ec.generate_private_key(ec.SECP256R1())
        server_pub = serialization.load_pem_public_key(p["server_public_pem"].encode())
        shared = sk.exchange(ec.ECDH(), server_pub)
        self.keys = {"p2j": hkdf(shared, b"pqc-demo ecdh p2j"),
                     "j2p": hkdf(shared, b"pqc-demo ecdh j2p")}
        pem = sk.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo).decode()
        return {"public_pem": pem}

    def aesweak_set(self, p):
        kb = int(p.get("key_bytes", 16))
        key = bytes(kb - 8) + int(p["pin"]).to_bytes(8, "big")
        self.keys = {"p2j": key, "j2p": key}
        return {"ok": True}

    def psk_set(self, p):
        key = bytes.fromhex(p["key_hex"])
        self.keys = {"p2j": key, "j2p": key}
        return {"ok": True}

    def x25519_keygen(self, p):
        sk = x25519.X25519PrivateKey.generate()
        server_pub = x25519.X25519PublicKey.from_public_bytes(
            bytes.fromhex(p["server_public_hex"]))
        self.x_shared = sk.exchange(server_pub)
        raw = sk.public_key().public_bytes(serialization.Encoding.Raw,
                                           serialization.PublicFormat.Raw)
        return {"public_hex": raw.hex()}

    def btc_keygen(self, p):
        # Bitcoin wallet: secp256k1 keypair, ECDH for the demo channel, and an
        # ECDSA signature over the server's challenge to prove key ownership.
        sk = ec.generate_private_key(ec.SECP256K1())
        server_pub = serialization.load_pem_public_key(p["server_public_pem"].encode())
        shared = sk.exchange(ec.ECDH(), server_pub)
        self.keys = {"p2j": hkdf(shared, b"pqc-demo btc p2j"),
                     "j2p": hkdf(shared, b"pqc-demo btc j2p")}
        sig = sk.sign(bytes.fromhex(p["challenge_hex"]), ec.ECDSA(hashes.SHA256()))
        pub = sk.public_key()
        n = pub.public_numbers()
        comp = (b"\x03" if n.y & 1 else b"\x02") + n.x.to_bytes(32, "big")
        pem = pub.public_bytes(serialization.Encoding.PEM,
                               serialization.PublicFormat.SubjectPublicKeyInfo).decode()
        return {"public_pem": pem, "pubkey_compressed_hex": comp.hex(),
                "signature_hex": sig.hex()}

    def kem_keygen(self, p):
        ek, self.kem_dk = ML_KEM_768.keygen()
        return {"ek_hex": ek.hex()}

    def kem_round(self, p):
        ss1 = ML_KEM_768.decaps(self.kem_dk, bytes.fromhex(p["ct_hex"]))
        ek_server = bytes.fromhex(p["ek_server_hex"])
        engine, ms = "kyber-py (CPU)", None
        try:
            ct2, ss2, ms = gpu_encaps(ek_server)
            engine = "cuPQC ML-KEM-768 (Jetson GPU)"
        except Exception as e:
            print(f"[client] GPU encaps unavailable ({e}); CPU fallback", flush=True)
            ss2, ct2 = ML_KEM_768.encaps(ek_server)
        x = self.x_shared if p.get("hybrid") else b""
        self.keys = {"p2j": hkdf(ss1 + x, b"pqc-demo mlkem p2j"),
                     "j2p": hkdf(ss2 + x, b"pqc-demo mlkem j2p")}
        return {"ct_hex": ct2.hex(), "engine": engine, "encaps_ms": ms}

    # -- messages ------------------------------------------------------------
    def deliver(self, p):
        env = p["envelope"]
        pt = AESGCM(self.keys["p2j"]).decrypt(
            bytes.fromhex(env["nonce"]), bytes.fromhex(env["ct"]), None)
        if not pt.startswith(HEADER):
            raise ValueError("header mismatch")
        data = json.loads(pt[len(HEADER):].decode())
        print(f"[Jetson 收到] {data['text']}", flush=True)
        return {"ok": True, "text": data["text"], "device": "Jetson Orin"}

    def compose(self, p):
        body = json.dumps({"from": "Jetson", "text": p["text"], "seq": p["seq"]},
                          ensure_ascii=False).encode()
        nonce = os.urandom(12)
        ct = AESGCM(self.keys["j2p"]).encrypt(nonce, HEADER + body, None)
        return {"envelope": {"nonce": nonce.hex(), "ct": ct.hex(),
                             "seq": p["seq"], "sender": "Jetson"}}

    async def handle_rpc(self, ws, msg):
        action = msg["action"]
        try:
            fn = getattr(self, action)
            payload = fn(msg.get("payload", {}))
            await ws.send(json.dumps({"type": "rpc_result", "id": msg["id"],
                                      "ok": True, "payload": payload}))
        except Exception as e:
            await ws.send(json.dumps({"type": "rpc_result", "id": msg["id"],
                                      "ok": False, "error": str(e)}))


async def main():
    cli = Client()
    while True:
        try:
            async with websockets.connect(SERVER, max_size=8 * 1024 * 1024) as ws:
                gpu = os.path.exists(GPU_BIN)
                await ws.send(json.dumps({"type": "hello", "info": {
                    "device": "Jetson Orin Nano", "ip": "192.168.55.1",
                    "cupqc_gpu": gpu}}))
                print(f"[client] connected to {SERVER}, cuPQC GPU helper: {gpu}",
                      flush=True)
                async for raw in ws:
                    msg = json.loads(raw)
                    if msg.get("type") == "rpc":
                        await cli.handle_rpc(ws, msg)
        except Exception as e:
            print(f"[client] disconnected ({e}); retry in 3s", flush=True)
            await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(main())
