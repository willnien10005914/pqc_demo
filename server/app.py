"""PQC teaching demo server (runs on the PC).

PC (this server, RTX 4090)  <--USB 192.168.55.x-->  Jetson Orin client

* Serves the Traditional-Chinese teaching web UI.
* Holds a control websocket to the Jetson client and performs the selected
  key establishment with it (RSA / ECDH / weak-PIN AES / ML-KEM / hybrid).
* Broadcasts every encrypted envelope to the UI 'attacker' view; the attack
  module only ever receives public transcript data + ciphertext.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from cryptography.hazmat.primitives.asymmetric import ec
from kyber_py.ml_kem import ML_KEM_768

import attacker as atk
import crypto_proto as cp
import rot

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(HERE, "records.jsonl")

app = FastAPI(title="PQC 教學示範")
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


# ---------------------------------------------------------------- state ----

class State:
    def __init__(self):
        self.client: WebSocket | None = None
        self.client_info: dict = {}
        self.uis: set[WebSocket] = set()
        self.rpc: dict[str, asyncio.Future] = {}
        self.session: dict | None = None  # {mode, keys{}, transcript, aes_bits}
        self.seq = {"PC": 0, "Jetson": 0}
        self.last_envelope: dict | None = None
        self.attack_records: list[dict] = []
        self.load_records()

    def load_records(self):
        if os.path.exists(RECORDS):
            with open(RECORDS, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("kind") == "attack":
                        self.attack_records.append(r["record"])

    def append_record(self, kind: str, data: dict):
        with open(RECORDS, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "record": data}, ensure_ascii=False) + "\n")
        if kind == "attack":
            self.attack_records.append(data)


S = State()


async def ui_send(obj: dict):
    dead = []
    for ws in S.uis:
        try:
            await ws.send_json(obj)
        except Exception:
            dead.append(ws)
    for ws in dead:
        S.uis.discard(ws)


async def emit_attack(event: dict):
    await ui_send(event)


def on_attack_record(rec: dict):
    S.append_record("attack", rec)
    asyncio.create_task(ui_send({"type": "records", "records": S.attack_records}))


ATTACK = atk.AttackManager(emit_attack, on_attack_record)

REPORT = os.path.join(HERE, "automation_report.json")


class Automation:
    """Run every mode end-to-end, attack each intercepted message in
    parallel, and record breach / defended outcomes with wall-clock times.

    Rule: an attack that has not succeeded within `cap_s` seconds
    (default 86400 s = 24 hours) is recorded as an attack failure, i.e. the
    channel successfully defended. Scaled non-classical simulations and
    quantum resource estimates are reported separately and never count as
    a breach.
    """

    def __init__(self):
        self.running = False
        self.cap_s = 86400
        self.started_at: str | None = None
        self.results: list[dict] = []
        self.live: dict[str, dict] = {}
        self.task: asyncio.Task | None = None

    def start(self, cap_s: int) -> bool:
        if self.running:
            return False
        self.task = asyncio.create_task(self._run(int(cap_s)))
        return True

    async def _emit(self, mode: str, event: dict):
        await ui_send({"type": "automation_attack", "mode": mode, "event": event})
        st = self.live.setdefault(mode, {"mode": mode, "state": "攻擊中"})
        if event.get("type") == "attack_progress":
            st["elapsed"] = event.get("elapsed")
            st["tried"] = event.get("tried")
        elif event.get("type") == "attack_status":
            st["state"] = event.get("msg", st["state"])
        await ui_send({"type": "automation_live", "live": list(self.live.values())})

    CATEGORY = {
        "bitcoin": ("傳統（非 PQC）", "classical"),
        "aesweak": ("傳統（非 PQC）", "classical"),
        "aes256weak": ("抗量子（對稱，非 PQC）", "sym"),
        "aes256": ("抗量子（對稱，非 PQC）", "sym"),
        "rsa": ("傳統（非 PQC）", "classical"),
        "ecdh": ("傳統（非 PQC）", "classical"),
        "mlkem": ("PQC（FIPS 203）", "pqc"),
        "hybrid": ("混合（傳統＋PQC）", "hybrid"),
    }

    METHOD = {
        "bitcoin": "AI 閉迴路調參（32 分區 r-adding walk Pollard rho）＋ Gohr 神經區分器＋ ML 側通道；非古典：CUDA-Q GPU Shor",
        "aesweak": "AI 弱 PIN 先驗排序 ＋ RTX 4090 CUDA 已知明文窮舉 ＋ Gohr/ML 側通道；非古典：CUDA-Q GPU Grover",
        "aes256weak": "AI 弱 PIN 先驗排序 ＋ RTX 4090 CUDA 已知明文窮舉（32-bit PIN）＋ Gohr/ML 側通道；非古典：CUDA-Q GPU Grover",
        "aes256": "Gohr 式神經網路密文區分器 ＋ ML 側通道示範 ＋ RTX 4090 CUDA 2^256 掃描；非古典：CUDA-Q GPU Grover",
        "rsa": "AI 閉迴路調參分解工具箱 ＋ Brent 批次 GCD Pollard-rho ＋ Gohr/ML 側通道；非古典：CUDA-Q GPU Shor",
        "ecdh": "AI 閉迴路調參（r-adding walk Pollard rho）＋ Gohr 神經區分器＋ ML 側通道；非古典：CUDA-Q GPU Shor",
        "mlkem": "SALSA 式 ML-LWE 基準 ＋ AI 調參 fpylll LLL 投影格規約；非古典：量子格篩估算＋格維度縮放",
        "hybrid": "SALSA 式 ML-LWE ＋ AI 調參格規約（ML-KEM）＋ X25519 雙防線；非古典：CUDA-Q Shor＋量子格篩估算",
    }
    RATING = {
        "bitcoin": ("古典安全／量子不安全", "ECDLP 古典需 2^128；Shor 可反推已暴露公鑰的私鑰（約 35% BTC 公鑰已暴露）"),
        "aesweak": ("不安全", "金鑰熵過低，可即時破解"),
        "aes256weak": ("不安全", "換成 AES-256 也救不了 32-bit PIN，熵才是重點"),
        "aes256": ("量子安全", "完整 256-bit 隨機金鑰，古典 2^256／Grover 2^128 皆不可行"),
        "rsa": ("古典安全／量子不安全", "古典不可行，但 Shor 可破，有先存後解風險"),
        "ecdh": ("古典安全／量子不安全", "同 RSA，今日 TLS 必須遷移"),
        "mlkem": ("量子安全（建議）", "古典與量子估計皆不可行"),
        "hybrid": ("量子安全（最穩妥）", "任一演算法被破仍有另一道防線"),
    }

    def _collect(self, mode: str, started: float, rec: dict):
        breached = rec.get("result") == "已破解"
        elapsed = rec.get("elapsed_s", round(time.perf_counter() - started, 2))
        est = atk.ESTIMATES[mode]
        rating, rating_note = self.RATING[mode]
        category, category_class = self.CATEGORY[mode]
        row = {
            "mode": mode,
            "mode_name": cp.MODES[mode]["name"],
            "category": category,
            "category_class": category_class,
            "is_pqc": category_class in ("pqc", "hybrid"),
            "quantum_safe": cp.MODES[mode]["quantum_safe"],
            "attack_method": self.METHOD[mode],
            "classical_estimate": est["classical"],
            "quantum_estimate": est["quantum"],
            "verdict": est["verdict"],
            "rating": rating,
            "rating_note": rating_note,
            "outcome": "被攻破" if breached else "防守成功",
            "attack_result": rec.get("result"),
            "started_at": rec.get("time"),
            "ended_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_s": elapsed,
            "breach_hour": (int(elapsed // 3600) + 1) if breached else None,
            "survived_hours": round(elapsed / 3600, 3),
            "cap_s": self.cap_s,
            "timeout_rule": (f"超過 {self.cap_s} 秒未破解，判定攻擊失敗"
                             if not breached and elapsed >= self.cap_s - 1 else ""),
            "tried": rec.get("tried"),
            "rate_per_s": rec.get("rate_per_s"),
            "stolen_text": rec.get("stolen_text"),
            "ai_classical": rec.get("ai_classical"),
            "nonclassical": rec.get("nonclassical"),
            "detail": rec.get("detail", ""),
        }
        self.results.append(row)
        S.append_record("automation_attack", row)
        asyncio.create_task(ui_send({"type": "automation_result", "row": row}))

    async def _run(self, cap_s: int):
        self.running = True
        self.cap_s = cap_s
        self.results = []
        self.live = {}
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        await ui_send({"type": "automation_status", "running": True,
                       "cap_s": cap_s, "started_at": self.started_at})
        try:
            snapshots = []
            for mode in cp.MODES:
                await establish(mode, 32)
                await send_message("p2j", f"自動化模擬機密訊息（{cp.MODES[mode]['name']}）")
                snapshots.append({
                    "mode": mode, "envelope": dict(S.last_envelope),
                    "transcript": dict(S.session["transcript"]),
                    "aes_bits": S.session["aes_bits"],
                    "max_attack_s": cap_s,
                })
                self.live[mode] = {"mode": mode, "state": "已攔截密文，等待攻擊"}
            await ui_send({"type": "automation_live", "live": list(self.live.values())})

            jobs = []
            for snap in snapshots:
                mode = snap["mode"]
                started = time.perf_counter()
                mgr = atk.AttackManager(
                    lambda ev, m=mode: self._emit(m, ev),
                    lambda rec, m=mode, t=started: self._collect(m, t, rec))
                mgr.start(snap)
                jobs.append(mgr)
            hourly = asyncio.create_task(self._hourly())
            try:
                while any(m.running or (m.task is not None and not m.task.done())
                          for m in jobs):
                    await asyncio.sleep(2)
            finally:
                hourly.cancel()
        except Exception:
            import traceback
            traceback.print_exc()
            await ui_send({"type": "error", "msg": "自動化執行錯誤，請看伺服器日誌"})
        finally:
            self.running = False
            report = self.report()
            with open(REPORT, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            S.append_record("automation_report", report["stats"])
            await ui_send({"type": "automation_done", "report": report})

    async def _hourly(self):
        h = 0
        while True:
            await asyncio.sleep(3600)
            h += 1
            snap = {"hour": h, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "live": list(self.live.values()),
                    "finished": list(self.results)}
            S.append_record("automation_hourly", snap)
            await ui_send({"type": "automation_hourly", "snapshot": snap})

    def report(self) -> dict:
        res = sorted(self.results, key=lambda r: r["mode"])
        breached = [r for r in res if r["outcome"] == "被攻破"]
        defended = [r for r in res if r["outcome"] == "防守成功"]
        stats = {
            "total_modes": len(res),
            "breached_count": len(breached),
            "defended_count": len(defended),
            "breach_rate_pct": round(100 * len(breached) / len(res), 1) if res else 0,
            "defense_rate_pct": round(100 * len(defended) / len(res), 1) if res else 0,
            "avg_breach_s": (round(sum(r["elapsed_s"] for r in breached) / len(breached), 2)
                             if breached else None),
            "fastest_breach_s": min((r["elapsed_s"] for r in breached), default=None),
            "avg_defense_s": (round(sum(r["elapsed_s"] for r in defended) / len(defended), 2)
                              if defended else None),
            "cap_s": self.cap_s,
            "started_at": self.started_at,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        ranked = sorted(breached, key=lambda r: r["elapsed_s"]) + \
            sorted(defended, key=lambda r: -r["elapsed_s"])
        for i, r in enumerate(ranked, start=1):
            r["rank"] = i
        analysis = []
        if breached:
            b = min(breached, key=lambda r: r["elapsed_s"])
            analysis.append(
                f"最快被破：{b['mode_name']}，於第 {b.get('breach_hour')} 小時內（{b['elapsed_s']} 秒，嘗試 {b.get('tried') or 0:,} 次）。"
                f"破法：{b['attack_method']}。主因：{b['rating_note']}。")
        if defended:
            names = "、".join(r["mode_name"] for r in defended)
            analysis.append(
                f"防守成功 {len(defended)} 種（{names}）：在 {self.cap_s} 秒上限內皆未還原金鑰或明文，"
                f"紀錄含各自總嘗試次數。")
        q_risk = [r["mode_name"] for r in res
                  if not r["quantum_safe"] and r["outcome"] == "防守成功"]
        if q_risk:
            analysis.append(
                f"量子風險提醒：{'、'.join(q_risk)} 雖在本輪古典攻擊下防守成功，但 Shor 演算法"
                f"在量子電腦成熟後可破解，且攔截的密文可被先存後解（Harvest Now, Decrypt Later），"
                f"長壽命裝置仍應視為不安全。")
        q_safe = [r["mode_name"] for r in res if r["quantum_safe"]]
        if q_safe:
            analysis.append(
                f"量子安全：{'、'.join(q_safe)} 在古典與量子最佳已知攻擊估計下皆不可行，"
                f"是本輪唯一可長期採用的防線。")
        analysis.append(
            "AI 古典密碼分析：本輪將 Qwen 改為閉迴路 JSON 調參代理（控制 RSA Brent 批次 GCD、ECDLP r-adding walk、"
            "弱 PIN 先驗排序與 LLL δ），並實測 Gohr 式神經網路密文區分器、ML 側通道功耗剖析與 SALSA 式 ML-LWE；"
            "證實 AI 可破解『弱金鑰分布／弱古典結構／無遮罩側通道實作』並優化常數速度，但無法繞過標準 RSA/ECC/AES-256/ML-KEM 的數學複雜度。")
        analysis.append(
            "非古典評估：本輪另執行縮放版 Shor 週期尋找、Grover 搜尋與格維度 LLL 縮放模擬，"
            "並附量子資源門檻估算；這些只證明攻擊方法與 scaling 方向，不列入攻破。"
            "攻破仍僅以還原真實金鑰／明文、私鑰或 RSA 因數並通過驗證為準。")
        analysis.append(
            "建議：新系統採混合 X25519＋ML-KEM 過渡、最終走向純 PQC；對稱加密用 AES-256；"
            "杜絕短 PIN／預設口令派生金鑰，並盤點產品密碼使用（CBOM）規劃遷移。")
        return {"stats": stats, "results": ranked, "analysis": analysis}


AUTO = Automation()


async def rpc(action: str, payload: dict | None = None, timeout: float = 120) -> dict:
    if S.client is None:
        raise RuntimeError("Jetson 用戶端尚未連線")
    rid = uuid.uuid4().hex
    fut = asyncio.get_event_loop().create_future()
    S.rpc[rid] = fut
    await S.client.send_json({"type": "rpc", "id": rid, "action": action,
                              "payload": payload or {}})
    try:
        return await asyncio.wait_for(fut, timeout)
    finally:
        S.rpc.pop(rid, None)


# ------------------------------------------------------------- handshake ----

async def establish(mode: str, aes_bits: int) -> dict:
    if mode not in cp.MODES:
        raise RuntimeError(f"未知模式 {mode}")
    info = cp.MODES[mode]
    tr = {"kem": info["kem"], "cipher": info["cipher"], "mode_name": info["name"]}
    keys: dict[str, bytes] = {}

    if mode == "rsa":
        r = await rpc("rsa_keygen")
        pub = cp.load_rsa_public(r["public_pem"])
        tr["rsa_modulus_hex"] = r["modulus_hex"]
        tr["rsa_bits"] = int(r["modulus_hex"], 16).bit_length()
        tr["public_key_pem"] = r["public_pem"]
        k_p2j, k_j2p = os.urandom(16), os.urandom(16)
        wrapped = cp.rsa_wrap(pub, k_p2j + k_j2p)
        await rpc("rsa_unwrap", {"wrapped_hex": wrapped.hex()})
        tr["wrapped_key_bytes"] = len(wrapped)
        keys = {"p2j": k_p2j, "j2p": k_j2p}

    elif mode == "ecdh":
        sk, pem = cp.ec_keypair()
        r = await rpc("ecdh_keygen", {"server_public_pem": pem})
        shared = sk.exchange(ec.ECDH(), cp.load_ec_public(r["public_pem"]))
        keys = {"p2j": cp.hkdf(shared, b"pqc-demo ecdh p2j"),
                "j2p": cp.hkdf(shared, b"pqc-demo ecdh j2p")}
        tr["curve"] = "NIST P-256"
        tr["public_key_bytes"] = 65
        tr["client_public_pem"] = r["public_pem"]
        tr["server_public_pem"] = pem

    elif mode == "aesweak":
        pin = int.from_bytes(os.urandom(8), "big") & ((1 << aes_bits) - 1)
        await rpc("aesweak_set", {"pin": pin, "bits": aes_bits})
        keys = {"p2j": cp.weak_key_from_pin(pin), "j2p": cp.weak_key_from_pin(pin)}
        tr["aes_bits"] = aes_bits
        tr["pin_note"] = "PIN 由出廠預置（模擬帶外配對，未在傳輸線上出現）"

    elif mode == "bitcoin":
        sk, pem = cp.secp256k1_keypair()
        challenge = os.urandom(32)
        r = await rpc("btc_keygen", {"server_public_pem": pem,
                                     "challenge_hex": challenge.hex()})
        pub = cp.load_ec_public(r["public_pem"])
        try:
            pub.verify(bytes.fromhex(r["signature_hex"]), challenge,
                       ec.ECDSA(cp.hashes.SHA256()))
            sig_ok = True
        except Exception:
            sig_ok = False
        shared = sk.exchange(ec.ECDH(), pub)
        keys = {"p2j": cp.hkdf(shared, b"pqc-demo btc p2j"),
                "j2p": cp.hkdf(shared, b"pqc-demo btc j2p")}
        comp = bytes.fromhex(r["pubkey_compressed_hex"])
        tr.update({"curve": "secp256k1（Bitcoin）",
                   "btc_address_p2pkh": cp.btc_address(comp),
                   "pubkey_compressed_hex": r["pubkey_compressed_hex"],
                   "client_public_pem": r["public_pem"],
                   "ecdsa_signature_ok": sig_ok,
                   "note": "Bitcoin 本身是簽章系統：私鑰不可反推、簽章不可偽造即安全；"
                           "地址以 Hash160 藏公鑰，花費／重用後公鑰暴露"})

    elif mode == "aes256weak":
        pin = int.from_bytes(os.urandom(8), "big") & ((1 << 32) - 1)
        await rpc("aesweak_set", {"pin": pin, "bits": 32, "key_bytes": 32})
        k = bytes(24) + pin.to_bytes(8, "big")
        keys = {"p2j": k, "j2p": k}
        tr["aes_bits"] = 32
        tr["pin_note"] = "PIN 由出廠預置（模擬帶外配對，未在傳輸線上出現）"

    elif mode == "aes256":
        k = os.urandom(32)
        await rpc("psk_set", {"key_hex": k.hex()})
        keys = {"p2j": k, "j2p": k}
        tr["key_note"] = "256-bit 隨機金鑰由出廠預共享（模擬帶外配對，未在傳輸線上出現）"

    elif mode in ("mlkem", "hybrid"):
        x_shared = b""
        if mode == "hybrid":
            xsk, xpub_hex = cp.x25519_keypair()
            r = await rpc("x25519_keygen", {"server_public_hex": xpub_hex})
            x_shared = xsk.exchange(cp.load_x25519_public(r["public_hex"]))
            tr["x25519_public_bytes"] = 32
        ek_s, dk_s = ML_KEM_768.keygen()
        r = await rpc("kem_keygen")
        ek_c = bytes.fromhex(r["ek_hex"])
        ss1, ct1 = ML_KEM_768.encaps(ek_c)          # PC -> Jetson secret
        r2 = await rpc("kem_round", {"ct_hex": ct1.hex(), "ek_server_hex": ek_s.hex(),
                                     "hybrid": mode == "hybrid"})
        ss2 = ML_KEM_768.decaps(dk_s, bytes.fromhex(r2["ct_hex"]))  # Jetson -> PC
        keys = {"p2j": cp.hkdf(ss1 + x_shared, b"pqc-demo mlkem p2j"),
                "j2p": cp.hkdf(ss2 + x_shared, b"pqc-demo mlkem j2p")}
        tr.update({"mlkem_ek_client_hex": ek_c.hex(), "mlkem_ek_server_hex": ek_s.hex(),
                   "mlkem_public_key_bytes": len(ek_c), "mlkem_ciphertext_bytes": len(ct1),
                   "jetson_encaps_engine": r2.get("engine", "kyber-py (CPU)"),
                   "jetson_encaps_ms": r2.get("encaps_ms")})

    S.session = {"mode": mode, "keys": keys, "transcript": tr, "aes_bits": aes_bits,
                 "established_at": time.strftime("%H:%M:%S")}
    return tr


# -------------------------------------------------------------- messages ----

async def send_message(direction: str, text: str) -> None:
    if S.session is None:
        raise RuntimeError("尚未建立安全通道，請先選擇模式並建立連線")
    mode = S.session["mode"]
    if direction == "p2j":
        S.seq["PC"] += 1
        env = cp.encrypt(S.session["keys"]["p2j"], "PC", text, S.seq["PC"])
        env.update({"mode": mode, "direction": "PC → Jetson"})
        ack = await rpc("deliver", {"envelope": env})
        S.last_envelope = env
        await ui_send({"type": "envelope", "envelope": env})
        await ui_send({"type": "delivered", "direction": "p2j",
                       "ok": ack.get("ok", False), "text": ack.get("text"),
                       "device": ack.get("device", "Jetson")})
    else:
        S.seq["Jetson"] += 1
        r = await rpc("compose", {"text": text, "seq": S.seq["Jetson"]})
        env = r["envelope"]
        env.update({"mode": mode, "direction": "Jetson → PC"})
        plain = cp.decrypt(S.session["keys"]["j2p"], env)
        S.last_envelope = env
        await ui_send({"type": "envelope", "envelope": env})
        await ui_send({"type": "delivered", "direction": "j2p", "ok": True,
                       "text": plain.get("text"), "device": "PC"})
    S.append_record("message", {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": mode,
        "direction": direction, "text": text,
        "ct_preview": env["ct"][:32] + "…"})


# ----------------------------------------------------------------- websockets

@app.websocket("/ws/client")
async def ws_client(ws: WebSocket):
    await ws.accept()
    S.client = ws
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "hello":
                S.client_info = msg.get("info", {})
                await ui_send({"type": "client_status", "connected": True,
                               "info": S.client_info})
            elif msg.get("type") == "rpc_result":
                fut = S.rpc.get(msg.get("id"))
                if fut and not fut.done():
                    if msg.get("ok", True):
                        fut.set_result(msg.get("payload", {}))
                    else:
                        fut.set_exception(RuntimeError(msg.get("error", "client rpc failed")))
    except WebSocketDisconnect:
        pass
    finally:
        if S.client is ws:
            S.client = None
        await ui_send({"type": "client_status", "connected": False, "info": {}})


@app.websocket("/ws/ui")
async def ws_ui(ws: WebSocket):
    await ws.accept()
    S.uis.add(ws)
    await ws.send_json({"type": "client_status", "connected": S.client is not None,
                        "info": S.client_info})
    await ws.send_json({"type": "records", "records": S.attack_records})
    if os.path.exists(REPORT):
        with open(REPORT, encoding="utf-8") as f:
            await ws.send_json({"type": "automation_done", "report": json.load(f)})
    if S.session:
        await ws.send_json({"type": "session", "mode": S.session["mode"],
                            "transcript": S.session["transcript"]})
    try:
        while True:
            msg = await ws.receive_json()
            try:
                await handle_ui(msg)
            except Exception as e:
                await ws.send_json({"type": "error", "msg": str(e)})
    except WebSocketDisconnect:
        S.uis.discard(ws)


async def handle_ui(msg: dict):
    t = msg.get("type")
    if t == "establish":
        tr = await establish(msg["mode"], int(msg.get("aes_bits", 32)))
        await ui_send({"type": "session", "mode": msg["mode"], "transcript": tr})
    elif t == "send_message":
        await send_message(msg.get("direction", "p2j"), msg.get("text", ""))
    elif t == "attack_start":
        if S.session is None or S.last_envelope is None:
            raise RuntimeError("尚無可攻擊的攔截訊息，請先建立通道並傳送一則訊息")
        ctx = {"mode": S.session["mode"], "envelope": S.last_envelope,
               "transcript": S.session["transcript"],
               "aes_bits": S.session["aes_bits"],
               "max_attack_s": int(msg.get("max_attack_s", 86400))}
        if not ATTACK.start(ctx):
            raise RuntimeError("攻擊已在進行中")
    elif t == "attack_stop":
        ATTACK.stop()
    elif t == "automation_start":
        if not AUTO.start(int(msg.get("cap_s", 86400))):
            raise RuntimeError("自動化模擬已在進行中")
    elif t == "rot_run":
        report = await asyncio.get_event_loop().run_in_executor(
            None, lambda: rot.run_chain(msg.get("scheme", "classical"),
                                        bool(msg.get("tamper", False))))
        S.append_record("rot", report)
        await ui_send({"type": "rot_result", "report": report})


@app.get("/api/automation")
async def automation_status():
    report = None
    if os.path.exists(REPORT):
        with open(REPORT, encoding="utf-8") as f:
            report = json.load(f)
    return {"running": AUTO.running, "cap_s": AUTO.cap_s,
            "started_at": AUTO.started_at, "live": list(AUTO.live.values()),
            "results_so_far": AUTO.results, "last_report": report}


@app.get("/api/status")
async def status():
    return {"client_connected": S.client is not None, "client_info": S.client_info,
            "session_mode": S.session["mode"] if S.session else None,
            "attack_records": len(S.attack_records)}
