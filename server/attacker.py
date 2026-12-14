"""Attacker simulation.

An AI agent (local open-source LLM served by Ollama on this PC; Muse itself
is a hosted model with no downloadable weights, so a local model plays the
agent) reads the intercepted transcript, explains the weakness and picks a
strategy. The heavy lifting is then done by real tools:

* aesweak : CUDA AES-128 known-plaintext key search on the RTX 4090
* rsa     : Pollard-rho attempt (bounded) + GNFS / Shor complexity estimate
* ecdh    : Pollard-rho discrete-log estimate + Shor estimate
* mlkem   : lattice Core-SVP (BKZ) estimate; job keeps "attacking" so the
            elapsed timer is recorded until the operator stops it
* hybrid  : must defeat both X25519 and ML-KEM

Nothing here touches any system outside this demo: targets are keys this
server generated seconds earlier on the operator's own two machines.
"""
from __future__ import annotations

import asyncio
import json
import math
import multiprocessing
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import ai_cryptanalysis as aic
import attacks_extra as ax
import crypto_proto as cp

OLLAMA = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:7b"

ESTIMATES = {
    "rsa": {
        "classical": "GNFS 一般數域篩法，RSA-2048 約 2^112 等效安全強度；全球算力窮舉分解以百年計",
        "quantum": "Shor 演算法：約需 4,000 個邏輯量子位元（實體約百萬級）即可在小時級分解",
        "verdict": "古典不可行，但量子電腦成熟即全破 — 這正是 Harvest Now, Decrypt Later 的風險",
    },
    "ecdh": {
        "classical": "Pollard rho 解橢圓曲線離散對數約 2^128 次運算，不可行",
        "quantum": "Shor 演算法同樣可解 ECDLP，P-256 約需 2,330 邏輯量子位元",
        "verdict": "古典不可行、量子可破；今日 TLS 大量使用，必須遷移",
    },
    "mlkem": {
        "classical": "最佳已知攻擊為格篩 BKZ/Core-SVP：ML-KEM-768 約 β≈384，約 2^112 次篩運算",
        "quantum": "量子格篩僅有平方級小幅加速（約 2^100），沒有 Shor 式指數破解",
        "verdict": "古典與量子皆不可行 — PQC 的核心優勢",
    },
    "hybrid": {
        "classical": "需同時破 X25519（2^128）與 ML-KEM-768（2^112 格篩）",
        "quantum": "Shor 破 X25519 後仍剩 ML-KEM 格問題，依然不可行",
        "verdict": "任一演算法被破都不失守，過渡期最穩妥",
    },
    "bitcoin": {
        "classical": "secp256k1 ECDLP 以 Pollard rho 約需 2^128 步群運算（與 P-256 同級）",
        "quantum": "Shor 可反推私鑰：約 1,200–1,450 個邏輯量子位元、實體 <50 萬、約 9–23 分鐘（Google Quantum AI 估計）；約 712 萬 BTC（35.4%）的公鑰已因花費／重用／早期輸出而暴露",
        "verdict": "古典安全、量子不安全；未花費且不重用的 Hash160 地址暫多一層雜湊保護，Taproot 公鑰則直接暴露",
    },
    "aes256weak": {
        "classical": "演算法是 AES-256，但金鑰由 32-bit PIN 派生，窮舉空間只有 2^32",
        "quantum": "不需量子，古典 GPU 數秒即破",
        "verdict": "升級演算法救不了弱金鑰 — 熵才是重點",
    },
    "aes256": {
        "classical": "完整隨機 AES-256 窮舉需 2^256 次，宇宙年齡尺度也做不完",
        "quantum": "Grover 平方加速後仍需 2^128 次 — 不可行",
        "verdict": "對稱加密把長度加倍即可量子安全，威脅不在 AES",
    },
    "aesweak": {
        "classical": "金鑰熵僅數十 bit，GPU 平行窮舉即可",
        "quantum": "Grover 還能再減半有效位元數，但古典 GPU 已足夠",
        "verdict": "演算法沒壞、壞在金鑰熵太低 — 弱 PIN/預設密碼是最常見的真實破口",
    },
}


def _ollama_plan(prompt: str) -> str | None:
    body = json.dumps({
        "model": MODEL, "stream": False,
        "prompt": prompt,
        "options": {"temperature": 0.3, "num_predict": 320},
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())["response"].strip()
    except Exception:
        return None


def _pollard_rho_bounded(n: int, seconds: float) -> int | None:
    """Real Pollard rho; hopeless for 2048-bit n, honest for toy sizes."""
    import random
    if n % 2 == 0:
        return 2
    deadline = time.time() + seconds
    rnd = random.Random(42)
    while time.time() < deadline:
        x = rnd.randrange(2, n)
        y, c, d = x, rnd.randrange(1, n), 1
        while d == 1 and time.time() < deadline:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if 1 < d < n:
            return d
    return None


class AttackManager:
    def __init__(self, emit, on_record):
        self.emit = emit            # async fn(event: dict)
        self.on_record = on_record  # fn(record: dict)
        self.task: asyncio.Task | None = None
        self.stop_flag = False
        self.running = False
        self.nonclassical: dict | None = None
        self.ai_strategy: dict = {}
        self.ai_classical: dict | None = None
        self._process_executor: ProcessPoolExecutor | None = None

    async def _say(self, kind: str, **kw):
        await self.emit({"type": kind, **kw})

    def _get_process_executor(self, max_workers: int = 1) -> ProcessPoolExecutor:
        if self._process_executor is None:
            self._process_executor = ProcessPoolExecutor(
                max_workers=max(1, int(max_workers)),
                mp_context=multiprocessing.get_context("spawn"))
        return self._process_executor

    async def _in_process(self, func, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._get_process_executor(1), func, *args)

    async def _one_shot_process(self, func, *args):
        """Run a short startup benchmark in a disposable process so VRAM/RAM is released."""
        loop = asyncio.get_running_loop()
        ex = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"))
        try:
            return await loop.run_in_executor(ex, func, *args)
        finally:
            ex.shutdown(wait=False)

    @staticmethod
    def _cpu_worker_count(mode: str) -> int:
        """Distribute all logical CPUs across the 5 CPU-bound continuous modes,
        reserving 1 logical CPU for the 100%-GPU AES-256 worker."""
        total = max(6, os.cpu_count() or 8)
        avail = max(5, total - 1)
        order = ("rsa", "bitcoin", "ecdh", "mlkem", "hybrid")
        base, rem = divmod(avail, len(order))
        idx = order.index(mode) if mode in order else 0
        return max(1, base + (1 if idx < rem else 0))

    def _shutdown_process_executor(self):
        executor, self._process_executor = self._process_executor, None
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=False)

    async def _chunked_process(self, func, args, total_seconds: float,
                               *, has_found: bool = True,
                               chunk_seconds: float = 15.0):
        """Run bounded worker-process chunks until the time budget ends."""
        total = 0
        first_total = 0
        found = None
        deadline = time.perf_counter() + max(0.0, total_seconds)
        while not self.stop_flag:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            result = await self._in_process(func, *args, min(chunk_seconds, remaining))
            if has_found:
                found, count = result
            else:
                first, count = result
                first_total += first
            total += count
            await self._say("attack_progress", tried=total, total=None,
                            rate=None, elapsed=None)
            if found is not None:
                break
        return found, total, first_total

    async def _chunked_process_parallel(self, func, args_fn, total_seconds: float,
                                        workers: int,
                                        *, has_found: bool = True,
                                        chunk_seconds: float = 15.0):
        """Run `workers` independent processes in parallel to saturate CPU cores."""
        workers = max(1, int(workers))
        self._shutdown_process_executor()
        ex = self._get_process_executor(workers)
        loop = asyncio.get_running_loop()
        total = 0
        first_total = 0
        found = None
        round_idx = 0
        deadline = time.perf_counter() + max(0.0, total_seconds)
        while not self.stop_flag:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            dur = min(chunk_seconds, remaining)
            tasks = [
                loop.run_in_executor(ex, func, *args_fn(w, round_idx), dur)
                for w in range(workers)
            ]
            results = await asyncio.gather(*tasks)
            round_idx += 1
            for result in results:
                if has_found:
                    f, count = result
                    if f is not None and found is None:
                        found = f
                else:
                    first, count = result
                    first_total += first
                total += count
            await self._say("attack_progress", tried=total, total=None,
                            rate=None, elapsed=None)
            if found is not None:
                break
        return found, total, first_total

    async def _gpu_range_search(self, env, key_bytes: int, bits: int):
        """Search a weak-key space in bounded ranges inside a GPU worker."""
        total_space = 1 << bits
        start = 0
        tried_total = 0
        seconds_total = 0.0
        while start < total_space and not self.stop_flag:
            count = min(1 << 30, total_space - start)
            key_hex, tried, sec = await self._in_process(
                ax.gpu_aes_search_range, env["nonce"], env["ct"], key_bytes,
                bits, start, count)
            tried_total += tried
            seconds_total += sec
            await self._say(
                "attack_progress", tried=tried_total, total=total_space,
                rate=tried_total / max(seconds_total, 1e-9), elapsed=None)
            if key_hex is not None:
                return bytes.fromhex(key_hex), tried_total, seconds_total
            start += count
        return None, tried_total, seconds_total

    async def _run_nonclassical(self, mode: str):
        """Run scaled quantum/non-classical demos plus resource estimates.

        This is deliberately separated from breach detection: Shor/Grover/LLL
        are executed only on scaled-down instances, while the real target is
        still judged solely by verified key/plaintext recovery.
        """
        await self._say("attack_status", state="running",
                        msg="非古典評估中：以 CUDA-Q（NVIDIA cuStateVec GPU target）執行縮放版 Shor/Grover 量子電路，"
                            "並做格規約縮放與量子資源估算（不列入攻破）…")
        try:
            self.nonclassical = await self._one_shot_process(ax.nonclassical_assessment, mode)
        except Exception as e:
            self.nonclassical = {"counts_as_breach": False,
                                 "summary": f"非古典評估執行失敗（不影響古典攻擊）：{e}"}
        await self._say("attack_status", state="running",
                        msg=self.nonclassical.get("summary", "非古典評估完成"))

    async def _run_ai_classical(self, ctx: dict):
        """Closed-loop LLM parameter selection + real ML classical cryptanalysis."""
        mode = ctx["mode"]
        ct_hex = ctx["envelope"].get("ct", "")
        await self._say("attack_status", state="running",
                        msg="AI 古典密碼分析中：Qwen 產生閉迴路調參 JSON，並執行神經網路密文區分器／ML 側通道／SALSA ML-LWE 基準…")
        loop = asyncio.get_running_loop()
        try:
            self.ai_strategy = await loop.run_in_executor(
                None, aic.choose_ai_strategy, mode, ctx["transcript"], ct_hex)
        except Exception:
            self.ai_strategy = dict(aic._DEFAULT_STRATEGIES[mode])
            self.ai_strategy["source"] = "fallback"
        try:
            self.ai_classical = await self._one_shot_process(
                ax.ai_classical_worker, mode, ct_hex, self.ai_strategy)
        except Exception as e:
            self.ai_classical = {
                "counts_as_breach": False,
                "strategy": self.ai_strategy,
                "summary": f"AI 古典密碼分析執行失敗（不影響主攻擊）：{e}",
            }
        await self._say("attack_status", state="running",
                        msg=self.ai_classical.get("summary", "AI 古典密碼分析完成"))

    def start(self, ctx: dict) -> bool:
        if self.running:
            return False
        self.stop_flag = False
        self.task = asyncio.create_task(self._run(ctx))
        return True

    def stop(self):
        self.stop_flag = True

    async def _run(self, ctx: dict):
        self.running = True
        mode = ctx["mode"]
        t0 = time.perf_counter()
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": mode,
               "target_seq": ctx["envelope"].get("seq"), "result": "未破解",
               "elapsed_s": 0, "detail": ""}
        try:
            await self._say("attack_status", state="planning",
                            msg="AI 攻擊代理正在分析攔截到的握手與密文…")
            plan = await asyncio.get_event_loop().run_in_executor(
                None, _ollama_plan, self._prompt(ctx))
            rec["ai_model"] = MODEL if plan else "fallback（本機模型未啟動，使用內建分析）"
            await self._say("attack_plan", plan=plan or self._fallback_plan(ctx),
                            model=rec["ai_model"])
            await self._run_ai_classical(ctx)
            if self.ai_classical:
                rec["ai_classical"] = self.ai_classical
            await self._run_nonclassical(mode)
            if self.nonclassical:
                rec["nonclassical"] = self.nonclassical

            handler = {"aesweak": self._atk_aesweak, "bitcoin": self._atk_bitcoin,
                       "aes256weak": self._atk_aes256weak,
                       "aes256": self._atk_aes256, "rsa": self._atk_rsa,
                       "ecdh": self._atk_ecdh, "mlkem": self._atk_lattice,
                       "hybrid": self._atk_hybrid}[mode]
            outcome = await handler(ctx, t0)
            outcome = dict(outcome)
            if self.ai_classical:
                outcome["ai_classical"] = self.ai_classical
                outcome["detail"] = (outcome.get("detail", "") +
                                     "｜" + self.ai_classical.get("summary", ""))
            if self.nonclassical:
                outcome["nonclassical"] = self.nonclassical
                outcome["detail"] = (outcome.get("detail", "") +
                                     "｜" + self.nonclassical.get("summary", ""))
            rec.update(outcome)
        except asyncio.CancelledError:
            rec["detail"] = "攻擊被取消"
        except Exception as e:  # keep the demo alive, but say what happened
            rec["detail"] = f"攻擊執行錯誤：{e}"
            await self._say("attack_status", state="error", msg=str(e))
        finally:
            self._shutdown_process_executor()
        rec["elapsed_s"] = round(time.perf_counter() - t0, 2)
        self.on_record(rec)
        await self._say("attack_done", record=rec)
        self.running = False

    def _prompt(self, ctx: dict) -> str:
        t = ctx["transcript"]
        return (
            "你是一位資安紅隊教學助理。以下是使用者在自己兩台裝置間攔截到的加密通道資料：\n"
            f"模式：{ctx['mode']}；金鑰交換：{t.get('kem')}；對稱加密：{t.get('cipher')}；"
            f"額外資訊：{ {k: v for k, v in t.items() if 'key' not in k and 'pin' not in k} }\n"
            "請用繁體中文、條列、150 字內說明：弱點在哪、你會用什麼古典攻擊與非古典（量子）攻擊、預期結果。"
            "務必依密碼學共識誠實評估：RSA/ECC 怕 Shor 量子演算法；ML-KEM 格密碼目前"
            "沒有已知可行的古典或量子攻擊，只能用指數級格篩逼近，不要宣稱能破解它。"
            "縮放版 Shor/Grover/格規約模擬與量子資源估算不列入攻破，只有還原真實金鑰或明文才算。"
            "不要提供對第三方系統的攻擊步驟，只分析這組教學資料。"
        )

    def _fallback_plan(self, ctx: dict) -> str:
        est = ESTIMATES[ctx["mode"]]
        return (f"（內建分析）弱點評估：{est['verdict']}。策略：先確認演算法與金鑰長度，"
                f"再以已知明文檔頭對密文做驗證式搜尋。古典估計：{est['classical']}；"
                f"量子估計：{est['quantum']}。")

    # ----- concrete attacks -------------------------------------------------

    async def _atk_aesweak(self, ctx, t0) -> dict:
        env = ctx["envelope"]
        bits = ctx["aes_bits"]
        prior_tried = 0
        prior_note = ""
        if self.ai_strategy.get("smart_prior_first", True):
            limit = int(self.ai_strategy.get("prior_candidates", 4096))
            await self._say("attack_status", state="running",
                            msg=f"AI 弱 PIN 先驗排序攻擊：先測試 {limit:,} 組常見／結構化 PIN…")
            prior = await self._in_process(
                ax.ai_pin_prior_worker, env["nonce"], env["ct"], 16, limit)
            prior_tried = prior.get("tried", 0)
            prior_note = prior.get("note", "")
            await self._say("attack_status", state="running", msg=prior_note)
            if prior.get("found_key_hex"):
                key = bytes.fromhex(prior["found_key_hex"])
                plain = cp.decrypt(key, env)
                await self._say("attack_stolen", key=key.hex(), plaintext=plain)
                return {"result": "已破解", "tried": prior_tried,
                        "rate_per_s": round(prior_tried / max(prior.get("seconds", 1e-6), 1e-6)),
                        "recovered_key": key.hex(), "stolen_text": plain.get("text"),
                        "detail": prior_note}
        await self._say("attack_status", state="running",
                        msg=f"RTX 4090 CUDA 窮舉中：搜尋 {bits}-bit 金鑰空間（已知明文檔頭驗證）…")
        key, tried, sec = await self._gpu_range_search(env, 16, bits)
        total_tried = prior_tried + tried
        if key is None:
            return {"result": "未破解", "tried": total_tried,
                    "detail": f"已嘗試 {total_tried:,} 把金鑰仍未找到（可能被中止或熵設定較大）"}
        plain = cp.decrypt(key, env)
        await self._say("attack_stolen", key=key.hex(), plaintext=plain)
        return {"result": "已破解", "tried": total_tried,
                "rate_per_s": round(tried / max(sec, 1e-9)),
                "recovered_key": key.hex(),
                "stolen_text": plain.get("text"),
                "detail": f"{prior_note} GPU 以已知明文窮舉命中金鑰，訊息已被竊取解讀（總計嘗試 {total_tried:,} 把）"}

    async def _atk_bitcoin(self, ctx, t0) -> dict:
        tr = ctx["transcript"]
        comp = bytes.fromhex(tr["pubkey_compressed_hex"])
        p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
        x = int.from_bytes(comp[1:], "big")
        y = pow(x * x * x + 7, (p + 1) // 4, p)
        if (y & 1) != (comp[0] & 1):
            y = p - y
        parts = int(self.ai_strategy.get("walk_partitions", 32))
        seed_off = int(self.ai_strategy.get("seed_offset", 29))
        workers = self._cpu_worker_count("bitcoin")
        await self._say("attack_status", state="running",
                        msg=f"目標 Bitcoin 錢包 {tr.get('btc_address_p2pkh')}：公鑰已公開，"
                            f"以 {workers} 核心平行執行 AI 調優 {parts} 分區 r-adding walk Pollard rho 反推 secp256k1 私鑰至時限…")
        k, steps, _ = await self._chunked_process_parallel(
            ax.ecdlp_rwalk_chunk,
            lambda w, r_idx: ((x, y), "secp256k1", parts, seed_off + w * 1009 + r_idx * 97),
            self._remaining(ctx, t0), workers=workers)
        if k is not None:
            return {"result": "已破解", "tried": steps,
                    "detail": f"secp256k1 私鑰被還原，錢包可被盜：{k}"}
        est = ESTIMATES["bitcoin"]
        return {"result": "未破解", "tried": steps,
                "detail": f"時限內以 {workers} 核心平行執行 AI 調優 {parts} 分區 r-adding walk 持續嘗試 {steps:,} 步仍未反推私鑰。"
                          f"古典：{est['classical']}；量子：{est['quantum']}"}

    async def _atk_aes256weak(self, ctx, t0) -> dict:
        env = ctx["envelope"]
        prior_tried = 0
        prior_note = ""
        if self.ai_strategy.get("smart_prior_first", True):
            limit = int(self.ai_strategy.get("prior_candidates", 4096))
            await self._say("attack_status", state="running",
                            msg=f"AI 弱 PIN 先驗排序攻擊（AES-256）：先測試 {limit:,} 組常見／結構化 PIN…")
            prior = await self._in_process(
                ax.ai_pin_prior_worker, env["nonce"], env["ct"], 32, limit)
            prior_tried = prior.get("tried", 0)
            prior_note = prior.get("note", "")
            await self._say("attack_status", state="running", msg=prior_note)
            if prior.get("found_key_hex"):
                key = bytes.fromhex(prior["found_key_hex"])
                plain = cp.decrypt(key, env)
                await self._say("attack_stolen", key=key.hex(), plaintext=plain)
                return {"result": "已破解", "tried": prior_tried,
                        "rate_per_s": round(prior_tried / max(prior.get("seconds", 1e-6), 1e-6)),
                        "recovered_key": key.hex(), "stolen_text": plain.get("text"),
                        "detail": prior_note}
        await self._say("attack_status", state="running",
                        msg="RTX 4090 CUDA 窮舉中：AES-256 但金鑰來自 32-bit PIN，搜尋 2^32 空間…")
        key, tried, sec = await self._gpu_range_search(env, 32, 32)
        total_tried = prior_tried + tried
        if key is None:
            return {"result": "未破解", "tried": total_tried, "detail": "未找到（可能被中止）"}
        plain = cp.decrypt(key, env)
        await self._say("attack_stolen", key=key.hex(), plaintext=plain)
        return {"result": "已破解", "tried": total_tried,
                "rate_per_s": round(tried / max(sec, 1e-9)),
                "recovered_key": key.hex(), "stolen_text": plain.get("text"),
                "detail": f"{prior_note} AES-256 演算法沒被破，是 32-bit PIN 金鑰空間被窮舉完畢，訊息遭竊取"}

    async def _atk_aes256(self, ctx, t0) -> dict:
        env = ctx["envelope"]
        stride = max(1, int(self.ai_strategy.get("window_stride", 1)))
        await self._say("attack_status", state="running",
                        msg=f"持續以 RTX 4090 對完整 AES-256 金鑰空間窮舉至時限（AI stride={stride}；空間 2^256）…")
        key = None
        tried = 0
        window = 0
        deadline = time.perf_counter() + self._remaining(ctx, t0)
        while not self.stop_flag and time.perf_counter() < deadline:
            base = bytearray(32)
            base[16] = window & 0xFF
            base[17] = (window >> 8) & 0xFF
            base[18] = (window >> 16) & 0xFF
            key_hex, chunk_tried, _sec = await self._in_process(
                ax.gpu_aes256_scan_chunk, env["nonce"], env["ct"], bytes(base).hex())
            tried += chunk_tried
            await self._say("attack_progress", tried=tried, total=None,
                            rate=None, elapsed=None)
            if key_hex is not None:
                key = bytes.fromhex(key_hex)
                break
            window += stride
        if key is not None:
            plain = cp.decrypt(key, env)
            await self._say("attack_stolen", key=key.hex(), plaintext=plain)
            return {"result": "已破解", "tried": tried, "stolen_text": plain.get("text"),
                    "detail": "AES-256 金鑰被窮舉命中"}
        est = ESTIMATES["aes256"]
        return {"result": "未破解", "tried": tried,
                "detail": f"時限內以 GPU 嘗試 {tried:,} 把 AES-256 金鑰（空間 2^256，進度趨近 0）。"
                          f"古典：{est['classical']}；量子：{est['quantum']}"}

    async def _atk_rsa(self, ctx, t0) -> dict:
        n = int(ctx["transcript"]["rsa_modulus_hex"], 16)
        bits = n.bit_length()
        fermat_iters = int(self.ai_strategy.get("fermat_iters", 200000))
        p1_bound = int(self.ai_strategy.get("p1_bound", 50000))
        ecm_b1 = int(self.ai_strategy.get("ecm_b1", 2000))
        rho_batch = int(self.ai_strategy.get("rho_batch", 128))
        rho_c_start = int(self.ai_strategy.get("rho_c_start", 1))
        await self._say("attack_status", state="running",
                        msg=f"對 RSA-{bits} 模數執行 AI 調參分解工具箱（Fermat={fermat_iters:,}, p-1 B={p1_bound:,}, ECM B1={ecm_b1:,}）…")
        rows = await self._one_shot_process(ax.rsa_toolbox, n, fermat_iters, p1_bound, ecm_b1)
        for r in rows:
            await self._say("attack_status", state="running",
                            msg=f"〔{r['method']}〕{r['detail']}（{r['seconds']} 秒）")
            if r["found"]:
                return {"result": "已破解", "detail": f"{r['method']} 分解成功：p={r['found']}"}
        workers = self._cpu_worker_count("rsa")
        await self._say("attack_status", state="running",
                        msg=f"以 {workers} 核心平行執行 AI 調優 Brent Pollard-rho（batch_gcd={rho_batch}）對 RSA-{bits} 模數嘗試至時限為止…")
        f, iters, _ = await self._chunked_process_parallel(
            ax.pollard_rho_brent_chunk,
            lambda w, r_idx: (n, rho_batch, rho_c_start + w * 1009 + r_idx * 97),
            self._remaining(ctx, t0), workers=workers)
        if f:
            return {"result": "已破解", "tried": iters, "detail": f"Brent Pollard-rho 分解成功：p={f}"}
        est = ESTIMATES["rsa"]
        return {"result": "未破解", "tried": iters,
                "detail": f"時限內以 {workers} 核心平行執行 AI 調優 Brent Pollard-rho（batch_gcd={rho_batch}）持續嘗試共 {iters:,} 次迭代仍未分解。"
                          f"古典：{est['classical']}；量子：{est['quantum']}"}

    def _remaining(self, ctx, t0) -> float:
        return max(5.0, ctx.get("max_attack_s", 86400) - (time.perf_counter() - t0))

    def _progress_cb(self, loop):
        def cb(tried, *args):
            asyncio.run_coroutine_threadsafe(self._say(
                "attack_progress", tried=tried, total=None, rate=None,
                elapsed=None), loop)
        return cb

    async def _atk_ecdh(self, ctx, t0) -> dict:
        await self._say("attack_status", state="running",
                        msg="先在縮小版曲線上實際執行 BSGS 離散對數攻擊，驗證方法有效…")
        toy = await self._one_shot_process(ax.ecdlp_toy)
        await self._say("attack_status", state="running",
                        msg=f"〔ECDLP BSGS・{toy['curve']}〕私鑰 k={toy['secret_k']}，"
                            f"還原 k={toy['recovered_k']}（{'成功' if toy['ok'] else '失敗'}，"
                            f"{toy['seconds']} 秒）｜{toy['note']}")
        pub = cp.load_ec_public(ctx["transcript"]["client_public_pem"])
        nums = pub.public_numbers()
        parts = int(self.ai_strategy.get("walk_partitions", 32))
        seed_off = int(self.ai_strategy.get("seed_offset", 17))
        workers = self._cpu_worker_count("ecdh")
        await self._say("attack_status", state="running",
                        msg=f"以 {workers} 核心平行執行 AI 調優 {parts} 分區 r-adding walk Pollard rho 對真實 P-256 公鑰嘗試至時限為止…")
        k, steps, _ = await self._chunked_process_parallel(
            ax.ecdlp_rwalk_chunk,
            lambda w, r_idx: ((nums.x, nums.y), "p256", parts, seed_off + w * 1009 + r_idx * 97),
            self._remaining(ctx, t0), workers=workers)
        if k is not None:
            return {"result": "已破解", "tried": steps, "detail": f"P-256 私鑰被還原：{k}"}
        est = ESTIMATES["ecdh"]
        return {"result": "未破解", "tried": steps,
                "detail": f"縮小版 BSGS 已驗證方法；真實 P-256 於時限內以 {workers} 核心平行執行 AI 調優 {parts} 分區 r-adding walk 持續嘗試共 "
                          f"{steps:,} 步仍未還原（需約 2^128 步）。量子：{est['quantum']}"}

    async def _atk_lattice(self, ctx, t0) -> dict:
        await self._say("attack_status", state="running",
                        msg="先以 fpylll 對縮小版 q-ary 格執行 LLL 規約，展示格攻擊核心子程序…")
        toy = await self._one_shot_process(ax.lattice_toy)
        if toy.get("ok"):
            await self._say("attack_status", state="running",
                            msg=f"〔格規約 LLL・fpylll〕{toy['dim']} 維格（q={toy['q']}）："
                                f"最短向量 {toy['shortest_before']} → {toy['shortest_after']}"
                                f"（{toy['seconds']} 秒）｜{toy['note']}")
        ek = bytes.fromhex(ctx["transcript"].get("mlkem_ek_client_hex", "00" * 32))
        delta = float(self.ai_strategy.get("lll_delta", 0.95))
        dims = list(self.ai_strategy.get("proj_dims", [8, 12, 16, 20, 24]))
        workers = self._cpu_worker_count("mlkem")
        await self._say("attack_status", state="running",
                        msg=f"以 {workers} 核心平行執行 AI 調參隨機化格規約（LLL δ={delta}, dims={dims}）對 ML-KEM 公鑰種子投影嘗試至時限為止…")
        _, cand, rounds = await self._chunked_process_parallel(
            ax.lattice_rounds_tuned_chunk,
            lambda w, r_idx: (ek, delta, dims),
            self._remaining(ctx, t0), workers=workers, has_found=False)
        est = ESTIMATES["mlkem"]
        return {"result": "未破解", "tried": cand,
                "detail": f"時限內以 {workers} 核心平行執行 AI 調參（LLL δ={delta}）完成 {rounds:,} 輪隨機化格規約、檢查 {cand:,} 個候選短向量仍未還原。"
                          f"真實 ML-KEM-768：古典 {est['classical']}；量子 {est['quantum']}"}

    async def _atk_hybrid(self, ctx, t0) -> dict:
        ek = bytes.fromhex(ctx["transcript"].get("mlkem_ek_client_hex", "00" * 32))
        delta = float(self.ai_strategy.get("lll_delta", 0.95))
        dims = list(self.ai_strategy.get("proj_dims", [8, 12, 16, 20, 24]))
        workers = self._cpu_worker_count("hybrid")
        await self._say("attack_status", state="running",
                        msg=f"混合模式須同時破 X25519 與 ML-KEM；以 {workers} 核心平行執行 AI 調參格規約（δ={delta}）嘗試 ML-KEM 部分至時限…")
        _, cand, rounds = await self._chunked_process_parallel(
            ax.lattice_rounds_tuned_chunk,
            lambda w, r_idx: (ek, delta, dims),
            self._remaining(ctx, t0), workers=workers, has_found=False)
        est = ESTIMATES["hybrid"]
        return {"result": "未破解", "tried": cand,
                "detail": f"時限內以 {workers} 核心平行執行 AI 調參（LLL δ={delta}）完成 {rounds:,} 輪格規約、檢查 {cand:,} 個候選向量，ML-KEM 部分未破；"
                          f"且 X25519 亦未破，兩道防線皆在。{est['verdict']}"}

    async def _atk_estimate(self, ctx, t0) -> dict:
        mode = ctx["mode"]
        est = ESTIMATES[mode]
        await self._say("attack_status", state="running",
                        msg=f"AI 代理評估後判定窮舉不可行，改以最佳已知攻擊持續嘗試並計時（{est['classical']}）…")
        await self._monitor(t0, ctx)
        return {"result": "未破解",
                "detail": f"古典：{est['classical']}；量子：{est['quantum']}；結論：{est['verdict']}"}

    async def _monitor(self, t0, ctx):
        """Keep 'attacking' so the UI timer/record shows real elapsed time."""
        max_s = ctx.get("max_attack_s", 86400)
        while not self.stop_flag and time.perf_counter() - t0 < max_s:
            await self._say("attack_progress",
                            elapsed=round(time.perf_counter() - t0, 1),
                            tried=None, total=None, rate=None)
            await asyncio.sleep(1)
