# 後量子密碼學（PQC）教學示範：PC（RTX 4090）× Jetson Orin

一套跑在自己兩台裝置上的教學示範。PC（伺服器，RTX 4090）與 Jetson Orin Nano
（用戶端）透過 USB Type-C（192.168.55.1）互傳加密訊息，用來比較：

- 傳統公鑰（RSA、ECDH、Bitcoin secp256k1）與 PQC（ML-KEM）如何建立金鑰
- 金鑰、數位簽章、數位憑證各自做什麼
- 古典攻擊、縮放版 Shor／Grover，以及 AI／ML 密碼分析實際能破到哪裡

> 範圍：所有攻擊只針對本程式在自己的兩台裝置上即時產生的教學金鑰，
> 不涉及任何第三方系統。弱 PIN 模式是人為弱化的教學設定。

概念與簡報審查的完整討論見：
[分析 PQC 與 AI 進展](https://chatgpt.com/share/6b1f72ca-f3fc-83e8-a2a5-8d97d0d46425)

---

## 最終實驗結果

本輪上限原為 24 小時（86,400 秒）。實際於 **2026-12-14 00:24:22** 開始、
**17:36:27（Asia/Taipei）** 手動停止，攻擊時間 **17.20 小時**。
CPU 22 個邏輯核心與 RTX 4090 在停止前維持滿載。判定規則：只有還原真實
金鑰或明文才算攻破；縮放版 Shor／Grover、Gohr 區分器、側通道模擬與
SALSA 玩具維度實驗都不列入攻破。

**8 種裡 2 種被攻破、6 種防守成功。** 平均攻破 20.88 秒，平均防守 61,925.93 秒。
完整數據在 `server/automation_report.json`。

| 模式 | 結果 | 耗時 | 嘗試次數 | 這次實際在做什麼 |
|---|---|---|---|---|
| 弱 PIN AES-128 | 被攻破 | 18.57 秒 | 746,252,997 | AI 弱 PIN 先驗後，RTX 4090 已知明文窮舉 |
| 弱 PIN AES-256 | 被攻破 | 23.19 秒 | 1,529,818,197 | 演算法已是 AES-256，破的是 32-bit PIN |
| Bitcoin secp256k1 | 防守成功 | 17.20 小時 | 7,034,904,501 步 | 4 核心 r-adding walk Pollard rho |
| AES-256 完整金鑰 | 防守成功 | 17.20 小時 | 333,930,486,038,528 | RTX 4090 對 2^256 空間連續掃描 |
| RSA-2048 | 防守成功 | 17.20 小時 | 12,876,550,022 次 | 5 核心 Brent 批次 GCD Pollard-rho |
| ECDH P-256 | 防守成功 | 17.20 小時 | 6,989,110,242 步 | 4 核心 r-adding walk Pollard rho |
| ML-KEM-768 | 防守成功 | 17.20 小時 | 309,322,464 個候選 | AI 調參的 fpylll LLL 投影格規約 |
| 混合 X25519＋ML-KEM | 防守成功 | 17.20 小時 | 255,545,872 個候選 | 格規約打 ML-KEM，且還必須同時破 X25519 |

![17.2 小時比較測試最終畫面](final_result.png)

同一輪也跑了三類分析，但它們沒有把強密碼算成被攻破：

- **古典：** GPU AES 窮舉、RSA 分解工具箱、Brent Pollard-rho、ECDLP r-adding walk、LLL。
- **非古典：** RTX 4090 上的 CUDA-Q（cuStateVec）執行縮放版 Shor（N=15）與 Grover（6-bit），並附真實參數的量子位元估算。
- **AI／ML：** 本機 Qwen2.5 7B 輸出攻擊參數；Gohr 式神經區分器對弱古典密碼約 91.7%、對真實 AES-GCM 約 48.5%；模擬側通道用 24 條功耗軌跡還原一個金鑰位元組；SALSA 式回歸還原了 8 維小雜訊 LWE，但在 q=3329 的 24 維 LWE 失敗。

---

## 金鑰、簽章、憑證、RSA 與 PQC

這四件事常常被混在一起。金鑰是工具，簽章是完整性證明，憑證是身分與公鑰的綁定，
RSA 是今天仍廣泛使用的一種公鑰數學，PQC 是換掉這套數學的新家族。
下面依 [這份討論](https://chatgpt.com/share/6b1f72ca-f3fc-83e8-a2a5-8d97d0d46425) 的區分來說明，
並對上本實驗實際執行的攻擊。

### 金鑰（Key）

金鑰是加密、解密、簽章或驗證時用的秘密或公開材料。

- **私鑰**必須留在持有者那邊，不能被讀走。
- **公鑰**可以公開。別人用它加密或驗證，推不回私鑰才算安全。
- **會話金鑰**通常是一把對稱金鑰（本示範是 AES-GCM）。它壽命短，只保護這一輪訊息。
- 公鑰演算法的工作，多半是安全地送出或協議出這把會話金鑰，而不是拿公鑰去加密整份大檔。

本實驗所有模式的訊息本體都是 AES-GCM。明文帶固定檔頭 `PQCDEMO-MSG-v01:`，
所以攻擊者可以用「解出來的開頭對不對」來檢查每一把候選金鑰。差別只在會話金鑰怎麼來。

| 金鑰從哪來 | 攻擊方法 | 本實驗結果 |
|---|---|---|
| 32-bit PIN 填進 AES 金鑰 | 先測常見／日期／低漢明權重 PIN，再交 GPU 窮舉 | 18–23 秒被攻破。AES-256 沒有把 PIN 救回來 |
| 256-bit 隨機 AES 金鑰 | 直接窮舉 2^256；Grover 也只把次數降到約 2^128 | 17.2 小時掃了約 2^48 把，進度可忽略 |
| RSA 包起來的 AES 金鑰 | 先分解模數，再用私鑰解開被包住的會話金鑰 | 未分解，訊息未解出 |
| ECDH／secp256k1 協議出的金鑰 | 解橢圓曲線離散對數，還原私鑰後重算共享祕密 | 未還原 |
| ML-KEM 封裝出的共享祕密 | 解 Module-LWE，還原私鑰或共享祕密後導出 AES 金鑰 | 未還原 |

### 數位簽章（Signature）與憑證（Certificate）

簽章和憑證都不是拿來加密訊息本文的。

- **簽章：** 持有者用私鑰對資料的雜湊簽名。驗證者用對應公鑰檢查「是這把私鑰簽的」以及「簽完之後資料沒被改」。本專案的 Root of Trust 模擬就是這件事：BootROM → BL1 → BL2 → OS，每一層驗證下一層影像。可切換 ECDSA P-256、ML-DSA-65，或兩者都要過的混合簽章。
- **憑證：** 憑證機構（CA）把「這個人／這台裝置」和一把公鑰綁在一起，再用 CA 自己的私鑰簽名。憑證回答的是「這把公鑰是誰的」，不是「這份韌體有沒有被改」。韌體簽章仍然要另外驗。
- 裝置很多、簽署者很多時才需要憑證。單一裝置的安全開機可以只內建一把信任公鑰，不必先有一張憑證。

傳統簽章用 RSA 或 ECDSA。量子電腦上的 Shor 演算法能從公鑰推出這兩種私鑰，所以已曝光的 Bitcoin 公鑰、TLS 憑證裡的 RSA／ECC 公鑰，都有「現在先存下來、以後再算」的風險。PQC 簽章改用 ML-DSA（FIPS 204，格問題）或 SLH-DSA（FIPS 205，雜湊）。憑證格式仍可以是 X.509，裡面改放 PQC 公鑰與 PQC 簽章。

**ML-KEM 不負責簽章，ML-DSA 不負責交換金鑰。** 一個產品通常兩個都要：ML-KEM 建立連線金鑰，ML-DSA 驗證韌體與憑證。

### RSA

RSA 的公鑰是模數 `n = p × q` 與指數 `e`，私鑰來自兩個大質數 `p`、`q`。
本實驗的 RSA 模式用 RSA-OAEP 把隨機 AES 會話金鑰包起來傳給對方。攻擊者若能分解 `n`，就能算出私鑰、拆開會話金鑰、通過 AES-GCM 驗證並讀出明文。

實際攻擊分三層：

1. **古典分解。** 先試除、Fermat、Pollard p-1 與小規模 ECM，抓「兩個質數太接近」或「p−1 很光滑」這類弱金鑰。標準隨機 RSA-2048 不會中這些。接著用 Brent 批次 GCD 的 Pollard-rho 持續迭代。這輪 5 個核心跑了 128 億次，仍然沒有因子。目前公開的最佳古典方法是一般數域篩法（GNFS），RSA-2048 約 2^112 的工作量，不是 17 小時能完成的。
2. **量子 Shor。** Shor 把分解改成找週期，理論上是多項式時間。RSA-2048 的常見估計約 4,000 個邏輯量子位元、實體約百萬級。本實驗只在 RTX 4090 上用 CUDA-Q 跑了 N=15 的縮放電路，證明流程，不代表分解了 2048 位元模數。
3. **AI。** Qwen 只負責選 Fermat 次數、Pollard p-1 界限、ECM B1 與 Brent 的批次大小，加快常數，不改變指數級成本。神經區分器看的是 AES-GCM 密文，對 RSA 的因數分解沒有捷徑。

所以 RSA-2048 在這台機器上是「今天守住、量子電腦成熟後守不住」。

### ECDH、ECDSA 與 Bitcoin

ECDH P-256 與 Bitcoin secp256k1 的安全性都是橢圓曲線離散對數：看到公鑰點 `Q = k·G`，求私鑰 `k`。古典方法是 Pollard rho，成本約 2^128 次群運算。這輪用 AI 選定的 32 分區 r-adding walk，4 核心各跑約 70 億步，離 2^128 還差 28 個數量級。

Shor 的離散對數版本同樣能在多項式時間求出 `k`。P-256 約需 2,330 個邏輯量子位元；secp256k1 的公開估計約 1,200–1,450 個邏輯量子位元。已花費、重用或 Taproot 暴露的 Bitcoin 公鑰，沒有雜湊那一層掩護。

### PQC：ML-KEM 與混合模式

PQC 不是「用量子來加密」，而是改用目前連量子電腦也沒有多項式解法的數學。NIST 已發布的標準：

| 演算法 | 標準 | 數學 | 用途 |
|---|---|---|---|
| ML-KEM（原 Kyber） | FIPS 203 | Module-LWE／模格 | 金鑰建立 |
| ML-DSA（原 Dilithium） | FIPS 204 | Module-LWE／模格 | 數位簽章 |
| SLH-DSA（原 SPHINCS+） | FIPS 205 | 雜湊 | 數位簽章 |
| HQC | 2025 年選定、標準化中 | 錯誤更正碼 | 金鑰建立的備援 |
| FN-DSA（原 Falcon） | 標準化中 | NTRU 格 | 數位簽章 |

ML-KEM-768 的流程是：一方公布封裝公鑰，另一方封裝出共享祕密與密文，持有私鑰的一方解封得到同一個共享祕密，再導出 AES-256 金鑰。攻擊要解的是高維、帶模折疊的 LWE，不是分解整數。

這輪對 ML-KEM 做了兩件實事：

- **SALSA 式回歸。** 去掉模折疊的 8 維小雜訊 LWE 可以還原；q=3329 的 24 維就失敗。ML-KEM-768 是 768 維，中間還缺一次做得到的格規約。
- **fpylll LLL。** Qwen 選了 δ 與投影維度，4 核心檢查了約 3.09 億個短向量候選，沒有還原共享祕密。公開估計裡，BKZ／Core-SVP（β≈384）約 2^112；量子格篩只把這個數字降到約 2^100，沒有 Shor 那種從指數掉到多項式的落差。

混合模式把 X25519 與 ML-KEM 的兩份共享祕密一起導出會話金鑰。Shor 以後可以拆掉 X25519，ML-KEM 那一半仍在。這次兩邊都沒破。

[同一份審查](https://chatgpt.com/share/6b1f72ca-f3fc-83e8-a2a5-8d97d0d46425) 對「AI 是否已經攻破 PQC」的結論與此一致：2026 年底的格問題研究（含 Module-LWE、Module-SIS）在理論複雜度上有進展，Cryptography Incident Review Group 的初步評估仍認為，以 NIST 現有 ML-KEM／ML-DSA 參數，計算量遠超實際可行範圍。AI 可以幫研究與調參，不能解讀成 ML-KEM 或 ML-DSA 已經被破解。

---

## 架構

```text
┌──────────────────────── PC（伺服器）────────────────────────┐
│ FastAPI + 網頁 UI（http://192.168.55.100:8770/）             │
│ ・八種通道：弱 PIN AES-128／弱 PIN AES-256／完整 AES-256／   │
│   RSA-2048／ECDH P-256／Bitcoin secp256k1／                 │
│   ML-KEM-768／混合 X25519+ML-KEM                            │
│ ・Qwen 閉迴路調參、Gohr／側通道／SALSA、RTX 4090 CUDA        │
│ ・CUDA-Q 縮放版 Shor／Grover                                 │
│ ・Root of Trust：ECDSA／ML-DSA／混合                         │
│ ・報告：server/automation_report.json                        │
└──────────────┬───────────────────────────────▲──────────────┘
        USB Type-C 網路 192.168.55.0/24（Jetson 192.168.55.1）
┌──────────────▼───────────────────────────────┴──────────────┐
│ Jetson Orin Nano（用戶端 ~/pqc_demo_client）                  │
│ ・ML-KEM 封裝以 NVIDIA cuPQC 在 Orin GPU 上執行              │
│ ・訊息以 AES-GCM 加密互傳                                    │
└──────────────────────────────────────────────────────────────┘
```

設計原則：訊息本體一律 AES-GCM。量子威脅打的是金鑰交換與簽章。
對稱加密把金鑰加長到 256 bit，即可把 Grover 的成本留在 2^128。

## NVIDIA PQC 在 Jetson Orin 的支援（實測）

簡報 `PQC_NXP_BU10_Opportunity_20261211_v3.pptx` 曾寫 cuPQC 的 Jetson
支援未見官方說明。本次實測：

- **可以用。** Jetson Orin 為 SM87。JetPack 7.2.1（CUDA 13.2）上用 **cuPQC 0.6.0**。0.6.1 要求 CUDA Toolkit 13.3+，在 13.2 上會 `nvlink fatal : elfLink nvvm error`。
- 編譯：`nvcc -dlto -arch=sm_87 -std=c++17 -lcupqc-pk`（`jetson_client/cupqc/Makefile`，`CUPQC_SDK_DIR` 預設 `~/cupqc/cupqc-sdk-0.6.0-aarch64`）。
- ML-KEM-768：單次 keygen 0.15 ms、封裝 0.28 ms、解封裝 0.32 ms；批次 8192 次封裝約 30 ms。與 PC 的 kyber-py 互通。
- Jetson 上純 Python 封裝約 8.5 ms，GPU 約快 30 倍。

## 八種通道怎麼建金鑰

| 模式 | 金鑰建立 | 訊息加密 | 量子安全 | 本示範的攻擊 |
|---|---|---|---|---|
| 弱 PIN AES-128 | 出廠 PIN（約 32-bit 熵） | AES-128-GCM | 否 | GPU 已知明文窮舉，已破 |
| 弱 PIN AES-256 | 同樣的 32-bit PIN | AES-256-GCM | 演算法可，金鑰不可 | 同上，已破 |
| AES-256 完整金鑰 | 256-bit 隨機金鑰 | AES-256-GCM | 是 | GPU 連續掃描，未破 |
| RSA-2048 | RSA-OAEP 包覆 AES 金鑰 | AES-128-GCM | 否（Shor） | 分解工具箱＋Brent rho，未破 |
| ECDH P-256 | 橢圓曲線 DH＋HKDF | AES-256-GCM | 否（Shor） | r-adding walk，未破 |
| Bitcoin secp256k1 | 公開公鑰上的 ECDLP | AES-256-GCM | 否（Shor） | r-adding walk，未破 |
| ML-KEM-768 | 格密碼 KEM（FIPS 203） | AES-256-GCM | 是 | LLL 與 SALSA 基準，未破 |
| 混合 X25519＋ML-KEM | 兩份共享祕密再 HKDF | AES-256-GCM | 是 | 須同時破兩邊，未破 |

## Root of Trust

BootROM（根金鑰）→ BL1 → BL2 → OS → 應用程式，逐層用 SHA-384 與簽章驗證下一層。
可比較 ECDSA P-256（簽章約 71 B）、ML-DSA-65（公鑰 1,952 B、簽章 3,309 B）與混合
（兩邊都要過）。竄改 OS 影像 1 byte 會在該層中斷開機。根金鑰燒進硬體後不能改，
要用十年以上的裝置，今天選的簽章演算法就要能抵抗 Shor。

## 環境與啟動

前置：PC 已完成 Jetson 燒錄與 USB 網路（Jetson 192.168.55.1、PC 192.168.55.100）。

```bash
# 1) PC 共享網路給 Jetson（NAT；Jetson 也可走自己的 Wi-Fi）
cd ~/projects/pqc_demo && ./share_internet.sh wlo1   # 上聯介面請依實際修改

# 2) PC 伺服器（首次：python3 -m venv .venv && .venv/bin/pip install -r requirements.txt）
./server/run.sh        # http://192.168.55.100:8770/ 或 http://localhost:8770/

# 3) AI 攻擊代理（選用）
~/.local/bin/ollama serve &   # ollama pull qwen2.5:7b

# 4) Jetson 用戶端（已放在 ~/pqc_demo_client）
ssh jetson@192.168.55.1 'bash ~/pqc_demo_client/start.sh'
```

cuPQC（Jetson GPU，建議）：

```bash
mkdir -p ~/cupqc && cd ~/cupqc
wget https://developer.download.nvidia.com/compute/cupqc/redist/cupqc/cupqc-sdk-0.6.0-aarch64.tar.gz
tar xzf cupqc-sdk-0.6.0-aarch64.tar.gz
cd ~/pqc_demo_client/cupqc && make && ./cupqc_mlkem
```

網頁預設攻擊上限是 86,400 秒。Jetson 連線後不會自動開跑；要比較時再按「開始自動比較測試」。
狀態與上一份報告：`GET /api/automation`。
