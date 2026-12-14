const MODES = {
  bitcoin: { name: "Bitcoin secp256k1" },
  aesweak: { name: "弱 PIN AES-128" },
  aes256weak: { name: "弱 PIN AES-256" },
  aes256: { name: "AES-256 完整金鑰" },
  rsa: { name: "RSA-2048" },
  ecdh: { name: "ECDH P-256" },
  mlkem: { name: "ML-KEM-768（格）" },
  hybrid: { name: "混合 X25519＋ML-KEM" },
};
const CATEGORY = {
  bitcoin: ["傳統（非 PQC）", "classical"], aesweak: ["傳統（非 PQC）", "classical"],
  aes256weak: ["抗量子（對稱，非 PQC）", "sym"], aes256: ["抗量子（對稱，非 PQC）", "sym"],
  rsa: ["傳統（非 PQC）", "classical"], ecdh: ["傳統（非 PQC）", "classical"],
  mlkem: ["PQC（FIPS 203）", "pqc"], hybrid: ["混合（傳統＋PQC）", "hybrid"],
};
const catTag = (r) => {
  const c = r.category ? [r.category, r.category_class] : (CATEGORY[r.mode] || ["—", "classical"]);
  return `<span class="tag ${c[1]}">${c[0]}</span>`;
};
const $ = id => document.getElementById(id);
const autoLive = {}, autoResults = {};
let autoStarted = false, running = false;

const ws = new WebSocket(`ws://${location.host}/ws/ui`);
const send = obj => ws.send(JSON.stringify(obj));

function startAuto() {
  if (running) return;
  for (const k of Object.keys(autoResults)) delete autoResults[k];
  $("auto-stats").classList.add("hidden");
  $("analysis").innerHTML = "";
  send({ type: "automation_start", cap_s: parseInt($("auto-cap").value) });
}

$("btn-auto").onclick = startAuto;

ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (m.type === "client_status") {
    const b = $("badge-jetson");
    b.textContent = m.connected ? `Jetson 已連線（${m.info.device || ""}，cuPQC GPU：${m.info.cupqc_gpu ? "可用" : "無"}）` : "Jetson 未連線";
    b.className = "badge " + (m.connected ? "on" : "off");
    if (m.connected && !autoStarted && $("auto-on-connect").checked) {
      autoStarted = true;
      startAuto();
    }
  } else if (m.type === "session") {
    $("phase").textContent = `已與 Jetson 建立通道：${MODES[m.mode] ? MODES[m.mode].name : m.mode}，傳送機密訊息並攔截密文中…`;
  } else if (m.type === "envelope") {
    $("phase").textContent = `已攔截密文（${m.envelope.direction}，序號 ${m.envelope.seq}）：${m.envelope.ct.slice(0, 64)}…`;
  } else if (m.type === "automation_status") {
    running = m.running;
    const b = $("badge-run");
    b.textContent = m.running ? `自動測試執行中（上限 ${m.cap_s} 秒）` : "尚未執行";
    b.className = "badge " + (m.running ? "on" : "off");
    $("btn-auto").disabled = m.running;
    $("auto-status").textContent = m.running ? `已於 ${m.started_at} 開始，每種演算法上限 ${m.cap_s} 秒。` : $("auto-status").textContent;
  } else if (m.type === "automation_live") {
    renderLive(m.live);
  } else if (m.type === "automation_result") {
    autoResults[m.row.mode] = m.row;
    renderLive(Object.values(autoLive));
  } else if (m.type === "automation_attack") {
    const e = m.event;
    if (e.type === "attack_status") $("phase").textContent = `〔${MODES[m.mode].name}〕${e.msg}`;
    if (e.type === "attack_progress" && e.tried)
      $("phase").textContent = `〔${MODES[m.mode].name}〕持續嘗試中，累計 ${e.tried.toLocaleString()} 次…`;
  } else if (m.type === "automation_done") {
    running = false;
    $("btn-auto").disabled = false;
    const b = $("badge-run");
    b.textContent = "自動測試已完成";
    b.className = "badge on";
    for (const r of (m.report.results || [])) autoResults[r.mode] = r;
    renderLive(Object.values(autoLive));
    renderSummary(m.report);
  } else if (m.type === "error") {
    $("phase").textContent = "錯誤：" + m.msg;
    $("btn-auto").disabled = false;
  }
};

function renderLive(live) {
  for (const l of live) autoLive[l.mode] = l;
  const tb = document.querySelector("#auto-table tbody");
  tb.innerHTML = Object.keys(MODES).map(k => {
    const l = autoLive[k] || {}, r = autoResults[k];
    const tried = (r && r.tried) ? r.tried : l.tried;
    return `<tr><td>${MODES[k].name} ${catTag(r || { mode: k })}</td><td>${r ? r.outcome : (l.state || "等待中")}</td>` +
      `<td>${tried ? tried.toLocaleString() : "—"}</td><td><b>${r ? r.outcome : "—"}</b></td>` +
      `<td>${r ? r.elapsed_s : (l.elapsed ?? "—")}</td></tr>`;
  }).join("");
}

function renderSummary(report) {
  const s = report.stats;
  const el = $("auto-stats");
  el.classList.remove("hidden");
  el.textContent = `統計（上限 ${s.cap_s} 秒${s.stopped_early ? "，本輪已手動停止" : ""}）：共 ${s.total_modes} 種｜被攻破 ${s.breached_count}（${s.breach_rate_pct}%）｜防守成功 ${s.defended_count}（${s.defense_rate_pct}%）｜平均攻破 ${s.avg_breach_s ?? "—"} 秒｜防守平均 ${s.avg_defense_s ?? "—"} 秒｜${s.started_at} → ${s.generated_at}`;
  const tb = document.querySelector("#summary-table tbody");
  tb.innerHTML = (report.results || []).map(r =>
    `<tr><td>${r.rank}</td><td>${r.mode_name}<br>${catTag(r)}</td><td>${r.quantum_safe ? "✔ 是" : "✘ 否"}</td>` +
    `<td>${r.attack_method}</td><td><b>${r.outcome}</b></td>` +
    `<td>${r.outcome === "被攻破" ? `第 ${r.breach_hour ?? "?"} 小時內（${r.elapsed_s} 秒）` : (r.elapsed_s >= s.cap_s - 2 ? `撐滿 ${(s.cap_s / 3600)} 小時未破` : `停止前防守 ${(r.survived_hours ?? (r.elapsed_s / 3600)).toFixed(2)} 小時未破`)}</td><td>${r.elapsed_s}</td>` +
    `<td>${r.tried ? r.tried.toLocaleString() : "—"}</td>` +
    `<td>古典：${r.classical_estimate}<br>量子：${r.quantum_estimate}${r.ai_classical && r.ai_classical.summary ? `<br><small>AI古典：${r.ai_classical.summary}</small>` : ""}</td>` +
    `<td><b>${r.rating}</b><br><small>${r.rating_note}</small></td></tr>`).join("");
  $("analysis").innerHTML = "<h3>分析結論</h3>" +
    (report.analysis || []).map(a => `<p class="explain">・${a}</p>`).join("");
}

// 若已有上一輪報告，進頁面先載入呈現
fetch("/api/automation").then(r => r.json()).then(d => {
  if (d.last_report) {
    for (const r of (d.last_report.results || [])) autoResults[r.mode] = r;
    renderLive([]);
    renderSummary(d.last_report);
  }
  if (d.running) { running = true; $("btn-auto").disabled = true; }
}).catch(() => {});
