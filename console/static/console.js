// Operator console front end. Polls /api/state once a second and redraws;
// every command is a POST that the server checks against the user's role.
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// One name per thing, everywhere: the mode a junction is in, and who decided a step.
const MODE_TH = { ai: "AI ควบคุม", recommend: "AI แนะนำ", manual: "สั่งเอง" };
const MODE_HELP = {
  ai: "AI เลือกเฟสเองทุก 15 วินาที",
  recommend: "AI เสนอเฟสทุกรอบ กดยืนยันหรือเลือกเฟสอื่น ถ้าไม่กดทันเวลา ระบบใช้คำตอบของ AI",
  manual: "คุณเลือกเฟสเอง คำสั่งค้างไว้จนกว่าจะเปลี่ยน กฎความปลอดภัยยังทำงานเหมือนเดิม",
};
const COLOR = { ai: "var(--ai)", recommend: "var(--rec)", manual: "var(--man)",
                dead: "var(--dead)", waiting: "var(--wait)" };
const SEV_TH = { crit: "วิกฤต", warn: "เตือน", info: "ข้อมูล" };
const SRC_TH = { ai: "AI", operator: "คำสั่งของผู้สั่งการ", confirmed: "AI (ผู้สั่งการยืนยัน)",
                 fallback: "โหมดสำรอง (ค้างไฟเดิม)" };
const STATUS_TH = { ok: "ทำงานปกติ", degraded: "ข้อมูลแยกข้างเคียงขาดหาย",
                    dead: "ขาดการติดต่อ ใช้โหมดสำรอง", waiting: "รอเชื่อมต่อ" };
const MAX_GREEN_S = 70;      // what sumo_env's 60 s counter means as real green (manual 5.1)

let layout = null, S = null, selected = null, lastPanelKey = "", lastLogKey = "";

function fmtTime(sec) {
  sec = Math.max(0, Math.round(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const mm = String(m).padStart(2, "0"), ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

// ------------------------------------------------------------ feedback

function toast(html, kind = "") {
  const t = document.createElement("div");
  t.className = "toast " + kind;
  t.innerHTML = html;
  $("toasts").appendChild(t);
  setTimeout(() => t.remove(), kind === "error" ? 7000 : 3500);
}

async function post(url, body, okMsg) {
  let r, j = {};
  try {
    r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                           body: JSON.stringify(body || {}) });
    j = await r.json();
  } catch (e) { /* network or not json */ }
  if (!r || !r.ok || !j.ok) {
    toast(`<b>ทำรายการไม่สำเร็จ</b><br>${esc(j.error || "เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ ลองใหม่อีกครั้ง")}`, "error");
    return null;
  }
  if (okMsg) toast(esc(okMsg));
  return j;
}

// ------------------------------------------------------------------- map

// Mode is shown by shape as well as colour: circle = AI, diamond = AI recommends,
// square = a person, cross = controller dead.
function marker(kind, x, y, r, extra = "") {
  const fill = COLOR[kind] || COLOR.ai;
  const st = `fill="${fill}" stroke="#0d1116" stroke-width="${Math.max(2, r * 0.22)}" ${extra}`;
  if (kind === "recommend")
    return `<polygon points="${x},${y - r * 1.25} ${x + r * 1.25},${y} ${x},${y + r * 1.25} ${x - r * 1.25},${y}" ${st}/>`;
  if (kind === "manual")
    return `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}" rx="${r * 0.18}" ${st}/>`;
  if (kind === "dead") {
    const d = r * 0.55;
    return `<circle cx="${x}" cy="${y}" r="${r}" ${st}/>` +
      `<path d="M${x - d},${y - d}L${x + d},${y + d}M${x + d},${y - d}L${x - d},${y + d}" stroke="#2a0503" stroke-width="${r * 0.28}"/>`;
  }
  if (kind === "waiting")
    return `<circle cx="${x}" cy="${y}" r="${r}" fill="none" stroke="${fill}" stroke-width="${r * 0.3}"/>`;
  return `<circle cx="${x}" cy="${y}" r="${r}" ${st}/>`;
}

function drawLegend() {
  const item = (kind, label) =>
    `<span><svg width="16" height="16" viewBox="0 0 16 16">${marker(kind, 8, 8, 5.5)}</svg>${label}</span>`;
  $("legend").innerHTML = item("ai", "AI ควบคุม") + item("recommend", "AI แนะนำ") +
    item("manual", "สั่งเอง") + item("dead", "ตัวควบคุมขาดการติดต่อ") +
    `<span>ขนาดของสัญลักษณ์บอกจำนวนรถที่รอ วงกระพริบสีแดงคือแยกที่มีแจ้งเตือน</span>`;
}

function drawRoads() {
  const [x0, y0, x1, y1] = layout.bounds, m = 140;
  const svg = $("map");
  svg.setAttribute("viewBox", `${x0 - m} ${-(y1 + m)} ${x1 - x0 + 2 * m} ${y1 - y0 + 2 * m}`);
  const roads = layout.roads.map((pts) =>
    `<polyline points="${pts.map((p) => p[0] + "," + (-p[1])).join(" ")}"/>`).join("");
  svg.innerHTML = `<g fill="none" stroke="var(--road)" stroke-width="9" stroke-linecap="round"
                     stroke-linejoin="round">${roads}</g><g id="jns"></g>`;
}

let lastMapKey = "";
// where a junction's label goes when the default (above) would collide
const LABEL_SIDE = { "375495905": "right", "257287343": "left", "257287339": "below" };

function drawJunctions() {
  if (!layout || !S) return;
  const alertTls = new Set(S.alerts.filter((a) => a.sev !== "info").map((a) => a.tls));
  // redraw only when something on the map changed, so a click or keyboard
  // focus on a junction is not lost to the once-a-second poll
  const mapKey = JSON.stringify([selected, S.run.active, [...alertTls].sort(),
    layout.order.map((t) => { const n = S.nodes[t] || {}; return [n.mode, n.status, n.total_queue]; })]);
  if (mapKey === lastMapKey) return;
  lastMapKey = mapKey;
  const focused = document.activeElement && document.activeElement.closest &&
                  document.activeElement.closest(".jn") ? document.activeElement.dataset.tls : null;
  let g = "";
  for (const tls of layout.order) {
    const J = layout.junctions[tls], n = S.nodes[tls] || {};
    const kind = n.status === "dead" ? "dead" : (n.status === "waiting" ? "waiting" : (n.mode || "ai"));
    const r = 40 + Math.min(60, Math.sqrt(n.total_queue || 0) * 12);
    const x = J.x, y = -J.y;
    g += `<g class="jn" data-tls="${tls}" tabindex="0" role="button"
             aria-label="${esc(J.label)} ${MODE_TH[n.mode || "ai"]} รถรอ ${n.total_queue || 0} คัน">`;
    if (alertTls.has(tls))
      g += `<circle class="alertring" cx="${x}" cy="${y}" r="${r * 1.35 + 26}" fill="none" stroke="var(--crit)" stroke-width="12"/>`;
    if (tls === selected)
      g += `<circle cx="${x}" cy="${y}" r="${r * 1.35 + 12}" fill="none" stroke="#fff" stroke-width="8"/>`;
    g += marker(kind, x, y, r);
    // labels go above the marker, except where junctions sit close together
    const side = LABEL_SIDE[tls] || "above";
    let lx = x, ly = y - r * 1.3 - 86, anchor = "middle";
    if (side === "right") { lx = x + r * 1.4 + 24; ly = y - 6; anchor = "start"; }
    if (side === "left") { lx = x - r * 1.4 - 24; ly = y - 6; anchor = "end"; }
    if (side === "below") { ly = y + r * 1.4 + 70; }
    g += `<text x="${lx}" y="${ly}" text-anchor="${anchor}">${esc(J.label)}</text>`;
    if (S.run.active || n.total_queue)
      g += `<text class="q" x="${lx}" y="${ly + 70}" text-anchor="${anchor}">รอ ${n.total_queue || 0} คัน</text>`;
    g += `</g>`;
  }
  $("jns").innerHTML = g;
  if (focused) {
    const el = $("jns").querySelector(`[data-tls="${focused}"]`);
    if (el) el.focus();
  }
}

$("map").addEventListener("click", (e) => {
  const el = e.target.closest(".jn");
  if (el) select(el.dataset.tls);
});
window.addEventListener("hashchange", () => {
  const t = decodeURIComponent(location.hash.slice(1));
  if (layout && layout.junctions[t] && t !== selected) select(t);
});
$("map").addEventListener("keydown", (e) => {
  const el = e.target.closest(".jn");
  if (el && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); select(el.dataset.tls); }
});

function select(tls) {
  selected = tls; lastPanelKey = "";
  history.replaceState(null, "", "#" + encodeURIComponent(tls));   // a reload keeps the junction
  render();
}

// --------------------------------------------- movement glyph per phase

// Thailand drives on the left. For a vehicle heading h (screen coords, y down)
// its left is (h.y, -h.x) and its right is (-h.y, h.x).
const FROM = { "เหนือ": [0, 1], "ใต้": [0, -1], "ตะวันออก": [-1, 0], "ตะวันตก": [1, 0] };
let glyphN = 0;

function glyph(movements, on) {
  const c = 27, L = 20, col = on ? "var(--go)" : "var(--dim)", id = "ah" + (glyphN++);
  let p = "";
  for (const m of movements) {
    const h = FROM[m.from];
    if (!h) continue;
    const left = [h[1], -h[0]], right = [-h[1], h[0]];
    const sx = c - h[0] * L + left[0] * 5, sy = c - h[1] * L + left[1] * 5;
    const ex = c - h[0] * 26 + left[0] * 5, ey = c - h[1] * 26 + left[1] * 5;
    p += `<path d="M${ex},${ey}L${sx},${sy}" stroke-width="4"/><circle cx="${ex}" cy="${ey}" r="2.6" fill="${col}" stroke="none"/>`;
    for (const t of m.turns) {
      let e = null;
      if (t === "ตรง") e = [c + h[0] * L + left[0] * 5, c + h[1] * L + left[1] * 5];
      else if (t.startsWith("เลี้ยวซ้าย") || t === "ซ้ายเฉียง") e = [c + left[0] * L, c + left[1] * L];
      else if (t.startsWith("เลี้ยวขวา") || t === "ขวาเฉียง") e = [c + right[0] * L, c + right[1] * L];
      if (e) p += `<path d="M${sx},${sy} Q${c + left[0] * 5},${c + left[1] * 5} ${e[0]},${e[1]}" marker-end="url(#${id})"/>`;
      else if (t === "กลับรถ")
        p += `<path d="M${sx},${sy} Q${c + right[0] * 4},${c + right[1] * 4} ${c - h[0] * L + right[0] * 5},${c - h[1] * L + right[1] * 5}" marker-end="url(#${id})"/>`;
    }
  }
  return `<svg class="glyph" width="54" height="54" viewBox="0 0 54 54" aria-hidden="true">
    <defs><marker id="${id}" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto">
      <path d="M0,0L6,3L0,6z" fill="${col}"/></marker></defs>
    <rect x="17" y="1" width="20" height="52" rx="3" fill="var(--map)"/><rect x="1" y="17" width="52" height="20" rx="3" fill="var(--map)"/>
    <g fill="none" stroke="${col}" stroke-width="2.6" stroke-linecap="round">${p}</g></svg>`;
}

// ------------------------------------------------------- junction panel

// The countdown is NOT part of the key: re-rendering the panel every second
// would swap the buttons out from under a click. Timers update in place.
function panelKey(tls) {
  const n = S.nodes[tls];
  return JSON.stringify([tls, n, S.run.active, S.run.paused, S.run.speed]);
}

function idlePanel() {
  const can = window.CAN_OPERATE;
  const who = window.ROLE === "viewer"
    ? "บัญชีผู้ดูเริ่มรอบและหยุดรอบของตัวเองได้ แต่สั่งไฟไม่ได้ การสั่งไฟต้องใช้บัญชีผู้สั่งการ"
    : "เมื่อรอบเริ่ม คลิกแยกบนแผนที่เพื่อเปลี่ยนเป็นโหมด AI แนะนำ หรือสั่งเอง";
  return `<div class="idle"><h3>ยังไม่มีรอบจำลองที่กำลังรัน</h3>
    <p>ตอนนี้ไฟทั้ง 10 แยกยังไม่ทำงาน เริ่มรอบเพื่อดู AI คุมไฟบนโครงข่ายจริงที่จำลองไว้</p>
    <ol><li>กด <b>เริ่มรอบใหม่</b> แล้วเลือกช่วงเวลาและปริมาณรถ</li>
        <li>เลือกแยกบนแผนที่ เพื่อดูเฟสไฟ รถที่รอ และสิ่งที่ AI เลือก</li>
        <li>เมื่อจบรอบ ระบบสร้างรายงานผลให้เอง</li></ol>
    <p>${who}</p>
    <button class="primary" id="idlestart">เริ่มรอบใหม่</button></div>`;
}

function timerRow(id, label) {
  return `<div class="timer" id="${id}"><span>${label}</span>
    <span class="track"><i></i></span><b></b></div>`;
}

function setTimer(id, left, total) {
  const el = $(id);
  if (!el) return;
  const pct = Math.max(0, Math.min(100, 100 * left / total));
  el.classList.toggle("soon", left <= 5);
  el.querySelector("i").style.width = pct.toFixed(0) + "%";
  el.querySelector("b").textContent = `${Math.max(0, Math.ceil(left))} วิ`;
}

function updateTimers() {
  if (!S || !S.run.active || !selected) return;
  const n = S.nodes[selected] || {};
  const dIn = S.run.decision_in, period = S.run.speed ? 15 / S.run.speed : 0;
  if (dIn != null && period) setTimer("t-answer", dIn, period);
  const greenFor = S.sim_time > 0 ? (n.time_since || 0) + 10 : 0;
  setTimer("t-maxgreen", MAX_GREEN_S - greenFor, MAX_GREEN_S);
}

function renderPanel() {
  const box = $("jpanel");
  if (!layout) return;
  if (!S.run.active) {
    const key = "idle:" + S.run.last_report;
    if (key === lastPanelKey) return;
    lastPanelKey = key;
    box.innerHTML = idlePanel();
    $("idlestart").addEventListener("click", openStart);
    return;
  }
  if (!selected) return;
  const key = panelKey(selected);
  if (key === lastPanelKey) return;
  lastPanelKey = key;

  const tls = selected, J = layout.junctions[tls], n = S.nodes[tls] || {};
  const can = window.CAN_OPERATE, mode = n.mode || "ai";
  // sumo_env's counter restarts at 0 on a switch, but by the next decision the
  // new green has already run its 10 s minimum; show the real duration.
  const greenFor = S.sim_time > 0 ? (n.time_since || 0) + 10 : 0;
  // a dead controller proposes nothing: the "action" is the fallback holding the green
  const aiUp = n.status !== "dead";
  const probs = aiUp ? (n.probs || []) : [];
  const served = n.served || [];
  const laneQ = {};
  (J.lanes || []).forEach((ln, i) => { laneQ[ln.id] = (n.queues || [])[i] || 0; });

  let h = `<div class="jhead"><h3>${esc(J.label)}</h3><span class="sub">รหัส ${esc(tls)}</span>
           ${J.surveyed ? '<span class="tag">นับรถจริงภาคสนาม</span>' : ""}
           <span class="tag">${J.n_green} เฟส</span></div>`;

  h += `<div class="modes" role="group" aria-label="โหมดควบคุมของแยกนี้">` +
       ["ai", "recommend", "manual"].map((m) =>
         `<button class="m-${m} ${mode === m ? "on" : ""}" data-mode="${m}" ${can ? "" : "disabled"}
                  aria-pressed="${mode === m}">${MODE_TH[m]}</button>`).join("") + `</div>`;
  h += `<p class="modehelp">${MODE_HELP[mode]}${!can ? " (บัญชีผู้ดูเปลี่ยนโหมดไม่ได้)" : ""}</p>`;

  h += `<div class="facts">
    <div class="fact"><div class="k">เฟสที่เขียวอยู่</div><div class="v">เฟส ${(n.phase ?? 0) + 1}</div></div>
    <div class="fact"><div class="k">เขียวมาแล้ว</div><div class="v">${Math.round(greenFor)} วินาที</div></div>
    <div class="fact"><div class="k">ตัวควบคุม AI</div><div class="v ${n.status === "dead" ? "bad" : ""}" style="font-size:14px">${STATUS_TH[n.status] || "-"}</div></div>
  </div>`;

  if (mode === "recommend" && S.run.speed && !S.run.paused)
    h += timerRow("t-answer", "เวลาตอบรอบนี้");
  if (mode === "manual")
    h += timerRow("t-maxgreen", "เขียวต่อได้อีก ก่อนระบบเปลี่ยนให้");
  if (n.owner && mode !== "ai") h += `<p class="note">ผู้สั่งการที่คุมแยกนี้: <b>${esc(n.owner)}</b></p>`;
  if (n.forced) h += `<div class="forced" role="status">${esc(n.forced)}</div>`;

  h += `<div class="phases">`;
  J.phases.forEach((ph, i) => {
    const green = i === n.phase;
    const target = mode === "manual" && i === n.target;
    const pending = mode === "recommend" && i === n.pending;
    const proposed = aiUp && mode === "recommend" && i === n.ai_action && !pending;
    const q = ph.lanes.reduce((a, ln) => a + (laneQ[ln] || 0), 0);
    const moves = ph.movements.map((m) => `<div class="mv">จาก<b>${m.from}</b> ${m.turns.join(" ")}</div>`).join("")
               || `<div class="mv">-</div>`;
    let chips = "";
    if (aiUp && i === n.ai_action) chips += `<span class="chip ai">AI เลือก${probs[i] != null ? " " + Math.round(probs[i] * 100) + "%" : ""}</span>`;
    if (pending || target) chips += `<span class="chip me">คำสั่งคุณ</span>`;
    let btn = "";
    // Same wording in both modes; in recommend mode the AI's pick keeps the highlighted button.
    const label = green ? "ค้างเฟสนี้" : "เปิดเขียวเฟสนี้";
    if (can && mode === "manual")
      btn = `<button class="full" data-phase="${i}" ${target ? "disabled" : ""}>${target ? "กำลังใช้คำสั่งนี้" : label}</button>`;
    else if (can && mode === "recommend")
      btn = `<button class="full${i === n.ai_action ? " primary" : ""}" data-phase="${i}">${label}</button>`;
    h += `<div class="phase ${green ? "green" : ""} ${target || pending ? "target" : ""} ${proposed ? "proposed" : ""}">
      <div class="ph"><span><span class="light ${green ? "on" : ""}" ${green ? 'role="img" aria-label="เขียวอยู่"' : ""}></span>เฟส ${i + 1}</span><span>${chips}</span></div>
      ${glyph(ph.movements, green)}
      <div>${moves}</div>
      <div class="mv">รถรอ <b>${q}</b> คัน</div>
      <div class="mv full">ไม่ได้เขียวมา <b>${green ? 0 : (served[i] ?? 0)}</b> วินาที</div>
      ${probs.length ? `<div class="bar full" title="ความมั่นใจของ AI ต่อเฟสนี้"><i style="width:${Math.round((probs[i] || 0) * 100)}%"></i></div>` : ""}
      ${btn}</div>`;
  });
  h += `</div>`;

  const sides = {};
  (J.lanes || []).forEach((ln) => { sides[ln.from] = (sides[ln.from] || 0) + (laneQ[ln.id] || 0); });
  h += `<div class="approaches">` + Object.entries(sides).map(([s, q]) =>
         `<span class="approach">ขาเข้าจาก${s} <b>${q}</b> คัน</span>`).join("") + `</div>`;
  if (n.source) h += `<p class="note">รอบที่แล้วใช้: <b>${SRC_TH[n.source] || n.source}</b></p>`;
  if (probs.length) h += `<p class="note">แถบสีน้ำเงินในแต่ละเฟสคือความมั่นใจของ AI (ค่าจากโมเดลจริง)
                          บอกว่า AI มั่นใจแค่ไหน ไม่ใช่คำอธิบายเหตุผลของโมเดล</p>`;
  if (window.IS_ADMIN && n.pid && n.status !== "dead")
    h += `<p style="margin:10px 0 0"><button class="danger" id="killbtn">ปิดตัวควบคุม AI ของแยกนี้ (ทดสอบความทนทาน)</button></p>`;

  box.innerHTML = h;
  box.querySelectorAll("[data-mode]").forEach((b) =>
    b.addEventListener("click", () => post(`/api/junction/${tls}/mode`, { mode: b.dataset.mode },
                                          `${J.label}: เปลี่ยนเป็น${MODE_TH[b.dataset.mode]}`).then(tick)));
  box.querySelectorAll("[data-phase]").forEach((b) =>
    b.addEventListener("click", () => post(`/api/junction/${tls}/phase`, { phase: +b.dataset.phase },
                                           `${J.label}: ส่งคำสั่งเฟส ${+b.dataset.phase + 1} มีผลในการตัดสินใจรอบถัดไป`).then(tick)));
  const kb = $("killbtn");
  if (kb) kb.addEventListener("click", () => {
    if (confirm(`ปิดโปรเซสตัวควบคุม AI ของ ${J.label}?\nแยกนี้จะเข้าโหมดสำรอง (ค้างไฟเดิม) ส่วนแยกอื่นทำงานต่อ\nตัวควบคุมที่ปิดแล้วจะไม่กลับมาจนกว่าจะเปิดระบบใหม่`))
      post(`/api/kill/${tls}`, {}, `ปิดตัวควบคุมของ ${J.label} แล้ว`).then(tick);
  });
}

// ---------------------------------------------------- alerts, log, chart

function renderAlerts() {
  const box = $("alerts");
  if (!S.alerts.length) {
    box.innerHTML = `<div class="empty">${S.run.active ? "ไม่มีแจ้งเตือน" : "แจ้งเตือนจะขึ้นที่นี่ระหว่างรอบจำลอง"}</div>`;
    return;
  }
  box.innerHTML = S.alerts.map((a) =>
    `<button class="alert" data-tls="${a.tls}"><span class="sev ${a.sev}">${SEV_TH[a.sev]}</span>
       <span><b>${esc(a.label)}</b> ${esc(a.msg)}</span><span class="when">ตั้งแต่ ${fmtTime(a.first)}</span></button>`).join("");
  box.querySelectorAll(".alert").forEach((el) => el.addEventListener("click", () => select(el.dataset.tls)));
}

function renderLog() {
  const key = S.audit.length + ":" + (S.audit.length ? S.audit[S.audit.length - 1].wall : "");
  if (key === lastLogKey) return;
  lastLogKey = key;
  const rows = S.audit.slice().reverse().map((a) => {
    const sys = a.user === "ระบบ" || a.event === "เข้าสู่ระบบ" || a.event === "ออกจากระบบ";
    return `<tr class="${sys ? "sys" : ""}"><td class="t">${fmtTime(a.sim_time)}</td><td>${esc(a.user)}</td><td>${esc(a.label)}</td>
         <td>${esc(a.event)}${a.detail ? ` <span style="color:var(--dim)">${esc(a.detail)}</span>` : ""}</td></tr>`;
  });
  $("log").innerHTML = rows.length ? `<table>${rows.join("")}</table>`
    : `<div class="empty">ทุกคำสั่งของผู้สั่งการ และทุกครั้งที่กฎความปลอดภัยแทนคำสั่ง จะถูกบันทึกที่นี่</div>`;
}

function renderChart() {
  const h = S.history, svg = $("chart");
  if (h.length < 2) { svg.innerHTML = ""; return; }
  const maxY = Math.max(...h.map((p) => p.queue), 10) * 1.1;
  const maxX = S.run.sim_max || h[h.length - 1].sim_time;
  const pts = h.map((p) => `${(100 * p.sim_time / maxX).toFixed(2)},${(30 - 28 * p.queue / maxY).toFixed(2)}`).join(" ");
  let shade = "";
  h.forEach((p, i) => {
    if (p.operator && i) {
      const xa = 100 * h[i - 1].sim_time / maxX, xb = 100 * p.sim_time / maxX;
      shade += `<rect x="${xa}" y="0" width="${xb - xa}" height="30" fill="var(--man)" opacity=".18"/>`;
    }
  });
  svg.innerHTML = shade + `<polyline points="${pts}" fill="none" stroke="var(--ai)" stroke-width="0.6"
                              vector-effect="non-scaling-stroke"/>`;
}

// ------------------------------------------------------------ run bar

function renderRunbar() {
  const r = S.run, can = window.CAN_OPERATE;
  const rs = $("runstate");
  rs.className = "runstate" + (r.active ? (r.paused ? " paused" : " live") : "");
  $("runstate-t").textContent = r.active ? (r.paused ? "หยุดชั่วคราว" : "กำลังจำลอง") : "ไม่มีรอบที่กำลังรัน";
  const info = $("runinfo");
  info.hidden = !r.active;
  if (r.active) info.innerHTML =
      `<span>ช่วงเวลา<b>${{ morning: "เช้า", midday: "กลางวัน", evening: "เย็น" }[r.scenario]}</b></span>` +
      `<span>ปริมาณรถ<b>${r.demand} เท่า</b></span><span>seed<b>${r.seed}</b></span>` +
      (r.started_by ? `<span>เริ่มโดย<b>${esc(r.started_by)}</b></span>` : "");
  $("simclock").textContent = r.active || S.sim_time ? `${fmtTime(S.sim_time)} จาก ${fmtTime(r.sim_max)}` : "-";
  const cd = $("countdown");
  cd.hidden = !(r.active && r.decision_in != null && r.speed !== 0);
  if (!cd.hidden) cd.innerHTML = `ตัดสินใจรอบถัดไปใน<b>${Math.ceil(r.decision_in)} วิ</b>`;
  const sp = $("speed");
  if (document.activeElement !== sp) sp.value = String(r.speed);
  // anyone may start a run when idle; a viewer may pace or stop only their own
  const steer = r.active && (can || (S.me && r.started_by === S.me.username));
  sp.disabled = !steer;
  $("pause").disabled = !steer;
  $("pause").textContent = r.paused ? "เล่นต่อ" : "หยุดชั่วคราว";
  $("stop").disabled = !steer;
  $("startbtn").disabled = r.active;
  $("startbtn").title = r.active ? "มีรอบที่กำลังรันอยู่ เริ่มรอบใหม่ได้เมื่อรอบนี้จบ" : "";
  const done = $("donebanner");
  done.hidden = r.active || !r.last_report;
  if (!done.hidden) {
    const id = r.last_report;   // YYYYMMDD-HHMMSS, when the run started
    const when = `${id.slice(6, 8)}/${id.slice(4, 6)}/${id.slice(0, 4)} ${id.slice(9, 11)}:${id.slice(11, 13)}`;
    done.innerHTML = `รอบล่าสุดจบแล้ว <a href="/report/${esc(id)}">เปิดรายงานของรอบที่เริ่มเมื่อ ${esc(when)}</a>`;
  }
}

function renderKpis() {
  const nodes = Object.values(S.nodes);
  const live = nodes.filter((n) => n.status === "ok" || n.status === "degraded").length;
  $("k-live").innerHTML = `${live}<small>จาก ${S.expected}</small>`;
  $("k-queue").innerHTML = `${S.metrics.total_queue ?? "-"}<small>คัน</small>`;
  $("k-veh").innerHTML = `${S.running_vehicles ?? "-"}<small>คัน</small>`;
  $("k-delay").innerHTML = `${(S.metrics.delay_veh_h || 0).toFixed(1)}<small>คัน-ชั่วโมง</small>`;
  $("k-human").innerHTML = `${nodes.filter((n) => n.mode && n.mode !== "ai").length}<small>แยก</small>`;
  $("k-alerts").textContent = S.alerts.length;
  $("k-alerts-box").classList.toggle("alerting", S.alerts.some((a) => a.sev !== "info"));
}

// --------------------------------------------------------------- loop

function render() {
  if (!S) return;
  renderRunbar(); renderKpis(); drawJunctions(); renderPanel(); updateTimers(); renderAlerts(); renderLog(); renderChart();
}

async function tick() {
  try {
    const r = await fetch("/api/state");
    if (r.status === 401) { location.href = "/login"; return; }
    if (r.status === 403) { location.href = "/account"; return; }   // password must be changed first
    S = await r.json();
    if (!layout && S.layout_ready) {
      layout = await (await fetch("/api/layout")).json();
      drawRoads(); drawLegend();
      const fromHash = decodeURIComponent(location.hash.slice(1));
      if (!selected) selected = layout.junctions[fromHash] ? fromHash : layout.order[0];
    }
    render();
  } catch (e) {
    $("runstate-t").textContent = "ขาดการเชื่อมต่อกับเซิร์ฟเวอร์ กำลังลองใหม่";
    $("runstate").className = "runstate";
  }
}

// ------------------------------------------------------------ controls

function openStart() { $("starterr").textContent = ""; $("startdlg").showModal(); }

$("speed").addEventListener("change", (e) => post("/api/run/speed", { speed: +e.target.value }).then(tick));
$("pause").addEventListener("click", () => post("/api/run/pause", { paused: !S.run.paused }).then(tick));
$("stop").addEventListener("click", () => {
  if (confirm("จบรอบนี้ก่อนครบเวลา?\nรายงานจะคิดจากช่วงที่จำลองไปแล้ว และเทียบกับผลอ้างอิงไม่ได้"))
    post("/api/run/stop", {}, "สั่งจบรอบแล้ว กำลังสร้างรายงาน").then(tick);
});
$("startbtn").addEventListener("click", openStart);
$("startcancel").addEventListener("click", () => $("startdlg").close());
$("startform").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  let seed = f.get("seed");
  if (seed === "random") seed = 20000 + Math.floor(Math.random() * 1e9);
  const r = await fetch("/api/run/start", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario: +f.get("scenario"), demand: f.get("demand"), seed: +seed, speed: +f.get("speed") }) });
  let j = {};
  try { j = await r.json(); } catch (err) { /* not json */ }
  if (r.ok && j.ok) { $("startdlg").close(); toast("เริ่มรอบแล้ว ระบบกำลังเปิดการจำลอง"); tick(); }
  else $("starterr").textContent = j.error || "เริ่มรอบไม่สำเร็จ";   // errors stay inside the dialog
});

tick();
setInterval(tick, 1000);
