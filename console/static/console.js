// Operator console front end. Polls /api/state once a second and redraws;
// every command is a POST that the server checks against the user's role.
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const MODE_TH = { ai: "AI ควบคุม", recommend: "AI แนะนำ", manual: "คนควบคุม" };
const COLOR = { ai: "var(--ai)", recommend: "var(--rec)", manual: "var(--man)",
                dead: "var(--dead)", waiting: "var(--wait)" };
const SEV_TH = { crit: "วิกฤต", warn: "เตือน", info: "ข้อมูล" };
const SRC_TH = { ai: "AI", operator: "คำสั่งของเจ้าหน้าที่", confirmed: "AI (เจ้าหน้าที่ยืนยัน)",
                 fallback: "โหมดสำรอง (ค้างไฟเดิม)" };

let layout = null, S = null, selected = null, lastPanelKey = "", lastLogKey = "";

function fmtTime(sec) {
  sec = Math.max(0, Math.round(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const mm = String(m).padStart(2, "0"), ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
                               body: JSON.stringify(body || {}) });
  let j = {};
  try { j = await r.json(); } catch (e) { /* not json */ }
  if (!r.ok || !j.ok) { alert(j.error || ("เกิดข้อผิดพลาด (" + r.status + ")")); return null; }
  return j;
}

// ------------------------------------------------------------------- map

function drawRoads() {
  const [x0, y0, x1, y1] = layout.bounds, m = 120;
  const svg = $("map");
  svg.setAttribute("viewBox", `${x0 - m} ${-(y1 + m)} ${x1 - x0 + 2 * m} ${y1 - y0 + 2 * m}`);
  const roads = layout.roads.map((pts) =>
    `<polyline points="${pts.map((p) => p[0] + "," + (-p[1])).join(" ")}"/>`).join("");
  svg.innerHTML = `<g fill="none" stroke="var(--road)" stroke-width="9" stroke-linecap="round"
                     stroke-linejoin="round">${roads}</g><g id="jns"></g>`;
}

function drawJunctions() {
  if (!layout || !S) return;
  const alertTls = new Set(S.alerts.filter((a) => a.sev !== "info").map((a) => a.tls));
  let g = "";
  for (const tls of layout.order) {
    const J = layout.junctions[tls], n = S.nodes[tls] || {};
    const status = n.status === "dead" ? "dead" : (n.status === "waiting" ? "waiting" : null);
    const fill = status ? COLOR[status] : COLOR[n.mode || "ai"];
    const r = 34 + Math.min(70, Math.sqrt(n.total_queue || 0) * 14);
    const sel = tls === selected;
    g += `<g class="jn" data-tls="${tls}" tabindex="0" role="button" aria-label="${esc(J.label)}">`;
    if (alertTls.has(tls))
      g += `<circle class="alertring" cx="${J.x}" cy="${-J.y}" r="${r + 30}" fill="none"
               stroke="var(--crit)" stroke-width="12"/>`;
    if (sel) g += `<circle cx="${J.x}" cy="${-J.y}" r="${r + 16}" fill="none" stroke="#fff" stroke-width="8"/>`;
    g += `<circle cx="${J.x}" cy="${-J.y}" r="${r}" fill="${fill}" stroke="#0d1116" stroke-width="8"/>`;
    g += `<text x="${J.x}" y="${-J.y - r - 26}" text-anchor="middle">${esc(J.label)}${n.total_queue ? " · " + n.total_queue : ""}</text></g>`;
  }
  $("jns").innerHTML = g;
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

// ------------------------------------------------------- junction panel

function panelKey(tls) {
  const n = S.nodes[tls];
  return JSON.stringify([tls, n, S.run.active]);
}

function renderPanel() {
  const box = $("jpanel");
  if (!selected || !layout) return;
  const key = panelKey(selected);
  if (key === lastPanelKey) return;
  lastPanelKey = key;

  const tls = selected, J = layout.junctions[tls], n = S.nodes[tls] || {};
  const can = window.CAN_OPERATE, mode = n.mode || "ai";
  const statusTh = { ok: "ทำงานปกติ", degraded: "ข้อมูลจากแยกข้างเคียงขาดหาย",
                     dead: "ขาดการติดต่อ (โหมดสำรอง)", waiting: "รอเชื่อมต่อ" }[n.status] || "-";
  // sumo_env's counter restarts at 0 on a switch, but by the next decision the
  // new green has already run its 10 s minimum; show the real duration.
  const since = n.time_since || 0;
  const greenFor = S.sim_time > 0 ? since + 10 : 0;
  const probs = n.probs || [];
  const served = n.served || [];
  const laneQ = {};
  (J.lanes || []).forEach((ln, i) => { laneQ[ln.id] = (n.queues || [])[i] || 0; });

  let h = `<div class="jhead"><h3>${esc(J.label)}</h3><span class="mono">${esc(tls)}</span>
           ${J.surveyed ? '<span class="tag">นับรถจริงภาคสนาม</span>' : ""}
           <span class="tag">${J.n_green} เฟส</span></div>`;

  h += `<div class="modes" role="group" aria-label="โหมดควบคุม">` +
       ["ai", "recommend", "manual"].map((m) =>
         `<button class="m-${m} ${mode === m ? "on" : ""}" data-mode="${m}" ${can ? "" : "disabled"}
                  aria-pressed="${mode === m}">${MODE_TH[m]}</button>`).join("") + `</div>`;

  h += `<div class="facts">
    <div class="fact"><div class="k">เฟสที่เขียวอยู่</div><div class="v">เฟส ${(n.phase ?? 0) + 1}</div></div>
    <div class="fact"><div class="k">เขียวมาแล้ว</div><div class="v">${Math.round(greenFor)} วินาที</div></div>
    <div class="fact"><div class="k">ตัวควบคุม AI</div><div class="v" style="font-size:13.5px">${statusTh}</div></div>
  </div>`;

  if (mode === "manual")
    h += `<p class="note">คุณควบคุมแยกนี้ คำสั่งมีผลที่การตัดสินใจรอบถัดไป (ทุก 15 วินาทีจำลอง) และเปลี่ยนเฟสผ่านไฟเหลือง 5 วินาทีเสมอ
          ถ้าค้างเฟสเดิมไว้ ระบบจะเปลี่ยนให้เองเมื่อเขียวต่อเนื่องถึงเพดานราว 70 วินาที
          (เขียวขั้นต่ำ 10 + ต่อได้อีก 4 รอบ · เหลืออีกราว ${Math.max(0, 70 - Math.round(greenFor))} วินาที)
          หรือเมื่อมีเฟสอื่นไม่ได้เขียวนานเกิน 180 วินาที</p>`;
  else if (mode === "recommend")
    h += `<p class="note">AI เสนอเฟสทุกรอบ กด "ยืนยัน" หรือเลือกเฟสอื่นแทน ถ้าไม่กดภายในรอบ ระบบใช้คำตอบของ AI</p>`;
  if (n.owner && mode !== "ai") h += `<p class="note">ผู้ควบคุม: <b>${esc(n.owner)}</b></p>`;
  if (n.forced) h += `<div class="forced">${esc(n.forced)}</div>`;
  if (n.source) h += `<p class="note">รอบล่าสุดใช้: <b>${SRC_TH[n.source] || n.source}</b></p>`;

  h += `<div class="phases">`;
  J.phases.forEach((ph, i) => {
    const green = i === n.phase;
    const proposed = mode === "recommend" && i === n.ai_action;
    const target = mode === "manual" && i === n.target;
    const pending = mode === "recommend" && i === n.pending;
    const q = ph.lanes.reduce((a, ln) => a + (laneQ[ln] || 0), 0);
    const moves = ph.movements.map((m) => `<div class="mv">จาก<b>${m.from}</b>: ${m.turns.join(" ")}</div>`).join("")
               || `<div class="mv">-</div>`;
    let chips = "";
    if (i === n.ai_action) chips += `<span class="chip ai">AI${probs[i] != null ? " " + Math.round(probs[i] * 100) + "%" : ""}</span> `;
    if (pending || target) chips += `<span class="chip me">คำสั่งคุณ</span>`;
    let btn = "";
    if (can && mode === "manual")
      btn = `<button data-phase="${i}" ${target ? "disabled" : ""}>${green && !target ? "ค้างเฟสนี้" : (target ? "กำลังใช้คำสั่งนี้" : "เปิดเขียวเฟสนี้")}</button>`;
    else if (can && mode === "recommend")
      btn = i === n.ai_action ? `<button data-phase="${i}" class="primary">ยืนยันตาม AI</button>`
                              : `<button data-phase="${i}">เลือกเฟสนี้แทน</button>`;
    h += `<div class="phase ${green ? "green" : ""} ${target || pending ? "target" : ""} ${proposed && !pending ? "proposed" : ""}">
      <div class="ph"><span><span class="light ${green ? "on" : ""}"></span>เฟส ${i + 1}</span><span>${chips}</span></div>
      ${moves}
      <div class="mv">รถรอ <b>${q}</b> คัน · ไม่ได้เขียวมา <b>${green ? 0 : (served[i] ?? 0)}</b> วิ</div>
      ${probs.length ? `<div class="bar" title="ความมั่นใจของ AI"><i style="width:${Math.round((probs[i] || 0) * 100)}%"></i></div>` : ""}
      ${btn}</div>`;
  });
  h += `</div>`;

  const sides = {};
  (J.lanes || []).forEach((ln) => { sides[ln.from] = (sides[ln.from] || 0) + (laneQ[ln.id] || 0); });
  h += `<div class="approaches">` + Object.entries(sides).map(([s, q]) =>
         `<span class="approach">ขาเข้าจาก${s} <b>${q}</b> คัน</span>`).join("") + `</div>`;
  if (probs.length) h += `<p class="note">แถบสีส้ม = ความมั่นใจของ AI ต่อแต่ละเฟส (ค่าจากโมเดลจริง)
                          บอกว่า AI เห็นอะไรและมั่นใจแค่ไหน ไม่ใช่คำอธิบายการคิดภายในโมเดล</p>`;
  if (window.IS_ADMIN && n.pid && n.status !== "dead")
    h += `<p style="margin:10px 0 0"><button class="danger" id="killbtn">ปิดตัวควบคุม AI ของแยกนี้ (ทดสอบความทนทาน)</button></p>`;

  box.innerHTML = h;
  box.querySelectorAll("[data-mode]").forEach((b) =>
    b.addEventListener("click", () => post(`/api/junction/${tls}/mode`, { mode: b.dataset.mode }).then(tick)));
  box.querySelectorAll("[data-phase]").forEach((b) =>
    b.addEventListener("click", () => post(`/api/junction/${tls}/phase`, { phase: +b.dataset.phase }).then(tick)));
  const kb = $("killbtn");
  if (kb) kb.addEventListener("click", () => {
    if (confirm(`ปิดโปรเซสตัวควบคุม AI ของ ${J.label}?\nแยกนี้จะเข้าโหมดสำรอง (ค้างไฟเดิม) ส่วนแยกอื่นทำงานต่อ`))
      post(`/api/kill/${tls}`).then(tick);
  });
}

// ---------------------------------------------------- alerts, log, chart

function renderAlerts() {
  const box = $("alerts");
  if (!S.alerts.length) { box.innerHTML = `<div class="empty">ไม่มีแจ้งเตือน</div>`; return; }
  box.innerHTML = S.alerts.map((a) =>
    `<div class="alert" data-tls="${a.tls}"><span class="sev ${a.sev}">${SEV_TH[a.sev]}</span>
       <span><b>${esc(a.label)}</b> ${esc(a.msg)} <span class="mono">ตั้งแต่ ${fmtTime(a.first)}</span></span></div>`).join("");
  box.querySelectorAll(".alert").forEach((el) => el.addEventListener("click", () => select(el.dataset.tls)));
}

function renderLog() {
  const key = S.audit.length + ":" + (S.audit.length ? S.audit[S.audit.length - 1].wall : "");
  if (key === lastLogKey) return;
  lastLogKey = key;
  const rows = S.audit.slice().reverse().map((a) =>
    `<tr><td class="t">${fmtTime(a.sim_time)}</td><td>${esc(a.user)}</td><td>${esc(a.label)}</td>
         <td>${esc(a.event)}${a.detail ? ` <span style="color:var(--dim)">${esc(a.detail)}</span>` : ""}</td></tr>`);
  $("log").innerHTML = rows.length ? `<table>${rows.join("")}</table>` : `<div class="empty">ยังไม่มีรายการ</div>`;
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
  $("runstate").textContent = r.active ? (r.paused ? "หยุดชั่วคราว" : "กำลังจำลอง") : "ไม่มีรอบที่กำลังรัน";
  const info = $("runinfo");
  info.hidden = !r.active;
  if (r.active) info.innerHTML = `ช่วง<b>${{ morning: "เช้า", midday: "กลางวัน", evening: "เย็น" }[r.scenario]}</b>
      · ปริมาณรถ <b>${r.demand}</b> เท่า · seed <b>${r.seed}</b>`
      + (r.started_by ? ` · เริ่มโดย <b>${esc(r.started_by)}</b>` : "");
  $("simclock").textContent = r.active || S.sim_time ? `${fmtTime(S.sim_time)} / ${fmtTime(r.sim_max)}` : "-";
  const cd = $("countdown");
  cd.hidden = !(r.active && r.decision_in != null && r.speed !== 0);
  if (!cd.hidden) cd.innerHTML = `ตัดสินใจรอบถัดไปใน <b>${Math.ceil(r.decision_in)}</b> วิ`;
  const sp = $("speed");
  if (document.activeElement !== sp) sp.value = String(r.speed);
  // anyone may start a run when idle; a viewer may pace or stop only their own
  const steer = r.active && (can || (S.me && r.started_by === S.me.username));
  sp.disabled = !steer;
  $("pause").disabled = !steer;
  $("pause").textContent = r.paused ? "เล่นต่อ" : "หยุดชั่วคราว";
  $("stop").disabled = !steer;
  $("startbtn").disabled = r.active;
  const done = $("donebanner");
  done.hidden = r.active || !r.last_report;
  if (!done.hidden) done.innerHTML = `รอบล่าสุดจบแล้ว <a href="/report/${esc(r.last_report)}">ดูรายงานรอบ ${esc(r.last_report)}</a>`;
}

function renderKpis() {
  const nodes = Object.values(S.nodes);
  const live = nodes.filter((n) => n.status === "ok" || n.status === "degraded").length;
  $("k-live").innerHTML = `${live}<small> / ${S.expected}</small>`;
  $("k-queue").textContent = S.metrics.total_queue ?? "-";
  $("k-veh").textContent = S.running_vehicles ?? "-";
  $("k-delay").innerHTML = `${(S.metrics.delay_veh_h || 0).toFixed(1)}<small> ชม.-คัน</small>`;
  $("k-human").textContent = nodes.filter((n) => n.mode && n.mode !== "ai").length;
  $("k-alerts").textContent = S.alerts.length;
}

// --------------------------------------------------------------- loop

function render() {
  if (!S) return;
  renderRunbar(); renderKpis(); drawJunctions(); renderPanel(); renderAlerts(); renderLog(); renderChart();
}

async function tick() {
  try {
    const r = await fetch("/api/state");
    if (r.status === 401) { location.href = "/login"; return; }
    S = await r.json();
    if (!layout && S.layout_ready) {
      layout = await (await fetch("/api/layout")).json();
      drawRoads();
      const fromHash = decodeURIComponent(location.hash.slice(1));
      if (!selected) selected = layout.junctions[fromHash] ? fromHash : layout.order[0];
    }
    render();
  } catch (e) {
    $("runstate").textContent = "ขาดการเชื่อมต่อกับเซิร์ฟเวอร์";
  }
}

// ------------------------------------------------------------ controls

$("speed").addEventListener("change", (e) => post("/api/run/speed", { speed: +e.target.value }).then(tick));
$("pause").addEventListener("click", () => post("/api/run/pause", { paused: !S.run.paused }).then(tick));
$("stop").addEventListener("click", () => {
  if (confirm("จบรอบนี้ก่อนครบเวลา?\nรายงานจะถูกสร้างจากข้อมูลเท่าที่จำลองไปแล้ว และเทียบกับผลอ้างอิงไม่ได้"))
    post("/api/run/stop").then(tick);
});
$("startbtn").addEventListener("click", () => { $("starterr").textContent = ""; $("startdlg").showModal(); });
$("startcancel").addEventListener("click", () => $("startdlg").close());
$("startform").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  let seed = f.get("seed");
  if (seed === "random") seed = 20000 + Math.floor(Math.random() * 1e9);
  const j = await post("/api/run/start", { scenario: +f.get("scenario"), demand: f.get("demand"),
                                           seed: +seed, speed: +f.get("speed") });
  if (j) { $("startdlg").close(); tick(); }
});

tick();
setInterval(tick, 1000);
