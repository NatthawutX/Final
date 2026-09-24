"""
Monitoring view for the distributed controller.

Runs as a thread inside deploy_bridge.py because the bridge is where the field
state already lives; a separate process would need another IPC hop to show the
same numbers. That does not weaken the decentralisation claim - this is the
central MONITORING system, which every real installation has (a traffic
management centre watching every junction), and it takes part in no decision.
The agents never talk to it and it never talks to them; it can only observe,
and kill.

The kill button is the point of the whole demonstration. It sends SIGTERM to
one controller's process, and the intersection it controlled falls back to
fixed-time while the other nine carry on. That is a claim about architecture
that a slide cannot make.

    http://127.0.0.1:8080
"""
import os
import signal
import threading

from flask import Flask, jsonify, request

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>MARL Traffic Control</title>
<style>
  :root{--bg:#12151a;--panel:#1a1f27;--line:#2b323d;--fg:#e6edf3;--dim:#8b98a8;
        --ok:#3fb950;--warn:#d29922;--dead:#f85149;--idle:#6e7681;--accent:#58a6ff}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:14px/1.5 "Segoe UI",system-ui,sans-serif}
  header{padding:12px 20px;border-bottom:1px solid var(--line);
         display:flex;align-items:baseline;gap:20px;flex-wrap:wrap}
  h1{font-size:17px;margin:0;font-weight:650}
  .meta{color:var(--dim);font-size:13px}
  .wrap{display:grid;grid-template-columns:minmax(420px,1.1fr) minmax(520px,1fr);
        gap:16px;padding:16px;align-items:start}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
  .panel h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;
            color:var(--dim);margin:0 0 10px;font-weight:600}
  table{width:100%;border-collapse:collapse;font-size:13px}
  th{text-align:left;color:var(--dim);font-weight:600;padding:6px 8px;
     border-bottom:1px solid var(--line);font-size:12px}
  td{padding:6px 8px;border-bottom:1px solid #232a34}
  tr:last-child td{border-bottom:none}
  .mono{font-family:"Cascadia Mono",Consolas,monospace}
  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
  .s-ok{background:var(--ok)}.s-degraded{background:var(--warn)}
  .s-dead{background:var(--dead)}.s-waiting{background:var(--idle)}
  button{background:#252c37;color:var(--fg);border:1px solid var(--line);
         border-radius:6px;padding:3px 10px;cursor:pointer;font-size:12px}
  button:hover:not(:disabled){background:var(--dead);border-color:var(--dead)}
  button:disabled{opacity:.35;cursor:default}
  .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
  .stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
  .stat .k{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.06em}
  .stat .v{font-size:20px;font-weight:650;font-family:"Cascadia Mono",Consolas,monospace}
  .legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--dim);font-size:12px;margin-top:10px}
</style></head><body>
<header>
  <h1>MARL Traffic Control &mdash; distributed controllers</h1>
  <span class="meta" id="meta">connecting...</span>
</header>

<div style="padding:0 16px"><div class="stats">
  <div class="stat"><div class="k">controllers live</div><div class="v" id="s-live">-</div></div>
  <div class="stat"><div class="k">standing vehicles</div><div class="v" id="s-queue">-</div></div>
  <div class="stat"><div class="k">delay (live est.)</div><div class="v" id="s-delay">-</div></div>
  <div class="stat"><div class="k">cumulative reward</div><div class="v" id="s-reward">-</div></div>
</div></div>

<div class="wrap">
  <div class="panel">
    <h2>Network</h2>
    <svg id="map" viewBox="0 0 100 100" style="width:100%;height:auto;aspect-ratio:1.05"></svg>
    <div class="legend">
      <span><span class="dot s-ok"></span>controller running</span>
      <span><span class="dot s-degraded"></span>neighbour link degraded</span>
      <span><span class="dot s-dead"></span>dead &rarr; fixed-time fallback</span>
      <span>circle size = queue</span>
    </div>
  </div>

  <div>
    <div class="panel" style="margin-bottom:16px">
      <h2>Intersections</h2>
      <table><thead><tr>
        <th>junction</th><th>phase</th><th>queue</th><th>action</th>
        <th>neighbours</th><th>ms</th><th>fallback</th><th></th>
      </tr></thead><tbody id="rows"></tbody></table>
    </div>
    <div class="panel">
      <h2>Delay accumulating &mdash; live estimate</h2>
      <svg id="chart" viewBox="0 0 100 34" preserveAspectRatio="none"
           style="width:100%;height:150px"></svg>
      <div class="legend">
        <span style="color:var(--accent)">&#9473; this run</span>
        <span style="color:var(--dead)">&#9476; fixed-time, same episode (measured)</span>
      </div>
    </div>
  </div>
</div>

<script>
let topo = null;

// Mirrors deploy_protocol.describe_action. Under phase selection the action is
// a phase index, so reading 0 as "extend" and 1 as "switch" would be wrong.
function describeAction(mode, a, phase){
  if(a===null || a===undefined) return '-';
  if(mode !== 'phase') return a===1 ? 'switch' : 'extend';
  return a===phase ? 'hold' : '&rarr; phase ' + a;
}
async function tick(){
  if(!topo){ topo = await (await fetch('/api/topology')).json(); }
  const s = await (await fetch('/api/state')).json();
  const nodes = s.nodes, N = topo.nodes;

  document.getElementById('meta').textContent =
    `${s.scenario} · seed ${s.seed} · step ${s.step} · sim ${Math.round(s.sim_time)}s · `
    + (s.running ? 'running' : 'stopped');

  const live = Object.values(nodes).filter(n=>n.status!=='dead'&&n.status!=='waiting').length;
  document.getElementById('s-live').textContent = live + ' / ' + s.expected;
  document.getElementById('s-queue').textContent = s.metrics.total_queue;
  document.getElementById('s-delay').textContent = s.metrics.delay_veh_h.toFixed(1);
  document.getElementById('s-reward').textContent = Math.round(s.metrics.reward);

  // ---- map ----
  const ids = Object.keys(N);
  const xs = ids.map(i=>N[i].x), ys = ids.map(i=>N[i].y);
  const x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...ys), y1=Math.max(...ys);
  const px = v => 8 + 84*(v-x0)/((x1-x0)||1);
  const py = v => 92 - 84*(v-y0)/((y1-y0)||1);   // SVG y grows downward

  let svg = '';
  for(const id of ids)
    for(const nb of N[id].neighbors)
      if(id < nb) svg += `<line x1="${px(N[id].x)}" y1="${py(N[id].y)}"
           x2="${px(N[nb].x)}" y2="${py(N[nb].y)}" stroke="#2b323d" stroke-width="0.5"/>`;
  for(const id of ids){
    const n = nodes[id] || {status:'waiting', total_queue:0};
    const c = {ok:'#3fb950',degraded:'#d29922',dead:'#f85149',waiting:'#6e7681'}[n.status];
    const r = 1.6 + Math.min(3.4, Math.sqrt(n.total_queue||0)/3.2);
    svg += `<circle cx="${px(N[id].x)}" cy="${py(N[id].y)}" r="${r}" fill="${c}"
             stroke="#12151a" stroke-width="0.4"/>`;
    svg += `<text x="${px(N[id].x)}" y="${py(N[id].y)-r-1.1}" fill="#8b98a8"
             font-size="2.4" text-anchor="middle">${id}</text>`;
  }
  document.getElementById('map').innerHTML = svg;

  // ---- table ----
  document.getElementById('rows').innerHTML = ids.map(id=>{
    const n = nodes[id] || {};
    const nb = Object.entries(n.neighbor_status||{});
    const nbTxt = nb.length ? nb.map(([k,v])=>
        v==='ok' ? `<span style="color:var(--ok)">&#9679;</span>`
      : v==='stale' ? `<span style="color:var(--warn)">&#9679;</span>`
      : `<span style="color:var(--dead)">&#9679;</span>`).join(' ')
      : '<span style="color:var(--idle)">none</span>';
    return `<tr>
      <td class="mono"><span class="dot s-${n.status}"></span>${id}</td>
      <td class="mono">${n.phase ?? '-'}</td>
      <td class="mono">${n.total_queue ?? '-'}</td>
      <td class="mono">${describeAction(s.action_mode, n.action, n.phase)}</td>
      <td>${nbTxt}</td>
      <td class="mono">${n.decide_ms!=null?n.decide_ms.toFixed(1):'-'}</td>
      <td class="mono">${n.fallbacks||0}</td>
      <td><button onclick="kill('${id}')" ${n.pid&&n.status!=='dead'?'':'disabled'}>kill</button></td>
    </tr>`;
  }).join('');

  // ---- chart ----
  const h = s.history;
  if(h.length > 1){
    const maxY = Math.max(...h.map(p=>p.delay_veh_h),
                          s.metrics.fixed_time_delay_veh_h || 0) * 1.1 || 1;
    const maxX = h[h.length-1].step || 1;
    const pts = h.map(p=>`${100*p.step/maxX},${34-32*p.delay_veh_h/maxY}`).join(' ');
    let c = `<polyline points="${pts}" fill="none" stroke="#58a6ff" stroke-width="0.6"/>`;
    const fb = s.metrics.fixed_time_delay_veh_h;
    if(fb){
      const y = 34-32*fb/maxY;
      c += `<line x1="0" y1="${y}" x2="100" y2="${y}" stroke="#f85149"
             stroke-width="0.4" stroke-dasharray="1.5 1.5"/>`;
    }
    document.getElementById('chart').innerHTML = c;
  }
}
async function kill(tls){
  if(!confirm('Kill the controller at '+tls+'?\\nIt will fall back to fixed-time.')) return;
  await fetch('/api/kill/'+tls, {method:'POST'});
}
tick(); setInterval(tick, 500);
</script></body></html>"""


def create_app(bridge):
    app = Flask(__name__)
    app.logger.disabled = True

    @app.get("/")
    def index():
        return PAGE

    @app.get("/api/topology")
    def topology():
        return jsonify(bridge.topo)

    @app.get("/api/state")
    def state():
        with bridge.lock:
            s = dict(bridge.state)
            # only the tail is plotted; sending 240 points every 500 ms is
            # pointless and the chart cannot resolve them anyway
            s["history"] = s["history"][-400:]
            s["nodes"] = {k: dict(v) for k, v in s["nodes"].items()}
        return jsonify(s)

    @app.post("/api/kill/<tls>")
    def kill(tls):
        with bridge.lock:
            node = bridge.state["nodes"].get(tls)
            pid = node["pid"] if node else None
        if not pid:
            return jsonify({"ok": False, "error": "no pid registered"}), 404
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as e:
            return jsonify({"ok": False, "error": str(e)}), 500
        print(f">> dashboard killed {tls} (pid {pid}) - it will fall back to fixed-time")
        return jsonify({"ok": True, "tls": tls, "pid": pid})

    return app


def start_dashboard(bridge, port):
    app = create_app(bridge)
    t = threading.Thread(
        target=lambda: app.run(host="127.0.0.1", port=port, debug=False,
                               use_reloader=False, threaded=True),
        daemon=True)
    t.start()
    return t
