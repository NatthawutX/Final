"""
Web server for the operator console. Runs as a thread inside the bridge
process, like the old monitoring dashboard, because that is where the field
state lives.

Pages:  /login  /  (console)  /runs  /report/<id>  /account  /admin/users
API:    GET /api/state, /api/layout ; POST /api/run/*, /api/junction/<tls>/*,
        /api/kill/<tls>, /api/users/*

Every POST is checked against the caller's role on the server, not just hidden
in the page: a viewer's browser can send the request, and it is refused.
"""
import csv
import io
import os
import threading
import time
from functools import wraps
from urllib.parse import urlparse

from flask import (Flask, Response, abort, jsonify, redirect, render_template, request,
                   session, url_for)

from console.auth import ROLE_TH, Users, role_at_least, secret_key
from console.engine import (DEMANDS, REPORTED_SEEDS, SCENARIO_TH, SPEEDS, list_runs,
                            load_report, run_audit_path)

HERE = os.path.dirname(os.path.abspath(__file__))


def create_app(bridge):
    app = Flask(__name__, template_folder=os.path.join(HERE, "templates"),
                static_folder=os.path.join(HERE, "static"))
    app.secret_key = secret_key()
    app.logger.disabled = True
    # Lax keeps the session cookie off cross-site POSTs (with the Origin check
    # below, that is the CSRF defence: the API reads JSON from any body).
    app.config.update(SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True)
    users = Users()
    bridge.users = users
    failed = {}                       # (client, username) -> [count, first failure time]
    MAX_FAILS, LOCK_S = 5, 600

    def client_ip():
        # behind a Cloudflare tunnel every request comes from localhost; the
        # tunnel puts the real address in CF-Connecting-IP
        if request.remote_addr in ("127.0.0.1", "::1"):
            return request.headers.get("CF-Connecting-IP", request.remote_addr)
        return request.remote_addr

    @app.before_request
    def same_origin_only():
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if origin and urlparse(origin).netloc != request.host:
                abort(403)

    def current_user():
        name = session.get("user")
        u = users.get(name) if name else None
        if name and not u:            # account deleted while logged in
            session.clear()
        return u

    def need(role, api=True):
        def deco(f):
            @wraps(f)
            def wrapper(*a, **kw):
                u = current_user()
                if not u:
                    return (jsonify(ok=False, error="กรุณาเข้าสู่ระบบ"), 401) if api \
                        else redirect(url_for("login", next=request.path))
                if not role_at_least(u["role"], role):
                    return (jsonify(ok=False, error="บัญชีนี้ไม่มีสิทธิ์ทำรายการนี้"), 403) if api \
                        else abort(403)
                # a first-start or admin-reset password must be changed before
                # anything else - enforced here, not only in the page
                if u.get("must_change") and f.__name__ != "account":
                    return (jsonify(ok=False, error="ต้องเปลี่ยนรหัสผ่านก่อนใช้งาน"), 403) if api \
                        else redirect(url_for("account"))
                bridge.touch(u["username"])
                return f(u, *a, **kw)
            return wrapper
        return deco

    def act(fn):
        """Run a bridge command and turn its ValueError into a Thai message."""
        try:
            out = fn()
            return jsonify(ok=True, result=out)
        except ValueError as e:
            return jsonify(ok=False, error=str(e)), 400

    @app.context_processor
    def globals_():
        return {"me": current_user(), "ROLE_TH": ROLE_TH}

    # ------------------------------------------------------------------ pages

    @app.route("/login", methods=["GET", "POST"])
    def login():
        error = None
        if request.method == "POST":
            name = request.form.get("username", "").strip()
            key = (client_ip(), name.lower())
            n, since = failed.get(key, (0, 0.0))
            if n >= MAX_FAILS and time.time() - since < LOCK_S:
                error = "ใส่รหัสผ่านผิดหลายครั้ง กรุณารอ 10 นาทีแล้วลองใหม่"
                return render_template("login.html", error=error), 429
            if users.check(name, request.form.get("password", "")):
                failed.pop(key, None)
                session.clear()
                session["user"] = name
                bridge.touch(name)
                bridge.log(name, "เข้าสู่ระบบ")
                nxt = request.args.get("next", "/")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
            if n >= MAX_FAILS or time.time() - since >= LOCK_S:
                n, since = 0, time.time()
            failed[key] = (n + 1, since)
            error = "ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง"
        return render_template("login.html", error=error)

    @app.get("/logout")
    def logout():
        u = current_user()
        if u:
            bridge.release_user(u["username"], "ออกจากระบบ")
            bridge.log(u["username"], "ออกจากระบบ")
        session.clear()
        return redirect(url_for("login"))

    @app.get("/")
    @need("viewer", api=False)
    def index(me):
        return render_template("index.html", scenarios=SCENARIO_TH, demands=list(DEMANDS),
                               speeds=SPEEDS, seeds=list(REPORTED_SEEDS))

    @app.get("/runs")
    @need("viewer", api=False)
    def runs(me):
        return render_template("runs.html", runs=list_runs())

    @app.get("/report/<run_id>")
    @need("viewer", api=False)
    def report(me, run_id):
        r = load_report(run_id)
        if not r:
            abort(404)
        audit = []
        p = run_audit_path(run_id)
        if p:
            with open(p, encoding="utf-8-sig", newline="") as f:
                audit = list(csv.DictReader(f))
        return render_template("report.html", r=r, audit=audit)

    @app.route("/account", methods=["GET", "POST"])
    @need("viewer", api=False)
    def account(me):
        msg, error = None, None
        if request.method == "POST":
            if not users.check(me["username"], request.form.get("old", "")):
                error = "รหัสผ่านเดิมไม่ถูกต้อง"
            elif request.form.get("new") != request.form.get("new2"):
                error = "รหัสผ่านใหม่สองช่องไม่ตรงกัน"
            else:
                try:
                    users.set_password(me["username"], request.form.get("new", ""))
                    bridge.log(me["username"], "เปลี่ยนรหัสผ่านตัวเอง")
                    msg = "เปลี่ยนรหัสผ่านแล้ว"
                except ValueError as e:
                    error = str(e)
        return render_template("account.html", msg=msg, error=error)

    @app.get("/admin/users")
    @need("admin", api=False)
    def admin_users(me):
        return render_template("users.html", users=users.all())

    # -------------------------------------------------------------------- API

    @app.get("/api/layout")
    @need("viewer")
    def api_layout(me):
        return jsonify(bridge.layout or {})

    @app.get("/api/state")
    @need("viewer")
    def api_state(me):
        with bridge.lock:
            s = dict(bridge.state)
            s["history"] = s["history"][-240:]
            s["nodes"] = {k: dict(v) for k, v in s["nodes"].items()}
            s["run"] = dict(s["run"])
        import time as _t
        nd = s["run"].get("next_decision_at")
        s["run"]["decision_in"] = None if nd is None else max(0.0, nd - _t.time())
        s["me"] = {"username": me["username"], "name": me.get("name", me["username"]),
                   "role": me["role"], "must_change": me.get("must_change", False)}
        s["layout_ready"] = bridge.layout is not None
        return jsonify(s)

    # Runs: any signed-in user may start one when the simulation is idle (a
    # viewer otherwise has nothing to watch); a viewer may stop or pace only a
    # run they started. Signals stay operator-only below.
    @app.post("/api/run/start")
    @need("viewer")
    def api_start(me):
        return act(lambda: bridge.start_run(request.get_json(force=True) or {}, me["username"]))

    @app.post("/api/run/stop")
    @need("viewer")
    def api_stop(me):
        return act(lambda: bridge.stop_run(me["username"], me["role"]))

    @app.post("/api/run/speed")
    @need("viewer")
    def api_speed(me):
        return act(lambda: bridge.set_speed((request.get_json(force=True) or {}).get("speed"),
                                            me["username"], me["role"]))

    @app.post("/api/run/pause")
    @need("viewer")
    def api_pause(me):
        return act(lambda: bridge.set_pause((request.get_json(force=True) or {}).get("paused"),
                                            me["username"], me["role"]))

    @app.post("/api/junction/<tls>/mode")
    @need("operator")
    def api_mode(me, tls):
        return act(lambda: bridge.set_mode(tls, (request.get_json(force=True) or {}).get("mode"),
                                           me["username"]))

    @app.post("/api/junction/<tls>/phase")
    @need("operator")
    def api_phase(me, tls):
        return act(lambda: bridge.command_phase(
            tls, (request.get_json(force=True) or {}).get("phase"), me["username"]))

    @app.post("/api/kill/<tls>")
    @need("admin")
    def api_kill(me, tls):
        return act(lambda: bridge.kill(tls, me["username"]))

    # ---- account management (admin)

    @app.post("/api/users/add")
    @need("admin")
    def api_user_add(me):
        d = request.get_json(force=True) or {}

        def do():
            users.add(d.get("username", ""), d.get("password", ""), d.get("role", "operator"),
                      d.get("name", ""))
            bridge.log(me["username"], "เพิ่มบัญชีผู้ใช้",
                       detail=f"{d.get('username')} ({ROLE_TH.get(d.get('role'), '')})")
        return act(do)

    @app.post("/api/users/<name>/role")
    @need("admin")
    def api_user_role(me, name):
        role = (request.get_json(force=True) or {}).get("role")

        def do():
            users.set_role(name, role)
            bridge.log(me["username"], "เปลี่ยนบทบาทผู้ใช้", detail=f"{name} -> {ROLE_TH.get(role)}")
        return act(do)

    @app.post("/api/users/<name>/password")
    @need("admin")
    def api_user_password(me, name):
        pw = (request.get_json(force=True) or {}).get("password", "")

        def do():
            users.set_password(name, pw)
            bridge.log(me["username"], "ตั้งรหัสผ่านใหม่ให้ผู้ใช้", detail=name)
        return act(do)

    @app.post("/api/users/<name>/delete")
    @need("admin")
    def api_user_delete(me, name):
        def do():
            if name == me["username"]:
                raise ValueError("ลบบัญชีที่กำลังใช้อยู่ไม่ได้")
            bridge.release_user(name, "บัญชีถูกลบ")
            users.delete(name)
            bridge.log(me["username"], "ลบบัญชีผู้ใช้", detail=name)
        return act(do)

    # ---- exports

    @app.get("/export/<run_id>/audit.csv")
    @need("viewer")
    def export_audit(me, run_id):
        p = run_audit_path(run_id)
        if not p:
            abort(404)
        with open(p, encoding="utf-8-sig") as f:
            data = f.read()
        return Response("﻿" + data, mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=audit_{run_id}.csv"})

    @app.get("/export/<run_id>/report.csv")
    @need("viewer")
    def export_report(me, run_id):
        r = load_report(run_id)
        if not r:
            abort(404)
        buf = io.StringIO()
        w = csv.writer(buf)
        refs = r.get("references", {})
        keys = list(refs)
        w.writerow(["ตัวชี้วัด", "หน่วย", "รอบนี้"] + [refs[k]["label"] for k in keys])
        for key, label, unit, _ in r["metric_spec"]:
            w.writerow([label, unit, r["metrics"].get(key)]
                       + [refs[k]["values"].get(key) for k in keys])
        w.writerow([])
        w.writerow(["แยก", "เวลาที่คนคุม (นาที)", "รอบที่ใช้คำสั่งคน", "รอบที่ใช้โหมดสำรอง"])
        for p in r["per_junction"]:
            w.writerow([p["label"], p["operator_minutes"], p["operator_steps"], p["fallback_steps"]])
        return Response("﻿" + buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=report_{run_id}.csv"})

    return app


def start_console(bridge, port):
    import logging
    # one line per poll would bury the bridge's own progress output
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app = create_app(bridge)
    # Loopback only, on purpose: to share the console, put a tunnel in front of
    # it (console_share.ps1, Cloudflare) rather than opening a port.
    try:
        from waitress import serve        # a production WSGI server, if installed

        def run():
            serve(app, host="127.0.0.1", port=port, threads=8, _quiet=True)
    except ImportError:
        def run():
            app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False, threaded=True)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t
