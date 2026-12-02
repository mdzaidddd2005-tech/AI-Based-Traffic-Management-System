"""SignalSense backend: REST API for the dashboard (Flask + SQLite, stdlib only otherwise).

Run:  pip install -r requirements.txt && python app.py      (http://127.0.0.1:5000)
"""
import json, os, random, re, sqlite3
from datetime import datetime
from flask import Flask, g, jsonify, request
import rl_agent

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "traffic.db")
BASE = [120, 80, 60, 50, 70, 180, 420, 780, 950, 720, 560, 540, 600, 580, 560, 640, 820, 990, 880, 640, 460, 330, 230, 160]
NAMES = ["Central Square", "Ring Road North", "Tech Park Gate", "Market Cross", "Station Road",
         "Lake View", "Airport Link", "University Ave", "Harbour Bridge"]
MODES = {"AI", "Fixed", "Manual"}
HIGH = re.compile(r"fire|collision|accident|crash|injur", re.I)
MED = re.compile(r"breakdown|stall|flood|signal|block", re.I)

app = Flask(__name__)
Q = json.load(open(rl_agent.PATH)) if os.path.exists(rl_agent.PATH) else {}
JUNCTIONS = [{"id": i + 1, "name": n, "x": i % 3, "y": i // 3, "load": random.uniform(.2, .8),
              "mode": "AI", "green": 25, "speed": 30} for i, n in enumerate(NAMES)]


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("""CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT, location TEXT, severity TEXT, time TEXT, status TEXT DEFAULT 'Open')""")
    return g.db


@app.teardown_appcontext
def close(_):
    d = g.pop("db", None)
    if d: d.close()


@app.after_request
def cors(r):                                  # lets the HTML dashboard call the API from another origin
    r.headers["Access-Control-Allow-Origin"] = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return r


def err(msg, code):
    return jsonify(error=msg), code


def severity(text):
    return "High" if HIGH.search(text) else "Medium" if MED.search(text) else "Low"


def tick():
    target = BASE[datetime.now().hour] / 990
    for j in JUNCTIONS:
        d = (target * .8 + .1 - j["load"]) * .25 + random.uniform(-.08, .08)
        d += {"AI": -.05, "Manual": .03}.get(j["mode"], 0)
        j["load"] = min(.98, max(.05, j["load"] + d))
        j["speed"] = round(48 - j["load"] * 38)
        j["green"] = round(15 + j["load"] * 35) if j["mode"] == "AI" else 25


@app.get("/api/intersections")
def intersections():
    tick()
    return jsonify(JUNCTIONS)


@app.post("/api/signals/<int:jid>")
def set_mode(jid):
    j = next((j for j in JUNCTIONS if j["id"] == jid), None)
    mode = (request.get_json(silent=True) or {}).get("mode")
    if not j: return err("intersection not found", 404)
    if mode not in MODES: return err("mode must be AI, Fixed or Manual", 422)
    j["mode"] = mode
    return jsonify(j)


@app.get("/api/incidents")
def list_incidents():
    rows = db().execute("SELECT * FROM incidents ORDER BY id DESC").fetchall()
    return jsonify([dict(r) for r in rows])


@app.post("/api/incidents")
def add_incident():
    b = request.get_json(silent=True) or {}
    if not b.get("type") or not b.get("where"): return err("type and where are required", 422)
    sev = severity(b["type"])
    cur = db().execute("INSERT INTO incidents(type,location,severity,time) VALUES(?,?,?,?)",
                       (b["type"][:120], b["where"][:80], sev, datetime.now().strftime("%H:%M")))
    db().commit()
    if sev == "High":
        for j in JUNCTIONS:
            if j["name"] == b["where"]: j["load"] = min(.98, j["load"] + .25)
    return jsonify(id=cur.lastrowid, severity=sev), 201


@app.get("/api/predict")
def predict():
    try:
        h = int(request.args["hour"])
        assert 0 <= h <= 23
    except (KeyError, ValueError, AssertionError):
        return err("hour must be an integer 0-23", 400)
    v = BASE[h]
    return jsonify(hour=h, expected_vehicles=round(v * random.uniform(.95, 1.05)),
                   congestion="High" if v > 800 else "Medium" if v > 500 else "Low")


@app.post("/api/recommend")
def recommend():
    """Body: {"queues":[N,S,E,W], "phase":0|1, "green_time":seconds} -> keep or switch."""
    b = request.get_json(silent=True) or {}
    try:
        q, ph, t = [int(x) for x in b["queues"]], int(b["phase"]), float(b.get("green_time", 0))
        assert len(q) == 4 and ph in (0, 1) and min(q) >= 0
    except (KeyError, ValueError, TypeError, AssertionError):
        return err("need queues [N,S,E,W], phase 0 or 1, optional green_time", 422)
    a = rl_agent.choose(Q, q[0] + q[1], q[2] + q[3], ph, t)
    src = "q-learning"
    if a is None:
        j = rl_agent.Junction(); j.q, j.ph, j.t = q, ph, t
        a, src = int(rl_agent.rule_policy(j)), "queue-rule"
    if t < rl_agent.MIN_GREEN: a = 0                     # safety layer
    if t >= rl_agent.MAX_GREEN: a = 1
    return jsonify(action="switch" if a else "keep", source=src)


if __name__ == "__main__":
    app.run(debug=True)
