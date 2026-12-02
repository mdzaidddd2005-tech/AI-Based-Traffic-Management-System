# SignalSense backend and RL demo

| File | Purpose |
|---|---|
| `app.py` | Flask REST API with SQLite incident storage |
| `rl_agent.py` | Q-learning signal controller, trains and compares against baselines |
| `q_table.json` | Trained Q-table (regenerate with `python rl_agent.py`) |

## Run
```
pip install -r requirements.txt
python rl_agent.py      # train, evaluate, save q_table.json
python app.py           # API at http://127.0.0.1:5000
```

## Endpoints
| Method | Path | Notes |
|---|---|---|
| GET | `/api/intersections` | Nine junctions with load, speed, green time, mode |
| POST | `/api/signals/<id>` | Body `{"mode":"AI"\|"Fixed"\|"Manual"}` |
| GET | `/api/incidents` | Stored in SQLite |
| POST | `/api/incidents` | Body `{"type":"car fire","where":"Lake View"}`, auto-severity |
| GET | `/api/predict?hour=8` | Hourly volume forecast (profile based) |
| POST | `/api/recommend` | Body `{"queues":[N,S,E,W],"phase":0,"green_time":12}` returns keep or switch |

## Connect the dashboard
In `ai-traffic-management.html`, replace the body of `API.call` with a `fetch("http://127.0.0.1:5000"+path, ...)` call. CORS is already enabled.

## Safety layer
Every controller, including the RL agent, is bound by a 6 s minimum green, a 2 s clearance gap and a 45 s maximum green.
