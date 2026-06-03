"""
server.py
ADAS Sentinel — Local Dashboard Server

pip install flask
python server.py
→ http://localhost:5000
"""

import time
import threading
from flask import Flask, jsonify, request, send_from_directory

from adas_simulator import ADASSimulator, AttackType
from adas_detection import FusionEngine, FusionResult
from adas_agent import ADASAgent, DefensiveAction

app = Flask(__name__, static_folder="static")

sim    = ADASSimulator()
engine = FusionEngine()
agent  = ADASAgent()

state = {
    "readings":       0,
    "anomalies":      0,
    "threats":        0,
    "safe_stops":     0,
    "incident_log":   [],
    "score_history":  [],
    "pending_attack": None,
    "disabled_sensors": set(),
    "lock": threading.Lock(),
}

# Warm up
print("Warming up ADAS baselines...")
for _ in range(20):
    f = sim.read(AttackType.NONE)
    engine.process(f)
print("Ready → http://localhost:5000")


def fusion_to_dict(result: FusionResult) -> dict:
    return {
        "composite":    result.composite,
        "threat_level": result.threat_level,
        "flagged":      result.flagged,
        "likely_attack": result.likely_attack,
        "top_reason":   result.top_reason,
        "scores": {s.detector: {"score": s.score, "reason": s.reason}
                   for s in result.scores},
        "frame": result.frame.to_dict(),
    }


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/tick")
def tick():
    with state["lock"]:
        attack_str = state.pop("pending_attack", None)

    attack = AttackType.NONE
    if attack_str:
        try:
            attack = AttackType(attack_str)
        except ValueError:
            pass

    frame  = sim.read(attack)
    result = engine.process(frame)

    with state["lock"]:
        state["readings"] += 1
        hist = state["score_history"]
        hist.append(round(result.composite, 3))
        if len(hist) > 60:
            hist.pop(0)

        decision = None
        incident  = None

        if result.flagged or attack != AttackType.NONE:
            state["anomalies"] += 1
            if result.threat_level == "threat":
                state["threats"] += 1

            decision = agent.analyze(result)

            if decision.action == DefensiveAction.SAFE_STOP:
                state["safe_stops"] += 1
            if decision.action == DefensiveAction.OVERRIDE:
                state["disabled_sensors"].add(decision.affected_sensor)

            incident = {
                "ts":            time.strftime("%H:%M:%S"),
                "action":        decision.action.value,
                "threat_type":   decision.threat_type,
                "sensor":        decision.affected_sensor,
                "reasoning":     decision.reasoning,
                "composite":     result.composite,
                "description":   decision.to_dict()["description"],
            }
            state["incident_log"].insert(0, incident)
            state["incident_log"] = state["incident_log"][:40]

        return jsonify({
            "fusion":   fusion_to_dict(result),
            "decision": decision.to_dict() if decision else None,
            "incident": incident,
            "score_history": state["score_history"][-40:],
            "stats": {
                "readings":    state["readings"],
                "anomalies":   state["anomalies"],
                "threats":     state["threats"],
                "safe_stops":  state["safe_stops"],
                "disabled":    list(state["disabled_sensors"]),
            },
            "incident_log": state["incident_log"][:15],
        })


@app.route("/api/attack", methods=["POST"])
def inject():
    data = request.get_json(silent=True) or {}
    with state["lock"]:
        state["pending_attack"] = data.get("type", "gps_spoof")
    return jsonify({"ok": True})


@app.route("/api/reset", methods=["POST"])
def reset():
    global sim, engine, agent
    sim    = ADASSimulator()
    engine = FusionEngine()
    agent  = ADASAgent()
    with state["lock"]:
        state.update({
            "readings": 0, "anomalies": 0, "threats": 0, "safe_stops": 0,
            "incident_log": [], "score_history": [],
            "pending_attack": None, "disabled_sensors": set(),
        })
    for _ in range(20):
        engine.process(sim.read(AttackType.NONE))
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
