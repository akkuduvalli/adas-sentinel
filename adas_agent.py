"""
adas_agent.py
Agentic AI Reasoning Layer

The agent receives a FusionResult and decides on a defensive action.
For running with Claude AI reasoning, set ANTHROPIC_API_KEY.

Defensive actions for ADAS context:
  LOG        — record anomaly, continue normal ADAS operation
  ALERT      — warn driver, flag for telemetry upload
  DEGRADE    — reduce ADAS reliance on the suspect sensor (graceful degradation)
  OVERRIDE   — disable the suspect sensor, switch to redundant modality
  SAFE_STOP  — initiate controlled safe stop (highest severity)
"""

import os
import json
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from adas_detection import FusionResult


class DefensiveAction(str, Enum):
    LOG       = "LOG"
    ALERT     = "ALERT"
    DEGRADE   = "DEGRADE"
    OVERRIDE  = "OVERRIDE"
    SAFE_STOP = "SAFE_STOP"


ACTION_DESCRIPTIONS = {
    DefensiveAction.LOG:       "Anomaly recorded. Continuing normal operation.",
    DefensiveAction.ALERT:     "Driver alerted. Telemetry flagged for review.",
    DefensiveAction.DEGRADE:   "Suspect sensor weight reduced. Fusion re-calibrating.",
    DefensiveAction.OVERRIDE:  "Sensor disabled. Switching to redundant modality.",
    DefensiveAction.SAFE_STOP: "Critical threat. Initiating controlled safe stop.",
}

ATTACK_SENSOR_MAP = {
    "GPS_SPOOF":     "GPS",
    "LIDAR_PHANTOM": "LiDAR",
    "LIDAR_BLIND":   "LiDAR",
    "IMU_TAMPER":    "IMU",
    "CAMERA_ADVER":  "Camera",
    "UNKNOWN":       "Unknown",
}


@dataclass
class AgentDecision:
    action:        DefensiveAction
    confidence:    float
    reasoning:     str
    affected_sensor: str
    threat_type:   str
    timestamp:     float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()

    def to_dict(self):
        return {
            "action":          self.action.value,
            "confidence":      self.confidence,
            "reasoning":       self.reasoning,
            "affected_sensor": self.affected_sensor,
            "threat_type":     self.threat_type,
            "timestamp":       self.timestamp,
            "description":     ACTION_DESCRIPTIONS[self.action],
        }


SYSTEM_PROMPT = """You are an autonomous ADAS (Advanced Driver Assistance System) Security Agent.

You receive cross-sensor fusion anomaly reports from a vehicle's sensor suite:
GPS, IMU (accelerometer/gyroscope), LiDAR, Radar, and Camera.

Your job: analyze the fusion result and decide on a defensive action.

Attack types you defend against:
- GPS_SPOOF: attacker broadcasts fake GPS signals (position/speed mismatch with IMU)
- LIDAR_PHANTOM: laser injection creates ghost obstacles (LiDAR/Radar disagreement)
- LIDAR_BLIND: real obstacle removed from LiDAR return (Radar detects it, LiDAR doesn't)
- IMU_TAMPER: falsified accelerometer/gyro to hide a maneuver (GPS path contradicts IMU)
- CAMERA_ADVER: adversarial patch degrades camera classification (low conf + LiDAR density mismatch)

Defensive actions (escalating severity):
  LOG       — low confidence anomaly, log and continue
  ALERT     — suspicious, warn driver and flag telemetry
  DEGRADE   — reduce sensor weight in fusion, rely more on others
  OVERRIDE  — disable suspect sensor, switch to redundant modality
  SAFE_STOP — critical threat to vehicle safety, initiate controlled stop

Safety principle: err toward caution. A false SAFE_STOP is annoying. A missed attack is dangerous.

Respond ONLY with JSON:
{
  "threat_type": "<GPS_SPOOF|LIDAR_PHANTOM|LIDAR_BLIND|IMU_TAMPER|CAMERA_ADVER|FALSE_POSITIVE>",
  "affected_sensor": "<GPS|LiDAR|IMU|Camera|Unknown>",
  "action": "<LOG|ALERT|DEGRADE|OVERRIDE|SAFE_STOP>",
  "confidence": <0.0-1.0>,
  "reasoning": "<one clear sentence>"
}"""


class ADASAgent:
    def __init__(self):
        self._api_key = os.environ.get("ANTHROPIC_API_KEY")
        self._incident_history: list[dict] = []
        self._disabled_sensors: set[str] = set()
        self._action_counts = {a.value: 0 for a in DefensiveAction}

    # deciding action based on rules rather than reasoning (fallback without claude)
    def _rule_based_decide(self, result: FusionResult) -> dict:
        comp   = result.composite
        attack = result.likely_attack
        sensor = ATTACK_SENSOR_MAP.get(attack, "Unknown")

        if sensor in self._disabled_sensors:
            return {"threat_type": attack, "affected_sensor": sensor,
                    "action": "LOG", "confidence": 0.9,
                    "reasoning": f"{sensor} already disabled — continuing on redundant sensors."}

        if comp >= 0.75:
            if attack in ("LIDAR_BLIND", "LIDAR_PHANTOM"):
                action = "SAFE_STOP"
                reason = f"High-confidence {attack} ({comp:.2f}) — obstacle data unreliable, initiating safe stop."
            elif attack == "GPS_SPOOF":
                action = "OVERRIDE"
                reason = f"GPS spoof confirmed ({comp:.2f}) — disabling GPS, switching to IMU dead-reckoning."
            else:
                action = "OVERRIDE"
                reason = f"{attack} at score {comp:.2f} — disabling suspect sensor, engaging redundant modality."
        elif comp >= 0.45:
            action = "DEGRADE"
            reason = f"Suspicious {attack} pattern (score {comp:.2f}) — reducing {sensor} weight in fusion."
        else:
            action = "ALERT" if comp > 0.25 else "LOG"
            reason = f"Anomaly score {comp:.2f} — low confidence, logging and alerting driver."

        return {"threat_type": attack, "affected_sensor": sensor,
                "action": action, "confidence": round(min(0.99, comp + 0.12), 2),
                "reasoning": reason}

    # call claude for AI agent based decision making
    def _call_claude(self, result: FusionResult) -> dict:
        import urllib.request
        prompt = json.dumps({
            "composite_score": result.composite,
            "threat_level":    result.threat_level,
            "likely_attack":   result.likely_attack,
            "detector_scores": [{"detector": s.detector, "score": s.score,
                                  "reason": s.reason} for s in result.scores],
            "disabled_sensors": list(self._disabled_sensors),
            "recent_incidents": self._incident_history[-3:],
        }, indent=2)

        payload = json.dumps({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 300,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}]
        }).encode()

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={"Content-Type": "application/json",
                     "anthropic-version": "2023-06-01",
                     "x-api-key": self._api_key},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        text = data["content"][0]["text"].strip().strip("```json").strip("```").strip()
        return json.loads(text)

    # analyze the defensive action at each timestamp
    def analyze(self, result: FusionResult) -> AgentDecision:
        try:
            if self._api_key:
                response = self._call_claude(result)
            else:
                response = self._rule_based_decide(result)
        except Exception as e:
            response = self._rule_based_decide(result)
            response["reasoning"] += f" [fallback: {e}]"

        action   = DefensiveAction(response.get("action", "LOG"))
        decision = AgentDecision(
            action=action,
            confidence=float(response.get("confidence", 0.5)),
            reasoning=response.get("reasoning", ""),
            affected_sensor=response.get("affected_sensor", "Unknown"),
            threat_type=response.get("threat_type", "UNKNOWN"),
        )

        if action == DefensiveAction.OVERRIDE:
            self._disabled_sensors.add(decision.affected_sensor)

        self._action_counts[action.value] = self._action_counts.get(action.value, 0) + 1
        self._incident_history.append({
            "timestamp":   decision.timestamp,
            "action":      action.value,
            "threat_type": decision.threat_type,
            "sensor":      decision.affected_sensor,
            "composite":   result.composite,
        })

        return decision

    @property
    def stats(self) -> dict:
        return {
            "total_incidents":   len(self._incident_history),
            "disabled_sensors":  list(self._disabled_sensors),
            "action_counts":     self._action_counts,
        }
