# ADAS Sentinel

**Agentic AI defense system for ADAS sensor spoofing detection.**
ECE-202C IoT Security Final Project

## Key Concept: Cross-Sensor Fusion Defense

Single-sensor anomaly detection is weak — an attacker only needs to fool one sensor.
ADAS Sentinel's insight is **fusion**: detecting contradictions *between* sensors
that no individual sensor could catch alone.

```
GPS ──────┐
IMU ──────┤──► Fusion Engine ──► Composite Score ──► AI Agent ──► Action
LiDAR ────┤         ↑
Radar ────┤    Cross-validation
Camera ───┘    (catches contradictions)
```

## Attack Types & Detection

| Attack         | What happens                              | How it's caught                      |
|----------------|-------------------------------------------|---------------------------------------|
| `gps_spoof`    | Fake GPS position/speed broadcast         | GPS speed contradicts IMU acceleration |
| `lidar_phantom`| Laser injection creates ghost obstacle    | LiDAR close, Radar shows clear        |
| `lidar_blind`  | Real obstacle removed from LiDAR return   | Radar detects it, LiDAR doesn't       |
| `imu_tamper`   | Falsified gyro/accel hides a maneuver     | GPS path curves, IMU says straight    |
| `camera_adver` | Adversarial patch degrades classifier     | Low cam confidence + high LiDAR density |

## Fusion Detectors

1. **GPS–IMU Consistency** — GPS speed vs. IMU dead-reckoning
2. **LiDAR–Radar Cross-Check** — independent modalities must agree on obstacles
3. **Camera–LiDAR Agreement** — visual classification vs. point cloud density
4. **GPS Physics Plausibility** — impossible position jumps or speeds
5. **IMU Coherence** — rolling yaw history vs. GPS path curvature

## Agentic Loop

```
PERCEIVE → ANALYZE → REASON → ACT → LOOP
```

Defensive actions (escalating severity):

| Action     | Trigger                    | Effect                                 |
|------------|----------------------------|----------------------------------------|
| LOG        | Score < 0.40               | Record, continue                       |
| ALERT      | Score 0.25–0.45            | Warn driver, flag telemetry            |
| DEGRADE    | Score 0.40–0.65            | Reduce sensor weight in fusion         |
| OVERRIDE   | Score > 0.65               | Disable sensor, use redundant modality |
| SAFE_STOP  | LiDAR blind/phantom threat | Controlled stop (safety critical)      |

## Files

```
adas-sentinel/
├── server.py          ← Flask backend + API
├── adas_simulator.py  ← Vehicle + sensor simulation
├── adas_detection.py  ← Cross-sensor fusion detection engine
├── adas_agent.py      ← Agentic AI reasoning + defensive actions
├── static/
│   └── index.html     ← Dashboard frontend
└── README.md
```

## How to run with Real Claude AI Reasoning

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=my_key
python server.py  
# open http://localhost:5000
```
