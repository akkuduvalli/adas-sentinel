"""
adas_detection.py
ADAS Sentinel - Cross-Sensor Fusion Detection Engine

THE KEY INSIGHT: Individual sensor anomaly detection is weak.
Real ADAS security requires FUSION — detecting contradictions
between sensors that no single sensor could catch alone.

Detectors implemented:
  1. GPS-IMU Consistency      : GPS speed/heading vs IMU dead-reckoning
  2. LiDAR-Radar Cross-Check  : Do both sensors agree on obstacle distance?
  3. Camera-LiDAR Agreement   : Does camera confidence match LiDAR density?
  4. GPS Physics Plausibility  : Is the reported GPS speed physically possible?
  5. IMU Motion Coherence      : Is the IMU data internally self-consistent?

Each detector returns an AnomalyScore. The fusion engine combines them
into a composite threat score and likely attack classification.

Class References: M3/M4 Sensor Security, M2 Cryptography (sensor authentication)
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

from adas_simulator import SensorFrame, AttackType


@dataclass
class AnomalyScore:
    detector:  str
    score:     float         # 0.0 clean → 1.0 definite anomaly
    reason:    str
    evidence:  dict


@dataclass
class FusionResult:
    frame:        SensorFrame
    scores:       list[AnomalyScore]
    composite:    float
    threat_level: str          # "clean" | "suspicious" | "threat"
    flagged:      bool
    likely_attack: str         # best guess at attack type

    @property
    def top_reason(self) -> str:
        if not self.scores:
            return "no anomaly"
        return max(self.scores, key=lambda s: s.score).reason


# ── Detector implementations ──────────────────────────────────────────────────

class GPSIMUConsistencyDetector:
    """
    Compares GPS reported speed against IMU derived speed via dead reckoning.
    A large discrepancy means one of them is lying -> likely GPS spoofing.

    Also compares GPS heading change between ticks against IMU yaw integral.
    """
    def __init__(self):
        self._last_lat: Optional[float] = None
        self._last_lon: Optional[float] = None
        self._last_ts:  Optional[float] = None

    def analyze(self, frame: SensorFrame) -> Optional[AnomalyScore]:
        dt = 0.9  # tick interval seconds

        # Speed check: GPS speed vs IMU-integrated speed approximation
        # IMU gives acceleration; integrate once to get Δv
        imu_speed_change = abs(frame.imu_accel * dt)
        gps_speed = frame.gps_speed

        # If GPS shows very high speed but IMU accel is near zero over many ticks,
        # the speeds are inconsistent
        speed_anomaly = 0.0
        if gps_speed > 25 and imu_speed_change < 0.5:
            # GPS says fast, IMU says barely accelerating from rest — suspicious
            ratio = gps_speed / max(1, imu_speed_change * 10)
            speed_anomaly = min(1.0, (ratio - 2) / 8)

        # Heading change check (if we have a previous GPS position)
        heading_anomaly = 0.0
        if self._last_lat and self._last_lon:
            dlat = frame.gps_lat - self._last_lat
            dlon = frame.gps_lon - self._last_lon
            gps_dist = math.sqrt((dlat * 111320)**2 + (dlon * 111320 * math.cos(math.radians(frame.gps_lat)))**2)

            # GPS-implied speed from position delta
            gps_implied_speed = gps_dist / dt
            speed_diff = abs(gps_implied_speed - frame.gps_speed)

            # Large jump in position inconsistent with reported speed
            if gps_implied_speed > 30 and frame.gps_speed < 20:
                heading_anomaly = min(1.0, (gps_implied_speed - 30) / 20)

        self._last_lat = frame.gps_lat
        self._last_lon = frame.gps_lon
        self._last_ts  = frame.timestamp

        score = max(speed_anomaly, heading_anomaly)
        if score > 0.1:
            return AnomalyScore(
                detector="gps_imu_consistency",
                score=round(score, 3),
                reason=f"GPS speed {frame.gps_speed:.1f} m/s inconsistent with IMU acceleration {frame.imu_accel:.2f} m/s²",
                evidence={"gps_speed": frame.gps_speed, "imu_accel": frame.imu_accel,
                          "speed_anomaly": round(speed_anomaly, 3),
                          "heading_anomaly": round(heading_anomaly, 3)}
            )
        return None


class LiDARRadarCrossCheck:
    """
    Compares LiDAR and Radar obstacle distance readings.
    These are independent sensing modalities (laser vs. radio wave).
    A large disagreement means one is being spoofed or blinded.

    - LIDAR_PHANTOM: LiDAR shows very close object, Radar shows far/nothing
    - LIDAR_BLIND:   LiDAR shows clear, Radar shows close object
    """
    TOLERANCE_M = 8.0  # meters — acceptable disagreement between sensors

    def analyze(self, frame: SensorFrame) -> Optional[AnomalyScore]:
        diff = abs(frame.lidar_dist - frame.radar_dist)
        if diff <= self.TOLERANCE_M:
            return None

        score = min(1.0, (diff - self.TOLERANCE_M) / 20.0)

        if frame.lidar_dist < frame.radar_dist - self.TOLERANCE_M:
            reason = (f"LiDAR reports obstacle at {frame.lidar_dist:.1f}m but "
                      f"Radar shows {frame.radar_dist:.1f}m — possible LiDAR phantom injection")
            attack_hint = "LIDAR_PHANTOM"
        else:
            reason = (f"Radar detects obstacle at {frame.radar_dist:.1f}m but "
                      f"LiDAR shows clear at {frame.lidar_dist:.1f}m — possible LiDAR blinding")
            attack_hint = "LIDAR_BLIND"

        return AnomalyScore(
            detector="lidar_radar_crosscheck",
            score=round(score, 3),
            reason=reason,
            evidence={"lidar_dist": frame.lidar_dist, "radar_dist": frame.radar_dist,
                      "discrepancy_m": round(diff, 2), "attack_hint": attack_hint}
        )


class CameraLiDARAgreement:
    """
    If LiDAR shows high point density (obstacle nearby), camera should
    have high-confidence classification of something.
    Low camera confidence with high LiDAR density → adversarial attack.
    High camera confidence with very low LiDAR density → also suspicious.
    """
    def analyze(self, frame: SensorFrame) -> Optional[AnomalyScore]:
        score = 0.0
        reason = ""

        # Case 1: LiDAR sees dense obstacle, camera is confused
        if frame.lidar_density > 0.5 and frame.cam_conf < 0.4:
            score  = min(1.0, (frame.lidar_density - 0.5) * 2 * (1 - frame.cam_conf))
            reason = (f"LiDAR density {frame.lidar_density:.2f} suggests obstacle but "
                      f"camera confidence only {frame.cam_conf:.2f} — possible adversarial patch")

        # Case 2: Camera very confident but LiDAR sees nothing
        elif frame.cam_conf > 0.85 and frame.lidar_density < 0.15 and frame.cam_class != "clear":
            score  = min(1.0, frame.cam_conf * (0.15 - frame.lidar_density) * 5)
            reason = (f"Camera reports {frame.cam_class} ({frame.cam_conf:.2f} conf) but "
                      f"LiDAR density is {frame.lidar_density:.2f} — ghost detection")

        if score > 0.15:
            return AnomalyScore(
                detector="camera_lidar_agreement",
                score=round(score, 3),
                reason=reason,
                evidence={"cam_class": frame.cam_class, "cam_conf": frame.cam_conf,
                          "lidar_density": frame.lidar_density, "lidar_dist": frame.lidar_dist}
            )
        return None


class GPSPhysicsCheck:
    """
    Checks whether GPS readings are physically plausible.
    A car cannot teleport — large position jumps between ticks are impossible.
    Also checks if GPS speed exceeds maximum plausible vehicle speed.
    """
    MAX_SPEED_MPS    = 50.0   # ~180 km/h absolute cap
    MAX_JUMP_M       = 60.0   # max distance between ticks at full speed

    def __init__(self):
        self._prev_lat: Optional[float] = None
        self._prev_lon: Optional[float] = None

    def analyze(self, frame: SensorFrame) -> Optional[AnomalyScore]:
        score = 0.0
        reason = ""

        # Speed plausibility
        if frame.gps_speed > self.MAX_SPEED_MPS:
            score  = min(1.0, (frame.gps_speed - self.MAX_SPEED_MPS) / 20.0)
            reason = f"GPS speed {frame.gps_speed:.1f} m/s exceeds physical maximum for a vehicle"

        # Position jump plausibility
        if self._prev_lat is not None:
            dlat = frame.gps_lat - self._prev_lat
            dlon = frame.gps_lon - self._prev_lon
            jump_m = math.sqrt((dlat * 111320)**2 +
                               (dlon * 111320 * math.cos(math.radians(frame.gps_lat)))**2)
            if jump_m > self.MAX_JUMP_M:
                jump_score = min(1.0, (jump_m - self.MAX_JUMP_M) / 100.0)
                if jump_score > score:
                    score  = jump_score
                    reason = f"GPS position jumped {jump_m:.1f}m in one tick — impossible for a vehicle"

        self._prev_lat = frame.gps_lat
        self._prev_lon = frame.gps_lon

        if score > 0.1:
            return AnomalyScore(
                detector="gps_physics",
                score=round(score, 3),
                reason=reason,
                evidence={"gps_speed": frame.gps_speed, "max_speed": self.MAX_SPEED_MPS}
            )
        return None


class IMUCoherenceCheck:
    """
    Checks internal consistency of IMU data over a rolling window.
    If yaw rate is near zero for many ticks but GPS path shows turns,
    the IMU has been tampered with.
    Uses a rolling window of yaw readings.
    """
    WINDOW = 8

    def __init__(self):
        self._yaw_history:  deque[float] = deque(maxlen=self.WINDOW)
        self._lat_history:  deque[float] = deque(maxlen=self.WINDOW)
        self._lon_history:  deque[float] = deque(maxlen=self.WINDOW)

    def analyze(self, frame: SensorFrame) -> Optional[AnomalyScore]:
        self._yaw_history.append(abs(frame.imu_yaw))
        self._lat_history.append(frame.gps_lat)
        self._lon_history.append(frame.gps_lon)

        if len(self._yaw_history) < self.WINDOW:
            return None

        avg_yaw = sum(self._yaw_history) / len(self._yaw_history)

        # Compute GPS path curvature over the window
        if len(self._lat_history) >= 3:
            lats = list(self._lat_history)
            lons = list(self._lon_history)
            # Heading change from first to last position
            dlat_total = lats[-1] - lats[0]
            dlon_total = lons[-1] - lons[0]
            if abs(dlat_total) > 1e-7 and abs(dlon_total) > 1e-7:
                heading_change = math.degrees(math.atan2(dlon_total, dlat_total))
                # If GPS shows a significant heading change but IMU yaw is flat → tamper
                if abs(heading_change) > 5 and avg_yaw < 0.5:
                    score = min(1.0, abs(heading_change) / 30.0)
                    return AnomalyScore(
                        detector="imu_coherence",
                        score=round(score, 3),
                        reason=f"GPS path shows {heading_change:.1f}° heading change but IMU yaw avg is {avg_yaw:.2f}°/s — IMU may be tampered",
                        evidence={"heading_change_deg": round(heading_change, 2),
                                  "avg_imu_yaw": round(avg_yaw, 3)}
                    )
        return None


# ── Fusion engine ─────────────────────────────────────────────────────────────

class FusionEngine:
    """
    Runs all detectors on each frame and combines scores via weighted fusion.
    Also infers the most likely attack type from the score pattern.
    """

    WEIGHTS = {
        "gps_imu_consistency":   0.25,
        "lidar_radar_crosscheck": 0.30,
        "camera_lidar_agreement": 0.20,
        "gps_physics":           0.15,
        "imu_coherence":         0.10,
    }

    THRESHOLDS = {"suspicious": 0.40, "threat": 0.65}

    def __init__(self):
        self.detectors = [
            GPSIMUConsistencyDetector(),
            LiDARRadarCrossCheck(),
            CameraLiDARAgreement(),
            GPSPhysicsCheck(),
            IMUCoherenceCheck(),
        ]

    def _infer_attack(self, scores: list[AnomalyScore]) -> str:
        if not scores:
            return "none"
        score_map = {s.detector: s for s in scores}
        top = max(scores, key=lambda s: s.score)

        if top.detector == "gps_physics" or top.detector == "gps_imu_consistency":
            return "GPS_SPOOF"
        if top.detector == "lidar_radar_crosscheck":
            hint = top.evidence.get("attack_hint", "")
            return hint if hint else "LIDAR_ATTACK"
        if top.detector == "camera_lidar_agreement":
            return "CAMERA_ADVER"
        if top.detector == "imu_coherence":
            return "IMU_TAMPER"
        return "UNKNOWN"

    def process(self, frame: SensorFrame) -> FusionResult:
        scores: list[AnomalyScore] = []
        for detector in self.detectors:
            result = detector.analyze(frame)
            if result:
                scores.append(result)

        composite = 0.0
        for s in scores:
            w = self.WEIGHTS.get(s.detector, 0.1)
            composite += s.score * w
        composite = min(1.0, composite)

        if composite >= self.THRESHOLDS["threat"]:
            level = "threat"
        elif composite >= self.THRESHOLDS["suspicious"]:
            level = "suspicious"
        else:
            level = "clean"

        return FusionResult(
            frame=frame,
            scores=scores,
            composite=round(composite, 3),
            threat_level=level,
            flagged=composite >= self.THRESHOLDS["suspicious"],
            likely_attack=self._infer_attack(scores),
        )


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from adas_simulator import ADASSimulator, AttackType

    sim    = ADASSimulator()
    engine = FusionEngine()

    print("Warming up (15 normal frames)...")
    for _ in range(15):
        engine.process(sim.read())

    print("\n=== Attack detection ===")
    for attack in AttackType:
        if attack == AttackType.NONE:
            continue
        frame  = sim.read(attack)
        result = engine.process(frame)
        flag = "⚠" if result.flagged else " "
        print(f"{flag} [{attack.value:15s}] composite={result.composite:.3f} "
              f"level={result.threat_level:10s} inferred={result.likely_attack}")
        if result.scores:
            for s in result.scores:
                print(f"    {s.detector:30s} {s.score:.3f}  {s.reason[:70]}")
