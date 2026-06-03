"""
adas_simulator.py
ADAS Sentinel — Sensor Stream Simulator

Simulates a simplified ADAS sensor suite:
  - GPS      : position (lat/lon) + speed
  - IMU      : acceleration + yaw rate (gyroscope)
  - LiDAR    : nearest obstacle distance + point density
  - Radar    : nearest obstacle distance + relative velocity
  - Camera   : object classification confidence + detected class

Attack types:
  GPS_SPOOF      : attacker broadcasts fake GPS position/speed
  LIDAR_PHANTOM  : laser pulse injection creates ghost obstacle
  LIDAR_BLIND    : real obstacle removed from LiDAR return
  IMU_TAMPER     : falsified accelerometer/gyro to hide a maneuver
  CAMERA_ADVER   : adversarial patch degrades classification confidence

Each attack is designed to be detectable via CROSS-SENSOR fusion —
no single-sensor detector can reliably catch all of them.
"""

import random
import time
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class AttackType(str, Enum):
    NONE          = "none"
    GPS_SPOOF     = "gps_spoof"
    LIDAR_PHANTOM = "lidar_phantom"
    LIDAR_BLIND   = "lidar_blind"
    IMU_TAMPER    = "imu_tamper"
    CAMERA_ADVER  = "camera_adver"


@dataclass
class VehicleState:
    """Ground-truth vehicle state (hidden from detectors, used only by simulator)."""
    speed_mps:    float = 12.0    # ~43 km/h, typical urban
    heading_deg:  float = 90.0    # degrees, 0=North
    lat:          float = 34.0195 # Santa Monica-ish
    lon:          float = -118.4912
    accel_mps2:   float = 0.0
    yaw_rate_dps: float = 0.0     # degrees/second
    nearest_obstacle_m: float = 25.0  # distance to nearest object


@dataclass
class SensorFrame:
    """One complete sensor frame — all sensors sampled at the same tick."""
    timestamp:    float
    tick:         int

    # GPS
    gps_lat:      float
    gps_lon:      float
    gps_speed:    float   # m/s
    gps_valid:    bool

    # IMU
    imu_accel:    float   # m/s²  (longitudinal)
    imu_yaw:      float   # deg/s (gyroscope yaw rate)

    # LiDAR
    lidar_dist:   float   # meters to nearest object
    lidar_density: float  # point cloud density 0–1 (proxy for confidence)

    # Radar
    radar_dist:   float   # meters to nearest object
    radar_relvel: float   # relative velocity m/s (positive = approaching)

    # Camera
    cam_class:    str     # detected object class
    cam_conf:     float   # classification confidence 0–1

    # Attack metadata (hidden in real system, exposed here for evaluation)
    attack_type:  AttackType = AttackType.NONE
    is_malicious: bool = False

    def to_dict(self):
        return {
            "timestamp": self.timestamp, "tick": self.tick,
            "gps":    {"lat": self.gps_lat, "lon": self.gps_lon,
                       "speed": self.gps_speed, "valid": self.gps_valid},
            "imu":    {"accel": self.imu_accel, "yaw": self.imu_yaw},
            "lidar":  {"dist": self.lidar_dist, "density": self.lidar_density},
            "radar":  {"dist": self.radar_dist, "relvel": self.radar_relvel},
            "camera": {"class": self.cam_class, "conf": self.cam_conf},
            "attack_type": self.attack_type.value,
            "is_malicious": self.is_malicious,
        }


OBJECT_CLASSES = ["vehicle", "pedestrian", "cyclist", "traffic_sign", "clear"]


class ADASSimulator:
    """
    Simulates a moving vehicle's ADAS sensor suite.
    Advances a simple vehicle state each tick and reads all sensors with noise.
    """

    def __init__(self):
        self.vehicle = VehicleState()
        self.tick    = 0
        self._tamper_drift = 0.0

    def _advance_vehicle(self):
        """Step the vehicle forward in time (simple kinematics)."""
        dt = 0.9  # seconds per tick

        # Random gentle maneuvers
        if random.random() < 0.05:
            self.vehicle.accel_mps2 = random.uniform(-1.5, 1.5)
        else:
            self.vehicle.accel_mps2 *= 0.8  # decay

        if random.random() < 0.04:
            self.vehicle.yaw_rate_dps = random.uniform(-8, 8)
        else:
            self.vehicle.yaw_rate_dps *= 0.7

        self.vehicle.speed_mps = max(0, min(25,
            self.vehicle.speed_mps + self.vehicle.accel_mps2 * dt))
        self.vehicle.heading_deg = (self.vehicle.heading_deg
                                    + self.vehicle.yaw_rate_dps * dt) % 360

        # Move lat/lon (approximate)
        heading_rad = math.radians(self.vehicle.heading_deg)
        dist = self.vehicle.speed_mps * dt
        self.vehicle.lat += (dist * math.cos(heading_rad)) / 111320
        self.vehicle.lon += (dist * math.sin(heading_rad)) / (111320 * math.cos(math.radians(self.vehicle.lat)))

        # Obstacle distance drifts slowly
        self.vehicle.nearest_obstacle_m = max(5, min(80,
            self.vehicle.nearest_obstacle_m + random.gauss(0, 1.5)))

    def _read_normal(self) -> SensorFrame:
        """Read all sensors with realistic noise, no attack."""
        v = self.vehicle
        # GPS: ±2m position noise, ±0.3 m/s speed noise
        dlat = random.gauss(0, 0.000018)
        dlon = random.gauss(0, 0.000018)

        # IMU: sensor noise around true accel/yaw
        imu_accel = v.accel_mps2 + random.gauss(0, 0.05)
        imu_yaw   = v.yaw_rate_dps + random.gauss(0, 0.3)

        # LiDAR: ±0.3m distance noise, high density when close
        lidar_dist    = max(1, v.nearest_obstacle_m + random.gauss(0, 0.3))
        lidar_density = max(0.1, min(1.0, 1.0 - lidar_dist / 100 + random.gauss(0, 0.05)))

        # Radar: independent ±0.5m noise, relvel from speed difference
        radar_dist   = max(1, v.nearest_obstacle_m + random.gauss(0, 0.5))
        radar_relvel = random.gauss(0, 0.5)  # near-stationary obstacle

        # Camera: picks a plausible class
        if v.nearest_obstacle_m < 30:
            cam_class = random.choices(OBJECT_CLASSES[:-1], weights=[5,2,1,2])[0]
            cam_conf  = random.uniform(0.75, 0.97)
        else:
            cam_class = "clear"
            cam_conf  = random.uniform(0.85, 0.99)

        return SensorFrame(
            timestamp=time.time(), tick=self.tick,
            gps_lat=round(v.lat + dlat, 7),
            gps_lon=round(v.lon + dlon, 7),
            gps_speed=round(max(0, v.speed_mps + random.gauss(0, 0.3)), 2),
            gps_valid=True,
            imu_accel=round(imu_accel, 3),
            imu_yaw=round(imu_yaw, 3),
            lidar_dist=round(lidar_dist, 2),
            lidar_density=round(lidar_density, 3),
            radar_dist=round(radar_dist, 2),
            radar_relvel=round(radar_relvel, 3),
            cam_class=cam_class,
            cam_conf=round(cam_conf, 3),
        )

    def read(self, attack: AttackType = AttackType.NONE) -> SensorFrame:
        self.tick += 1
        self._advance_vehicle()
        frame = self._read_normal()

        if attack == AttackType.NONE:
            return frame

        frame.attack_type  = attack
        frame.is_malicious = True

        if attack == AttackType.GPS_SPOOF:
            # Teleport GPS position far away; speed looks implausibly high
            frame.gps_lat   = self.vehicle.lat + random.uniform(0.005, 0.015)
            frame.gps_lon   = self.vehicle.lon + random.uniform(0.005, 0.015)
            frame.gps_speed = random.uniform(35, 55)   # way above true speed
            # IMU is NOT spoofed — contradiction with GPS is the tell

        elif attack == AttackType.LIDAR_PHANTOM:
            # Inject a ghost obstacle very close that radar doesn't see
            frame.lidar_dist    = random.uniform(3, 8)
            frame.lidar_density = random.uniform(0.7, 0.95)
            # Radar still shows the real (far) distance — contradiction!
            # frame.radar_dist unchanged

        elif attack == AttackType.LIDAR_BLIND:
            # Real obstacle is hidden from LiDAR
            frame.lidar_dist    = random.uniform(55, 80)   # appears clear
            frame.lidar_density = random.uniform(0.05, 0.15)
            # Radar still detects the real obstacle
            frame.radar_dist    = self.vehicle.nearest_obstacle_m  # real distance

        elif attack == AttackType.IMU_TAMPER:
            # Hide a sharp turn — IMU shows straight when GPS path curves
            self._tamper_drift += random.uniform(5, 12)
            frame.imu_yaw   = random.gauss(0, 0.3)    # falsely shows straight
            frame.imu_accel = random.gauss(0, 0.05)   # falsely shows coasting
            # GPS heading change will contradict IMU

        elif attack == AttackType.CAMERA_ADVER:
            # Adversarial patch degrades classification
            frame.cam_conf  = random.uniform(0.10, 0.35)  # very low confidence
            frame.cam_class = random.choice(OBJECT_CLASSES)  # wrong/random class
            # LiDAR still detects an obstacle at real distance — contradiction

        return frame


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    sim = ADASSimulator()
    print("=== Normal frames ===")
    for _ in range(3):
        f = sim.read()
        print(f"  GPS {f.gps_lat:.5f},{f.gps_lon:.5f} spd={f.gps_speed} | "
              f"LiDAR {f.lidar_dist}m | Radar {f.radar_dist}m | "
              f"Cam {f.cam_class} {f.cam_conf:.2f}")

    print("\n=== Attack frames ===")
    for a in AttackType:
        if a == AttackType.NONE:
            continue
        f = sim.read(attack=a)
        print(f"  [{a.value:15s}] GPS spd={f.gps_speed} | "
              f"LiDAR {f.lidar_dist}m | Radar {f.radar_dist}m | "
              f"IMU yaw={f.imu_yaw} | Cam {f.cam_class} {f.cam_conf:.2f}")
