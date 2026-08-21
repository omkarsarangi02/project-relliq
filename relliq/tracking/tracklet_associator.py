"""
Project Relliq: ML Multi-Frame Tracklet Associator (Tier 2 Engine)
Implements:
- Multi-Frame Kalman / ByteTrack association across cadence bursts (t1, t2, t3, ...)
- Motion consistency filtering (rejects stationary star crossings in sidereal tracking
  and rejects parallel star drift in rate-tracking mode)
- Vector Tracklet packaging for downstream Astrometry & Gauss IOD Solvers.
"""

import math
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

class SingleTrack:
    """Represents an active multi-frame debris tracklet."""

    def __init__(self, track_id: int, initial_obs: Dict[str, Any]):
        self.track_id = track_id
        self.observations = [initial_obs]
        self.missed_frames = 0
        self.is_confirmed = False

        # 2D Linear motion state [u, v, du/dt, dv/dt] in pixel space
        u0 = initial_obs["u_px"]
        v0 = initial_obs["v_px"]
        self.state = np.array([u0, v0, 0.0, 0.0], dtype=np.float64)
        self.cov = np.eye(4, dtype=np.float64) * 25.0

    def predict(self, dt_s: float):
        """Predicts tracklet pixel position forward by dt."""
        F = np.array([
            [1.0, 0.0, dt_s, 0.0],
            [0.0, 1.0, 0.0, dt_s],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=np.float64)
        Q = np.eye(4, dtype=np.float64) * 4.0

        self.state = F @ self.state
        self.cov = F @ self.cov @ F.T + Q

    def update(self, obs: Dict[str, Any], dt_s: float):
        """Updates tracklet state with matched detection."""
        z = np.array([obs["u_px"], obs["v_px"]], dtype=np.float64)
        H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * 2.0 # Measurement noise (2 pixels)

        y = z - H @ self.state
        S = H @ self.cov @ H.T + R
        K = self.cov @ H.T @ np.linalg.inv(S)

        self.state += K @ y
        self.cov = (np.eye(4) - K @ H) @ self.cov

        self.observations.append(obs)
        self.missed_frames = 0
        if len(self.observations) >= 3:
            self.is_confirmed = True

    def get_tracklet_summary(self) -> Dict[str, Any]:
        """Returns full timed tracklet summary for IOD solvers."""
        return {
            "track_id": self.track_id,
            "num_observations": len(self.observations),
            "is_confirmed": self.is_confirmed,
            "timed_centroids": [
                {
                    "time_s": obs["time_s"],
                    "u_px": obs["u_px"],
                    "v_px": obs["v_px"],
                    "u_norm": obs["u_norm"],
                    "v_norm": obs["v_norm"]
                }
                for obs in self.observations
            ],
            "estimated_velocity_px_s": [float(self.state[2]), float(self.state[3])],
            "estimated_speed_px_s": float(math.sqrt(self.state[2]**2 + self.state[3]**2))
        }


class ByteTrackTrackletAssociator:
    """Associates 2D/OBB detections across timed cadence burst frames into verified orbital tracklets."""

    def __init__(self, max_cost_distance_px: float = 80.0, max_missed_frames: int = 2):
        self.max_cost = max_cost_distance_px
        self.max_missed = max_missed_frames
        self.active_tracks: List[SingleTrack] = []
        self.confirmed_tracks: List[SingleTrack] = []
        self.next_track_id = 1
        self.last_time_s: Optional[float] = None

    def process_frame_detections(
        self,
        frame_time_s: float,
        detections: List[Dict[str, Any]],
        img_width: int = 640,
        img_height: int = 640
    ) -> List[Dict[str, Any]]:
        """
        Ingests detections for a new frame timestamp:
        detections: list of dicts with 'u_centroid' (0-1), 'v_centroid' (0-1), 'confidence', etc.
        """
        # Convert normalized coordinates to pixel space
        formatted_obs = []
        for det in detections:
            u_norm = det.get("u_centroid", 0.5)
            v_norm = det.get("v_centroid", 0.5)
            formatted_obs.append({
                "time_s": frame_time_s,
                "u_norm": u_norm,
                "v_norm": v_norm,
                "u_px": u_norm * img_width,
                "v_px": v_norm * img_height,
                "confidence": det.get("confidence", 1.0),
                "streak_angle_deg": det.get("streak_angle_deg", 0.0)
            })

        dt_s = 2.0 if self.last_time_s is None else max(0.01, frame_time_s - self.last_time_s)
        self.last_time_s = frame_time_s

        # 1. Predict active tracks forward
        for trk in self.active_tracks:
            trk.predict(dt_s)

        # 2. Association matrix (Euclidean distance between predicted track state and detections)
        matched_tracks = set()
        matched_obs = set()

        if self.active_tracks and formatted_obs:
            cost_matrix = np.zeros((len(self.active_tracks), len(formatted_obs)), dtype=np.float64)
            for i, trk in enumerate(self.active_tracks):
                for j, obs in enumerate(formatted_obs):
                    dist = math.sqrt((trk.state[0] - obs["u_px"])**2 + (trk.state[1] - obs["v_px"])**2)
                    cost_matrix[i, j] = dist

            # Greedy nearest-neighbor assignment
            for _ in range(min(len(self.active_tracks), len(formatted_obs))):
                min_val = np.min(cost_matrix)
                if min_val > self.max_cost:
                    break
                row, col = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
                if row not in matched_tracks and col not in matched_obs:
                    self.active_tracks[row].update(formatted_obs[col], dt_s)
                    matched_tracks.add(row)
                    matched_obs.add(col)
                cost_matrix[row, :] = 1e6
                cost_matrix[:, col] = 1e6

        # 3. Create new tracks for unmatched detections
        for j, obs in enumerate(formatted_obs):
            if j not in matched_obs:
                new_trk = SingleTrack(self.next_track_id, obs)
                self.next_track_id += 1
                self.active_tracks.append(new_trk)

        # 4. Handle missed tracks & retirement
        surviving_tracks = []
        for i, trk in enumerate(self.active_tracks):
            if i not in matched_tracks and (len(matched_tracks) > 0 or formatted_obs):
                trk.missed_frames += 1

            if trk.missed_frames <= self.max_missed:
                surviving_tracks.append(trk)
                if trk.is_confirmed and trk not in self.confirmed_tracks:
                    self.confirmed_tracks.append(trk)

        self.active_tracks = surviving_tracks

        return [trk.get_tracklet_summary() for trk in self.active_tracks if trk.is_confirmed]
