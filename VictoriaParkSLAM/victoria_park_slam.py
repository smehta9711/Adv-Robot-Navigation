import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List

TIME_COL = "time"
LAT_COL = "latitude"
LON_COL = "longitude"
STEER_COL = "steering"
SPEED_COL = "speed"
LIDAR_PREFIX = "laser_"  # laser_0 ... laser_360

MAX_LIDAR_RANGE = 80.0  # just for plotting now
EARTH_RADIUS_M = 6378137.0
LIDAR_FOV_RAD = np.pi          # we used -pi/2 .. +pi/2 before
LIDAR_MIN_RANGE = 0.5          # ignore very near points
LIDAR_MAX_RANGE = 75.0         # CHANGED: was 30.0
TREE_CLUSTER_MAX_DIST = 2.5    # CHANGED: was 2.0, now even wider
TREE_MIN_POINTS = 2            # min points for a cluster
SENSOR_OFFSET_X = 0.5   # 'a' from paper - forward offset
SENSOR_OFFSET_Y = 0.76  # 'H' from paper - lateral offset (left)

@dataclass
class VehicleParams:
    wheelbase: float = 2.83  # m (victoria park car geometry)

@dataclass
class MotionNoiseParams:
    sigma_v: float = 0.5 # m/s
    sigma_steer: float = np.deg2rad(2.0) # rad

@dataclass
class VictoriaParkData:
     time: np.ndarray
     dt: np.ndarray
     lat: np.ndarray
     lon: np.ndarray
     speed: np.ndarray
     steer: np.ndarray
     lidar: np.ndarray
     lidar_cols: List[str]
     raw_df: pd.DataFrame

@dataclass
class LocalFrame:
     x: np.ndarray
     y: np.ndarray
     lat0: float
     lon0: float

@dataclass
class EkfSlamState:
    mu: np.ndarray
    Sigma: np.ndarray
    num_landmarks: int

@dataclass
class MeasurementNoiseParams:
    sigma_range: float = 0.5               # try 0.5 m
    sigma_bearing: float = np.deg2rad(2.0) # try 2 deg


def load_victoria_park_csv(csv_path):
    df = pd.read_csv(csv_path)

    for col in [TIME_COL, LAT_COL, LON_COL, STEER_COL, SPEED_COL]:
        if col not in df.columns:
            raise ValueError(
                f"Required column {col} not found. Current columns are: {list(df.columns)}"
            )

    df = df.sort_values(TIME_COL).reset_index(drop=True)

    # --- time + dt ---
    t = df[TIME_COL].to_numpy(float)
    dt = np.diff(t, prepend=t[0])
    if len(dt) > 1:
        dt[0] = np.median(dt[1:])
    else:
        dt[0] = 0.1

    print(
        f"[load] dt stats: min={np.nanmin(dt):.3f}, "
        f"max={np.nanmax(dt):.3f}, median={np.nanmedian(dt):.3f}"
    )

    # --- GPS (raw degrees, converted later) ---
    lat = df[LAT_COL].to_numpy(float)
    lon = df[LON_COL].to_numpy(float)

    # --- steering: auto-detect degrees vs radians, then fill NaNs with 0 ---
    raw_steer = df[STEER_COL].to_numpy(float)
    med_abs_steer = np.nanmedian(np.abs(raw_steer))

    if med_abs_steer > 1.0:
        # looks like degrees
        steer_rad = np.deg2rad(raw_steer)
        print(
            f"[load] Steering looks like DEGREES "
            f"(median |steer|={med_abs_steer:.3f}°) → converting to radians."
        )
    else:
        steer_rad = raw_steer
        print(
            f"[load] Steering looks like RADIANS "
            f"(median |steer|={med_abs_steer:.3f})."
        )

    # if steering is missing at some rows, treat as 0 (straight)
    steer = np.where(np.isfinite(steer_rad), steer_rad, 0.0)

    # --- speed: if missing, treat as 0 (stopped) ---
    raw_speed = df[SPEED_COL].to_numpy(float)
    speed = np.where(np.isfinite(raw_speed), raw_speed, 0.0)

    # --- lidar columns ---
    lidar_cols = [c for c in df.columns if c.startswith(LIDAR_PREFIX)]
    lidar_cols = sorted(lidar_cols, key=lambda name: int(name.split("_")[1]))

    if len(lidar_cols) == 0:
        raise ValueError(f"No lidar columns found with prefix '{LIDAR_PREFIX}'")

    lidar = df[lidar_cols].to_numpy(float)

    print("=== Dataset loaded (step 1) ===")
    print(f"Path:   {csv_path}")
    print(f"# samples: {len(df)}")
    print(f"Time span (s): {t[0]:.2f} -> {t[-1]:.2f}")
    print(f"# lidar beams: {lidar.shape[1]}")
    print(f"First beams: {lidar_cols[:5]}")
    print(f"Last beams: {lidar_cols[-5:]}")
    print()

    return VictoriaParkData(
        time=t,
        dt=dt,
        lat=lat,
        lon=lon,
        speed=speed,
        steer=steer,
        lidar=lidar,
        lidar_cols=lidar_cols,
        raw_df=df,
    )

def latlon_to_local_xy(lat_deg: np.ndarray,
                       lon_deg: np.ndarray,
                       lat0_deg: float | None = None,
                       lon0_deg: float | None = None) -> LocalFrame:

    lat = np.asarray(lat_deg, dtype=float)
    lon = np.asarray(lon_deg, dtype=float)

    # valid GPS indices (finite lat & lon)
    mask = np.isfinite(lat) & np.isfinite(lon)
    if not np.any(mask):
        raise ValueError("No finite GPS samples found in latitude/longitude")

    # choose origin if not provided or invalid
    if lat0_deg is None or not np.isfinite(lat0_deg):
        lat0_deg = float(lat[mask][0])
    if lon0_deg is None or not np.isfinite(lon0_deg):
        lon0_deg = float(lon[mask][0])

    # detect if these look like real geodetic degrees
    looks_like_degrees = (np.nanmax(np.abs(lat)) <= 90.0) and (np.nanmax(np.abs(lon)) <= 180.0)

    # allocate full-length arrays filled with NaN
    x = np.full_like(lat, np.nan, dtype=float)
    y = np.full_like(lat, np.nan, dtype=float)

    if looks_like_degrees:
        # --- treat as true lat/lon in degrees ---
        lat0_rad = np.deg2rad(lat0_deg)
        lon0_rad = np.deg2rad(lon0_deg)

        lat_rad_valid = np.deg2rad(lat[mask])
        lon_rad_valid = np.deg2rad(lon[mask])

        x_valid = (lon_rad_valid - lon0_rad) * np.cos(lat0_rad) * EARTH_RADIUS_M
        y_valid = (lat_rad_valid - lat0_rad) * EARTH_RADIUS_M
    else:
        # --- treat as already local coordinates (e.g., meters) ---
        # just subtract origin; units will be whatever your file uses
        x_valid = lon[mask] - lon0_deg
        y_valid = lat[mask] - lat0_deg

    x[mask] = x_valid
    y[mask] = y_valid

    return LocalFrame(x=x, y=y, lat0=lat0_deg, lon0=lon0_deg)

def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def ackermann_step(state, V, steer, dt, params: VehicleParams):
    x, y, theta = state
    L = params.wheelbase

    x_new = x + V * np.cos(theta) * dt
    y_new = y + V * np.sin(theta) * dt
    theta_new = theta + (V / L) * np.tan(steer) * dt

    theta_new = wrap_angle(theta_new)   # NEW

    return np.array([x_new, y_new, theta_new], dtype=float)

def ackermann_F_jacobian(state, V, steer, dt, params: VehicleParams):
    
    x, y, theta = state
    F = np.eye(3)
    F[0, 2] = -V*np.sin(theta)*dt
    F[1, 2] =  V*np.cos(theta)*dt

    return F

def ackermann_G_jacobian(state, V, steer, dt, params: VehicleParams):

    x, y, theta = state
    L = params.wheelbase

    G = np.zeros((3, 2))

    G[0, 0] = np.cos(theta)*dt
    G[1, 0] = np.sin(theta)*dt
    G[2, 0] = (1.0/L)*np.tan(steer)*dt

    G[2, 1] = (V/L)*(1.0/np.cos(steer)**2)*dt

    return G

def process_noise_Q(state, V, steer, dt, vehicle_params: VehicleParams, noise_params: MotionNoiseParams):

    G = ackermann_G_jacobian(state, V, steer, dt, vehicle_params)

    M = np.diag([
        noise_params.sigma_v**2,
        noise_params.sigma_steer**2,
    ])

    Q = G @ M @ G.T

    return Q

def ekf_predict(slam_state: EkfSlamState,
                V: float,
                steer: float,
                dt: float,
                vehicle_params: VehicleParams,
                noise_params: MotionNoiseParams) -> EkfSlamState:
    """
    EKF-SLAM prediction step.
    - Propagate robot pose using Ackermann model.
    - Update covariance with process noise.
    Landmarks are static, so only the robot block (top-left 3x3) is affected.
    """
    mu = slam_state.mu
    Sigma = slam_state.Sigma

    # 1) current robot pose
    x, y, theta = mu[0:3]
    state_robot = np.array([x, y, theta], dtype=float)

    # 2) propagate robot pose
    state_robot_pred = ackermann_step(state_robot, V, steer, dt, vehicle_params)
    mu_pred = mu.copy()
    mu_pred[0:3] = state_robot_pred

    # 3) Jacobian wrt state and process noise
    F_x = ackermann_F_jacobian(state_robot, V, steer, dt, vehicle_params)
    Q   = process_noise_Q(state_robot, V, steer, dt, vehicle_params, noise_params)

    # 4) Lift to full state (robot + landmarks)
    n = mu.shape[0]

    F_big = np.eye(n)
    F_big[0:3, 0:3] = F_x

    Q_big = np.zeros((n, n))
    Q_big[0:3, 0:3] = Q

    Sigma_pred = F_big @ Sigma @ F_big.T + Q_big

    return EkfSlamState(mu=mu_pred, Sigma=Sigma_pred,
                        num_landmarks=slam_state.num_landmarks)

def run_ekf_slam(data: VictoriaParkData,
                 vehicle_params: VehicleParams,
                 motion_noise: MotionNoiseParams,
                 meas_noise: MeasurementNoiseParams,
                 scan_stride: int = 10,
                 max_landmarks: int = 80,
                 max_trees_per_scan: int = 3) -> tuple[EkfSlamState, np.ndarray]:
    
    N = data.time.shape[0]
    mu0 = np.zeros(3, dtype=float)
    Sigma0 = np.eye(3) * 1e-6
    slam_state = EkfSlamState(mu=mu0, Sigma=Sigma0, num_landmarks=0)
    
    robot_poses = np.zeros((N, 3), dtype=float)
    robot_poses[0, :] = mu0
    
    num_updates = 0
    num_inits = 0
    num_rejected = 0  # NEW: track rejections
    num_scans_processed = 0  # NEW
    
    for k in range(1, N):
        V_k = data.speed[k]
        steer_k = data.steer[k]
        dt_k = data.dt[k]
        
        if not np.isfinite(dt_k) or dt_k <= 0.0:
            robot_poses[k, :] = slam_state.mu[0:3]
            continue
        
        slam_state = ekf_predict(
            slam_state,
            V=V_k,
            steer=steer_k,
            dt=dt_k,
            vehicle_params=vehicle_params,
            noise_params=motion_noise,
        )
        
        if (k % scan_stride) == 0:
            num_scans_processed += 1  # NEW
            scan_k = np.copy(data.lidar[k, :])
            scan_k = np.minimum(scan_k, MAX_LIDAR_RANGE)
            
            # CRITICAL: Check if scan has ANY valid returns first
            valid_returns = np.sum((scan_k >= LIDAR_MIN_RANGE) & (scan_k <= LIDAR_MAX_RANGE))
            if valid_returns == 0:
                # Skip this scan's measurements, but STILL record the predicted pose
                if num_scans_processed % 500 == 0:
                    print(f"Scan {k}: SKIPPED - no valid lidar data")
                # Don't use continue - we still need to log the pose!
            else:
                # Process trees only if we have valid lidar data
                trees = extract_tree_clusters_from_scan(scan_k)
                
                # NEW: Debug output every 500 scans
                if num_scans_processed % 500 == 0:
                    print(f"Scan {k}: found {len(trees)} trees, {slam_state.num_landmarks} landmarks in map, {valid_returns} valid lidar returns")
                    if len(trees) == 0 and valid_returns > 10:
                        print(f"  WARNING: Scan has {valid_returns} valid returns but 0 trees detected!")
                        # Debug this scan
                        trees_debug = extract_tree_clusters_from_scan(scan_k, debug=True)
                
                if trees:
                    trees_sorted = sorted(trees, key=lambda t: t["r"])
                    
                    for t in trees_sorted[:max_trees_per_scan]:
                        z_meas = np.array([t["r"], t["bearing"]], dtype=float)
                        
                        j_match = associate_tree_to_landmark(
                            slam_state, z_meas, meas_noise, gate_threshold=50.0  # CHANGED: was 30.0
                        )
                        
                        if j_match is not None:
                            slam_state = ekf_update_known_landmark(
                                slam_state, z_meas, j_match, meas_noise
                            )
                            num_updates += 1
                        else:
                            if slam_state.num_landmarks < max_landmarks:
                                slam_state = initialize_new_landmark(
                                    slam_state, z_meas, meas_noise
                                )
                                num_inits += 1
                            else:
                                num_rejected += 1  # NEW
        
        robot_poses[k, :] = slam_state.mu[0:3]
    
    print(f"EKF-SLAM stats: {num_updates} updates, {num_inits} inits, {num_rejected} rejected (map full)")
    print(f"Processed {num_scans_processed} scans total")
    print(f"Average updates per scan: {num_updates/num_scans_processed:.2f}")
    
    return slam_state, robot_poses

def landmark_state_indices(j: int) -> tuple[int, int]:
    """
    For landmark index j (0-based) return indices of (l_x, l_y) in the state.
    State layout: [x, y, theta, l1_x, l1_y, l2_x, l2_y, ...]
    """
    ix = 3 + 2 * j
    iy = ix + 1
    return ix, iy

def measurement_model_for_landmark(mu: np.ndarray,
                                   landmark_index: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Range–bearing measurement model for landmark j.
    
    CRITICAL FIX: The laser sensor is mounted at the FRONT-LEFT of the vehicle,
    offset by a=0.5m forward and H=0.76m left from the rear axle center.
    
    From paper equation (2): measurements are taken from sensor location (xL, yL, φL)
    not from vehicle center (x, y, φ).
    
    z = [ range,
          bearing ]  with bearing in robot frame.

    Also returns Jacobian H (2 x N) w.r.t the full state vector.
    """
    x, y, theta = mu[0:3]
    ix, iy = landmark_state_indices(landmark_index)
    l_x = mu[ix]
    l_y = mu[iy]
    
    # CRITICAL: Transform vehicle center to sensor location
    # Sensor is at: (x, y) + rotate([a, H]) by theta
    x_sensor = x + SENSOR_OFFSET_X * np.cos(theta) - SENSOR_OFFSET_Y * np.sin(theta)
    y_sensor = y + SENSOR_OFFSET_X * np.sin(theta) + SENSOR_OFFSET_Y * np.cos(theta)
    
    # Range and bearing from SENSOR location
    dx = l_x - x_sensor
    dy = l_y - y_sensor
    q = dx**2 + dy**2
    r = np.sqrt(q)
    bearing = wrap_angle(np.arctan2(dy, dx) - theta)

    z_pred = np.array([r, bearing], dtype=float)

    n = mu.shape[0]
    H = np.zeros((2, n), dtype=float)

    if r < 1e-6:
        return z_pred, H  # degenerate, but avoid div by zero

    dxs_dtheta = -SENSOR_OFFSET_X * np.sin(theta) - SENSOR_OFFSET_Y * np.cos(theta)
    dys_dtheta = SENSOR_OFFSET_X * np.cos(theta) - SENSOR_OFFSET_Y * np.sin(theta)
    
    H[0, 0] = -dx / r  # ∂r/∂x (∂x_sensor/∂x = 1)
    H[0, 1] = -dy / r  # ∂r/∂y (∂y_sensor/∂y = 1)
    H[0, 2] = (-dx * dxs_dtheta - dy * dys_dtheta) / r  # ∂r/∂theta (chain rule)

    H[1, 0] = dy / q   # ∂bearing/∂x
    H[1, 1] = -dx / q  # ∂bearing/∂y
    H[1, 2] = (dy * dxs_dtheta - dx * dys_dtheta) / q - 1.0  # ∂bearing/∂theta

    # derivatives wrt landmark position (l_x, l_y)
    H[0, ix] = +dx / r
    H[0, iy] = +dy / r

    H[1, ix] = -dy / q
    H[1, iy] = +dx / q

    return z_pred, H

def ekf_update_known_landmark(slam_state: EkfSlamState,
                              z_meas: np.ndarray,
                              landmark_index: int,
                              meas_noise: MeasurementNoiseParams) -> EkfSlamState:
    """
    Standard EKF update for a measurement of an EXISTING landmark.
    """
    mu = slam_state.mu
    Sigma = slam_state.Sigma

    z_pred, H = measurement_model_for_landmark(mu, landmark_index)

    # innovation
    y = z_meas - z_pred
    y[1] = wrap_angle(y[1])

    R = np.diag([
        meas_noise.sigma_range ** 2,
        meas_noise.sigma_bearing ** 2,
    ])

    S = H @ Sigma @ H.T + R
    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        # ill-conditioned; skip this update
        return slam_state

    K = Sigma @ H.T @ S_inv

    mu_new = mu + K @ y
    # numerically stable-ish covariance update
    I = np.eye(mu.shape[0])
    Sigma_new = (I - K @ H) @ Sigma @ (I - K @ H).T + K @ R @ K.T

    return EkfSlamState(mu=mu_new, Sigma=Sigma_new,
                        num_landmarks=slam_state.num_landmarks)

def associate_tree_to_landmark(slam_state: EkfSlamState,
                               z_meas: np.ndarray,
                               meas_noise: MeasurementNoiseParams,
                               gate_threshold: float = 50.0):
    M = slam_state.num_landmarks
    if M == 0:
        return None

    mu = slam_state.mu
    Sigma = slam_state.Sigma

    R = np.diag([
        meas_noise.sigma_range ** 2,
        meas_noise.sigma_bearing ** 2,
    ])

    best_j = None
    best_d2 = float("inf")

    for j in range(M):
        z_pred, H = measurement_model_for_landmark(mu, j)

        y = z_meas - z_pred
        y[1] = wrap_angle(y[1])

        S = H @ Sigma @ H.T + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            continue

        d2 = float(y.T @ S_inv @ y)

        if d2 < best_d2:
            best_d2 = d2
            best_j = j

    # only accept if it's not crazy far
    if best_j is not None and best_d2 < gate_threshold:
        return best_j
    else:
        return None


def initialize_new_landmark(slam_state: EkfSlamState,
                            z_meas: np.ndarray,
                            meas_noise: MeasurementNoiseParams) -> EkfSlamState:
    """
    Initialize a NEW landmark from a single range–bearing measurement.
    
    CRITICAL FIX: Measurement is from SENSOR location, not vehicle center!

    - slam_state: current EKF-SLAM state (robot + existing landmarks)
    - z_meas: np.array([range, bearing]) in robot frame from SENSOR
    - meas_noise: measurement noise params

    Returns a new EkfSlamState with:
      - mu extended by [l_x, l_y]
      - Sigma augmented with cross-covariances
      - num_landmarks incremented
    """
    mu = slam_state.mu
    Sigma = slam_state.Sigma

    # current robot pose
    x, y, theta = mu[0:3]
    r, phi = z_meas

    x_sensor = x + SENSOR_OFFSET_X * np.cos(theta) - SENSOR_OFFSET_Y * np.sin(theta)
    y_sensor = y + SENSOR_OFFSET_X * np.sin(theta) + SENSOR_OFFSET_Y * np.cos(theta)

    # global angle to landmark FROM SENSOR
    alpha = wrap_angle(theta + phi)

    # landmark position in world frame (from SENSOR location)
    l_x = x_sensor + r * np.cos(alpha)
    l_y = y_sensor + r * np.sin(alpha)

    n = mu.shape[0]

    # ----- extend mean -----
    mu_new = np.zeros(n + 2, dtype=float)
    mu_new[:n] = mu
    mu_new[n:n+2] = np.array([l_x, l_y], dtype=float)

    # Derivatives of sensor position
    dxs_dtheta = -SENSOR_OFFSET_X * np.sin(theta) - SENSOR_OFFSET_Y * np.cos(theta)
    dys_dtheta = SENSOR_OFFSET_X * np.cos(theta) - SENSOR_OFFSET_Y * np.sin(theta)

    # ∂m/∂x_r  (2x3) - derivatives of landmark position wrt vehicle state
    J_x = np.array([
        [1.0, 0.0, dxs_dtheta - r * np.sin(alpha)],
        [0.0, 1.0, dys_dtheta + r * np.cos(alpha)],
    ])

    # ∂m/∂z   (2x2) - derivatives of landmark position wrt measurement
    J_z = np.array([
        [np.cos(alpha), -r * np.sin(alpha)],
        [np.sin(alpha),  r * np.cos(alpha)],
    ])

    # measurement noise
    R = np.diag([
        meas_noise.sigma_range ** 2,
        meas_noise.sigma_bearing ** 2,
    ])

    # robot pose covariance block
    Sigma_xx = Sigma[0:3, 0:3]

    # covariance of new landmark itself
    Sigma_mm = J_x @ Sigma_xx @ J_x.T + J_z @ R @ J_z.T

    # cross-cov between existing state (robot+landmarks) and new landmark
    # Sigma_xn: (n x 2)
    Sigma_xn = Sigma[:, 0:3] @ J_x.T
    Sigma_nx = Sigma_xn.T  # (2 x n)

    Sigma_new = np.zeros((n + 2, n + 2), dtype=float)
    Sigma_new[:n, :n] = Sigma
    Sigma_new[:n, n:] = Sigma_xn
    Sigma_new[n:, :n] = Sigma_nx
    Sigma_new[n:, n:] = Sigma_mm

    return EkfSlamState(
        mu=mu_new,
        Sigma=Sigma_new,
        num_landmarks=slam_state.num_landmarks + 1,
    )


def dead_reckoning_trajectory(data: VictoriaParkData,
                              vehicle_params: VehicleParams) -> np.ndarray:
    """
    Integrate the motion model forward using only odometry.
    Returns array of shape (N, 3): [x, y, theta] at each timestep.
    """
    N = data.time.shape[0]
    traj = np.zeros((N, 3), dtype=float)

    # start at origin with zero heading
    state = np.array([0.0, 0.0, 0.0], dtype=float)
    traj[0, :] = state

    for k in range(1, N):
        v_k = data.speed[k]   # already finite, NaNs → 0 in load()
        steer_k = data.steer[k]  # already finite, NaNs → 0 in load()
        dt_k = data.dt[k]

        # if dt is bogus, just hold state
        if not np.isfinite(dt_k) or dt_k <= 0.0:
            traj[k, :] = state
            continue

        state = ackermann_step(state, v_k, steer_k, dt_k, vehicle_params)
        traj[k, :] = state

    # quick debug stats
    x = traj[:, 0]
    y = traj[:, 1]
    print("Dead-reckoning stats:")
    print("  finite points:", np.sum(np.isfinite(x) & np.isfinite(y)))
    print("  x range:", np.nanmin(x), "→", np.nanmax(x))
    print("  y range:", np.nanmin(y), "→", np.nanmax(y))

    return traj

def rms_xy_difference(traj_a: np.ndarray, traj_b: np.ndarray) -> float:
    """
    Root-mean-square difference between two [N,3] trajectories in x,y,
    ignoring non-finite samples.
    """
    a_xy = traj_a[:, :2]
    b_xy = traj_b[:, :2]

    mask = (
        np.isfinite(a_xy[:, 0]) & np.isfinite(a_xy[:, 1]) &
        np.isfinite(b_xy[:, 0]) & np.isfinite(b_xy[:, 1])
    )

    if not np.any(mask):
        return float("nan")

    d = a_xy[mask] - b_xy[mask]
    dist = np.linalg.norm(d, axis=1)
    return float(np.sqrt(np.mean(dist ** 2)))

def plot_dead_reckoning_vs_gps(data: VictoriaParkData,
                               dead_reck_traj: np.ndarray) -> None:
    """
    Visual sanity check for Step 3:
    compare dead-reckoned trajectory vs GPS local ground truth.
    """
    lf = latlon_to_local_xy(data.lat, data.lon)
    valid_gps = np.isfinite(lf.x) & np.isfinite(lf.y)

    # valid dead-reckoning points
    dr_x = dead_reck_traj[:, 0]
    dr_y = dead_reck_traj[:, 1]
    valid_dr = np.isfinite(dr_x) & np.isfinite(dr_y)

    print("Valid dead-reckoning samples:", np.sum(valid_dr))
    print("First 5 DR points:")
    print(np.column_stack((dr_x[valid_dr][:5], dr_y[valid_dr][:5])))

    # combine for axis limits
    all_x = np.concatenate([lf.x[valid_gps], dr_x[valid_dr]])
    all_y = np.concatenate([lf.y[valid_gps], dr_y[valid_dr]])

    plt.figure(figsize=(7, 7))

    # GPS: light gray dots
    plt.plot(lf.x[valid_gps], lf.y[valid_gps],
             ".", color="0.6", markersize=2, label="GPS (local)")

    # Dead-reckoning: thick green line + markers
    plt.plot(dr_x[valid_dr], dr_y[valid_dr],
             "g-", linewidth=2.0, label="Dead reckoning")
    plt.plot(dr_x[valid_dr][::50], dr_y[valid_dr][::50],
             "go", markersize=4)

    plt.axis("equal")
    margin = 5.0
    plt.xlim(np.nanmin(all_x) - margin, np.nanmax(all_x) + margin)
    plt.ylim(np.nanmin(all_y) - margin, np.nanmax(all_y) + margin)

    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Dead-reckoning vs GPS (Step 3 check)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_ekf_map(data: VictoriaParkData,
                 slam_state: EkfSlamState,
                 ekf_poses: np.ndarray) -> None:
    """
    Plot:
      - GPS trajectory in local frame (gray)
      - dead-reckoning trajectory (green)
      - EKF trajectory (blue)
      - landmark positions from final EKF state (red X)

    Then also a second figure:
      - only EKF trajectory + landmarks (IJRR-style view).
    """
    # GPS in local frame
    lf = latlon_to_local_xy(data.lat, data.lon)
    valid_gps = np.isfinite(lf.x) & np.isfinite(lf.y)

    # dead-reckoning
    vehicle_params = VehicleParams(wheelbase=2.83)
    dead_traj = dead_reckoning_trajectory(data, vehicle_params)

    # landmarks from slam_state.mu
    M = slam_state.num_landmarks
    landmark_x = []
    landmark_y = []
    if M > 0:
        for j in range(M):
            ix, iy = landmark_state_indices(j)
            landmark_x.append(slam_state.mu[ix])
            landmark_y.append(slam_state.mu[iy])

    # -------- Figure 1: overlay GPS, DR, EKF, landmarks --------
    plt.figure(figsize=(8, 8))

    # GPS
    plt.plot(lf.x[valid_gps], lf.y[valid_gps],
             ".", color="0.7", markersize=2, label="GPS (local)")

    # dead-reckoning
    plt.plot(dead_traj[:, 0], dead_traj[:, 1],
             "g-", linewidth=1.0, label="Dead reckoning")

    # EKF trajectory
    plt.plot(ekf_poses[:, 0], ekf_poses[:, 1],
             "b-", linewidth=1.2, label="EKF pose (predict + update)")

    # landmarks
    if M > 0:
        plt.scatter(landmark_x, landmark_y,
                    marker="x", c="r", s=30, label=f"Landmarks ({M})")

    # axis limits over all data
    all_x_parts = [lf.x[valid_gps], dead_traj[:, 0], ekf_poses[:, 0]]
    all_y_parts = [lf.y[valid_gps], dead_traj[:, 1], ekf_poses[:, 1]]
    if M > 0:
        all_x_parts.append(np.array(landmark_x))
        all_y_parts.append(np.array(landmark_y))

    all_x = np.concatenate(all_x_parts)
    all_y = np.concatenate(all_y_parts)
    finite_mask = np.isfinite(all_x) & np.isfinite(all_y)
    all_x = all_x[finite_mask]
    all_y = all_y[finite_mask]

    margin = 5.0
    plt.xlim(np.min(all_x) - margin, np.max(all_x) + margin)
    plt.ylim(np.min(all_y) - margin, np.max(all_y) + margin)
    plt.gca().set_aspect("equal", adjustable="box")

    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("EKF-SLAM map (GPS + DR + EKF + landmarks)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # -------- Figure 2: IJRR-style EKF + landmarks only --------
    plt.figure(figsize=(8, 8))
    plt.plot(ekf_poses[:, 0], ekf_poses[:, 1],
             "b-", linewidth=1.5, label="EKF trajectory")

    if M > 0:
        plt.scatter(landmark_x, landmark_y,
                    c="r", marker="x", s=30, label=f"Landmarks ({M})")

        # tighter bounds around EKF + landmarks only
        all_x2 = np.concatenate([ekf_poses[:, 0], np.array(landmark_x)])
        all_y2 = np.concatenate([ekf_poses[:, 1], np.array(landmark_y)])
    else:
        all_x2 = ekf_poses[:, 0]
        all_y2 = ekf_poses[:, 1]

    finite2 = np.isfinite(all_x2) & np.isfinite(all_y2)
    all_x2 = all_x2[finite2]
    all_y2 = all_y2[finite2]

    if all_x2.size > 0:
        margin2 = 5.0
        plt.xlim(np.min(all_x2) - margin2, np.max(all_x2) + margin2)
        plt.ylim(np.min(all_y2) - margin2, np.max(all_y2) + margin2)

    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("EKF trajectory + landmarks (world frame)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def quick_diagnostic_plots(data) -> None:
    """
    Step 1: visual sanity checks.
    - Speed & steering vs time
    - One lidar scan that actually has valid returns
    """
    t = data.time

    # --- odometry vs time ---
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axs[0].plot(t, data.speed)
    axs[0].set_ylabel("Speed (m/s)")
    axs[0].grid(True)

    axs[1].plot(t, data.steer)
    axs[1].set_ylabel("Steering (rad)")
    axs[1].set_xlabel("Time (s)")
    axs[1].grid(True)

    fig.suptitle("Odometry signals")
    plt.tight_layout()

    # --- pick a lidar scan that has real returns ---
    lidar = data.lidar
    scan_idx = 0
    for i in range(min(200, lidar.shape[0])):
        # "valid" = range > 0.5 m (tweak if needed)
        valid = lidar[i, :] > 0.5
        if np.count_nonzero(valid) > 30:
            scan_idx = i
            break

    scan = np.copy(lidar[scan_idx, :])
    scan = np.minimum(scan, MAX_LIDAR_RANGE)

    print(f"Using scan index {scan_idx} for visualization")
    print("  min range:", np.nanmin(scan))
    print("  max range:", np.nanmax(scan))

    num_beams = scan.shape[0]
    angles = np.linspace(-np.pi / 2, np.pi / 2, num_beams)

    xs = scan * np.cos(angles)
    ys = scan * np.sin(angles)

    fig2, ax2 = plt.subplots(figsize=(6, 6))
    ax2.scatter(xs, ys, s=4)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_title("Example lidar scan (sensor frame)")
    ax2.grid(True)
    plt.tight_layout()

    plt.show()

def scan_to_xy(scan: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a 1D lidar scan (ranges) into (x, y, angles) in sensor frame.
    Uses the same angle convention as quick_diagnostic_plots:
      angles linearly from -pi/2 to +pi/2.
    Returns:
      xs, ys, angles for all VALID points (range in [LIDAR_MIN_RANGE, LIDAR_MAX_RANGE]).
    """
    num_beams = scan.shape[0]
    angles = np.linspace(-LIDAR_FOV_RAD / 2.0, LIDAR_FOV_RAD / 2.0, num_beams)

    # validity mask
    valid = np.isfinite(scan) & (scan >= LIDAR_MIN_RANGE) & (scan <= LIDAR_MAX_RANGE)
    r = scan[valid]
    ang = angles[valid]

    xs = r * np.cos(ang)
    ys = r * np.sin(ang)

    return xs, ys, ang

def extract_tree_clusters_from_scan(scan: np.ndarray, debug: bool = False) -> list[dict]:
    """
    Improved tree detection using diameter estimation from the Victoria Park paper.
    
    From paper Section 3.1 (Equations 10-16):
    - Cluster consecutive returns
    - Estimate diameter: D = 2 * r * sin(Δθ / 2)
    - Accept only if diameter is in tree-like range (0.15m - 1.0m)
    
    This helps distinguish trees from:
    - Walls (very large "diameter")
    - Thin poles (very small diameter)
    - Random clutter (inconsistent diameter)
    """
    xs, ys, ang = scan_to_xy(scan)
    n = xs.shape[0]
    if n == 0:
        return []
    
    if debug:
        print(f"  Valid points in scan: {n}")
        print(f"  X range: {np.min(xs):.2f} to {np.max(xs):.2f}")
        print(f"  Y range: {np.min(ys):.2f} to {np.max(ys):.2f}")

    # Step 1: Cluster consecutive points that are close together
    clusters: list[list[int]] = []
    current = [0]

    for i in range(1, n):
        dx = xs[i] - xs[i - 1]
        dy = ys[i] - ys[i - 1]
        dist = np.hypot(dx, dy)
        if dist <= TREE_CLUSTER_MAX_DIST:
            current.append(i)
        else:
            clusters.append(current)
            current = [i]
    clusters.append(current)
    
    if debug:
        print(f"  Found {len(clusters)} raw clusters")

    # Step 2: For each cluster, estimate diameter and validate as tree
    tree_list: list[dict] = []
    
    # We need the original ranges and angles for diameter calculation
    # (ang from scan_to_xy is already the angles we need)
    num_beams = scan.shape[0]
    all_angles = np.linspace(-LIDAR_FOV_RAD / 2.0, LIDAR_FOV_RAD / 2.0, num_beams)
    valid_mask = np.isfinite(scan) & (scan >= LIDAR_MIN_RANGE) & (scan <= LIDAR_MAX_RANGE)
    ranges = scan[valid_mask]
    angles = all_angles[valid_mask]
    
    for inds in clusters:
        if len(inds) < TREE_MIN_POINTS:
            continue  # too small to be a tree

        # Get cluster center position (as before)
        cx = float(np.mean(xs[inds]))
        cy = float(np.mean(ys[inds]))
        r_center = float(np.hypot(cx, cy))
        bearing = float(np.arctan2(cy, cx))

        # Filter out very close returns (likely noise or vehicle parts)
        if r_center < 2.0:
            if debug:
                print(f"  Rejected cluster: too close (r={r_center:.2f}m)")
            continue
        
        cluster_ranges = ranges[inds]
        cluster_angles = angles[inds]
        
        # Average range to cluster
        r_avg = float(np.mean(cluster_ranges))
        
        # Angular width (first to last beam in cluster)
        delta_theta = abs(cluster_angles[-1] - cluster_angles[0])
        
        # Estimate diameter using geometry
        # D = 2 * r * sin(Δθ / 2)
        if delta_theta > 0:
            estimated_diameter = 2.0 * r_avg * np.sin(delta_theta / 2.0)
        else:
            estimated_diameter = 0.0
        
        # Validate: Is this diameter tree-like?
        # Tree trunks are typically 0.15m - 1.0m diameter
        MIN_TREE_DIAMETER = 0.15  # meters
        MAX_TREE_DIAMETER = 1.0   # meters
        
        if estimated_diameter < MIN_TREE_DIAMETER:
            if debug:
                print(f"  Rejected cluster: too thin (D={estimated_diameter:.3f}m < {MIN_TREE_DIAMETER}m) - likely pole/noise")
            continue
        
        if estimated_diameter > MAX_TREE_DIAMETER:
            if debug:
                print(f"  Rejected cluster: too thick (D={estimated_diameter:.3f}m > {MAX_TREE_DIAMETER}m) - likely wall")
            continue
        
        # This cluster passes all tests - it's tree-like!
        tree_list.append({
            "x": cx,
            "y": cy,
            "r": r_center,
            "bearing": bearing,
            "diameter": estimated_diameter,  # Store for potential future use
            "indices": np.array(inds, dtype=int),
        })
        
        if debug:
            print(f"  Accepted tree: r={r_center:.2f}m, bearing={np.rad2deg(bearing):.1f}°, D={estimated_diameter:.3f}m")
    
    if debug:
        print(f"  Final tree count: {len(tree_list)}")

    return tree_list

def debug_plot_scan_with_trees(data: VictoriaParkData,
                               scan_idx: int) -> None:
    """
    Debug visualization:
      - raw scan points in sensor frame
      - tree cluster centers as big red dots
    """
    scan = np.copy(data.lidar[scan_idx, :])
    # clamp absurd ranges
    scan = np.minimum(scan, MAX_LIDAR_RANGE)

    xs, ys, _ = scan_to_xy(scan)
    trees = extract_tree_clusters_from_scan(scan)

    plt.figure(figsize=(6, 6))
    plt.scatter(xs, ys, s=4, label="scan points")
    if trees:
        tree_xs = [t["x"] for t in trees]
        tree_ys = [t["y"] for t in trees]
        plt.scatter(tree_xs, tree_ys, s=40, c="r", marker="x", label="tree centers")

    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title(f"Lidar scan {scan_idx} with tree clusters")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"Scan {scan_idx}: found {len(trees)} tree candidates")
    if trees:
        print("First few trees (r, bearing, diameter):")
        for t in trees[:5]:
            diam_str = f", D={t['diameter']:.3f}m" if 'diameter' in t else ""
            print(f"  r={t['r']:.2f} m, bearing={np.rad2deg(t['bearing']):.1f} deg{diam_str}")

def plot_gps_trajectory(data):
    """
    Quick check of GPS trajectory in local coordinates (Step 2).
    """
    print("Latitude range:", np.nanmin(data.lat), np.nanmax(data.lat))
    print("Longitude range:", np.nanmin(data.lon), np.nanmax(data.lon))

    lf = latlon_to_local_xy(data.lat, data.lon)

    # Use only finite points for plotting
    valid = np.isfinite(lf.x) & np.isfinite(lf.y)
    print("Valid GPS samples:", np.sum(valid))

    if np.sum(valid) == 0:
        print("No valid GPS points to plot.")
        return

    print("First 5 valid (x, y):")
    print(np.column_stack((lf.x[valid][:5], lf.y[valid][:5])))

    dx = np.nanmax(lf.x) - np.nanmin(lf.x)
    dy = np.nanmax(lf.y) - np.nanmin(lf.y)
    print(f"Trajectory extent: Δx={dx:.1f} m, Δy={dy:.1f} m")

    plt.figure(figsize=(6, 6))
    plt.scatter(lf.x[valid], lf.y[valid], s=3)  # scatter so individual points are visible

    # Explicit axis limits around data
    margin = 5.0
    plt.xlim(np.nanmin(lf.x) - margin, np.nanmax(lf.x) + margin)
    plt.ylim(np.nanmin(lf.y) - margin, np.nanmax(lf.y) + margin)

    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("x (m) [East]")
    plt.ylabel("y (m) [North]")
    plt.title("GPS trajectory in local frame")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
     
    csv_path = "/home/sarthak_m/advRobotNav/P4_VictoriaPark_SLAM/data/victoria_park.csv"
    data = load_victoria_park_csv(csv_path)

    quick_diagnostic_plots(data)
    plot_gps_trajectory(data)

    vehicle_params = VehicleParams(wheelbase=2.83)
    dead_traj = dead_reckoning_trajectory(data, vehicle_params)
    plot_dead_reckoning_vs_gps(data, dead_traj)

    motion_noise = MotionNoiseParams(
        sigma_v=0.25,               # Balanced
        sigma_steer=np.deg2rad(1.2) # Balanced
    )

    meas_noise = MeasurementNoiseParams(
        sigma_range=0.35,             # Balanced for association
        sigma_bearing=np.deg2rad(2.0) # Balanced
    )

    ekf_state, ekf_poses = run_ekf_slam(
        data,
        vehicle_params=vehicle_params,
        motion_noise=motion_noise,
        meas_noise=meas_noise,
        scan_stride=3,        # BEST: Skip bad scans, process high-quality ones
        max_landmarks=400,    # BEST: Good capacity without over-constraining
        max_trees_per_scan=10, # BEST: Moderate detections per scan
    )

    print("EKF pose stats:")
    ekf_x = ekf_poses[:, 0]
    ekf_y = ekf_poses[:, 1]
    valid_ekf = np.isfinite(ekf_x) & np.isfinite(ekf_y)
    print("  finite poses:", np.sum(valid_ekf))
    print("  x range:", np.nanmin(ekf_x), "→", np.nanmax(ekf_x))
    print("  y range:", np.nanmin(ekf_y), "→", np.nanmax(ekf_y))
    print("First 5 EKF poses:\n", ekf_poses[:5])
    print("Last 5 EKF poses:\n", ekf_poses[-5:])

    # --- tiny unit test for measurement update (can remove later) ---
    meas_noise_test = MeasurementNoiseParams()

    # robot at origin facing +x, one landmark at (10, 0)
    mu_test = np.array([0.0, 0.0, 0.0, 10.0, 0.0])
    Sigma_test = np.eye(5) * 0.1
    slam_test = EkfSlamState(mu=mu_test, Sigma=Sigma_test, num_landmarks=1)

    # perfect measurement: range=10, bearing=0
    z_meas = np.array([10.0, 0.0])

    slam_test_updated = ekf_update_known_landmark(
        slam_test, z_meas, landmark_index=0, meas_noise=meas_noise_test
    )
    print("Test update mu:", slam_test_updated.mu)
    print("Test update Sigma diag:", np.diag(slam_test_updated.Sigma))

    # --- tiny unit test: landmark initialization ---
    meas_noise_test2 = MeasurementNoiseParams()

    # robot at origin facing +x
    mu0 = np.array([0.0, 0.0, 0.0])
    Sigma0 = np.eye(3) * 0.1
    slam0 = EkfSlamState(mu=mu0, Sigma=Sigma0, num_landmarks=0)

    # measurement: 10 m straight ahead
    z_new = np.array([10.0, 0.0])

    slam1 = initialize_new_landmark(slam0, z_new, meas_noise_test2)
    print("After init, mu:", slam1.mu)
    print("After init, Sigma shape:", slam1.Sigma.shape)
    print("Num landmarks:", slam1.num_landmarks)

    plot_ekf_map(data, ekf_state, ekf_poses)

    diff_dr_ekf = rms_xy_difference(dead_traj, ekf_poses)
    print(f"RMS difference EKF vs dead-reckoning: {diff_dr_ekf:.3f} m")

    debug_plot_scan_with_trees(data, scan_idx=8)