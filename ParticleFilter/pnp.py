#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import scipy.io as sio
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ============================================================
# HARD-CODED PARAMETERS (replaces parameters.txt reading)
# ============================================================

# Camera intrinsics
K = np.array([
    [314.1779,   0.0,     199.4848],
    [  0.0,    314.2218,  113.7838],
    [  0.0,      0.0,       1.0   ]
], dtype=np.float32)

# Distortion parameters (k1, k2, p1, p2, k3)
DIST_COEFFS = np.array([-0.438607, 0.248625, 0.00072, -0.000476, -0.0911], dtype=np.float32)

# Camera -> Robot (IMU/body) extrinsics from the spec
# Position of robot origin expressed in CAMERA frame (the offset to add at camera center after rotating into world)
CAM_TO_ROB_T = np.array([-0.04, 0.0, -0.03], dtype=np.float64)

# Fixed yaw (radians) from spec
CAM_TO_ROB_YAW = np.pi / 4.0

# Tag IDs grid (12 rows x 9 cols)
TAG_IDS = np.array([
 [  0,  12,  24,  36,  48,  60,  72,  84,  96],
 [  1,  13,  25,  37,  49,  61,  73,  85,  97],
 [  2,  14,  26,  38,  50,  62,  74,  86,  98],
 [  3,  15,  27,  39,  51,  63,  75,  87,  99],
 [  4,  16,  28,  40,  52,  64,  76,  88, 100],
 [  5,  17,  29,  41,  53,  65,  77,  89, 101],
 [  6,  18,  30,  42,  54,  66,  78,  90, 102],
 [  7,  19,  31,  43,  55,  67,  79,  91, 103],
 [  8,  20,  32,  44,  56,  68,  80,  92, 104],
 [  9,  21,  33,  45,  57,  69,  81,  93, 105],
 [ 10,  22,  34,  46,  58,  70,  82,  94, 106],
 [ 11,  23,  35,  47,  59,  71,  83,  95, 107]
], dtype=int)

# ============================================================
# Map geometry (world tag corners)
# ============================================================

def calculate_corners(tag_map_12x9):
    """Calculate (x,y,0) corners for each tag id in a 12x9 map (rows=x down, cols=y right)."""
    tag_size = 0.152
    normal_gap = 0.152
    special_gap = 0.178

    # 12 rows => x positions (down the mat)
    x_pos = [i * (tag_size + normal_gap) for i in range(12)]

    # 9 cols => y positions (right along the mat), special larger gaps between cols 3–4 and 6–7
    y_pos = [0.0]
    for col in range(8):
        gap = special_gap if col in (2, 5) else normal_gap
        y_pos.append(y_pos[-1] + tag_size + gap)

    corners = {}
    for r in range(12):
        for c in range(9):
            tag_id = int(tag_map_12x9[r, c])
            x, y = x_pos[r], y_pos[c]
            # Keep p1..p4 orientation consistent with how 2D points are read in estimate_pose
            corners[tag_id] = {
                'p4': (x,              y,              0.0),  # bottom-left
                'p3': (x,              y + tag_size,   0.0),  # bottom-right
                'p2': (x + tag_size,   y + tag_size,   0.0),  # top-right
                'p1': (x + tag_size,   y,              0.0),  # top-left
            }
    return corners

# ============================================================
# Data loading
# ============================================================

def load_mat_file(mat_file):
    """Load dataset from .mat file."""
    data = sio.loadmat(mat_file, simplify_cells=True)
    dataset = data["data"]
    vicon = data["vicon"]
    vicon_time = data["time"]
    return dataset, vicon, vicon_time

# ============================================================
# Pose estimation (solvePnP unchanged)
# ============================================================

def estimate_pose(packet, tag_world_corners, camera_matrix, distortion_coeffs):
    """Estimate drone pose from detected AprilTags in one packet."""
    timestamp = packet['t']

    # Handle different data types for 'id' field
    ids = packet['id']
    if isinstance(ids, (int, float)):
        ids = [ids] if ids != 0 else []
    elif not hasattr(ids, '__len__'):
        ids = []

    if len(ids) == 0:
        return False, None, None, timestamp

    # Prepare arrays for PnP solver
    world_points = []
    image_points = []

    # Extract 2D-3D correspondences
    for i, tag_id in enumerate(ids):
        if tag_id not in tag_world_corners:
            continue

        # 2D corners from packet (pixels)
        p1_2d = [packet['p1'][0, i], packet['p1'][1, i]]  # bottom-left
        p2_2d = [packet['p2'][0, i], packet['p2'][1, i]]  # bottom-right
        p3_2d = [packet['p3'][0, i], packet['p3'][1, i]]  # top-right
        p4_2d = [packet['p4'][0, i], packet['p4'][1, i]]  # top-left

        # 3D corners (world)
        tag_corners_3d = tag_world_corners[tag_id]
        p1_3d = tag_corners_3d['p1']
        p2_3d = tag_corners_3d['p2']
        p3_3d = tag_corners_3d['p3']
        p4_3d = tag_corners_3d['p4']

        # Add correspondences (4 points per tag)
        image_points.extend([p1_2d, p2_2d, p3_2d, p4_2d])
        world_points.extend([p1_3d, p2_3d, p3_3d, p4_3d])

    if len(world_points) < 4:
        return False, None, None, timestamp

    world_points = np.array(world_points, dtype=np.float32)
    image_points = np.array(image_points, dtype=np.float32)

    success, rvec, tvec = cv2.solvePnP(world_points, image_points, camera_matrix, distortion_coeffs)
    return success, rvec, tvec, timestamp

# ============================================================
# Rotations, transforms, alignment
# ============================================================

def rotation_matrix_to_euler(R):
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6
    if not singular:
        roll  = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw   = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll  = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw   = 0.0
    return roll, pitch, yaw

def pose_wc_to_cw(rvec, tvec):
    """Invert world->camera pose to camera->world."""
    R_wc, _ = cv2.Rodrigues(rvec)            # world -> camera
    R_cw = R_wc.T                             # camera -> world
    C_w  = (-R_cw @ tvec.reshape(3, 1)).ravel()  # camera position in world
    return R_cw, C_w

def build_R_camera_to_robot(yaw_rad: float) -> np.ndarray:
    """
    Original convention used earlier: R_camera_to_robot = Rx(pi) @ Rz(yaw_from_spec).
    """
    cz, sz = np.cos(yaw_rad), np.sin(yaw_rad)
    Rz = np.array([[cz, -sz, 0],
                   [sz,  cz, 0],
                   [ 0,   0, 1]], dtype=np.float64)
    Rx = np.array([[1, 0, 0],
                   [0,-1, 0],
                   [0, 0,-1]], dtype=np.float64)  # rotation by pi about x
    return Rx @ Rz

def transform_camera_to_robot_frame(camera_position_w, R_cw, cam_to_robot_t, cam_to_robot_yaw):
    """
    Inputs:
      camera_position_w : (3,) camera center in WORLD
      R_cw              : (3,3) WORLD->CAMERA rotation
      cam_to_robot_t    : (3,) the fixed CAMERA->ROBOT offset (meters)
      cam_to_robot_yaw  : (float) yaw (radians)

    Returns:
      robot_position_w      : (3,)
      R_wr_robot_from_world : (3,3) WORLD->ROBOT rotation
    """
    # CAMERA->WORLD
    R_wc = R_cw.T

    # Fixed CAMERA->ROBOT
    R_cam2rob = build_R_camera_to_robot(cam_to_robot_yaw)

    # Position: add the (camera->robot) offset rotated into WORLD at the camera center
    robot_position_w = camera_position_w + R_wc @ cam_to_robot_t

    # Rotation: WORLD->ROBOT = (WORLD->CAMERA)^{-1} @ (CAMERA->ROBOT)
    R_wr_robot_from_world = R_wc @ R_cam2rob
    return robot_position_w, R_wr_robot_from_world

# ============================================================
# Reprojection validation
# ============================================================

def validate_pose_reprojection(packet, tag_world_corners, rvec, tvec, camera_matrix, distortion_coeffs):
    """
    Validate pose estimation by reprojecting world points and comparing with detected image points.
    Returns per-corner errors and mean error (px).
    """
    ids = packet['id']
    if isinstance(ids, (int, float)):
        ids = [ids] if ids != 0 else []
    elif not hasattr(ids, '__len__'):
        ids = []
    if len(ids) == 0:
        return [], 0.0

    reprojection_errors = []
    for i, tag_id in enumerate(ids):
        if tag_id not in tag_world_corners:
            continue

        tag_corners_3d = tag_world_corners[tag_id]
        world_points = np.array([
            tag_corners_3d['p1'],  # bottom-left
            tag_corners_3d['p2'],  # bottom-right
            tag_corners_3d['p3'],  # top-right
            tag_corners_3d['p4']   # top-left
        ], dtype=np.float32)

        reprojected_points, _ = cv2.projectPoints(world_points, rvec, tvec, camera_matrix, distortion_coeffs)
        reprojected_points = reprojected_points.reshape(-1, 2)

        detected_points = np.array([
            [packet['p1'][0, i], packet['p1'][1, i]],
            [packet['p2'][0, i], packet['p2'][1, i]],
            [packet['p3'][0, i], packet['p3'][1, i]],
            [packet['p4'][0, i], packet['p4'][1, i]]
        ])

        for j in range(4):
            err = np.linalg.norm(detected_points[j] - reprojected_points[j])
            reprojection_errors.append(err)

    mean_error = np.mean(reprojection_errors) if reprojection_errors else 0.0
    return reprojection_errors, mean_error

# ============================================================
# Save / Compare utilities
# ============================================================

def save_trajectory(trajectory_data, filename):
    """Save trajectory data to a text file."""
    with open(filename, 'w') as f:
        f.write("Drone Trajectory Data\n")
        f.write("=" * 50 + "\n")
        f.write("Packet | Time(s) | Position(x,y,z) | Orientation(roll,pitch,yaw deg) | Tags | Error(px)\n")
        f.write("-" * 100 + "\n")

        for data in trajectory_data:
            pos = data['position']
            ori = data['orientation_deg']
            f.write(f"{data['packet_id']:6d} | {data['timestamp']:7.3f} | "
                    f"({pos[0]:7.3f},{pos[1]:7.3f},{pos[2]:7.3f}) | "
                    f"({ori[0]:6.1f},{ori[1]:6.1f},{ori[2]:6.1f}) | "
                    f"{data['num_tags']:4d} | {data['reprojection_error']:5.2f}\n")
    print(f"Trajectory saved to {filename}")

def save_trajectory_comparison(times, cam_pos, cam_ori, vicon_pos, vicon_ori, pos_errors, ori_errors):
    """Save detailed trajectory comparison to file."""
    filename = "trajectory_comparison.txt"
    with open(filename, 'w') as f:
        f.write("Trajectory Comparison: Camera vs Vicon Ground Truth\n")
        f.write("=" * 80 + "\n")
        f.write("Time(s) | Camera Pos(x,y,z) | Vicon Pos(x,y,z) | Pos Error(m) | "
                "Camera Ori(r,p,y deg) | Vicon Ori(r,p,y deg) | Ori Error(deg)\n")
        f.write("-" * 140 + "\n")

        for i in range(len(times)):
            cam_p = cam_pos[i]
            vicon_p = vicon_pos[i]
            cam_o = np.degrees(cam_ori[i])
            vicon_o = np.degrees(vicon_ori[i])
            ori_err = np.degrees(ori_errors[i])

            f.write(f"{times[i]:7.3f} | ({cam_p[0]:6.3f},{cam_p[1]:6.3f},{cam_p[2]:6.3f}) | "
                    f"({vicon_p[0]:6.3f},{vicon_p[1]:6.3f},{vicon_p[2]:6.3f}) | {pos_errors[i]:8.4f} | "
                    f"({cam_o[0]:5.1f},{cam_o[1]:5.1f},{cam_o[2]:5.1f}) | "
                    f"({vicon_o[0]:5.1f},{vicon_o[1]:5.1f},{vicon_o[2]:5.1f}) | "
                    f"({ori_err[0]:4.1f},{ori_err[1]:4.1f},{ori_err[2]:4.1f})\n")
    print(f"Detailed comparison saved to {filename}")

def compare_with_vicon_ground_truth(trajectory_data, vicon_gt, vicon_time):
    """Compare estimated trajectory with Vicon ground truth (robot/world frame)."""
    if not trajectory_data:
        print("No trajectory data to compare!")
        return

    camera_times = np.array([d['timestamp'] for d in trajectory_data])
    camera_positions = np.array([d['position'] for d in trajectory_data])
    camera_orientations = np.array([d['orientation_rad'] for d in trajectory_data])

    vicon_positions = vicon_gt[0:3].T
    vicon_orientations = vicon_gt[3:6].T

    print(f"\n=== Trajectory Comparison ===")
    print(f"Camera trajectory: {len(camera_times)} points from {camera_times[0]:.3f}s to {camera_times[-1]:.3f}s")
    print(f"Vicon ground truth: {len(vicon_time)} points from {vicon_time[0]:.3f}s to {vicon_time[-1]:.3f}s")

    vicon_pos_interp = np.zeros((len(camera_times), 3))
    vicon_ori_interp = np.zeros((len(camera_times), 3))
    for i in range(3):
        vicon_pos_interp[:, i] = np.interp(camera_times, vicon_time, vicon_positions[:, i])
        vicon_ori_interp[:, i] = np.interp(camera_times, vicon_time, vicon_orientations[:, i])

    position_errors = np.linalg.norm(camera_positions - vicon_pos_interp, axis=1)
    orientation_errors = np.abs(camera_orientations - vicon_ori_interp)
    orientation_errors = np.minimum(orientation_errors, 2*np.pi - orientation_errors)  # wrap-around

    print(f"\n=== Error Statistics ===")
    print(f"Position errors (meters):")
    print(f"  Mean: {position_errors.mean():.4f} m")
    print(f"  RMS:  {np.sqrt(np.mean(position_errors**2)):.4f} m")
    print(f"  Max:  {position_errors.max():.4f} m")

    print(f"Orientation errors (degrees):")
    ori_errors_deg = np.degrees(orientation_errors)
    print(f"  Roll  - Mean: {ori_errors_deg[:, 0].mean():.2f}°, RMS: {np.sqrt(np.mean(ori_errors_deg[:, 0]**2)):.2f}°")
    print(f"  Pitch - Mean: {ori_errors_deg[:, 1].mean():.2f}°, RMS: {np.sqrt(np.mean(ori_errors_deg[:, 1]**2)):.2f}°")
    print(f"  Yaw   - Mean: {ori_errors_deg[:, 2].mean():.2f}°, RMS: {np.sqrt(np.mean(ori_errors_deg[:, 2]**2)):.2f}°")

    save_trajectory_comparison(camera_times, camera_positions, camera_orientations,
                               vicon_pos_interp, vicon_ori_interp, position_errors, orientation_errors)
    return position_errors, orientation_errors

# ============================================================
# Visualization
# ============================================================

def visualize_trajectory_3d(trajectory_data, vicon_gt, vicon_time):
    """Create 3D visualization comparing estimated trajectory with Vicon ground truth."""
    if not trajectory_data:
        print("No trajectory data to visualize!")
        return

    camera_times = np.array([d['timestamp'] for d in trajectory_data])
    camera_positions = np.array([d['position'] for d in trajectory_data])

    vicon_positions = vicon_gt[0:3].T

    vicon_pos_interp = np.zeros((len(camera_times), 3))
    for i in range(3):
        vicon_pos_interp[:, i] = np.interp(camera_times, vicon_time, vicon_positions[:, i])

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(camera_positions[:, 0], camera_positions[:, 1], camera_positions[:, 2],
            'b-', linewidth=2, alpha=0.8, label='Estimated (PnP, robot/world frame)')
    ax.scatter(camera_positions[0, 0], camera_positions[0, 1], camera_positions[0, 2],
               c='blue', s=100, marker='o', label='Start (Estimated)')
    ax.scatter(camera_positions[-1, 0], camera_positions[-1, 1], camera_positions[-1, 2],
               c='blue', s=100, marker='s', label='End (Estimated)')

    ax.plot(vicon_pos_interp[:, 0], vicon_pos_interp[:, 1], vicon_pos_interp[:, 2],
            'r-', linewidth=2, alpha=0.8, label='Ground Truth (Vicon)')
    ax.scatter(vicon_pos_interp[0, 0], vicon_pos_interp[0, 1], vicon_pos_interp[0, 2],
               c='red', s=100, marker='o', label='Start (Ground Truth)')
    ax.scatter(vicon_pos_interp[-1, 0], vicon_pos_interp[-1, 1], vicon_pos_interp[-1, 2],
               c='red', s=100, marker='s', label='End (Ground Truth)')

    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_zlabel('Z Position (m)')
    ax.set_title('Drone Trajectory: Estimated vs Ground Truth (Robot/World Frame)')

    # Equal-ish axes
    all_positions = np.vstack([camera_positions, vicon_pos_interp])
    max_range = np.array([
        all_positions[:, 0].max() - all_positions[:, 0].min(),
        all_positions[:, 1].max() - all_positions[:, 1].min(),
        all_positions[:, 2].max() - all_positions[:, 2].min()
    ]).max() / 2.0
    mid_x = (all_positions[:, 0].max() + all_positions[:, 0].min()) * 0.5
    mid_y = (all_positions[:, 1].max() + all_positions[:, 1].min()) * 0.5
    mid_z = (all_positions[:, 2].max() + all_positions[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('drone_trajectory_3d.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("3D trajectory plot saved as 'drone_trajectory_3d.png'")

    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    # XY (top view)
    ax1.plot(camera_positions[:, 0], camera_positions[:, 1], 'b-', linewidth=2, alpha=0.8, label='Estimated')
    ax1.plot(vicon_pos_interp[:, 0], vicon_pos_interp[:, 1], 'r-', linewidth=2, alpha=0.8, label='Ground Truth')
    ax1.scatter(camera_positions[0, 0], camera_positions[0, 1], c='blue', s=50, marker='o')
    ax1.scatter(vicon_pos_interp[0, 0], vicon_pos_interp[0, 1], c='red', s=50, marker='o')
    ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)')
    ax1.set_title('Top View (XY)'); ax1.legend(); ax1.grid(True, alpha=0.3); ax1.axis('equal')

    # XZ (side view)
    ax2.plot(camera_positions[:, 0], camera_positions[:, 2], 'b-', linewidth=2, alpha=0.8, label='Estimated')
    ax2.plot(vicon_pos_interp[:, 0], vicon_pos_interp[:, 2], 'r-', linewidth=2, alpha=0.8, label='Ground Truth')
    ax2.scatter(camera_positions[0, 0], camera_positions[0, 2], c='blue', s=50, marker='o')
    ax2.scatter(vicon_pos_interp[0, 0], vicon_pos_interp[0, 2], c='red', s=50, marker='o')
    ax2.set_xlabel('X (m)'); ax2.set_ylabel('Z (m)')
    ax2.set_title('Side View (XZ)'); ax2.legend(); ax2.grid(True, alpha=0.3); ax2.axis('equal')

    # YZ (front view)
    ax3.plot(camera_positions[:, 1], camera_positions[:, 2], 'b-', linewidth=2, alpha=0.8, label='Estimated')
    ax3.plot(vicon_pos_interp[:, 1], vicon_pos_interp[:, 2], 'r-', linewidth=2, alpha=0.8, label='Ground Truth')
    ax3.scatter(camera_positions[0, 1], camera_positions[0, 2], c='blue', s=50, marker='o')
    ax3.scatter(vicon_pos_interp[0, 1], vicon_pos_interp[0, 2], c='red', s=50, marker='o')
    ax3.set_xlabel('Y (m)'); ax3.set_ylabel('Z (m)')
    ax3.set_title('Front View (YZ)'); ax3.legend(); ax3.grid(True, alpha=0.3); ax3.axis('equal')

    # Position error over time
    position_errors = np.linalg.norm(camera_positions - vicon_pos_interp, axis=1)
    ax4.plot(camera_times, position_errors, 'g-', linewidth=2)
    ax4.fill_between(camera_times, position_errors, alpha=0.3)
    ax4.set_xlabel('Time (s)'); ax4.set_ylabel('Position Error (m)')
    ax4.set_title('Position Error Over Time'); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('drone_trajectory_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Trajectory analysis plots saved as 'drone_trajectory_analysis.png'")

    return camera_positions, vicon_pos_interp

def visualize_orientation_comparison(trajectory_data, vicon_gt, vicon_time):
    """Three subplots with roll/pitch/yaw (deg), est vs GT."""
    if not trajectory_data:
        print("No trajectory data to visualize orientations!")
        return

    camera_times = np.array([d['timestamp'] for d in trajectory_data])
    est_rpy_rad = np.array([d['orientation_rad'] for d in trajectory_data])  # (N,3)

    vicon_rpy = vicon_gt[3:6].T  # (M,3)
    gt_rpy_rad = np.zeros_like(est_rpy_rad)
    for i in range(3):
        gt_rpy_rad[:, i] = np.interp(camera_times, vicon_time, vicon_rpy[:, i])

    est_rpy_deg = np.degrees(est_rpy_rad)
    gt_rpy_deg  = np.degrees(gt_rpy_rad)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    names = ['Roll', 'Pitch', 'Yaw']

    for i, ax in enumerate(axes):
        ax.plot(camera_times, est_rpy_deg[:, i], linewidth=2, alpha=0.85, label=f'Est {names[i]}')
        ax.plot(camera_times, gt_rpy_deg[:, i], linewidth=2, alpha=0.85, label=f'GT {names[i]}')
        ax.set_ylabel(f'{names[i]} (deg)')
        ax.grid(True, alpha=0.3)
        ax.legend()

        err = np.abs(est_rpy_deg[:, i] - gt_rpy_deg[:, i])
        err = np.minimum(err, 360 - err)  # wrap-around safety
        ax.text(0.01, 0.97,
                f'Mean Err: {err.mean():.2f}°  |  RMS: {np.sqrt((err**2).mean()):.2f}°',
                transform=ax.transAxes, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle('Orientation: Estimated vs Ground Truth', y=0.97)
    plt.tight_layout()
    plt.savefig('orientation_3subplots.png', dpi=300, bbox_inches='tight')
    plt.show()

    ori_err_abs = np.abs(est_rpy_deg - gt_rpy_deg)
    ori_err_abs = np.minimum(ori_err_abs, 360 - ori_err_abs)
    print(
        "[Orientation] Mean/RMS errors (deg): "
        f"Roll {ori_err_abs[:,0].mean():.2f}/{np.sqrt((ori_err_abs[:,0]**2).mean()):.2f}, "
        f"Pitch {ori_err_abs[:,1].mean():.2f}/{np.sqrt((ori_err_abs[:,1]**2).mean()):.2f}, "
        f"Yaw {ori_err_abs[:,2].mean():.2f}/{np.sqrt((ori_err_abs[:,2]**2).mean()):.2f}"
    )

# ============================================================
# Covariance helpers (residual-based)
# ============================================================

def wrap_to_pi(angle_array):
    """Wrap angles to [-pi, pi]. Works on scalars or numpy arrays."""
    return (angle_array + np.pi) % (2*np.pi) - np.pi

def build_residual_matrix(trajectory_data, vicon_gt, vicon_time,
                          reproj_thresh_px=None, reproj_percentile=None):
    """
    Create residuals V (n x 6): [dx, dy, dz, droll, dpitch, dyaw].
    Optional filtering by reprojection error (absolute threshold or percentile).
    """
    if not trajectory_data:
        return np.zeros((0, 6)), np.array([])

    times = np.array([d['timestamp'] for d in trajectory_data])
    est_pos = np.array([d['position'] for d in trajectory_data])                # (n,3)
    est_ori = np.array([d['orientation_rad'] for d in trajectory_data])         # (n,3)
    reproj_err = np.array([d['reprojection_error'] for d in trajectory_data])   # (n,)

    vicon_pos = vicon_gt[0:3].T
    vicon_ori = vicon_gt[3:6].T
    vpos_i = np.zeros_like(est_pos)
    vori_i = np.zeros_like(est_ori)
    for i in range(3):
        vpos_i[:, i] = np.interp(times, vicon_time, vicon_pos[:, i])
        vori_i[:, i] = np.interp(times, vicon_time, vicon_ori[:, i])

    dpos = est_pos - vpos_i
    dori = wrap_to_pi(est_ori - vori_i)
    V = np.hstack([dpos, dori])  # (n,6)

    mask = np.ones(len(V), dtype=bool)
    if reproj_percentile is not None:
        thr = np.percentile(reproj_err[~np.isnan(reproj_err)], reproj_percentile)
        mask &= (reproj_err <= thr)
    if reproj_thresh_px is not None:
        mask &= (reproj_err <= reproj_thresh_px)

    return V[mask], times[mask]

def sample_covariance_zero_mean(V):
    """
    Compute sample covariance R for zero-mean noise.
    We still subtract the sample mean to remove any bias present in data.
    R = (1/(n-1)) * (V_centered^T V_centered)
    """
    n = V.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 samples to estimate covariance.")
    Vc = V - V.mean(axis=0, keepdims=True)  # center around mean to debias
    R = (Vc.T @ Vc) / (n - 1)
    return R, V.mean(axis=0)

def estimate_observation_covariance(trajectory_data, vicon_gt, vicon_time,
                                    reproj_thresh_px=None, reproj_percentile=95):
    """
    Returns:
      R_6x6 : full observation covariance (pos+orient)
      R_pos : 3x3 position block
      R_ori : 3x3 orientation block
      stats : dict with counts, filters, and empirical bias
    """
    V, kept_times = build_residual_matrix(
        trajectory_data, vicon_gt, vicon_time,
        reproj_thresh_px=reproj_thresh_px,
        reproj_percentile=reproj_percentile
    )

    if V.shape[0] < 2:
        raise RuntimeError("Too few residuals after filtering to estimate covariance.")

    R, bias = sample_covariance_zero_mean(V)
    R_pos = R[0:3, 0:3]
    R_ori = R[3:6, 3:6]

    # Save to disk
    np.save("R_observation_6x6.npy", R)
    np.savetxt("R_observation_6x6.txt", R, fmt="%.6e")
    np.save("R_position_3x3.npy", R_pos)
    np.save("R_orientation_3x3.npy", R_ori)
    np.savetxt("R_position_3x3.txt", R_pos, fmt="%.6e")
    np.savetxt("R_orientation_3x3.txt", R_ori, fmt="%.6e")
    np.savetxt("residual_bias_6.txt", bias.reshape(1, -1), fmt="%.6e",
               header="bias: [dx dy dz droll dpitch dyaw] (rad for angles)")

    stats = {
        "n_samples_used": V.shape[0],
        "reproj_thresh_px": reproj_thresh_px,
        "reproj_percentile": reproj_percentile,
        "bias_vector": bias,
        "kept_time_span": (kept_times[0], kept_times[-1]) if kept_times.size else None
    }

    return R, R_pos, R_ori, stats

# ============================================================
# Main pipeline
# ============================================================

def main():
    # Step 1: Use hard-coded parameters
    print("Using hard-coded parameters (no parameters.txt):")
    print(f"  K shape: {K.shape}")
    print(f"  Dist coeffs: {DIST_COEFFS.shape}")
    print(f"  Cam->Rob XYZ: {CAM_TO_ROB_T}")
    print(f"  Cam->Rob Yaw: {CAM_TO_ROB_YAW:.3f} rad")

    # Step 2: Calculate tag world coordinates
    print("\nStep 2: Calculating tag world coordinates...")
    tag_world_corners = calculate_corners(TAG_IDS)
    print(f"Loaded world coordinates for {len(tag_world_corners)} tags")

    # Step 3: Load dataset
    data_file = "/home/sarthak_m/advRobotNav/data/studentdata7.mat"
    print(f"\nStep 3: Loading dataset from {data_file}...")
    dataset, vicon_gt, vicon_time = load_mat_file(data_file)
    print(f"Loaded {len(dataset)} packets")

    # Step 4: Process packets
    print("\nStep 4: Running pose estimation and building trajectory...")
    trajectory_data = []
    successful_poses = 0
    total_reprojection_error = 0.0

    for i, packet in enumerate(dataset):
        success, rvec, tvec, timestamp = estimate_pose(
            packet, tag_world_corners, K, DIST_COEFFS
        )
        if not success:
            continue

        successful_poses += 1

        # WORLD->CAMERA rotation and camera center in WORLD
        R_cw, C_w = pose_wc_to_cw(rvec, tvec)

        # Use hard-coded extrinsics
        robot_position, robot_rotation_matrix = transform_camera_to_robot_frame(
            C_w, R_cw, CAM_TO_ROB_T, CAM_TO_ROB_YAW
        )

        roll, pitch, yaw = rotation_matrix_to_euler(robot_rotation_matrix)

        # Reprojection error
        _, mean_error = validate_pose_reprojection(
            packet, tag_world_corners, rvec, tvec, K, DIST_COEFFS
        )
        total_reprojection_error += mean_error

        # Tag count
        ids = packet['id']
        if isinstance(ids, (int, float)):
            ids = [ids] if ids != 0 else []
        elif not hasattr(ids, '__len__'):
            ids = []

        trajectory_data.append({
            'packet_id': i,
            'timestamp': timestamp,
            'position': robot_position,                     # robot/world frame position
            'orientation_rad': [roll, pitch, yaw],          # robot/world frame orientation
            'orientation_deg': np.degrees([roll, pitch, yaw]),
            'num_tags': len(ids),
            'tag_ids': ids,
            'reprojection_error': mean_error,
            'rvec': rvec.flatten(),
            'tvec': tvec.flatten()
        })

        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(dataset)} packets, {successful_poses} successful")

    print(f"\nTrajectory Generation Complete!")
    print(f"Successfully processed: {successful_poses}/{len(dataset)} packets "
          f"({100*successful_poses/len(dataset):.1f}%)")

    if successful_poses == 0:
        return

    # Save trajectory
    save_trajectory(trajectory_data, "drone_trajectory_1.txt")

    # Compare with Vicon
    compare_with_vicon_ground_truth(trajectory_data, vicon_gt, vicon_time)

    # Empirical observation covariance from residuals
    print("\nEstimating observation covariance R from residuals...")
    REPROJ_PERCENTILE = 95     # keep best 95% by reprojection error
    REPROJ_ABS_THRESH = None   # e.g., 5.0 to drop frames > 5 px; keep None to skip
    R_6, R_pos, R_ori, stats = estimate_observation_covariance(
        trajectory_data, vicon_gt, vicon_time,
        reproj_thresh_px=REPROJ_ABS_THRESH,
        reproj_percentile=REPROJ_PERCENTILE
    )
    print("R (6x6) [pos m^2 | ori rad^2]:\n", R_6)
    print("R_pos (3x3) [m^2]:\n", R_pos)
    print("R_ori (3x3) [rad^2]:\n", R_ori)
    print("Residual empirical bias [dx dy dz droll dpitch dyaw]:\n", stats["bias_vector"])
    print(f"Used {stats['n_samples_used']} frames (<= {REPROJ_PERCENTILE}th percentile reproj error).")
    if stats['kept_time_span']:
        print(f"Kept time span: {stats['kept_time_span'][0]:.3f}s to {stats['kept_time_span'][1]:.3f}s")
    print("Saved R to: R_observation_6x6.(npy/txt), R_position_3x3.(npy/txt), R_orientation_3x3.(npy/txt)")

    # Visualizations
    print("\nGenerating 3D trajectory visualization...")
    visualize_trajectory_3d(trajectory_data, vicon_gt, vicon_time)
    print("\nGenerating orientation comparison plots...")
    visualize_orientation_comparison(trajectory_data, vicon_gt, vicon_time)

# ============================================================

if __name__ == "__main__":
    main()
