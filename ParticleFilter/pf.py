#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Particle Filter Implementation for Drone Localization
Using AprilTag measurements and IMU data
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pickle
import time

# Import pose estimation utilities
from pnp import (
    K, DIST_COEFFS, TAG_IDS,
    CAM_TO_ROB_T, CAM_TO_ROB_YAW,
    calculate_corners,
    load_mat_file,
    estimate_pose,
    pose_wc_to_cw,
    rotation_matrix_to_euler,
    transform_camera_to_robot_frame
)   


# =============================================================================
# PARTICLE STATE REPRESENTATION
# =============================================================================

class ParticleState:
    """
    15-dimensional state vector for each particle:
    [0:3]   position (x, y, z) in meters
    [3:6]   orientation (roll, pitch, yaw) in radians
    [6:9]   linear velocity (vx, vy, vz) in m/s
    [9:12]  gyroscope bias (bgx, bgy, bgz) in rad/s
    [12:15] accelerometer bias (bax, bay, baz) in m/s²
    """
    STATE_DIM = 15
    POS_IDX = slice(0, 3)
    ORI_IDX = slice(3, 6)
    VEL_IDX = slice(6, 9)
    GYRO_BIAS_IDX = slice(9, 12)
    ACCEL_BIAS_IDX = slice(12, 15)


# =============================================================================
# INITIALIZATION
# =============================================================================

def create_particle_set(num_particles, initial_state, initial_covariance):
    """
    Generate particle cloud from Gaussian distribution.
    
    Args:
        num_particles: Number of particles
        initial_state: (15,) mean state vector
        initial_covariance: (15, 15) covariance matrix
    
    Returns:
        particles: (num_particles, 15) state array
        weights: (num_particles,) normalized weights
    """
    particles = np.random.multivariate_normal(
        mean=initial_state,
        cov=initial_covariance,
        size=num_particles
    )
    weights = np.ones(num_particles) / num_particles
    return particles, weights


def setup_initial_state(dataset, vicon_gt, vicon_time):
    """
    Extract initial state from Vicon ground truth at first timestamp.
    
    Returns:
        initial_state: (15,) state vector
        initial_cov: (15, 15) covariance matrix
    """
    t_start = dataset[0]['t']
    vicon_idx = np.argmin(np.abs(vicon_time - t_start))
    
    # Extract ground truth
    pos_gt = vicon_gt[0:3, vicon_idx]
    ori_gt = vicon_gt[3:6, vicon_idx]
    vel_gt = vicon_gt[6:9, vicon_idx]
    
    # Build state vector
    state = np.zeros(ParticleState.STATE_DIM)
    state[ParticleState.POS_IDX] = pos_gt
    state[ParticleState.ORI_IDX] = ori_gt
    state[ParticleState.VEL_IDX] = vel_gt
    # Biases initialized to zero
    
    # Define uncertainty
    cov = np.eye(ParticleState.STATE_DIM)
    cov[0:3, 0:3] *= 0.05**2      # 5 cm position uncertainty
    cov[3:6, 3:6] *= (5*np.pi/180)**2  # 5 degree orientation
    cov[6:9, 6:9] *= 0.1**2       # 0.1 m/s velocity
    cov[9:12, 9:12] *= 0.01**2    # gyro bias
    cov[12:15, 12:15] *= 0.1**2   # accel bias
    
    return state, cov


# =============================================================================
# MOTION MODEL (PREDICTION)
# =============================================================================

def construct_rotation_matrix(roll, pitch, yaw):
    """Z-X-Y Euler angle rotation matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    
    return np.array([
        [cy*cp - sr*sy*sp, -sy*cr, cy*sp + sy*sr*cp],
        [cp*sy + cy*sr*sp,  cy*cr, sy*sp - cy*cr*sp],
        [-cr*sp,            sr,     cr*cp]
    ])


def euler_rate_mapping(roll, pitch, yaw):
    """
    Matrix G relating body angular velocity to Euler angle rates.
    Returns G^{-1} for computing q_dot = G^{-1} * omega_body
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    
    G = np.array([
        [cp,  0, -cr*sp],
        [0,   1,  sr   ],
        [sp,  0,  cr*cp]
    ])
    
    try:
        return np.linalg.inv(G)
    except np.linalg.LinAlgError:
        # Singular, use small angle approximation
        return np.eye(3)


def propagate_single_particle(state, omega_meas, accel_meas, dt, noise_params):
    """
    Propagate one particle through motion model.
    
    Process equations:
    - position: p_dot = v
    - orientation: q_dot = G^{-1}(q) * (omega - bg)
    - velocity: v_dot = g + R(q) * (accel - ba)
    - biases: random walk
    """
    # Extract state components
    pos = state[ParticleState.POS_IDX].copy()
    ori = state[ParticleState.ORI_IDX].copy()
    vel = state[ParticleState.VEL_IDX].copy()
    gyro_bias = state[ParticleState.GYRO_BIAS_IDX].copy()
    accel_bias = state[ParticleState.ACCEL_BIAS_IDX].copy()
    
    # Add noise to measurements
    omega_true = omega_meas - gyro_bias + np.random.normal(0, noise_params['gyro'], 3)
    accel_true = accel_meas - accel_bias + np.random.normal(0, noise_params['accel'], 3)
    
    # Update orientation
    G_inv = euler_rate_mapping(ori[0], ori[1], ori[2])
    ori_dot = G_inv @ omega_true
    ori_new = ori + ori_dot * dt
    ori_new = np.arctan2(np.sin(ori_new), np.cos(ori_new))  # wrap to [-pi, pi]
    
    # Update velocity
    R = construct_rotation_matrix(ori_new[0], ori_new[1], ori_new[2])
    gravity = np.array([0, 0, -9.81])
    vel_dot = gravity + R @ accel_true
    vel_new = vel + vel_dot * dt
    
    # Update position
    pos_new = pos + vel_new * dt
    
    # Update biases (random walk)
    gyro_bias_new = gyro_bias + np.random.normal(0, noise_params['gyro_bias'], 3) * dt
    accel_bias_new = accel_bias + np.random.normal(0, noise_params['accel_bias'], 3) * dt
    
    # Assemble new state
    new_state = np.zeros(ParticleState.STATE_DIM)
    new_state[ParticleState.POS_IDX] = pos_new
    new_state[ParticleState.ORI_IDX] = ori_new
    new_state[ParticleState.VEL_IDX] = vel_new
    new_state[ParticleState.GYRO_BIAS_IDX] = gyro_bias_new
    new_state[ParticleState.ACCEL_BIAS_IDX] = accel_bias_new
    
    return new_state


def prediction_step(particles, omega_meas, accel_meas, dt, noise_params):
    """Propagate all particles through motion model."""
    num_particles = particles.shape[0]
    predicted = np.zeros_like(particles)
    
    for i in range(num_particles):
        predicted[i] = propagate_single_particle(
            particles[i], omega_meas, accel_meas, dt, noise_params
        )
    
    return predicted


# =============================================================================
# MEASUREMENT MODEL (UPDATE)
# =============================================================================

def extract_measurement_from_packet(packet, tag_corners):
    """
    Get pose measurement using solvePnP from obs module.
    
    Returns:
        measurement: (6,) [x, y, z, roll, pitch, yaw] or None if no tags
    """
    success, rvec, tvec, _ = estimate_pose(packet, tag_corners, K, DIST_COEFFS)
    
    if not success:
        return None
    
    # Transform to robot frame using obs module functions
    R_cw, C_w = pose_wc_to_cw(rvec, tvec)
    robot_pos, robot_rot = transform_camera_to_robot_frame(
        C_w, R_cw, CAM_TO_ROB_T, CAM_TO_ROB_YAW
    )
    
    roll, pitch, yaw = rotation_matrix_to_euler(robot_rot)
    
    measurement = np.zeros(6)
    measurement[0:3] = robot_pos
    measurement[3:6] = [roll, pitch, yaw]
    
    return measurement


def compute_likelihood(particle_state, measurement, cov_pos, cov_ori):
    """
    Gaussian likelihood: p(z|x) = exp(-0.5 * innovation^T * R^{-1} * innovation)
    """
    if measurement is None:
        return 1.0
    
    # Extract particle pose
    particle_pos = particle_state[ParticleState.POS_IDX]
    particle_ori = particle_state[ParticleState.ORI_IDX]
    
    # Compute innovation
    innov_pos = measurement[0:3] - particle_pos
    innov_ori = measurement[3:6] - particle_ori
    innov_ori = np.arctan2(np.sin(innov_ori), np.cos(innov_ori))  # wrap
    
    # Mahalanobis distance
    try:
        cov_pos_inv = np.linalg.inv(cov_pos)
        mahal_pos = innov_pos.T @ cov_pos_inv @ innov_pos
    except np.linalg.LinAlgError:
        mahal_pos = 1e10
    
    try:
        cov_ori_inv = np.linalg.inv(cov_ori)
        mahal_ori = innov_ori.T @ cov_ori_inv @ innov_ori
    except np.linalg.LinAlgError:
        mahal_ori = 1e10
    
    likelihood = np.exp(-0.5 * (mahal_pos + mahal_ori))
    return likelihood


def update_step(particles, weights, measurement, cov_pos, cov_ori):
    """Update particle weights based on measurement likelihood."""
    num_particles = particles.shape[0]
    new_weights = np.zeros(num_particles)
    
    for i in range(num_particles):
        likelihood = compute_likelihood(particles[i], measurement, cov_pos, cov_ori)
        new_weights[i] = weights[i] * likelihood
    
    # Normalize
    weight_sum = new_weights.sum()
    if weight_sum < 1e-15:
        new_weights = np.ones(num_particles) / num_particles
    else:
        new_weights /= weight_sum
    
    return new_weights


# =============================================================================
# RESAMPLING
# =============================================================================

def systematic_resample(particles, weights):
    """Low-variance systematic resampling."""
    num_particles = len(particles)
    cumsum = np.cumsum(weights)
    
    # Systematic sampling
    positions = (np.arange(num_particles) + np.random.uniform()) / num_particles
    
    new_particles = np.zeros_like(particles)
    idx = 0
    
    for i, pos in enumerate(positions):
        while idx < num_particles and pos > cumsum[idx]:
            idx += 1
        new_particles[i] = particles[min(idx, num_particles-1)].copy()
    
    new_weights = np.ones(num_particles) / num_particles
    return new_particles, new_weights


def effective_sample_size(weights):
    """Calculate N_eff = 1 / sum(w_i^2)"""
    return 1.0 / np.sum(weights**2)


def adaptive_resample(particles, weights, threshold=0.5):
    """Resample only when N_eff drops below threshold."""
    num_particles = len(particles)
    neff = effective_sample_size(weights)
    
    if neff < threshold * num_particles:
        return systematic_resample(particles, weights), True
    else:
        return (particles.copy(), weights.copy()), False


# =============================================================================
# STATE ESTIMATION
# =============================================================================

def compute_weighted_mean_state(particles, weights):
    """Extract state estimate as weighted mean."""
    return np.average(particles, weights=weights, axis=0)


def evaluate_against_ground_truth(particles, weights, vicon_gt, vicon_time, current_time):
    """Compare estimate to ground truth."""
    vicon_idx = np.argmin(np.abs(vicon_time - current_time))
    gt_pos = vicon_gt[0:3, vicon_idx]
    gt_ori = vicon_gt[3:6, vicon_idx]
    
    est_state = compute_weighted_mean_state(particles, weights)
    est_pos = est_state[ParticleState.POS_IDX]
    est_ori = est_state[ParticleState.ORI_IDX]
    
    pos_error = np.linalg.norm(est_pos - gt_pos)
    ori_error = np.linalg.norm(est_ori - gt_ori)
    
    return pos_error, ori_error, gt_pos, gt_ori


# =============================================================================
# MAIN FILTER LOOP
# =============================================================================

def run_particle_filter(dataset, vicon_gt, vicon_time, tag_corners,
                       num_particles=1000, process_noise=None, 
                       meas_cov_pos=None, meas_cov_ori=None,
                       resample_threshold=0.7, max_steps=None):
    """
    Execute complete particle filter.
    
    Returns:
        results: dict with trajectory and statistics
    """
    if process_noise is None:
        process_noise = {
            'gyro': 0.05,
            'accel': 0.5,
            'gyro_bias': 0.005,
            'accel_bias': 0.05
        }
    
    if meas_cov_pos is None:
        meas_cov_pos = np.diag([0.2**2, 0.2**2, 0.08**2])
    
    if meas_cov_ori is None:
        meas_cov_ori = np.diag([(40*np.pi/180)**2, (40*np.pi/180)**2, (8*np.pi/180)**2])
    
    # Initialize
    print(f"\nInitializing {num_particles} particles...")
    init_state, init_cov = setup_initial_state(dataset, vicon_gt, vicon_time)
    particles, weights = create_particle_set(num_particles, init_state, init_cov)
    
    # Storage
    trajectory = []
    errors_pos = []
    errors_ori = []
    neff_history = []
    resample_count = 0
    timestamps = []
    
    # Find packets with visible tags
    visible_packets = []
    for i, pkt in enumerate(dataset):
        ids = pkt['id']
        if isinstance(ids, (int, float)):
            has_tags = (ids != 0)
        elif hasattr(ids, '__len__'):
            has_tags = (len(ids) > 0)
        else:
            has_tags = False
        
        if has_tags:
            visible_packets.append(i)
    
    if max_steps is not None:
        visible_packets = visible_packets[:max_steps]
    
    print(f"Running filter on {len(visible_packets)} packets with visible tags...")
    
    # Main loop
    prev_time = dataset[visible_packets[0]]['t']
    
    for step_idx, pkt_idx in enumerate(visible_packets):
        packet = dataset[pkt_idx]
        current_time = packet['t']
        dt = current_time - prev_time if step_idx > 0 else 0.01
        prev_time = current_time
        
        # Get IMU data
        omega = np.array(packet['omg']).flatten()
        accel = np.array(packet['acc']).flatten()
        
        # PREDICT
        particles = prediction_step(particles, omega, accel, dt, process_noise)
        
        # UPDATE
        measurement = extract_measurement_from_packet(packet, tag_corners)
        if measurement is not None:
            weights = update_step(particles, weights, measurement, meas_cov_pos, meas_cov_ori)
        
        # Track N_eff
        neff = effective_sample_size(weights)
        neff_history.append(neff)
        
        # RESAMPLE
        (particles, weights), did_resample = adaptive_resample(
            particles, weights, threshold=resample_threshold
        )
        if did_resample:
            resample_count += 1
        
        # Evaluate
        pos_err, ori_err, gt_pos, gt_ori = evaluate_against_ground_truth(
            particles, weights, vicon_gt, vicon_time, current_time
        )
        
        errors_pos.append(pos_err)
        errors_ori.append(ori_err)
        timestamps.append(current_time)
        
        # Store trajectory
        est_state = compute_weighted_mean_state(particles, weights)
        trajectory.append({
            'time': current_time,
            'estimated_state': est_state.copy(),
            'ground_truth_pos': gt_pos.copy(),
            'ground_truth_ori': gt_ori.copy(),
            'pos_error': pos_err,
            'ori_error': ori_err,
            'neff': neff
        })
        
        if (step_idx + 1) % 20 == 0:
            print(f"  Step {step_idx+1}/{len(visible_packets)}: "
                  f"t={current_time:.2f}s, err={pos_err:.3f}m, N_eff={neff:.0f}")
    
    results = {
        'trajectory': trajectory,
        'timestamps': np.array(timestamps),
        'position_errors': np.array(errors_pos),
        'orientation_errors': np.array(errors_ori),
        'neff_history': np.array(neff_history),
        'resample_count': resample_count,
        'num_particles': num_particles,
        'process_noise': process_noise,
        'final_particles': particles,
        'final_weights': weights
    }
    
    return results


# =============================================================================
# ANALYSIS AND COMPARISON
# =============================================================================

def compare_particle_counts(dataset, vicon_gt, vicon_time, tag_corners,
                           particle_counts=[250, 500, 1000, 2000, 3000],
                           num_steps=100):
    """Run filter with different particle counts for comparison."""
    all_results = {}
    
    for n_particles in particle_counts:
        print(f"\n{'='*70}")
        print(f"Testing with {n_particles} particles")
        print('='*70)
        
        start_time = time.time()
        results = run_particle_filter(
            dataset, vicon_gt, vicon_time, tag_corners,
            num_particles=n_particles,
            max_steps=num_steps
        )
        elapsed = time.time() - start_time
        
        results['computation_time'] = elapsed
        all_results[n_particles] = results
        
        print(f"\nCompleted in {elapsed:.2f}s")
        print(f"  Mean position error: {np.mean(results['position_errors']):.3f} m")
        print(f"  Resampling events: {results['resample_count']}")
    
    return all_results


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_filter_results(results):
    """Generate comprehensive plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    times = results['timestamps']
    pos_err = results['position_errors']
    ori_err = np.degrees(results['orientation_errors'])
    neff = results['neff_history']
    
    # Position error
    axes[0, 0].plot(times, pos_err, 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Position Error (m)')
    axes[0, 0].set_title('Position Tracking Error')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Orientation error
    axes[0, 1].plot(times, ori_err, 'r-', linewidth=2)
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Orientation Error (deg)')
    axes[0, 1].set_title('Orientation Tracking Error')
    axes[0, 1].grid(True, alpha=0.3)
    
    # N_eff
    axes[1, 0].plot(times, neff, 'g-', linewidth=2)
    axes[1, 0].axhline(results['num_particles']/2, color='r', linestyle='--', label='50% threshold')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Effective Sample Size')
    axes[1, 0].set_title(f'Particle Degeneracy (Resampled {results["resample_count"]}x)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Error statistics
    axes[1, 1].hist(pos_err, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(np.mean(pos_err), color='r', linestyle='--', 
                      linewidth=2, label=f'Mean: {np.mean(pos_err):.3f}m')
    axes[1, 1].set_xlabel('Position Error (m)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Error Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('particle_filter_results.png', dpi=300)
    plt.show()


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    print("="*70)
    print("PARTICLE FILTER FOR DRONE LOCALIZATION")
    print("="*70)
    
    # Load data
    data_file = "/home/sarthak_m/advRobotNav/A2_ParticleFilter/scripts/data/studentdata6.mat"
    print(f"\nLoading dataset from {data_file}...")
    dataset, vicon_gt, vicon_time = load_mat_file(data_file)
    tag_corners = calculate_corners(TAG_IDS)
    print(f"Loaded {len(dataset)} packets and {len(tag_corners)} tag corners")
    
    # Run single experiment
    print("\nRunning particle filter with 1000 particles...")
    results = run_particle_filter(
        dataset, vicon_gt, vicon_time, tag_corners,
        num_particles=5000,
        max_steps=100
    )
    
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"Mean position error: {np.mean(results['position_errors']):.3f} ± {np.std(results['position_errors']):.3f} m")
    print(f"Mean orientation error: {np.degrees(np.mean(results['orientation_errors'])):.2f}°")
    print(f"Resampling events: {results['resample_count']}")
    print(f"Final N_eff: {results['neff_history'][-1]:.1f}")
    
    # Visualize
    plot_filter_results(results)
    
    # Optional: Compare different particle counts
    # compare_results = compare_particle_counts(
    #     dataset, vicon_gt, vicon_time, tag_corners,
    #     particle_counts=[250, 500, 1000, 2000],
    #     num_steps=50
    # )