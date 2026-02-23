import numpy as np
import pandas as pd
import os
import scipy
import scipy.linalg
from scipy.linalg import block_diag
from inertial_nav_system import InertialNavigationSystem
import matplotlib.pyplot as plt
from tqdm import tqdm
from haversine import haversine, Unit


def read_imu_gps_dataset(filepath):
    """
    Load IMU and GPS measurements from CSV file.
    
    Args:
        filepath: Path to input data file
        
    Returns:
        Tuple containing all sensor measurements and metadata
    """
    dataset = pd.read_csv(filepath)
    
    # Time conversion to seconds from start
    dataset['time'] = pd.to_datetime(dataset['time'])
    t_initial = dataset['time'].iloc[0]
    time_vector = (dataset['time'] - t_initial).dt.total_seconds().values

    # Extract IMU accelerometer data (gravity-compensated)
    gravity_vector = dataset[['grav_x', 'grav_y', 'grav_z']].values
    accel_raw = dataset[['acc_x', 'acc_y', 'acc_z']].values
    accel_corrected = accel_raw - gravity_vector
    
    # Extract gyroscope data
    gyro_data = dataset[['gyro_x', 'gyro_y', 'gyro_z']].values
    
    # Extract GPS position (convert to radians)
    gps_position = dataset[['latitude', 'longitude', 'altitude']].values
    gps_position[:, 0] = np.deg2rad(gps_position[:, 0])
    gps_position[:, 1] = np.deg2rad(gps_position[:, 1])
    
    # Extract attitude angles
    attitude_data = dataset[['roll', 'pitch', 'yaw']].values
    
    # Extract GPS velocity metadata
    gps_velocity_raw = dataset[['speed', 'bearing']].values
    velocity_ned, time_vector = transform_gps_velocity_to_ned(gps_velocity_raw, gps_position, time_vector)

    # Extract accuracy metrics
    velocity_accuracy = dataset[['bearingAccuracy', 'speedAccuracy']].values
    altitude_accuracy = dataset['verticalAccuracy'].values
    horizontal_accuracy = dataset['horizontalAccuracy'].values
    
    return (accel_corrected, gyro_data, gps_position, attitude_data, 
            velocity_ned, velocity_accuracy, altitude_accuracy, 
            horizontal_accuracy, time_vector, gps_velocity_raw)


def read_reference_trajectory(filepath):
    """
    Load reference/ground truth navigation data.
    
    Args:
        filepath: Path to baseline reference file
        
    Returns:
        Tuple containing reference states and covariances
    """
    reference_data = pd.read_csv(filepath)
    
    # Convert timestamps
    reference_data['timestamp'] = pd.to_datetime(reference_data['timestamp'])
    t_start = reference_data['timestamp'].iloc[0]
    time_ref = (reference_data['timestamp'] - t_start).dt.total_seconds().values

    # Extract bias estimates
    accel_bias_ref = reference_data[['acc_bias_x', 'acc_bias_y', 'acc_bias_z']].values
    gyro_bias_ref = reference_data[['gyro_bias_x', 'gyro_bias_y', 'gyro_bias_z']].values

    # Extract position, velocity, and attitude
    position_ref = reference_data[['latitude', 'longitude', 'altitude']].values
    attitude_ref = reference_data[['roll', 'pitch', 'yaw']].values
    velocity_ref = reference_data[['velocity_north', 'velocity_east', 'velocity_down']].values

    # Extract covariance data
    position_covariance = reference_data[['latitude_cov', 'longitude_cov', 'altitude_cov']].values
    velocity_covariance = reference_data[['velocity_n_cov', 'velocity_e_cov', 'velocity_d_cov']].values
    attitude_covariance = reference_data[['roll_cov', 'pitch_cov', 'yaw_cov']].values
    accel_bias_covariance = reference_data[['acc_bias_x_cov', 'acc_bias_y_cov', 'acc_bias_z_cov']].values
    gyro_bias_covariance = reference_data[['gyro_bias_x_cov', 'gyro_bias_y_cov', 'gyro_bias_z_cov']].values

    return (accel_bias_ref, gyro_bias_ref, position_ref, attitude_ref, 
            velocity_ref, position_covariance, velocity_covariance, 
            attitude_covariance, accel_bias_covariance, gyro_bias_covariance, time_ref)


def transform_gps_velocity_to_ned(velocity_data, position_data, time_array):
    """
    Convert GPS speed and bearing to NED velocity components.
    
    Args:
        velocity_data: GPS speed and bearing measurements
        position_data: GPS position for altitude derivative
        time_array: Time stamps
        
    Returns:
        NED velocity vector and modified time array
    """
    # Decompose horizontal velocity into north and east components
    speed = velocity_data[:, 0]
    bearing_rad = velocity_data[:, 1] * np.pi / 180.0
    
    velocity_north = speed * np.cos(bearing_rad)
    velocity_east = speed * np.sin(bearing_rad)
    
    # Compute vertical velocity from altitude differences
    altitude_seq = position_data[:, 2].copy()
    altitude_seq[1:] = altitude_seq[1:] - altitude_seq[0:-1]
    altitude_seq[0] = 0.0

    time_array[1:] = time_array[1:] - time_array[0:-1]
    time_array[0] = time_array[1]
    velocity_down = altitude_seq / time_array

    velocity_ned = np.hstack((velocity_north.reshape(-1, 1), 
                              velocity_east.reshape(-1, 1), 
                              velocity_down.reshape(-1, 1)))

    return velocity_ned, time_array


def initialize_navigation_state(position, attitude, velocity):
    """
    Construct initial state vector for navigation filter.
    
    Args:
        position: Initial position vector
        attitude: Initial attitude angles
        velocity: Initial velocity vector
        
    Returns:
        15-element state vector
    """
    pos_init = position[0, :].reshape(-1, 1)
    att_init = attitude[0, :].reshape(-1, 1)
    vel_init = velocity[0, :].reshape(-1, 1)
    bias_accel_init = np.zeros_like(pos_init)
    bias_gyro_init = np.zeros_like(pos_init)

    # Concatenate all state components
    state_vector = np.vstack((pos_init, 
                              vel_init, 
                              att_init, 
                              bias_accel_init, 
                              bias_gyro_init))
    return state_vector


def dcm_to_euler_angles(dcm):
    """
    Extract Euler angles from direction cosine matrix.
    
    Args:
        dcm: 3x3 direction cosine matrix
        
    Returns:
        Euler angles [roll, pitch, yaw]
    """
    # Ensure orthonormality
    dcm = enforce_orthonormality(dcm)
    
    # Extract pitch with clamping
    theta = -np.arcsin(np.clip(dcm[2, 0], -1.0, 1.0))

    # Handle gimbal lock condition
    if abs(dcm[2, 0]) > 0.999:
        phi = 0.0
        psi = np.arctan2(-dcm[0, 1], dcm[1, 1])
    else:
        phi = np.arctan2(dcm[2, 1], dcm[2, 2])
        psi = np.arctan2(dcm[1, 0], dcm[0, 0])

    euler_angles = np.array([[phi], [theta], [psi]])
    return euler_angles


def enforce_orthonormality(matrix):
    """
    Apply Gram-Schmidt orthonormalization to restore matrix properties.
    
    Args:
        matrix: 3x3 rotation matrix
        
    Returns:
        Orthonormalized matrix
    """
    # Normalize first row vector
    v1 = matrix[0] / np.linalg.norm(matrix[0])
    
    # Orthogonalize second row relative to first
    v2 = matrix[1] - np.dot(matrix[1], v1) * v1
    v2 = v2 / np.linalg.norm(v2)

    # Compute third row via cross product
    v3 = np.cross(v1, v2)

    matrix_corrected = np.vstack([v1, v2, v3])
    return matrix_corrected


class UnscentedKalmanNavigator:
    """
    Unscented Kalman Filter for INS/GPS integrated navigation.
    Fuses inertial measurements with GPS observations for state estimation.
    """
    
    def __init__(self, sensor_data_dir, reference_data_dir, data_filename, 
                 dimension_state=15, dimension_measurement=6):
        """
        Initialize UKF navigator with data paths and dimensions.
        
        Args:
            sensor_data_dir: Directory containing sensor measurements
            reference_data_dir: Directory containing reference trajectories
            data_filename: Name of file to process
            dimension_state: State vector dimension (default 15)
            dimension_measurement: Measurement vector dimension (default 6)
        """
        # UKF tuning parameters
        self.param_alpha = 1e-1
        self.param_kappa = 0.0
        self.param_beta = 2.0
        
        # Dimensional parameters
        self.dim_state = dimension_state
        self.count_sigma_state = 2 * dimension_state + 1
        self.dim_meas = dimension_measurement
        self.count_sigma_meas = 2 * dimension_measurement + 1

        # Compute scaling factors
        self.scaling_lambda_state = self.param_alpha**2 * (self.dim_state + self.param_kappa) - self.dim_state
        self.scaling_lambda_meas = self.param_alpha**2 * (self.dim_meas + self.param_kappa) - self.dim_meas

        # Construct file paths
        sensor_filepath = os.path.join(sensor_data_dir, data_filename)
        reference_filepath = os.path.join(reference_data_dir, data_filename)
        
        # Load measurement data
        (self.accel_data, self.gyro_data, self.gps_pos, self.attitude_data, 
         self.velocity_data, self.vel_acc, self.alt_acc, self.horiz_acc, 
         self.time_steps, self.gps_vel_raw) = read_imu_gps_dataset(sensor_filepath)
        
        # Load reference data
        (self.ref_accel_bias, self.ref_gyro_bias, self.ref_position, 
         self.ref_attitude, self.ref_velocity, self.ref_pos_cov, 
         self.ref_vel_cov, self.ref_att_cov, self.ref_accel_cov, 
         self.ref_gyro_cov, self.ref_time) = read_reference_trajectory(reference_filepath)
        
        # Initialize state estimate
        self.state_estimate = initialize_navigation_state(self.gps_pos, self.attitude_data, self.velocity_data)
        self.prev_altitude_variance = 0.0
        
        # Define process noise covariance
        self.Q_process = np.diag([1e-3, 1e-3, 1e-3,  # position process noise
                                  1e-2, 1e-2, 1e-2,  # velocity process noise
                                  1e-3, 1e-3, 1e-3,  # attitude process noise
                                  1e-6, 1e-6, 1e-6,  # accel bias process noise
                                  1e-6, 1e-6, 1e-6]) # gyro bias process noise
        
        self.P_covariance = self.Q_process.copy()

        # Compute sigma point weights
        self.weights_covariance, self.weights_mean = self.calculate_sigma_weights(
            self.scaling_lambda_state, self.dim_state, self.count_sigma_state)
        
        self.weights_covariance_meas, self.weights_mean_meas = self.calculate_sigma_weights(
            self.scaling_lambda_meas, self.dim_meas, self.count_sigma_meas)

        # Initialize INS mechanization engine
        self.ins_engine = InertialNavigationSystem()

        # Allocate storage for estimates
        self.trajectory_position = np.zeros((self.time_steps.shape[0], 3))
        self.trajectory_attitude = np.zeros((self.time_steps.shape[0], 3))
        self.trajectory_velocity = np.zeros((self.time_steps.shape[0], 3))


    def calculate_sigma_weights(self, scaling_lambda, dimension, sigma_count):
        """
        Compute weights for sigma point mean and covariance calculations.
        
        Args:
            scaling_lambda: Lambda scaling parameter
            dimension: Dimension of space
            sigma_count: Total number of sigma points
            
        Returns:
            Tuple of (covariance_weights, mean_weights)
        """
        weight_mean_array = np.zeros(sigma_count)
        weight_cov_array = np.zeros(sigma_count)

        # Central sigma point weights
        weight_mean_array[0] = scaling_lambda / (scaling_lambda + dimension)
        weight_cov_array[0] = weight_mean_array[0] + 1 - self.param_alpha**2 + self.param_beta

        # Surrounding sigma point weights
        weight_mean_array[1:] = 1 / (2 * (dimension + scaling_lambda))
        weight_cov_array[1:] = 1 / (2 * (dimension + scaling_lambda))
        
        return weight_cov_array, weight_mean_array
    

    def generate_sigma_point_set(self, state_mean, state_covariance, 
                                  dimension, sigma_count, scaling_lambda):
        """
        Generate sigma points using unscented transform.
        
        Args:
            state_mean: Mean state vector
            state_covariance: State covariance matrix
            dimension: State dimension
            sigma_count: Number of sigma points
            scaling_lambda: Scaling parameter
            
        Returns:
            Matrix of sigma points (dimension × sigma_count)
        """
        # Symmetrize covariance
        state_covariance = 0.5 * (state_covariance + state_covariance.T)

        sigma_matrix = np.zeros((dimension, sigma_count))
        sigma_matrix[:, 0] = state_mean.flatten().copy()

        # Compute matrix square root via Cholesky decomposition
        try:
            sqrt_matrix = np.linalg.cholesky(state_covariance)
        except np.linalg.LinAlgError:
            # Add regularization if Cholesky fails
            regularization = 1e-9 * max(1.0, np.max(np.abs(np.diag(state_covariance))))
            cholesky_successful = False
            perturbation = regularization
            
            # Iterative regularization
            for attempt in range(8):
                try:
                    sqrt_matrix = np.linalg.cholesky(state_covariance + perturbation * np.eye(dimension))
                    cholesky_successful = True
                    break
                except np.linalg.LinAlgError:
                    perturbation *= 10.0
            
            # Fallback: eigenvalue decomposition
            if not cholesky_successful:
                eigen_values, eigen_vectors = np.linalg.eigh(state_covariance)
                eigen_values = np.clip(eigen_values, 1e-12, None)
                state_covariance = eigen_vectors @ np.diag(eigen_values) @ eigen_vectors.T
                sqrt_matrix = np.linalg.cholesky(state_covariance)
        
        sqrt_matrix = np.sqrt(dimension + scaling_lambda) * sqrt_matrix
        
        # Generate positive direction sigma points
        for idx in range(1, dimension + 1):
            sigma_matrix[:, idx] = state_mean.flatten() + sqrt_matrix[:, idx-1]
        
        # Generate negative direction sigma points
        for idx in range(dimension + 1, sigma_count):
            sigma_matrix[:, idx] = state_mean.flatten() - sqrt_matrix[:, idx - dimension - 1]

        return sigma_matrix
    

    def aggregate_sigma_statistics(self, sigma_point_set, noise_covariance, 
                                    weight_cov, weight_mean):
        """
        Compute mean and covariance from weighted sigma points.
        
        Args:
            sigma_point_set: Matrix of sigma points
            noise_covariance: Additive noise covariance
            weight_cov: Covariance weights
            weight_mean: Mean weights
            
        Returns:
            Tuple of (mean_vector, covariance_matrix)
        """
        mean_aggregated = np.zeros((sigma_point_set.shape[0], 1))
        covariance_aggregated = np.zeros((sigma_point_set.shape[0], sigma_point_set.shape[0]))

        # Compute weighted mean
        for k_idx in range(sigma_point_set.shape[1]):
            mean_aggregated += weight_mean[k_idx] * sigma_point_set[:, k_idx].reshape(-1, 1)
        
        # Compute weighted covariance
        for k_idx in range(sigma_point_set.shape[1]):
            error_vector = sigma_point_set[:, k_idx].reshape(-1, 1) - mean_aggregated
            
            # Numerical safety check
            max_error = np.max(np.abs(error_vector))
            if not np.isfinite(max_error) or max_error > 1e12:
                print(f"Warning: Large error in sigma point {k_idx}: {max_error}")
                error_vector = np.clip(error_vector, -1e12, 1e12)
            
            covariance_aggregated += weight_cov[k_idx] * (error_vector @ error_vector.T)
        
        # Ensure symmetry and add process noise
        covariance_aggregated = 0.5 * (covariance_aggregated + covariance_aggregated.T)
        covariance_aggregated += noise_covariance

        # Numerical conditioning
        conditioning_factor = 1e-10 * max(1.0, np.max(np.abs(np.diag(covariance_aggregated))))
        covariance_aggregated += conditioning_factor * np.eye(sigma_point_set.shape[0])

        return mean_aggregated, covariance_aggregated


    def time_update_phase(self, sigma_point_ensemble, time_delta, sample_index):
        """
        Propagate sigma points through nonlinear dynamics model.
        
        Args:
            sigma_point_ensemble: Current sigma points
            time_delta: Integration time step
            sample_index: Current measurement index
            
        Returns:
            Tuple of (predicted_mean, predicted_covariance, propagated_sigma_points)
        """
        propagated_ensemble = np.zeros_like(sigma_point_ensemble)

        # Propagate each sigma point through INS equations
        for j_idx in range(sigma_point_ensemble.shape[1]):
            # Execute INS mechanization cycle
            dcm_updated, vel_updated, pos_updated = self.ins_engine.execute_update_cycle(
                sigma_point_ensemble[:, j_idx].reshape(-1, 1),
                self.accel_data[sample_index, :].reshape(-1, 1),
                self.gyro_data[sample_index, :].reshape(-1, 1),
                time_delta
            )
            
            # Constrain latitude to valid range
            pos_updated[0] = np.clip(pos_updated[0], -np.pi/2 + 1e-6, np.pi/2 - 1e-6)
            
            # Validate propagation results
            if not np.isfinite(pos_updated).all() or not np.isfinite(vel_updated).all() or not np.isfinite(dcm_updated).all():
                print(f"Warning: Non-finite values at step {sample_index}, sigma point {j_idx}")
                propagated_ensemble[:, j_idx] = sigma_point_ensemble[:, j_idx]
                continue
            
            # Extract Euler angles from DCM
            attitude_updated = dcm_to_euler_angles(dcm_updated)
            
            # Assemble propagated state
            propagated_ensemble[:9, j_idx] = np.hstack((pos_updated.flatten(), 
                                                        vel_updated.flatten(), 
                                                        attitude_updated.flatten()))
            # Bias states remain unchanged
            propagated_ensemble[9:, j_idx] = sigma_point_ensemble[9:, j_idx]

        # Aggregate propagated sigma points
        mean_predicted, cov_predicted = self.aggregate_sigma_statistics(
            propagated_ensemble, self.Q_process, self.weights_covariance, self.weights_mean)
        
        return mean_predicted, cov_predicted, propagated_ensemble
    

    def construct_measurement_covariance(self, time_delta, sample_index):
        """
        Compute measurement noise covariance matrix from GPS accuracies.
        
        Args:
            time_delta: Time step
            sample_index: Current measurement index
            
        Returns:
            6x6 measurement noise covariance matrix
        """
        # Horizontal position uncertainty
        sigma_north = max(1e-6, self.horiz_acc[sample_index]**2 / 2)
        sigma_east = max(1e-6, self.horiz_acc[sample_index]**2 / 2)

        latitude_current = self.state_estimate[0, 0]
        altitude_current = self.state_estimate[2, 0]

        # Validate latitude
        if not (-np.pi/2 <= latitude_current <= np.pi/2):
            print(f"Warning: Invalid latitude {np.rad2deg(latitude_current)} degrees")
            latitude_current = np.clip(latitude_current, -np.pi/2 + 1e-6, np.pi/2 - 1e-6)
            self.state_estimate[0, 0] = latitude_current

        # Compute Earth radii at current location
        radius_meridian = self.ins_engine.compute_meridian_radius(latitude_current)
        radius_prime_vertical = self.ins_engine.compute_prime_vertical_radius(latitude_current)

        # Transform position uncertainties to geodetic coordinates
        denominator_lat = max(1e-3, radius_meridian + altitude_current)
        denominator_lon = max(1e-3, (radius_prime_vertical + altitude_current) * max(1e-6, abs(np.cos(latitude_current))))
        
        variance_lat = sigma_north / denominator_lat
        variance_lon = sigma_east / denominator_lon
        variance_alt = max(1e-6, self.alt_acc[sample_index]**2)

        R_position = np.diag(np.array([variance_lat, variance_lon, variance_alt]))

        # Velocity uncertainty from GPS speed/bearing
        gps_speed = max(1e-3, self.gps_vel_raw[sample_index, 0])
        gps_bearing = np.deg2rad(self.gps_vel_raw[sample_index, 1])
        
        # Jacobian for velocity transformation
        jacobian_vel = np.array([
            [np.cos(gps_bearing), -gps_speed * np.sin(gps_bearing)],
            [np.sin(gps_bearing), gps_speed * np.cos(gps_bearing)]
        ])
        
        sigma_bearing_acc = max(1e-4, self.vel_acc[sample_index, 0])
        sigma_speed_acc = max(1e-3, self.vel_acc[sample_index, 1])
        
        cov_speed_bearing = np.array([
            [sigma_speed_acc**2, 0],
            [0, sigma_bearing_acc**2]
        ])
        
        R_velocity_horizontal = jacobian_vel @ cov_speed_bearing @ jacobian_vel.T

        # Ensure positive definiteness
        R_velocity_horizontal = 0.5 * (R_velocity_horizontal + R_velocity_horizontal.T)
        minimum_variance = 1e-4
        if R_velocity_horizontal[0, 0] < minimum_variance or R_velocity_horizontal[1, 1] < minimum_variance:
            R_velocity_horizontal += np.eye(2) * minimum_variance
        
        # Vertical velocity uncertainty
        time_delta_safe = max(0.01, time_delta)
        variance_vel_vertical = (self.prev_altitude_variance + variance_alt) / (time_delta_safe**2)
        variance_vel_vertical = max(1e-4, min(variance_vel_vertical, 1e6))
        R_velocity_vertical = np.array([[variance_vel_vertical]])
        
        self.prev_altitude_variance = variance_alt

        # Assemble full measurement covariance
        R_measurement = block_diag(R_position, R_velocity_horizontal, R_velocity_vertical)
        
        # Final conditioning
        R_measurement = 0.5 * (R_measurement + R_measurement.T)
        R_measurement += np.eye(6) * 1e-8
        
        return R_measurement
    

    def measurement_update_phase(self, observation_vector, propagated_sigma_ensemble, 
                                  measurement_noise, predicted_mean, predicted_cov, cov_weights):
        """
        Update state estimate using GPS observations.
        
        Args:
            observation_vector: GPS measurement vector
            propagated_sigma_ensemble: Propagated sigma points
            measurement_noise: Measurement noise covariance
            predicted_mean: Predicted state mean
            predicted_cov: Predicted state covariance
            cov_weights: Covariance weights
            
        Returns:
            Tuple of (updated_mean, updated_covariance)
        """
        # Extract measurement sigma points (first 6 states)
        meas_sigma_ensemble = propagated_sigma_ensemble[:6, :].copy()

        # Validate observation
        if not np.isfinite(observation_vector).all():
            print("Warning: Invalid measurement, skipping update")
            return predicted_mean, predicted_cov

        # Compute predicted measurement statistics
        predicted_meas_mean, predicted_meas_cov = self.aggregate_sigma_statistics(
            meas_sigma_ensemble, measurement_noise, self.weights_covariance, self.weights_mean)

        # Check for numerical issues
        if not np.isfinite(predicted_meas_mean).all() or not np.isfinite(predicted_meas_cov).all():
            print("Warning: Non-finite measurement statistics, skipping update")
            return predicted_mean, predicted_cov

        # Compute cross-covariance between state and measurement
        Pxy_cross = np.zeros((self.dim_state, self.dim_meas))
        for k_idx in range(meas_sigma_ensemble.shape[1]):
            state_deviation = propagated_sigma_ensemble[:, k_idx].reshape(-1, 1) - predicted_mean
            meas_deviation = meas_sigma_ensemble[:, k_idx].reshape(-1, 1) - predicted_meas_mean
            
            if np.isfinite(state_deviation).all() and np.isfinite(meas_deviation).all():
                Pxy_cross += cov_weights[k_idx] * state_deviation @ meas_deviation.T
        
        # Compute Kalman gain matrix
        try:
            meas_cov_regularized = predicted_meas_cov + np.eye(self.dim_meas) * 1e-6
            kalman_gain_matrix = Pxy_cross @ np.linalg.inv(meas_cov_regularized)
        except np.linalg.LinAlgError:
            print("Warning: Singular measurement covariance, using pseudo-inverse")
            kalman_gain_matrix = Pxy_cross @ np.linalg.pinv(predicted_meas_cov)
        
        # Compute innovation
        innovation_vector = observation_vector - predicted_meas_mean
        
        # Mahalanobis distance outlier detection
        try:
            mahalanobis_squared = innovation_vector.T @ np.linalg.inv(predicted_meas_cov) @ innovation_vector
            if mahalanobis_squared > 50:
                print(f"Warning: Large Mahalanobis distance ({mahalanobis_squared[0,0]:.2f})")
                kalman_gain_matrix *= 0.1  # Attenuate gain for suspected outlier
        except:
            pass

        # State update equations
        updated_mean = predicted_mean + kalman_gain_matrix @ innovation_vector
        updated_cov = predicted_cov - kalman_gain_matrix @ predicted_meas_cov @ kalman_gain_matrix.T
        
        # Enforce symmetry
        updated_cov = 0.5 * (updated_cov + updated_cov.T)
        
        # Validate update
        if not np.isfinite(updated_mean).all() or not np.isfinite(updated_cov).all():
            print("Warning: Non-finite update results, reverting to prediction")
            return predicted_mean, predicted_cov
        
        return updated_mean, updated_cov
    

    def execute_filtering_loop(self):
        """
        Execute complete UKF cycle for entire dataset.
        """
        for idx, time_step in tqdm(enumerate(self.time_steps[:-1])):
            # Sanitize time step
            time_step = max(0.001, min(time_step, 1.0))
            
            # Validate covariance matrix
            if not np.isfinite(self.P_covariance).all():
                print(f"Error: Covariance invalid at iteration {idx}")
                self.P_covariance = np.diag(np.maximum(1e-6, np.abs(np.diag(self.Q_process))))
            
            # Validate state vector
            if not np.isfinite(self.state_estimate).all():
                print(f"Error: State invalid at iteration {idx}")
                
                # Attempt recovery from GPS
                if idx > 0 and np.isfinite(self.gps_pos[idx]).all() and \
                   np.isfinite(self.velocity_data[idx]).all() and \
                   np.isfinite(self.attitude_data[idx]).all():
                    self.state_estimate[:3] = self.gps_pos[idx].reshape(-1, 1)
                    self.state_estimate[3:6] = self.velocity_data[idx].reshape(-1, 1)
                    self.state_estimate[6:9] = self.attitude_data[idx].reshape(-1, 1)
                    self.state_estimate[9:] = 0.0
                    self.P_covariance = self.Q_process.copy() * 10
                    print(f"State recovery successful at iteration {idx}")
                else:
                    print(f"Cannot recover state at iteration {idx}, terminating")
                    break
            
            self.perform_state_validation(idx)
            
            # Construct observation vector
            observation = np.zeros((self.dim_meas, 1))
            observation[:3, 0] = self.gps_pos[idx].copy()
            observation[3:, 0] = self.velocity_data[idx].copy()

            # Generate sigma points
            sigma_ensemble = self.generate_sigma_point_set(
                self.state_estimate, self.P_covariance, 
                self.dim_state, self.count_sigma_state, self.scaling_lambda_state)

            # Validate IMU data availability
            imu_data_valid = not (np.isnan(self.accel_data[idx]).all() or 
                                 np.isnan(self.gyro_data[idx]).all())
            
            # Time update (prediction)
            if imu_data_valid:
                mean_after_prediction, cov_after_prediction, propagated_sigmas = \
                    self.time_update_phase(sigma_ensemble, time_step, idx)
            else:
                print(f"Warning: Invalid IMU data at iteration {idx}, skipping prediction")
                self.trajectory_position[idx, :] = self.state_estimate[:3].flatten()
                self.trajectory_position[idx, 0] = np.rad2deg(self.trajectory_position[idx, 0])
                self.trajectory_position[idx, 1] = np.rad2deg(self.trajectory_position[idx, 1])
                self.trajectory_velocity[idx, :] = self.state_estimate[3:6].flatten()
                self.trajectory_attitude[idx, :] = self.state_estimate[6:9].flatten()
                continue

            # Construct measurement noise covariance
            R_measurement_noise = self.construct_measurement_covariance(time_step, idx)
            
            # Validate GPS data availability
            gps_data_valid = not (np.isnan(self.gps_pos[idx]).all() or 
                                 np.isnan(self.velocity_data[idx]).all())
            
            # Measurement update (correction)
            if gps_data_valid:
                mean_after_update, cov_after_update = self.measurement_update_phase(
                    observation, propagated_sigmas, R_measurement_noise, 
                    mean_after_prediction, cov_after_prediction, self.weights_covariance)
            else:
                mean_after_update, cov_after_update = mean_after_prediction, cov_after_prediction
            
            self.state_estimate = mean_after_update
            self.P_covariance = cov_after_update

            # Archive estimates
            if np.isfinite(self.state_estimate[:3]).all():
                self.trajectory_position[idx, :] = self.state_estimate[:3].flatten()
                self.trajectory_position[idx, 0] = np.rad2deg(self.trajectory_position[idx, 0])
                self.trajectory_position[idx, 1] = np.rad2deg(self.trajectory_position[idx, 1])
            if np.isfinite(self.state_estimate[3:6]).all():
                self.trajectory_velocity[idx, :] = self.state_estimate[3:6].flatten()
            if np.isfinite(self.state_estimate[6:9]).all():
                self.trajectory_attitude[idx, :] = self.state_estimate[6:9].flatten()
    

    def compute_estimation_metrics(self):
        """
        Compute accuracy metrics comparing estimates to reference trajectory.
        
        Returns:
            Dictionary containing comprehensive error statistics
        """
        # Prepare comparison data
        reference_trajectory = self.ref_position
        estimated_trajectory = self.trajectory_position[:-1].copy()
        
        # Filter valid estimates
        valid_mask = ~np.all(estimated_trajectory == 0, axis=1)
        reference_trajectory = reference_trajectory[valid_mask]
        estimated_trajectory = estimated_trajectory[valid_mask]
        
        # Extract GPS accuracy metadata
        horizontal_accuracy_valid = self.horiz_acc[~np.isnan(self.horiz_acc)]
        vertical_accuracy_valid = self.alt_acc[~np.isnan(self.alt_acc)]
        
        # Determine GPS accuracy baselines
        if len(horizontal_accuracy_valid) > 0:
            baseline_horizontal_accuracy = np.mean(horizontal_accuracy_valid)
        else:
            baseline_horizontal_accuracy = 5.0
            print("   Note: Using default horizontal GPS accuracy of 5.0m")
        
        if len(vertical_accuracy_valid) > 0:
            baseline_vertical_accuracy = np.mean(vertical_accuracy_valid)
        else:
            baseline_vertical_accuracy = 10.0
            print("   Note: Using default vertical GPS accuracy of 10.0m")
        
        # Compute metric errors
        mean_latitude_radians = np.mean(np.deg2rad(reference_trajectory[:, 0]))
        
        error_latitude_meters = (estimated_trajectory[:, 0] - reference_trajectory[:, 0]) * 111139.0
        error_longitude_meters = (estimated_trajectory[:, 1] - reference_trajectory[:, 1]) * \
                                 111139.0 * np.cos(mean_latitude_radians)
        error_altitude_meters = estimated_trajectory[:, 2] - reference_trajectory[:, 2]
        
        # Component-wise statistics
        component_statistics = {
            'lat_mean': np.mean(np.abs(error_latitude_meters)),
            'lat_std': np.std(error_latitude_meters),
            'lat_max': np.max(np.abs(error_latitude_meters)),
            'lon_mean': np.mean(np.abs(error_longitude_meters)),
            'lon_std': np.std(error_longitude_meters),
            'lon_max': np.max(np.abs(error_longitude_meters)),
            'alt_mean': np.mean(np.abs(error_altitude_meters)),
            'alt_std': np.std(error_altitude_meters),
            'alt_max': np.max(np.abs(error_altitude_meters))
        }
        
        # Haversine great-circle distance
        haversine_distances = []
        for i in range(len(reference_trajectory)):
            point_reference = (reference_trajectory[i, 0], reference_trajectory[i, 1])
            point_estimated = (estimated_trajectory[i, 0], estimated_trajectory[i, 1])
            distance = haversine(point_reference, point_estimated, unit=Unit.METERS)
            haversine_distances.append(distance)
        
        haversine_distances = np.array(haversine_distances)
        haversine_statistics = {
            'mean': np.mean(haversine_distances),
            'median': np.median(haversine_distances),
            'std': np.std(haversine_distances),
            'max': np.max(haversine_distances),
            'min': np.min(haversine_distances)
        }
        
        # Root mean squared errors
        rmse_horizontal_2d = np.sqrt(np.mean(error_latitude_meters**2 + error_longitude_meters**2))
        rmse_latitude = np.sqrt(np.mean(error_latitude_meters**2))
        rmse_longitude = np.sqrt(np.mean(error_longitude_meters**2))
        rmse_altitude = np.sqrt(np.mean(error_altitude_meters**2))
        rmse_position_3d = np.sqrt(np.mean(error_latitude_meters**2 + 
                                           error_longitude_meters**2 + 
                                           error_altitude_meters**2))
        
        rmse_statistics = {
            'horizontal_2d': rmse_horizontal_2d,
            'latitude': rmse_latitude,
            'longitude': rmse_longitude,
            'altitude': rmse_altitude,
            'position_3d': rmse_position_3d
        }
        
        # GPS performance comparison
        percentage_within_horizontal = np.sum(haversine_distances < baseline_horizontal_accuracy) / \
                                      len(haversine_distances) * 100
        percentage_within_vertical = np.sum(np.abs(error_altitude_meters) < baseline_vertical_accuracy) / \
                                    len(error_altitude_meters) * 100
        
        cep_50_percentile = np.percentile(haversine_distances, 50)
        cep_95_percentile = np.percentile(haversine_distances, 95)
        
        gps_comparison_metrics = {
            'gps_horiz_accuracy': baseline_horizontal_accuracy,
            'gps_vert_accuracy': baseline_vertical_accuracy,
            'pct_within_horiz': percentage_within_horizontal,
            'pct_within_vert': percentage_within_vertical,
            'cep_50': cep_50_percentile,
            'cep_95': cep_95_percentile
        }
        
        return {
            'component_errors': component_statistics,
            'haversine': haversine_statistics,
            'rmse': rmse_statistics,
            'gps_comparison': gps_comparison_metrics
        }
    

    def display_performance_metrics(self):
        """
        Display formatted accuracy metrics to console.
        """
        # Display GPS accuracy data status
        print("\n" + "="*80)
        print("  GPS MEASUREMENT ACCURACY ANALYSIS")
        print("="*80)
        
        horizontal_valid_samples = self.horiz_acc[~np.isnan(self.horiz_acc)]
        vertical_valid_samples = self.alt_acc[~np.isnan(self.alt_acc)]
        
        print(f"\n   Horizontal Accuracy Metadata:")
        print(f"      Total samples: {len(self.horiz_acc)}")
        print(f"      Valid samples: {len(horizontal_valid_samples)}")
        if len(horizontal_valid_samples) > 0:
            print(f"      Average: {np.mean(horizontal_valid_samples):.3f} m")
        else:
            print(f"      Status: No valid data - using 5.0m default")
        
        print(f"\n   Vertical Accuracy Metadata:")
        print(f"      Total samples: {len(self.alt_acc)}")
        print(f"      Valid samples: {len(vertical_valid_samples)}")
        if len(vertical_valid_samples) > 0:
            print(f"      Average: {np.mean(vertical_valid_samples):.3f} m")
        else:
            print(f"      Status: No valid data - using 10.0m default")
        
        metrics = self.compute_estimation_metrics()

        print("\n")
        # Component errors section
        print("1. COMPONENT-WISE ERROR ANALYSIS")
        
        comp_errors = metrics['component_errors']
        print(f"\n   Latitude Errors:")
        print(f"      Mean: {comp_errors['lat_mean']:8.3f} m")
        print(f"      Std:  {comp_errors['lat_std']:8.3f} m")
        
        print(f"\n   Longitude Errors:")
        print(f"      Mean: {comp_errors['lon_mean']:8.3f} m")
        print(f"      Std:  {comp_errors['lon_std']:8.3f} m")
        
        print(f"\n   Altitude Errors:")
        print(f"      Mean: {comp_errors['alt_mean']:8.3f} m")
        print(f"      Std:  {comp_errors['alt_std']:8.3f} m")
        
        # Haversine distance section
        print("\n")
        print("2. GREAT-CIRCLE DISTANCE ERRORS")
        
        hav_stats = metrics['haversine']
        gps_comp = metrics['gps_comparison']
        
        using_default_h = len(horizontal_valid_samples) == 0
        using_default_v = len(vertical_valid_samples) == 0
        
        print(f"\n   Horizontal Position Errors:")
        print(f"      Mean:    {hav_stats['mean']:8.3f} m")
        print(f"      Median:  {hav_stats['median']:8.3f} m")
        print(f"      Std:     {hav_stats['std']:8.3f} m")
        
        print(f"\n   GPS Baseline Comparison:")
        print(f"      GPS Accuracy: {gps_comp['gps_horiz_accuracy']:8.3f} m {'(default)' if using_default_h else '(measured)'}")
        
        # RMSE section
        print("\n")
        print("3. ROOT MEAN SQUARED ERROR METRICS")
        
        rmse_vals = metrics['rmse']
        print(f"\n   2D Horizontal RMSE: {rmse_vals['horizontal_2d']:8.3f} m")
        print(f"      GPS Baseline: {gps_comp['gps_horiz_accuracy']:8.3f} m")
        
        print(f"\n   Vertical RMSE: {rmse_vals['altitude']:8.3f} m")
        print(f"      GPS Baseline: {gps_comp['gps_vert_accuracy']:8.3f} m")
        
        print(f"\n   3D Position RMSE: {rmse_vals['position_3d']:8.3f} m")
        
        # GPS comparison section
        print("\n")
        print("4. PERFORMANCE RELATIVE TO GPS")
        
        print(f"\n   Horizontal Containment:")
        print(f"      Within GPS Bound: {gps_comp['pct_within_horiz']:8.1f} %")
        
        print(f"\n   Vertical Containment:")
        print(f"      Within GPS Bound: {gps_comp['pct_within_vert']:8.1f} %")
        
        print(f"\n   Circular Error Probable:")
        print(f"      CEP-50: {gps_comp['cep_50']:8.3f} m")
        print(f"      CEP-95: {gps_comp['cep_95']:8.3f} m")
        
        # Summary section
        print("\n")
        print(" ### PERFORMANCE SUMMARY")
        
        print("\n")
        print(f"      UKF Horizontal: {rmse_vals['horizontal_2d']:.2f}m vs GPS: {gps_comp['gps_horiz_accuracy']:.2f}m")
        print(f"      UKF Vertical: {rmse_vals['altitude']:.2f}m vs GPS: {gps_comp['gps_vert_accuracy']:.2f}m")    

    def generate_visualization_plots(self):
        """
        Generate comprehensive visualization plots for analysis.
        """
        # Compute trajectory errors
        position_errors = self.trajectory_position[1:] - self.ref_position
        velocity_errors = self.trajectory_velocity[1:] - self.ref_velocity
        attitude_errors = self.trajectory_attitude[1:] - self.ref_attitude

        # State comparison plot
        fig, subplot_array = plt.subplots(6, 3, figsize=(12, 8))

        subplot_array[0,0].plot(self.trajectory_position[:-1, 0])
        subplot_array[0,0].set_ylabel("lat_est")
        subplot_array[1,0].plot(self.ref_position[:, 0])
        subplot_array[1,0].set_ylabel("lat_ref")
        subplot_array[2,0].plot(self.trajectory_position[:-1, 1])
        subplot_array[2,0].set_ylabel("lon_est")
        subplot_array[3,0].plot(self.ref_position[:, 1])
        subplot_array[3,0].set_ylabel("lon_ref")
        subplot_array[4,0].plot(self.trajectory_position[:-1, 2])
        subplot_array[4,0].set_ylabel("alt_est")
        subplot_array[5,0].plot(self.ref_position[:, 2])
        subplot_array[5,0].set_ylabel("alt_ref")

        subplot_array[0,1].plot(self.trajectory_velocity[:, 0])
        subplot_array[0,1].set_ylabel("vel_N_est")
        subplot_array[1,1].plot(self.ref_velocity[:, 0])
        subplot_array[1,1].set_ylabel("vel_N_ref")
        subplot_array[2,1].plot(self.trajectory_velocity[:, 1])
        subplot_array[2,1].set_ylabel("vel_E_est")
        subplot_array[3,1].plot(self.ref_velocity[:, 1])
        subplot_array[3,1].set_ylabel("vel_E_ref")
        subplot_array[4,1].plot(self.trajectory_velocity[:, 2])
        subplot_array[4,1].set_ylabel("vel_D_est")
        subplot_array[5,1].plot(self.ref_velocity[:, 2])
        subplot_array[5,1].set_ylabel("vel_D_ref")

        subplot_array[0,2].plot(self.trajectory_attitude[:, 0])
        subplot_array[0,2].set_ylabel("roll_est")
        subplot_array[1,2].plot(self.ref_attitude[:, 0])
        subplot_array[1,2].set_ylabel("roll_ref")
        subplot_array[2,2].plot(self.trajectory_attitude[:, 1])
        subplot_array[2,2].set_ylabel("pitch_est")
        subplot_array[3,2].plot(self.ref_attitude[:, 1])
        subplot_array[3,2].set_ylabel("pitch_ref")
        subplot_array[4,2].plot(self.trajectory_attitude[:, 2])
        subplot_array[4,2].set_ylabel("yaw_est")
        subplot_array[5,2].plot(self.ref_attitude[:, 2])
        subplot_array[5,2].set_ylabel("yaw_ref")
        
        # 2D trajectory plot
        fig, axes = plt.subplots(figsize=(12, 10))
        
        axes.plot(self.ref_position[:, 1], self.ref_position[:, 0], 'g-', 
                 linewidth=2, label='Reference Trajectory', alpha=0.7)
        axes.plot(self.trajectory_position[:-1, 1], self.trajectory_position[:-1, 0], 'r--', 
                 linewidth=2, label='UKF Estimate', alpha=0.7)
        
        axes.plot(self.ref_position[0, 1], self.ref_position[0, 0], 'go', 
                 markersize=10, label='Origin')
        axes.plot(self.ref_position[-1, 1], self.ref_position[-1, 0], 'gs', 
                 markersize=10, label='Destination')
        
        axes.set_xlabel('Longitude (degrees)')
        axes.set_ylabel('Latitude (degrees)')
        axes.set_title('Planar Trajectory Comparison')
        axes.legend()
        axes.grid(True, alpha=0.3)
        axes.axis('equal')
        
        plt.tight_layout()
        plt.savefig("trajectory_planar.png", dpi=150)
        plt.close()
        
        # 3D trajectory plot
        fig = plt.figure(figsize=(14, 10))
        axes_3d = fig.add_subplot(111, projection='3d')
        
        axes_3d.plot(self.ref_position[:, 1], self.ref_position[:, 0], 
                    self.ref_position[:, 2], 'g-', linewidth=2, 
                    label='Reference Trajectory', alpha=0.7)
        axes_3d.plot(self.trajectory_position[:-1, 1], self.trajectory_position[:-1, 0], 
                    self.trajectory_position[:-1, 2], 'r--', linewidth=2, 
                    label='UKF Estimate', alpha=0.7)
        
        axes_3d.set_xlabel('Longitude')
        axes_3d.set_ylabel('Latitude')
        axes_3d.set_zlabel('Altitude (m)')
        axes_3d.set_title('Three-Dimensional Trajectory Comparison')
        axes_3d.legend()
        axes_3d.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("trajectory_3d.png", dpi=150)
        plt.close()
        
        # Error evolution plot
        fig, error_subplots = plt.subplots(3, 1, figsize=(12, 8))
        
        sample_indices = np.arange(len(position_errors))
        
        error_subplots[0].plot(sample_indices, position_errors[:, 0], 'b-', linewidth=1.5)
        error_subplots[0].set_ylabel('Lat Error (deg)')
        error_subplots[0].set_title('Position Error Evolution')
        error_subplots[0].grid(True, alpha=0.3)
        
        error_subplots[1].plot(sample_indices, position_errors[:, 1], 'r-', linewidth=1.5)
        error_subplots[1].set_ylabel('Lon Error (deg)')
        error_subplots[1].grid(True, alpha=0.3)
        
        error_subplots[2].plot(sample_indices, position_errors[:, 2], 'g-', linewidth=1.5)
        error_subplots[2].set_ylabel('Alt Error (m)')
        error_subplots[2].set_xlabel('Sample Index')
        error_subplots[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("error_evolution.png", dpi=150)
        plt.close()
        
        print("\n=== Visualization Files Generated ===")
        print("1. comparison.png - State comparison matrix")
        print("2. trajectory_planar.png - 2D trajectory overlay")
        print("3. trajectory_3d.png - 3D trajectory visualization")
        print("4. error_evolution.png - Error time series")


    def perform_state_validation(self, iteration_index):
        """
        Validate state and covariance for numerical integrity.
        
        Args:
            iteration_index: Current iteration number
        """
        if not np.isfinite(self.state_estimate).all():
            print(f"Iteration {iteration_index}: State vector contains non-finite values")
            print(f"State: {self.state_estimate.T}")
            raise RuntimeError("State integrity compromised")
        
        if not np.isfinite(self.P_covariance).all():
            print(f"Iteration {iteration_index}: Covariance matrix contains non-finite values")
            print(f"Range: min={np.nanmin(self.P_covariance)}, max={np.nanmax(self.P_covariance)}")
            try:
                eigenvalue_spectrum = np.linalg.eigvalsh(self.P_covariance)
                print(f"Eigenvalues: min={eigenvalue_spectrum.min()}, max={eigenvalue_spectrum.max()}")
            except Exception as error:
                print(f"Eigenvalue computation failed: {error}")
            raise RuntimeError("Covariance integrity compromised")


if __name__ == "__main__":
    # Configure directory paths
    sensor_data_directory = "/home/sarthak_m/advRobotNav/P3_KalmanFilterNav/mems-nav-dataset/data/input"
    reference_data_directory = "/home/sarthak_m/advRobotNav/P3_KalmanFilterNav/mems-nav-dataset/data/baseline"
    
    # Enumerate available datasets
    available_datasets = [file for file in os.listdir(sensor_data_directory) if file.endswith(".csv")]
    
    # Process selected dataset
    for dataset_index, dataset_name in enumerate(available_datasets):
        if dataset_index == 1:  # Select second dataset
            print(f"Processing dataset: {dataset_name}")
            
            # Instantiate and execute UKF
            navigation_filter = UnscentedKalmanNavigator(
                sensor_data_directory, reference_data_directory, dataset_name)
            navigation_filter.execute_filtering_loop()
            
            # Generate performance analysis
            navigation_filter.display_performance_metrics()
            navigation_filter.generate_visualization_plots()
            
            print(f"Completed processing: {dataset_name}")