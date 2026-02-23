import numpy as np

class InertialNavigationSystem:
    """
    Inertial navigation implementation for tracking position and orientation
    using IMU sensor data (accelerometers and gyroscopes).
    """
    
    def __init__(self):
        # IMU sensor data storage
        self.angular_velocity = np.zeros((3, 1))
        self.linear_acceleration = None
        
        # Angular rate vectors
        self.omega_earth = np.zeros((3, 1))
        self.omega_transport = np.zeros((3, 1))
        
        # WGS-84 Earth model constants
        self.OMEGA_IE = 7.292115e-5  # Earth rotation rate (rad/s)
        self.A_EQUATOR = 6378137.0   # Semi-major axis (m)
        self.B_POLAR = 6356752.3142  # Semi-minor axis (m)
        
        # Derived Earth parameters
        self.eccentricity = np.sqrt(1 - (self.B_POLAR / self.A_EQUATOR)**2)
        
        # Gravity model parameters
        self.G_EQUATOR = 9.7803254459  # Surface gravity at equator (m/s^2)
        self.K_GRAVITY = 0.00193185265241  # Gravity formula coefficient
    
    def construct_skew_symmetric(self, vector):
        """
        Generates skew-symmetric matrix from 3D vector for cross product operations.
        
        Args:
            vector: 3x1 numpy array
            
        Returns:
            3x3 skew-symmetric matrix
        """
        omega_cross = np.array([
            [0, -vector[2,0], vector[1,0]],
            [vector[2,0], 0, -vector[0,0]],
            [-vector[1,0], vector[0,0], 0]
        ])
        return omega_cross
    
    def euler_to_dcm(self, state_vector):
        """
        Constructs direction cosine matrix from Euler angles.
        
        Args:
            state_vector: State containing attitude angles at indices 6, 7, 8
            
        Returns:
            3x3 direction cosine matrix (DCM)
        """
        # Extract Euler angles
        phi = state_vector[6, 0]    # Roll
        theta = state_vector[7, 0]  # Pitch
        psi = state_vector[8, 0]    # Yaw
        
        # Rotation matrices for each axis
        C_roll = np.array([
            [1, 0, 0],
            [0, np.cos(phi), -np.sin(phi)],
            [0, np.sin(phi), np.cos(phi)]
        ])
        
        C_pitch = np.array([
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)]
        ])
        
        C_yaw = np.array([
            [np.cos(psi), -np.sin(psi), 0],
            [np.sin(psi), np.cos(psi), 0],
            [0, 0, 1]
        ])
        
        # Combined DCM: C_n^b = C_yaw * C_pitch * C_roll
        dcm = C_yaw @ C_pitch @ C_roll
        return dcm
    
    def propagate_attitude(self, state_vector, time_interval):
        """
        Propagates attitude using gyroscope measurements and compensating for
        Earth rotation and transport rate effects.
        
        Args:
            state_vector: Current navigation state
            time_interval: Time step for integration (seconds)
            
        Returns:
            Updated direction cosine matrix
        """
        # Build skew-symmetric matrices
        omega_ibb_skew = self.construct_skew_symmetric(self.angular_velocity)
        omega_ien_skew = self.construct_skew_symmetric(self.omega_earth)
        omega_enn_skew = self.construct_skew_symmetric(self.omega_transport)
        
        # Current DCM
        C_prev = self.euler_to_dcm(state_vector)
        
        # First-order DCM propagation
        identity = np.eye(3)
        C_updated = C_prev @ (identity + omega_ibb_skew * time_interval) - \
                    (omega_ien_skew + omega_enn_skew) @ C_prev * time_interval
        
        return C_updated
    
    def orthonormalize_dcm(self, dcm):
        """
        Applies Gram-Schmidt orthonormalization to restore DCM properties.
        
        Args:
            dcm: 3x3 direction cosine matrix
            
        Returns:
            Orthonormalized 3x3 DCM
        """
        # Normalize first row
        row1_normalized = dcm[0, :] / np.linalg.norm(dcm[0, :])
        
        # Orthogonalize and normalize second row
        row2_temp = dcm[1, :]
        row2_temp = row2_temp - np.dot(row2_temp, row1_normalized) * row1_normalized
        row2_normalized = row2_temp / np.linalg.norm(row2_temp)
        
        # Third row from cross product
        row3_normalized = np.cross(row1_normalized, row2_normalized)
        
        dcm_corrected = np.vstack([row1_normalized, row2_normalized, row3_normalized])
        return dcm_corrected
    
    def apply_bias_correction(self, state_vector, accel_measured, gyro_measured):
        """
        Corrects IMU measurements by removing estimated biases.
        
        Args:
            state_vector: Contains bias estimates at indices 9-14
            accel_measured: Raw accelerometer measurements
            gyro_measured: Raw gyroscope measurements
        """
        # Extract bias estimates
        accel_bias_est = state_vector[9:12, 0].reshape(-1, 1)
        gyro_bias_est = state_vector[12:, 0].reshape(-1, 1)
        
        # Corrected measurements
        self.linear_acceleration = accel_measured - accel_bias_est
        self.angular_velocity = gyro_measured - gyro_bias_est
    
    def compute_earth_rate(self, state_vector):
        """
        Computes Earth rotation rate vector in local navigation frame.
        
        Args:
            state_vector: Current navigation state
        """
        latitude = state_vector[0, 0]
        
        self.omega_earth = np.array([
            [self.OMEGA_IE * np.cos(latitude)],
            [0.0],
            [-self.OMEGA_IE * np.sin(latitude)]
        ])
    
    def compute_transport_rate(self, state_vector):
        """
        Computes transport rate due to motion over Earth's curved surface.
        
        Args:
            state_vector: Current navigation state
        """
        # Extract velocity components
        velocity_north = state_vector[3, 0]
        velocity_east = state_vector[4, 0]
        
        # Extract position
        latitude = state_vector[0, 0]
        height = state_vector[2, 0]
        
        # Compute local radii of curvature
        meridian_radius = self.compute_meridian_radius(latitude)
        prime_vertical_radius = self.compute_prime_vertical_radius(latitude)
        
        self.omega_transport = np.array([
            [velocity_east / (prime_vertical_radius + height)],
            [-velocity_north / (meridian_radius + height)],
            [-velocity_east * np.tan(latitude) / (prime_vertical_radius + height)]
        ])
    
    def compute_prime_vertical_radius(self, latitude):
        """
        Calculates radius of curvature in prime vertical (east-west direction).
        
        Args:
            latitude: Geodetic latitude (radians)
            
        Returns:
            Prime vertical radius (meters)
        """
        sin_lat = np.sin(latitude)
        denominator = np.sqrt(1 - self.eccentricity**2 * sin_lat**2)
        return self.A_EQUATOR / denominator
    
    def compute_meridian_radius(self, latitude):
        """
        Calculates radius of curvature in meridian (north-south direction).
        
        Args:
            latitude: Geodetic latitude (radians)
            
        Returns:
            Meridian radius (meters)
        """
        sin_lat = np.sin(latitude)
        numerator = self.A_EQUATOR * (1 - self.eccentricity**2)
        denominator = (1 - self.eccentricity**2 * sin_lat**2)**1.5
        return numerator / denominator
    
    def transform_acceleration(self, dcm_old, dcm_new):
        """
        Transforms specific force from body frame to navigation frame
        using average DCM for improved accuracy.
        
        Args:
            dcm_old: Previous DCM
            dcm_new: Current DCM
            
        Returns:
            Acceleration in navigation frame
        """
        dcm_average = 0.5 * (dcm_old + dcm_new)
        accel_nav_frame = dcm_average @ self.linear_acceleration
        return accel_nav_frame
    
    def propagate_velocity(self, state_vector, accel_nav_frame, time_interval):
        """
        Updates velocity using specific force, gravity, and Coriolis corrections.
        
        Args:
            state_vector: Current state
            accel_nav_frame: Acceleration in navigation frame
            time_interval: Time step
            
        Returns:
            Updated velocity vector
        """
        latitude = state_vector[0, 0]
        height = state_vector[2, 0]
        velocity_current = state_vector[3:6, 0].reshape(3, 1)
        
        # Coriolis correction term
        omega_ie_skew = self.construct_skew_symmetric(self.omega_earth)
        omega_en_skew = self.construct_skew_symmetric(self.omega_transport)
        coriolis_correction = (omega_en_skew + 2 * omega_ie_skew) @ velocity_current
        
        # Gravity vector
        gravity_magnitude = self.evaluate_gravity(latitude, height)
        gravity_vector = np.array([[0], [0], [gravity_magnitude]])
        
        # Velocity update equation
        velocity_updated = velocity_current + \
                          (accel_nav_frame + gravity_vector - coriolis_correction) * time_interval
        return velocity_updated
    
    def evaluate_gravity(self, latitude, height):
        """
        Evaluates local gravity using ellipsoidal model and altitude correction.
        
        Args:
            latitude: Geodetic latitude (radians)
            height: Height above ellipsoid (meters)
            
        Returns:
            Gravity magnitude (m/s^2)
        """
        sin_lat = np.sin(latitude)
        
        # Somigliana's formula for surface gravity
        numerator = 1 + self.K_GRAVITY * sin_lat**2
        denominator = np.sqrt(1 - self.eccentricity**2 * sin_lat**2)
        gravity_surface = self.G_EQUATOR * (numerator / denominator)
        
        # Free-air correction for altitude
        gravity_local = gravity_surface - 3.08e-6 * height
        return gravity_local
    
    def propagate_position(self, state_vector, velocity_updated, time_interval):
        """
        Updates geodetic position (latitude, longitude, height) using velocity.
        
        Args:
            state_vector: Current state
            velocity_updated: Updated velocity
            time_interval: Time step
            
        Returns:
            Updated position vector [lat, lon, h]
        """
        # Current position and velocity
        latitude = state_vector[0, 0]
        longitude = state_vector[1, 0]
        height = state_vector[2, 0]
        velocity_prev = state_vector[3:6, 0].reshape(3, 1)
        
        # Height update (trapezoidal integration)
        height_updated = height - 0.5 * (velocity_prev[2, 0] + velocity_updated[2, 0]) * time_interval
        
        # Latitude update
        R_meridian = self.compute_meridian_radius(latitude)
        lat_rate_prev = velocity_prev[0, 0] / (R_meridian + height)
        lat_rate_new = velocity_updated[0, 0] / (R_meridian + height_updated)
        latitude_updated = latitude + 0.5 * (lat_rate_prev + lat_rate_new) * time_interval
        
        # Longitude update
        R_prime_prev = self.compute_prime_vertical_radius(latitude)
        R_prime_new = self.compute_prime_vertical_radius(latitude_updated)
        
        lon_rate_prev = velocity_prev[1, 0] / ((R_prime_prev + height) * np.cos(latitude))
        lon_rate_new = velocity_updated[1, 0] / ((R_prime_new + height_updated) * np.cos(latitude_updated))
        longitude_updated = longitude + 0.5 * (lon_rate_prev + lon_rate_new) * time_interval
        
        position_updated = np.array([[latitude_updated], [longitude_updated], [height_updated]])
        return position_updated
    
    def execute_update_cycle(self, state_vector, accel_measured, gyro_measured, time_interval):
        """
        Executes complete INS mechanization cycle.
        
        Args:
            state_vector: Current state [lat, lon, h, vN, vE, vD, roll, pitch, yaw, biases]
            accel_measured: Raw accelerometer data (3x1)
            gyro_measured: Raw gyroscope data (3x1)
            time_interval: Time step (seconds)
        
        Returns:
            dcm_updated: Updated direction cosine matrix
            velocity_updated: Updated velocity vector
            position_updated: Updated position vector
        """
        # Bias compensation
        self.apply_bias_correction(state_vector, accel_measured, gyro_measured)
        
        # Compute rotation rate terms
        self.compute_earth_rate(state_vector)
        self.compute_transport_rate(state_vector)
        
        # Attitude propagation
        dcm_previous = self.euler_to_dcm(state_vector)
        dcm_updated = self.propagate_attitude(state_vector, time_interval)
        dcm_updated = self.orthonormalize_dcm(dcm_updated)
        
        # Transform acceleration to navigation frame
        accel_nav_frame = self.transform_acceleration(dcm_previous, dcm_updated)
        
        # Velocity propagation
        velocity_updated = self.propagate_velocity(state_vector, accel_nav_frame, time_interval)
        
        # Position propagation
        position_updated = self.propagate_position(state_vector, velocity_updated, time_interval)
        
        return dcm_updated, velocity_updated, position_updated