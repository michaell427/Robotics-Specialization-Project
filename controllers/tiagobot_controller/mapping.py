# mapping.py
"""
MapEnvironment BT node
----------------------
Maps the environment using Tiago's Lidar and saves a C-space (configuration space)
for path planning. Implements a simple waypoint-following behavior to drive the robot
around the environment.
"""
from controller import Supervisor
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
import os

# BT status constants
RUNNING = 0
SUCCESS = 1
FAILURE = 2

class MapEnvironment:
    """
    Behavior Tree node to map the environment and save a C-space.
    """
    def __init__(self, name, robot):
        self.name = name
        self.robot = robot
        self.done = False
        
        self.map_file = "cspace.npy"
        self.map_already_exists = False
        
        # Motors
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)
        self.MAX_SPEED = 6.28

        # Sensors
        self.gps = robot.getDevice("gps")
        self.gps.enable(int(robot.getBasicTimeStep()))
        self.compass = robot.getDevice("compass")
        self.compass.enable(int(robot.getBasicTimeStep()))
        self.lidar = robot.getDevice("Hokuyo URG-04LX-UG01")
        self.lidar.enable(int(robot.getBasicTimeStep()))
        self.lidar.enablePointCloud()
        self.lidar_points = self.lidar.getHorizontalResolution()
        self.lidar_fov = self.lidar.getFov()
        self.lidar_angles = np.linspace(self.lidar_fov/2, -self.lidar_fov/2, self.lidar_points)

        # Display
        self.display = robot.getDevice("display")
        self.display_width = self.display.getWidth()
        self.display_height = self.display.getHeight()
        
        # Map parameters
        self.MAP_SIZE = 300
        self.WORLD_X_MIN = -2.75
        self.WORLD_X_MAX = 4.25
        self.WORLD_Y_MIN = -5
        self.WORLD_Y_MAX = 3
        self.map_grid = np.zeros((self.MAP_SIZE, self.MAP_SIZE))

        # Trajectory
        self.trajectory = []

        # Waypoints for simple mapping movement
        self.WP = [
            (0.57, -0.54),
            (0.57, -2.32),
            (0, -3.14),
            (-1.21, -3.30),
            (-1.6, -2.9),
            (-1.7, -2.6),
            (-1.7, -2),
            (-1.65, -0.45),
            (-1.23, 0.29),
            (0.25, 0.29),
            (0.6, -0.2),
            (0.5, 0.3),
            (0.0, 0.29),
            (-0.5, 0.35),
            (-1.23, 0.29),
            (-1.65, -0.45),
            (-1.7, -1),
            (-1.7, -2.65),
            (-1.21, -3.14),
            (0, -3.14),
            (0.45, -2.5),
            (0.57, -2),
            (0.57, -0.56),
        ]
        self.wp_index = 0

        # Proportional controller
        self.p1 = 8      # Heading gain
        self.p2 = 4      # Distance gain
        self.damping = 0.7  # Smoothing factor

    # Convert world to map coordinates
    def world2map(self, xw, yw):
        px = int((xw - self.WORLD_X_MIN) / (self.WORLD_X_MAX - self.WORLD_X_MIN) * (self.MAP_SIZE-1))
        py = int((1 - (yw - self.WORLD_Y_MIN) / (self.WORLD_Y_MAX - self.WORLD_Y_MIN)) * (self.MAP_SIZE-1))
        px = min(max(px, 0), self.MAP_SIZE-1)
        py = min(max(py, 0), self.MAP_SIZE-1)
        return px, py

    def tick(self):
        # Check if map already exists at the start
        if self.wp_index == 0 and not hasattr(self, 'initialized'):
            self.map_already_exists = self.check_map_exists()
            self.initialized = True
            if self.map_already_exists:
                print(f"[{self.name}] Map '{self.map_file}' already exists - will run loop but not overwrite")
            else:
                print(f"[{self.name}] No existing map found - will create '{self.map_file}'")
                
        if self.done:
            return SUCCESS # Mapping already finished

        # Step robot for mapping
        timestep = int(self.robot.getBasicTimeStep())
        if self.robot.step(timestep) == -1:
            return FAILURE # Simulation ended unexpectedly

        # Current pose
        xw, yw = self.gps.getValues()[0], self.gps.getValues()[1]
        theta = np.arctan2(self.compass.getValues()[0], self.compass.getValues()[1])

        # Move towards next waypoint
        target_x, target_y = self.WP[self.wp_index]
        dx = target_x - xw
        dy = target_y - yw
        rho = np.hypot(dx, dy) # Distance to waypoint
        alpha = np.arctan2(dy, dx) - theta # Heading error
        if alpha > np.pi:
            alpha -= 2*np.pi
        if alpha < -np.pi:
            alpha += 2*np.pi

        # Switch waypoint if close
        if rho < 0.35: # Threshold distance - robot is within 35cm of current waypoint
            self.wp_index += 1  # Move to next waypoint in the sequence
            
            # Check if we've completed all waypoints in the mapping path
            if self.wp_index >= len(self.WP):
                self.done = True  # Mark mapping task as complete
                
                # Only save if map didn't exist before (avoid overwriting)
                if not self.map_already_exists:
                    self.save_cspace()  # Save the generated configuration space map to file
                else:
                    print(f"[{self.name}] Mapping loop complete - using existing map file")
                    
                # Stop robot movement since mapping is complete
                self.left_motor.setVelocity(0)
                self.right_motor.setVelocity(0)
                
                # Set arm to transit position after mapping completion
                arm_positions = [1.61, 1.02, 0, .5, 0, 0, 1.55]
                arm_joints = [ "arm_1_joint", "arm_2_joint", "arm_3_joint", "arm_4_joint", 
                              "arm_5_joint", "arm_6_joint", "arm_7_joint" ] 
                
                # Move all arm joints to transit position
                for joint_name, pos in zip(arm_joints, arm_positions): 
                    joint = self.robot.getDevice(joint_name) 
                    if joint is not None: 
                        joint.setPosition(pos)  # Set target position for each joint
                        
                # Wait for arm to reach target position
                for _ in range(100):
                    self.robot.step(int(self.robot.getBasicTimeStep()))
                    
                return SUCCESS
    
        # Differential drive control
        left_speed = (-alpha*self.p1 + rho*self.p2) * self.damping
        right_speed = (alpha*self.p1 + rho*self.p2) * self.damping
        self.left_motor.setVelocity(np.clip(left_speed, -self.MAX_SPEED, self.MAX_SPEED))
        self.right_motor.setVelocity(np.clip(right_speed, -self.MAX_SPEED, self.MAX_SPEED))
        
        # Lidar mapping
        ranges = np.array(self.lidar.getRangeImage())
        ranges[ranges == np.inf] = 100 # Replace infinite readings
        # Remove shielded points
        angles_valid = self.lidar_angles[80:-80]
        ranges_valid = ranges[80:-80]

        # Transform to world
        w_T_r = np.array([
            [np.cos(theta), -np.sin(theta), xw],
            [np.sin(theta),  np.cos(theta), yw],
            [0, 0, 1]
        ])
        X_i = np.array([
            ranges_valid * np.cos(angles_valid),
            ranges_valid * np.sin(angles_valid),
            np.ones_like(ranges_valid)
        ])
        X_i[0, :] += 0.2 # Lidar offset from robot center
        D = w_T_r @ X_i # Transform to world frame

        # Update occupancy map
        mxs, mys = np.vectorize(self.world2map)(D[0, :], D[1, :])
        np.add.at(self.map_grid, (mxs, mys), 0.01)
        np.clip(self.map_grid, 0, 1, out=self.map_grid)

        # Update display with Lidar points
        v = (self.map_grid[mxs, mys]*255).astype(int)
        colors = (v<<16) + (v<<8) + v
        for i in range(len(mxs)):
            self.display.setColor(int(colors[i]))
            self.display.drawPixel(int(mxs[i]), int(mys[i]))

        # Draw robot trajectory
        rx, ry = self.world2map(xw, yw)
        self.trajectory.append((rx, ry))
        self.display.setColor(0xFF0000)
        for tx, ty in self.trajectory:
            self.display.drawPixel(tx, ty)

        return RUNNING # Mapping still in progress

    def check_map_exists(self):
        """Check if the map file already exists"""
        return os.path.exists(self.map_file)
        
    def save_cspace(self):
        """
        Expands obstacles in the occupancy map by robot radius and
        creates a binary configuration space suitable for path planning.
        """
        robot_radius_m = 0.32
        meters_per_cell = (self.WORLD_X_MAX - self.WORLD_X_MIN) / self.MAP_SIZE
        radius_cells = int(robot_radius_m / meters_per_cell)
        
        # Create circular mask for obstacle growth
        Y, X = np.ogrid[-radius_cells:radius_cells+1, -radius_cells:radius_cells+1]
        mask = X**2 + Y**2 <= radius_cells**2
        kernel = mask.astype(float)
        
        # Convolve map with kernel to grow obstacles
        grown_map = signal.convolve2d(self.map_grid, kernel, mode='same', boundary='fill', fillvalue=0)
        grown_map = np.clip(grown_map, 0, 1)
        
        # Smooth map
        smoothed_map = gaussian_filter(grown_map, sigma=0.5)
        
        # Threshold to create binary C-space
        cspace = smoothed_map >= 0.9
        
        # Save C-space
        np.save("cspace.npy", cspace)
        print("[MapEnvironment] C-space saved as 'cspace.npy'")
        
        # Visualize
        plt.imshow(cspace, cmap='gray')
        plt.title("Configuration Space")
        plt.show()
