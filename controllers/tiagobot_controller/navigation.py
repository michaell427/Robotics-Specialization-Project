# navigation.py
"""
NavigateToWaypoints BT node
----------------------------
Navigates Tiago along a list of waypoints stored in the blackboard.
Implements a simple proportional controller for differential drive.
"""
import numpy as np

# BT status constants
RUNNING = 0
SUCCESS = 1
FAILURE = 2

class NavigateToWaypoints:
    """
    Behavior Tree node to navigate Tiago along waypoints.
    """

    def __init__(self, name, robot, blackboard, goal_tolerance=0.35):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        self.goal_tolerance = goal_tolerance  # distance to consider waypoint reached
        self.index = 0  # current waypoint index
        self.done = False  # flag for completion
        
        # Motors
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)
        self.MAX_SPEED = 4

        # GPS & Compass
        self.gps = robot.getDevice("gps")
        self.gps.enable(int(robot.getBasicTimeStep()))
        self.compass = robot.getDevice("compass")
        self.compass.enable(int(robot.getBasicTimeStep()))
        
        # Waypoint transition delay
        self.waypoint_delay = 10
        self.delay_counter = 0
        self.in_delay = False

    def reset(self):
        """Resets the navigation index and completion flag for a new path."""
        self.index = 0
        self.done = False
        print(f"[{self.name}] Navigator reset for next path.")

    def tick(self):
        """
        Tick function for BT.
        Moves robot toward the current waypoint using proportional control.
        """
        if self.done:
            return SUCCESS
            
        # Wait until path is available in blackboard
        if "waypoints" not in self.blackboard:
            return RUNNING

        waypoints = self.blackboard["waypoints"]
        
        # Check if all waypoints reached
        if self.index >= len(waypoints):
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            print("[Navigate] All waypoints reached.")
            self.done = True
            return SUCCESS


        # Handle waypoint transition delay
        if self.in_delay:
            self.delay_counter += 1
            if self.delay_counter >= self.waypoint_delay:
                self.in_delay = False
                self.delay_counter = 0
            return RUNNING
        
        # Get current robot pose
        xw, yw = self.gps.getValues()[0], self.gps.getValues()[1]
        theta = np.arctan2(self.compass.getValues()[0], self.compass.getValues()[1])

        # Get target waypoint coordinates
        target = waypoints[self.index]
        
        # Convert map coordinates to world coordinates
        # Coordinate system parameters (must match mapping.py and Utils.py)
        map_range_x = 7.0    # World X range
        map_range_y = 8.0    # World Y range  
        WORLD_X_MIN = -2.75  # Minimum X world coordinate
        WORLD_Y_MIN = -5.0   # Minimum Y world coordinate
        MAP_SIZE = 300       # Map grid size
        
        # Convert map coordinates to world coordinates
        target_x = (target[0] / (MAP_SIZE - 1)) * map_range_x + WORLD_X_MIN
        # Map Y is inverted in world2map, so invert again for map2world
        target_y = (1 - target[1] / (MAP_SIZE - 1)) * map_range_y + WORLD_Y_MIN

        # Compute navigation errors
        dx = target_x - xw
        dy = target_y - yw
        rho = np.hypot(dx, dy)  # Euclidean distance to target
        alpha = np.arctan2(dy, dx) - theta  # Heading error
        # Normalize angle to [-pi, pi]
        if alpha > np.pi:
            alpha -= 2*np.pi
        if alpha < -np.pi:
            alpha += 2*np.pi

        # Check if current waypoint reached
        if rho < self.goal_tolerance:
            self.index += 1
            return RUNNING

            # Stop motors during delay
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            
            # Start delay
            self.in_delay = True
            self.delay_counter = 0
            return RUNNING
        
        
        # Differential drive control
        p1 = 8         # heading gain
        p2 = 4         # distance gain
        damping = 0.7  # smoothing factor
        
        # Calculate wheel velocities using proportional control
        left_speed = (-alpha * p1 + rho * p2) * damping
        right_speed = (alpha * p1 + rho * p2) * damping
        
        # Apply wheel velocities
        self.left_motor.setVelocity(np.clip(left_speed, -self.MAX_SPEED, self.MAX_SPEED))
        self.right_motor.setVelocity(np.clip(right_speed, -self.MAX_SPEED, self.MAX_SPEED))

        return RUNNING