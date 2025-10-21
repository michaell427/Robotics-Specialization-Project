# tiagobot_controller.py
"""
Main controller for Tiago using a Behavior Tree.
Implements complete 3-jar pick-and-place mission with:
- Environment mapping and navigation
- Object detection and localization  
- Arm manipulation using only joint 4
- Dynamic distance adjustment for different jar positions
- Table positioning and alignment
"""

from controller import Supervisor
import sys
import numpy as np
import os
from pathlib import Path

script_dir = Path(__file__).resolve().parent
parent_dir = str(script_dir.parent)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from utils import Map, Utils 
from planning import PlanPath
from navigation import NavigateToWaypoints
from mapping import MapEnvironment
from object_handling import FindObject, PickJar, PlaceJar, MarkJarPicked


# BT status constants
RUNNING = 0
SUCCESS = 1
FAILURE = 2

# Mission navigation goals
COUNTER_APPROACH_GOAL = (.59, -0.02) # World coords for the counter approach
TABLE_PLACEMENT_GOAL = (.6, -.6)  # World coords for the table placement

class SequenceNode:
    """Sequence node: executes children in order."""
    def __init__(self, name, children):
        self.name = name
        self.children = children
        self.current = 0
        
    def tick(self):
        while self.current < len(self.children):
            status = self.children[self.current].tick()
            if status == RUNNING:
                return RUNNING
            elif status == FAILURE:
                self.current = 0 # Reset for the next attempt in parent selector
                return FAILURE
            self.current += 1
        
        self.current = 0 # Reset for next cycle
        return SUCCESS


class SelectorNode:
    """Selector node: tries each child in order until one succeeds."""
    def __init__(self, name, children):
        self.name = name
        self.children = children
        self.current = 0

    def tick(self):
        while self.current < len(self.children):
            status = self.children[self.current].tick()
            if status == RUNNING:
                return RUNNING
            elif status == SUCCESS:
                self.current = 0 # Reset for the next tick
                return SUCCESS
            self.current += 1
        
        self.current = 0 # Reset for next tick
        return FAILURE
        

class MissionGoalSetter:
    """
    Sets the current navigation goal based on the overall mission phase.
    Handles the three main mission goals: Approach Counter, Approach Jar, Go to Table.
    """
    def __init__(self, name, blackboard):
        self.name = name
        self.blackboard = blackboard
        # Initialize mission state
        self.blackboard["mission_state"] = "APPROACH_COUNTER" # Start state
        self.blackboard["waypoints"] = None # Initialize waypoints

    def tick(self):
        current_state = self.blackboard["mission_state"]
        
        if current_state == "APPROACH_COUNTER":
            # First goal: Approach the counter area
            goal_w = COUNTER_APPROACH_GOAL
            next_state = "FIND_JAR"

        elif current_state == "APPROACH_JAR":
            # Second goal: Approach specific jar (set by FindObject)
            if "object_3D_world" not in self.blackboard:
                 # Should not happen if FindObject ran successfully
                 print(f"[{self.name}] ERROR: No Jar location found for final approach.")
                 return FAILURE
            # Goal is already set by FindObject, just proceed
            goal_w = self.blackboard["current_navigation_goal"]
            next_state = "PICK_JAR"
            
        elif current_state == "GO_TO_TABLE":
            # Third goal: Navigate to table placement area
            goal_w = TABLE_PLACEMENT_GOAL
            next_state = "PLACE_JAR"

        else:
            return SUCCESS # Wait for the parent Sequence/Selector to progress

        # Update goal and reset navigation
        self.blackboard["current_navigation_goal"] = goal_w
        
        # Reset navigation nodes to force new path planning
        planner_instance.reset()
        navigator_instance.reset()
        
        return SUCCESS
        
class MissionStateAdvance:
    """Advances the mission_state variable after a major sequence completes."""
    def __init__(self, name, blackboard, current_state, next_state):
        self.name = name
        self.blackboard = blackboard
        self.current_state = current_state
        self.next_state = next_state
        
    def tick(self):
        # Only advance if current state matches expected state
        if self.blackboard["mission_state"] == self.current_state:
            self.blackboard["mission_state"] = self.next_state
            return SUCCESS
        return FAILURE
        
class SimpleWorldPosCalculator:
    """
    Calculates world positions from camera-relative coordinates.
    Uses robot GPS and compass for accurate transformation.
    """
    def __init__(self, name, robot, blackboard):
        self.name = name
        self.blackboard = blackboard
        self.robot = robot
        self.gps = self.robot.getDevice("gps")
        self.compass = self.robot.getDevice("compass")
        
    def get_object_world_position(self, robot_pos, robot_orientation, camera_rel_pos):
        """Transform camera-relative position to world coordinates using robot orientation"""
        x_cam, y_cam, z_cam = camera_rel_pos
        
        # Transform considering robot rotation
        x_world = robot_pos[0] + x_cam * np.cos(robot_orientation) - y_cam * np.sin(robot_orientation)
        y_world = robot_pos[1] + x_cam * np.sin(robot_orientation) + y_cam * np.cos(robot_orientation)
        
        return (x_world, y_world, robot_pos[2] + z_cam)

    def tick(self):
        if not self.gps or not self.compass:
            print(f"[{self.name}] ERROR: GPS or Compass device not found.")
            return FAILURE

        # Check if FindObject stored the relative position
        if "jar_relative_pos" not in self.blackboard:
            print(f"[{self.name}] WARNING: Jar relative position not found. Using FindObject's calculation.")
            # If FindObject already calculated the position, we're good
            if "object_3D_world" in self.blackboard:
                return SUCCESS
            return FAILURE
        
        # Get current robot pose
        robot_world_pos_3d = np.array(self.gps.getValues())
        compass_values = self.compass.getValues()
        robot_orientation = np.arctan2(compass_values[0], compass_values[1])
        
        # Get jar's relative position from camera
        jar_relative_pos_3d = np.array(self.blackboard["jar_relative_pos"])
        
        # Calculate absolute world position
        xw, yw, zw = self.get_object_world_position(robot_world_pos_3d, robot_orientation, jar_relative_pos_3d)
        
        calculated_world_pos = (xw, yw, zw)
        
        # Update blackboard with improved calculation
        self.blackboard["object_3D_world"] = calculated_world_pos

        print(f"[{self.name}] Calculated Jar World Position: ({xw:.2f}, {yw:.2f})")
        return SUCCESS
        
class CheckAlignment:
    """
    Checks if the robot is properly aligned with the object before picking.
    Uses the camera to verify the object is centered in view.
    """
    def __init__(self, name, robot, blackboard, max_offset=0.005):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        self.max_offset = max_offset
        self.camera = robot.getDevice("Astra rgb")
        self.camera.enable(int(robot.getBasicTimeStep()))
        self.camera.recognitionEnable(int(robot.getBasicTimeStep()))
        
    def tick(self):
        objects = self.camera.getRecognitionObjects()
        if not objects:
            print(f"[{self.name}] No objects visible for alignment check.")
            return FAILURE
            
        # Find the target object
        target_name = None
        if "object_3D_world" in self.blackboard:
            for obj in objects:
                if obj.getModel() in ["honey jar", "jam jar"]:
                    target_name = obj.getModel()
                    jar_object = obj
                    break
        
        if not jar_object:
            return FAILURE
            
        # Check if object is centered in camera view
        position_on_image = jar_object.getPositionOnImage()
        image_width = self.camera.getWidth()
        
        # Calculate how far from center the object is
        center_x = image_width / 2
        object_x = position_on_image[0]
        offset = abs(object_x - center_x) / center_x  # Normalized offset
        
        if offset < self.max_offset:
            return SUCCESS
        else:
            return FAILURE
            
class SimpleRealign:
    """
    Performs simple lateral adjustment to center object in camera view.
    Makes one correction based on camera offset.
    """
    def __init__(self, name, robot, blackboard):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        self.camera = robot.getDevice("Astra rgb")
        self.camera.enable(int(robot.getBasicTimeStep()))
        self.camera.recognitionEnable(int(robot.getBasicTimeStep()))
        
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        
        self.adjust_done = False
        
    def tick(self):
        if self.adjust_done:
            self.adjust_done = False
            return SUCCESS
            
        objects = self.camera.getRecognitionObjects()
        if not objects:
            print(f"[{self.name}] No objects visible for realignment.")
            return FAILURE
            
        # Find the target jar
        jar_object = None
        for obj in objects:
            if obj.getModel() in ["honey jar", "jam jar"]:
                jar_object = obj
                break
                
        if not jar_object:
            return FAILURE
            
        # Calculate offset from center
        position_on_image = jar_object.getPositionOnImage()
        image_width = self.camera.getWidth()
        
        center_x = image_width / 2
        object_x = position_on_image[0]
        offset = (object_x - center_x) / center_x
        
        # Make a single lateral adjustment
        if offset > 0:  # Object is to the left, move left
            self.left_motor.setVelocity(.2)
            self.right_motor.setVelocity(-.1)
        else:  # Object is to the right, move right
            self.left_motor.setVelocity(-.1)
            self.right_motor.setVelocity(.2)
            
        # Move for short duration
        for _ in range(3):
            self.robot.step(int(self.robot.getBasicTimeStep()))
            
        # Stop
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)
        
        self.adjust_done = True
        return SUCCESS

class MoveForwardToCounter:
    """
    Moves robot forward to optimal picking distance from object.
    Uses lidar for safety to avoid collisions with counter.
    """
    def __init__(self, name, robot, blackboard, target_distance=0.3, min_distance=0.2):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        self.target_distance = target_distance  # Ideal distance from object
        self.min_distance = min_distance        # Minimum safe distance
        
        # GPS
        self.gps = robot.getDevice("gps")
        self.gps.enable(int(robot.getBasicTimeStep()))
        
        # Motors
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        
        # Use lidar to detect counter to avoid crashing
        self.lidar = robot.getDevice("Hokuyo URG-04LX-UG01")
        self.lidar.enable(int(robot.getBasicTimeStep()))
        
        # Flag to track if movement is completed
        self.moved = False
        
    def get_distance_to_object(self):
        """Calculate current distance to the target object"""
        if "object_3D_world" not in self.blackboard:
            return float('inf')
        robot_pos = np.array(self.gps.getValues())[:2]  # x,y only
        object_pos = np.array(self.blackboard["object_3D_world"])[:2]
        return np.linalg.norm(robot_pos - object_pos)
    
    def get_front_distance(self):
        """Get distance to obstacles in front using lidar"""
        ranges = np.array(self.lidar.getRangeImage())
        frontal_ranges = ranges[len(ranges)//3:2*len(ranges)//3]
        return np.min(frontal_ranges) if len(frontal_ranges) > 0 else float('inf')
    
    def tick(self):
        if self.moved:
            return SUCCESS
            
        # Get current distances for decision making
        current_dist = self.get_distance_to_object()
        front_dist = self.get_front_distance()

        # Check if we're already at optimal distance
        if current_dist <= self.target_distance:
            self.moved = True
            return SUCCESS
            
        # Check if we're too close to obstacles
        if front_dist < self.min_distance:
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            self.moved = True
            return SUCCESS
            
        # Move forward slowly
        speed = 1.0
        self.left_motor.setVelocity(speed)
        self.right_motor.setVelocity(speed)
        
        # Move forward for a short time, then recheck
        for _ in range(10):
            self.robot.step(int(self.robot.getBasicTimeStep()))
            
        # Stop for next evaluation
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)
        
        return RUNNING
            

class BackupFromCounter:
    """
    Backs robot up from counter before navigating to table.
    Ensures clearance for turning and path planning.
    """
    def __init__(self, name, robot, backup_distance=0.4):
        self.name = name
        self.robot = robot
        self.backup_distance = backup_distance
        
        # GPS
        self.gps = robot.getDevice("gps")
        self.gps.enable(int(robot.getBasicTimeStep()))
        
        # Motor
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        
        # State tracking
        self.start_pos = None
        self.backing_up = False
        
    def tick(self):
        # Initialize backup operation on first tick
        if not self.backing_up:
            self.start_pos = np.array(self.gps.getValues())[:2] # Record start position
            self.backing_up = True
           
        # Calculate how far we've backed up from start position 
        current_pos = np.array(self.gps.getValues())[:2]
        distance_backed = np.linalg.norm(current_pos - self.start_pos)
        
        # Check if we've backed up enough distance
        if distance_backed >= self.backup_distance:
            # Stop motors and reset state
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            self.backing_up = False
            return SUCCESS
        else:
            # Move backward slowly (negative velocity)
            # Different wheel speeds to help with turning while backing up
            speed = -1.0  # Negative for backward
            self.left_motor.setVelocity(0.25 * speed)
            self.right_motor.setVelocity(2 * speed)
            return RUNNING # Continue backing up in next tick

class BackupFromTable:
    """
    Backs robot up from table after placing jar.
    Creates clearance for next navigation task.
    """
    def __init__(self, name, robot, backup_distance=0.1):
        self.name = name
        self.robot = robot
        self.backup_distance = backup_distance
        
        # GPS
        self.gps = robot.getDevice("gps")
        self.gps.enable(int(robot.getBasicTimeStep()))
        
        # Motor
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        
        # State tracking
        self.start_pos = None
        self.backing_up = False
        
    def tick(self):
        # Initialize backup operation on first tick
        if not self.backing_up:
            self.start_pos = np.array(self.gps.getValues())[:2] # Record starting position (x,y)
            self.backing_up = True
            
        # Calculate current backup distance from start position
        current_pos = np.array(self.gps.getValues())[:2]
        distance_backed = np.linalg.norm(current_pos - self.start_pos)
        
        # Check if we've backed up the required distance
        if distance_backed >= self.backup_distance:
            # Stop motors and reset state
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            self.backing_up = False
            return SUCCESS
        else:
            # Move backward slowly
            speed = -0.6  # Slower for table backup
            self.left_motor.setVelocity(speed)
            self.right_motor.setVelocity(speed)
            return RUNNING # Continue backing up in next tick

class CenterTableInView:
    """
    Centers the table horizontally in the camera view by rotating the robot.
    Uses camera recognition to detect table position and adjusts robot orientation accordingly.
    """
    def __init__(self, name, robot, blackboard, max_offset=0.05):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        self.max_offset = max_offset
        
        # Camera
        self.camera = robot.getDevice("Astra rgb")
        self.camera.enable(int(robot.getBasicTimeStep()))
        self.camera.recognitionEnable(int(robot.getBasicTimeStep()))
        
        # Motor
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        
        # Rotation state tracking
        self.rotation_steps = 0
        self.max_rotation_steps = 100 

    def reset(self):
        """Reset the centered state so the node will actually check again"""
        self.centered = False
        
    def get_table_center_offset(self):
        """Calculate how far the table is from the center of the camera view"""
        objects = self.camera.getRecognitionObjects()
        
        # Look for table objects in the recognized objects
        table_object = None
        for obj in objects:
            if obj.getModel().lower() in ["table", "wooden table", "kitchen table", "placement table"]:
                table_object = obj
                break
                
        if not table_object:
            # No table found
            if self.rotation_steps == 0:
                self.left_motor.setVelocity(3)
                self.right_motor.setVelocity(-3)
            
            self.rotation_steps += 1

            # Check if we've rotated too much without finding table
            if self.rotation_steps >= self.max_rotation_steps:
                self.left_motor.setVelocity(0)
                self.right_motor.setVelocity(0)
                self.rotation_steps = 0
                return None
                
            return None  # Continue rotating in the next tick
            
        # Table found! Stop rotating and calculate offset
        if self.rotation_steps > 0:
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            self.rotation_steps = 0
        
        # Calculate how far table is from center of camera view
        position_on_image = table_object.getPositionOnImage()
        image_width = self.camera.getWidth()
        center_x = image_width / 2
        offset = (position_on_image[0] - center_x) / center_x
        
        return offset
    
    def tick(self):
        offset = self.get_table_center_offset()
        
        # If we're still rotating to find table
        if offset is None and self.rotation_steps > 0:
            return RUNNING  # Continue rotating
            
        # If we're still rotating to find table
        if offset is None:
            return FAILURE
         
        # Check if table is centered within acceptable offset
        if abs(offset) < self.max_offset:
            # Determine over-rotation direction
            over_rotate_direction = 1 if offset >= 0 else -1
            
            # Set motor speeds
            self.left_motor.setVelocity(3 * over_rotate_direction)
            self.right_motor.setVelocity(-3 * over_rotate_direction)
            
            # Apply over-rotation
            for _ in range(25):
                self.robot.step(int(self.robot.getBasicTimeStep()))
                
            # Stop
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            return SUCCESS
            
        # Normal centering logic
        if offset > 0:
            # Table is to the right, rotate clockwise
            self.left_motor.setVelocity(2)
            self.right_motor.setVelocity(-2.5)
        else:
            # Table is to the left, rotate counter-clockwise
            self.left_motor.setVelocity(-2.5)
            self.right_motor.setVelocity(2)
            
        # Execute rotation for 20 ticks
        for _ in range(20):
            self.robot.step(int(self.robot.getBasicTimeStep()))

        # Stop motors for next evaluation 
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)
        
        return RUNNING
        

class SimpleScan:
    """
    Simple scanning: turns left and right a few times to look for jars
    """
    def __init__(self, name, robot, blackboard):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        
        # Camera
        self.camera = robot.getDevice("Astra rgb")
        self.camera.enable(int(robot.getBasicTimeStep()))
        self.camera.recognitionEnable(int(robot.getBasicTimeStep()))
        
        # Motor
        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        
        # State tracking
        self.scan_stage = 0
        self.step_count = 0
        self.max_steps = 400
        
    def check_jars_visible(self):
        """Check if any target jars are currently visible in camera view"""
        objects = self.camera.getRecognitionObjects()
        if not objects:
            return False
        # Look for honey jars or jam jars in recognized objects
        return any(obj.getModel() in ["honey jar", "jam jar"] for obj in objects)
    
    def tick(self):
        # Always check if jars became visible
        if self.check_jars_visible():
            self.left_motor.setVelocity(0)
            self.right_motor.setVelocity(0)
            return SUCCESS
            
        # Scan to the right
        if self.scan_stage == 0:
            # Rotate clockwise
            self.left_motor.setVelocity(2)
            self.right_motor.setVelocity(-2)
            self.step_count += 1
            
            # Check if we've scanned right for long enough
            if self.step_count >= self.max_steps:
                self.scan_stage = 1
                self.step_count = 0
                
            return RUNNING
            
        # Scan to the left
        elif self.scan_stage == 1:
            # Rotate counter clockwise
            self.left_motor.setVelocity(-2)
            self.right_motor.setVelocity(2)
            self.step_count += 1
            
            # Scan left twice as long to cover right offset
            if self.step_count >= self.max_steps * 2:  # Scan left twice as long
                self.scan_stage = 2
                self.step_count = 0
                self.left_motor.setVelocity(0)
                self.right_motor.setVelocity(0)
                return FAILURE
                
            # Continue scanning
            return RUNNING
            
        # No jars found
        return FAILURE

        
class StabilizationDelay:
    """
    Adds a brief stabilization delay to prevent physics explosions
    """
    def __init__(self, name, delay_steps=50):
        self.name = name
        self.delay_steps = delay_steps  # Number of simulation steps to wait
        self.step_count = 0             # Counter for elapsed steps
        self.started = False             # Whether the delay has started
        
    def tick(self):
        # Initialize delay on first tick
        if not self.started:
            self.started = True
            return RUNNING
            
        # Increment step counter each tick
        self.step_count += 1
        
        # Check if delay period has completed
        if self.step_count >= self.delay_steps:
            # Reset state for potential reuse
            self.started = False
            self.step_count = 0
            return SUCCESS  # Delay completed successfully
            
        return RUNNING  # Still waiting for delay to complete
        
        
class DynamicDistanceApproach:
    """
    Dynamically calculates target distance based on jar's actual position and performs
    iterative alignment and movement to achieve optimal picking position.
    Uses adaptive strategy based on jar location on the counter.
    """
    def __init__(self, name, robot, blackboard, max_cycles=100):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        self.max_cycles = max_cycles  # Maximum alignment/movement cycles before timeout
        
        # Jar tracking for detecting when we switch to a new target
        self.last_jar_x = None
        self.last_jar_y = None
        
        # GPS
        self.gps = robot.getDevice("gps")
        self.gps.enable(int(robot.getBasicTimeStep()))
        
        # State machine variables
        self.cycle_count = 0           # Counter for alignment attempts
        self.state = 'ALIGN'           # Current state: 'ALIGN' or 'MOVE'
        self.target_distance = None    # Dynamically calculated optimal distance
        
        # Sub-behaviors for alignment
        self.check_alignment = CheckAlignment("CheckAlignment", robot, blackboard)
        self.realign = SimpleRealign("Realign", robot, blackboard)
    
    
    def reset(self):
        """Reset for new jar"""
        self.cycle_count = 0
        self.state = 'ALIGN'
        self.target_distance = None  # Reset so it recalculates for new jar
        print(f"[{self.name}] Reset for new jar")
        
        
    def calculate_target_distance(self):
        """Calculate target distance based on jar's X position"""
        if "object_3D_world" not in self.blackboard:
            return 0.7  # Default fallback
            
        jar_x = self.blackboard["object_3D_world"][0]  # Jar's X position
        jar_y = self.blackboard["object_3D_world"][1]  # Jar's Y position
        
        # Adaptive distance calculation based on jar position:
        # Jars closer to counter edge need robot further back (more clearance)
        # Jars further back on counter need robot closer (easier reach)
        if jar_x < 1.5:  # Jar very close to counter edge
            distance = 0.80  # Stay further back for safety

        elif jar_y < 1.6:  # Jar medium distance from edge
            distance = 0.78  # Medium distance

        else:  # Jar far back on counter
            distance = 0.76  # Can approach closer

        return distance
    
    def get_distance_to_object(self):
        """Calculate current Euclidean distance to the target jar"""
        if "object_3D_world" not in self.blackboard:
            return float('inf')
        robot_pos = np.array(self.gps.getValues())[:2]  # Robot (x,y)
        object_pos = np.array(self.blackboard["object_3D_world"])[:2]  # Jar (x,y)
        return np.linalg.norm(robot_pos - object_pos)
    
    def move_forward_slightly(self):
        """Move robot forward a small incremental distance"""
        left_motor = self.robot.getDevice("wheel_left_joint")
        right_motor = self.robot.getDevice("wheel_right_joint")
        left_motor.setPosition(float("inf"))
        right_motor.setPosition(float("inf"))
        
        # Slow, precise forward movement
        left_motor.setVelocity(0.4)
        right_motor.setVelocity(0.4)
        
        # Execute movement for 4 simulation steps
        for _ in range(4):
            self.robot.step(int(self.robot.getBasicTimeStep()))
            
        # Stop motors
        left_motor.setVelocity(0)
        right_motor.setVelocity(0)
        
    def tick(self):
        # Detect when we switch to a new jar
        if "object_3D_world" in self.blackboard:
            current_jar_x = self.blackboard["object_3D_world"][0]
            current_jar_y = self.blackboard["object_3D_world"][1]

            jar_changed = False
            if self.last_jar_x is not None:
                x_diff = abs(current_jar_x - self.last_jar_x)
                y_diff = abs(current_jar_y - self.last_jar_y)
                
                # If jar position changed significantly, we're targeting a new jar
                if x_diff > 0.2 or y_diff > 0.2:
                    jar_changed = True
                    print(f"[{self.name}] JAR CHANGED - Resetting!")
            
            if jar_changed:
                self.reset()  # Reset state for new jar
            
            self.last_jar_x = current_jar_x
            self.last_jar_y = current_jar_y
        else:
            print(f"[{self.name}] No object_3D_world in blackboard")
        
        # Calculate target distance on first run
        if self.target_distance is None:
            self.target_distance = self.calculate_target_distance()
            jar_x = self.blackboard["object_3D_world"][0] if "object_3D_world" in self.blackboard else "unknown"

        current_distance = self.get_distance_to_object()
        
        # Check if we're done
        if (current_distance <= self.target_distance and 
            self.check_alignment.tick() == SUCCESS):
            print(f"[{self.name}] Perfectly positioned and aligned!")
            return SUCCESS
            
        # Safety timeout
        if self.cycle_count >= self.max_cycles:
            return SUCCESS
            
        # Alternate between alignment and movement
        if self.state == 'ALIGN':
            # First ensure we're properly aligned with the jar
            align_status = self.check_alignment.tick()
            if align_status == SUCCESS:
                self.state = 'MOVE'  # Move to movement phase
                self.cycle_count += 1
            else:
                self.realign.tick()  # Perform alignment correction
            return RUNNING
            
        elif self.state == 'MOVE':
            # Move forward if we're still too far from target
            if current_distance > self.target_distance:
                self.move_forward_slightly()
            self.state = 'ALIGN'  # Return to alignment phase
            return RUNNING
            
        return RUNNING
        
# reset node
class ResetNode:
    """
    Behavior tree node that resets another node's internal state.
    Useful for preparing nodes for reuse, especially after task completion
    or when switching between different objects/targets.
    """
    def __init__(self, name, node_to_reset):
        self.name = name
        self.node_to_reset = node_to_reset  # The node whose state will be reset
        
    def tick(self):
        """
        Reset the target node and return SUCCESS.
        If the target node has a reset() method, call it.
        Returns SUCCESS regardless to allow behavior tree to continue.
        """
        if hasattr(self.node_to_reset, 'reset'):
            self.node_to_reset.reset()
            print(f"[{self.name}] Reset {self.node_to_reset.name}")
        return SUCCESS  # Always succeed to allow behavior tree progression
        
# Initialize robot and Blackboard
blackboard = {}  # Shared memory for behavior tree nodes to communicate
robot = Supervisor()  # Webots supervisor controller for robot simulation
timestep = int(robot.getBasicTimeStep())

# Set arm to safe transit position
# Joint positions: [base, shoulder, elbow, wrist, gripper_rotate, gripper_pitch, gripper_roll]
arm_positions = [0.07, -1.5, 1.5, 2.29, 2, -1.25, 0]  # Radians for each joint
# Corresponding joint names in the robot model
arm_joints = [ "arm_1_joint", "arm_2_joint", "arm_3_joint", "arm_4_joint", 
               "arm_5_joint", "arm_6_joint", "arm_7_joint" ] 
# Initialize all arm joints to safe transit positions
for joint_name, pos in zip(arm_joints, arm_positions): 
    joint = robot.getDevice(joint_name) 
    if joint is not None: 
        joint.setPosition(pos)  # Set target position for each joint
        
        
# Create Behavior Tree Node Instances

# Path Planning and Navigation
planner_instance = PlanPath("PathPlanner", robot, blackboard, map_path="cspace.npy")
navigator_instance = NavigateToWaypoints("WaypointNavigator", robot, blackboard, goal_tolerance=0.15) 

# Object Handling
finder_instance = FindObject("JarFinder", robot, blackboard)
picker_instance = PickJar("JarPicker", robot, blackboard)
placer_instance = PlaceJar("JarPlacer", robot, blackboard)

# Utility nodes
mapper_instance = MapEnvironment("EnvironmentMapper", robot)

# Stabilize
stabilize = StabilizationDelay("Stabilization", delay_steps=100)


# Define Mission Sequences

# Sequence for picking up a jar
PICK_JAR_SEQUENCE = SequenceNode("PICK_JAR_SEQUENCE", [
    # Phase 1: Navigate to counter area
    MissionGoalSetter("SetCounterApproach", blackboard),  # Set goal to counter
    planner_instance,                                     # Plan path to counter
    navigator_instance,                                   # Navigate to counter
    finder_instance,                                      # Find jar at counter
    stabilize,
    
    # Phase 2: Position for picking
    MoveForwardToCounter("MoveToCounter", robot, blackboard, target_distance=1.2), # Approach counter
    stabilize,
    BackupFromCounter("BackupFromCounter", robot, backup_distance=.1), # Create clearance
    stabilize,
    
    # Phase 3: Locate jar (with scanning fallback)
    SelectorNode("FindOrScan", [
        # First attempt: Direct jar detection
        finder_instance,
        # Fallback: Scan environment if no jars visible
        SequenceNode("ScanThenFind", [
            SimpleScan("SimpleScan", robot, blackboard),  # Rotate to find jars
            finder_instance                              # Re-attempt detection after scanning
        ])
    ]),
    stabilize,
    
    # Phase 4: Precise approach and alignment
    DynamicDistanceApproach("DynamicApproach", robot, blackboard, max_cycles=500),  # Optimal positioning
    stabilize,
    
    # Phase 5: Execute pick operation
    picker_instance,  # Perform jar pickup
    stabilize,
    
    # Phase 6: Update mission state
    MarkJarPicked(finder_instance),  # Track picked jars
    stabilize,
    
    MissionStateAdvance("AdvanceToTable", blackboard, "APPROACH_COUNTER", "GO_TO_TABLE"),  # Next phase
    stabilize
])

# Sequence for placing a jar on the table
PLACE_JAR_SEQUENCE = SequenceNode("PLACE_JAR_SEQUENCE", [
    # Phase 1: Create clearance from counter
    BackupFromCounter("BackupFromCounter", robot, backup_distance=0.12),  # Back away from counter
    stabilize,
    
    # Phase 2: Navigate to table area
    MissionGoalSetter("SetTableGoal", blackboard),  # Set goal to table
    stabilize,
    planner_instance,                               # Plan path to table
    stabilize,
    navigator_instance,                             # Navigate to table area
    stabilize,
    
    # Phase 3: Precise table positioning
    ResetNode("ResetTableNodes", [CenterTableInView]),  # Reset table alignment state
    stabilize,
    CenterTableInView("CenterTable", robot, blackboard, max_offset=0.03),  # Center table in view
    stabilize,
    
    # Phase 4: Place Jar
    placer_instance,  # Perform jar placement
    stabilize,
    
    # Phase 5: Create clearance from table
    BackupFromTable("BackupFromTable", robot, backup_distance=0.2),  # Back away from table
    stabilize,
    
    # Phase 6: Update mission state for next jar
    MissionStateAdvance("AdvanceToCounter", blackboard, "GO_TO_TABLE", "APPROACH_COUNTER"),  # Return to counter
    stabilize
])

# Root Behavior Tree: Complete 3-Jar Mission
MISSION_ROOT = SequenceNode("MISSION_ROOT", [
    # Step 1: Environment Mapping
    mapper_instance,  # Create/use environment map
    
    # Step 2: Execute 3 complete pick-and-place cycles
    PICK_JAR_SEQUENCE,   # Pick jar 1
    PLACE_JAR_SEQUENCE,  # Place jar 1
    
    PICK_JAR_SEQUENCE,   # Pick jar 2  
    PLACE_JAR_SEQUENCE,  # Place jar 2
    
    PICK_JAR_SEQUENCE,   # Pick jar 3
    PLACE_JAR_SEQUENCE,  # Place jar 3
])


# Run the Behavior Tree
print("Starting Behavior Tree...")
while robot.step(timestep) != -1:
    status = MISSION_ROOT.tick()

    if status == SUCCESS:
        print("\nBehavior Tree succeeded! All jars moved.")
        break
    elif status == FAILURE:
        print("\nBehavior Tree failed!")
        break