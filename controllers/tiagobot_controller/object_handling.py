"""
BT Nodes for Object Localization and Manipulation.
- FindObject: Uses Webots Recognition node and Supervisor API for 3D localization.
- PickJar/PlaceJar: Implement simplified manipulation using only arm joint 4.
"""
import numpy as np
from controller import Supervisor
import math 

# BT status constants
RUNNING = 0
SUCCESS = 1
FAILURE = 2

# Manipulation Parameters, only moving joint 4
ARM_4_JOINT = "arm_4_joint"  # The joint we'll use for picking
GRIPPER_LEFT = "gripper_left_finger_joint"
GRIPPER_RIGHT = "gripper_right_finger_joint"

# Arm joint 4 positions (instead of lift joint)
ARM_4_TRANSIT = 0.5    # Default position (your starting position)
ARM_4_GRASP = 1.0      # Bent position to pick up jar
ARM_4_TABLE = 1.2     

GRIPPER_OPEN = 0.045
GRIPPER_CLOSE = 0.001


class FindObject:
    """
    BT Node: Uses Webots Recognition node ("Astra rgb") to find a jar, 
    transforms the position to world coordinates, and writes the (x, y) 
    world position to the blackboard as the next navigation goal.
    Cycles through 'honey jar', 'jam jar', 'jam jar'.
    """

    # Model names reported by Webots
    TARGET_OBJECTS = ["honey jar", "jam jar", "jam jar"]
    def __init__(self, name, robot, blackboard):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        self.timestep = int(robot.getBasicTimeStep())
        self.target_index = 0

        self.scanning = False
        self.scan_direction = 1  # 1 for right, -1 for left

        self.left_motor = robot.getDevice("wheel_left_joint")
        self.right_motor = robot.getDevice("wheel_right_joint")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))

        self.gps = self.robot.getDevice("gps")
        self.compass = self.robot.getDevice("compass")
        if self.gps is not None:
            self.gps.enable(self.timestep)
        if self.compass is not None:
            self.compass.enable(self.timestep)
            
        # 1. Setup Camera and Recognition
        self.camera = robot.getDevice("Astra rgb") 
        self.camera.enable(self.timestep)
        self.camera.recognitionEnable(self.timestep)
        
        # Internal state to track which jar to target next (persists across ticks/cycles)
        self.target_index = 0
        
        self.picked_jars = set()

    def mark_jar_picked(self, jar_type):
        """Call this when a jar is successfully picked up"""
        self.picked_jars.add(jar_type)
        print(f"[{self.name}] Marked {jar_type} as picked")
        
    def get_object_world_position(self, robot_pos, robot_orientation, camera_rel_pos):
        """Transform camera-relative position to world coordinates considering robot orientation"""
        x_cam, y_cam, z_cam = camera_rel_pos
        
        # Using your actual camera transform values
        camera_offset_x = 0.027
        camera_offset_y = 0.011
        
        # Apply camera offset first, then transform
        x_cam_adj = x_cam + camera_offset_x
        y_cam_adj = y_cam + camera_offset_y
        
        # Transform considering robot rotation
        x_world = robot_pos[0] + x_cam_adj * np.cos(robot_orientation) - y_cam_adj * np.sin(robot_orientation)
        y_world = robot_pos[1] + x_cam_adj * np.sin(robot_orientation) + y_cam_adj * np.cos(robot_orientation)
        
        return (x_world, y_world, robot_pos[2] + z_cam + 0.034)

    def tick(self):
        # 1. Check if we've picked enough jars
        if len(self.picked_jars) >= 3:
            print(f"[{self.name}] All 3 jars have been picked!")
            return SUCCESS
    
        # 2. Read Recognition Objects
        objects = self.camera.getRecognitionObjects()
        
        # 3. If we see objects, look for ANY available jar
        if objects:
            # Stop scanning if we were scanning
            if self.scanning:
                self.left_motor.setVelocity(0)
                self.right_motor.setVelocity(0)
                self.scanning = False
                self.scan_steps = 0
            
            # Look for ANY jar of our target types
            jar_object = None
            for obj in objects:
                if obj.getModel() in ["honey jar", "jam jar"]:
                    jar_object = obj
                    break
                
            if jar_object is not None:
                # Found a jar! Process it...
                p_cam = jar_object.getPosition()
                jar_type = jar_object.getModel()
                
                # Transform to world coordinates
                if self.gps is None or self.compass is None:
                    print(f"[{self.name}] ERROR: GPS or Compass not available.")
                    return FAILURE
                    
                robot_world_pos = np.array(self.gps.getValues())
                compass_values = self.compass.getValues()
                robot_orientation = np.arctan2(compass_values[0], compass_values[1])
                
                xw, yw, zw = self.get_object_world_position(robot_world_pos, robot_orientation, p_cam)
    
                # Store the position data
                self.blackboard["current_navigation_goal"] = (xw, yw)
                self.blackboard["object_3D_world"] = (xw, yw, zw)
                self.blackboard["jar_relative_pos"] = p_cam
                self.blackboard["current_jar_type"] = jar_type
                
                # Clear waypoints to force new path planning
                if "waypoints" in self.blackboard:
                    del self.blackboard["waypoints"]
                    
                return SUCCESS
            else:
                # Rotate right for 10 ticks
                self.left_motor.setVelocity(1)
                self.right_motor.setVelocity(-1.5)
                for _ in range(20):
                    self.robot.step(int(self.robot.getBasicTimeStep()))
                self.left_motor.setVelocity(0)
                self.right_motor.setVelocity(0)
                return RUNNING
                
        
        # 4. No objects visible - START SCANNING
        if not self.scanning:
            self.scanning = True
            # Start turning slowly to scan
            self.left_motor.setVelocity(1 * self.scan_direction)
            self.right_motor.setVelocity(-1.5 * self.scan_direction)
            
        return RUNNING

class MarkJarPicked:
    def __init__(self, finder_instance):
        self.name = "MarkJarPicked"
        self.finder_instance = finder_instance
        
    def tick(self):
        # Just increment the picked count - we don't care about names
        if hasattr(self.finder_instance, 'picked_jars'):
            # Use a simple counter instead of tracking specific jars
            if not hasattr(self.finder_instance, 'picked_count'):
                self.finder_instance.picked_count = 0
                
            self.finder_instance.picked_count += 1
            print(f"[{self.name}] Marked jar as picked. Total picked: {self.finder_instance.picked_count}/3")
        return SUCCESS
        
class PickJar:
    def __init__(self, name, robot, blackboard):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        # Using only arm joint 4 instead of lift joint
        self.arm_4_joint = robot.getDevice(ARM_4_JOINT)
        self.gripper_l = robot.getDevice(GRIPPER_LEFT)
        self.gripper_r = robot.getDevice(GRIPPER_RIGHT)
        self.step_delay = 0 
        self.state = 'INIT'
        
    def reset(self):
        """Reset state for next jar."""
        self.state = 'INIT'
        self.step_delay = 0
        
    def tick(self):
        if self.state == 'INIT':
            if "object_3D_world" not in self.blackboard:
                print(f"[{self.name}] ERROR: No object location found.")
                return FAILURE
            
            print(f"[{self.name}] Starting pickup")
            
            # Start with gripper open and arm joint 4 at transit position
            self.gripper_l.setPosition(GRIPPER_OPEN)
            self.gripper_r.setPosition(GRIPPER_OPEN)
            # Arm joint 4 should already be at ARM_4_TRANSIT from initialization
            self.state = 'WAIT_OPEN'
            return RUNNING

        elif self.state == 'WAIT_OPEN':
            # Wait for gripper to open fully
            self.step_delay += 1
            if self.step_delay > 50:  
                self.step_delay = 0
                self.state = 'BEND_FOR_GRASP'
            return RUNNING

        elif self.state == 'BEND_FOR_GRASP':
            # Bend arm joint 4 to grasp position
            self.arm_4_joint.setPosition(ARM_4_GRASP)
            self.state = 'WAIT_BEND'
            return RUNNING

        elif self.state == 'WAIT_BEND':
            # Wait for arm joint 4 to bend to grasp position
            self.step_delay += 1
            if self.step_delay > 50:  
                self.step_delay = 0
                self.state = 'GRASP'
            return RUNNING
            
        elif self.state == 'GRASP':
            # Close the gripper to grasp jar
            self.gripper_l.setPosition(GRIPPER_CLOSE)
            self.gripper_r.setPosition(GRIPPER_CLOSE)
            self.state = 'WAIT_GRASP'
            return RUNNING
            
        elif self.state == 'WAIT_GRASP':
            # Wait for gripper to close firmly on jar
            self.step_delay += 1
            if self.step_delay > 50:  
                self.step_delay = 0
                self.state = 'STRAIGHTEN'
            return RUNNING

        elif self.state == 'STRAIGHTEN':
            # Straighten arm joint 4 back to transit position with jar
            self.arm_4_joint.setPosition(ARM_4_TRANSIT)
            self.state = 'WAIT_STRAIGHTEN'
            return RUNNING

        elif self.state == 'WAIT_STRAIGHTEN':
            # Wait for arm joint 4 to straighten completely
            self.step_delay += 1
            if self.step_delay > 50:
                print(f"[{self.name}] Jar picked and secured successfully!")
                self.reset()
                return SUCCESS
            return RUNNING

        return FAILURE


class PlaceJar:
    """
    BT Node: Executes the placement sequence at the table goal.
    """
    def __init__(self, name, robot, blackboard):
        self.name = name
        self.robot = robot
        self.blackboard = blackboard
        # Using only arm joint 4 instead of lift joint
        self.arm_4_joint = robot.getDevice(ARM_4_JOINT)
        self.gripper_l = robot.getDevice(GRIPPER_LEFT)
        self.gripper_r = robot.getDevice(GRIPPER_RIGHT)
        self.step_delay = 0
        self.state = 'INIT'
        
    def reset(self):
        """Reset state for next jar."""
        self.state = 'INIT'
        self.step_delay = 0
        
    def tick(self):
        if self.state == 'INIT':
            # Arm joint 4 should already be at transit position
            print(f"[{self.name}] Starting placing jar")
            self.state = 'WAIT_TABLE_APPROACH'
            return RUNNING
            
        elif self.state == 'WAIT_TABLE_APPROACH':
            # Brief pause to ensure we're positioned at table
            self.step_delay += 1
            if self.step_delay > 50:
                self.step_delay = 0
                self.state = 'BEND_TO_TABLE'
            return RUNNING
            
        elif self.state == 'BEND_TO_TABLE':
            # Bend arm joint 4 to place jar on table
            self.arm_4_joint.setPosition(ARM_4_TABLE)
            self.state = 'WAIT_BEND'
            return RUNNING

        elif self.state == 'WAIT_BEND':
            # Wait for arm joint 4 to bend to table position
            self.step_delay += 1
            if self.step_delay > 50: 
                self.step_delay = 0
                self.state = 'RELEASE'
            return RUNNING

        elif self.state == 'RELEASE':
            # Open the gripper to release the jar
            self.gripper_l.setPosition(GRIPPER_OPEN)
            self.gripper_r.setPosition(GRIPPER_OPEN)
            self.state = 'WAIT_RELEASE'
            return RUNNING

        elif self.state == 'WAIT_RELEASE':
            # Wait for gripper to open fully and jar to be released
            self.step_delay += 1
            if self.step_delay > 50: 
                self.step_delay = 0
                self.state = 'STRAIGHTEN'
            return RUNNING

        elif self.state == 'STRAIGHTEN':
            # Straighten arm joint 4 back to transit position
            self.arm_4_joint.setPosition(ARM_4_TRANSIT)
            self.state = 'WAIT_STRAIGHTEN'
            return RUNNING
            
        elif self.state == 'WAIT_STRAIGHTEN':
            # Wait for arm joint 4 to straighten completely
            self.step_delay += 1
            if self.step_delay > 50:
                print(f"[{self.name}] Jar placed successfully.")
                self.reset()
                return SUCCESS
            return RUNNING
            
        return FAILURE