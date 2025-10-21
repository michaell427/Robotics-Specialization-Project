# planning.py
"""
PlanPath BT node
----------------
Plans a path from start to goal using A* search on a saved C-space.
Stores the path in the blackboard for use by the navigation node.
The goal is fetched dynamically from the blackboard.
"""
import numpy as np
import heapq
from utils import Utils

# Behavior Tree status constants
RUNNING = 0
SUCCESS = 1
FAILURE = 2

class PlanPath:
    """
    Behavior Tree node to plan a path using A* on the saved C-space.
    """

    def __init__(self, name, robot, blackboard, map_path="cspace.npy"):
        self.name = name
        self.robot = robot  # For accessing current pose sensors
        self.blackboard = blackboard  # Shared memory for behavior tree
        self.map_path = map_path  # Path to C-space map file
        self.done = False  # Planning completion flag
        self.smoothing_enabled = True  # Enable path smoothing
        self.map_loaded = False  # Map loading status
        
        # Sensors
        self.gps = robot.getDevice("gps")
        self.gps.enable(int(robot.getBasicTimeStep()))
        
        # Load C-space from file
        self.cspace = None
        print(f"[PlanPath] Initialized - will load map when needed")

    def get_current_pose(self):
        """Helper to get current robot world coordinates."""
        xw, yw = self.gps.getValues()[0], self.gps.getValues()[1]
        return xw, yw

    def reset(self):
        """Resets the planning status so a new path can be computed."""
        self.done = False
        print(f"[{self.name}] Planner reset for next path.")
        
    # Tick function for BT
    def tick(self):
        if self.done:
            return SUCCESS # Path already computed

        # Load C-space map on first execution
        if not self.map_loaded:
            try:
                self.cspace = np.load(self.map_path)
                self.map_loaded = True
                print(f"[PlanPath] Loaded C-space from '{self.map_path}'")
            except FileNotFoundError:
                print(f"[PlanPath] Waiting for map file '{self.map_path}'...")
                return RUNNING  # Wait for map to be generated
        if self.cspace is None:
            return RUNNING  # Safety check
        
        # Get start position (current robot location)
        xw_start, yw_start = self.get_current_pose()
        self.start = Utils.world2map(xw_start, yw_start)

        # Get goal position from blackboard
        if "current_navigation_goal" not in self.blackboard:
            print("[PlanPath] ERROR: 'current_navigation_goal' not set in blackboard.")
            return FAILURE
        
        xw_goal, yw_goal = self.blackboard["current_navigation_goal"]
        self.goal = Utils.world2map(xw_goal, yw_goal)
        
        print(f"[{self.name}] Planning: Start ({int(self.start[0])}, {int(self.start[1])}) | Goal ({int(self.goal[0])}, {int(self.goal[1])})")

        # Compute path using A* algorithm
        path = self.astar(self.cspace, self.start, self.goal)
        
        if path is None:
            print("[PlanPath] ERROR: No path found")
            return FAILURE
        
        # Store computed path in blackboard for navigation node
        self.blackboard["waypoints"] = path
        print(f"[PlanPath] Path planned with {len(path)} waypoints.")
        self.done = True
        return SUCCESS

    def smooth_path(self, path):
        """
        Apply path smoothing to remove unnecessary intermediate points.
        Creates more efficient paths while maintaining obstacle avoidance.
        """
        if not path or len(path) < 3:
            return path
            
        print(f"[PlanPath] Smoothing path with {len(path)} waypoints...")
        
        smoothed_path = [path[0]]  # Always keep the start point
        
        i = 1
        while i < len(path) - 1:
            current_point = path[i]
            next_point = path[i + 1]
            prev_point = smoothed_path[-1]
            
            # Skip current point if straight line to next point is obstacle-free
            if self.is_path_clear(prev_point, next_point):
                i += 1  # Skip unnecessary waypoint
            else:
                smoothed_path.append(current_point)  # Keep necessary waypoint
                i += 1
        
        smoothed_path.append(path[-1])  # Always keep end point
        
        print(f"[PlanPath] Path smoothed: {len(path)} -> {len(smoothed_path)} waypoints")
        return smoothed_path


    def is_path_clear(self, point1, point2, num_checks=5):
        """
        Check if straight line between two points is clear of obstacles.
        Samples multiple points along the line for collision detection.
        """
        for t in np.linspace(0, 1, num_checks):
            # Linear interpolation between points
            x = int(point1[0] * (1 - t) + point2[0] * t)
            y = int(point1[1] * (1 - t) + point2[1] * t)
            
            # Check for obstacle collision
            if (0 <= x < self.cspace.shape[0] and 
                0 <= y < self.cspace.shape[1] and 
                self.cspace[x, y]):
                return False  # Path blocked by obstacle
        
        return True  # Path is clear
        
        
    def astar(self, grid, start, goal):
        """
        A* search algorithm on 2D binary occupancy grid.
        Returns optimal path from start to goal using 8-connected neighbors.
        """
        # 8-connected movement directions
        neighbors = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
        
        # Euclidean distance to goal
        h = lambda x,y: np.hypot(goal[0]-x, goal[1]-y)
        
        # A* algorithm data structures
        close_set = set()  # Closed nodes (already evaluated)
        came_from = {}     # Path reconstruction
        gscore = {start:0} # Cost from start to each node
        fscore = {start:h(*start)} # Estimated total cost (g + h)
        oheap = []         # Open set (nodes to evaluate)
        heapq.heappush(oheap, (fscore[start], start))

        while oheap:
            _, current = heapq.heappop(oheap) 
            
            # Check if goal reached
            if current == goal:
                # Reconstruct path from goal to start
                data = []
                while current in came_from:
                    data.append(current)
                    current = came_from[current]
                data.append(start)
                raw_path = data[::-1]  # Reverse to get start->goal

                # Apply smoothing if enabled
                if self.smoothing_enabled:
                    return self.smooth_path(raw_path)
                else:
                    return raw_path
                    
            close_set.add(current) 
            
            # Evaluate all neighbors
            for i,j in neighbors:
                neighbor = current[0]+i, current[1]+j
                
                # Check grid bounds
                if 0 <= neighbor[0] < grid.shape[0] and 0 <= neighbor[1] < grid.shape[1]:
                    # Skip obstacles
                    if grid[neighbor[0], neighbor[1]]:
                        continue
                        
                    # Calculate tentative path cost
                    tentative_g = gscore[current] + np.hypot(i,j)
                    
                    # Skip if better path already found
                    if neighbor in close_set and tentative_g >= gscore.get(neighbor,0):
                        continue
                        
                    # Update neighbor if this is a better path
                    if tentative_g < gscore.get(neighbor, float('inf')) or neighbor not in [x[1] for x in oheap]:
                        came_from[neighbor] = current
                        gscore[neighbor] = tentative_g
                        fscore[neighbor] = tentative_g + h(*neighbor)
                        heapq.heappush(oheap, (fscore[neighbor], neighbor))
        
        return None  # No path found