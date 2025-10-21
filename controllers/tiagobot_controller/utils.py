# utils.py

import os
import numpy as np

class Utils:
    """
    Utility class for storing map parameters, handling 
    coordinate conversions between World (meters) and Map (cells),
    and providing general helpers for the controller.
    """

    # Map Parameters
    MAP_SIZE = 300
    WORLD_X_MIN = -2.75
    WORLD_X_MAX = 4.25
    WORLD_Y_MIN = -5.0
    WORLD_Y_MAX = 3.0

    @staticmethod
    def world2map(xw, yw):
        """
        Converts world coordinates (xw, yw) in meters to map coordinates (px, py) in cells.
        
        Note: The map's Y-axis is inverted (Y_MAX is at the bottom of the array/display).
        """
        map_range_x = Utils.WORLD_X_MAX - Utils.WORLD_X_MIN
        map_range_y = Utils.WORLD_Y_MAX - Utils.WORLD_Y_MIN
        
        # X conversion: 
        px = int((xw - Utils.WORLD_X_MIN) / map_range_x * (Utils.MAP_SIZE - 1))
        
        # Y conversion (inverted due to map array indexing/display):
        py = int((1 - (yw - Utils.WORLD_Y_MIN) / map_range_y) * (Utils.MAP_SIZE - 1))
        
        # Clamp to ensure coordinates are within map bounds
        px = np.clip(px, 0, Utils.MAP_SIZE - 1)
        py = np.clip(py, 0, Utils.MAP_SIZE - 1)
        
        return px, py

    @staticmethod
    def map2world(px, py):
        """
        Converts map coordinates (px, py) in cells back to world coordinates (xw, yw) in meters.
        """
        map_range_x = Utils.WORLD_X_MAX - Utils.WORLD_X_MIN
        map_range_y = Utils.WORLD_Y_MAX - Utils.WORLD_Y_MIN
        
        # X conversion
        xw = (px / (Utils.MAP_SIZE - 1)) * map_range_x + Utils.WORLD_X_MIN
        
        # Y conversion (inverted)
        yw = (1 - py / (Utils.MAP_SIZE - 1)) * map_range_y + Utils.WORLD_Y_MIN
        
        return xw, yw

    @staticmethod
    def check_file_exists(file_path):
        """
        Checks if a file exists at the given path. Used primarily to check 
        for the existence of the pre-computed C-space map.
        """
        return os.path.exists(file_path)

    @staticmethod
    def normalize_angle(angle):
        """
        Normalizes an angle to the range [-pi, pi].
        """
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle


class Map:
    """
    Manages the Configuration Space (C-space) data, loaded from a numpy file.
    """
    def __init__(self, map_data=None):
        self.data = map_data
        self.rows = Utils.MAP_SIZE
        self.cols = Utils.MAP_SIZE
        
    def is_valid_coordinate(self, pos):
        """
        Checks if a world position (x, y) is within map bounds and is free space.
        """
        if self.data is None:
            # If map data hasn't been loaded, assume valid for debugging or simple checks
            return True
            
        # Convert world position to map indices (px, py)
        px, py = Utils.world2map(pos[0], pos[1])
        
        # Check bounds and check if the cell is free (assuming 0=free, 1=obstacle)
        return (0 <= px < self.cols and 
                0 <= py < self.rows and 
                self.data[py, px] == 0)

    @staticmethod
    def load_cspace(map_path):
        """
        Loads the C-space map from a numpy file.
        """
        try:
            # Load the 2D array representing the map
            cspace_data = np.load(map_path)
            
            if cspace_data.shape != (Utils.MAP_SIZE, Utils.MAP_SIZE):
                 print(f"[Map] WARNING: C-space shape ({cspace_data.shape}) does not match expected size ({Utils.MAP_SIZE}, {Utils.MAP_SIZE}).")
            
            print(f"[Map] C-space map loaded successfully from '{map_path}'. Shape: {cspace_data.shape}")
            return Map(cspace_data)
            
        except Exception as e:
            print(f"[Map] ERROR: Could not load C-space map: {e}")
            return None
        
