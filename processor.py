import numpy as np
import cv2
from typing import List, Tuple, Optional
import copy

class Layer:
    def __init__(self, name: str, layer_id: int, shape: Tuple[int, int]):
        self.name = name
        self.id = layer_id
        self.visible = True
        self.locked = False
        self.color = (255, 0, 0)  # Default Red
        self.data = np.zeros(shape, dtype=np.uint8)

class ProjectState:
    def __init__(self):
        self.image: Optional[np.ndarray] = None
        self.layers: List[Layer] = []
        self.active_layer_idx: int = 0
        self.history: List[List[Layer]] = [] # Simple snapshot history
        self.history_idx: int = -1
        self.cached_overlays = {}

    def init_project(self, image: np.ndarray):
        self.image = image
        self.layers = [Layer("Background", 0, image.shape[:2])]
        self.active_layer_idx = 0
        self.save_state()

    def get_active_layer(self) -> Layer:
        if 0 <= self.active_layer_idx < len(self.layers):
            return self.layers[self.active_layer_idx]
        return None

    def save_state(self):
        # Deep copy layers for undo history
        # (Optimization: In prod, use diffs or disk-based caching)
        snapshot = [copy.deepcopy(l) for l in self.layers]
        
        # Truncate redo history
        if self.history_idx < len(self.history) - 1:
            self.history = self.history[:self.history_idx + 1]
            
        self.history.append(snapshot)
        self.history_idx += 1
        # Limit history size
        if len(self.history) > 20:
            self.history.pop(0)
            self.history_idx -= 1

    def undo(self):
        if self.history_idx > 0:
            self.history_idx -= 1
            self.layers = [copy.deepcopy(l) for l in self.history[self.history_idx]]

    def redo(self):
        if self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            self.layers = [copy.deepcopy(l) for l in self.history[self.history_idx]]

    # --- Tool Implementations ---

    def apply_brush(self, points: List[Tuple[int, int]], size: int, is_eraser: bool):
        layer = self.get_active_layer()
        if not layer or layer.locked: return
        
        val = 0 if is_eraser else 255
        # Draw on mask
        for i in range(len(points) - 1):
            cv2.line(layer.data, points[i], points[i+1], val, size)
        
        self.save_state()

    def apply_flood_fill(self, seed: Tuple[int, int], threshold: int, connectivity: int, 
                         min_area: int, max_area: int, use_edge_stop: bool):
        layer = self.get_active_layer()
        if not layer or layer.locked: return

        h, w = self.image.shape[:2]
        mask_h, mask_w = h + 2, w + 2
        
        # Create mask for floodFill
        # If edge stop is on, we compute edges and add them to the mask
        ff_mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
        
        if use_edge_stop:
            # Detect edges using Canny
            edges = cv2.Canny(self.image, 100, 200)
            # Dilate slightly to close gaps
            edges = cv2.dilate(edges, None)
            # Place edges into the floodfill mask (shifted by 1 pixel)
            ff_mask[1:-1, 1:-1] = edges

        # Flags: Connectivity | Fixed Range | Fill Mask Only (we don't modify image)
        flags = connectivity | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)

        # We need a temp mask to calculate area before committing
        # But cv2.floodFill modifies in place. We'll use a copy of the mask or image.
        # Ideally, we run floodfill on the image to define the AREA, then write to layer.
        
        # Run flood fill to get the component
        try:
            area, _, _, _ = cv2.floodFill(
                self.image, 
                ff_mask, 
                seed, 
                newVal=None, # Ignored because MASK_ONLY
                loDiff=(threshold, threshold, threshold),
                upDiff=(threshold, threshold, threshold),
                flags=flags
            )
        except Exception as e:
            print(f"Flood fill error: {e}")
            return

        if min_area <= area <= max_area:
            # Extract the filled area from ff_mask and apply to layer
            # ff_mask is 2px larger. Crop it.
            fill_result = ff_mask[1:-1, 1:-1]
            
            # Combine
            layer.data = cv2.bitwise_or(layer.data, fill_result)
            self.save_state()

    def apply_morphology(self, op_type: str, kernel_size: int):
        layer = self.get_active_layer()
        if not layer or layer.locked: return

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        if op_type == 'open':
            layer.data = cv2.morphologyEx(layer.data, cv2.MORPH_OPEN, kernel)
        elif op_type == 'close':
            layer.data = cv2.morphologyEx(layer.data, cv2.MORPH_CLOSE, kernel)
        elif op_type == 'fill_holes':
            # Contour filling approach
            contours, _ = cv2.findContours(layer.data, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(layer.data, contours, -1, 255, -1)
            
        self.save_state()

    # --- Overlays ---
    
    def generate_overlay(self, type: str, params: dict):
        if self.image is None: return None
        
        img = self.image
        res = None
        
        if type == 'canny':
            res = cv2.Canny(img, params['t1'], params['t2'])
        elif type == 'sobel':
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
            res = cv2.magnitude(sobelx, sobely)
            res = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        elif type == 'clahe':
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=params.get('clip', 2.0), tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl,a,b))
            res = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            
        return res