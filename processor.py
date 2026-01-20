import numpy as np
import cv2
import json
import io
import zipfile
from typing import List, Tuple, Optional, Dict
import copy

class Layer:
    def __init__(self, name: str, layer_id: int, shape: Tuple[int, int], color: Tuple[int, int, int]):
        self.name = name
        self.id = layer_id
        self.visible = True
        self.locked = False
        self.opacity = 1.0
        self.color = color  # RGB
        self.data = np.zeros(shape, dtype=np.uint8)

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, 
            "visible": self.visible, "locked": self.locked,
            "color": self.color, "opacity": self.opacity
        }

class ProjectState:
    def __init__(self):
        self.image: Optional[np.ndarray] = None
        self.layers: List[Layer] = []
        self.active_layer_id: int = 1
        self.next_layer_id: int = 1
        self.history: List[List[Layer]] = []
        self.history_idx: int = -1

    def init_project(self, image: np.ndarray):
        self.image = image
        self.layers = []
        self.history = []
        self.history_idx = -1
        self.next_layer_id = 1
        # Add default class
        self.add_layer("Class 1", (255, 0, 0))

    def add_layer(self, name: str, color: Tuple[int, int, int]):
        if self.image is None: return
        shape = self.image.shape[:2]
        new_layer = Layer(name, self.next_layer_id, shape, color)
        self.layers.append(new_layer)
        self.active_layer_id = self.next_layer_id
        self.next_layer_id += 1
        self.save_state()
        return new_layer

    def get_layer(self, layer_id: int) -> Optional[Layer]:
        for l in self.layers:
            if l.id == layer_id: return l
        return None

    def get_active_layer(self) -> Optional[Layer]:
        return self.get_layer(self.active_layer_id)

    def delete_layer(self, layer_id: int):
        self.layers = [l for l in self.layers if l.id != layer_id]
        if self.active_layer_id == layer_id and self.layers:
            self.active_layer_id = self.layers[-1].id
        self.save_state()

    # --- Export Logic ---

    def get_indexed_mask(self) -> np.ndarray:
        if self.image is None: return None
        h, w = self.image.shape[:2]
        # 0 is background
        result = np.zeros((h, w), dtype=np.uint8)
        
        # Iterate layers. Later layers overwrite earlier ones.
        for layer in self.layers:
            if layer.visible:
                # Where layer mask is present, set pixel to layer.id
                result[layer.data > 0] = layer.id
        return result

    def export_project_zip(self) -> io.BytesIO:
        """Packages image, metadata, and separate mask files into a ZIP."""
        if self.image is None: return None
        
        mem_zip = io.BytesIO()
        with zipfile.ZipFile(mem_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            # 1. Save Original Image
            _, img_encoded = cv2.imencode(".png", self.image)
            zf.writestr("image.png", img_encoded.tobytes())
            
            # 2. Save Metadata
            meta = {
                "next_layer_id": self.next_layer_id,
                "layers": [l.to_dict() for l in self.layers]
            }
            zf.writestr("project.json", json.dumps(meta, indent=2))
            
            # 3. Save Layer Masks
            for layer in self.layers:
                _, mask_encoded = cv2.imencode(".png", layer.data)
                zf.writestr(f"masks/{layer.id}.png", mask_encoded.tobytes())

        mem_zip.seek(0)
        return mem_zip

    # --- Import Logic ---
    
    def import_mask_to_active(self, mask_img: np.ndarray):
        layer = self.get_active_layer()
        if not layer: return
        
        # Ensure grayscale and binary
        if len(mask_img.shape) == 3:
            mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
        
        # Resize if mismatch (naive)
        if mask_img.shape != layer.data.shape:
            mask_img = cv2.resize(mask_img, (layer.data.shape[1], layer.data.shape[0]))

        _, binary = cv2.threshold(mask_img, 127, 255, cv2.THRESH_BINARY)
        
        # Merge (OR operation)
        layer.data = cv2.bitwise_or(layer.data, binary)
        self.save_state()

    # (Keep existing save_state, undo, redo, apply_brush, etc. from previous code)
    # Ensure apply_brush calls self.get_active_layer() correctly.
    # ... [Include previous methods here] ...
    
    # Re-paste the save_state/undo/redo logic for context if needed, 
    # ensuring deepcopy copies the specific Layer class attributes correctly.
    def save_state(self):
        snapshot = [copy.deepcopy(l) for l in self.layers]
        if self.history_idx < len(self.history) - 1:
            self.history = self.history[:self.history_idx + 1]
        self.history.append(snapshot)
        self.history_idx += 1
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

    # Re-implement apply_brush to ensure it uses the new architecture
    def apply_brush(self, points: List[Tuple[int, int]], size: int, is_eraser: bool):
        layer = self.get_active_layer()
        if not layer or layer.locked: return
        val = 0 if is_eraser else 255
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