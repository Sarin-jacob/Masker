from fastapi import FastAPI, UploadFile, File, Form, Body, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np
import io
import base64
from processor import ProjectState
from pydantic import BaseModel
from typing import List, Optional, Tuple

app = FastAPI()

# Mount static for JS/CSS
app.mount("/static", StaticFiles(directory="static"), name="static")

# Update Data Models
class LayerConfig(BaseModel):
    name: str
    color: str # Hex string e.g., "#FF0000"

class LayerUpdate(BaseModel):
    layer_id: int
    visible: Optional[bool] = None
    locked: Optional[bool] = None
    opacity: Optional[float] = None

# Global State (Single user for demo purposes)
state = ProjectState()

class BrushRequest(BaseModel):
    points: List[Tuple[int, int]]
    size: int
    is_eraser: bool

class FloodFillRequest(BaseModel):
    seed: Tuple[int, int]
    threshold: int
    connectivity: int
    min_area: int
    max_area: int
    edge_stop: bool

class MorphRequest(BaseModel):
    operation: str
    kernel_size: int

@app.get("/")
async def root():
    with open("static/index.html", "r") as f:
        return HTMLResponse(content=f.read())

@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    
    # Resize if too huge for web demo (optional, keeping raw for science)
    state.init_project(img)
    
    # Return image metadata
    h, w = img.shape[:2]
    return {"width": w, "height": h, "layers": [l.id for l in state.layers]}

@app.get("/api/image/original")
def get_original_image():
    if state.image is None: return JSONResponse({"error": "No image"}, 404)
    _, encoded = cv2.imencode(".png", state.image)
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/png")

@app.get("/api/image/mask")
def get_mask_overlay():
    # Merge layers into a single RGBA image for visualization
    if not state.image.any(): return JSONResponse({"error": "No image"}, 404)
    h, w = state.image.shape[:2]
    
    # Create blank RGBA
    final_vis = np.zeros((h, w, 4), dtype=np.uint8)
    
    for layer in state.layers:
        if not layer.visible: continue
        
        # Create color mask
        r, g, b = layer.color
        color_layer = np.zeros((h, w, 3), dtype=np.uint8)
        color_layer[:] = (b, g, r) # OpenCV is BGR
        
        # Alpha based on mask data
        alpha = (layer.data > 0).astype(np.uint8) * 150 # 150 opacity
        
        # Merge
        rgba = cv2.merge((color_layer[:,:,0], color_layer[:,:,1], color_layer[:,:,2], alpha))
        
        # Add to composite (Simple addition for demo, proper blending needed for multi-layer overlap)
        final_vis = cv2.addWeighted(final_vis, 1.0, rgba, 1.0, 0)

    _, encoded = cv2.imencode(".png", final_vis)
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/png")

@app.post("/api/tool/brush")
def apply_brush(req: BrushRequest):
    state.apply_brush(req.points, req.size, req.is_eraser)
    return {"status": "ok"}

@app.post("/api/tool/floodfill")
def apply_fill(req: FloodFillRequest):
    state.apply_flood_fill(req.seed, req.threshold, req.connectivity, 
                           req.min_area, req.max_area, req.edge_stop)
    return {"status": "ok"}

@app.post("/api/tool/morph")
def apply_morph(req: MorphRequest):
    state.apply_morphology(req.operation, req.kernel_size)
    return {"status": "ok"}

@app.post("/api/history/undo")
def undo():
    state.undo()
    return {"status": "ok"}

@app.post("/api/history/redo")
def redo():
    state.redo()
    return {"status": "ok"}

@app.get("/api/overlay/{type}")
def get_overlay(type: str, t1: int = 100, t2: int = 200, clip: float = 2.0):
    res = state.generate_overlay(type, {'t1': t1, 't2': t2, 'clip': clip})
    if res is None: return JSONResponse({"error": "No result"}, 404)
    _, encoded = cv2.imencode(".png", res)
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/png")

# --- Export Endpoints ---

@app.get("/api/export/binary")
def export_binary_current():
    layer = state.get_active_layer()
    if not layer: raise HTTPException(404, "No active layer")
    _, encoded = cv2.imencode(".png", layer.data)
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/png")

@app.get("/api/export/indexed")
def export_indexed():
    idx_mask = state.get_indexed_mask()
    if idx_mask is None: raise HTTPException(404, "No data")
    # Save as PNG (will look black/dark because values are 1, 2, 3...)
    # We shouldn't normalize it, preserving actual index values is key for scientific use.
    _, encoded = cv2.imencode(".png", idx_mask)
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/png")

@app.get("/api/export/project")
def export_project():
    zip_io = state.export_project_zip()
    if not zip_io: raise HTTPException(404, "No project")
    return Response(
        zip_io.getvalue(), 
        media_type="application/zip", 
        headers={"Content-Disposition": "attachment; filename=project.zip"}
    )

@app.get("/api/layers")
def get_layers():
    return {
        "active_id": state.active_layer_id,
        "layers": [l.to_dict() for l in state.layers]
    }

@app.post("/api/layers/add")
def add_layer(config: LayerConfig):
    # Convert Hex to RGB
    h = config.color.lstrip('#')
    rgb = tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
    
    state.add_layer(config.name, rgb)
    return {"status": "ok"}

@app.post("/api/layers/select/{layer_id}")
def select_layer(layer_id: int):
    state.active_layer_id = layer_id
    return {"status": "ok"}

@app.post("/api/layers/delete/{layer_id}")
def delete_layer(layer_id: int):
    state.delete_layer(layer_id)
    return {"status": "ok"}

@app.post("/api/layers/update")
def update_layer(update: LayerUpdate):
    layer = state.get_layer(update.layer_id)
    if layer:
        if update.visible is not None: layer.visible = update.visible
        if update.locked is not None: layer.locked = update.locked
        if update.opacity is not None: layer.opacity = update.opacity
    return {"status": "ok"}

@app.post("/api/import/mask")
async def import_mask(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None: raise HTTPException(400, "Invalid image")
    
    state.import_mask_to_active(img)
    return {"status": "ok"}