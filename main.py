import cv2
import json
import numpy as np
import os
import shutil
import time
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from ultralytics import YOLO
from shapely.geometry import Polygon, box
import uvicorn

# Импорт моделей БД из отдельного файла
from models import SessionLocal, Camera, ParkingSlot, ParkingMap, EventLog

app = FastAPI(title="Parking Video Analytics")
templates = Jinja2Templates(directory="templates")

MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

current_video_path = None
current_camera_id = None

hysteresis_data = {}
HYSTERESIS_DELAY = 5.0

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def load_slots_from_db(camera_id: int):
    db = SessionLocal()
    try:
        slots = db.query(ParkingSlot).filter(ParkingSlot.camera_id == camera_id).all()
        result = []
        for s in slots:
            points_raw = np.array([[p['x'], p['y']] for p in s.polygon_roi], dtype=np.float32)
            result.append({
                'id': s.id,
                'points_raw': points_raw,
                'polygon': None,
                'points': None,
                'status': s.status,
                'ref_width': s.ref_width,
                'ref_height': s.ref_height
            })
        return result
    finally:
        db.close()

def update_slot_polygons(slot, scale_x, scale_y):
    scaled_points = slot['points_raw'].copy()
    scaled_points[:, 0] *= scale_x
    scaled_points[:, 1] *= scale_y
    scaled_points = scaled_points.astype(np.int32)
    slot['polygon'] = Polygon(scaled_points)
    slot['points'] = scaled_points

def apply_hysteresis(slot_id, raw_status, current_stable_status):
    global hysteresis_data
    now = time.time()
    if raw_status == current_stable_status:
        if slot_id in hysteresis_data:
            del hysteresis_data[slot_id]
        return current_stable_status

    if slot_id not in hysteresis_data:
        hysteresis_data[slot_id] = {'pending_status': raw_status, 'timer_start': now}
        return current_stable_status
    else:
        entry = hysteresis_data[slot_id]
        if entry['pending_status'] == raw_status:
            if now - entry['timer_start'] >= HYSTERESIS_DELAY:
                del hysteresis_data[slot_id]
                return raw_status
            else:
                return current_stable_status
        else:

            del hysteresis_data[slot_id]
            hysteresis_data[slot_id] = {'pending_status': raw_status, 'timer_start': now}
            return current_stable_status

def check_occupancy_raw(slots, detections, iou_threshold=0.3):
    raw_statuses = []
    for slot in slots:
        occupied = False
        max_iou = 0
        if slot['polygon'] is None:
            raw_statuses.append(False)
            continue
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            car_box = box(x1, y1, x2, y2)
            intersection = slot['polygon'].intersection(car_box).area
            union = slot['polygon'].area + car_box.area - intersection
            iou = intersection / union if union > 0 else 0
            if iou > iou_threshold and iou > max_iou:
                max_iou = iou
                occupied = True
        raw_statuses.append(occupied)
    return raw_statuses

def update_db_status(slot_id, new_status, db):
    slot = db.query(ParkingSlot).filter(ParkingSlot.id == slot_id).first()
    if slot and slot.status != new_status:
        slot.status = new_status
        slot.updated_at = datetime.utcnow()
        event = EventLog(slot_id=slot.id, event_type="occupied" if new_status else "vacated")
        db.add(event)
        db.commit()
        print(f"[INFO] Слот {slot_id} изменён на {'занят' if new_status else 'свободен'}")

def process_frame(frame, slots, frame_count, db_session):
    h, w = frame.shape[:2]
    for slot in slots:
        ref_w = slot['ref_width']
        ref_h = slot['ref_height']
        scale_x = w / ref_w if ref_w else 1.0
        scale_y = h / ref_h if ref_h else 1.0
        update_slot_polygons(slot, scale_x, scale_y)

    detections = []
    if frame_count % 3 == 0:
        results = model(frame, imgsz=640, conf=0.4, verbose=False)
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    if cls in [0, 2] or conf > 0.5:
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'conf': conf,
                            'class': cls
                        })
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    raw_statuses = check_occupancy_raw(slots, detections, iou_threshold=0.3)

    for idx, slot in enumerate(slots):
        raw = raw_statuses[idx]
        stable = slot['status']
        new_stable = apply_hysteresis(slot['id'], raw, stable)
        if new_stable != stable:
            slot['status'] = new_stable
            update_db_status(slot['id'], new_stable, db_session)

    for slot in slots:
        if slot['points'] is None:
            continue
        color = (0, 255, 0) if not slot['status'] else (0, 0, 255)
        cv2.polylines(frame, [slot['points']], True, color, 2)
        center = slot['polygon'].centroid
        cx, cy = int(center.x), int(center.y)
        status_text = "FREE" if not slot['status'] else "TAKEN"
        cv2.putText(frame, f"{slot['id']}: {status_text}", (cx-30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    free_count = sum(1 for s in slots if not s['status'])
    occupied_count = len(slots) - free_count
    cv2.putText(frame, f"FREE: {free_count} | TAKEN: {occupied_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return frame

@app.post("/api/cameras")
async def add_camera(name: str = Form(...), rtsp_url: str = Form(None), db: Session = Depends(get_db)):
    cam = Camera(name=name, rtsp_url=rtsp_url)
    db.add(cam)
    db.commit()
    db.refresh(cam)
    return {"id": cam.id, "name": cam.name}

@app.get("/api/cameras")
async def list_cameras(db: Session = Depends(get_db)):
    cameras = db.query(Camera).all()
    return [{"id": c.id, "name": c.name, "rtsp_url": c.rtsp_url, "active": c.active} for c in cameras]

@app.post("/api/slots")
async def add_slot(camera_id: int = Form(...), polygon_roi: str = Form(...),
                   ref_width: int = Form(640), ref_height: int = Form(640), db: Session = Depends(get_db)):
    poly = json.loads(polygon_roi)
    slot = ParkingSlot(camera_id=camera_id, polygon_roi=poly, ref_width=ref_width, ref_height=ref_height)
    db.add(slot)
    db.commit()
    db.refresh(slot)
    return {"id": slot.id, "status": "created"}

@app.get("/api/slots")
async def get_slots(camera_id: int, db: Session = Depends(get_db)):
    slots = db.query(ParkingSlot).filter(ParkingSlot.camera_id == camera_id).all()
    result = []
    for s in slots:
        result.append({
            "id": s.id,
            "camera_id": s.camera_id,
            "polygon_roi": s.polygon_roi,
            "status": "occupied" if s.status else "free",
            "updated_at": s.updated_at.isoformat(),
            "ref_width": s.ref_width,
            "ref_height": s.ref_height
        })
    return result

@app.post("/api/save_marking")
async def save_marking(data: dict, db: Session = Depends(get_db)):
    camera_name = data.get("camera_name")
    polygons_data = data.get("polygons", [])
    if not camera_name or not polygons_data:
        return {"success": False, "message": "Missing data"}
    camera = db.query(Camera).filter(Camera.name == camera_name).first()
    if not camera:
        camera = Camera(name=camera_name, rtsp_url="")
        db.add(camera)
        db.flush()
    db.query(ParkingSlot).filter(ParkingSlot.camera_id == camera.id).delete()
    for poly in polygons_data:
        points = poly.get("points")
        ref_w = poly.get("ref_width", 640)
        ref_h = poly.get("ref_height", 640)
        if points:
            slot = ParkingSlot(camera_id=camera.id, polygon_roi=points, ref_width=ref_w, ref_height=ref_h)
            db.add(slot)
    db.commit()
    return {"success": True, "message": f"Saved {len(polygons_data)} slots"}

@app.post("/api/load_marking")
async def load_marking(data: dict, db: Session = Depends(get_db)):
    camera_name = data.get("camera_name")
    camera = db.query(Camera).filter(Camera.name == camera_name).first()
    if not camera:
        return {"success": False, "error": "Camera not found"}
    slots = db.query(ParkingSlot).filter(ParkingSlot.camera_id == camera.id).all()
    result_slots = []
    for s in slots:
        result_slots.append({
            "id": s.id,
            "points": s.polygon_roi,
            "label": "parking_slot"
        })
    return {"success": True, "slots": result_slots}

@app.post("/api/save_map")
async def save_map(data: dict, db: Session = Depends(get_db)):
    camera_name = data.get("camera_name")
    image_data = data.get("image_data", "")
    polygons = data.get("polygons")
    ref_width = data.get("ref_width", 800)
    ref_height = data.get("ref_height", 600)
    if not camera_name or polygons is None:
        return {"success": False, "message": "Missing data"}
    camera = db.query(Camera).filter(Camera.name == camera_name).first()
    if not camera:
        camera = Camera(name=camera_name, rtsp_url="")
        db.add(camera)
        db.flush()
    db.query(ParkingMap).filter(ParkingMap.camera_id == camera.id).delete()
    park_map = ParkingMap(
        camera_id=camera.id,
        image_data=image_data,
        polygons=polygons,
        ref_width=ref_width,
        ref_height=ref_height
    )
    db.add(park_map)
    db.commit()
    return {"success": True, "map_id": park_map.id}

@app.post("/api/load_map")
async def load_map(data: dict, db: Session = Depends(get_db)):
    camera_name = data.get("camera_name")
    camera = db.query(Camera).filter(Camera.name == camera_name).first()
    if not camera:
        return {"success": False, "error": "Camera not found"}
    park_map = db.query(ParkingMap).filter(ParkingMap.camera_id == camera.id).first()
    if not park_map:
        return {"success": False, "error": "Map not found"}
    return {
        "success": True,
        "image_data": park_map.image_data,
        "polygons": park_map.polygons,
        "ref_width": park_map.ref_width,
        "ref_height": park_map.ref_height
    }

@app.get("/api/map/{camera_id}")
async def get_parking_map_with_statuses(camera_id: int, db: Session = Depends(get_db)):
    park_map = db.query(ParkingMap).filter(ParkingMap.camera_id == camera_id).first()
    if not park_map:
        raise HTTPException(status_code=404, detail="Map not found for this camera")
    slots = db.query(ParkingSlot).filter(ParkingSlot.camera_id == camera_id).all()
    status_dict = {s.id: "occupied" if s.status else "free" for s in slots}
    enriched_polygons = []
    for poly_obj in park_map.polygons:
        slot_id = poly_obj.get("slot_id")
        if slot_id is None:
            continue
        status = status_dict.get(slot_id, "free")
        enriched_polygons.append({
            "slot_id": slot_id,
            "points": poly_obj["points"],
            "status": status
        })
    return {
        "image_data": park_map.image_data,
        "polygons": enriched_polygons,
        "ref_width": park_map.ref_width,
        "ref_height": park_map.ref_height
    }

@app.post("/upload")
async def upload_video(video: UploadFile = File(...), camera_id: int = Form(...), db: Session = Depends(get_db)):
    global current_video_path, current_camera_id
    video_ext = os.path.splitext(video.filename)[1] or ".mp4"
    video_path = os.path.join(UPLOAD_DIR, f"temp_video_{camera_id}{video_ext}")
    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)
    current_video_path = video_path
    current_camera_id = camera_id
    slots_exist = db.query(ParkingSlot).filter(ParkingSlot.camera_id == camera_id).first() is not None
    if not slots_exist:
        return {"status": "warning", "message": "Видео загружено, но для этой камеры нет размеченных слотов"}
    return {"status": "ok", "video_path": video_path, "camera_id": camera_id}

def generate_video_feed():
    global current_video_path, current_camera_id
    if not current_video_path or not os.path.exists(current_video_path):
        while True:
            yield (b'--frame\r\nContent-Type: text/plain\r\n\r\nNo video\r\n')
            time.sleep(1)
    cap = cv2.VideoCapture(current_video_path)
    if not cap.isOpened():
        while True:
            yield (b'--frame\r\nContent-Type: text/plain\r\n\r\nCannot open video\r\n')
            time.sleep(1)

    slots = load_slots_from_db(current_camera_id)
    if not slots:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            _, jpeg = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        cap.release()
        return

    frame_count = 0
    db = SessionLocal()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            frame_count += 1
            processed = process_frame(frame, slots, frame_count, db)
            _, jpeg = cv2.imencode('.jpg', processed)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
    finally:
        cap.release()
        db.close()

@app.get("/video-feed")
async def video_feed():
    return StreamingResponse(generate_video_feed(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/analyze_video")
async def analyze_video(
    camera_id: int = Form(...),
    frames_limit: int = Form(150),
    db: Session = Depends(get_db)
):
    video_path = None
    for f in os.listdir(UPLOAD_DIR):
        if f.startswith(f"temp_video_{camera_id}") and f.endswith(('.mp4','.avi','.mov')):
            video_path = os.path.join(UPLOAD_DIR, f)
            break
    if not video_path:
        raise HTTPException(404, f"Нет видео для камеры {camera_id}")

    slots = load_slots_from_db(camera_id)
    if not slots:
        raise HTTPException(404, f"Нет слотов для камеры {camera_id}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise HTTPException(500, "Не удалось открыть видео")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25

    if total_frames > frames_limit:
        step = max(1, total_frames // frames_limit)
    else:
        step = 1

    frame_indices = list(range(0, total_frames, step))[:frames_limit]
    print(f"[INFO] Анализ {len(frame_indices)} кадров (шаг {step})")

    slot_raw_history = {slot['id']: [] for slot in slots}

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]
        for slot in slots:
            scale_x = w / slot['ref_width'] if slot['ref_width'] else 1.0
            scale_y = h / slot['ref_height'] if slot['ref_height'] else 1.0
            update_slot_polygons(slot, scale_x, scale_y)

        results = model(frame, imgsz=640, conf=0.4, verbose=False)
        detections = []
        for r in results:
            if r.boxes:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    if cls in [0, 2] or conf > 0.5:
                        detections.append({'bbox': [int(x1), int(y1), int(x2), int(y2)]})
        raw_statuses = check_occupancy_raw(slots, detections)
        for i, slot in enumerate(slots):
            slot_raw_history[slot['id']].append(raw_statuses[i])

    cap.release()

    for slot in slots:
        history = slot_raw_history[slot['id']]
        if not history:
            continue
        occupied_count = sum(1 for v in history if v)
        final_status = occupied_count > (len(history) / 2)
        if final_status != slot['status']:
            slot['status'] = final_status
            update_db_status(slot['id'], final_status, db)

    park_map = db.query(ParkingMap).filter(ParkingMap.camera_id == camera_id).first()
    if not park_map:
        raise HTTPException(404, "Схема не найдена")
    slots_status = db.query(ParkingSlot).filter(ParkingSlot.camera_id == camera_id).all()
    status_dict = {s.id: "occupied" if s.status else "free" for s in slots_status}
    enriched = []
    for poly in park_map.polygons:
        sid = poly.get("slot_id")
        if sid is None:
            continue
        enriched.append({
            "slot_id": sid,
            "points": poly["points"],
            "status": status_dict.get(sid, "free")
        })
    return {
        "image_data": park_map.image_data,
        "polygons": enriched,
        "ref_width": park_map.ref_width,
        "ref_height": park_map.ref_height
    }

@app.get("/", response_class=HTMLResponse)
async def user_page():
    with open("templates/user_map.html", "r", encoding="utf-8") as f:
        html = f.read()
    return HTMLResponse(content=html)

@app.get("/admin", response_class=HTMLResponse)
async def admin_marking_page():
    with open("templates/admin_marking.html", "r", encoding="utf-8") as f:
        html = f.read()
    return HTMLResponse(content=html)

@app.get("/admin/map", response_class=HTMLResponse)
async def admin_map_page():
    with open("templates/admin_map.html", "r", encoding="utf-8") as f:
        html = f.read()
    return HTMLResponse(content=html)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)