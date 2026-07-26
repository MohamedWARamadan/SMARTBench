"""
Full_Project_V2.py
==================
SMARTBench AR  –  3-camera adapter + YOLO drill tip laser + saw teeth plane

Changes vs V1:
  - Camera opener now scans ALL indices 0-9 and picks the first 3 it finds,
    so USB multi-camera adapters that register non-contiguous indices work.
  - DRILL mode  (press D):  draws laser pointer ray from drill tip (class 2),
    hides YOLO boxes and draws only the laser pointer.
  - SAW mode    (press S):  draws teeth cutting-plane overlay (class 2 box ->
    Hough line -> red plane polygon), angle displayed at top.
  - Both helpers are ported & integrated from live_drill_tip_axis2.py and
    live_teeth_plane.py.
"""

import cv2
import numpy as np
import rhino3dm
import tkinter as tk
from tkinter import filedialog
import os
import sys
import traceback
import math
from ultralytics import YOLO

# =====================================================
# CRASH HOOK
# =====================================================

def pause_before_close(message=None):
    if message:
        print(message)
    input("\nPress Enter to close...")


def show_error(exc_type, exc_value, exc_tb):
    print("\nProgram stopped because of this error:\n")
    traceback.print_exception(exc_type, exc_value, exc_tb)
    pause_before_close()


sys.excepthook = show_error

# =====================================================
# SELECT RHINO FILE
# =====================================================

root = tk.Tk()
root.withdraw()

rhino_file = filedialog.askopenfilename(
    title="Select Rhino File",
    filetypes=[("Rhino Files", "*.3dm")]
)

if not rhino_file:
    pause_before_close("No Rhino file selected.")
    sys.exit()

print("Loading Rhino file:", rhino_file)

rhino_model = rhino3dm.File3dm.Read(rhino_file)

if rhino_model is None:
    pause_before_close("Cannot open Rhino file.")
    sys.exit()

# =====================================================
# SCRIPT DIRECTORY  (for assets that sit next to this file)
# =====================================================

script_dir = os.path.dirname(os.path.abspath(__file__))

# =====================================================
# LOGO
# =====================================================

logo = None

for candidate in ["10.png", "10.jpg", "10.jpeg", "10.bmp"]:
    path = os.path.join(script_dir, candidate)
    if os.path.exists(path):
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is not None:
            lh = 80
            lw = int(raw.shape[1] * lh / raw.shape[0])
            logo = cv2.resize(raw, (lw, lh))
            print("Logo loaded:", path)
        break

if logo is None:
    print("Logo not found (10.png / 10.jpg). Place it beside this script.")

# =====================================================
# YOLO MODELS
# =====================================================
#
# Expected files next to this script:
#   best_Drill.pt  ->  class 1 = metal body   class 2 = drill tip
#   best_Saw.pt    ->  class 2 = saw teeth
#
# Keys:  D = switch to Drill model   S = switch to Saw model

DRILL_MODEL_PATH = os.path.join(script_dir, "best_Drill.pt")
SAW_MODEL_PATH   = os.path.join(script_dir, "best_Saw.pt")

CONF_THRESHOLD   = 0.25   # confidence cutoff for YOLO boxes

# Drill model class ids  (matching live_drill_tip_axis2.py)
DRILL_METAL_CLASS = 1
DRILL_TIP_CLASS   = 2

# Saw model class id
SAW_TEETH_CLASS   = 2

# Approximate focal scale for depth estimate  (same as live_drill_tip_axis2.py)
REAL_METAL_LENGTH_CM = 10.0
FOCAL_SCALE          = 800.0

drill_model = None
saw_model   = None

if os.path.exists(DRILL_MODEL_PATH):
    print("Loading drill model:", DRILL_MODEL_PATH)
    drill_model = YOLO(DRILL_MODEL_PATH)
    print("Drill model ready.")
else:
    print("Drill model NOT found:", DRILL_MODEL_PATH)

if os.path.exists(SAW_MODEL_PATH):
    print("Loading saw model:", SAW_MODEL_PATH)
    saw_model = YOLO(SAW_MODEL_PATH)
    print("Saw model ready.")
else:
    print("Saw model NOT found:", SAW_MODEL_PATH)

# Start with whichever model loaded first
if drill_model is not None:
    active_tool = "drill"
elif saw_model is not None:
    active_tool = "saw"
else:
    active_tool = None
    print("WARNING: No YOLO models loaded. Tool detection disabled.")

# =====================================================
# RHINO PARTS
# =====================================================

parts = []

for obj in rhino_model.Objects:
    layer = rhino_model.Layers[obj.Attributes.LayerIndex].Name.lower()
    if "original wood" in layer:
        geo = obj.Geometry
        bb  = geo.GetBoundingBox()
        center = np.array([
            (bb.Min.X + bb.Max.X) / 2,
            (bb.Min.Y + bb.Max.Y) / 2,
            (bb.Min.Z + bb.Max.Z) / 2,
        ])
        parts.append({"center": center, "dist": np.linalg.norm(center), "bbox": bb})

if not parts:
    pause_before_close("No timber pieces found in Rhino file.")
    sys.exit()

parts = sorted(parts, key=lambda x: x["dist"])

# =====================================================
# RUNTIME STATE
# =====================================================

current_piece = 0
plane         = "XZ"
window_name   = "SMARTBench AR  V2"
fullscreen    = False

piece = bb = None
xmin = xmax = ymin = ymax = zmin = zmax = 0.0
drills  = []
cuts    = []

mouse_x = mouse_y = 0
mouse_click = False

# Wood AR freeze state.
# Camera stays live.
# Press I to freeze the current detected wood highlight.
# Press R to reset/unfreeze.
freeze_wood_highlights = False
frozen_board_rect = None
current_board_rect = None

# Stable wood detection/tracking state
stable_board_rect = None
last_good_board_rect = None
wood_missed_frames = 0
wood_detected_frames = 0
WOOD_SMOOTH_ALPHA = 0.16
WOOD_MAX_MISSED_FRAMES = 35
WOOD_DEBUG_MASK = False

# =====================================================
# MOUSE CALLBACK
# =====================================================

def on_mouse(event, x, y, flags, param):
    global mouse_x, mouse_y, mouse_click
    mouse_x, mouse_y = x, y
    if event == cv2.EVENT_LBUTTONUP:
        mouse_click = True

# =====================================================
# LOAD PIECE
# =====================================================

def load_piece(index):
    global piece, bb, xmin, xmax, ymin, ymax, zmin, zmax, drills, cuts

    piece = parts[index]
    bb    = piece["bbox"]
    xmin, xmax = bb.Min.X, bb.Max.X
    ymin, ymax = bb.Min.Y, bb.Max.Y
    zmin, zmax = bb.Min.Z, bb.Max.Z

    drills = []
    for obj in rhino_model.Objects:
        layer = rhino_model.Layers[obj.Attributes.LayerIndex].Name.lower()
        if "drill coordinate + vector" in layer:
            geo = obj.Geometry
            if type(geo).__name__ == "Point":
                p = geo.Location
                if (xmin <= p.X <= xmax and
                    ymin <= p.Y <= ymax and
                    zmin - 5 <= p.Z <= zmax + 5):
                    drills.append((p.X, p.Y, p.Z))

    cuts = []
    for obj in rhino_model.Objects:
        layer = rhino_model.Layers[obj.Attributes.LayerIndex].Name.lower()
        if layer == "cut":
            geo = obj.Geometry
            if type(geo).__name__ == "PolylineCurve":
                try:
                    poly = geo.ToPolyline()
                    pts  = np.array([[poly[i].X, poly[i].Y, poly[i].Z]
                                     for i in range(poly.Count)])
                    cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
                    if (xmin - 50 <= cx <= xmax + 50 and
                        ymin - 50 <= cy <= ymax + 50):
                        cuts.append(pts)
                except Exception:
                    pass

    print(f"Piece {index+1}/{len(parts)}  "
          f"Drills: {len(drills)}  Cuts: {len(cuts)}")

# =====================================================
# GEOMETRY HELPERS
# =====================================================

def norm_point(x, y, z):
    if plane == "XY":
        return (x - xmin) / (xmax - xmin), (y - ymin) / (ymax - ymin)
    elif plane == "XZ":
        return (x - xmin) / (xmax - xmin), (z - zmin) / (zmax - zmin)
    else:
        return (y - ymin) / (ymax - ymin), (z - zmin) / (zmax - zmin)


def order_points(pts):
    rect      = np.zeros((4, 2), dtype="float32")
    s         = pts.sum(axis=1)
    rect[0]   = pts[np.argmin(s)]
    rect[2]   = pts[np.argmax(s)]
    diff      = np.diff(pts, axis=1)
    rect[1]   = pts[np.argmin(diff)]
    rect[3]   = pts[np.argmax(diff)]
    return rect


def project_uv(rect, u, v):
    tl, tr, br, bl = rect
    p = (1-u)*(1-v)*tl + u*(1-v)*tr + u*v*br + (1-u)*v*bl
    return int(p[0]), int(p[1])

# =====================================================
# DRILL DETECTION  (ported from live_drill_tip_axis2.py)
# =====================================================

def _drill_compute_axis(metal_box, tip_box):
    """Return (tip_center_px, direction_unit, angle_deg) or (None,None,None)."""
    mx1, my1, mx2, my2 = metal_box
    tx1, ty1, tx2, ty2 = tip_box
    metal_c = np.array([(mx1+mx2)/2, (my1+my2)/2], dtype=np.float32)
    tip_c   = np.array([(tx1+tx2)/2, (ty1+ty2)/2], dtype=np.float32)
    direction = tip_c - metal_c
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return None, None, None
    direction /= norm
    angle = math.degrees(math.atan2(direction[1], direction[0]))
    if angle < 0:
        angle += 180
    return tip_c, direction, angle


def _drill_estimate_depth(metal_box):
    x1, y1, x2, y2 = metal_box
    px_len = math.hypot(x2-x1, y2-y1)
    if px_len < 1:
        return None
    return (REAL_METAL_LENGTH_CM * FOCAL_SCALE) / px_len


def _draw_laser_ray(frame, start, direction):
    """Red laser line from tip toward the surface."""
    length = 800
    end = start + direction * length
    cv2.line(frame,
             tuple(start.astype(int)),
             tuple(end.astype(int)),
             (0, 0, 255), 3)
    # bright laser dot at origin
    cv2.circle(frame, tuple(start.astype(int)), 7, (0, 0, 255), -1)
    cv2.circle(frame, tuple(start.astype(int)), 10, (255, 255, 255), 1)


def _draw_xyz_axes(frame, origin):
    x, y  = int(origin[0]), int(origin[1])
    scale = 45
    cv2.arrowedLine(frame, (x, y), (x+scale, y),       (0,   0, 255), 2)
    cv2.arrowedLine(frame, (x, y), (x, y-scale),       (0, 255,   0), 2)
    cv2.arrowedLine(frame, (x, y), (x-35, y+35),       (255, 0,   0), 2)
    cv2.putText(frame, "X", (x+scale+4, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,   0, 255), 2)
    cv2.putText(frame, "Y", (x, y-scale-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255,   0), 2)
    cv2.putText(frame, "Z", (x-40, y+40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,  0,   0), 2)


def _box_center(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def _box_size(box):
    x1, y1, x2, y2 = box
    return float(abs(x2 - x1)), float(abs(y2 - y1))


def _draw_drill_3d_axis(frame, origin, direction):
    """
    Draw compact 3D-like axis at drill tip.
    X axis follows drill direction.
    Y axis is perpendicular.
    Z axis is diagonal for visual depth.
    """
    origin = origin.astype(np.int32)

    d = direction.astype(np.float32)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return
    d = d / n

    perp = np.array([-d[1], d[0]], dtype=np.float32)

    axis_len = 55
    x_end = origin + (d * axis_len).astype(np.int32)
    y_end = origin + (perp * axis_len).astype(np.int32)
    z_vec = (-0.65 * d + 0.75 * perp)
    z_end = origin + (z_vec * axis_len).astype(np.int32)

    cv2.arrowedLine(frame, tuple(origin), tuple(x_end), (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)
    cv2.arrowedLine(frame, tuple(origin), tuple(y_end), (0, 255, 0), 2, cv2.LINE_AA, tipLength=0.25)
    cv2.arrowedLine(frame, tuple(origin), tuple(z_end), (255, 0, 0), 2, cv2.LINE_AA, tipLength=0.25)

    cv2.putText(frame, "X", tuple(x_end + np.array([5, 0])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(frame, "Y", tuple(y_end + np.array([5, 0])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(frame, "Z", tuple(z_end + np.array([5, 0])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)


def _draw_tip_laser_only(frame, tip_c, direction):
    """
    Draw only laser from the drill tip. No YOLO boxes/classes.
    """
    tip_c = tip_c.astype(np.float32)
    direction = direction.astype(np.float32)
    n = np.linalg.norm(direction)
    if n < 1e-6:
        return
    direction = direction / n

    length = 900
    end = tip_c + direction * length

    cv2.line(frame, tuple(tip_c.astype(int)), tuple(end.astype(int)), (0, 0, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, tuple(tip_c.astype(int)), 8, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, tuple(tip_c.astype(int)), 13, (255, 255, 255), 1, cv2.LINE_AA)


def apply_drill_detection(frame):
    """
    Enhanced independent DRILL mode.

    YOLO detects:
      - metal body class
      - drill tip class

    Display shows ONLY:
      - red tip laser
      - 3D axis at the tip
      - angle
      - estimated depth

    No boxes, no class names, and this function must be called on RAW camera frame,
    not on the wood/AR marked frame.
    """
    if drill_model is None:
        return frame

    raw_for_yolo = frame.copy()
    results = drill_model.predict(source=raw_for_yolo, conf=CONF_THRESHOLD, verbose=False)

    metal_candidates = []
    tip_candidates = []

    for r in results:
        if r.boxes is None:
            continue

        for b in r.boxes:
            cls = int(b.cls[0])
            conf = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            box = (x1, y1, x2, y2)

            if cls == DRILL_METAL_CLASS:
                metal_candidates.append((conf, box))
            elif cls == DRILL_TIP_CLASS:
                tip_candidates.append((conf, box))

    if not metal_candidates or not tip_candidates:
        _small_top_text(frame, "DRILL: tip/metal not detected", row=2, color=(0, 180, 255))
        return frame

    # Best metal by confidence
    metal_candidates.sort(key=lambda x: x[0], reverse=True)
    metal_conf, metal_box = metal_candidates[0]
    metal_c = _box_center(metal_box)

    # Choose tip with best confidence and reasonable distance from metal center
    best_tip = None
    best_score = -1.0
    for tip_conf, tip_box in tip_candidates:
        tip_c = _box_center(tip_box)
        dist = np.linalg.norm(tip_c - metal_c)
        score = tip_conf + 0.0005 * dist
        if score > best_score:
            best_score = score
            best_tip = (tip_conf, tip_box, tip_c)

    tip_conf, tip_box, tip_c = best_tip

    direction = tip_c - metal_c
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        _small_top_text(frame, "DRILL: invalid axis", row=2, color=(0, 180, 255))
        return frame

    direction = direction / norm

    # Angle in image plane
    angle = math.degrees(math.atan2(direction[1], direction[0]))
    if angle < 0:
        angle += 180.0

    # Depth estimate from metal body pixel size
    depth_cm = _drill_estimate_depth(metal_box)

    # Draw clean output only
    _draw_tip_laser_only(frame, tip_c, direction)
    _draw_drill_3d_axis(frame, tip_c, direction)

    if depth_cm is not None:
        _small_top_text(frame, f"DRILL angle: {angle:.1f} deg   depth: {depth_cm:.1f} cm",
                        row=2, color=(0, 255, 255))
    else:
        _small_top_text(frame, f"DRILL angle: {angle:.1f} deg   depth: N/A",
                        row=2, color=(0, 255, 255))

    # Optional small confidence text, no boxes
    _small_top_text(frame, f"Tip laser active   metal:{metal_conf:.2f} tip:{tip_conf:.2f}",
                    row=3, color=(0, 220, 0))

    return frame


# =====================================================
# SAW DETECTION  (ported from live_teeth_plane.py)
# =====================================================

def _detect_teeth_line(roi):
    """Find the dominant horizontal edge in the teeth ROI via Hough."""
    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 180)

    h    = edges.shape[0]
    mask = np.zeros_like(edges)
    mask[int(h * 0.4):, :] = 255
    edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                            threshold=60, minLineLength=60, maxLineGap=30)
    if lines is None:
        return None

    best, max_len = None, 0
    for l in lines:
        x1, y1, x2, y2 = l[0]
        length = math.hypot(x2-x1, y2-y1)
        if length > max_len:
            max_len = length
            best = (x1, y1, x2, y2)

    return best


def _draw_teeth_plane(frame, p1, p2):
    """Clean green AR cutting plane extending from the detected teeth line."""
    overlay = frame.copy()

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return

    dx /= length
    dy /= length
    nx, ny = -dy, dx
    depth = 220

    p1p = (int(p1[0] + nx * depth), int(p1[1] + ny * depth))
    p2p = (int(p2[0] + nx * depth), int(p2[1] + ny * depth))

    polygon = np.array([p1, p2, p2p, p1p], dtype=np.int32)

    cv2.fillPoly(overlay, [polygon], (0, 255, 0))
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    cv2.polylines(frame, [polygon], True, (0, 255, 0), 2, cv2.LINE_AA)

def apply_saw_detection(frame):
    """
    Clean SAW mode:
    YOLO is used internally only.
    No detection boxes, class labels, or large warning text are shown.
    Only the green teeth/cutting plane and a laser point are drawn.
    """
    if saw_model is None:
        return frame

    results = saw_model.predict(source=frame, conf=CONF_THRESHOLD, verbose=False)

    best_box = None
    best_conf = -1.0

    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            cls = int(b.cls[0])
            conf = float(b.conf[0])
            if cls == SAW_TEETH_CLASS and conf > best_conf:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                best_conf = conf
                best_box = (x1, y1, x2, y2)

    if best_box is None:
        return frame

    x1, y1, x2, y2 = best_box
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame

    line = _detect_teeth_line(roi)
    if line is None:
        return frame

    lx1, ly1, lx2, ly2 = line
    p1 = (lx1 + x1, ly1 + y1)
    p2 = (lx2 + x1, ly2 + y1)

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return frame

    dx /= length
    dy /= length

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    extend = max(math.hypot(x2 - x1, y2 - y1), 160)

    new_p1 = (int(cx - dx * extend), int(cy - dy * extend))
    new_p2 = (int(cx + dx * extend), int(cy + dy * extend))

    cv2.line(frame, new_p1, new_p2, (0, 255, 0), 3, cv2.LINE_AA)
    _draw_teeth_plane(frame, new_p1, new_p2)

    laser_center = (int(cx), int(cy))
    cv2.circle(frame, laser_center, 7, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, laser_center, 12, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(frame,
             (laser_center[0], laser_center[1] - 60),
             (laser_center[0], laser_center[1] + 60),
             (0, 255, 0), 1, cv2.LINE_AA)

    angle = math.degrees(math.atan2(dy, dx))
    if angle < 0:
        angle += 180

    _small_top_text(frame, f"SAW teeth plane: {angle:.1f} deg", row=2, color=(0, 255, 0))

    return frame

# =====================================================
# SHARED DRAWING HELPERS
# =====================================================

def _small_top_text(frame, text, row=0, color=(0, 220, 0)):
    """Small compact text at top-left without a large black banner."""
    y = 22 + row * 22
    cv2.putText(frame, text, (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, text, (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def _info_line(frame, text, row=0, color=(0, 220, 0)):
    """Backward-compatible compact info text."""
    _small_top_text(frame, text, row=row, color=color)


def _put_badge(frame, text, x1, y1, color):
    """Small filled badge above a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs   = 0.50
    (tw, th), _ = cv2.getTextSize(text, font, fs, 1)
    ty1 = max(0, y1 - th - 8)
    cv2.rectangle(frame, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
    cv2.putText(frame, text, (x1+4, ty1+th+2),
                font, fs, (0, 0, 0), 1, cv2.LINE_AA)


# =====================================================
# INDEPENDENT TOOL / AR PIPELINE HELPER
# =====================================================

def merge_tool_overlay(base_frame, raw_frame, tool_drawn_frame, threshold=10):
    """
    Tool detection is independent from wood AR:
    - YOLO sees raw_frame only.
    - Wood detection sees raw_frame only.
    - Only the final drill/saw drawing is copied onto the AR display.
    """
    diff = cv2.absdiff(tool_drawn_frame, raw_frame)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    out = base_frame.copy()
    out[mask > 0] = tool_drawn_frame[mask > 0]
    return out


# =====================================================
# LOGO OVERLAY
# =====================================================

def overlay_logo(frame, logo_img, margin=10):
    if logo_img is None:
        return frame
    if len(logo_img.shape) == 2:
        logo_img = cv2.cvtColor(logo_img, cv2.COLOR_GRAY2BGR)
    fh, fw = frame.shape[:2]
    lh, lw = logo_img.shape[:2]
    x1, y1 = fw - lw - margin, margin
    x2, y2 = x1 + lw, y1 + lh
    if x1 < 0 or y2 > fh:
        return frame
    if logo_img.shape[2] == 4:
        bgr   = logo_img[:, :, :3]
        alpha = logo_img[:, :, 3:] / 255.0
        roi   = frame[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = (alpha * bgr + (1 - alpha) * roi).astype(np.uint8)
    else:
        frame[y1:y2, x1:x2] = logo_img
    return frame

# =====================================================
# AR FRAME PROCESSING  (Rhino overlay)
# =====================================================

def _rect_center(rect):
    rect = np.array(rect, dtype=np.float32)
    return np.mean(rect, axis=0)


def _rect_area(rect):
    rect = np.array(rect, dtype=np.float32)
    return abs(cv2.contourArea(rect.astype(np.float32)))


def _order_rect_stable(rect):
    return order_points(np.array(rect, dtype=np.float32))


def _align_rect_to_previous(previous, current):
    previous = _order_rect_stable(previous)
    current = _order_rect_stable(current)

    best = current
    best_cost = 1e18

    # normal order
    for shift in range(4):
        rolled = np.roll(current, shift, axis=0)
        cost = np.sum(np.linalg.norm(previous - rolled, axis=1))
        if cost < best_cost:
            best_cost = cost
            best = rolled

    # reversed order
    flipped = current[[0, 3, 2, 1]]
    for shift in range(4):
        rolled = np.roll(flipped, shift, axis=0)
        cost = np.sum(np.linalg.norm(previous - rolled, axis=1))
        if cost < best_cost:
            best_cost = cost
            best = rolled

    return best


def _smooth_rect(previous, current, alpha=WOOD_SMOOTH_ALPHA):
    if previous is None:
        return _order_rect_stable(current).copy()

    previous = _order_rect_stable(previous)
    current = _align_rect_to_previous(previous, current)

    return (1.0 - alpha) * previous + alpha * current


def _mask_from_polygon(shape, polygon):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
    return mask


def _local_contrast(gray, polygon, ring_px=24):
    inner = _mask_from_polygon(gray.shape, polygon)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (ring_px * 2 + 1, ring_px * 2 + 1)
    )

    outer = cv2.dilate(inner, kernel, iterations=1)
    ring = cv2.subtract(outer, inner)

    inside_pixels = gray[inner > 0]
    ring_pixels = gray[ring > 0]

    if inside_pixels.size < 100 or ring_pixels.size < 100:
        return 0.0, 0.0, 0.0

    mean_inside = float(np.mean(inside_pixels))
    mean_ring = float(np.mean(ring_pixels))
    contrast = mean_inside - mean_ring

    return contrast, mean_inside, mean_ring


def _fit_quad_or_rect(cnt):
    """
    Try perspective quadrilateral first. If this fails, use minAreaRect.
    """
    peri = cv2.arcLength(cnt, True)

    for eps in [0.012, 0.018, 0.025, 0.035, 0.05, 0.07]:
        approx = cv2.approxPolyDP(cnt, eps * peri, True)

        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype(np.float32)
            return _order_rect_stable(quad)

    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect).astype(np.float32)
    return _order_rect_stable(box)


def _build_hybrid_wood_masks(frame):
    """
    Hybrid detector designed for your SMARTBench view:
    - V3/V4 edge logic for the thin wood.
    - Light-object mask for white/bright timber.
    - Edges are restricted around light regions to avoid detecting the dark table.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Light denoising + contrast
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    gray_eq = clahe.apply(blur)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # Dynamic light threshold: wood is brighter than table.
    p72 = np.percentile(gray_eq, 72)
    p84 = np.percentile(gray_eq, 84)
    t1 = int(np.clip(max(95, p72), 95, 210))
    t2 = int(np.clip(max(120, p84), 120, 235))

    # White/light wood masks.
    light_gray = cv2.inRange(gray_eq, t1, 255)
    strong_gray = cv2.inRange(gray_eq, t2, 255)
    low_sat = cv2.inRange(S, 0, 155)
    light_lab = cv2.inRange(L, max(95, t1 - 8), 255)

    wood_light = cv2.bitwise_and(light_gray, low_sat)
    wood_light = cv2.bitwise_or(wood_light, cv2.bitwise_and(light_lab, low_sat))
    wood_light = cv2.bitwise_or(wood_light, strong_gray)

    # Important: remove noise before closing, so the table does not merge with wood.
    wood_light = cv2.morphologyEx(
        wood_light,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=1
    )

    # Close both horizontal and vertical gaps so wide/narrow boards work.
    wood_light = cv2.morphologyEx(
        wood_light,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)),
        iterations=1
    )
    wood_light = cv2.morphologyEx(
        wood_light,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (9, 25)),
        iterations=1
    )

    # Edge detection like V3/V4, but only near the light timber region.
    edges = cv2.Canny(gray_eq, 45, 145)

    near_wood = cv2.dilate(
        wood_light,
        cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19)),
        iterations=1
    )

    edges_near = cv2.bitwise_and(edges, near_wood)

    # Final mask: light timber body + nearby edges.
    combined = cv2.bitwise_or(
        wood_light,
        cv2.dilate(edges_near, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    )

    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)),
        iterations=1
    )

    return combined, wood_light, edges_near, gray_eq


def _score_wood_candidate(cnt, frame, gray_eq, previous_rect=None):
    fh, fw = frame.shape[:2]
    frame_area = float(fh * fw)

    area = cv2.contourArea(cnt)

    # Accept both small thin pieces and wider boards.
    if area < frame_area * 0.002:
        return None

    # Reject huge full-table regions.
    if area > frame_area * 0.42:
        return None

    quad = _fit_quad_or_rect(cnt)
    quad = _order_rect_stable(quad)

    quad_area = max(1.0, _rect_area(quad))
    rectangularity = min(1.0, area / quad_area)

    if rectangularity < 0.24:
        return None

    # Aspect ratio from side lengths.
    p = quad
    sides = [
        np.linalg.norm(p[0] - p[1]),
        np.linalg.norm(p[1] - p[2]),
        np.linalg.norm(p[2] - p[3]),
        np.linalg.norm(p[3] - p[0]),
    ]

    long_side = max(sides)
    short_side = max(1.0, min(sides))
    aspect = long_side / short_side

    # This is the key change:
    # V3/V4 was too strict for wide boards. V7 was too loose and got table.
    # Here we accept wider boards while still rejecting almost square table patches.
    if aspect < 1.10:
        return None

    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, cv2.contourArea(hull))
    solidity = min(1.0, area / hull_area)

    if solidity < 0.34:
        return None

    contrast, mean_inside, mean_ring = _local_contrast(gray_eq, quad, ring_px=24)

    # Wood should be light or at least brighter than the surrounding dark table.
    if mean_inside < 95:
        return None

    if contrast < 5 and mean_inside < 135:
        return None

    contrast_s = float(np.clip(contrast / 50.0, 0, 1))
    bright_s = float(np.clip((mean_inside - 90.0) / 130.0, 0, 1))
    area_s = float(np.clip(area / (frame_area * 0.14), 0, 1))
    aspect_s = float(np.clip(aspect / 4.5, 0, 1))

    prev_s = 0.0

    if previous_rect is not None:
        prev_c = _rect_center(previous_rect)
        cur_c = _rect_center(quad)
        dist = np.linalg.norm(cur_c - prev_c)

        dist_s = max(0.0, 1.0 - dist / (0.50 * np.hypot(fw, fh)))

        prev_area = max(1.0, _rect_area(previous_rect))
        area_consistency = min(prev_area, quad_area) / max(prev_area, quad_area)

        prev_s = 0.70 * dist_s + 0.30 * area_consistency

    # Do not lock on the bottom UI/table line.
    cy = float(_rect_center(quad)[1])
    location_s = 1.0
    if cy > 0.86 * fh:
        location_s = 0.45

    score = (
        0.21 * area_s +
        0.18 * rectangularity +
        0.12 * solidity +
        0.18 * contrast_s +
        0.13 * bright_s +
        0.08 * aspect_s +
        0.10 * prev_s
    ) * location_s

    if previous_rect is not None:
        score = 0.70 * score + 0.30 * prev_s

    return score, quad


def _detect_board_rect(frame):
    """
    Best hybrid detector:
    - Restores the better V3/V4 edge behavior.
    - Allows wider wood pieces.
    - Avoids table merging by using light-wood mask before edge selection.
    - Smooths the board rectangle over time.
    """
    global stable_board_rect, last_good_board_rect, wood_missed_frames, wood_detected_frames

    combined, wood_light, edges_near, gray_eq = _build_hybrid_wood_masks(frame)

    previous = stable_board_rect if stable_board_rect is not None else last_good_board_rect

    candidates = []

    # Main candidates from combined mask.
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        scored = _score_wood_candidate(cnt, frame, gray_eq, previous_rect=previous)
        if scored is not None:
            candidates.append(scored)

    # Fallback from the pure light mask.
    if not candidates:
        contours, _ = cv2.findContours(wood_light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            scored = _score_wood_candidate(cnt, frame, gray_eq, previous_rect=previous)
            if scored is not None:
                candidates.append(scored)

    # Fallback from V3/V4 edge-only logic, but with relaxed aspect.
    if not candidates:
        edge_mask = cv2.dilate(
            edges_near,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
            iterations=2
        )
        edge_mask = cv2.morphologyEx(
            edge_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)),
            iterations=1
        )

        contours, _ = cv2.findContours(edge_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            scored = _score_wood_candidate(cnt, frame, gray_eq, previous_rect=previous)
            if scored is not None:
                candidates.append(scored)

    if not candidates:
        wood_missed_frames += 1

        if stable_board_rect is not None and wood_missed_frames <= WOOD_MAX_MISSED_FRAMES:
            return stable_board_rect.copy()

        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_rect = candidates[0]

    # Prevent sudden jump to a wrong rectangle.
    if stable_board_rect is not None:
        prev_c = _rect_center(stable_board_rect)
        new_c = _rect_center(best_rect)

        dist = np.linalg.norm(new_c - prev_c)
        fh, fw = frame.shape[:2]

        if dist > 0.42 * np.hypot(fw, fh) and best_score < 0.65:
            wood_missed_frames += 1
            return stable_board_rect.copy()

    wood_missed_frames = 0
    wood_detected_frames += 1

    stable_board_rect = _smooth_rect(stable_board_rect, best_rect, WOOD_SMOOTH_ALPHA)
    last_good_board_rect = stable_board_rect.copy()

    if WOOD_DEBUG_MASK:
        cv2.imshow("WOOD_MASK_DEBUG", combined)

    return stable_board_rect.copy()


def draw_frozen_ar_highlights(frame, board_rect):
    """
    Draw Rhino drills and cuts on the detected/frozen board rectangle.
    """
    if board_rect is None:
        return frame

    board_rect = np.array(board_rect, dtype=np.float32)

    # Board outline
    cv2.polylines(frame, [board_rect.astype(int)], True, (0, 255, 0), 3, cv2.LINE_AA)

    # Drill laser points from Rhino
    for i, (x, y, z) in enumerate(drills):
        u, v = norm_point(x, y, z)
        px, py = project_uv(board_rect, u, v)

        cv2.circle(frame, (px, py), 16, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 9, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.line(frame, (px, py - 55), (px, py + 55), (0, 255, 0), 1, cv2.LINE_AA)

    # Cut paths from Rhino
    for cut in cuts:
        proj = [project_uv(board_rect, *norm_point(p[0], p[1], p[2])) for p in cut]
        for i in range(len(proj) - 1):
            cv2.line(frame, proj[i], proj[i + 1], (0, 255, 0), 3, cv2.LINE_AA)

    return frame


def process_ar_frame(frame):
    """
    Camera remains live.

    If not frozen:
        - Wood is detected live.
        - The rectangle is smoothed.
        - Press I to freeze current AR highlights.

    If frozen:
        - Stored board rectangle is reused.
        - Press R to reset.
    """
    global current_board_rect

    if freeze_wood_highlights and frozen_board_rect is not None:
        return draw_frozen_ar_highlights(frame, frozen_board_rect)

    detected_rect = _detect_board_rect(frame)

    if detected_rect is not None:
        current_board_rect = detected_rect.copy()
        return draw_frozen_ar_highlights(frame, current_board_rect)

    if current_board_rect is not None:
        return draw_frozen_ar_highlights(frame, current_board_rect)

    return frame

# =====================================================
# CAMERA OPENER  –  scan indices 0-9, keep first 3
# =====================================================

def open_cameras(max_scan=10, target=3, preferred_indices=(0,2,3)):
    """Robust multi-backend camera opener."""
    cameras=[]
    opened=[]
    backends=[cv2.CAP_DSHOW,cv2.CAP_MSMF,None]

    def open_one(idx):
        for backend in backends:
            cap=cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx,backend)
            if not cap.isOpened():
                cap.release(); continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            good=0
            for _ in range(10):
                ok,frm=cap.read()
                if ok and frm is not None and frm.size>0:
                    good+=1
            if good>=3:
                return cap
            cap.release()
        return None

    for idx in preferred_indices:
        cap=open_one(idx)
        if cap is not None:
            cameras.append(cap)
            opened.append(idx)
            print(f"Adapter camera {idx}: OK")

    if len(cameras)<target:
        for idx in range(max_scan):
            if idx==1 or idx in opened or idx in preferred_indices:
                continue
            cap=open_one(idx)
            if cap is not None:
                cameras.append(cap)
                opened.append(idx)
            if len(cameras)>=target:
                break

    print("Opened cameras:",opened)
    return cameras, opened

def release_cameras(cameras):
    for cam in cameras:
        try:
            cam.release()
        except Exception:
            pass

# =====================================================
# UI HELPERS
# =====================================================

def put_label(frame, text, x=12, y=28):
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
    return frame

def draw_button(frame, label, x, y, w, h,
                active=False, hover=False, disabled=False):
    if disabled:
        bg, fg, brd = (40, 40, 40),  (90, 90, 90),  (65, 65, 65)
    elif active:
        bg, fg, brd = (0, 170, 170), (0, 0, 0),     (0, 210, 210)
    elif hover:
        bg, fg, brd = (85, 85, 85),  (255, 255, 255),(150, 150, 150)
    else:
        bg, fg, brd = (52, 52, 52),  (205, 205, 205),(105, 105, 105)

    ovl = frame.copy()
    cv2.rectangle(ovl, (x, y), (x+w, y+h), bg, -1)
    cv2.addWeighted(ovl, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x, y), (x+w, y+h), brd, 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs   = 0.50
    (tw, th), _ = cv2.getTextSize(label, font, fs, 1)
    cv2.putText(frame, label,
                (x + (w-tw)//2, y + (h+th)//2),
                font, fs, fg, 1, cv2.LINE_AA)
    return (x, y, x+w, y+h)


def hit(rect, mx, my):
    x1, y1, x2, y2 = rect
    return x1 <= mx <= x2 and y1 <= my <= y2


def vsep(frame, x, y0, y1_):
    cv2.line(frame, (x, y0), (x, y1_), (85, 85, 85), 1)


def draw_ui(frame, mx, my):
    fh, fw = frame.shape[:2]
    action_rects = []

    btn_h   = 34
    pad     = 8
    gap     = 6
    panel_h = btn_h * 2 + gap + pad * 2
    panel_y = fh - panel_h

    ovl = frame.copy()
    cv2.rectangle(ovl, (0, panel_y), (fw, fh), (18, 18, 18), -1)
    cv2.addWeighted(ovl, 0.65, frame, 0.35, 0, frame)
    cv2.line(frame, (0, panel_y), (fw, panel_y), (85, 85, 85), 1)

    row1_y = panel_y + pad
    row2_y = row1_y + btn_h + gap

    # ── ROW 1 LEFT : Previous | counter | Next ──────────────────
    x       = pad
    w_prev  = 112
    dis_p   = (current_piece == 0)
    hov_p   = hit((x, row1_y, x+w_prev, row1_y+btn_h), mx, my) and not dis_p
    r = draw_button(frame, "< Previous", x, row1_y, w_prev, btn_h,
                    disabled=dis_p, hover=hov_p)
    action_rects.append(("prev", r))
    x += w_prev + pad

    counter = f"Piece  {current_piece+1} / {len(parts)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (cw, ch), _ = cv2.getTextSize(counter, font, 0.60, 1)
    cv2.putText(frame, counter,
                (x, row1_y + (btn_h+ch)//2),
                font, 0.60, (0, 210, 210), 1, cv2.LINE_AA)
    x += cw + pad

    w_next  = 90
    dis_n   = (current_piece == len(parts)-1)
    hov_n   = hit((x, row1_y, x+w_next, row1_y+btn_h), mx, my) and not dis_n
    r = draw_button(frame, "Next >", x, row1_y, w_next, btn_h,
                    disabled=dis_n, hover=hov_n)
    action_rects.append(("next", r))

    # ── ROW 2 LEFT : Tool toggle buttons  [DRILL]  [SAW] ────────
    w_tool  = 80
    tx      = pad
    for tool_name in ["drill", "saw"]:
        is_active  = (active_tool == tool_name)
        model_avail = (drill_model is not None if tool_name == "drill"
                       else saw_model is not None)
        hov_t = hit((tx, row2_y, tx+w_tool, row2_y+btn_h), mx, my)
        r = draw_button(frame, tool_name.upper(), tx, row2_y, w_tool, btn_h,
                        active=is_active,
                        hover=hov_t and not is_active,
                        disabled=not model_avail)
        action_rects.append((f"tool_{tool_name}", r))
        tx += w_tool + pad

    # ── VERTICAL SEPARATOR ──────────────────────────────────────
    w_fs  = 138
    w_exit = 68
    right_w = w_fs + pad + w_exit + pad
    sep_x   = fw - right_w - pad * 2
    vsep(frame, sep_x, panel_y+4, fh-4)

    # ── ROW 1 RIGHT : Fullscreen | Exit ─────────────────────────
    rx      = sep_x + pad*2
    hov_fs  = hit((rx, row1_y, rx+w_fs, row1_y+btn_h), mx, my)
    fs_lbl  = "Exit Fullscreen" if fullscreen else "Fullscreen"
    r = draw_button(frame, fs_lbl, rx, row1_y, w_fs, btn_h, hover=hov_fs)
    action_rects.append(("fullscreen", r))
    rx += w_fs + pad

    hov_exit = hit((rx, row1_y, rx+w_exit, row1_y+btn_h), mx, my)
    r = draw_button(frame, "Exit", rx, row1_y, w_exit, btn_h, hover=hov_exit)
    action_rects.append(("exit", r))

    # ── ROW 2 RIGHT : XY | XZ | YZ ─────────────────────────────
    w_plane    = 58
    planes_tot = 3*w_plane + 2*pad
    rx2        = fw - planes_tot - pad

    for pname in ["XY", "XZ", "YZ"]:
        act = (plane == pname)
        hov = hit((rx2, row2_y, rx2+w_plane, row2_y+btn_h), mx, my) and not act
        r   = draw_button(frame, pname, rx2, row2_y, w_plane, btn_h,
                          active=act, hover=hov)
        action_rects.append((f"plane_{pname}", r))
        rx2 += w_plane + pad

    # Clean compact top-left info
    tool_label = active_tool.upper() if active_tool else "NONE"
    _small_top_text(frame,
                    f"Drills: {len(drills)}   Cuts: {len(cuts)}   Plane: {plane}",
                    row=0, color=(0, 255, 255))
    _small_top_text(frame,
                    f"Tool: {tool_label}",
                    row=1, color=(0, 255, 0))
    if freeze_wood_highlights and frozen_board_rect is not None:
        freeze_status = "Frozen AR: ON"
        freeze_hint = "R reset"
    else:
        freeze_status = "Frozen AR: OFF"
        freeze_hint = "I freeze"
    _small_top_text(frame,
                    f"{freeze_status}   {freeze_hint}",
                    row=3, color=(255, 255, 0))

    return action_rects

# =====================================================
# THREE-CAMERA GRID VIEW
# =====================================================

def make_grid_view(frames, opened_indices, active_camera,
                   target_w=640, target_h=360):
    prepared = []

    for i in range(3):
        if i < len(frames) and frames[i] is not None:
            f = cv2.resize(frames[i], (target_w, target_h))
        else:
            f = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            cv2.putText(f, "No Camera",
                        (target_w//2 - 80, target_h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 2)

        label = (f"Camera {opened_indices[i]}" if i < len(opened_indices)
                 else "Camera N/A")
        if i == active_camera:
            label += "  [MAIN AR]"
            cv2.rectangle(f, (2, 2), (target_w-3, target_h-3), (0, 255, 255), 3)
        else:
            cv2.rectangle(f, (2, 2), (target_w-3, target_h-3), (60, 60, 60), 1)

        put_label(f, label, 12, 28)
        prepared.append(f)

    blank = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    cv2.putText(blank,
                "Keys: C=cam  V=view  F=full  N/P=piece  I=freeze AR  R=reset AR  M=mask  D=drill  S=saw  ESC=exit",
                (10, target_h//2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)

    top    = np.hstack([prepared[0], prepared[1]])
    bottom = np.hstack([prepared[2], blank])
    return np.vstack([top, bottom])

# =====================================================
# MAIN
# =====================================================

load_piece(current_piece)

cameras, opened_indices = open_cameras(max_scan=10, target=3, preferred_indices=(0, 1, 2))

if not cameras:
    pause_before_close("No cameras found. Check adapter connection.")
    sys.exit()

active_camera = 1
view_mode     = "single"   # "single" or "grid"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(window_name, on_mouse)

while True:

    # ── READ ALL CAMERAS ────────────────────────────────────────
    frames = []
    for cam in cameras:
        ret, f = cam.read()
        frames.append(f if ret else None)

    if active_camera >= len(frames):
        active_camera = 0

    if frames[active_camera] is None:
        print("Cannot read active camera. Retrying...")
        cv2.waitKey(200)
        continue

    # ── PROCESS ACTIVE CAMERA ───────────────────────────────────
    # IMPORTANT:
    # Drill/Saw YOLO detection is now independent from wood AR marks.
    # YOLO receives the raw camera frame only.
    # Wood detection receives the raw camera frame only.
    # Final drawing overlays are merged only for display.
    raw_frame = frames[active_camera].copy()

    # 1. Wood/Rhino AR overlay from raw frame
    ar_frame = process_ar_frame(raw_frame.copy())

    # 2. Tool detection from raw frame only
    tool_frame = raw_frame.copy()
    if active_tool == "drill":
        tool_frame = apply_drill_detection(tool_frame)
    elif active_tool == "saw":
        tool_frame = apply_saw_detection(tool_frame)

    # 3. Merge only tool drawing pixels onto AR display
    main_frame = merge_tool_overlay(ar_frame, raw_frame, tool_frame)

    # 4. Logo
    if logo is not None:
        main_frame = overlay_logo(main_frame, logo, margin=10)

    # ── BUILD DISPLAY FRAME ─────────────────────────────────────
    if view_mode == "grid":
        display = []
        for i, f in enumerate(frames):
            if f is None:
                display.append(None)
            elif i == active_camera:
                display.append(main_frame.copy())
            else:
                display.append(f.copy())
        frame = make_grid_view(display, opened_indices, active_camera)
    else:
        frame = main_frame

    # ── DRAW UI PANEL ───────────────────────────────────────────
    action_rects = draw_ui(frame, mouse_x, mouse_y)

    # ── MOUSE CLICKS ────────────────────────────────────────────
    if mouse_click:
        mouse_click = False
        for action, rect in action_rects:
            if hit(rect, mouse_x, mouse_y):
                if action == "prev" and current_piece > 0:
                    current_piece -= 1
                    load_piece(current_piece)
                elif action == "next" and current_piece < len(parts)-1:
                    current_piece += 1
                    load_piece(current_piece)
                elif action.startswith("plane_"):
                    plane = action.split("_")[1]
                elif action == "tool_drill":
                    if drill_model is not None:
                        active_tool = "drill"
                        print("Tool: DRILL")
                elif action == "tool_saw":
                    if saw_model is not None:
                        active_tool = "saw"
                        print("Tool: SAW")
                elif action == "fullscreen":
                    fullscreen = not fullscreen
                    prop = (cv2.WINDOW_FULLSCREEN if fullscreen
                            else cv2.WINDOW_NORMAL)
                    cv2.setWindowProperty(window_name,
                                          cv2.WND_PROP_FULLSCREEN, prop)
                elif action == "exit":
                    release_cameras(cameras)
                    cv2.destroyAllWindows()
                    sys.exit()
                break

    cv2.imshow(window_name, frame)

    # ── KEYBOARD ────────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if key == ord('1'):
        plane = "XY"
    elif key == ord('2'):
        plane = "XZ"
    elif key == ord('3'):
        plane = "YZ"
    elif key == ord('c'):
        active_camera = (active_camera + 1) % len(cameras)
        print("Active camera:", opened_indices[active_camera])
    elif key == ord('v'):
        view_mode = "grid" if view_mode == "single" else "single"
        print("View mode:", view_mode)
    elif key == ord('n') and current_piece < len(parts)-1:
        current_piece += 1
        load_piece(current_piece)
    elif key == ord('p') and current_piece > 0:
        current_piece -= 1
        load_piece(current_piece)
    elif key == ord('f'):
        fullscreen = not fullscreen
        prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, prop)
    elif key == ord('d'):
        if drill_model is not None:
            active_tool = "drill"
            print("Tool: DRILL")
        else:
            print("Drill model not loaded.")
    elif key == ord('s'):
        if saw_model is not None:
            active_tool = "saw"
            print("Tool: SAW")
        else:
            print("Saw model not loaded.")
    elif key == ord('i'):
        if current_board_rect is not None:
            frozen_board_rect = current_board_rect.copy()
            freeze_wood_highlights = True
            print("Wood highlights frozen by I key. Press R to reset.")
        else:
            print("No wood board detected yet. Move camera until the board is highlighted, then press I.")
    elif key == ord('r'):
        frozen_board_rect = None
        current_board_rect = None
        stable_board_rect = None
        last_good_board_rect = None
        wood_missed_frames = 0
        wood_detected_frames = 0
        freeze_wood_highlights = False
        print("Wood tracking reset. Live detection enabled again.")
    elif key == ord('m'):
        WOOD_DEBUG_MASK = not WOOD_DEBUG_MASK
        print("WOOD_DEBUG_MASK:", WOOD_DEBUG_MASK)
        if not WOOD_DEBUG_MASK:
            try:
                cv2.destroyWindow("WOOD_MASK_DEBUG")
            except Exception:
                pass
    elif key == 27:   # ESC
        break

release_cameras(cameras)
cv2.destroyAllWindows()