import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


COURT_W, COURT_H = 610, 1340
POINT_LABELS = ["TL", "TR", "BR", "BL"]
PREVIEW_WINDOW = "Badminton heatmap"
POINT_WINDOW = "Select court corners"
TARGET_WINDOW = "Select tracked athlete"
MASK_WINDOW = "Motion mask"

# Foreground / tracking parameters.
# Lower threshold and lower MIN_AREA help retain the smaller player at the far end.
MOTION_THRESHOLD = 20
BACKGROUND_RATE = 0.010
MIN_AREA = 220
MAX_AREA = 42000

# Heatmap parameters. The fixed scale keeps old visited regions visible.
HEAT_RADIUS = 4
HEAT_BLUR_SIGMA = 18
HEAT_MIN_DENSITY = 0.003
HEAT_MAX_ALPHA = 0.78
HEAT_REFERENCE_DENSITY = 0.10
HEAT_LOG_MAX = 12.0

# Foot / target association parameters.
FOOT_BOTTOM_RATIO = 0.26
FOOT_Y_PERCENTILE = 98
FOOT_MAX_DOWN_OFFSET = 8
FOOT_ENVELOPE_START_RATIO = 0.46
FOOT_FLOOR_TOLERANCE_RATIO = 0.075
FOOT_MIN_GROUP_COLUMNS = 3
FOOT_GROUP_GAP = 4
FOOT_SMOOTH_WINDOW = 5
HEAT_MIN_CONFIDENCE = 0.50
HEAT_MAX_JUMP = 280
RECOVERY_FRAMES = 6
DEFAULT_TRACK_GATE = 280


def parse_points(raw):
    nums = [float(x.strip()) for x in raw.replace(";", ",").split(",") if x.strip()]
    if len(nums) != 8:
        raise ValueError("Need 8 values: tlx,tly,trx,try,brx,bry,blx,bly")
    return np.array(nums, dtype=np.float32).reshape(4, 2)


def court_points():
    return np.array([[0, 0], [COURT_W, 0], [COURT_W, COURT_H], [0, COURT_H]], dtype=np.float32)


def make_homography(src_points):
    return cv2.getPerspectiveTransform(np.array(src_points, dtype=np.float32), court_points())


def clamp_point(x, y):
    return int(np.clip(x, 0, COURT_W - 1)), int(np.clip(y, 0, COURT_H - 1))


def default_points_from_frame(frame):
    h, w = frame.shape[:2]
    return np.array(
        [
            [0.37 * w, 0.23 * h],
            [0.62 * w, 0.23 * h],
            [0.86 * w, 0.91 * h],
            [0.11 * w, 0.91 * h],
        ],
        dtype=np.float32,
    )


def court_surface_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([115, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def white_line_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 135]), np.array([180, 95, 255]))
    yellow_white = cv2.inRange(hsv, np.array([18, 0, 135]), np.array([45, 120, 255]))
    mask = cv2.bitwise_or(white, yellow_white)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))


def court_frame_score(frame):
    surface = court_surface_mask(frame)
    surface_ratio = cv2.countNonZero(surface) / surface.size
    dilated = cv2.dilate(surface, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21)))
    line = cv2.bitwise_and(white_line_mask(frame), dilated)
    line_ratio = cv2.countNonZero(line) / line.size
    return surface_ratio + min(line_ratio * 15, 0.35)


def order_quad_points(points):
    points = np.array(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]
    return ordered


def estimate_points_from_lines(frame):
    surface = court_surface_mask(frame)
    line = white_line_mask(frame)
    line_region = cv2.bitwise_and(
        line,
        cv2.dilate(surface, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))),
    )
    ys, xs = np.where(line_region > 0)
    if len(xs) < 300:
        return None

    h, w = frame.shape[:2]
    y_top = int(np.percentile(ys, 6))
    y_bottom = int(np.percentile(ys, 96))
    band = max(12, int(h * 0.055))

    def x_bounds(center_y, fallback_low, fallback_high):
        in_band = np.abs(ys - center_y) <= band
        band_xs = xs[in_band]
        if len(band_xs) < 80:
            return int(np.percentile(xs, fallback_low)), int(np.percentile(xs, fallback_high))
        return int(np.percentile(band_xs, 6)), int(np.percentile(band_xs, 94))

    top_left_x, top_right_x = x_bounds(y_top, 14, 86)
    bottom_left_x, bottom_right_x = x_bounds(y_bottom, 5, 95)
    points = np.array(
        [
            [top_left_x, y_top],
            [top_right_x, y_top],
            [bottom_right_x, y_bottom],
            [bottom_left_x, y_bottom],
        ],
        dtype=np.float32,
    )

    top_width = np.linalg.norm(points[1] - points[0])
    bottom_width = np.linalg.norm(points[2] - points[3])
    court_height = np.linalg.norm((points[2] + points[3]) / 2 - (points[0] + points[1]) / 2)
    if top_width < w * 0.18 or bottom_width < w * 0.28 or court_height < h * 0.35:
        return None
    return order_quad_points(points)


def auto_detect_points(video_path, sample_count=30):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_ids = np.linspace(0, max(0, frame_count - 1), sample_count, dtype=int)
    best_frame = None
    best_score = -1
    for frame_id in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
        ok, frame = cap.read()
        if not ok:
            continue
        score = court_frame_score(frame)
        if score > best_score:
            best_score = score
            best_frame = frame
    cap.release()
    if best_frame is None:
        raise RuntimeError(f"Cannot read video frames: {video_path}")

    points = estimate_points_from_lines(best_frame)
    if points is not None:
        return points, "auto_lines"
    return default_points_from_frame(best_frame), "auto_fallback"


def read_frame(video_path, frame_id=0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_id = int(np.clip(frame_id, 0, max(0, frame_count - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_id}")
    return frame


def resize_for_screen(frame, max_width=1180, max_height=760):
    h, w = frame.shape[:2]
    scale = min(max_width / max(1, w), max_height / max(1, h), 1.0)
    if scale >= 1:
        return frame.copy(), 1.0
    out = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return out, scale


def draw_selected_points(frame, points):
    out = frame.copy()
    if points:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(out, [pts], len(points) == 4, (0, 255, 255), 3)
    for i, (x, y) in enumerate(points):
        cv2.circle(out, (x, y), 8, (0, 255, 255), -1)
        cv2.circle(out, (x, y), 12, (0, 0, 0), 2)
        cv2.putText(out, POINT_LABELS[i], (x + 12, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(out, POINT_LABELS[i], (x + 12, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if len(points) < 4:
        status = f"Click {POINT_LABELS[len(points)]}"
    else:
        status = "Enter to accept"
    lines = [
        "Click order: TL -> TR -> BR -> BL",
        f"{status} | Backspace: undo | r: reset | q/Esc: cancel",
    ]
    y = 30
    for line in lines:
        cv2.putText(out, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(out, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        y += 30
    return out


def select_points(video_path, frame_id=0, max_width=1180, max_height=760):
    frame = read_frame(video_path, frame_id)
    selected = []
    scale_state = {"scale": 1.0}
    h, w = frame.shape[:2]

    def on_mouse(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN or len(selected) >= 4:
            return
        scale = max(scale_state["scale"], 1e-6)
        selected.append((int(np.clip(round(x / scale), 0, w - 1)), int(np.clip(round(y / scale), 0, h - 1))))

    cv2.namedWindow(POINT_WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(POINT_WINDOW, on_mouse)
    try:
        while True:
            canvas = draw_selected_points(frame, selected)
            display, scale = resize_for_screen(canvas, max_width, max_height)
            scale_state["scale"] = scale
            cv2.imshow(POINT_WINDOW, display)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(selected) == 4:
                return np.array(selected, dtype=np.float32)
            if key in (8, 127) and selected:
                selected.pop()
            elif key in (ord("r"), ord("R")):
                selected.clear()
            elif key in (27, ord("q"), ord("Q")):
                raise RuntimeError("Point selection cancelled")
    finally:
        cv2.destroyWindow(POINT_WINDOW)



def select_target_roi(video_path, homography, frame_id=0, max_width=1180, max_height=760):
    """
    Người dùng kéo một khung CHỈ quanh phần áo/thân của vận động viên cần theo dõi.
    Màu trong khung được dùng để phân biệt mục tiêu với vận động viên còn lại.
    """
    frame = read_frame(video_path, frame_id)
    warped = cv2.warpPerspective(frame, homography, (COURT_W, COURT_H))
    h, w = warped.shape[:2]

    state = {
        "start": None,
        "end": None,
        "dragging": False,
        "scale": 1.0,
    }

    def on_mouse(event, x, y, flags, userdata):
        scale = max(state["scale"], 1e-6)
        px = int(np.clip(round(x / scale), 0, w - 1))
        py = int(np.clip(round(y / scale), 0, h - 1))

        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"] = (px, py)
            state["end"] = (px, py)
            state["dragging"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["end"] = (px, py)
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["end"] = (px, py)
            state["dragging"] = False

    cv2.namedWindow(TARGET_WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(TARGET_WINDOW, on_mouse)

    try:
        while True:
            canvas = warped.copy()
            message1 = "Drag a rectangle ONLY around the target athlete's SHIRT / TORSO"
            message2 = "Enter: accept | r: reset | q/Esc: cancel"
            cv2.putText(canvas, message1, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
            cv2.putText(canvas, message1, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.putText(canvas, message2, (14, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
            cv2.putText(canvas, message2, (14, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

            roi = None
            if state["start"] is not None and state["end"] is not None:
                x0 = min(state["start"][0], state["end"][0])
                y0 = min(state["start"][1], state["end"][1])
                x1 = max(state["start"][0], state["end"][0])
                y1 = max(state["start"][1], state["end"][1])
                if x1 - x0 >= 8 and y1 - y0 >= 8:
                    roi = (x0, y0, x1 - x0, y1 - y0)
                    cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 255), 2)

            display, scale = resize_for_screen(canvas, max_width, max_height)
            state["scale"] = scale
            cv2.imshow(TARGET_WINDOW, display)

            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and roi is not None:
                return roi
            if key in (ord("r"), ord("R")):
                state["start"] = None
                state["end"] = None
                state["dragging"] = False
            elif key in (27, ord("q"), ord("Q")):
                raise RuntimeError("Target selection cancelled")
    finally:
        cv2.destroyWindow(TARGET_WINDOW)


def build_target_histogram(video_path, homography, roi, frame_id=0):
    """Tạo histogram Hue-Saturation từ phần áo đã chọn."""
    frame = read_frame(video_path, frame_id)
    warped = cv2.warpPerspective(frame, homography, (COURT_W, COURT_H))
    x, y, w, h = roi
    crop = warped[y:y + h, x:x + w]
    if crop.size == 0:
        raise RuntimeError("Invalid target ROI")

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Loại vùng quá xám hoặc quá tối; người dùng phải kéo sát áo để nền sân ít lọt vào.
    valid = cv2.inRange(sat, 35, 255)
    valid = cv2.bitwise_and(valid, cv2.inRange(val, 35, 255))

    if cv2.countNonZero(valid) < 20:
        valid = np.full(sat.shape, 255, dtype=np.uint8)

    hist = cv2.calcHist([hsv], [0, 1], valid, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def format_points(points):

    values = []
    for x, y in np.array(points, dtype=np.float32).reshape(4, 2):
        values.extend([str(int(round(float(x)))), str(int(round(float(y))))])
    return ",".join(values)


def side_bounds(side):
    if side == "near":
        return int(COURT_H * 0.5), COURT_H
    if side == "far":
        return 0, int(COURT_H * 0.5)
    return 0, COURT_H


class MotionSegmenter:
    def __init__(self, threshold=MOTION_THRESHOLD, rate=BACKGROUND_RATE):
        self.threshold = threshold
        self.rate = rate
        self.background = None

    def apply(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
        current = gray.astype(np.float32)
        if self.background is None:
            self.background = current
            return np.zeros_like(gray, dtype=np.uint8)

        bg_u8 = cv2.convertScaleAbs(self.background)
        diff = cv2.absdiff(gray, bg_u8)
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)

        still = mask == 0
        self.background[still] = (1.0 - self.rate) * self.background[still] + self.rate * current[still]
        return mask


class HeatmapFilter:
    def __init__(self, max_jump=HEAT_MAX_JUMP, min_confidence=HEAT_MIN_CONFIDENCE):
        self.max_jump = max_jump
        self.min_confidence = min_confidence
        self.point = None
        self.rejected = 0

    def update(self, point, confidence):
        if point is None or confidence < self.min_confidence:
            self.rejected += 1
            return None
        point = np.array(point, dtype=np.float32)
        if self.point is None:
            self.point = point
            self.rejected = 0
            return int(point[0]), int(point[1])
        jump = float(np.linalg.norm(point - self.point))
        if jump > self.max_jump and self.rejected < RECOVERY_FRAMES:
            self.rejected += 1
            return None
        self.point = point
        self.rejected = 0
        return int(point[0]), int(point[1])



def motion_mask(frame, segmenter, side):
    mask = segmenter.apply(frame)

    # Vẫn giữ ROI xanh. ROI chỉ giới hạn nửa sân cần theo dõi,
    # còn việc phân biệt hai vận động viên sẽ làm ở bước chọn mục tiêu.
    y0, y1 = side_bounds(side)
    mask[:y0, :] = 0
    mask[y1:, :] = 0

    # Nối thân - chân trước, rồi mới xóa hạt nhiễu nhỏ.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 15))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    return mask


def candidate_histogram(hsv, component_mask):
    valid = cv2.bitwise_and(component_mask, cv2.inRange(hsv[:, :, 1], 35, 255))
    valid = cv2.bitwise_and(valid, cv2.inRange(hsv[:, :, 2], 35, 255))
    if cv2.countNonZero(valid) < 12:
        return None
    hist = cv2.calcHist([hsv], [0, 1], valid, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def collect_components(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 6 or h < 14:
            continue
        aspect = h / max(1, w)
        if aspect < 0.35 or aspect > 12.0:
            continue
        component_mask = np.zeros_like(mask)
        cv2.drawContours(component_mask, [contour], -1, 255, thickness=cv2.FILLED)
        items.append({
            "contour": contour,
            "bbox": (x, y, w, h),
            "area": area,
            "mask": component_mask,
        })
    return items


def merge_target_parts(mask, main_item, items):
    """
    Sau khi áo/thân mục tiêu được chọn, nối thêm các mảnh chân/giày nằm
    ngay bên dưới và gần theo phương ngang. Không gộp vận động viên kia.
    """
    x, y, w, h = main_item["bbox"]
    center_x = x + 0.5 * w
    merged = main_item["mask"].copy()

    # Khung ngang đủ rộng để lấy hai chân nhưng không quá rộng để hút đối thủ.
    x_gate = max(42, int(0.95 * w))
    y_top = max(0, y - int(0.25 * h))
    y_bottom = min(COURT_H - 1, y + int(2.1 * h) + 100)

    for item in items:
        if item is main_item:
            continue
        ix, iy, iw, ih = item["bbox"]
        item_center_x = ix + 0.5 * iw

        overlaps_vertical = not (iy > y_bottom or iy + ih < y_top)
        aligned_x = abs(item_center_x - center_x) <= x_gate

        # Chỉ lấy mảnh nhỏ/đúng vùng để tránh gộp toàn bộ người thứ hai.
        not_too_large = item["area"] <= max(main_item["area"] * 1.20, 3500)

        if overlaps_vertical and aligned_x and not_too_large:
            merged = cv2.bitwise_or(merged, item["mask"])

    ys, xs = np.where(merged > 0)
    if len(xs) == 0:
        return main_item

    bx0, by0 = int(xs.min()), int(ys.min())
    bx1, by1 = int(xs.max()), int(ys.max())
    out = dict(main_item)
    out["mask"] = merged
    out["bbox"] = (bx0, by0, max(1, bx1 - bx0 + 1), max(1, by1 - by0 + 1))
    return out


def choose_target_player(mask, frame, target_hist, last_point=None, track_gate=DEFAULT_TRACK_GATE):
    """
    Motion mask có thể chứa cả hai VĐV. Hàm này chỉ chọn ứng viên có:
    (1) màu áo giống vùng người dùng đã chọn; và
    (2) vị trí liên tục với frame trước.
    """
    items = collect_components(mask)
    if not items:
        return None

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    best = None
    best_score = -1.0

    for item in items:
        x, y, w, h = item["bbox"]
        aspect = h / max(1, w)
        hist = candidate_histogram(hsv, item["mask"])

        if hist is None:
            color_score = 0.0
        else:
            bhatta = cv2.compareHist(target_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            color_score = float(np.clip(1.0 - bhatta, 0.0, 1.0))

        foot_guess = np.array([x + 0.5 * w, min(COURT_H - 1, y + h)], dtype=np.float32)
        shape_score = float(np.clip(aspect / 3.5, 0.0, 1.0))

        if last_point is None:
            position_score = 0.5
            score = 0.86 * color_score + 0.14 * shape_score
        else:
            distance = float(np.linalg.norm(foot_guess - last_point))
            gate = max(80.0, float(track_gate))
            position_score = float(np.exp(-0.5 * (distance / (0.60 * gate)) ** 2))

            # Không nhận một contour rất xa nếu màu cũng không phù hợp.
            if distance > gate * 1.35 and color_score < 0.55:
                continue

            score = 0.58 * color_score + 0.32 * position_score + 0.10 * shape_score

        # Nếu màu áo không giống mục tiêu, không được phép thắng chỉ vì contour lớn.
        if color_score < 0.18:
            continue

        if score > best_score:
            best_score = score
            best = dict(item)
            best["score"] = score
            best["color_score"] = color_score
            best["position_score"] = position_score

    if best is None:
        return None

    return merge_target_parts(mask, best, items)


def foot_from_candidate(mask, candidate):
    """
    Tìm điểm tiếp xúc sân đại diện cho VĐV theo lower-envelope.

    1) Chỉ xét phần dưới silhouette đã được khóa đúng VĐV.
    2) Mỗi cột x lấy pixel foreground thấp nhất.
    3) Chỉ giữ những cột gần đường sàn thấp nhất.
    4) Gom thành 1 hoặc 2 cụm bàn chân.
    5) Lấy trung điểm hai cụm làm vị trí VĐV; nếu chỉ thấy một cụm thì dùng cụm đó.

    Hàm trả thêm dữ liệu debug để nhìn được thuật toán đang lấy chân ở đâu.
    """
    x, y, w, h = candidate["bbox"]
    fallback = clamp_point(x + w // 2, y + h)

    player_mask = candidate.get("mask")
    if player_mask is None:
        player_mask = np.zeros_like(mask)
        cv2.drawContours(
            player_mask,
            [candidate["contour"]],
            -1,
            255,
            thickness=cv2.FILLED,
        )

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(COURT_W, x + w)
    y1 = min(COURT_H, y + h)
    crop = player_mask[y0:y1, x0:x1]

    empty_debug = {
        "envelope": [],
        "floor_points": [],
        "centers": [],
        "band_y": None,
    }

    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 4:
        return {
            "point": fallback,
            "box": None,
            "confidence": 0.20,
            "mode": "fallback",
            "debug": empty_debug,
        }

    # Loại phần đầu/thân trên. Chân và giày phải nằm ở phần thấp của bbox.
    bottom_start = int(np.clip(FOOT_ENVELOPE_START_RATIO * crop.shape[0], 0, crop.shape[0] - 1))
    envelope = []

    for local_x in range(crop.shape[1]):
        ys = np.flatnonzero(crop[:, local_x] > 0)
        ys = ys[ys >= bottom_start]
        if ys.size:
            envelope.append((local_x, int(ys[-1])))

    if len(envelope) < FOOT_MIN_GROUP_COLUMNS:
        return {
            "point": fallback,
            "box": None,
            "confidence": 0.28,
            "mode": "bbox_bottom",
            "debug": empty_debug,
        }

    ex = np.asarray([p[0] for p in envelope], dtype=np.int32)
    ey = np.asarray([p[1] for p in envelope], dtype=np.int32)

    # Đường sàn cục bộ lấy theo percentile cao để chống một pixel nhiễu rơi quá thấp.
    floor_y = float(np.percentile(ey, FOOT_Y_PERCENTILE))
    tolerance = max(7, int(FOOT_FLOOR_TOLERANCE_RATIO * max(1, h)))
    near_floor = ey >= floor_y - tolerance

    fx = ex[near_floor]
    fy = ey[near_floor]

    if fx.size < FOOT_MIN_GROUP_COLUMNS:
        # Không đủ điểm sát sàn: không nên ghi điểm nhiệt có độ tin cậy cao.
        return {
            "point": fallback,
            "box": None,
            "confidence": 0.36,
            "mode": "bbox_bottom",
            "debug": {
                "envelope": [(x0 + int(px), y0 + int(py)) for px, py in zip(ex, ey)],
                "floor_points": [],
                "centers": [],
                "band_y": int(y0 + floor_y),
            },
        }

    # Gom các cột sát sàn thành các nhóm liên tiếp — ứng viên giày/chân.
    order = np.argsort(fx)
    fx = fx[order]
    fy = fy[order]
    groups = []
    start_idx = 0

    for idx in range(1, len(fx)):
        if fx[idx] - fx[idx - 1] > FOOT_GROUP_GAP:
            gx = fx[start_idx:idx]
            gy = fy[start_idx:idx]
            if len(gx) >= FOOT_MIN_GROUP_COLUMNS:
                groups.append((gx, gy))
            start_idx = idx

    gx = fx[start_idx:]
    gy = fy[start_idx:]
    if len(gx) >= FOOT_MIN_GROUP_COLUMNS:
        groups.append((gx, gy))

    if not groups:
        return {
            "point": fallback,
            "box": None,
            "confidence": 0.38,
            "mode": "bbox_bottom",
            "debug": {
                "envelope": [(x0 + int(px), y0 + int(py)) for px, py in zip(ex, ey)],
                "floor_points": [(x0 + int(px), y0 + int(py)) for px, py in zip(fx, fy)],
                "centers": [],
                "band_y": int(y0 + floor_y),
            },
        }

    # Điểm mỗi nhóm: trung vị x, percentile cao y. Lọc nhóm quá rộng, thường là thân/nhiễu.
    candidates = []
    for gx, gy in groups:
        width = int(gx.max() - gx.min() + 1)
        if width > max(20, int(0.58 * max(1, w))):
            continue

        center_x = int(x0 + np.median(gx))
        center_y = int(y0 + np.percentile(gy, 85))
        depth_score = float(np.clip((np.median(gy) - (floor_y - tolerance)) / max(1, tolerance), 0.0, 1.0))
        support_score = float(np.clip(len(gx) / 12.0, 0.0, 1.0))
        quality = 0.65 * depth_score + 0.35 * support_score
        candidates.append({
            "x": center_x,
            "y": center_y,
            "width": width,
            "n": len(gx),
            "quality": quality,
        })

    if not candidates:
        return {
            "point": fallback,
            "box": None,
            "confidence": 0.38,
            "mode": "bbox_bottom",
            "debug": {
                "envelope": [(x0 + int(px), y0 + int(py)) for px, py in zip(ex, ey)],
                "floor_points": [(x0 + int(px), y0 + int(py)) for px, py in zip(fx, fy)],
                "centers": [],
                "band_y": int(y0 + floor_y),
            },
        }

    # Giữ tối đa hai nhóm tốt nhất. Nếu hai cụm gần nhau thì xem là một chân.
    candidates.sort(key=lambda item: item["quality"], reverse=True)
    selected = [candidates[0]]

    if len(candidates) > 1:
        second = next(
            (
                item for item in candidates[1:]
                if abs(item["x"] - selected[0]["x"]) >= max(8, int(0.12 * max(1, w)))
            ),
            None,
        )
        if second is not None:
            selected.append(second)

    selected.sort(key=lambda item: item["x"])

    if len(selected) == 2:
        foot_x = int(round((selected[0]["x"] + selected[1]["x"]) / 2.0))
        foot_y = max(selected[0]["y"], selected[1]["y"])
        confidence = 0.76 + 0.10 * float(np.mean([item["quality"] for item in selected]))
        mode = "two_feet"
    else:
        foot_x = selected[0]["x"]
        foot_y = selected[0]["y"]
        confidence = 0.58 + 0.15 * selected[0]["quality"]
        mode = "one_foot"

    foot_y += min(FOOT_MAX_DOWN_OFFSET, max(1, int(0.015 * h)))
    point = clamp_point(foot_x, foot_y)

    # Hộp vàng chỉ khoanh vùng sàn/giày mà thuật toán thực sự dùng.
    used_x = np.asarray([item["x"] for item in selected], dtype=np.int32)
    used_y = np.asarray([item["y"] for item in selected], dtype=np.int32)
    box_x0 = max(0, int(used_x.min()) - max(10, int(0.10 * w)))
    box_x1 = min(COURT_W - 1, int(used_x.max()) + max(10, int(0.10 * w)))
    box_y0 = max(0, int(y0 + floor_y - tolerance - 8))
    box_y1 = min(COURT_H - 1, int(used_y.max()) + FOOT_MAX_DOWN_OFFSET)
    box = (box_x0, box_y0, max(1, box_x1 - box_x0), max(1, box_y1 - box_y0))

    return {
        "point": point,
        "box": box,
        "confidence": float(np.clip(confidence, 0.0, 0.92)),
        "mode": mode,
        "debug": {
            "envelope": [(x0 + int(px), y0 + int(py)) for px, py in zip(ex, ey)],
            "floor_points": [(x0 + int(px), y0 + int(py)) for px, py in zip(fx, fy)],
            "centers": [(item["x"], item["y"]) for item in selected],
            "band_y": int(y0 + floor_y),
        },
    }

def heatmap_image(heat, base):

    if base is None:
        base = np.zeros((COURT_H, COURT_W, 3), dtype=np.uint8)

    overlay = base.copy()
    heat_only = np.zeros_like(base)

    if heat is None or float(np.max(heat)) <= 0:
        return overlay, heat_only

    blur = cv2.GaussianBlur(heat.astype(np.float32), (0, 0), HEAT_BLUR_SIGMA)
    show = blur >= HEAT_MIN_DENSITY
    if not np.any(show):
        return overlay, heat_only

    # Fixed logarithmic scale: old regions remain visible while frequent
    # positions become hotter instead of rescaling all previous positions away.
    density = np.log1p(blur / HEAT_REFERENCE_DENSITY)
    density = density / np.log1p(HEAT_LOG_MAX)
    density = np.clip(density, 0.0, 1.0)

    color_map = cv2.COLORMAP_TURBO if hasattr(cv2, "COLORMAP_TURBO") else cv2.COLORMAP_JET
    color = cv2.applyColorMap((density * 255).astype(np.uint8), color_map)
    alpha = (0.20 + density * (HEAT_MAX_ALPHA - 0.20))[..., None]

    overlay[show] = (base[show] * (1.0 - alpha[show]) + color[show] * alpha[show]).astype(np.uint8)
    heat_only[show] = color[show]
    return overlay, heat_only

def imwrite(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_id", "time_sec", "court_x", "court_y", "confidence", "mode"])
        writer.writerows(rows)



def process_video(args):
    video_path = Path(args.video)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frame = frame_count if args.max_seconds is None else min(frame_count, int(args.max_seconds * fps))

    if args.points:
        src_points = parse_points(args.points)
    elif args.select_points:
        src_points = select_points(video_path, args.point_frame, args.preview_width, args.preview_height)
        print(f"selected_points={format_points(src_points)}")
    else:
        src_points, source = auto_detect_points(video_path)
        print(f"points={source}:{format_points(src_points)}")

    homography = make_homography(src_points)

    target_hist = None
    if args.select_target:
        target_roi = select_target_roi(
            video_path, homography, args.target_frame,
            args.preview_width, args.preview_height
        )
        target_hist = build_target_histogram(
            video_path, homography, target_roi, args.target_frame
        )
        print(f"target_roi={target_roi[0]},{target_roi[1]},{target_roi[2]},{target_roi[3]}")
    else:
        print("warning=no_target_selection; tracking may switch between athletes")

    segmenter = MotionSegmenter(threshold=args.threshold)
    heat_filter = HeatmapFilter(max_jump=args.max_jump)
    heat = np.zeros((COURT_H, COURT_W), dtype=np.float32)
    base = None
    rows = []
    tracked = 0
    heat_points = 0

    writer = None
    out_dir = None
    if args.save_output:
        out_dir = Path(args.out_dir) if args.out_dir else Path("output") / video_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_dir / "final_result.avi"),
            cv2.VideoWriter_fourcc(*"XVID"),
            fps / max(1, args.step),
            (COURT_W * 2, COURT_H),
        )
        if not writer.isOpened():
            writer.release()
            writer = None
            print("warning=video_writer_unavailable")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    for frame_id in range(max_frame):
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id % args.step != 0:
            continue

        warped = cv2.warpPerspective(frame, homography, (COURT_W, COURT_H))
        if base is None:
            base = warped.copy()

        mask = motion_mask(warped, segmenter, args.side)

        if target_hist is not None:
            player = choose_target_player(
                mask, warped, target_hist,
                last_point=heat_filter.point,
                track_gate=args.track_gate
            )
        else:
            # Chỉ để tương thích khi người dùng chưa chọn mục tiêu.
            items = collect_components(mask)
            player = items[0] if items else None

        if args.debug_mask:
            debug = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

            # Màu xanh lá = silhouette VĐV được chọn; trắng = mọi chuyển động.
            if player is not None:
                debug[player["mask"] > 0] = (0, 220, 0)
                px, py, pw, ph = player["bbox"]
                cv2.rectangle(debug, (px, py), (px + pw, py + ph), (0, 200, 255), 2)

            if args.show_roi:
                ry0, ry1 = side_bounds(args.side)
                cv2.rectangle(debug, (0, ry0), (COURT_W - 1, ry1 - 1), (255, 255, 0), 2)

            display_mask, _ = resize_for_screen(debug, args.preview_width, args.preview_height)
            cv2.imshow(MASK_WINDOW, display_mask)

        overlay = warped.copy()
        if args.show_roi:
            ry0, ry1 = side_bounds(args.side)
            cv2.rectangle(overlay, (0, ry0), (COURT_W - 1, ry1 - 1), (255, 255, 0), 2)

        if player is not None:
            foot = foot_from_candidate(mask, player)
            court_x, court_y = foot["point"]
            tracked += 1

            heat_point = heat_filter.update((court_x, court_y), foot["confidence"])
            if heat_point is not None:
                cv2.circle(heat, heat_point, HEAT_RADIUS, max(0.25, foot["confidence"]), -1)
                heat_points += 1

            if foot["box"] is not None:
                bx, by, bw, bh = foot["box"]
                cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 200, 255), 2)

            x, y, w, h = player["bbox"]
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if args.debug_feet:
                # Tím: toàn bộ lower-envelope; xanh dương: các điểm sát sàn;
                # vàng: tâm từng cụm chân; đỏ: điểm đại diện đưa vào heatmap.
                for px, py in foot["debug"]["envelope"][::2]:
                    cv2.circle(overlay, (px, py), 1, (255, 0, 255), -1)
                for px, py in foot["debug"]["floor_points"]:
                    cv2.circle(overlay, (px, py), 2, (255, 150, 0), -1)
                for px, py in foot["debug"]["centers"]:
                    cv2.circle(overlay, (px, py), 6, (0, 255, 255), 2)

            cv2.circle(overlay, (court_x, court_y), 7, (0, 0, 255), -1)

            label = f"{foot['mode']} {foot['confidence']:.2f}"
            cv2.putText(overlay, label, (court_x + 10, court_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
            cv2.putText(overlay, label, (court_x + 10, court_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

            rows.append([
                frame_id, round(frame_id / fps, 3), court_x, court_y,
                round(foot["confidence"], 3), foot["mode"]
            ])

        live_heat, _ = heatmap_image(heat, base)
        result = np.hstack([overlay, live_heat])
        cv2.putText(result, "Tracking", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(result, "Tracking", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(result, "Heatmap", (COURT_W + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(result, "Heatmap", (COURT_W + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        if args.preview:
            display, _ = resize_for_screen(result, args.preview_width, args.preview_height)
            cv2.imshow(PREVIEW_WINDOW, display)

        if args.preview or args.debug_mask:
            key = cv2.waitKey(max(1, int(1000 * args.step / fps))) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break

        if writer is not None:
            writer.write(result)

    cap.release()
    if writer is not None:
        writer.release()

    if args.preview:
        cv2.destroyWindow(PREVIEW_WINDOW)
    if args.debug_mask:
        cv2.destroyWindow(MASK_WINDOW)

    if args.save_output:
        heat_img, heat_only = heatmap_image(heat, base)
        imwrite(out_dir / "heatmap.jpg", heat_img)
        imwrite(out_dir / "heatmap_only.jpg", heat_only)
        write_csv(out_dir / "positions.csv", rows)
        with (out_dir / "court_points.csv").open("w", newline="", encoding="utf-8") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow(["point", "image_x", "image_y"])
            for label, point in zip(POINT_LABELS, src_points):
                writer_csv.writerow([label, float(point[0]), float(point[1])])

    print(f"tracked_points={tracked}")
    print(f"heatmap_points={heat_points}")



def main():
    parser = argparse.ArgumentParser(description="Badminton player heatmap without ML")
    parser.add_argument("--video", required=True)
    parser.add_argument("--points", default=None, help="tlx,tly,trx,try,brx,bry,blx,bly")
    parser.add_argument("--select-points", action="store_true")
    parser.add_argument("--point-frame", type=int, default=0)
    parser.add_argument("--select-target", action="store_true",
                        help="Drag a rectangle around the target athlete's shirt / torso")
    parser.add_argument("--target-frame", type=int, default=0,
                        help="Frame used to select target shirt / torso")
    parser.add_argument("--side", choices=["near", "far", "all"], default="near")
    parser.add_argument("--show-roi", action="store_true",
                        help="Draw cyan active tracking region")
    parser.add_argument("--debug-mask", action="store_true",
                        help="Show motion mask; green = selected target")
    parser.add_argument("--debug-feet", action="store_true",
                        help="Draw lower-envelope and detected foot clusters on Tracking")
    parser.add_argument("--track-gate", type=int, default=300,
                        help="Maximum expected target movement in rectified pixels")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--threshold", type=int, default=MOTION_THRESHOLD)
    parser.add_argument("--max-jump", type=int, default=300)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--save-output", action="store_true")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--preview-width", type=int, default=1180)
    parser.add_argument("--preview-height", type=int, default=760)
    args = parser.parse_args()

    if args.step < 1:
        parser.error("--step must be >= 1")
    if args.points and args.select_points:
        parser.error("Use either --points or --select-points, not both")
    process_video(args)


if __name__ == "__main__":
    main()
