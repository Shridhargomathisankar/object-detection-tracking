import cv2
import numpy as np

# Pre-defined palette of highly visible BGR colors for persistent track visual styling
COLOR_PALETTE = [
    (0, 255, 0),  # Green
    (255, 120, 0),  # Bright Cyan-Blue
    (0, 0, 255),  # Red
    (0, 255, 255),  # Yellow
    (255, 0, 255),  # Magenta
    (255, 255, 0),  # Cyan
    (0, 128, 255),  # Orange
    (128, 0, 255),  # Purple
    (255, 0, 128),  # Pink
    (128, 255, 0),  # Lime
]


def get_track_color(track_id):
    """Retrieve a consistent, vibrant color for a given track ID."""
    return COLOR_PALETTE[int(track_id) % len(COLOR_PALETTE)]


def draw_corner_rect(frame, bbox, color, thickness=2, length=15):
    """Draw a high-tech bounding box with highlighted corners."""
    x1, y1, x2, y2 = bbox

    # 1. Draw thin background box border
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    # 2. Draw thick bracket corners
    # Limit line length to not exceed half the width/height
    line_len = min(length, int((x2 - x1) / 2), int((y2 - y1) / 2))
    if line_len <= 0:
        return

    # Top-Left Corner
    cv2.line(frame, (x1, y1), (x1 + line_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + line_len), color, thickness)

    # Top-Right Corner
    cv2.line(frame, (x2, y1), (x2 - line_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + line_len), color, thickness)

    # Bottom-Left Corner
    cv2.line(frame, (x1, y2), (x1 + line_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - line_len), color, thickness)

    # Bottom-Right Corner
    cv2.line(frame, (x2, y2), (x2 - line_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - line_len), color, thickness)


def draw_tracks(frame, tracks):
    """Draw bounding boxes, center dots, and motion trails for active tracks."""
    for trk in tracks:
        x1, y1, x2, y2 = trk["box"]
        track_id = trk["id"]
        label = trk["label"]
        trail = trk.get("trail", [])

        # Get color specific to this object ID
        color = get_track_color(track_id)

        # 1. Draw motion trail (older points are thinner, newer are thicker)
        if len(trail) > 1:
            for j in range(1, len(trail)):
                thickness = int(1 + (j / len(trail)) * 3)
                cv2.line(frame, trail[j - 1], trail[j], color, thickness)

        # 2. Draw aesthetic corner bounding box
        draw_corner_rect(frame, (x1, y1, x2, y2), color, thickness=2, length=15)

        # 3. Draw a filled circle at the center of the box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        cv2.circle(frame, (cx, cy), 4, color, -1)

        # 4. Draw labels with filled background
        text = f"{label} ID: {track_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        text_thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(
            text, font, font_scale, text_thickness
        )

        label_y1 = max(y1 - text_h - 8, 0)
        label_y2 = label_y1 + text_h + 8

        # Background tag rectangle
        cv2.rectangle(
            frame, (x1, label_y1), (x1 + text_w + 8, label_y2), color, -1
        )
        # Black text overlay for strong contrast
        cv2.putText(
            frame,
            text,
            (x1 + 4, label_y2 - 4),
            font,
            font_scale,
            (0, 0, 0),
            text_thickness,
            cv2.LINE_AA,
        )

    return frame


def draw_hud(frame, fps, active_count, total_count, model_name, conf_thresh):
    """Draw a semi-transparent Glassmorphic HUD overlay panel in the top-left corner."""
    h, w, _ = frame.shape

    # HUD Dimensions
    hud_w = 230
    hud_h = 135

    # Safe check: only draw if the frame is large enough
    if w < hud_w + 20 or h < hud_h + 20:
        return frame

    # 1. Slice Region of Interest (ROI) and blend with a dark color for transparency
    sub_img = frame[10 : 10 + hud_h, 10 : 10 + hud_w]
    rect = np.zeros_like(sub_img)
    rect[:] = (18, 18, 18)  # Deep Charcoal Grey
    cv2.addWeighted(rect, 0.75, sub_img, 0.25, 0, sub_img)

    # 2. Draw border
    cv2.rectangle(frame, (10, 10), (10 + hud_w, 10 + hud_h), (80, 80, 80), 1)

    # 3. Draw text details inside HUD
    font = cv2.FONT_HERSHEY_SIMPLEX
    color_green = (0, 255, 0)
    color_white = (255, 255, 255)
    color_gray = (180, 180, 180)

    # Header
    cv2.putText(
        frame,
        "COMPUTER VISION HUD",
        (20, 30),
        font,
        0.5,
        color_green,
        1,
        cv2.LINE_AA,
    )
    cv2.line(frame, (20, 35), (230, 35), (80, 80, 80), 1)

    # Stats
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 55),
        font,
        0.45,
        color_white,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Active Tracks: {active_count}",
        (20, 75),
        font,
        0.45,
        color_white,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Total Logged: {total_count}",
        (20, 95),
        font,
        0.45,
        color_white,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Model: {model_name} (conf={conf_thresh:.2f})",
        (20, 115),
        font,
        0.4,
        color_gray,
        1,
        cv2.LINE_AA,
    )

    # Subtle control tip outside HUD
    cv2.putText(
        frame,
        "Press [Q] to Exit",
        (10, h - 15),
        font,
        0.5,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )

    return frame
