import argparse
import sys
import time
import cv2

# Import custom modules
from camera import get_capture_device
from detector import YOLODetector
from tracker import SortTracker
from utils import draw_hud, draw_tracks


def parse_arguments():
    """Parse command line arguments for the video source, YOLO model, and SORT tracker parameters."""
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection and Tracking using YOLOv8 & SORT"
    )
    # Source & Model Parameters
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Path to video file or webcam index (default: '0' for primary webcam)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 weights file (default: yolov8n.pt, alternatives: yolov8s.pt, yolov8m.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="YOLOv8 confidence threshold (default: 0.5)",
    )

    # SORT Tracker Parameters
    parser.add_argument(
        "--max-age",
        type=int,
        default=5,
        help="Maximum frames to keep a dead track alive (default: 5)",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Minimum consecutive detections to start tracking (default: 3)",
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=0.3,
        help="Intersection-over-Union matching threshold (default: 0.3)",
    )

    # Performance Optimization Parameters
    parser.add_argument(
        "--img-sz",
        type=int,
        default=640,
        help="YOLOv8 input frame resolution resize width (default: 640, lower like 320/416 speeds up CPU)",
    )
    parser.add_argument(
        "--detect-interval",
        type=int,
        default=1,
        help="Run YOLO detection every N frames. 1=every frame, 2=every 2nd frame (speeds up CPU)",
    )

    return parser.parse_args()


def main():
    # Parse arguments
    args = parse_arguments()

    # Determine source type: numeric for webcam, string for video path
    source = args.source
    if source.isdigit():
        source = int(source)

    # Initialize video capture using the threaded camera factory
    print(f"[INFO] Initializing video source: {source}")
    cap = get_capture_device(source)

    if not cap.isOpened():
        print(
            f"[ERROR] Could not open video source: {source}", file=sys.stderr
        )
        print(
            "[ERROR] If using a webcam, check if it's plugged in or used by another application.",
            file=sys.stderr,
        )
        print(
            "[ERROR] If using a video file, check if the path is correct.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Initialize YOLOv8 Detector with custom image resolution
    try:
        detector = YOLODetector(
            model_name=args.model, conf_threshold=args.conf, imgsz=args.img_sz
        )
    except Exception as e:
        print(f"[ERROR] Failed to load YOLOv8 model: {e}", file=sys.stderr)
        cap.release()
        sys.exit(1)

    # Initialize SORT Tracker
    tracker = SortTracker(
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_thresh,
    )

    # Retrieve and print frame properties
    width = int(cap.get(3))  # cv2.CAP_PROP_FRAME_WIDTH
    height = int(cap.get(4))  # cv2.CAP_PROP_FRAME_HEIGHT
    fps_source = cap.get(5)  # cv2.CAP_PROP_FPS
    print(f"[INFO] Source Dimensions: {width}x{height}")
    print(f"[INFO] Source FPS: {fps_source}")
    print(f"[INFO] Model: {args.model} | Input Img Size: {args.img_sz}")
    print(f"[INFO] Run detection every: {args.detect_interval} frame(s)")
    print("[INFO] Starting object tracking loop. Press 'q' to quit...")

    # Variables for performance metrics
    prev_time = time.time()
    frame_count = 0

    cv2.namedWindow("Output", cv2.WINDOW_NORMAL)

    # Main processing loop
    while True:
        ret, frame = cap.read()

        # Check if frame was read successfully
        if not ret:
            print(
                "[INFO] End of video stream or failed to fetch frame. Exiting loop."
            )
            break

        frame_count += 1

        # 1. Determine if we run detection on this frame
        # If detect_interval is 2, we run detection on frame_count = 2, 4, 6, etc.
        # Otherwise we skip detection and rely on Kalman Filter state predictions.
        run_detection = (frame_count % args.detect_interval) == 0

        if run_detection:
            # Detect objects using YOLOv8
            detections = detector.detect(frame)
            # Update trackers using actual detections
            # Let tracker know the max frames it can output predictions without updates
            tracks = tracker.update(
                detections, max_skip_display=args.detect_interval - 1
            )
        else:
            # Skip detection: Feed empty detections to SORT.
            # SORT will predict box positions for active tracks.
            tracks = tracker.update(
                [], max_skip_display=args.detect_interval - 1
            )

        # 2. Draw tracks on the original full-size frame
        frame = draw_tracks(frame, tracks)

        # 3. Calculate execution FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time

        # 4. Draw Glassmorphic Telemetry HUD overlay
        model_display_name = (
            f"{args.model.split('.')[0]}@{args.img_sz}"
            if args.detect_interval == 1
            else f"{args.model.split('.')[0]}@{args.img_sz} (skip {args.detect_interval - 1})"
        )
        frame = draw_hud(
            frame,
            fps,
            active_count=len(tracks),
            total_count=tracker.get_total_count(),
            model_name=model_display_name,
            conf_thresh=args.conf,
        )

        # Display the frame in a window
        # frame = cv2.resize(frame, (1280, 720))
        cv2.imshow("Output", frame)

        # Listen for key press: wait 1ms, mask with 0xFF for cross-platform safety
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] 'q' key pressed. Stopping capture...")
            break

    # Release resources and clean up
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Resources released successfully. Program terminated.")


if __name__ == "__main__":
    main()
