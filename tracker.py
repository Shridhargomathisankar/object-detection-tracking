import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def convert_bbox_to_z(bbox):
    """Convert bounding box [x1, y1, x2, y2] to Kalman Filter measurement state

    [x_center, y_center, area, aspect_ratio].
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    s = w * h  # scale (area)
    r = w / float(h) if h > 0 else 0.0
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x, score=None):
    """Convert Kalman Filter state [x_center, y_center, area, aspect_ratio]

    back to bounding box [x1, y1, x2, y2].
    """
    # Extract scalar values from the column vector to avoid array-comparison ValueError
    cx = x[0, 0]
    cy = x[1, 0]
    s = x[2, 0]
    r = x[3, 0]

    w = np.sqrt(s * r)
    h = s / w if w > 0 else 0.0
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0

    if score is None:
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    else:
        return np.array([x1, y1, x2, y2, score]).reshape((1, 5))


def calculate_iou(bbox_a, bbox_b):
    """Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        bbox_a (list/np.array): [x1, y1, x2, y2]
        bbox_b (list/np.array): [x1, y1, x2, y2]
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    intersection = w * h

    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


class KalmanBoxTracker:
    """Represents the internal state of individual tracked objects."""

    count = 0

    def __init__(self, bbox, class_id, label):
        """Initialize tracker with initial bounding box, class, and label."""
        # State dimension is 7: [x, y, s, r, vx, vy, vs]
        # Measurement dimension is 4: [x, y, s, r]
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # Constant velocity state transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ])

        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])

        # Initialize covariances
        self.kf.P[4:, 4:] *= 1000.0  # High uncertainty for unobserved velocities
        self.kf.P *= 10.0
        self.kf.R[2:, 2:] *= 10.0  # Scale and aspect ratio measurement noise
        self.kf.Q[-1, -1] *= 0.01  # Process noise for velocity change
        self.kf.Q[4:, 4:] *= 0.01

        # Initialize state
        self.kf.x[:4] = convert_bbox_to_z(bbox)

        # Track metadata
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1

        self.class_id = class_id
        self.label = label

        # Initialize motion trail (centroid history)
        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)
        self.centroid_history = [(cx, cy)]

        self.time_since_update = 0
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def predict(self):
        """Advance the Kalman filter state and return the predicted bounding box."""
        if (self.kf.x[6, 0] + self.kf.x[2, 0]) <= 0:
            self.kf.x[6, 0] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        bbox = convert_x_to_bbox(self.kf.x)[0]
        self.history.append(bbox)

        # Add predicted centroid to motion trail
        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)
        self.centroid_history.append((cx, cy))
        if len(self.centroid_history) > 30:
            self.centroid_history.pop(0)

        return bbox

    def update(self, bbox, class_id=None, label=None):
        """Update state vector with observed bounding box."""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

        if class_id is not None:
            self.class_id = class_id
        if label is not None:
            self.label = label

        # Correct the last predicted centroid with the actual measurement
        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)
        if len(self.centroid_history) > 0:
            self.centroid_history[-1] = (cx, cy)
        else:
            self.centroid_history.append((cx, cy))

    def get_state(self):
        """Return the current bounding box estimate."""
        return convert_x_to_bbox(self.kf.x)[0]


class SortTracker:
    """Manages active KalmanBoxTrackers and associates new detections."""

    def __init__(self, max_age=3, min_hits=2, iou_threshold=0.3):
        """Initialize the SORT tracker parameters.

        Args:
            max_age (int): Max frames to keep dead tracks alive before deletion.
            min_hits (int): Min detections required before initiating active
              tracks.
            iou_threshold (float): Minimum IoU to associate detection with
              tracker.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []

    def update(self, detections, max_skip_display=0):
        """Update trackers with new frame detections.

        Args:
            detections (list): List of dicts from YOLODetector.detect:
                               [{"box": [x1, y1, x2, y2], "conf": conf,
                               "class_id": cid, "label": lbl}, ...]
            max_skip_display (int): Maximum frames a track can go without detection updates
                                    while still being displayed (useful for frame skipping).

        Returns:
            list: List of active tracks in dict format:
                  [{"box": [x1, y1, x2, y2], "id": track_id, "class_id": cid,
                  "label": lbl}, ...]
        """
        # 1. Predict next state for all active trackers
        predicted_boxes = []
        for t in range(len(self.trackers)):
            predicted_boxes.append(self.trackers[t].predict())

        # 2. Match detections with predicted boxes using Hungarian Algorithm
        matched, unmatched_dets, unmatched_trks = self._associate_detections(
            detections, predicted_boxes
        )

        # 3. Update matched trackers
        for d_idx, t_idx in matched:
            self.trackers[t_idx].update(
                detections[d_idx]["box"],
                class_id=detections[d_idx]["class_id"],
                label=detections[d_idx]["label"],
            )

        # 4. Create new trackers for unmatched detections
        for d_idx in unmatched_dets:
            new_trk = KalmanBoxTracker(
                detections[d_idx]["box"],
                detections[d_idx]["class_id"],
                detections[d_idx]["label"],
            )
            self.trackers.append(new_trk)

        # 5. Filter active tracks and clean up old trackers
        active_tracks = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            i -= 1
            bbox = trk.get_state()

            # Output tracks that have updated recently and have sufficient history.
            # Allow predicted (non-updated) boxes to be drawn on skipped frames.
            if (trk.time_since_update <= max_skip_display) and (
                trk.hit_streak >= self.min_hits or trk.age <= self.min_hits
            ):
                active_tracks.append(
                    {
                        "box": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                        "id": trk.id,
                        "class_id": trk.class_id,
                        "label": trk.label,
                        "trail": list(trk.centroid_history),
                    }
                )

            # Remove dead tracks (exceeded max_age)
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        return active_tracks

    def get_total_count(self):
        """Get the total count of unique objects tracked so far."""
        return KalmanBoxTracker.count

    def _associate_detections(self, detections, predicted_boxes):
        """Associate detections to predicted trackers using IoU + Hungarian Matcher."""
        if len(self.trackers) == 0 or len(detections) == 0:
            return (
                np.empty((0, 2), dtype=int),
                list(range(len(detections))),
                list(range(len(self.trackers))),
            )

        # Compute cost matrix (1 - IoU)
        iou_matrix = np.zeros((len(detections), len(predicted_boxes)))
        for d, det in enumerate(detections):
            for t, pred in enumerate(predicted_boxes):
                # Class consistency check: Only match if the classes match!
                if det["class_id"] != self.trackers[t].class_id:
                    iou_matrix[d, t] = 0.0
                else:
                    iou_matrix[d, t] = calculate_iou(det["box"], pred)

        # Solve Linear Sum Assignment problem (maximize IoU <=> minimize 1 - IoU)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched_indices = []
        for r, c in zip(row_ind, col_ind):
            # Verify if matched overlap exceeds the IoU threshold
            if iou_matrix[r, c] >= self.iou_threshold:
                matched_indices.append((r, c))

        matched_indices = np.array(matched_indices)
        if len(matched_indices) == 0:
            matched_indices = np.empty((0, 2), dtype=int)

        # Find unmatched detections
        unmatched_detections = [
            d for d in range(len(detections)) if d not in matched_indices[:, 0]
        ]

        # Find unmatched trackers
        unmatched_trackers = [
            t for t in range(len(self.trackers)) if t not in matched_indices[:, 1]
        ]

        return matched_indices, unmatched_detections, unmatched_trackers
