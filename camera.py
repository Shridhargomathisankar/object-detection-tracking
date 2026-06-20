import threading
import time
import cv2


class ThreadedVideoCapture:
    """Asynchronous video capture class that reads frames in a background thread.

    Optimized for webcams to eliminate frame-blocking latency.
    """

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(3, 640)
        self.cap.set(4, 480)
        self.ret, self.frame = self.cap.read()
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                with self.lock:
                    self.ret = False
                self.running = False
                break
            with self.lock:
                self.ret = ret
                self.frame = frame
            # Yield CPU execution to other threads
            time.sleep(0.001)

    def read(self):
        """Read the latest frame from memory buffer."""
        with self.lock:
            # Return a copy of the frame to avoid drawing conflicts across threads
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return self.ret, None

    def isOpened(self):
        """Check if camera is opened successfully."""
        return self.cap.isOpened()

    def get(self, prop_id):
        """Get properties of the video source."""
        return self.cap.get(prop_id)

    def release(self):
        """Clean up thread and release video resource."""
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


def get_capture_device(source):
    """Factory function to choose between threaded webcam capture or standard

    synchronous video file capture.
    """
    if isinstance(source, int):
        print("[INFO] Using Asynchronous Threaded Capture for webcam.")
        return ThreadedVideoCapture(source)
    else:
        print("[INFO] Using Standard Synchronous Capture for video file.")
        return cv2.VideoCapture(source)
