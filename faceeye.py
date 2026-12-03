from typing import Union
import cv2


def load_cascade(xml_filename: str) -> cv2.CascadeClassifier:
    """Load an OpenCV Haar cascade XML classifier and verify it is non-empty."""
    cascade_path = cv2.data.haarcascades + xml_filename
    classifier = cv2.CascadeClassifier(cascade_path)
    if classifier.empty():
        raise RuntimeError(
            f"Failed to load Haar cascade '{xml_filename}' from '{cascade_path}'. "
            "Check your OpenCV installation."
        )
    return classifier


def run_face_eye_detection(
    video_source: Union[int, str] = 0,
    window_name: str = "Face and Eye Detection",
) -> None:
    """Detect faces and eyes in real time from a webcam or video file."""
    face_detect = load_cascade("haarcascade_frontalface_default.xml")
    eye_detect = load_cascade("haarcascade_eye.xml")

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source '{video_source}'. "
            "Update 'VIDEO_SOURCE' to a valid camera index (e.g., 0, 1) or video file path (e.g., 'your_video.mp4')."
        )

    print(f"Running face & eye detection on '{video_source}'. Press 'q' in the window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("End of stream or unable to read frame. Exiting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detect.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

                roi_gray = gray[y : y + h, x : x + w]
                roi_color = frame[y : y + h, x : x + w]

                eyes = eye_detect.detectMultiScale(roi_gray, scaleFactor=1.3, minNeighbors=5)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

            cv2.imshow(window_name, frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Set VIDEO_SOURCE to 0 for default webcam, or enter a video file path (e.g., "your_video.mp4").
    VIDEO_SOURCE = 0
    run_face_eye_detection(video_source=VIDEO_SOURCE, window_name="Face and Eye Detection")
