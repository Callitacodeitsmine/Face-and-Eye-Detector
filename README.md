# Face and Eye Detector

A Python and **OpenCV** script that uses pre-trained Haar cascades (`haarcascade_frontalface_default.xml` and `haarcascade_eye.xml`) to detect frontal faces and eyes in live webcam video or a video file.

## Result

<div align="center">
<img src="runs/Result/images.jpg" width="175">
  <img src="runs/Result/images_detected.jpg" width="175">
  <img src="runs/Result/images_eye_1.jpg" width="175">
  <img src="runs/Result/images_eye_2.jpg" width="175">
  <img src="runs/Result/images_face_1.jpg" width="175">
</div>

## Features
- **Face & Eye Bounding Boxes:** Draws blue rectangles around detected faces and green rectangles around eyes inside each face region.
- **Configurable Video Source:** Supports a default/secondary camera index (`0`, `1`, ...) or a video file path via `VIDEO_SOURCE`.
- **Safe Initialization & Cleanup:** Checks cascade loading and video stream status, and closes windows/cameras cleanly when pressing `q` or reaching the end of a video.

## Prerequisites
- **Python 3.8+**
- **OpenCV (`opencv-python`)**:
  ```bash
  pip install opencv-python
