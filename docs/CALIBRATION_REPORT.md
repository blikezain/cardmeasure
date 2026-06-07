# Camera Calibration Report

This document reports on the intrinsic camera parameters, lens distortion coefficients, and calibration methodology implemented in the XIS CV Metric Measurement Pipeline.

## Method & Parameters

Intrinsic camera calibration is completed using a checkerboard calibration target. The calibration pipeline runs chessboard corner detection, corner refinement, and calibration optimization using OpenCV.

### Checkerboard Specifications
- **Inner Corners Grid**: 9 × 7 (columns × rows)
- **Outer Grid Squares**: 10 × 8 (columns × rows)
- **Calibration Target Image Count**: 20 images
- **Corner Refinement Window**: 11 × 11 pixels

### Detection & Optimization Pipeline
1. **Chessboard Corners Detection**: Grayscale conversion of input images, followed by corner coordinates search using `cv2.findChessboardCorners`.
2. **Subpixel Interpolation**: Corner locations are refined to sub-pixel accuracy using `cv2.cornerSubPix` with an 11x11 pixel window and termination criteria of 30 iterations or 0.001 error.
3. **Parameter Optimization**: The function `cv2.calibrateCamera` solves for the intrinsic matrix $K$, radial and tangential distortion coefficients, and extrinsic parameters (rotation/translation vectors).
4. **Rectification Mapping**: Maps `map1` and `map2` are computed via `cv2.initUndistortRectifyMap` using the optimal new camera matrix from `cv2.getOptimalNewCameraMatrix` to allow O(1) undistortion remapping.

## Intrinsics & Distortion Results

### Intrinsic Camera Matrix ($K$)
The camera intrinsic matrix maps 3D points in camera coordinates to 2D pixel coordinates.

| Parameter | Symbol | Description | Value |
|---|---|---|---|
| Focal Length X | $f_x$ | Pixels along horizontal axis | [TBD] |
| Focal Length Y | $f_y$ | Pixels along vertical axis | [TBD] |
| Principal Point X | $c_x$ | Center horizontal coordinate | [TBD] |
| Principal Point Y | $c_y$ | Center vertical coordinate | [TBD] |

### Lens Distortion Coefficients
Lens distortion parameters correct for radial and tangential distortion caused by glass curvatures and sensor misalignments.

| Parameter | Coefficient | Description | Value |
|---|---|---|---|
| Radial 1 | $k_1$ | Radial distortion factor 1 | [TBD] |
| Radial 2 | $k_2$ | Radial distortion factor 2 | [TBD] |
| Tangential 1 | $p_1$ | Tangential distortion factor 1 | [TBD] |
| Tangential 2 | $p_2$ | Tangential distortion factor 2 | [TBD] |
| Radial 3 | $k_3$ | Radial distortion factor 3 | [TBD] |

### Reprojection Error
- **RMS Reprojection Error**: [TBD] pixels
- **Validation Quality Threshold**: < 0.50 px
- **Excellent Calibration Threshold**: < 0.30 px

---

## Technical Rationale: Distortion Impact on Metrology

In camera systems, light passing through spherical lenses suffers from radial and tangential distortions. Radial distortion pushes pixels outward (barrel distortion) or pulls them inward (pincushion distortion) relative to the principal point. Tangential distortion occurs because the lens assembly is not perfectly parallel to the image sensor. In metric measurements, failing to account for these distortions is catastrophic.

Because distortion bends straight lines in pixel space, distance scale factors (pixels-per-millimeter) vary non-linearly across the frame. An object placed at the periphery of a barrel-distorted lens will cover fewer pixels than the same object placed near the center, leading to severe under-measurement. By undistorting the raw image, we recover the pinhole camera projection model, ensuring that straight edges remain straight and the spatial relationship of the target is linearly mapable via homography.

## Undistortion Implementation

Rather than calculating undistortion mapping equations for every frame on-the-fly, we pre-compute the pixel transformation coordinates once during the calibration phase. 

Using `cv2.initUndistortRectifyMap`, we establish two lookup arrays, `map1` and `map2`. For each frame, we execute `cv2.remap` which retrieves pixel intensities from the original coordinates in $O(1)$ lookup complexity per pixel. This ensures high-speed preprocessing prior to running deep segmentation models.
