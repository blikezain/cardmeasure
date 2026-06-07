# Measurement Methodology & Accuracy Report

This document reports on the metrology pipeline, planar homography theory, accuracy validation results, and system limitations.

## Methodology

The pipeline follows a 7-step process to perform non-contact dimension measurements:

1. **Undistort Frame**: Applies the pre-computed camera calibration lookup maps `map1` and `map2` to undistort the input image via `cv2.remap` in $O(1)$ complexity.
2. **Detect Reference Marker**: Detects the ArUco marker ID 0 using `cv2.aruco.ArucoDetector` to obtain its 2D pixel coordinates.
3. **Compute Homography ($H$)**: Computes the 3x3 planar homography matrix $H$ by mapping the detected pixel corners to the reference world coordinates of the marker ($29.97 \times 29.97$ mm).
4. **Segment Target Object**: Runs the DeepLabV3+ model on the preprocessed image, thresholding output probabilities at 0.5 to produce a binary segmentation mask.
5. **Extract Pixel Contour**: Resizes the mask back to the original image resolution, detects edges via `cv2.findContours`, and fits a rotated bounding box (`cv2.minAreaRect`).
6. **Project to Millimeters**: Transforms the 4 corners of the fitted bounding box through the homography $H$ using `cv2.perspectiveTransform`.
7. **Calculate Metrics**: Computes Euclidean side lengths from the transformed box coordinates, groups them, and determines the width and height (landscape CR-80).

---

## Technical Rationale: Homography vs. Scalar Ratio

Many basic computer vision systems estimate dimensions using a single scalar ratio, such as pixels-per-millimeter ($\text{px/mm}$). This approach assumes that:
1. The camera sensor plane is perfectly parallel to the object plane.
2. The distance between the camera and the object is constant across the entire frame.
3. The lens exhibits zero perspective distortion (orthogonal projection).

In real-world applications, these assumptions are violated. Any camera tilt introduces perspective distortion, causing objects closer to the camera to cover more pixels than those further away.

Using a full $3 \times 3$ planar homography ($H$) addresses these issues:
$$\begin{bmatrix} x_{\text{world}} \\ y_{\text{world}} \\ 1 \end{bmatrix} \sim H \begin{bmatrix} x_{\text{pixel}} \\ y_{\text{pixel}} \\ 1 \end{bmatrix}$$
Homography maps coordinates between two planes in a 3D projective space. By anchoring $H$ using the corners of a known reference object (the ArUco marker), we establish a mapping that accounts for translation, rotation, scaling, shear, and perspective tilt. Any point on the card plane can be transformed to the real-world metric space, allowing accurate measurements regardless of camera tilt or perspective shifts.

## Metrology Verification Table

The accuracy of the measurement pipeline is evaluated on the 9 held-out test split images.

| Image Filename | Ground-Truth Width | Ground-Truth Height | Predicted Width | Predicted Height | Width Error (mm) | Height Error (mm) | Width Error (%) | Height Error (%) | Confidence |
|---|---|---|---|---|---|---|---|---|---|
| `20260606_145158.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_145225.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_145248.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_145320.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_145619.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_145705.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_145740.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_150827.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |
| `20260606_150919.jpg` | 85.60 mm | 53.98 mm | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |

*Note: These columns will be populated by running `train.py`, which generates `outputs/accuracy_table.csv`.*

### Error Metrics Summary
- **Mean Absolute Error (MAE)**:
  - Width: [TBD] mm
  - Height: [TBD] mm
- **Mean Percentage Error (MPE)**:
  - Width: [TBD] %
  - Height: [TBD] %
- **Mean Absolute Percentage Error (MAPE)**:
  - Width: [TBD] %
  - Height: [TBD] %

## Confidence Score Definition

The measurement confidence score measures the quality of the segmentation mask. It is defined as the mean sigmoid probability over all foreground pixels:
$$\text{Confidence} = \frac{1}{|M|} \sum_{(x,y) \in M} \sigma(\text{logits}(x,y))$$
where $M = \{(x,y) \mid \sigma(\text{logits}(x,y)) \ge 0.5\}$ is the set of segmented foreground pixel coordinates, and $\sigma$ is the sigmoid activation function. A score close to 1.0 indicates high network confidence across the target area, while lower scores signal edge ambiguity, occlusion, or bad contrast.

## System Limitations

1. **Coplanar Requirement**: The homography model assumes that both the reference marker and the card are located on the same physical plane. Any height difference (e.g., if the card is stacked or raised) introduces parallax error, skewing the measurements.
2. **ArUco Occlusion**: If the reference ArUco marker is partially or fully occluded, or if lighting is too low to detect the marker corners, the planar mapping cannot be anchored, and the pipeline terminates with a detection error.
3. **Card-Background Contrast**: The DeepLabV3+ model relies on distinct edge features. If a target card has similar colors or textures to the background surface, edge boundaries may blur, leading to segmentation leakage and dimension inaccuracies.
4. **Resolution Limits**: The segmentation network runs on a downscaled 512x512 grid. If the card covers a small portion of the input frame, downscaling decreases edge spatial resolution, increasing the error margins in the final measurement.
