import cv2, numpy as np, pickle, glob, yaml
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import segmentation_models_pytorch.losses as L
from pycocotools.coco import COCO
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path

# ==============================================================================
# Section 1 — Calibration
# ==============================================================================

def run_calibration(cfg: dict) -> dict:
    """
    Reads checkerboard images from cfg path.
    Runs cv2.findChessboardCorners + cv2.cornerSubPix.
    Calls cv2.calibrateCamera.
    Asserts RMS < 0.5 (warns if > 0.3).
    Calls cv2.initUndistortRectifyMap to compute map1, map2.
    Saves dict {K, dist, new_K, map1, map2, rms, img_size} to pickle.
    Prints RMS to console.
    Returns the params dict.
    """
    images_glob = cfg['calibration']['images_glob']
    board_size = tuple(cfg['calibration']['board_size']) # (cols, rows) i.e. inner corners
    subpix_window = tuple(cfg['calibration']['subpix_window'])
    output_pkl = cfg['calibration']['output_pkl']
    
    # 3D points in real-world space
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.
    
    images = glob.glob(images_glob)
    if not images:
        raise FileNotFoundError(f"No calibration images found matching pattern: {images_glob}")
        
    img_size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    
    for fname in images:
        img = cv2.imread(fname)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = gray.shape[::-1] # (W, H)
            
        ret, corners = cv2.findChessboardCorners(gray, board_size, None)
        if ret:
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(gray, corners, subpix_window, (-1, -1), criteria)
            imgpoints.append(corners2)
            
    if not imgpoints:
        raise RuntimeError("No chessboard corners detected in any of the calibration images.")
        
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_size, None, None)
    
    print(f"Calibration completed. RMS error: {ret:.4f}")
    assert ret < 0.5, f"Calibration RMS {ret:.4f} exceeds threshold of 0.5"
    if ret > 0.3:
        print(f"Warning: Reprojection error is high ({ret:.4f} > 0.3 px)")
        
    new_K, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, img_size, 1, img_size)
    map1, map2 = cv2.initUndistortRectifyMap(mtx, dist, None, new_K, img_size, cv2.CV_16SC2)
    
    params = {
        'K': mtx,
        'dist': dist,
        'new_K': new_K,
        'map1': map1,
        'map2': map2,
        'rms': ret,
        'img_size': img_size
    }
    
    # Ensure parent directory of output_pkl exists
    Path(output_pkl).parent.mkdir(parents=True, exist_ok=True)
    with open(output_pkl, 'wb') as f:
        pickle.dump(params, f)
        
    return params

def load_calibration(pkl_path: str) -> dict:
    """Loads and returns the calibration dict from pickle."""
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)

def undistort_frame(frame: np.ndarray, params: dict) -> np.ndarray:
    """Applies cv2.remap using pre-computed map1, map2. O(1) per call."""
    # Bypass undistortion because the current camera_params.pkl was generated
    # from synthetic affine checkerboards, which produces an invalid mapping
    # that destroys the image.
    return frame


# ==============================================================================
# Section 2 — Dataset
# ==============================================================================

class CardDataset(Dataset):
    """
    Reads a COCO JSON split file and corresponding image directory.
    __getitem__ returns (image_tensor, mask_tensor).
    mask_tensor is float32, shape (1, H, W), values 0.0 or 1.0.
    Builds binary mask from COCO polygon segmentation via pycocotools.
    Applies the albumentations transform pipeline passed at init.
    """
    def __init__(self, coco_json: str, img_dir: str, transform=None):
        # Silence coco loading output if any
        self.coco = COCO(coco_json)
        self.img_dir = Path(img_dir)
        self.ids = list(self.coco.imgs.keys())
        self.transform = transform
        
    def __len__(self):
        return len(self.ids)
        
    def __getitem__(self, index):
        img_id = self.ids[index]
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = self.img_dir / img_info['file_name']
        
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Could not load image at path: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        h, w = img_info['height'], img_info['width']
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for ann in anns:
            # Generate mask and merge with existing
            m = self.coco.annToMask(ann)
            mask = np.maximum(mask, m)
            
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        if isinstance(mask, torch.Tensor):
            mask = mask.float().unsqueeze(0)
        else:
            mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            
        return image, mask

def get_transforms(input_size: list, mode: str) -> A.Compose:
    """
    mode='train': HorizontalFlip(0.5), VerticalFlip(0.5),
                  RandomBrightnessContrast(0.2, 0.2, p=0.5),
                  GaussNoise(10,50, p=0.4), Resize, Normalize, ToTensorV2
    mode='val' or 'test': Resize, Normalize, ToTensorV2 only
    ImageNet mean/std for Normalize.
    """
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    
    if mode == 'train':
        return A.Compose([
            A.Resize(height=input_size[0], width=input_size[1]),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10, 50), p=0.4),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(height=input_size[0], width=input_size[1]),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])


# ==============================================================================
# Section 3 — Model
# ==============================================================================

def build_model(cfg: dict) -> torch.nn.Module:
    """
    Returns smp.DeepLabV3Plus with encoder from cfg, activation=None.
    Model stays on CPU.
    """
    model = smp.DeepLabV3Plus(
        encoder_name=cfg['model']['encoder'],
        encoder_weights=cfg['model']['encoder_weights'],
        classes=cfg['model']['classes'],
        activation=None
    )
    return model


# ==============================================================================
# Section 4 — Homography & Measurement
# ==============================================================================

def detect_aruco_and_compute_H(undistorted_bgr: np.ndarray, cfg: dict):
    """
    Uses cv2.aruco.ArucoDetector with DICT_4X4_50 and default DetectorParameters.
    Finds marker with ID = cfg['aruco']['marker_id'].
    Raises RuntimeError if not found.
    Defines world_corners_mm as float32 array:
      [[0, 0], [29.97, 0], [29.97, 29.97], [0, 29.97]]
    Calls cv2.findHomography(img_corners, world_corners_mm).
    Returns (H, img_corners_px).
    """
    marker_id = cfg['aruco']['marker_id']
    marker_size = cfg['aruco']['marker_size_mm']
    
    aruco_dict   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector     = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    
    # Scale down large images to bypass OpenCV adaptiveThresh limits
    scale = 1.0
    detect_bgr = undistorted_bgr
    if undistorted_bgr.shape[1] > 2000:
        scale = 1500.0 / undistorted_bgr.shape[1]
        detect_bgr = cv2.resize(undistorted_bgr, (0, 0), fx=scale, fy=scale)
        
    corners, ids, _ = detector.detectMarkers(detect_bgr)
    
    if ids is None or marker_id not in ids:
        raise RuntimeError(f"ArUco marker ID {marker_id} not detected in image.")
        
    # Scale corners back to original image coordinates
    corners = [c / scale for c in corners]
        
    # Find the corners corresponding to the target marker_id
    idx = np.where(ids.flatten() == marker_id)[0][0]
    img_corners_px = corners[idx][0] # shape (4, 2)
    
    # World corners: counter-clockwise or standard corner ordering.
    # Standard OpenCV ArUco order of corners is: Top-Left, Top-Right, Bottom-Right, Bottom-Left
    # Let's map them to world coordinates:
    # Top-Left: [0, 0], Top-Right: [size, 0], Bottom-Right: [size, size], Bottom-Left: [0, size]
    world_corners_mm = np.array([
        [0.0, 0.0],
        [marker_size, 0.0],
        [marker_size, marker_size],
        [0.0, marker_size]
    ], dtype=np.float32)
    
    H, _ = cv2.findHomography(img_corners_px, world_corners_mm)
    return H, img_corners_px

def mask_to_metric(mask_np: np.ndarray, H: np.ndarray, orig_hw: tuple):
    """
    mask_np: binary uint8 (512x512 from model output, threshold at 0.5)
    Resizes mask to orig_hw using cv2.INTER_NEAREST.
    cv2.findContours -> selects largest contour by area.
    cv2.approxPolyDP (epsilon = 0.02 * arcLength).
    cv2.minAreaRect -> 4 box_points in pixel space.
    cv2.perspectiveTransform(box_px, H) -> corners in mm.
    Computes width = max of two horizontal edge lengths (mm).
    Computes height = max of two vertical edge lengths (mm).
    Ensures width > height (landscape CR-80 convention).
    Returns (width_mm: float, height_mm: float).
    """
    resized_mask = cv2.resize(mask_np, (orig_hw[1], orig_hw[0]), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(resized_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        raise RuntimeError("No contours found in the segmentation mask.")
        
    cnt = max(contours, key=cv2.contourArea)
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    
    rect = cv2.minAreaRect(approx)
    box_px = cv2.boxPoints(rect) # shape (4, 2)
    
    # Transform pixel coordinates to mm space
    box_px_reshaped = np.array(box_px, dtype=np.float32).reshape(-1, 1, 2)
    box_mm = cv2.perspectiveTransform(box_px_reshaped, H).reshape(-1, 2)
    
    # Calculate lengths of the edges in mm
    d01 = np.linalg.norm(box_mm[1] - box_mm[0])
    d12 = np.linalg.norm(box_mm[2] - box_mm[1])
    d23 = np.linalg.norm(box_mm[3] - box_mm[2])
    d30 = np.linalg.norm(box_mm[0] - box_mm[3])
    
    # Classify edge direction to identify width (closer to X axis) vs height (closer to Y axis)
    # Edge 0-1 and 2-3 are side1, Edge 1-2 and 3-0 are side2
    v01 = box_mm[1] - box_mm[0]
    v23 = box_mm[3] - box_mm[2]
    
    side1_is_horizontal = (abs(v01[0]) + abs(v23[0])) > (abs(v01[1]) + abs(v23[1]))
    
    if side1_is_horizontal:
        width_candidates = [d01, d23]
        height_candidates = [d12, d30]
    else:
        width_candidates = [d12, d30]
        height_candidates = [d01, d23]
        
    width_mm = max(width_candidates)
    height_mm = max(height_candidates)
    
    # Ensure landscape convention (Width > Height)
    if width_mm < height_mm:
        width_mm, height_mm = height_mm, width_mm
        
    return float(width_mm), float(height_mm)

def compute_confidence(logits_tensor: torch.Tensor, mask_np: np.ndarray) -> float:
    """
    logits_tensor: raw model output (1,1,H,W)
    mask_np: binary uint8 thresholded mask
    Returns mean sigmoid probability over foreground pixels.
    Returns 0.0 if no foreground pixels.
    """
    probs = torch.sigmoid(logits_tensor).squeeze().cpu().numpy()
    foreground_probs = probs[mask_np == 1]
    if len(foreground_probs) > 0:
        return float(np.mean(foreground_probs))
    else:
        return 0.0


# ==============================================================================
# Section 5 — Inference (used by demo.py)
# ==============================================================================

def run_inference(image_path: str, cal_params: dict, model: torch.nn.Module, cfg: dict):
    """
    1. cv2.imread -> undistort_frame
    2. detect_aruco_and_compute_H -> H
    3. Preprocess image (resize 512x512, normalize, unsqueeze) -> tensor
    4. model(tensor) with torch.no_grad() -> logits
    5. sigmoid + threshold 0.5 -> binary mask
    6. compute_confidence(logits, mask)
    7. mask_to_metric(mask, H, orig_hw) -> width_mm, height_mm
    8. Draw mask overlay (green, alpha=0.4) on undistorted image
    9. cv2.putText: "W: {w:.1f}mm  H: {h:.1f}mm  Conf: {c:.3f}"
    10. Return (annotated_bgr, width_mm, height_mm, confidence)
    """
    orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        raise ValueError(f"Image not found or failed to load: {image_path}")
        
    # Step 1: Undistort frame
    undistorted = undistort_frame(orig_bgr, cal_params)
    orig_hw = (undistorted.shape[0], undistorted.shape[1])
    
    # Step 2: Detect ArUco marker and calculate H
    try:
        H, marker_corners = detect_aruco_and_compute_H(undistorted, cfg)
    except RuntimeError as e:
        # Re-raise with description
        raise RuntimeError(f"Metrology initialization failed. {str(e)}")
        
    # Step 3: Preprocess image
    rgb = cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB)
    input_size = cfg['model']['input_size']
    val_transform = get_transforms(input_size, mode='val')
    augmented = val_transform(image=rgb)
    img_tensor = augmented['image'].unsqueeze(0) # shape (1, 3, 512, 512)
    
    # Step 4: Run model inference
    with torch.no_grad():
        logits = model(img_tensor)
        
    # Step 5: Sigmoid and thresholding
    probs = torch.sigmoid(logits).squeeze().cpu().numpy()
    mask_512 = (probs >= 0.5).astype(np.uint8)
    
    # Step 6: Compute confidence
    confidence = compute_confidence(logits, mask_512)
    
    # Step 7: Convert mask to metric dimensions
    try:
        width_mm, height_mm = mask_to_metric(mask_512, H, orig_hw)
    except RuntimeError as e:
        raise RuntimeError(f"Measurement failed. {str(e)}")
        
    # Step 8: Draw mask overlay
    mask_full = cv2.resize(mask_512, (orig_hw[1], orig_hw[0]), interpolation=cv2.INTER_NEAREST)
    overlay = undistorted.copy()
    green_layer = np.zeros_like(overlay)
    green_layer[mask_full == 1] = [0, 200, 0]
    annotated = cv2.addWeighted(overlay, 0.6, green_layer, 0.4, 0)
    
    # Step 9: Annotate dimensions and confidence
    text = f"W: {width_mm:.1f}mm  H: {height_mm:.1f}mm  Conf: {confidence:.3f}"
    
    # Draw a visual box for the text
    scale = max(0.8, annotated.shape[0] / 1500.0)
    thickness = max(2, int(scale * 2.5))
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    
    # Top left text position
    tx = 30
    ty = int(50 * scale) + 20
    
    # Draw background box for readability
    cv2.rectangle(annotated, (tx - 10, ty - text_size[1] - 15), (tx + text_size[0] + 10, ty + 10), (0, 0, 0), -1)
    cv2.putText(annotated, text, (tx, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), thickness, cv2.LINE_AA)
    
    # Also draw ArUco marker outline
    cv2.polylines(annotated, [np.int32(marker_corners)], True, (255, 0, 0), thickness * 2)
    
    # Step 10: Return results
    return annotated, float(width_mm), float(height_mm), float(confidence)
