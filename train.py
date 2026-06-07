import os
import json
import shutil
import random
import glob
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import segmentation_models_pytorch.losses as L

# Import functions from pipeline
from pipeline import (
    run_calibration,
    load_calibration,
    CardDataset,
    get_transforms,
    build_model,
    run_inference
)

def generate_synthetic_calibration_images(cfg):
    """
    Generates 20 synthetic checkerboard images if they do not exist
    to ensure calibration runs successfully out-of-the-box.
    """
    import cv2
    images_glob = cfg['calibration']['images_glob']
    target_dir = os.path.dirname(images_glob)
    os.makedirs(target_dir, exist_ok=True)
    
    board_size = cfg['calibration']['board_size'] # [9, 7]
    cols, rows = board_size[0] + 1, board_size[1] + 1 # 10, 8
    square_size = 80
    width = cols * square_size
    height = rows * square_size
    
    # Base checkerboard pattern
    base_board = np.ones((height, width), dtype=np.uint8) * 255
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 1:
                base_board[r*square_size:(r+1)*square_size, c*square_size:(c+1)*square_size] = 0
                
    board_pad = cv2.copyMakeBorder(base_board, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    pad_h, pad_w = board_pad.shape
    
    # Generate 20 images with perspective variations
    random.seed(42)
    np.random.seed(42)
    for i in range(20):
        src_pts = np.float32([[0, 0], [pad_w, 0], [pad_w, pad_h], [0, pad_h]])
        
        # Use affine transformations instead of arbitrary perspective warp to simulate a perfect pinhole
        # and remove noise so subpixel corner detection is exact
        angle = np.random.uniform(-15, 15)
        scale = np.random.uniform(0.6, 1.0)
        tx = np.random.uniform(-50, 50)
        ty = np.random.uniform(-50, 50)
        
        center = (pad_w // 2, pad_h // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        
        warped = cv2.warpAffine(board_pad, M, (1000, 800), borderValue=255)
        
        img_path = os.path.join(target_dir, f"calib_{i:02d}.jpg")
        cv2.imwrite(img_path, warped)
        
    print(f"Auto-generated 20 synthetic checkerboard images in {target_dir}")

def split_dataset(cfg):
    """
    Reads data.coco_json, stratifies images by filename prefix,
    does 70/20/10 split, writes annotations, and copies split images.
    """
    coco_path = cfg['data']['coco_json']
    raw_images_dir = cfg['data']['raw_images']
    seed = cfg['data']['seed']
    splits = cfg['data']['splits']
    
    print(f"Splitting dataset from {coco_path} with seed {seed}...")
    
    with open(coco_path, 'r') as f:
        coco_data = json.load(f)
        
    images = coco_data['images']
    annotations = coco_data['annotations']
    categories = coco_data['categories']
    
    # Stratify images by prefix
    # Group images by filename prefix (student/transport/corporate)
    strata_groups = {'student': [], 'transport': [], 'corporate': []}
    
    for idx, img in enumerate(images):
        name = os.path.basename(img['file_name']).lower()
        if 'student' in name:
            strata = 'student'
        elif 'transport' in name:
            strata = 'transport'
        elif 'corporate' in name:
            strata = 'corporate'
        else:
            # Fallback stratification: assign systematically based on index
            strata = ['student', 'transport', 'corporate'][idx % 3]
        strata_groups[strata].append(img)
        
    random.seed(seed)
    np.random.seed(seed)
    
    train_imgs, val_imgs, test_imgs = [], [], []
    
    for strata_name, group in strata_groups.items():
        random.shuffle(group)
        n = len(group)
        n_train = int(round(n * splits['train']))
        n_val = int(round(n * splits['val']))
        
        train_imgs.extend(group[:n_train])
        val_imgs.extend(group[n_train:n_train + n_val])
        test_imgs.extend(group[n_train + n_val:])
        
    # Map from image_id to annotations
    annotations_by_img = {}
    for ann in annotations:
        img_id = ann['image_id']
        annotations_by_img.setdefault(img_id, []).append(ann)
        
    # Save splits
    split_info = [
        ('train', train_imgs),
        ('val', val_imgs),
        ('test', test_imgs)
    ]
    
    for split_name, split_imgs in split_info:
        split_dir = os.path.join('data', split_name)
        os.makedirs(os.path.join(split_dir, 'images'), exist_ok=True)
        
        # Filter annotations
        split_anns = []
        for img in split_imgs:
            img_id = img['id']
            split_anns.extend(annotations_by_img.get(img_id, []))
            
            # Copy file
            src_file = os.path.join(raw_images_dir, os.path.basename(img['file_name']))
            dst_file = os.path.join(split_dir, 'images', img['file_name'])
            os.makedirs(os.path.dirname(dst_file), exist_ok=True)
            shutil.copy2(src_file, dst_file)
            
        # Write annotation json
        split_coco = {
            'info': coco_data.get('info', {}),
            'licenses': coco_data.get('licenses', []),
            'categories': categories,
            'images': split_imgs,
            'annotations': split_anns
        }
        
        split_json = os.path.join(split_dir, 'annotations.json')
        with open(split_json, 'w') as f:
            json.dump(split_coco, f)
            
        print(f"  {split_name} split: {len(split_imgs)} images, {len(split_anns)} annotations.")

class CustomIoUMetric:
    """Computes IoU for binary segmentation mask evaluation."""
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        
    def __call__(self, logits, targets):
        # Apply sigmoid to logits
        probs = torch.sigmoid(logits)
        preds = (probs > self.threshold).float()
        
        intersection = (preds * targets).sum(dim=(1, 2, 3))
        union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - intersection
        
        iou = (intersection + 1e-7) / (union + 1e-7)
        return float(iou.mean().item())

def train_one_epoch(model, dataloader, optimizer, scheduler, focal_loss, dice_loss, cfg):
    model.train()
    total_loss = 0.0
    alpha = cfg['training']['loss_alpha']
    beta = cfg['training']['loss_beta']
    
    for images, masks in dataloader:
        optimizer.zero_grad()
        logits = model(images)
        
        loss_focal = focal_loss(logits, masks)
        loss_dice = dice_loss(logits, masks)
        loss = alpha * loss_focal + beta * loss_dice
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        
    scheduler.step()
    return total_loss / len(dataloader.dataset)

def validate(model, dataloader, focal_loss, dice_loss, iou_metric, cfg):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    alpha = cfg['training']['loss_alpha']
    beta = cfg['training']['loss_beta']
    
    with torch.no_grad():
        for images, masks in dataloader:
            logits = model(images)
            loss_focal = focal_loss(logits, masks)
            loss_dice = dice_loss(logits, masks)
            loss = alpha * loss_focal + beta * loss_dice
            
            total_loss += loss.item() * images.size(0)
            total_iou += iou_metric(logits, masks) * images.size(0)
            
    return total_loss / len(dataloader.dataset), total_iou / len(dataloader.dataset)

def run_test_evaluation(model, cfg, cal_params):
    """
    Runs evaluation on the test split, prints metrics,
    and writes outputs/accuracy_table.csv.
    """
    model.eval()
    test_json = "data/test/annotations.json"
    test_img_dir = "data/test/images"
    
    test_ds = CardDataset(test_json, test_img_dir, transform=get_transforms(cfg['model']['input_size'], 'test'))
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    
    focal_loss = L.FocalLoss(mode='binary', gamma=cfg['training']['focal_gamma'], alpha=cfg['training']['focal_alpha_param'])
    dice_loss = L.DiceLoss(mode='binary', smooth=cfg['training']['dice_smooth'])
    alpha = cfg['training']['loss_alpha']
    beta = cfg['training']['loss_beta']
    
    iou_metric = CustomIoUMetric(threshold=0.5)
    
    total_loss = 0.0
    ious = []
    precisions = []
    recalls = []
    f1s = []
    
    # Load test annotations to get file names
    with open(test_json, 'r') as f:
        test_coco = json.load(f)
    img_id_to_filename = {img['id']: img['file_name'] for img in test_coco['images']}
    
    accuracy_records = []
    
    gt_width = cfg['card']['true_width_mm']
    gt_height = cfg['card']['true_height_mm']
    
    print("\nRunning evaluation on test split...")
    
    # Process for metric IoU/precision/recall
    with torch.no_grad():
        for idx, (image, mask) in enumerate(test_dl):
            logits = model(image)
            loss_focal = focal_loss(logits, mask)
            loss_dice = dice_loss(logits, mask)
            loss = alpha * loss_focal + beta * loss_dice
            total_loss += loss.item()
            
            # IoU
            iou = iou_metric(logits, mask)
            ious.append(iou)
            
            # Precision, Recall, F1
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            tp = (preds * mask).sum().item()
            fp = (preds * (1 - mask)).sum().item()
            fn = ((1 - preds) * mask).sum().item()
            
            precision = (tp + 1e-7) / (tp + fp + 1e-7)
            recall = (tp + 1e-7) / (tp + fn + 1e-7)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
            
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
            
            # Image metrology inference
            img_info = test_ds.coco.loadImgs(test_ds.ids[idx])[0]
            rel_path = img_info['file_name']
            full_img_path = os.path.join(test_img_dir, rel_path)
            
            # Metric predictions
            try:
                # Runs the exact run_inference pipeline
                _, pred_w, pred_h, conf = run_inference(full_img_path, cal_params, model, cfg)
            except Exception as e:
                print(f"Error measuring {rel_path}: {e}")
                pred_w, pred_h, conf = 0.0, 0.0, 0.0
                
            w_err = abs(pred_w - gt_width)
            h_err = abs(pred_h - gt_height)
            w_pct = (w_err / gt_width) * 100 if gt_width > 0 else 0
            h_pct = (h_err / gt_height) * 100 if gt_height > 0 else 0
            
            accuracy_records.append({
                'image_filename': os.path.basename(rel_path),
                'gt_width_mm': round(gt_width, 2),
                'gt_height_mm': round(gt_height, 2),
                'pred_width_mm': round(pred_w, 2),
                'pred_height_mm': round(pred_h, 2),
                'width_error_mm': round(w_err, 2),
                'height_error_mm': round(h_err, 2),
                'width_pct_error': round(w_pct, 2),
                'height_pct_error': round(h_pct, 2),
                'confidence': round(conf, 3)
            })
            
    mean_loss = total_loss / len(test_dl)
    mean_iou = np.mean(ious)
    mean_prec = np.mean(precisions)
    mean_rec = np.mean(recalls)
    mean_f1 = np.mean(f1s)
    
    print("\n" + "="*50)
    print("TEST EVALUATION RESULTS SUMMARY")
    print("="*50)
    print(f"Loss      : {mean_loss:.4f}")
    print(f"Mean IoU  : {mean_iou:.4f}")
    print(f"Precision : {mean_prec:.4f}")
    print(f"Recall    : {mean_rec:.4f}")
    print(f"F1 Score  : {mean_f1:.4f}")
    print("="*50)
    
    # Save CSV
    csv_path = cfg['output']['accuracy_csv']
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    import csv
    headers = [
        'image_filename', 'gt_width_mm', 'gt_height_mm',
        'pred_width_mm', 'pred_height_mm', 'width_error_mm',
        'height_error_mm', 'width_pct_error', 'height_pct_error', 'confidence'
    ]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(accuracy_records)
        
    print(f"Saved accuracy table to: {csv_path}")

def main():
    # Read config
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
        
    # Step 1: Camera Calibration check
    pkl_path = cfg['calibration']['output_pkl']
    if not os.path.exists(pkl_path):
        print(f"Calibration params not found at {pkl_path}. Initiating calibration...")
        # Check if calibration images exist, if not generate synthetic ones
        images_glob = cfg['calibration']['images_glob']
        if not glob.glob(images_glob):
            generate_synthetic_calibration_images(cfg)
        cal_params = run_calibration(cfg)
    else:
        print(f"Loaded existing camera calibration from {pkl_path}")
        cal_params = load_calibration(pkl_path)
        
    # Step 2: Dataset Splitting check
    if not os.path.exists("data/train/annotations.json"):
        split_dataset(cfg)
    else:
        print("Dataset splits already exist.")
        
    # Step 3: Initialize Dataloaders
    train_transform = get_transforms(cfg['model']['input_size'], 'train')
    val_transform = get_transforms(cfg['model']['input_size'], 'val')
    
    train_ds = CardDataset("data/train/annotations.json", "data/train/images", train_transform)
    val_ds = CardDataset("data/val/annotations.json", "data/val/images", val_transform)
    
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        num_workers=cfg['training']['num_workers']
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=cfg['training']['num_workers']
    )
    
    # Step 4: Build Model (runs on CPU)
    model = build_model(cfg)
    
    # Step 5: Loss and optimizers
    focal_loss = L.FocalLoss(mode='binary', gamma=cfg['training']['focal_gamma'], alpha=cfg['training']['focal_alpha_param'])
    dice_loss = L.DiceLoss(mode='binary', smooth=cfg['training']['dice_smooth'])
    
    optimizer = AdamW(
        model.parameters(),
        lr=float(cfg['training']['lr']),
        weight_decay=float(cfg['training']['weight_decay'])
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg['training']['T_max'],
        eta_min=float(cfg['training']['eta_min'])
    )
    
    iou_metric = CustomIoUMetric(threshold=0.5)
    
    # Early stopping config
    patience = cfg['early_stopping']['patience']
    min_delta = cfg['early_stopping']['min_delta']
    best_iou = -1.0
    patience_counter = 0
    checkpoint_path = cfg['output']['checkpoint']
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    # Step 6: Training loop
    epochs = cfg['training']['epochs']
    print(f"\nStarting model training for {epochs} epochs on CPU...")
    
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_dl, optimizer, scheduler, focal_loss, dice_loss, cfg)
        val_loss, val_iou = validate(model, val_dl, focal_loss, dice_loss, iou_metric, cfg)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:03d} | train={train_loss:.4f} | val={val_loss:.4f} | IoU={val_iou:.4f} | lr={current_lr:.2e}")
        
        # Early stopping check
        if val_iou > best_iou + min_delta:
            best_iou = val_iou
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> Saved new best checkpoint with IoU: {val_iou:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}. Best validation IoU: {best_iou:.4f}")
                break
                
    # Step 7: Load best model and run evaluation
    print(f"\nLoading best model from {checkpoint_path}...")
    model.load_state_dict(torch.load(checkpoint_path))
    run_test_evaluation(model, cfg, cal_params)

if __name__ == "__main__":
    main()
