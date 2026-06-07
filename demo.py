import argparse
import os
import yaml
import cv2
import torch
from pathlib import Path

# Import pipeline functions
from pipeline import (
    load_calibration,
    build_model,
    run_inference
)

def parse_args():
    parser = argparse.ArgumentParser(description="XIS CV Measurement Demo CLI")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--cal", default="calibration/camera_params.pkl", help="Path to camera_params.pkl")
    parser.add_argument("--weights", default="outputs/best_model.pth", help="Path to model weights")
    parser.add_argument("--output", default=None, help="Path for annotated output image")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Load config
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config file not found at {args.config}")
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
        
    # 2. Set default output path if not specified
    if args.output is None:
        input_name = Path(args.image).stem
        default_dir = cfg['output'].get('demo_dir', 'outputs/demo_results')
        output_path = os.path.join(default_dir, f"{input_name}_result.jpg")
    else:
        output_path = args.output
        
    # 3. Create output directory if it does not exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # 4. Load calibration parameters
    if not os.path.exists(args.cal):
        raise FileNotFoundError(
            f"Calibration file not found at {args.cal}. "
            f"Please run camera calibration first by training or running pipeline.py --calibrate"
        )
    cal_params = load_calibration(args.cal)
    
    # 5. Load model weights
    if not os.path.exists(args.weights):
        raise FileNotFoundError(
            f"Model weights not found at {args.weights}. "
            f"Please run train.py to train the model first."
        )
    model = build_model(cfg)
    model.load_state_dict(torch.load(args.weights, map_location=torch.device('cpu')))
    model.eval()
    
    # 6. Run inference
    try:
        annotated_bgr, width_mm, height_mm, confidence = run_inference(
            args.image, cal_params, model, cfg
        )
    except Exception as e:
        print(f"Error during inference execution: {e}")
        return
        
    # 7. Save annotated image
    cv2.imwrite(output_path, annotated_bgr)
    
    # 8. Print formatted console measurement result box
    gt_w = cfg['card']['true_width_mm']
    gt_h = cfg['card']['true_height_mm']
    
    # Format the paths and text to fit inside the box neatly
    saved_str = str(output_path)
    if len(saved_str) > 28:
        # truncate with ellipsis for readability if too long
        saved_str = "..." + saved_str[-25:]
        
    print("+-------------------------------------+")
    print("|  XIS CV Measurement Result          |")
    print(f"|  Width  : {width_mm:5.2f} mm  (GT: {gt_w:.2f} mm)  |")
    print(f"|  Height : {height_mm:5.2f} mm  (GT: {gt_h:.2f} mm)  |")
    print(f"|  Confidence : {confidence:.3f}                 |")
    print(f"|  Saved  : {saved_str:<25} |")
    print("+-------------------------------------+")

if __name__ == "__main__":
    main()
