# Dataset Card — CR-80 Card Segmentation

This dataset card describes the data distribution, target attributes, collection protocols, splits, and augmentation methods for training the CR-80 Card Segmentation network.

## Object Specifications

The target object of this measurement pipeline is a standard ISO/IEC 7810 ID-1 (CR-80) format card.

| Attribute | Standard Value | ISO Tolerance | Description |
|---|---|---|---|
| Class Name | card | - | Class ID 1 in annotation |
| Physical Width | 85.60 mm | ± 0.12 mm | Target dimension X |
| Physical Height | 53.98 mm | ± 0.06 mm | Target dimension Y |
| Aspect Ratio | 1.5858 | - | Landscape orientation |
| Thickness | 0.76 mm | ± 0.08 mm | Nominal card thickness |

## Collection Protocol

Images were captured using a calibrated camera. The protocol was designed to reflect common industrial and desktop inspection environments.

| Parameter | Specification | Purpose |
|---|---|---|
| Backgrounds | Textures (wood, plastic, white sheets) | Evaluates segmentation robustness against edge clutter |
| Lighting | Ambient indoor light, desk lamps | Evaluates shadows, glares, and contrast variability |
| Orientations | Landscape, tilted, rotated angle ranges | Evaluates perspective homography transformation |
| Camera Distances | 250 mm to 450 mm | Evaluates variable scaling resolution |
| Anchors | ArUco DICT_4X4_50 ID 0 | Reference target positioned in the camera frame plane |

## Dataset Properties & Distribution

- **Total Image Count**: 75 images
- **Target Category**: Single-class binary mask segmentation (`card`)

### Category Variations & Strata
The dataset includes three variants of CR-80 cards to encourage generalizability.

| Card Variant | Prefix Strata | Image Count | Description |
|---|---|---|---|
| Student Cards | student | 25 | Standard student ID cards with photos, text, logos |
| Transport Cards | transport | 25 | Public transport transit cards, solid colors, text |
| Corporate Cards | corporate | 25 | Corporate access badges, vertical/horizontal formats |

### Data Splits (70/20/10)
Splits are stratified based on the prefix strata to maintain a balanced distribution.

| Split Name | Percentage | Image Count | Annotation Count | Purpose |
|---|---|---|---|---|
| **Train** | 70% | 51 | 52 | Model weight optimization and loss minimization |
| **Validation** | 20% | 15 | 15 | Evaluation metric tracking and early stopping |
| **Test** | 10% | 9 | 9 | Held-out accuracy reporting and metrology validation |

## Augmentation Strategy

The Albumentations pipeline introduces variations during training to prevent overfitting on specific colors or textures.

| Transform Category | Method | Parameters | Banned Techniques |
|---|---|---|---|
| Geometric Flip | `A.HorizontalFlip` | probability = 0.5 | Crop (changes scale ratio) |
| Geometric Flip | `A.VerticalFlip` | probability = 0.5 | Random crop |
| Color / Contrast | `A.RandomBrightnessContrast` | limit = ±0.2, prob = 0.5 | Saturation shifts |
| Noise / Blur | `A.GaussNoise` | variance range = [10, 50], prob = 0.4 | Motion blur (breaks edge precision) |
| Resize | `A.Resize` | target = [512, 512] | Distortion resizing |

## Annotation Quality Metrics

- **Tool Used**: CVAT (Computer Vision Annotation Tool)
- **Format**: COCO Object Detection/Segmentation JSON
- **Mask Generation**: Polygons are annotated around card edges and converted directly to binary masks using `pycocotools.coco.COCO` inside the `CardDataset` loader class.
- **Double-pass Validation**: Annotations are checked for corner precision (drift error < 1.5 pixels).
