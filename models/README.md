# YOLO Model Files

This directory contains the YOLO (You Only Look Once) model files needed for object detection.

## Required Files

### ✅ Files Status

| File | Size | Status | Description |
|------|------|--------|-------------|
| `yolov3.weights` | 237 MB | ⚠️ Needs Download | Pre-trained model weights |
| `yolov3.cfg` | 8 KB | ✅ Downloaded | Model configuration |
| `coco.names` | 625 B | ✅ Downloaded | Object class names (80 classes) |

## Download Instructions

### Option 1: Using the Setup Script (Easiest)

From the project root directory:
```bash
cd ..
./setup.sh
```

The setup script will automatically download all missing model files.

### Option 2: Manual Download

From this directory (`models/`):

**Download yolov3.weights (237 MB):**
```bash
curl -L -O https://pjreddie.com/media/files/yolov3.weights
```

This may take a few minutes depending on your internet connection.

**Verify the download:**
```bash
ls -lh yolov3.weights
```

You should see: `~237M` file size

### Option 3: Browser Download

If curl doesn't work, download manually:
1. Go to: https://pjreddie.com/media/files/yolov3.weights
2. Save the file as `yolov3.weights` in this directory

## Alternative YOLO Models

### YOLOv3-tiny (Faster, Less Accurate)

For faster processing at the cost of accuracy:

```bash
# Download YOLOv3-tiny weights (34 MB)
curl -L -O https://pjreddie.com/media/files/yolov3-tiny.weights

# Download YOLOv3-tiny config
curl -L -O https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg
```

Then update `config.yaml`:
```yaml
model:
  weights: "yolov3-tiny.weights"
  config: "yolov3-tiny.cfg"
```

### YOLOv4 (More Accurate, Slower)

For better accuracy:
- Visit: https://github.com/AlexeyAB/darknet
- Follow their download instructions

## File Descriptions

### yolov3.weights
- **Size**: ~237 MB
- **Description**: Pre-trained weights for YOLOv3 model
- **Training**: Trained on COCO dataset (80 classes)
- **Download**: https://pjreddie.com/media/files/yolov3.weights

### yolov3.cfg
- **Size**: ~8 KB
- **Description**: Network architecture configuration
- **Contains**: Layer definitions, parameters
- **Already Downloaded**: ✅

### coco.names
- **Size**: 625 bytes
- **Description**: List of 80 object classes
- **Contains**: Person, car, dog, etc.
- **Already Downloaded**: ✅

## COCO Classes (80 Total)

The model can detect these 80 object classes:

**People & Animals:**
person, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe

**Vehicles:**
bicycle, car, motorbike, aeroplane, bus, train, truck, boat

**Traffic:**
traffic light, fire hydrant, stop sign, parking meter, bench

**Accessories:**
backpack, umbrella, handbag, tie, suitcase

**Sports:**
frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket

**Kitchen:**
bottle, wine glass, cup, fork, knife, spoon, bowl

**Food:**
banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake

**Furniture:**
chair, sofa, pottedplant, bed, diningtable, toilet

**Electronics:**
tvmonitor, laptop, mouse, remote, keyboard, cell phone

**Appliances:**
microwave, oven, toaster, sink, refrigerator

**Home:**
book, clock, vase, scissors, teddy bear, hair drier, toothbrush

## Verification

After downloading, verify the files:

```bash
# Check if files exist
ls -lh

# Expected output:
# yolov3.weights  (~237M)
# yolov3.cfg      (~8K)
# coco.names      (~625B)
```

## Troubleshooting

### Problem: Download fails or is interrupted

**Solution**: Try with resume capability
```bash
curl -L -C - -O https://pjreddie.com/media/files/yolov3.weights
```

The `-C -` flag resumes interrupted downloads.

### Problem: File size is wrong

**Solution**: Delete and re-download
```bash
rm yolov3.weights
curl -L -O https://pjreddie.com/media/files/yolov3.weights
```

### Problem: Slow download speed

**Solution**: Use wget instead of curl
```bash
wget https://pjreddie.com/media/files/yolov3.weights
```

Or download overnight if you have slow internet.

### Problem: "Permission denied"

**Solution**: Check directory permissions
```bash
chmod 755 .
```

## File Checksums

To verify file integrity after download:

```bash
# MD5 checksum (macOS/Linux)
md5 yolov3.weights

# SHA256 checksum
shasum -a 256 yolov3.weights
```

**Expected MD5**: `c84e5b99d0e52cd466ae710cadf6d84c`

## Storage Requirements

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| YOLOv3 | 237 MB | Medium | High |
| YOLOv3-tiny | 34 MB | Fast | Medium |
| YOLOv4 | 245 MB | Slow | Very High |

## Additional Resources

- **YOLO Official Site**: https://pjreddie.com/darknet/yolo/
- **Darknet GitHub**: https://github.com/pjreddie/darknet
- **COCO Dataset**: http://cocodataset.org/
- **YOLOv4**: https://github.com/AlexeyAB/darknet

---

**Note**: The model files are not included in the repository due to their large size. Please download them separately.
