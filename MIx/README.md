# Mix System - Integrated Processing System

Object Detection Counting + Volume Estimation Integrated System

## 📋 Features

- ✅ **Object Detection and Counting**: Real-time object detection and counting based on YOLO11
- ✅ **Volume Estimation**: Deep learning-based bin volume estimation (triggered only on bin entry events)
- ✅ **Object Tracking**: High-precision tracking algorithm to avoid duplicate counting
- ✅ **ROI Detection**: Intelligent ROI region management and contact detection
- ✅ **Real-time Visualization**: Display counting, volume, trajectory and other information
- ✅ **Complete Output**: Visualization videos, statistical charts, detailed reports

## 🏗️ System Architecture

```
Mix/
├── models/                    # Model Encapsulation
│   ├── detection_model.py     # YOLO Detection Model
│   └── volume_model.py        # Volume Regression Model
├── core/                      # Core Modules
│   ├── object_tracker.py      # Object Tracking
│   ├── roi_manager.py         # ROI Management
│   ├── counter.py             # Counting Statistics
│   └── volume_estimator.py    # Volume Estimation
├── processors/                # Processors
│   └── integrated_processor.py # Integrated Processor
├── utils/                     # Utility Modules
│   ├── config.py              # Configuration Management
│   ├── visualizer.py          # Visualization
│   └── logger.py              # Logging
├── checkpoints/               # Model Files
│   ├── last.pt                # YOLO Model
│   └── best_full_training.pth # Volume Model (224 input)
├── baseline/                  # Baseline Data
│   └── frame_000009.png       # Empty Bin Baseline Image
├── results/                   # Output Results
├── main.py                    # Main Program
└── config.yaml                # Configuration File
```

## 🔄 Processing Flow

```
For each RGB image frame:
    1. YOLO Detection (last.pt)
       ├─ Detect bin region (class_id=0)
       └─ Detect waste objects (class_id=1-6)
    
    2. ROI Management
       └─ Extract bin region mask as ROI
    
    3. Object Tracking and Counting
       ├─ Update object tracking
       ├─ Detect if objects enter ROI
       └─ Update counting statistics
    
    4. Volume Estimation (only on bin entry events)
       IF new objects are counted:
           ├─ Trigger volume estimation
           ├─ Crop bin region → resize(224,224)
           ├─ Normalize → volume model inference
           └─ Get volume prediction value(L)
    
    5. Visualization Output
       └─ Display in top-left corner: counting + volume information
```

## 🚀 Quick Start

### Environment Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (recommended, for GPU acceleration)

### Install Dependencies

```bash
# Activate conda environment
conda activate yolo11

# Install dependencies
pip install -r requirements.txt
```

### Run System

```bash
# Process 604sequence with default configuration
python main.py

# Specify input directory
python main.py --input ../InBinFunction/604sequence

# Specify output directory
python main.py --output ./custom_results

# Use custom configuration
python main.py --config config.yaml

# Don't generate video (save time)
python main.py --no-video

# Verbose logging mode
python main.py --verbose
```

## 📊 Output Results

The system will generate the following outputs in the `results/` directory:

```
results/
├── visualized_frames/          # Visualized Frame Images
│   ├── frame_000001.png
│   ├── frame_000002.png
│   └── ...
├── analysis_video.mp4          # Analysis Video
├── statistics_chart.png        # Statistical Chart (counting + volume curves)
├── summary_report.txt          # Text Summary Report
├── complete_results.json       # Complete Result Data
└── logs/                       # Log Files
    └── mix_processing.log
```

### Visualization Frame Example

Each frame displays in the top-left corner:

```
┌─────────────────────┐
│ Frame: 000123       │
│ ─────────────────── │
│ Total: 5 objects    │
│  • brick: 2         │
│  • wood: 3          │
│ ─────────────────── │
│ Volume: 23.5 L      │
│   Fill: 35.2%       │
│   Baseline: 5.2 L   │
└─────────────────────┘
```

## ⚙️ Configuration

Edit `config.yaml` to customize system parameters:

```yaml
# Model paths
models:
  yolo_model_path: "checkpoints/last.pt"
  volume_model_path: "checkpoints/best_full_training.pth"
  device: "auto"  # auto/cuda/cpu

# Volume estimation
volume:
  input_size: 224  # Basic version 224 (change to 448 for enhanced version)
  max_volume: 100.0  # Maximum bin capacity (L)
  estimate_on_counting: true  # Estimate only on bin entry events

# Visualization
visualization:
  show_detection_boxes: true
  show_roi: true
  show_volume_info: true
```

## 🎯 Core Features

### 1. Bin Entry Event-Triggered Volume Estimation

- Not estimating volume every frame, only triggered when new objects enter the bin
- Significantly improves processing speed while ensuring accurate volume information at key moments

### 2. Automatic Empty Bin Baseline Setting

- Uses `baseline/frame_000009.png` as empty bin baseline
- Automatically estimates baseline volume at system startup
- All subsequent volumes are calculated relative to the baseline

### 3. Dual Model Collaboration

- **YOLO Model** (last.pt): 7-class object detection + bin region segmentation
- **Volume Model** (best_full_training.pth): ResNet18 basic version (224 input)

### 4. Integrated Visualization

- Counting information: total count + category distribution
- Volume information: current volume + fill rate + baseline
- Real-time display in top-left information panel

## 📈 Performance Metrics

- **Processing Speed**: ~5-10 FPS (depending on GPU)
- **Detection Accuracy**: Inherits high accuracy from InBinFunction
- **Volume Estimation**: Only triggered on bin entry events, saves 80%+ computational resources

## 🔧 Tech Stack

- **Deep Learning**: PyTorch 2.0, YOLO11
- **Computer Vision**: OpenCV 4.8
- **Visualization**: Matplotlib, Seaborn
- **Logging**: loguru
- **Configuration**: PyYAML

## 📝 Version Information

- **Version**: v1.0.0
- **Author**: Sylvan
- **Date**: October 2025
- **Based on**: InBinFunction + DepthFunction

## 🐛 Common Issues

### 1. Model Files Not Found

Ensure the following files exist in the `checkpoints/` directory:
- `last.pt` (YOLO model)
- `best_full_training.pth` (volume model)

### 2. CUDA Memory Insufficient

Set in `config.yaml`:
```yaml
models:
  device: "cpu"
```

### 3. Volume Estimation Not Triggered

Check configuration:
```yaml
volume:
  estimate_on_counting: true
```

Ensure objects are correctly counted entering the bin.

## 📜 License

This project is for academic research and educational use only.

---

**Mix System** - Making waste bins intelligent! 🚀
