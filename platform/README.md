# Construction Waste Monitor Desktop Client

Desktop application for construction waste monitoring and volume estimation

## 📦 Features

- ✅ **Real-time Camera Processing**: Supports real-time video stream object detection and volume estimation
- ✅ **Dataset Batch Processing**: Supports batch processing of image sequences
- ✅ **Model Management**: Built-in models with support for custom model replacement
- ✅ **Visualization Results**: Real-time display of detection results, counting statistics and volume information
- ✅ **One-click Installation**: Standalone installer, no environment configuration required

## 🚀 Quick Start

### Method 1: Using Standalone Installer (Recommended)

1. Download `ConstructionWasteMonitor-Setup.exe`
2. Double-click to install
3. Run desktop shortcut

### Method 2: Run from Source Code

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the program
python main.py
```

## 💻 System Requirements

- **Operating System**: Windows 10/11 (64-bit)
- **Memory**: At least 8GB RAM
- **Graphics Card**: NVIDIA GPU with CUDA support (recommended), or CPU mode
- **Storage Space**: At least 5GB available space

## 📖 User Guide

### 1. Model Setup

- **YOLO Detection Model**: For object detection and bin region segmentation
- **Volume Estimation Model**: For estimating volume of objects in the bin
- Click "Select File" to replace with custom models

### 2. Processing Modes

#### Camera Mode
1. Select "Camera" tab
2. Choose camera device
3. Click "Start Processing"
4. View real-time detection results

#### Dataset Mode
1. Select "Dataset" tab
2. Choose input image directory
3. Choose output results directory
4. Click "Start Processing"
5. View processing progress and results

### 3. Parameter Adjustment

Click "Advanced Settings" to adjust:
- Detection confidence threshold
- Tracking parameters
- Counting parameters
- Volume estimation parameters

### 4. Results Viewing

After processing completion, you can view:
- Visualized frame images
- Statistical charts
- Detailed reports
- Export videos

## 🏗️ Project Structure

```
platform/
├── app/                       # UI Application Layer
│   ├── main_window.py         # Main Window
│   └── widgets/               # UI Components
│       ├── model_selector.py      # Model Selector
│       ├── dataset_browser.py     # Dataset Browser
│       ├── camera_selector.py     # Camera Selector
│       ├── param_panel.py         # Parameter Panel
│       └── result_viewer.py       # Result Viewer
├── platform_core/             # Core Business Logic
│   ├── config_manager.py      # Configuration Management
│   └── processor.py           # Processor
├── resources/                 # Resource Files
│   ├── styles/main.qss        # Stylesheet
│   └── config/                # Configuration Files
├── build/                     # Build Configuration
│   ├── construction_waste_monitor.spec
│   └── build_windows.bat
├── logs/                      # Log Files
├── main.py                    # Main Entry Point
├── requirements.txt           # Dependencies List
├── README.md                  # Project Description
├── ARCHITECTURE.md            # Architecture and Call Relationships
└── PIPELINE.md                # Core Processing Pipeline
```

## 📚 Documentation

- **README.md**: Project overview and quick start
- **ARCHITECTURE.md**: Detailed architecture design and call relationship analysis
- **PIPELINE.md**: Core processing pipeline and algorithm flow

## 🔧 Development Guide

### Build as Standalone exe

```bash
# Windows
cd build
build_windows.bat
```

The generated installer is located in the `dist/` directory.

## ❓ FAQ

### 1. CUDA Related Errors
If you encounter CUDA errors, change the device to "CPU" in settings.

### 2. Camera Cannot Open
Check if the camera is being used by other programs, or try changing the camera index.

### 3. Model Loading Failed
Ensure model files exist and are in the correct format.

## 📝 Version Information

- **Version**: v1.0.0
- **Author**: Sylvan
- **Date**: October 2025

