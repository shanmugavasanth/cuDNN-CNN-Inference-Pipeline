# GPU Specialization Capstone Project
## cuDNN-Accelerated Neural Network Inference Pipeline

A GPU-accelerated deep learning inference pipeline built using NVIDIA cuDNN and CUDA libraries. This capstone project demonstrates forward-pass inference of a convolutional neural network (CNN) on image data entirely on the GPU, applying knowledge from the full CUDA at Scale for the Enterprise specialization.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Building the Project](#building-the-project)
- [Running the Project](#running-the-project)
- [Command Line Arguments](#command-line-arguments)
- [Dataset](#dataset)
- [Results](#results)
- [References](#references)

---

## Overview

This project implements a GPU-accelerated CNN inference pipeline using cuDNN. It performs a multi-layer forward pass (Convolution → Activation → Pooling) on batches of input images, demonstrating how NVIDIA's deep learning primitives can be used for high-performance neural network inference at scale.

The pipeline is designed to:
- Load batches of input images into GPU memory
- Apply cuDNN convolution, ReLU activation, and max pooling layers
- Output feature maps and inference results
- Log GPU device info, layer outputs, and timing statistics

---

## Features

- Multi-layer CNN forward pass using cuDNN primitives
- GPU-accelerated convolution with `cudnnConvolutionForward`
- ReLU activation via `cudnnActivationForward`
- Max pooling via `cudnnPoolingForward`
- Batch inference support
- Command-line interface for flexible configuration
- Detailed execution logging
- Follows [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)

---

## Requirements

- NVIDIA GPU with CUDA Compute Capability 3.5+
- CUDA Toolkit 11.0 or later
- cuDNN 8.0 or later
- CMake 3.18 or later
- GCC 7+ or MSVC 2019+

### Installing cuDNN

1. Download cuDNN from [NVIDIA Developer](https://developer.nvidia.com/cudnn)
2. Follow the [cuDNN Installation Guide](https://docs.nvidia.com/deeplearning/cudnn/install-guide/index.html)
3. Verify installation:
```bash
cat /usr/local/cuda/include/cudnn_version.h | grep CUDNN_MAJOR -A 2
```

---

## Project Structure

```
GPU-Specialization-Capstone/
├── src/
│   ├── main.cpp           # Entry point and argument parsing
│   ├── inference.cu       # cuDNN CNN forward pass logic
│   └── inference.h        # Class and function declarations
├── data/
│   ├── input/             # Input images
│   └── output/            # Feature maps and inference output
├── logs/                  # Execution logs and timing results
├── CMakeLists.txt         # Build configuration
├── Makefile               # Alternative build method
└── README.md
```

---

## Installation

```bash
git clone https://github.com/shanmugavasanth/GPU-Specialization-Capstone.git
cd GPU-Specialization-Capstone
```

---

## Building the Project

### Using CMake (Recommended)

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

### Using Makefile

```bash
make
```

---

## Running the Project

### Basic Usage

```bash
./cudnn_inference --input data/input/ --output data/output/ --batch 32
```

### Full Example

```bash
./cudnn_inference \
  --input data/input/ \
  --output data/output/ \
  --batch 32 \
  --layers 3 \
  --log logs/run.log
```

---

## Command Line Arguments

| Argument    | Description                              | Default        |
|-------------|------------------------------------------|----------------|
| `--input`   | Path to input image directory            | `data/input/`  |
| `--output`  | Path to output directory                 | `data/output/` |
| `--batch`   | Batch size for inference                 | `32`           |
| `--layers`  | Number of CNN layers to apply            | `3`            |
| `--log`     | Path to output log file                  | `logs/run.log` |

---

## Dataset

This project uses images from the [USC SIPI Image Database](https://sipi.usc.edu/database/database.php) and the [UCI Machine Learning Repository](https://archive-beta.ics.uci.edu) (MNIST handwritten digits).

Place input images in `data/input/` before running the pipeline.

---

## Results

Output feature maps are saved to `data/output/`. The execution log in `logs/run.log` includes:

- GPU device information
- Per-layer inference timing
- Batch processing summary
- cuDNN function calls used

---

## References

- [cuDNN Developer Guide](https://docs.nvidia.com/deeplearning/cudnn/developer-guide/index.html)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)
- [USC SIPI Image Database](https://sipi.usc.edu/database/database.php)
- [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)
- [Course Template Repository](https://github.com/PascaleCourseraCourses/CUDAatScaleForTheEnterpriseCourseProjectTemplate)

---

## Author

**Shanmuga Vasanth M**
Johns Hopkins University — CUDA Advanced Libraries | GPU Specialization Capstone
