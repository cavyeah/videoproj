<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:3A0CA3,35:F72585,70:FF9E00,100:4CC9F0&height=180&section=header&text=Video%20Colorization&fontSize=50&fontColor=ffffff&fontAlignY=36&desc=Bringing%20black%20and%20white%20footage%20to%20colour%20with%20deep%20learning&descSize=17&descAlignY=58" alt="banner" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Model-SIGGRAPH%202017-3A0CA3?style=flat-square" alt="SIGGRAPH17" />
  <img src="https://img.shields.io/badge/Model-DDColor-F72585?style=flat-square" alt="DDColor" />
  <img src="https://img.shields.io/badge/Colour%20Space-CIE%20Lab-FF9E00?style=flat-square" alt="Lab" />
  <img src="https://img.shields.io/badge/Runs%20on-CPU%20%7C%20CUDA-4CC9F0?style=flat-square" alt="CPU or CUDA" />
</p>

---

## Overview

Automatically colourises black-and-white videos frame by frame using pretrained deep learning models. The pipeline detects which parts of a frame are grayscale, colourises only those, enhances the colours and smooths them across frames to reduce flicker.

**Highlights**
- Two colourisation backends: **SIGGRAPH 2017** (Zhang et al.) and **DDColor** (dual-decoder transformer)
- **Split-screen aware**: colourises only the grayscale half of side-by-side videos
- **Temporal smoothing** to reduce colour flicker between frames
- Saturation boost and sharpening for more vivid output
- Live preview window while processing

## Pipeline

```mermaid
flowchart LR
    A[B&W video] --> B[Read frame]
    B --> C{Grayscale<br/>detection}
    C -->|already colour| F
    C -->|grayscale| D[Deep colourisation<br/>L to ab channels]
    D --> E[Saturation boost<br/>+ sharpening]
    E --> F[Temporal smoothing]
    F --> G[Colour video]

    classDef io fill:#3A0CA3,stroke:#240046,color:#ffffff
    classDef check fill:#FF9E00,stroke:#B36F00,color:#1a1a1a
    classDef model fill:#F72585,stroke:#B5179E,color:#ffffff
    classDef post fill:#4CC9F0,stroke:#0096C7,color:#1a1a1a
    class A,G io
    class B,C check
    class D model
    class E,F post
```

---

## How It Works

| Step | Method |
| :--- | :--- |
| **Grayscale detection** | Mean absolute difference between R, G and B channels; below the threshold means grayscale |
| **Split-screen handling** | Each half of the frame is checked separately, so only the B&W half is colourised |
| **Colourisation** | Frame converted to CIE Lab, the L channel resized to 256 x 256, model predicts the ab colour channels, result upscaled to the original size |
| **Enhancement** | ab channels scaled by 1.4 for richer colour, then a 3 x 3 sharpening kernel |
| **Temporal smoothing** | Blends each frame with the previous one (SIGGRAPH: fixed weight; DDColor: motion-aware mask) |

## Models

| Script | Model | Notes |
| :--- | :--- | :--- |
| `colorize.py` | SIGGRAPH 2017 | Lightweight CNN, runs well on CPU |
| `ddcolorize.py` | DDColor (ConvNeXt-T encoder) | Newer transformer model with more natural colours; needs `basicsr` |

---

## Repository Structure

```
videoproj/
├── colorizers/          # ECCV16 and SIGGRAPH17 model definitions + Lab utilities
├── colorize.py          # SIGGRAPH17 video colourisation
├── ddcolorize.py        # DDColor video colourisation
├── requirements.txt
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt
pip install scikit-image
```

1. Put your video in `input_videos/` and create an `output/` folder.
2. Download the SIGGRAPH17 weights (`siggraph17-df00044c.pth`) and update the `weights` path in `colorize.py`.
3. Run:

```bash
python colorize.py
```

Press **ESC** to stop early. The result is saved to `output/`.

> [!NOTE]
> Videos and model weights are not stored in this repository because of their size.

---

## Limitations and Future Work

| Current limitation | Planned improvement |
| :--- | :--- |
| Frames colourised independently | Video-specific models with stronger temporal consistency |
| 256 x 256 model input | Higher-resolution inference |
| Paths set inside scripts | Command-line arguments for input, output and model |
| No audio in output | Copy the original audio track with FFmpeg |

## Acknowledgements

- [Colorful Image Colorization](https://github.com/richzhang/colorization) by Richard Zhang et al. (ECCV 2016, SIGGRAPH 2017), the source of the `colorizers` module
- [DDColor](https://github.com/piddnad/DDColor) by Kang et al. (ICCV 2023)

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:4CC9F0,35:FF9E00,70:F72585,100:3A0CA3&height=100&section=footer" alt="footer" />
</p>
