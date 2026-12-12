<div align="center">

# SMARTBench

### An AI-Enhanced Augmented Reality Workbench for Interactive Parametric Timber Fabrication

**OTH Regensburg · Summer Semester 2026 · available since 26 July 2026**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![OpenCV](https://img.shields.io/badge/OpenCV-markerless%20CV-5C3EE8?logo=opencv&logoColor=white)](#markerless-workpiece-detection)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-111F68)](#ai-tool-perception)
[![Rhino](https://img.shields.io/badge/Rhino%20%2B%20Grasshopper-.3dm-801010)](#cad-to-fabrication-data)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Since](https://img.shields.io/badge/since-26%20July%202026-blue)](https://github.com/MohamedWARamadan/SMARTBench/commits/main)

<img src="docs/images/graphical_abstract.jpg" alt="SMARTBench graphical abstract" width="900">

</div>

---

SMARTBench is a **workstation-centred augmented reality (AR) system** for manual timber fabrication. It links four layers that are usually studied separately:

1. **Parametric CAD data.** Timber parts, drill points and cut lines come straight from a Rhino/Grasshopper `.3dm` model.
2. **Markerless workpiece perception.** The physical board is found in the camera image without fiducial markers.
3. **AI tool perception.** Two YOLOv8n models find the operation-relevant parts of a **cordless drill** and a **hand saw**.
4. **Operation-specific AR guidance.** Drill targets, cut paths, a drill-tip "laser" and the saw's cutting plane are drawn live over the camera image.

The operator stays in control of the conventional hand tools. SMARTBench shows **where** and **how** to drill or cut.

> SMARTBench was developed at **OTH Regensburg** (Ostbayerische Technische Hochschule Regensburg), within the course *Augmented Reality Crafting* in the summer semester 2026. The first working version was committed on **26 July 2026**.

<p align="center">
  <img src="docs/images/paper_fig1_workflow.jpg" alt="SMARTBench conceptual workflow" width="900"><br>
  <em>Conceptual workflow: parametric CAD model → markerless workpiece recognition → AI tool perception → AR fabrication guidance.</em>
</p>

## Table of contents

- [Highlights](#highlights)
- [System in action](#system-in-action)
- [How it works](#how-it-works)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Preparing your own Rhino model](#preparing-your-own-rhino-model)
- [Training the models](#training-the-models)
- [Building the workbench](#building-the-workbench)
- [Limitations and future work](#limitations-and-future-work)
- [Citation](#citation)
- [Team and acknowledgements](#team-and-acknowledgements)
- [License](#license)

## Highlights

- 🪵 **CAD-to-fabrication workflow.** Component geometry, drill points and cut trajectories are read directly from Rhino layers. Nothing is hard-coded in the app.
- 📷 **Markerless registration.** Light timber is found on a dark work surface with colour, edge and geometric cues plus temporal smoothing.
- 🤖 **Tool-aware AI.** YOLOv8n finds the drill handle, body and tip, and the saw handle, metal body and teeth.
- 🎯 **Operation-specific guidance.** *Drill mode* shows a laser ray from the drill tip with an axis triad, the angle and a rough depth estimate. *Saw mode* shows the cutting plane from the teeth edge.
- 🖥️ **Multi-camera workstation.** Up to three USB cameras (top, front, side), with a single or grid view and an on-screen control panel.
- 🧊 **Freeze and reset.** Once the board is registered it can be locked, so hands and tools no longer disturb the overlay.

## System in action

<table>
  <tr>
    <td width="50%"><img src="docs/images/workbench_setup_live.jpg" alt="SMARTBench workstation with camera mast and multi-view monitor"></td>
    <td width="50%"><img src="docs/images/paper_fig4_interface.jpg" alt="SMARTBench interface with CAD-derived drill points registered onto the timber"></td>
  </tr>
  <tr>
    <td><em>The physical SMARTBench: camera mast, dark work surface and live multi-camera view.</em></td>
    <td><em>CAD-derived drill targets (P1, P2) and cut line registered onto the detected timber piece. Piece 6 of 38, XY plane.</em></td>
  </tr>
  <tr>
    <td><img src="docs/images/paper_fig8_drill_perception.jpg" alt="Drill tip detection with laser ray and axes"></td>
    <td><img src="docs/images/paper_fig9_saw_perception.jpg" alt="Saw teeth detection with cutting plane"></td>
  </tr>
  <tr>
    <td><em>Drill mode: drill body and tip detected, image-plane drilling axis drawn as a red laser ray.</em></td>
    <td><em>Saw mode: saw teeth detected, the dominant edge defines the projected cutting direction.</em></td>
  </tr>
</table>

## How it works

### Architecture

```mermaid
flowchart LR
    A["Rhino / Grasshopper<br/>.3dm model"] -->|rhino3dm| B["CAD layer parser<br/>original wood · drill coordinate + vector · cut"]
    C["Up to 3 USB cameras"] --> D["Raw frame"]
    D --> E["Markerless wood detection<br/>HSV/LAB masks · edges · scoring · smoothing"]
    D --> F["YOLOv8n tool perception<br/>drill model / saw model"]
    B --> G["Normalise (u,v) → bilinear map<br/>onto detected board quad"]
    E --> G
    F --> H["Drill: tip − body axis, angle, depth<br/>Saw: ROI → Canny → Hough → plane"]
    G --> I["AR display<br/>overlay merge + UI"]
    H --> I
```

Wood detection and tool detection **both read the unannotated raw frame, each on its own**. Their drawings are merged only for display. This way, rendered guidance never feeds back into perception.

### CAD-to-fabrication data

The Rhino model organises fabrication data in three layers:

| Layer (case-insensitive) | Geometry | Used as |
|---|---|---|
| `original wood` | Breps / meshes | Timber components, sorted by distance from the origin |
| `drill coordinate + vector` | Points | Drill targets inside the component's bounding box |
| `cut` | Polylines | Cut trajectories near the component |

For the selected projection plane (XY, XZ or YZ), every CAD point is normalised to the component's bounding box:

$$u = \frac{a - a_{\min}}{a_{\max} - a_{\min}}, \qquad v = \frac{b - b_{\min}}{b_{\max} - b_{\min}}$$

It is then mapped onto the four detected image corners with bilinear interpolation:

$$q(u,v) = (1-u)(1-v)\,q_{00} + u(1-v)\,q_{10} + uv\,q_{11} + (1-u)v\,q_{01}$$

<p align="center">
  <img src="docs/images/paper_fig3_parametric_model.jpg" alt="Parametric timber demonstrator: 2D layout, 3D model, wireframe" width="800"><br>
  <em>Parametric timber demonstrator: 2D layout, 3D assembly and component wireframe used to generate fabrication data.</em>
</p>

### Markerless workpiece detection

The detector is tuned for **light timber on a dark workbench**:

- **Candidate masks:**
  - CLAHE-equalised grey with a dynamic percentile threshold
  - low HSV saturation
  - LAB lightness
  - morphological open/close
  - Canny edges, kept only near light regions
- **Candidate scoring** combines several cues:
  - area
  - rectangularity
  - solidity
  - local contrast against the table
  - brightness
  - aspect ratio
  - consistency with the previous frame
- **Shape:** the best contour is approximated by an oriented quadrilateral.
- **Stabilisation:**
  - exponential smoothing of the corners, `α = 0.16`
  - rejection of sudden jumps
  - a hold of up to 35 missed frames
- **Freeze:** `I` locks the current registration and `R` releases it.

### AI tool perception

| Model | Class 0 | Class 1 | Class 2 | Used for |
|---|---|---|---|---|
| `best_Drill.pt` | Drill handle | Drill body | **Drill tip** | Drilling axis from body centre to tip centre |
| `best_Saw.pt` | Saw handle | Saw metal body | **Saw teeth** | Cutting edge and plane |

- **Drill mode:**
  - Direction: $\hat d = (p_t - p_b)/\lVert p_t - p_b\rVert$
  - Angle: $\theta_d = \operatorname{atan2}(y_t - y_b,\, x_t - x_b)$
  - Experimental depth: $Z \approx fL/l_p$, with $f = 800$ px and $L = 10$ cm
- **Saw mode:** the teeth ROI goes through Canny, then probabilistic Hough lines. The longest line, extended through the box centre, defines the green cutting plane and its angle.

## Results

Both models are YOLOv8n with 100 epochs, 640 × 640 input, batch size 8, CPU training and seed 0. The metrics below are on the **validation sets**; no separate test set was used.

| Metric | Saw model | Drill model |
|---|:---:|:---:|
| **mAP@0.5 (best)** | **0.894** | **0.831** |
| Best F1 (confidence) | 0.89 (0.43) | 0.80 (0.29) |
| AP@0.5: handle | 0.779 | 0.981 |
| AP@0.5: body | 0.985 | 0.899 |
| AP@0.5: tip / teeth | 0.920 | 0.612 |
| Final-epoch mAP@0.5 | 0.873 | 0.814 |
| Images (train / val) | 560 / 63 | 812 / 91 |

The saw teeth are found reliably. The small **drill tip** is the main limitation of the current drilling pipeline.

<details>
<summary><b>Training curves and confusion matrices (click to expand)</b></summary>

**Drill model** (`Datasets/Drill/training_results/Cybercraft_Akku_Bit_Bohrer_M_Model`)

<img src="Datasets/Drill/training_results/Cybercraft_Akku_Bit_Bohrer_M_Model/results.png" width="800">

<p>
<img src="Datasets/Drill/training_results/Cybercraft_Akku_Bit_Bohrer_M_Model/BoxPR_curve.png" width="400">
<img src="Datasets/Drill/training_results/Cybercraft_Akku_Bit_Bohrer_M_Model/confusion_matrix_normalized.png" width="400">
</p>

**Saw model** (`Datasets/Saw/training_results/Cybercraft_SAW_Model2`)

<img src="Datasets/Saw/training_results/Cybercraft_SAW_Model2/results.png" width="800">

<p>
<img src="Datasets/Saw/training_results/Cybercraft_SAW_Model2/BoxPR_curve.png" width="400">
<img src="Datasets/Saw/training_results/Cybercraft_SAW_Model2/confusion_matrix_normalized.png" width="400">
</p>

In these plots, `class_0/1/2` and `saw_class_0/1/2` stand for *handle / body / tip* and *handle / metal body / teeth*.
</details>

<p align="center">
  <img src="docs/images/paper_fig11_demonstrator.jpg" alt="Completed parametric timber demonstrator" width="420">
  <img src="docs/images/test_assembly_result.jpg" alt="Test assembly built during the practical test" width="420"><br>
  <em>Parametric timber demonstrators fabricated and assembled through the SMARTBench workflow.</em>
</p>

## Repository structure

```text
SMARTBench/
├── Project_Implementation/
│   ├── SMARTBench.py          # main AR application
│   ├── best_Drill.pt          # trained drill model (YOLOv8n)
│   ├── best_Saw.pt            # trained saw model (YOLOv8n)
│   └── 10.jpg                 # logo shown in the overlay
├── Datasets/
│   ├── Drill/
│   │   ├── Train.py           # dataset builder + training script
│   │   ├── data.yaml          # class definition
│   │   └── training_results/  # metrics, curves, weights
│   └── Saw/
│       ├── Train.py
│       ├── data.yaml
│       └── training_results/
├── Rhino_Files/               # three parametric timber configurations (.3dm)
├── docs/images/               # figures used in this README
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

> The raw image datasets (903 drill images, 623 saw images) are **not included**. They show members of the course team. You can request them from the author for research purposes.

## Installation

```bash
git clone https://github.com/MohamedWARamadan/SMARTBench.git
cd SMARTBench
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Hardware:**
- Windows PC; the camera opener uses DirectShow or Media Foundation.
- One to three USB cameras.
- A dark, matte work surface.
- Light-coloured timber.

## Usage

```bash
cd Project_Implementation
python SMARTBench.py
```

1. Select a `.3dm` file, for example from `Rhino_Files/`.
2. Place a timber piece on the bench and wait until the green outline locks onto it.
3. Choose the component with **Previous / Next** and the projection plane with **XY / XZ / YZ**.
4. Press `I` to freeze the registration, then switch to **DRILL** or **SAW**.

| Key | Action | Key | Action |
|---|---|---|---|
| `1` `2` `3` | Plane XY / XZ / YZ | `d` / `s` | Drill / saw mode |
| `n` / `p` | Next / previous component | `i` / `r` | Freeze / reset registration |
| `c` | Switch main camera | `m` | Show wood-mask debug window |
| `v` | Single ↔ grid view | `f` | Fullscreen |
| `Esc` | Exit | | |

## Preparing your own Rhino model

1. Put every timber component on a layer whose name contains **`original wood`**.
2. Put drill positions as **points** on a layer named **`drill coordinate + vector`**.
3. Put cut paths as **polylines** on a layer named exactly **`cut`**.
4. Save as `.3dm` and open it from SMARTBench.

The repository includes three configurations: `Design1`, `Design2` and `SMARTBench_timber pieces_26-06-12`. The demonstrators range from 42 elements with 40 dowels (≈ 45 × 40 × 51 cm) to 66 elements with 68 dowels (≈ 93 cm high).

<p align="center">
  <img src="docs/images/design_variants_long.jpg" alt="Design variants of the parametric workbench structure" width="900"><br>
  <img src="docs/images/design_variants_cube.jpg" alt="Colour and form studies of the cube module" width="900"><br>
  <em>Parametric design studies: wireframe, shaded, side and colour variants.</em>
</p>

## Training the models

`Datasets/Drill/Train.py` and `Datasets/Saw/Train.py` do the following:

1. Collect the image/label pairs.
2. Make a 90 / 10 train/val split.
3. Build a YOLO-ready folder.
4. Write `data.yaml`.
5. Train YOLOv8n.

Set `ROOT` at the top of each script to your dataset folder. Each image needs a YOLO `.txt` label with the same file name.

```bash
pip install ultralytics
python Datasets/Drill/Train.py
```

The training hyperparameters (`args.yaml`) and per-epoch metrics (`results.csv`) of the released models are in `training_results/`.

## Building the workbench

The physical workbench was built by the course team from reused pallets. It has a black-painted work surface for high timber contrast, a camera mast and an integrated technology area.

<p align="center">
  <img src="docs/images/build_models.jpg" alt="Early form models" width="900"><br>
  <em>Early form models: proportion, connection and assembly-principle studies.</em><br><br>
  <img src="docs/images/build_workbench.jpg" alt="Workbench construction from pallets" width="900"><br>
  <em>From pallets to workbench: material, raw body, assembled frame and painted dark work surface.</em><br><br>
  <img src="docs/images/build_details.jpg" alt="Construction details" width="700"><br>
  <em>Construction details of the slatted timber module.</em>
</p>

<p align="center">
  <img src="docs/images/concept_rendering.jpg" alt="Concept visualisation of the smart workbench" width="520"><br>
  <em>Concept visualisation of the smart workbench with overhead camera and step-by-step AR guidance.</em>
</p>

## Limitations and future work

SMARTBench is a **research prototype**. The physical trials show that the parts work together end to end. They do not yet show calibrated accuracy.

**Current limitations:**
- Registration is image-based (2D) and does not track the workpiece in 6DoF.
- The camera views are not metrically fused.
- The depth estimate is uncalibrated.
- The wood detector assumes a dark, controlled background.

**Planned next steps:**
- Quantitative registration and fabrication-error measurements.
- A larger drill-tip dataset, or keypoint/segmentation models.
- Multi-camera calibration and 3D triangulation.
- 6DoF tool tracking.
- Controlled user studies.
- Wearable AR.

## Citation

If you use SMARTBench in your work, please cite this repository:

```bibtex
@software{ramadan_smartbench_2026,
  author  = {Ramadan, Mohamed W. A. and Linner, Thomas and Weininger, Florian},
  title   = {{SMARTBench}: An AI-Enhanced Augmented Reality Framework for Interactive Parametric Timber Fabrication},
  year    = {2026},
  month   = jul,
  url     = {https://github.com/MohamedWARamadan/SMARTBench},
  note    = {OTH Regensburg}
}
```

A journal article describing SMARTBench is in preparation. This section will be updated once it is published.

## Team and acknowledgements

SMARTBench was developed at **OTH Regensburg**:
- Faculty of Civil Engineering
- Laboratory for Automation and Robotics in Construction (LARC)
- LabDAB – Lab for Digital and Applied Building Construction

**Author and software:** Mohamed W. A. Ramadan
**Co-authors:** Thomas Linner, Florian Weininger
**Course trainers:** Prof. Christophe Barlieb, Prof. Dipl.-Ing. Florian Weininger, Mohamed W. A. Ramadan

**Course team, *Augmented Reality Crafting*, SoSe 2026:**

| Area | Members |
|---|---|
| Coding | Rudolf Kolbeck, Jonas Ferstl, Christoph Schuller, Sebastian Röhrl, Timo Köllner |
| Structure | Valentin Schramm, Luis Zeller, Annika Karl, Josef Hochgraeber, Cara Schindler |
| Workbench | Konstantin Erbacher, Eric Hagen, Andreas Frank |
| Business & marketing | Andreas Schmid, Niklas Böllmann, Patrick Peschel, Nick Schmidt |

Thanks to everyone who collected and labelled images, built the bench and tested the prototype. The course project website is at https://rsds-smarte-werkbank.netlify.app/.

## License

The source code is released under the [MIT License](LICENSE).

- **YOLO weights:** The `.pt` models were trained with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under **AGPL-3.0**. Using these weights through Ultralytics is subject to Ultralytics' licence terms.
- **Logo:** The OTH Regensburg logo in `Project_Implementation/10.jpg` is a trademark of OTH Regensburg. It is included only for the application overlay and is not covered by the MIT license.
