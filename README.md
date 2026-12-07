# Quality control of anatomical landmark detection in lower-limb radiographs using Siamese similarity-embedding comparisons

<p align="center">
  <a href="https://www.sciencedirect.com/science/article/pii/S0952197626029659"><img src="https://img.shields.io/badge/Paper-2026-B31B1B.svg" alt="Paper"></a>
  <a href="https://github.com/ETRO-MIT/SIAMESE_QC?tab=Apache-2.0-1-ov-file"><img src="https://img.shields.io/badge/License-Apache2.0-blue.svg" alt="License"></a>

</p>


<p align="center">
  <img src="assets/siamese_qc.png" alt="Overview of the Siamese quality control framework" width="800">
</p>

## Table of Contents

- [About](#about)
- [Citation](#citation)
- [Environment](#environment)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Results](#results)
- [License](#license)
- [Contact](#contact)
- [Acknowledgements](#acknowledgements)
- [Disclaimer](#disclaimer)

---

## About

Automatic landmark detection is increasingly adopted in medical imaging, yet erroneous predictions remain common,
requiring expert review. This repository provides a Siamese network-based quality control framework that identifies inaccurate
landmark detections and estimates the magnitude of their localization errors.

Using a contrastive loss during training, the network learns a shared embedding space from image-patch pairs sampled 
near and far from the ground-truth position. During inference, test-patch embeddings are compared to 𝐾 nearest reference 
embeddings using a similarity metric to determine landmark correctness and estimate distance to the ground-truth position.

This repository provides:

- Inference code for quality control of supplied femoral trochlear notch detections in full-leg radiographs; landmark
coordinates must be provided by an [external detector](https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR).
- Three inference methods: Siamese embedding comparison against a reference library (LoE), direct error regression, and
inaccurate-detection classification.
- Image preprocessing and patch extraction, with outputs including QC scores, review flags, and supported
localization-error estimates.

---

## Citation

If you use this code, please cite:

```bibtex
@article{AMADORSANCHEZ2027116681,
title = {Quality control of anatomical landmark detection in lower-limb radiographs using Siamese similarity-embedding comparisons},
journal = {Engineering Applications of Artificial Intelligence},
volume = {187},
pages = {116681},
year = {2027},
issn = {0952-1976},
doi = {https://doi.org/10.1016/j.engappai.2026.116681},
url = {https://www.sciencedirect.com/science/article/pii/S0952197626029659},
author = {Sebastián {Amador Sánchez} and Philippe {Van Overschelde} and Jef Vandemeulebroucke}
}
```

For a detailed description of the methodology and results, refer to the associated project publication: [Quality control of anatomical landmark detection in lower-limb radiographs using Siamese similarity-embedding comparisons](https://www.sciencedirect.com/science/article/pii/S0952197626029659)

---

## Environment

| Dependency | Package requirement | Version pinned in `requirements.txt` |
|------------|---------------------|--------------------------------------|
| Python     | >=3.10              |                                      |
| PyTorch    | >=2.2               | 2.2.2                                |
| SimpleITK  | >=2.2               | 2.4.0                                |

The commands below use macOS or Linux shell syntax. See [pyproject.toml](pyproject.toml) for all package requirements 
and [requirements.txt](requirements.txt) for the pinned inference dependencies.

---

## Repository Structure

```text
.
├── assets/
├── src/
│   ├── siamese_qc/
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── assets.py
│   │   ├── inference.py
│   │   ├── models.py
│   │   ├── pipeline.py
│   │   └── preprocessing.py
│   └── tools/
│       └── download_assets.py
├── .gitignore
├── changelog.md
├── README.md
├── pyproject.toml
└── requirements.txt
```

---

## Installation
### Install the package

Clone the branch and create a virtual environment.

```bash
git clone --branch "(WIP)Demo_mendeley_data" https://github.com/ETRO-MIT/SIAMESE_QC.git
cd SIAMESE_QC
python3 -m venv .venv
source .venv/bin/activate       # Linux/macOS
```
Install the package from the repository root.

```bash
python -m pip install -e .
```

To use the pinned inference dependency versions, install the package with the constraints file.

```bash
python -m pip install -c requirements.txt -e .
```

### Download model assets
Download the assets from the [Hugging Face model repository](https://huggingface.co/samador7/siamese-qc-v1) and place 
them under `weights/` as shown below.

```text
weights/
├── Siamese/
│   ├── Weights/
│   │   └── siamese_euclidean_2p5mm.pth
│   └── Library/
│       └── loe_euclidean.parquet
├── Classification/
│   ├── Weights/
│   │   └── classification.pth
│   └── Isotonic weights/
│       └── classification_calibration.json
└── Regression/
    └── Weights/
        └── regression.pth
```

| Method          | CLI arguments for model assets                                                                                                                                                                   |
|-----------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| LoE (Euclidean) | `--weights weights/Siamese/Weights/siamese_euclidean_2p5mm.pth` and `--reference weights/Siamese/Library/loe_euclidean.parquet`                                                                  |
| Regression      | `--weights weights/Regression/Weights/regression.pth`                                                                                                                                            |
| Classification  | `--weights weights/Classification/Weights/classification.pth`. For calibrated distance estimates, add `--calibration "weights/Classification/Isotonic weights/classification_calibration.json"`. |

---

## Quickstart

Before running inference, provide:

- A full-leg radiograph.
- Landmark coordinates and knee bounding boxes produced by an [external detector](https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR), saved as `detections.csv` in
the original image's pixel coordinates. Here, `x` is the column, `y` is the row, and `side` identifies the patient's left or right knee. The `id` column is optional.

For example, `detections.csv` should contain:

```csv
id,x,y,xmin,ymin,xmax,ymax,side
right_notch,850,2100,650,1850,1100,2350,right
left_notch,1800,2105,1550,1850,2050,2350,left
```

Run regression inference from the repository root. Replace the example paths with your files.

```bash
python -m siamese_qc --method regression \
  --weights weights/Regression/Weights/regression.pth \
  --image full_leg.mha --points detections.csv \
  --intensity-divisor 255 --output outputs/regression.csv
```

Set `--intensity-divisor` to `255` for 8-bit intensities or `1` for data already scaled to [0, 1].
For raster images or images without calibrated spacing metadata, supply `--spacing SX SY` in mm/pixel
or `--condyles RX1 RY1 RX2 RY2 LX1 LY1 LX2 LY2` with the two condylar endpoints for each knee in source-image pixels.

The output CSV preserves the input columns and row order. The `score` is a distance estimate in millimeters
for LoE and regression and the probability of an inaccurate detection for classification. When classifier calibration
is supplied, the output also includes a calibrated distance estimate. An `inaccurate` value of `True` flags a detection for review.

### Running the demo

The local `demo.py` script runs quality control on both knees of case `34_0` from the
[Mendeley dataset](https://data.mendeley.com/datasets/bpvj6xczm2/3).

Save the original radiograph as `examples/34_0.png` or pass its location with `--image`.
Use the original 2860 × 6951 pixel image. Resizing, cropping, mirroring, or rotating it would invalidate the built-in coordinates and knee regions.

The required model assets must already be placed in `weights/`:

- LoE: `weights/Siamese/Weights/siamese_euclidean_2p5mm.pth` and
  `weights/Siamese/Library/loe_euclidean.parquet`
- Regression: `weights/Regression/Weights/regression.pth`
- Classification: `weights/Classification/Weights/classification.pth`

From the repository root, view the available options and run the default LoE demo:

```bash
python demo.py --help
python demo.py --method loe --device cpu
```

To point to a copy of case `34_0` or override a checkpoint path, use the following options.

```bash
python demo.py --image /path/to/34_0.png --method loe --device cpu
python demo.py --method regression --weights /path/to/regression.pth --device cpu
python demo.py --method classification --weights /path/to/classification.pth --device cpu
```

By default, the demo writes one CSV per run. The filename includes the method and a UTC timestamp, for example 
`outputs/demo_loe_20261207T173045.csv`. Runs with the same method and timestamp get a numeric suffix
such as `_2`. Use `--output /path/to/results.csv` to write to an exact path. An explicit path replaces an existing
file at that location.

#### Optional classification calibration

Use the calibration JSON from the same Hugging Face release as the classifier checkpoint. Quote the path because
the directory name contains a space.

```bash
python demo.py --method classification --device cpu --calibration "weights/Classification/Isotonic weights/classification_calibration.json"
```

The JSON contains 10 fitted isotonic mappings from the classifier logit to an estimated localization error in
millimeters. With calibration, the CSV adds `distance_mm` (the mean of the 10 estimates) and `distance_std_mm`
(the population standard deviation across them). The classification probability and `inaccurate` flag are the
same with or without calibration.

#### Expected demo results

With the released assets on CPU, case `34_0` gives the following scores, rounded to four decimal places.

| Method         | Score unit  | Right knee (`34_0_k5`) | Left knee (`34_0_k6`) |
|----------------|-------------|-----------------------:|----------------------:|
| LoE            | mm          |                 0.6969 |                0.7119 |
| Regression     | mm          |                 0.8360 |                0.7456 |
| Classification | Probability |                 0.0152 |                0.0163 |

The demo estimates a spacing of about `0.155419 mm/pixel` from the bilateral condylar coordinates. All six
predictions report `inaccurate=False`. With the calibration JSON, the classification demo also estimates a distance of 
1.410 mm (SD 0.077 mm) for the right knee and 1.426 mm (SD 0.055 mm) for the left knee.

#### Visualize the demo

Run the Library of Embeddings (LoE) model on CPU with the overlay enabled.

```bash
python demo.py --method loe --device cpu --plot
```

The overlay below shows the two knee crops from case `34_0`. Each cross marks the supplied trochlear-notch
point. LoE estimates a distance of **0.6969 mm** for the right knee and **0.7119 mm** for the left knee.
Both report `inaccurate=False`. The neighbor distance SD describes the spread of distances among the
retrieved reference examples. The `--plot` flag saves an `_overlay.png` file beside the CSV. For classification with 
calibration enabled, the overlay also shows the mean distance and the standard deviation across calibration mappings.

## Results

The study evaluated femoral trochlear notch detections in full-leg radiographs, optimized key hyperparameters,
and compared two inference strategies.

- A library of embeddings from patches sampled at known distances from the ground truth
- Reference embeddings derived from landmark-centered patches.

The clinical relevance of localization errors was assessed using directional landmark perturbations and a sensitivity
analysis of phenotype assignment.

The performance of the LoE methodology is illustrated in the figure below. The landmark-detection algorithm achieved
high accuracy, with a median Euclidean distance error of 1.00 mm (IQR: 0.73–1.32 mm).

<figure style="text-align: center;">
  <img src="assets/Comparrison_of_Euclidean_localization_error.png" alt="Measured Euclidean localization error versus the LoE estimate" width="800">
  <figcaption><strong>Figure 1:</strong> Comparison of the Euclidean localization error produced by the landmark detection algorithm (y-axis) with the
  distance estimated by the Siamese network using the Library of embeddings (x-axis).</figcaption>
</figure>

Figure 2 shows the highest CPAK class-change rates for both leg sides.

<figure style="text-align: center;">
  <img src="assets/cpak_class_change_rate.png" alt="CPAK class-change rate following controlled trochlear-notch displacement" width="800">
  <figcaption><strong>Figure 2:</strong> CPAK class-change rate following controlled displacement of the ground-truth femoral trochlear notch. Medial
  and lateral perturbations produced more class changes than superior and inferior perturbations, with changes exceeding
  10% of cases at 2.0 mm.</figcaption>
</figure>


## License

- **Inference code** (`*.py` and related scripts): licensed under the [Apache License 2.0](LICENSE).
- **Model weights** (`*.pth`): licensed under the [Creative Commons Attribution Non Commercial Share Alike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).


## Contact

- Maintainer: Sebastian Amador Sanchez
- Department: [ETRO, Vrije Universiteit Brussel](https://www.etrovub.be/)
- Email: sebastian.amador.sanchez@vub.be


## Acknowledgements

<p align="left">
  <img src="assets/VUB-ETRO_RGB.png" alt="VUB-ETRO Department logo" width="120">
</p>

This work was funded by the Innoviris grant [BHF / 2020-RDIR-6a] of the Brussels-Capital Region, as part of the
project ANTICIPATE on Augmented Intelligence in Orthopaedics Treatments. All authors approved the version of the
manuscript to be published.


## Disclaimer
⚠️
- Active maintenance of this repository is not guaranteed.
- The provided models/code are intended for **research purposes** only and have not been validated for clinical or commercial use.
