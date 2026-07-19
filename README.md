# Plant Leaf Disease Detection System (VAMDC)

An end-to-end deep learning system for the automated detection and diagnosis of foliar diseases in three economically significant crops — bell pepper, potato, and tomato. The system combines a fine-tuned convolutional neural network, a curated and deduplicated image dataset, a FastAPI inference service, and a browser-based client application. In the shipped frontend, the application is branded **VAMDC**.

## Table of Contents

1. [Overview](#1-overview)
2. [Key Features](#2-key-features)
3. [System Architecture](#3-system-architecture)
4. [Repository Structure](#4-repository-structure)
5. [Dataset](#5-dataset)
6. [Data Pipeline](#6-data-pipeline)
7. [Model Training](#7-model-training)
8. [Backend Service](#8-backend-service)
9. [Frontend Application](#9-frontend-application)
10. [Installation and Setup](#10-installation-and-setup)
11. [End-to-End Usage Workflow](#11-end-to-end-usage-workflow)
12. [Technology Stack](#12-technology-stack)
13. [Known Limitations and Considerations](#13-known-limitations-and-considerations)
14. [License](#14-license)
15. [Acknowledgments](#15-acknowledgments)

## 1. Overview

The system accepts a photograph of a plant leaf and returns a disease classification, a confidence estimate, an agronomic description of the condition, actionable treatment advice, and specific pesticide or fungicide recommendations. Beyond straightforward image classification, the pipeline incorporates several production-oriented safeguards that are not always present in academic plant-disease classifiers:

- A heuristic pre-classification filter that rejects images unlikely to depict plant foliage at all.
- A learned "species gate" that rejects images of species outside the supported taxonomy, rather than forcing a low-confidence guess.
- A confidence threshold that distinguishes a firm diagnosis from an inconclusive one, surfacing the top alternative predictions instead of a single unqualified label.
- A deduplication and data-quality pipeline (exact and near-duplicate removal, blur rejection, resolution filtering) applied consistently at both initial dataset preparation and incremental data ingestion.

## 2. Key Features

- **Transfer-learning classifier**: DenseNet121 (ImageNet-pretrained) fine-tuned for 15 disease/health classes spanning 3 crop species.
- **Two-phase training regime**: feature-extraction phase with a frozen backbone, followed by fine-tuning of the last 40 layers at a reduced learning rate.
- **Group-aware data splitting**: training, validation, and test splits are partitioned by sample group (derived from filename prefixes) to reduce leakage from near-duplicate images of the same physical sample.
- **Class-imbalance handling**: balanced class weighting is computed and applied during training to compensate for the uneven number of images per class.
- **Out-of-distribution species gating**: penultimate-layer embeddings are used to build per-species centroids and distance thresholds, allowing the inference service to reject leaves from unsupported species instead of misclassifying them.
- **Image quality assurance pipeline**: SHA-256 exact-duplicate detection, perceptual-hash (pHash) near-duplicate detection, Laplacian-variance blur detection, and minimum-resolution enforcement, applied both to the initial dataset and to any subsequently merged data.
- **REST inference API**: a FastAPI service exposing health-check and prediction endpoints, returning structured diagnostic payloads including descriptions, care advice, and treatment recommendations.
- **Client-side pre-validation**: the web frontend performs basic dimension and aspect-ratio checks before submitting an image, reducing unnecessary round trips to the backend.

## 3. System Architecture

```
                    ┌──────────────────────────┐
                    │   Frontend (Static SPA)  │
                    │  index.html / script.js  │
                    └────────────┬─────────────┘
                                 │  multipart/form-data (POST /predict)
                                 ▼
                    ┌──────────────────────────┐
                    │      FastAPI Backend      │
                    │        (backend/)         │
                    │  1. Leaf-image validation │
                    │  2. DenseNet121 inference │
                    │  3. Species gate check    │
                    │  4. Confidence gating     │
                    │  5. Diagnostic payload    │
                    └────────────┬─────────────┘
                                 │  loads at startup
                                 ▼
                    ┌──────────────────────────┐
                    │      Model Artifacts      │
                    │  plant_disease_densenet   │
                    │  121_final.h5             │
                    │  class_names.json         │
                    │  species_gate_stats.json  │
                    └──────────────────────────┘
                                 ▲
                                 │  produced by
                    ┌──────────────────────────┐
                    │     Training Pipeline     │
                    │          (train/)         │
                    │  clean_dataset.py         │
                    │  train_model.py           │
                    │  build_species_gate.py    │
                    └──────────────────────────┘
```

The backend loads the trained model and its supporting artifacts once, at process startup, and serves synchronous inference requests over HTTP. The training pipeline is run offline and is decoupled from the serving path; it produces the artifacts that the backend subsequently loads.

## 4. Repository Structure

```
AI-for-plant-leaf-disease-detection/
├── backend/
│   ├── app.py                # FastAPI application: routes, inference pipeline, disease knowledge base
│   ├── utils.py               # Preprocessing, class-name loading, species-gate helpers
│   └── requirements.txt       # Backend/inference runtime dependencies
├── frontend/
│   ├── index.html             # Single-page application markup
│   ├── script.js               # Upload handling, client-side validation, API integration, result rendering
│   ├── style.css               # Presentation layer
│   ├── LOGO.jpg, anhnen.jpg    # Static brand and hero imagery
│   ├── medicine/                # Reference images for recommended treatments, keyed by active ingredient
│   └── *.mp4                   # Background and explainer video assets
├── train/
│   ├── clean_dataset.py        # Initial dataset deduplication and quality filtering
│   ├── build_species_gate.py   # Standalone script to (re)generate species-gate statistics from a trained model
│   ├── train_model.py          # Data split, model definition, two-phase training, evaluation, artifact export
│   └── requirements.txt        # Training-only dependencies, layered on top of backend/requirements.txt
├── download_data.sh            # Downloads and extracts the source dataset from Google Drive via gdown
├── merge_new_data.py           # Quality-filters and merges newly collected images into the cleaned dataset
├── .gitignore
└── README.md
```

Two directories are referenced throughout the codebase but are intentionally excluded from version control via `.gitignore` and must be generated or provisioned locally:

- `dataset/` — raw and cleaned image data, plus the generated `train/`, `val/`, and `test/` splits.
- `models/` — trained model weights and derived artifacts (`.h5` files, `class_names.json`, `species_gate_stats.json`, and pipeline reports).

## 5. Dataset

The class taxonomy follows the PlantVillage naming convention and covers 15 classes across 3 crop species: 12 disease classes and 3 healthy-baseline classes.

| Species | Class Label (as used in the model) | Condition |
|---|---|---|
| Bell pepper | `Pepper__bell___Bacterial_spot` | Bacterial spot |
| Bell pepper | `Pepper__bell___healthy` | Healthy |
| Potato | `Potato___Early_blight` | Early blight |
| Potato | `Potato___Late_blight` | Late blight |
| Potato | `Potato___healthy` | Healthy |
| Tomato | `Tomato_Bacterial_spot` | Bacterial spot |
| Tomato | `Tomato_Early_blight` | Early blight |
| Tomato | `Tomato_Late_blight` | Late blight |
| Tomato | `Tomato_Leaf_Mold` | Leaf mold |
| Tomato | `Tomato_Septoria_leaf_spot` | Septoria leaf spot |
| Tomato | `Tomato_Spider_mites_Two_spotted_spider_mite` | Two-spotted spider mite |
| Tomato | `Tomato__Target_Spot` | Target spot |
| Tomato | `Tomato__Tomato_YellowLeaf__Curl_Virus` | Yellow leaf curl virus |
| Tomato | `Tomato__Tomato_mosaic_virus` | Mosaic virus |
| Tomato | `Tomato_healthy` | Healthy |

For each non-healthy class, `backend/app.py` maintains a structured knowledge base consisting of a pathological description, a set of agronomic and cultural-control recommendations, and a short list of recommended active-ingredient treatments with indicative dosage and pricing information, used to populate the diagnostic response and the frontend result view.

## 6. Data Pipeline

### 6.1 Acquisition

`download_data.sh` installs `gdown`, downloads the dataset archive from Google Drive, and extracts it into `dataset/`. If the archive does not already unpack into a `dataset/PlantVillage/` folder, the script detects the single extracted top-level directory and renames it to `PlantVillage` automatically, so the result always lands at the path expected by `train/clean_dataset.py`.

```bash
bash download_data.sh
```

If the archive contains multiple top-level folders instead of one, the script cannot auto-detect the correct one and prints a warning; in that case, verify manually that the class-labeled subfolders end up directly under `dataset/PlantVillage/`.

### 6.2 Initial Cleaning — `train/clean_dataset.py`

Reads `dataset/PlantVillage/`, applies the following filters per class, and writes the retained images to `dataset/PlantVillage_cleaned/`:

1. **File-integrity check** — corrupted or unreadable files (`PIL.Image.verify`) are discarded.
2. **Minimum resolution** — images below 128×128 pixels are discarded.
3. **Blur rejection** — the variance of the Laplacian is used as a focus measure; images scoring below 30.0 are discarded as blurry.
4. **Exact-duplicate removal** — SHA-256 content hashing, applied globally across the entire dataset (not per class).
5. **Near-duplicate removal** — perceptual hashing (pHash); a candidate is discarded if its Hamming distance to any previously retained image is 8 or below.

A JSON report summarizing per-class and global retention statistics is written to `models/data_cleaning_report.json`.

```bash
python train/clean_dataset.py
```

### 6.3 Incremental Data Merging — `merge_new_data.py`

Applies the same quality filters (integrity, resolution, blur, exact- and near-duplicate detection) to a new batch of class-organized images and merges the surviving images into the existing cleaned dataset, deduplicating against both the existing corpus and the incoming batch. Filename collisions are resolved by prefixing the incoming file with a short content-hash. Newly encountered class folders are created automatically.

```bash
python merge_new_data.py --new_data /path/to/new_data_by_class
```

By default, this writes into `dataset/PlantVillage_cleaned/` and reports to `models/merge_report.json`, both resolved relative to the repository root. Optional arguments: `--cleaned_root` (override the target cleaned-dataset directory), `--report` (override the output report path), and `--skip_dedup_with_existing` (skip comparison against the existing corpus for faster, but less thorough, ingestion).

## 7. Model Training

`train/train_model.py` performs the full training procedure: data splitting, model construction, two-phase optimization, evaluation, and artifact export.

### 7.1 Train / Validation / Test Split

Images are grouped by a `sample_group_id`, derived from the portion of the filename preceding the `___` separator used in the PlantVillage naming convention, so that near-duplicate shots of the same physical leaf are kept together rather than being split across partitions. Groups (not individual images) are then split 70% train / 15% validation / 15% test, per class, using a fixed random seed for reproducibility.

### 7.2 Model Architecture

- **Backbone**: DenseNet121, ImageNet-pretrained weights, `include_top=False`, input shape 224×224×3.
- **Head**: Global Average Pooling, followed by Dense(256, ReLU), Dropout(0.5), and Dense(num_classes, Softmax).
- **Loss / optimizer**: categorical cross-entropy with Adam.

### 7.3 Two-Phase Training Procedure

| Phase | Backbone state | Epochs | Learning rate | Purpose |
|---|---|---|---|---|
| 1 — Feature extraction | Frozen | 15 | Adam default | Train the classification head on top of fixed ImageNet features |
| 2 — Fine-tuning | Last 40 layers unfrozen | 10 | 1e-5 | Adapt high-level backbone features to the leaf-disease domain |

Both phases use `EarlyStopping` (monitoring validation loss, patience of 5 epochs, restoring the best weights) and `ModelCheckpoint` (saving the best validation-accuracy checkpoint to `models/best_densenet_model.h5`).

Training-set augmentation includes rotation (±25°), width/height shift (±25%), shear (±15%), zoom (±25%), brightness variation (0.8–1.2×), and horizontal flipping; validation and test generators apply only the DenseNet preprocessing function, with no augmentation.

### 7.4 Class Imbalance Handling

Balanced class weights are computed from the training-set label distribution (`sklearn.utils.class_weight.compute_class_weight`) and supplied to both training phases, compensating for the disproportionate number of classes and images available for tomato relative to bell pepper and potato.

### 7.5 Species Gate (Out-of-Distribution Detection)

Because the classifier is only trained to discriminate among 15 classes within 3 species, an out-of-distribution image (a leaf from a fourth species, or a non-leaf image that passes the initial heuristic filter) could otherwise be forced into one of the known classes with an arbitrarily high softmax score. To mitigate this, the training pipeline builds a lightweight species-level gate:

1. Features are extracted from the penultimate layer of the trained model for every training-set image.
2. Per-species centroids (mean feature vector) are computed for pepper, potato, and tomato.
3. A per-species distance threshold is set at the 97th percentile of the Euclidean distances between each species' samples and its own centroid; a global threshold is likewise computed across all species.
4. The result — species list, centroids, thresholds, and the identity of the feature layer used — is serialized to `models/species_gate_stats.json`.

At inference time (`backend/app.py`), an incoming image's embedding is compared against all species centroids. The nearest species is accepted only if its distance falls within `SPECIES_DISTANCE_FACTOR` (0.8) times the stricter of that species' threshold and the global threshold; otherwise the request is reported as an unsupported species rather than being classified.

The gate can also be rebuilt independently of a full retraining run:

```bash
python train/build_species_gate.py
```

### 7.6 Training Artifacts

Running `train/train_model.py` to completion produces, under `models/`:

- `best_densenet_model.h5` — best checkpoint by validation accuracy.
- `plant_disease_densenet121_final.h5` — final model after both training phases.
- `class_names.json` — mapping from class index (as a string) to class label.
- `species_gate_stats.json` — species-gate centroids and thresholds, as described above.

It also renders (via Matplotlib/Seaborn) a confusion matrix over the held-out test set and a training/validation accuracy curve across both phases.

```bash
python train/train_model.py
```

## 8. Backend Service

### 8.1 Inference Pipeline

`POST /predict` executes the following sequence for each uploaded image:

1. **Content-type check** — the upload must declare an `image/*` MIME type.
2. **Leaf-image heuristic validation** (`validate_plant_image`) — the image is converted to HSV, and the proportion of pixels falling into green, yellow, or brown hue ranges (approximating healthy, early-stage-disease, and late-stage-disease foliage tones) is computed. Images below a 1% plant-color ratio, or with fewer than 20 unique RGB colors, are rejected before classification.
3. **Preprocessing and classification** — the image is resized to 224×224, passed through the DenseNet121 preprocessing function, and classified; the top-3 predictions by softmax probability are retained alongside the top-1 result.
4. **Species gating** — the predicted embedding is checked against the species gate described in Section 7.5; images assessed as belonging to an unsupported species are rejected with the nearest supported species reported for reference.
5. **Confidence gating** — predictions below a confidence threshold of 0.85 are returned as inconclusive, together with the top-3 candidate classes, rather than being presented as a firm diagnosis.
6. **Diagnostic response assembly** — for confident, in-distribution, supported-species predictions, the response is enriched with the class description, agronomic advice, and recommended treatments from the disease knowledge base; treatment reference images are inlined as base64 data URIs to avoid additional cross-origin image requests from the frontend.

### 8.2 API Reference

**`GET /`**
Liveness check. Returns a status message and a `healthy` status flag.

**`GET /health`**
Returns `status`, `model_loaded`, `num_classes`, the full list of `classes`, the `supported_species` list, and whether the species gate (`species_gate_loaded`) was successfully loaded.

**`POST /predict`**
Accepts `multipart/form-data` with a single `file` field containing an image. Returns one of the following response shapes, all with HTTP 200:

| `status` | Meaning | Notable fields |
|---|---|---|
| `skipped` (`reason: not_leaf_image`) | Failed the leaf-image heuristic | `message` |
| `skipped` (`reason: unsupported_species`) | Passed the leaf heuristic but failed the species gate | `message`, `nearest_supported_species`, `supported_species`, `top_predictions` |
| `uncertain` | Recognized species, but below the confidence threshold | `predicted_class`, `display_name`, `predicted_species`, `confidence`, `message`, `top_predictions` |
| `ok` | Confident, in-distribution diagnosis | `predicted_class`, `display_name`, `predicted_species`, `confidence_label`, `is_healthy`, `description`, `advice`, `treatments`, `top_predictions`, `supported_species` |

Errors — an invalid (non-image) content type, or an unhandled exception during processing — are returned as standard FastAPI `HTTPException` responses with status codes 400 and 500 respectively.

### 8.3 Configuration Parameters

Defined as module-level constants in `backend/app.py`:

| Parameter | Value | Effect |
|---|---|---|
| `LOW_CONFIDENCE_THRESHOLD` | 0.85 | Minimum softmax confidence to return a firm diagnosis |
| `SPECIES_DISTANCE_FACTOR` | 0.8 | Multiplier tightening the species-gate acceptance radius relative to the training-derived threshold |
| `SUPPORTED_SPECIES` | `["Pepper bell", "Potato", "Tomato"]` | Species recognized by the species gate |

CORS is scoped to an explicit allow-list of origins, read from the `ALLOWED_ORIGINS` environment variable (comma-separated), defaulting to `http://127.0.0.1:5500` and `http://localhost:5500` for local frontend development. Allowed methods are restricted to `GET` and `POST`. For a non-local deployment, set the environment variable to the actual frontend origin(s), for example:

```bash
export ALLOWED_ORIGINS="https://your-domain.example"
```

By default, the service listens on `127.0.0.1:8000` (see the `__main__` block in `app.py`), which matches the API base URL hardcoded in `frontend/script.js`.

## 9. Frontend Application

The frontend is a static single-page application (`frontend/index.html`, `frontend/script.js`, `frontend/style.css`) with no build step or framework dependency. It provides:

- A drag-and-drop and click-to-browse image upload control, with an image preview pane.
- Client-side pre-validation of minimum dimensions (100×100 px) and aspect ratio (0.2–5.0) before any network request is made.
- A loading state while the backend request is in flight.
- A structured result view presenting the predicted condition, a confidence indicator, a pathological description, a list of agronomic recommendations, and — for non-healthy, treatable predictions — a set of recommended treatment cards (name, indicative price, description, reference image).
- A top-3 prediction breakdown, and a marketing/informational section describing the AI pipeline and supported crops.

The API endpoint is currently hardcoded as `http://127.0.0.1:8000/predict`; deploying the frontend against a non-local backend requires updating this constant in `script.js`.

## 10. Installation and Setup

### 10.1 Prerequisites

- Python compatible with TensorFlow 2.16 (Python 3.9–3.11). The presence of a `.venv311` entry in `.gitignore` suggests the project was developed against Python 3.11.
- `pip` and, optionally, a virtual environment tool.
- A CUDA-capable GPU is not required but is recommended for the fine-tuning phase of model training.
- `git`, for cloning the repository.

### 10.2 Backend Setup

```bash
git clone https://github.com/Duonggz/AI-for-plant-leaf-disease-detection.git
cd AI-for-plant-leaf-disease-detection
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

`backend/requirements.txt` covers inference-time dependencies only (FastAPI, Uvicorn, TensorFlow, Pillow, ImageHash, NumPy, OpenCV, python-multipart). Running the training scripts additionally requires `scikit-learn`, `matplotlib`, and `seaborn`, which are pinned separately in `train/requirements.txt` (which itself layers on top of `backend/requirements.txt`):

```bash
pip install -r backend/requirements.txt -r train/requirements.txt
```

`download_data.sh` installs `gdown` itself at run time and does not require it to be pre-installed.

### 10.3 Dataset and Model Preparation

The backend loads its model artifacts eagerly at startup and will fail to start if they are absent, so the dataset and training pipeline (Sections 6 and 7) must be run at least once before the API can serve predictions — unless pre-trained artifacts (`plant_disease_densenet121_final.h5`, `class_names.json`, `species_gate_stats.json`) are obtained separately and placed under `models/` at the repository root.

### 10.4 Frontend Setup

No build tooling is required. The page can be opened directly in a browser or served with any static file server, for example:

```bash
cd frontend
python -m http.server 5500
```

## 11. End-to-End Usage Workflow

```bash
# 1. Acquire the source dataset (extracts to dataset/PlantVillage/)
bash download_data.sh

# 2. Clean and deduplicate the raw dataset
python train/clean_dataset.py

# 3. (Optional) Merge additional, separately collected images
python merge_new_data.py --new_data /path/to/new_data_by_class

# 4. Train the model (produces models/*.h5, class_names.json, species_gate_stats.json)
python train/train_model.py

# 5. Start the inference API
cd backend
python app.py            # or: uvicorn app:app --reload --host 127.0.0.1 --port 8000

# 6. In a separate terminal, serve the frontend on the port allowed by CORS
cd frontend
python -m http.server 5500
```

With both processes running, open the frontend in a browser, upload a leaf image, and submit it for diagnosis.

## 12. Technology Stack

| Layer | Technologies |
|---|---|
| Model / training | TensorFlow / Keras, DenseNet121, scikit-learn, NumPy, Matplotlib, Seaborn |
| Data quality pipeline | OpenCV (blur detection, color-space conversion), Pillow, ImageHash (perceptual hashing), hashlib (SHA-256) |
| Backend service | FastAPI, Uvicorn, python-multipart |
| Frontend | HTML5, CSS3, vanilla JavaScript, Font Awesome, Flaticon UIcons, Google Fonts |
| Dataset distribution | gdown (Google Drive) |

## 13. Known Limitations and Considerations

- **Fixed taxonomy**: the classifier recognizes exactly 15 classes across 3 species; any other crop, or diseases outside this taxonomy for the supported crops, cannot be diagnosed and will either be rejected by the species gate or misclassified if the gate's heuristic is bypassed.
- **Heuristic, not calibrated, out-of-distribution detection**: the species gate relies on Euclidean distance to class centroids in the penultimate feature space with a percentile-derived threshold; it is a practical approximation rather than a statistically calibrated OOD detector, and its behavior should be validated against the target deployment distribution before being relied upon in a production setting.
- **Hardcoded local API endpoint**: the frontend targets `http://127.0.0.1:8000` directly, requiring a source change to point at a non-local deployment.
- **Advisory content**: the treatment recommendations (active ingredients, dosages, indicative prices) returned by the API are informational and intended to support, not replace, guidance from a qualified agronomist or local agricultural extension service.
- **No bundled model weights**: trained model files are excluded from version control by `.gitignore`; they must be produced locally via the training pipeline or provisioned separately.

## 14. License

This repository does not currently include a license file. Until one is added, all rights are reserved by default under applicable copyright law; consider adding an explicit license (for example, MIT or Apache-2.0) to clarify the terms under which the code and trained artifacts may be reused.

## 15. Acknowledgments

- The class taxonomy and underlying imagery are based on the **PlantVillage** dataset convention for leaf-disease classification.
- The classification backbone uses **DenseNet121** with ImageNet-pretrained weights, via `tf.keras.applications`.
