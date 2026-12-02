# Facial Emotion Recognition using CNN and Geometric Features with Decision-Level Fusion

A facial emotion recognition system that combines **facial appearance
information learned by a Convolutional Neural Network (CNN)** with
**geometric facial landmark features classified using Random Forest**.
The two branches are combined using probability-based decision-level
fusion and presented through a Streamlit web application.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Objectives](#objectives)
-   [System Architecture](#system-architecture)
-   [Dataset](#dataset)
-   [Technology Stack](#technology-stack)
-   [Methodology](#methodology)
-   [Experimental Results](#experimental-results)
-   [Web Application](#web-application)
-   [Repository Structure](#repository-structure)
-   [Model Files](#model-files)
-   [Installation and Local Setup](#installation-and-local-setup)
-   [Running the Application](#running-the-application)
-   [Deployment and Model Hosting](#deployment-and-model-hosting)
-   [Limitations](#limitations)
-   [Future Improvements](#future-improvements)
-   [Conclusion](#conclusion)
-   [Links](#links)

## Project Overview

Facial expressions provide useful visual cues about human emotions. This
project explores facial emotion recognition by combining two
complementary approaches:

1.  **Appearance-based recognition:** A CNN learns visual patterns from
    facial images, such as expression-related texture and shape
    patterns.
2.  **Geometry-based recognition:** dlib detects 68 facial landmarks.
    Geometric measurements derived from the landmarks are classified by
    a Random Forest model.

The predicted class probabilities from both branches are combined
through **decision-level fusion**. If facial landmarks cannot be
detected, the system can fall back to the CNN prediction.

The application accepts an image of a face and displays the predicted
emotion, confidence, branch predictions, and fusion information.

## Objectives

-   Recognize facial expressions across seven emotion categories.
-   Train an appearance-based CNN using FER-2013 facial images.
-   Extract facial landmarks and engineered geometric features using
    dlib.
-   Train a machine-learning classifier for the geometry branch.
-   Combine the branch predictions using decision-level probability
    fusion.
-   Evaluate the geometry branch using classification metrics and
    experiments.
-   Build a web interface for image-based emotion prediction.
-   Deploy the application and host large model artifacts separately
    from the source repository.

## System Architecture

``` text
                         Input facial image
                                  |
                    Image preprocessing
                                  |
                   +--------------+--------------+
                   |                             |
           Appearance branch             Geometry branch
                   |                             |
             48 x 48 grayscale            dlib face detection
                   |                             |
                 CNN                    68 facial landmarks
                   |                             |
          CNN class probabilities      25 geometric features
                                                 |
                                          Feature scaler
                                                 |
                                          Random Forest
                                                 |
                                     Geometry probabilities
                   |                             |
                   +--------------+--------------+
                                  |
                       Decision-level fusion
                                  |
                         Predicted emotion
                                  |
                         Streamlit interface
```

### Appearance branch --- CNN

The CNN is trained on FER-2013 facial images. Its input is a **48 × 48
grayscale image** and it produces probabilities for the seven emotion
classes.

The saved CNN model is:

`models/appearance_cnn_fixed.keras`

### Geometry branch --- dlib and Random Forest

The geometry branch uses the pretrained dlib 68-point facial landmark
predictor to locate facial points around the eyebrows, eyes, nose,
mouth, and jawline.

The landmark coordinates are used to calculate **25 engineered geometric
features**. The features are scaled and passed to a trained Random
Forest classifier, which produces emotion probabilities.

The geometry model artifact contains the trained model, scaler,
feature-column information, and emotion class order.

### Decision-level fusion

The system combines the two branches' class probability distributions
using a weighted average:

\[
P\_{`\text{fused}`{=tex}}=`\alpha `{=tex}P\_{`\text{CNN}`{=tex}}+(1-`\alpha`{=tex})P\_{`\text{Geometry}`{=tex}}
\]

Where:

-   (P\_{`\text{CNN}`{=tex}}) is the CNN probability distribution.
-   (P\_{`\text{Geometry}`{=tex}}) is the geometry branch probability
    distribution.
-   (`\alpha`{=tex}) is the CNN weight.
-   (1-`\alpha`{=tex}) is the geometry weight.

The fusion configuration is stored in `results/fusion_config.json`. The
configured weights should sum to 1.0.

When geometry prediction is unavailable because a face or landmarks
cannot be detected, the system uses the CNN-only fallback.

## Dataset

The project uses the **FER-2013 (Facial Expression Recognition 2013)**
dataset.

The dataset contains seven emotion classes:

1.  Angry
2.  Disgust
3.  Fear
4.  Happy
5.  Sad
6.  Surprise
7.  Neutral

Dataset partition sizes used in the project:

  Partition     Images
  ----------- --------
  Training      28,709
  Test           7,178

The CNN uses 48 × 48 grayscale facial images. The geometry branch
extracts landmarks and geometric features from images where dlib
successfully detects and predicts the face landmarks.

> The dataset itself is not included in this repository. Obtain FER-2013
> from its authorized source and place it in the expected local data
> directory.

## Technology Stack

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  TensorFlow / Keras                  CNN training and inference

  dlib                                Face detection and 68-point
                                      landmark prediction

  OpenCV                              Image loading, resizing, grayscale
                                      conversion, and processing

  NumPy                               Numerical operations

  Pandas                              Feature data preparation

  Scikit-learn                        Random Forest, scaling, and
                                      evaluation

  Joblib                              Saving and loading the geometry
                                      model

  Matplotlib / Seaborn                Visualizations and evaluation plots

  Streamlit                           Web application

  Hugging Face Hub                    Hosting and downloading large model
                                      artifacts

  Jupyter Notebook                    Experimentation and model
                                      development
  -----------------------------------------------------------------------

## Methodology

### 1. Data preparation

FER-2013 images are organized into training, validation, and test
partitions. The CNN uses grayscale images resized to 48 × 48 pixels.

### 2. CNN training

A CNN is trained to learn appearance-based emotion features from the
facial images. Training uses multiple epochs and validation performance
to select the best checkpoint.

### 3. Landmark extraction

The geometry pipeline uses dlib's frontal face detector and pretrained
68-point shape predictor. Landmark coordinates are extracted for images
where detection succeeds.

### 4. Geometric feature engineering

Measurements derived from landmark coordinates represent relationships
and distances between facial regions. The final geometry representation
contains 25 features.

### 5. Random Forest classification

The geometry features are scaled and supplied to a Random Forest
classifier. The classifier predicts a probability for each emotion
class.

### 6. Probability alignment and fusion

The CNN and geometry probabilities are aligned to the same seven emotion
labels and combined using the configured fusion weights.

### 7. Prediction and fallback

The application returns a fused prediction when geometry is available.
If geometry detection fails, it returns the CNN prediction.

## Experimental Results

### Geometry branch --- FER-2013 test set

The dlib geometry branch was evaluated on the official test partition.

  -----------------------------------------------------------------------
  Metric                                                           Result
  ------------------------------ ----------------------------------------
  Official test images                                              7,178

  Successfully extracted                                            5,378
  landmark samples               

  Landmark extraction coverage                                     74.92%

  Random Forest accuracy on                                        56.32%
  successfully processed samples 

  Macro F1-score                                                   0.5180

  Weighted F1-score                                                0.5531

  Overall accuracy counting                           Approximately 42.2%
  failed detections as incorrect 
  -----------------------------------------------------------------------

The 56.32% accuracy is calculated only on images where landmark
extraction succeeded. The approximately 42.2% result counts failed
detections as incorrect across the full test set.

### Geometry facial-region experiment

  Facial region                  Macro F1-score
  ---------------------------- ----------------
  Lower face (mouth and jaw)             0.4497
  Upper face                             0.3485
  Nose                                   0.3154

The combined 25-feature geometry model achieved a best validation macro
F1-score of **0.4947** among the evaluated feature configurations.

### CNN branch

  Metric                                  Result
  -------------------------- -------------------
  Training images                         28,709
  Input size                   48 × 48 grayscale
  Training epochs                             40
  Best validation accuracy     63.85% (epoch 39)

**Note:** 63.85% is the best validation accuracy. It should not be
reported as CNN test accuracy. A separately completed CNN test
evaluation is required before making a test-accuracy claim.

### Interpretation

The experiments show that geometry-based features can provide useful
expression information, but landmark extraction does not succeed for
every test image. The appearance branch can provide a prediction when
geometry is unavailable. Fusion is intended to combine complementary
information; the final fusion performance should be reported only after
evaluation on a held-out test set using the same preprocessing and class
ordering as training.

## Web Application

The project includes a Streamlit application for image-based facial
emotion recognition.

The interface supports:

-   Uploading a facial image.
-   Displaying the uploaded image.
-   Predicting an emotion using the fusion system.
-   Showing CNN, geometry, and fused predictions when available.
-   Displaying confidence and class probability information.
-   Showing the fusion weights and CNN-only fallback status.

The app loads the model through Streamlit's resource cache so model
artifacts can be reused across app reruns.

## Repository Structure

``` text
MiniProject/
├── artifacts/
├── cache/
├── assets/
│   ├── shape_predictor_68_face_landmarks.dat
│   └── style.css
├── data/
│   ├── FER-2013/
│   ├── manifests/
│   └── processed/
├── demo_images/
├── fusion/
│   └── Decision_Level_Fusion.ipynb
├── models/
│   ├── appearance_cnn_fixed.keras
│   └── dlib_geometry_model_expanded.joblib
├── results/
│   ├── fusion_config.json
│   ├── audits/
│   ├── experiments/
│   └── predictions/
├── app.py
├── fusion_model.py
├── Emotion_Recognition_CNN.ipynb
├── Geometry_Branch.ipynb
├── README.md
├── requirements.txt
├── packages.txt
├── static/
└── .gitignore
```

Large model artifacts and the dlib predictor are hosted separately and
may be downloaded by `fusion_model.py` when they are not available
locally. Exact local folders may include additional notebooks, generated
reports, and experiment outputs.

## Model Files

The system uses the following artifacts:

  -----------------------------------------------------------------------------
  File                                      Purpose
  ----------------------------------------- -----------------------------------
  `appearance_cnn_fixed.keras`              Trained appearance-based CNN

  `dlib_geometry_model_expanded.joblib`     Geometry Random Forest, scaler,
                                            feature metadata, and class labels

  `shape_predictor_68_face_landmarks.dat`   Pretrained dlib 68-point landmark
                                            predictor

  `fusion_config.json`                      Fusion weights and emotion class
                                            configuration
  -----------------------------------------------------------------------------

The geometry model and CNN must use compatible emotion class ordering
for probability fusion. The geometry feature count is 25, and the CNN
expects an input shape of 48 × 48 × 1.

## Installation and Local Setup

### Prerequisites

-   Python 3.12 recommended for the deployment environment
-   Git
-   pip
-   A supported Windows, Linux, or macOS environment

### 1. Clone the repository

``` bash
git clone https://github.com/satyanandadey/facial-emotion-recognition.git
cd facial-emotion-recognition
```

### 2. Create and activate a virtual environment

Windows:

``` bash
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

Some packages, particularly dlib, may require platform-specific
dependencies. The deployment requirements use a compatible dlib binary
package for the hosted environment.

### 4. Prepare the model artifacts

The application can download the required public model artifacts from
the Hugging Face model repository when they are not present locally.

For offline use, place the required model files in their expected
folders:

``` text
models/appearance_cnn_fixed.keras
models/dlib_geometry_model_expanded.joblib
assets/shape_predictor_68_face_landmarks.dat
results/fusion_config.json
```

### 5. Prepare the dataset for training

Place FER-2013 in the directory structure expected by the notebooks,
typically under:

``` text
data/FER-2013/
```

The dataset is needed for training and reproducing experiments. It is
not required for ordinary inference if the pretrained artifacts are
available.

## Running the Application

From the project root, run:

``` bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in a
browser, upload an image containing a face, and run the prediction.

## Deployment and Model Hosting

### GitHub

The source code, notebooks, application, configuration, and selected
experiment outputs are maintained in the GitHub repository:

[Facial Emotion Recognition ---
GitHub](https://github.com/satyanandadey/facial-emotion-recognition)

Large model files are excluded from Git to avoid storing large binary
artifacts in the source repository.

### Hugging Face

Large trained model artifacts are hosted in the Hugging Face repository:

[Facial Emotion Recognition Models --- Hugging
Face](https://huggingface.co/satyananada/facial-emotion-recognition-models)

The model loader uses `huggingface_hub` to retrieve the required files
when they are not available locally. The repository should remain
accessible to the deployment environment.

### Streamlit Community Cloud

The web application is deployed at:

[Open the Facial Emotion Recognition
App](https://facial-emotion-recognition-hz.streamlit.app/)

The deployment uses `app.py` as the main entry point and installs
dependencies from `requirements.txt`. System packages required by the
deployment are listed in `packages.txt`.

## Limitations

-   dlib landmark extraction fails on some images, resulting in geometry
    unavailability.
-   Geometry-only classification cannot represent all appearance
    information in facial images.
-   Expressions can be subtle and may overlap between emotion
    categories.
-   Head pose, lighting, occlusion, image quality, and facial
    differences can affect detection and classification.
-   CNN validation accuracy is not equivalent to test accuracy or
    real-world accuracy.
-   The final fusion performance depends on consistent preprocessing,
    class ordering, and evaluation on unseen data.
-   Emotion recognition from a single image is an estimate and should
    not be treated as a definitive statement about a person's internal
    emotional state.

## Future Improvements

-   Complete and document a separate CNN test-set evaluation.
-   Evaluate the fused model on a held-out test set and compare it with
    each individual branch.
-   Verify CNN preprocessing consistency between training and
    deployment.
-   Analyze fusion weights and performance by emotion class.
-   Improve robustness to landmark detection failures and varied face
    poses.
-   Optimize inference memory and latency for concurrent users.
-   Add additional evaluation on varied real-world images while
    considering privacy and dataset bias.

## Conclusion

This project implements a facial emotion recognition pipeline that
combines CNN-based appearance learning with dlib-based geometric feature
analysis. The geometry branch uses 68 facial landmarks and 25 engineered
features with a Random Forest classifier. The CNN learns visual features
from 48 × 48 grayscale FER-2013 images. Their class probabilities are
combined through decision-level fusion, with CNN-only fallback when
geometry cannot be computed.

The project includes model development notebooks, saved model artifacts,
a fusion module, and a Streamlit web application. It demonstrates an
end-to-end workflow from dataset preparation and feature extraction to
model inference and web deployment.

## Links

-   **GitHub repository:**
    https://github.com/satyanandadey/facial-emotion-recognition
-   **Hugging Face model repository:**
    https://huggingface.co/satyananada/facial-emotion-recognition-models
-   **Live Streamlit app:**
    https://facial-emotion-recognition-hz.streamlit.app/
