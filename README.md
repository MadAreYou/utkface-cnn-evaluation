# CNN Face Image Classification

**Model optimisation, explainability and cloud-hosted inference on UTKFace**

Juraj Madzunkov · MSc Human-Centred Artificial Intelligence · TU Dublin · 2026

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/) [![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/) [![Azure](https://img.shields.io/badge/Microsoft_Azure-0078D4)](https://azure.microsoft.com/) [![Dataset](https://img.shields.io/badge/Dataset-UTKFace-006B8F)](https://github.com/aicip/UTKFace)

## Overview

This project investigates how convolutional neural network (CNN) architecture and first-layer kernel size affect the classification of UTKFace's recorded binary gender labels within a restricted image cohort. The study also examines class-specific errors, uses gradient-based saliency to explore model sensitivity, and tests the selected model through a containerised Azure deployment.

The selected CNN achieved **95.83% accuracy (115/120)** on a reserved evaluation set. All five errors were male-labelled images predicted as female. A separate Azure inference test returned 17 correct predictions out of 18. These results describe agreement with the dataset's annotations, not a person's gender identity or performance on an unrestricted population.

![Held-out, unseen and Azure performance by recorded class label](figures/class-performance.svg)

## Research design

| Stage | Approach |
| --- | --- |
| Dataset | 1,000 selected UTKFace images, 500 per recorded label; ages 20–40 inclusive, race code 3 (Indian) |
| Data quality | Filename validation and exact-byte duplicate group exclusion before sampling |
| Input | Native 200 × 200 RGB images, scaled to float32 values between 0 and 1 |
| Preprocessing | Batches of up to 32 images; random horizontal mirroring on training images only |
| Architecture exploration | Four CNN topologies, each trained for 10 epochs |
| Kernel investigation | 1 × 1, 3 × 3 and 5 × 5 first-layer kernels, reusing the 3 × 3 topology run |
| Model selection | Minimum validation categorical cross-entropy, using saved checkpoints |
| Explainability | Vanilla saliency maps targeting the predicted class |
| Deployment | TensorFlow SavedModel, TensorFlow Serving, Docker, Azure Container Registry and Azure Container Instances |

### Dataset quality and split

The original file listing contained 23,708 image files. Of these, 23,700 matched the expected label format. Filtering by age and the dataset's race code produced 2,286 candidates: 1,140 male-labelled and 1,146 female-labelled.

An exact-byte duplicate check identified 38 groups of 78 images, including six groups with conflicting gender annotations. Every image in these groups was excluded, leaving 1,089 male-labelled and 1,119 female-labelled candidates. A fixed seed of 1 was used to select 500 images per class.

| Pool | Per class | Total |
| --- | ---: | ---: |
| Training | 375 | 750 |
| Validation | 50 | 100 |
| Final evaluation | 60 | 120 |
| Unseen saliency analysis | 6 | 12 |
| Cloud inference testing | 9 | 18 |
| **Total** | **500** | **1,000** |

The filename assignments separated all five pools. The final evaluation, saliency and cloud testing images were excluded from training and model selection. Exact-byte duplicate checks and disjoint filenames do not establish that the same person cannot occur in more than one pool.

## Model exploration

Four controlled variations were trained on the same training and validation pools with Adam, categorical cross-entropy, batch size 32, seed 1 and training-only mirroring. Each run saved its minimum-validation-loss checkpoint.

| CNN topology | Parameters | Best epoch | Validation loss | Validation accuracy |
| --- | ---: | ---: | ---: | ---: |
| Baseline (16, 32 conv filters; 16 dense units) | 325,138 | 8 | 0.1909 | 94% |
| Extra convolution | 334,386 | 10 | 0.1957 | 92% |
| Wider first convolution (32 filters) | 330,194 | 10 | 0.1819 | 93% |
| Wider dense layer (32 units) | 645,186 | 10 | 0.2110 | 90% |

The wider first-convolution model had the lowest validation loss among the four topologies. The baseline was ahead by one correct validation prediction at its best-loss epoch. I carried forward the wider CNN to keep the checkpoint selection criterion consistent rather than changing the criterion after seeing the results.

![Controlled CNN topology comparison at each minimum-loss checkpoint](figures/model-comparison.svg)

### First-layer kernel investigation

The investigation changed only the first convolution kernel size while retaining the wider first-convolution topology and training setup. The original 3 × 3 run served as the reference, so there were six unique training runs in total.

| First kernel | Parameters | Best epoch | Validation loss | Validation accuracy |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1 | 329,426 | 7 | 0.2053 | 89% |
| 3 × 3 | 330,194 | 10 | 0.1819 | 93% |
| **5 × 5** | **331,730** | **8** | **0.1744** | **93%** |

The selected configuration achieved the lowest observed validation loss. Its epoch-10 validation accuracy was higher (95%), but its loss was also higher (0.2098). These are single-run comparisons on a 100-image validation set, so small differences should be interpreted with caution.

![Comparison of the three first convolution kernel sizes](figures/kernel-comparison.svg)

### Final CNN configuration

`200 × 200 × 3 RGB → Conv2D(32, 5 × 5) → MaxPool(2 × 2) → Conv2D(32, 3 × 3) → MaxPool(4 × 4) → Flatten → Dense(16) → Dense(2)`

Both convolution layers use same padding and ReLU; the hidden dense layer uses ReLU and the output uses softmax. The selected model contains 331,730 trainable parameters. Its epoch-8 weights were restored and validation results were checked on CPU before final evaluation, following GPU-related kernel instability. The final evaluation did not resume or repeat training.

![Selected convolutional neural network architecture](figures/model-architecture.svg)

![Original training and validation learning curves for the selected 5 × 5 model](figures/learning-curves.svg)

## Held-out evaluation

These are the recorded results of the original study, not a new training run.

| Metric | Value |
| --- | ---: |
| Validation accuracy | 93.00% (93/100) |
| Validation loss | 0.1744 |
| Held-out accuracy | **95.83% (115/120)** |
| Held-out loss | 0.1586 |
| Male-label recall | 91.67% (55/60) |
| Female-label recall | 100% (60/60) |
| Observed class recall gap | 8.33 percentage points |

| Actual / predicted | Male label | Female label |
| --- | ---: | ---: |
| Male label | 55 | 5 |
| Female label | 0 | 60 |

The overall result hides a class-specific difference. With 60 evaluation images per class, all five errors occurred in the male-labelled class. This is a descriptive finding for the selected cohort, not evidence that the cause of the disparity has been established.

## Unseen images and explainability

The selected CNN correctly classified all 12 reserved saliency-analysis images (six per class). Vanilla gradient saliency maps were generated for those 12 images and for the five incorrect held-out predictions, using the predicted-class score and a linearised output on a cloned model. The original softmax model remained unchanged.

The saved maps sometimes highlighted eye and eyebrow regions, with some sensitivity around the mouth. Similar patterns appeared in both correct and incorrect cases. One image contained a visible watermark, although the study did not establish whether it affected the classification.

Three of the five incorrect held-out predictions had predicted-class scores above 85%; the highest was 96.57%. High output scores therefore did not guarantee correctness in this evaluation. Saliency maps indicate pixel-level sensitivity and do not determine the causal reason for a prediction. No original face photographs or identifiable saliency maps are redistributed here.

## Cloud deployment and inference

The selected checkpoint was exported as a TensorFlow SavedModel, tested using TensorFlow Serving, then packaged into a Docker image. The image was pushed to Azure Container Registry and deployed using Azure Container Instances with 1 vCPU and 1.5 GiB RAM. Prediction requests used the original RGB preprocessing and the same model configuration.

![Historical model export, Docker packaging and Azure deployment workflow](figures/deployment-pipeline.svg)

| Evaluation pool | Male label | Female label | Overall |
| --- | ---: | ---: | ---: |
| Held-out evaluation | 55/60 (91.67%) | 60/60 (100%) | 115/120 (95.83%) |
| Unseen saliency analysis | 6/6 (100%) | 6/6 (100%) | 12/12 (100%) |
| Azure inference | 8/9 (88.89%) | 9/9 (100%) | 17/18 (94.44%) |

The cloud test demonstrated that the model could serve predictions from Azure on a separate pool of images. The one cloud error followed the same direction as the five held-out errors. This was a historical research deployment; no live endpoint or public inference service is provided.

## Conclusions and limitations

The experiments demonstrate an end-to-end CNN workflow, from data preparation and controlled architecture exploration to checkpoint recovery, model evaluation, saliency analysis and cloud inference. I would not use this model as a general-purpose gender identification system.

- The model predicts binary labels recorded by the dataset. These annotations do not establish a person's actual gender identity.
- The cohort uses one age range and one dataset race code. Its performance does not establish generalisation to other populations or demographic groups.
- Age distributions differed by class. For example, 28 selected male-labelled images and four female-labelled images were labelled age 37. The study did not establish whether age-related features affected the observed disparities.
- Filename disjointness and exact-byte duplicate removal do not guarantee person-level independence.
- The comparison used one seed and one split. The small saliency and cloud test pools limit the strength of any generalisation claim.
- The saliency observations are exploratory. They do not prove which features caused a decision or explain the observed class-level gap.

A stronger follow-up would use repeated, person-independent splits where identity information is legitimately available, evaluate a more varied authorised research dataset, and investigate class-level uncertainty and sensitivity to image quality.

## Explore the project

- [Analysis notebook](analysis.ipynb) reconstructs the recorded model comparisons, confusion matrices and class-level metrics from the aggregate results. No CNN training is needed.
- [Recorded experimental results](results/experiment_results.json) contains aggregate dataset counts, all six training histories, validation comparisons, the held-out and unseen confusion matrices, and cloud evaluation results.

- [Figure generation](scripts/build_figures.py) recreates the six charts and diagrams from the recorded results using the Python standard library. Run `python3 scripts/build_figures.py` from the repository root.

## Run a local research reproduction

The optional [reproduction runner](run_experiment.py) implements the selected 5 × 5 CNN configuration on an authorised local copy of the aligned and cropped UTKFace dataset. It uses the original filename filter, exact-duplicate group exclusion, 500-per-class selection, seed-1 NumPy shuffling, five-way partition, RGB preprocessing and training-only mirroring. The original source archive was not independently verified, and the selected configuration was evaluated from a single training run, so a reproduction may produce different results. This runner does not recreate the six historical training runs or the Azure deployment. It does not provide an arbitrary-image prediction endpoint.

> **Legacy research environment:** The pinned 2023-era training dependencies are preserved for historical reproducibility, not recommended as a security-maintained production stack. For example, Pillow 9.5.0 is affected by [CVE-2023-50447](https://github.com/advisories/GHSA-3f63-hfp8-52jq); the affected image-math functionality is not used by this runner. Use only trusted, authorised research data in an isolated environment. The loader restricts image identification and decoding to JPEG, but this is not a security guarantee for malicious files.

1. Obtain the aligned and cropped dataset from the [official UTKFace project](https://github.com/aicip/UTKFace) only where you have permission to use it for non-commercial research. Use a directory containing files named `age_gender_race_timestamp.jpg.chip.jpg`; no dataset or model weights come with this repository.
2. For optional historical reproduction, use Python 3.10, matching the recorded TensorFlow 2.12 training environment, and install the pinned direct dependencies in an isolated virtual environment:

   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Check dataset filenames and exact-duplicate counts, then optionally train the selected architecture. Inspection requires only the Python standard library and does not decode image pixels or train a model.

   ```bash
   python run_experiment.py --data /path/to/UTKFace --inspect-data
   python run_experiment.py --data /path/to/UTKFace
   ```

   The default is 10 epochs on CPU. Use `--epochs 2` for a short training smoke run or `--device auto` to permit an available TensorFlow GPU. Each run writes a new directory under `outputs/` containing the private filename split manifest, best weights, training history and separate aggregate reproduction results. Keep that directory local; it is excluded by `.gitignore`.

The portable runner was prepared independently for the portfolio. Its synthetic-data inspection, seeded partition and image preprocessing paths were checked using locally available Python, NumPy and Pillow. TensorFlow was unavailable in that environment, so full training, checkpoint reload and model evaluation have not been executed for this runner. The README results above are the original recorded figures.

## Dataset attribution and project origin

Zhang, Z., Song, Y., & Qi, H. (2017). *Age Progression/Regression by Conditional Adversarial Autoencoder*. IEEE Conference on Computer Vision and Pattern Recognition. [UTKFace dataset and documentation](https://github.com/aicip/UTKFace).

The study used 200 × 200 RGB face crops. The exact original source archive was not independently verified at project closeout. The dataset maintainers describe UTKFace as available for non-commercial research and state that the original image copyright remains with its owners. This repository does not redistribute the dataset, images, trained weights or private academic materials.

The original study was completed as part of the Human Centric Deep Learning module at TU Dublin. It used teaching examples supplied by the module. This portfolio presentation was prepared separately with AI-assisted editing and coding support, and retains the recorded experimental observations rather than claiming new training results.
