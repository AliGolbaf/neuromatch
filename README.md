# NeuroMatch

### An AI-Powered Quantitative 3D Brain Tumour Retrieval System Using PostgreSQL

## Overview

NeuroMatch is an AI-powered computational framework designed for intelligent similarity-based retrieval of brain tumour MRI cases through the integration of medical image analysis, quantitative imaging, radiomics, deep learning and PostgreSQL.

The project aims to establish an end-to-end pipeline that transforms volumetric MRI data into quantitative and deep learning-based feature representations, enabling the identification and retrieval of cases with comparable tumour characteristics.

NeuroMatch is being developed as an open educational and research-oriented project through **The Computational Lab**, demonstrating the practical integration of artificial intelligence, medical imaging and modern database technologies.

## Motivation

Brain tumours exhibit substantial heterogeneity in their morphological, structural and radiological characteristics. Identifying previously observed cases with similar imaging phenotypes may provide valuable contextual information for medical imaging research and facilitate quantitative comparison across patient populations.

NeuroMatch explores how deep learning-based segmentation, quantitative imaging biomarkers and vector similarity search can be integrated within a unified computational framework for medical image retrieval.

## Computational Framework

The proposed framework comprises the following stages:

1. **MRI Data Preparation:** Loading, organisation and visualisation of volumetric multimodal MRI data.
2. **MRI Preprocessing:** Spatial standardisation, intensity normalisation and data preparation.
3. **Brain Tumour Segmentation:** Development and training of a three-dimensional U-Net using PyTorch.
4. **Quantitative Feature Extraction:** Extraction of morphological, intensity-based and radiomic tumour characteristics.
5. **Deep Feature Representation:** Extraction of deep learning-based representations from volumetric MRI data.
6. **Database Integration:** Storage and management of quantitative imaging features, deep representations and associated metadata using PostgreSQL.
7. **Similarity-Based Retrieval:** Identification and retrieval of comparable brain tumour cases using vector similarity search.
8. **Evaluation and Visualisation:** Quantitative assessment of segmentation and retrieval performance, alongside interactive visualisation of retrieved cases.

## System Architecture

```mermaid
flowchart TD
    A[Multimodal Brain MRI] --> B[MRI Data Preparation]
    B --> C[MRI Preprocessing]
    C --> D[3D U-Net Segmentation]
    D --> E[Quantitative Feature Extraction]
    D --> F[Deep Feature Extraction]
    E --> G[PostgreSQL + pgvector]
    F --> G
    G --> H[Similarity-Based Case Retrieval]
    H --> I[Evaluation and Visualisation]
    I --> J[Interactive Application]
```

## Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Computational framework |
| PyTorch | Deep learning and tumour segmentation |
| NumPy | Numerical computing |
| TorchIO | Medical image processing |
| NiBabel | Medical image loading and manipulation |
| SimpleITK | Medical image processing |
| PyRadiomics | Quantitative radiomic feature extraction |
| PostgreSQL | Relational database management |
| pgvector | Vector similarity search |
| Matplotlib | Data and medical image visualisation |

## Dataset

The Brain Tumour Segmentation Challenge (BraTS 2020) dataset is used for the development and experimental evaluation of NeuroMatch.

The dataset comprises four structural MRI modalities:

- T1-weighted MRI (T1)
- Contrast-enhanced T1-weighted MRI (T1-CE)
- T2-weighted MRI (T2)
- T2-weighted fluid-attenuated inversion recovery (T2-FLAIR)

Expert segmentation annotations provide delineation of the principal tumour subregions, including enhancing tumour, peritumoural oedema and necrotic/non-enhancing tumour core.

**Official dataset:**

https://www.med.upenn.edu/cbica/brats2020/data.html

The original medical imaging data are not distributed through this repository. Users must obtain the dataset through the appropriate official channels and comply with its associated data usage conditions.

## Development Roadmap

- [x] Modular 3D U-Net architecture
- [ ] MRI data loading and visualisation
- [ ] MRI preprocessing pipeline
- [ ] Segmentation loss functions and evaluation metrics
- [ ] Model training and validation
- [ ] Brain tumour segmentation evaluation
- [ ] Morphological and radiomic feature extraction
- [ ] Deep learning-based feature extraction
- [ ] PostgreSQL database design and integration
- [ ] Vector similarity search
- [ ] Medical image retrieval evaluation
- [ ] Interactive application development

## YouTube Educational Series

NeuroMatch is accompanied by a project-based educational video series published on **The Computational Lab**.

The series documents the development of the computational framework from scratch, covering its theoretical foundations, architectural design, Python implementation and experimental evaluation.

| Episode | Topic | Status |
|---|---|---|
| 01 | 3D U-Net Modelling from Scratch in PyTorch | Published |
| 02 | MRI Data Preparation and Loading | In development |
| 03 | MRI Preprocessing | Planned |
| 04 | Brain Tumour Segmentation Training | Planned |
| 05 | Segmentation Evaluation | Planned |
| 06 | Quantitative Imaging and Radiomics | Planned |
| 07 | Deep Learning Feature Representations | Planned |
| 08 | PostgreSQL Database Design and Integration | Planned |
| 09 | Vector Similarity Search and Medical Image Retrieval | Planned |
| 10 | Interactive Application Development | Planned |

**YouTube channel:**

https://www.youtube.com/@TheComputationalLab

## Dataset Acknowledgements

The BraTS dataset and its associated expert annotations are acknowledged through the following publications:

1. Menze et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). IEEE Transactions on Medical Imaging, 34(10), 1993–2024. https://doi.org/10.1109/TMI.2014.2377694

2. Bakas et al. (2017). Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. Scientific Data, 4, 170117. https://doi.org/10.1038/sdata.2017.117

3. Bakas et al. (2018). Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge. https://arxiv.org/abs/1811.02629

## Project Status

NeuroMatch is currently under active development. The repository will be progressively updated alongside the corresponding educational video series.

## Author

**Ali Golbaf**

Research interests: Artificial Intelligence in Healthcare, Medical Image Analysis, Radiomics, Deep Learning and Interpretable Artificial Intelligence.

## Disclaimer

NeuroMatch is developed exclusively for research and educational purposes. It is not a clinically validated medical device and is not intended for clinical diagnosis, treatment planning or patient management.

---

**The Computational Lab**

Artificial Intelligence in Healthcare | Medical Image Analysis | Radiomics
