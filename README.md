# NeuroMatch

### An AI-Powered Quantitative 3D Brain Tumour Retrieval System Using PostgreSQL

## Overview

NeuroMatch is an AI-powered computational framework for similarity-based retrieval of brain tumour MRI cases, integrating medical image analysis, radiomics, deep learning and PostgreSQL.

The project aims to establish an end-to-end pipeline that transforms volumetric MRI data into quantitative and deep learning-based feature representations, enabling the retrieval of cases with comparable tumour characteristics.

## YouTube Series — The Computational Lab

NeuroMatch is developed as part of an educational video series on **The Computational Lab**, covering the theoretical foundations, practical implementation and experimental evaluation of the framework.

**YouTube Channel:** [The Computational Lab](https://www.youtube.com/@TheComputationalLab)

### Episodes and Development Roadmap

| Episode | Topic | Status |
|---|---|---|
| 01 | [3D U-Net Modelling from Scratch in PyTorch](https://www.youtube.com/watch?v=QWJipuuiMGs) | Published |
| 02 | MRI Data Preparation and Visualisation | In development |
| 03 | MRI Preprocessing | Planned |
| 04 | Brain Tumour Segmentation Training | Planned |
| 05 | Segmentation Evaluation | Planned |
| 06 | Quantitative Imaging and Radiomics | Planned |
| 07 | Deep Learning Feature Extraction | Planned |
| 08 | PostgreSQL Database Design and Integration | Planned |
| 09 | Similarity-Based Medical Image Retrieval | Planned |
| 10 | Interactive Application Development | Planned |

## Motivation

Brain tumours exhibit substantial heterogeneity in their morphological, structural and radiological characteristics. Retrieving previously observed cases with similar imaging phenotypes may provide valuable contextual information for medical imaging research and quantitative tumour assessment.

NeuroMatch investigates the integration of quantitative imaging biomarkers, deep learning representations and database technologies to facilitate similarity-based medical image retrieval.

## Computational Framework

```mermaid
flowchart TD
    A[Multimodal Brain MRI] --> B[Data Preparation and Preprocessing]
    B --> C[3D U-Net Segmentation]
    C --> D[Quantitative Features and Radiomics]
    C --> E[Deep Learning Representations]
    D --> F[PostgreSQL + pgvector]
    E --> F
    F --> G[Similarity-Based Case Retrieval]
    G --> H[Evaluation and Visualisation]
```

## Technical Stack

- **Deep Learning:** Python, PyTorch
- **Medical Image Analysis:** TorchIO, NiBabel, SimpleITK
- **Quantitative Imaging:** NumPy, PyRadiomics
- **Database and Retrieval:** PostgreSQL, pgvector
- **Visualisation:** Matplotlib

## Dataset

NeuroMatch uses the Brain Tumour Segmentation Challenge (BraTS 2020) dataset, comprising four structural MRI modalities (T1, T1-CE, T2 and T2-FLAIR) and expert tumour segmentation annotations.

**Official dataset:** [BraTS 2020](https://www.med.upenn.edu/cbica/brats2020/data.html)

Medical imaging data are not distributed through this repository. Users must obtain the dataset through official channels and comply with its associated usage conditions.

### References

1. Menze et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). [DOI](https://doi.org/10.1109/TMI.2014.2377694)
2. Bakas et al. (2017). Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. [DOI](https://doi.org/10.1038/sdata.2017.117)
3. Bakas et al. (2018). Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge. [arXiv](https://arxiv.org/abs/1811.02629)

## Author

**Ali Golbaf**

## Disclaimer

NeuroMatch is under active development for research and educational purposes. It is not a clinically validated medical device and is not intended for clinical diagnosis or patient management.
