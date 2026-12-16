# -*- coding: utf-8 -*-
"""
NeuroMatch: An AI-powered quantitative 3D brain tumour retrieval system using PostgreSQL

Written by: Ali Golbaf
"""
################################################################################
################################################################################
""" Libraries """
import torch
import pandas as pd
import numpy as np

from sklearn.model_selection import RepeatedStratifiedKFold
################################################################################
################################################################################
""" Classes """
from utils import load_data, preprocessing
from data_loader import SubjectDataset
from visualisation import visualise_subject
################################################################################
################################################################################
""" Device """

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)

################################################################################
################################################################################
""" Input: data """

path_to_images = "path/to/MICCAI_BraTS2020_TrainingData"

path_to_clinical_data = "path/to/name_mapping.csv"

################################################################################
################################################################################
""" Clinical data """

clinical_data = pd.read_csv(path_to_clinical_data)

# Glioma grades
glioma_grades = clinical_data["Grade"]

glioma_grades = glioma_grades.replace(["LGG", "HGG"], [0, 1]).to_numpy(dtype = "float32")

grades, counts = np.unique(glioma_grades, return_counts= True)

print("Unique grades: ", grades)
print("Grade counts: ", counts)

# Subjects
subjects = clinical_data["BraTS_2020_subject_ID"]

data = load_data(path_to_images, subjects, glioma_grades)

################################################################################
################################################################################
""" Model training """

# 5-fold cross validatio
random_seed = 0
cv = RepeatedStratifiedKFold(n_splits= 5, n_repeats= 1, random_state= random_seed)

# Training loop
for fold_idx, (train_idx, val_idx) in enumerate(cv.split(subjects, glioma_grades)):
    
    # Data per fold
    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)
    
    # Datasets
    data_train = [data[i] for i in train_idx]
    data_val = [data[i] for i in val_idx]   
    
    # Preprocessing
    data_train = preprocessing(data_train)
    data_val = preprocessing(data_val)
    
    # Custom dataset
    dataset_train = SubjectDataset(data_train,
                                   num_grade_classes= 2,
                                   augmentation= True)
    
    dataset_val = SubjectDataset(data_val,
                                 num_grade_classes= 2,
                                 augmentation= False)
    
    
     
    
    











