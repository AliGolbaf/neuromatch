# -*- coding: utf-8 -*-
"""
NeuroMatch: An AI-powered quantitative 3D brain tumour retrieval system using PostgreSQL

Written by: Ali Golbaf
"""
################################################################################
################################################################################
""" Libraries """
import torchio as tio
import os
import numpy as np
################################################################################
################################################################################
""" Load data """

def load_data(path_to_images, subjects, glioma_grades):
    data = []
    
    for i in range(len(subjects)):
        subject = subjects[i]
        label = glioma_grades[i]
        
        var1 = os.path.join(path_to_images, subject)
        
        image_t1 = os.path.join(var1, subject + "_t1.nii")
        image_t1ce = os.path.join(var1, subject + "_t1ce.nii")
        image_t2 = os.path.join(var1, subject + "_t2.nii")
        image_flair = os.path.join(var1, subject + "_flair.nii")
        
        image_seg = os.path.join(var1, subject + "_seg.nii")
        
        subj = tio.Subject(t1 = tio.ScalarImage(image_t1),
                           t1ce = tio.ScalarImage(image_t1ce),
                           t2 = tio.ScalarImage(image_t2),
                           flair = tio.ScalarImage(image_flair),
                           seg = tio.LabelMap(image_seg),
                           subject_id = subject,
                           label = label)
        
        data.append(subj)
        
    return data
        
################################################################################
################################################################################
""" Change the segmentation labels """                 
def change_BraTS_segmentation_labels(in_file):
    
    """
    BraTS original labels:
        0 = Background
        1 = NCR/NET
        2 = ED
        4 = ET
    
    Converted labels:
        0 = Background
        1 = NCR/NET
        2 = ED
        3 = ET
    """
    
    uniques = np.unique(in_file)
    
    for i in uniques:
        if i not in [0, 1, 2, 4]:
            raise RuntimeError("Unexpected label")
            
    out_file = np.zeros_like(in_file)
    
    out_file[in_file == 0] = 0
    out_file[in_file == 1] = 1
    out_file[in_file == 2] = 2
    out_file[in_file == 4] = 3
    
    return out_file
            
    
################################################################################
################################################################################
""" Prerpocessing """   
def preprocessing(data):
    
    transformation = [tio.ToCanonical(),
                      tio.CropOrPad(target_shape=(192, 192, 144)),
                      tio.Resample(target=(1.5, 1.5, 1.5)),
                      tio.ZNormalization()]
    
    transformation = tio.Compose(transformation)
    
    return tio.SubjectsDataset(data, transform= transformation)
    

################################################################################
################################################################################
""" Augmentation """        
def augmentation(in_file):

    transformation = [
        tio.RandomFlip(axes=(0, 1, 2), p=0.5),

        tio.RandomAffine(scales=(0.9, 1.1),
                         degrees=15,
                         isotropic=True,
                         p=0.3),

        tio.RandomNoise(std=(0, 0.1), p=0.15),

        tio.RandomBlur(std=(0.5, 1.5), p=0.15),

        tio.RandomBiasField(coefficients=0.1, p=0.1),

        tio.RandomGamma(log_gamma=(-0.3, 0.3), p=0.15)
    ]
    
    transformation = tio.Compose(transformation)
    
    out_file = transformation(in_file)
    
    return out_file   
        
        

    
    

