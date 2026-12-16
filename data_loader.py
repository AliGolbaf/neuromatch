# -*- coding: utf-8 -*-
"""
NeuroMatch: An AI-powered quantitative 3D brain tumour retrieval system using PostgreSQL

Written by: Ali Golbaf
"""
################################################################################
################################################################################
""" Libraries """
import torch
from torch.utils.data import Dataset

################################################################################
################################################################################
""" Classes """
from utils import change_BraTS_segmentation_labels, augmentation

################################################################################
################################################################################
""" Main body """

class SubjectDataset(Dataset):
    
    def __init__(self,
                 data,
                 num_grade_classes = None,
                 augmentation = False):
        
        self.data = data
        self.num_grade_classes = num_grade_classes
        self.augmentation = augmentation
    
    def __len__(self,):
        return len(self.data)
    
    def __getitem__(self, index):
        
        subject = self.data[index]
        
        subject.load()
        
        # Augmentation
        if self.augmentation:
            subject = augmentation(subject)
        
        # Label
        label = subject.label
        
        # Label one hot
        label = torch.tensor(label).long()
        label = torch.nn.functional.one_hot(label, num_classes= self.num_grade_classes)
        
        # Subject id
        subject_id = subject.subject_id
        
        # Images
        t1 = subject.t1.data
        t1ce = subject.t1ce.data
        t2 = subject.t2.data
        flair = subject.flair.data
        
        image = torch.cat((t1, t1ce, t2, flair), dim = 0)
            
        # Seg
        seg = subject.seg.data
        
        seg = change_BraTS_segmentation_labels(seg)
        
        
        return subject_id, label, image, seg
        
        
        
        
        
        
        
                
        
    
    