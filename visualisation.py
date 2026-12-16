# -*- coding: utf-8 -*-
"""
NeuroMatch: An AI-powered quantitative 3D brain tumour retrieval system using PostgreSQL

Written by: Ali Golbaf
"""
################################################################################
""" Libraries """

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
################################################################################
""" Visualisation """

def visualise_subject(image, seg, slice_idx=None):

    if slice_idx is None:
    
        tumour_mask = seg > 0
    
        tumour_area = tumour_mask.sum(axis=(0, 1, 2))
    
        slice_idx = tumour_area.argmax().item()

    modalities = ["T1", "T1-CE", "T2", "FLAIR"]

    fig, axes = plt.subplots(1, 5, figsize=(15, 4))

    # MRI modalities
    for i in range(4):

        axes[i].imshow(image[i, :, :, slice_idx].T,
                       cmap="gray",
                       origin="lower")

        axes[i].set_title(modalities[i])
        axes[i].axis("off")

    # Segmentation colour map
    seg_cmap = ListedColormap(["black", "blue", "green", "red"])
    
    # Segmentation
    axes[4].imshow(seg[0, :, :, slice_idx].T,
                   cmap=seg_cmap,
                   origin="lower",
                   vmin=0,
                   vmax=3,
                   interpolation="nearest")
    
    axes[4].set_title("Segmentation")
    axes[4].axis("off")

    plt.tight_layout()
    plt.show()