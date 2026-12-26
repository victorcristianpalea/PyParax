# -*- coding: utf-8 -*-
"""
Created on Sat Apr  3 16:17:35 2021

@author: Victor
"""

import numpy as np
# from pyparax. import numeric_parameters as p
from scipy.signal import convolve2d

class amplitude_mask_generators:
    def amplitude_mask_circular(domain, radius, smooth = 1):
        """
        Computes a circular amplitude mask.
        
        Inputs:
            domain = class - From PyParax
            width = float - The diameter of the apperture.
            smooth = int - Number of pixels and interations on which the edges of the apperture are smoothened.
        Outputs:
            if dim = 1
                mask = 1-dimensional array; real - The amplitude mask (real function).
            if dim = 2
                mask = 2-dimensional array; real - The amplitude mask (real function).
        """
        
        #The 1-dimensional transversal case
        if domain.dim == 1:
            #Define the amplitude mask variable
            x_dom = domain.generate_domain()

            #Compute the amplitude mask
            mask = x_dom**2 < radius**2 + 0j
            
            #If smoothening of the edges is chosen, apply it
            if np.round(smooth) > 1:
                
                #Define the convolution box based on the value of the smooth parameter
                box = np.ones(3)
                
                #Apply the convolution box for a number of times given by the smooth parameter
                for i in range(np.round(smooth)):
                    mask = np.convolve(mask, box, mode='same')
                    
                #Shift the resulting smoothened image to compensate the shift given by the convolution
                mask = np.roll(mask, -int(np.round(smooth/2.)))
            return mask
        
        #The 2-dimensional transversal case
        if domain.dim == 2:
            #Compute the grid indices
            x_dom, y_dom = domain.generate_domain()
            
            #Compute the amplitude mask
            mask = x_dom**2 + y_dom**2 <= radius**2 + 0j
            
            #If smoothening of the edges is chosen, apply it
            if np.round(smooth) > 1:
                
                #Define the convolution box based on the value of the smooth parameter
                box = np.array([[1,2,1], [2,4,2], [1,2,1]])
                box = box/np.sum(box)
                
                #Apply the convolution box for a number of times given by the smooth parameter
                for i in range(np.round(smooth)):
                    mask = convolve2d(mask, box, mode='same')
                
                #Shift the resulting smoothened image to compensate the shift given by the convolution
                mask = np.roll(mask, -int(np.round(smooth/2.)), axis = 0)
                mask = np.roll(mask, -int(np.round(smooth/2.)), axis = 1)
                
            return mask