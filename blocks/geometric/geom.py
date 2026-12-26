# -*- coding: utf-8 -*-
"""
Created on Fri Oct 14 22:35:47 2022

@author: victor
"""

import numpy as np
import pyparax as parax
from scipy.interpolate import interp1d

#Doar 1D momentan.

class ray:
    def __init__(self, position, angle):
        self.position = position
        self.angle = angle
        #self.vector = np.array([position, angle])
        self.trajectory = [[0], [position]]
        
    def propagate(self, distance):
        self.position += distance*np.tan(self.angle)
        print(self.position)
        self.trajectory[0].append(self.trajectory[0][-1]+distance)
        self.trajectory[1].append(self.position)
        
    def apply_lens(self, lens_obj, wavelength, forward = True):
        phase_grad = lens_obj._compute_phase_gradient_at_points(np.array([self.position]), wavelength, forward = forward)[0]
        print(phase_grad)
        #formula for orthogonal slope
        if phase_grad == 0:
            pass
        else:
            ortho_slope = phase_grad / (2*np.pi/wavelength) 
            self.angle += np.arctan(ortho_slope)
            
    def apply_pm(self, mask, position, steps, wavelength, forward = True):
        #Nu merge numeric ffs.

# a = parax.blocks.linear.LensParabolic(50)
# for i in np.linspace(-2,2,41):        
#     b = ray(i, 0)
#     b.propagate(20)
#     b.apply_lens(a, 0.0005)
#     b.propagate(100)
#     b.apply_lens(a, 0.0005)
#     b.propagate(100)
#     plt.plot(b.trajectory[0], b.trajectory[1])
        