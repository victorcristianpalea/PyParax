# -*- coding: utf-8 -*-
"""
Created on Sat Apr  3 16:14:43 2021

@author: Victor
"""

import numpy as np
from . import initial_conditions

__all__ = ["lens", "linear_phase", 'circular_phase']

"""
This class contains some functions that model basic optical elements.
"""
def lens(focal, steps, sizes, wavelength, offsets, fft_flag = False):
    """
    Computes the phase mask (complex function) of a lens in the paraxial approximation.
    
    Inputs:
        focal = float - The focal length of the lens.
        steps = [dx, dy]; [float, float] - The steps on each transverse axis.
        sizes = [nx, ny]; [int, int] - The number of points on each transverse axis.
        wavelength = float - The wavelength of the beam in vacuum.
        offsets = [offset_x, offset_y]; [float, float] - The offset along the X and Y axes of the lens.
        fft_flag = boolean - if True, the phase mask is computed in Fourier space.
    Outputs:
        if  size(steps) = 1
            phase = 1-dimensional array; complex - The phase mask (complex function) of the lens
        if  size(steps) = 2
            phase = 2-dimensional array; complex - The phase mask (complex function) of the lens
    """
    
    #check consistent inputs
    if np.size(steps) != np.size(sizes):
        raise ValueError("Size mismatch between steps and size variables.")
        
    if np.size(steps) != np.size(offsets):
        raise ValueError("Size mismatch between steps and offset variables.")
    
    #check if number of dimensions <=2
    if np.size(steps)>2:
        raise ValueError("The maximum number of transverse dimensions is 2.")
    
    #Compute the wave number
    k = 2*np.pi/wavelength
    
    #The 1-dimensional transversal case
    if np.size(steps) == 1:
        try:
            sizes = sizes[0]
        except:
            pass
        try:
            steps = steps[0]
        except:
            pass
        try:
            offsets = offsets[0]
        except:
            pass
        
        #Check if focal length = 0 
        if focal != 0:
            
            #If it is the case, compute the lens phase mask in Fourier space
            if fft_flag == True:
                
                #Compute the frequencies 
                freqs = np.fft.fftshift(np.fft.fftfreq(sizes, steps))
                
                #Compute the phase
                return np.exp(-2j*np.pi*freqs*offsets)*(2*np.pi*focal/k/1j)**0.5*np.exp(1j*2*np.pi**2*focal/k*freqs**2) 
            
            #If it is the case, compute the lens phase mask in real space
            else:
                
                #If needed compute the transversal spatial domain
                x_dom = initial_conditions.standard_initial_conditions.transverse_domain_generator(steps, sizes)
                
                #Compute the phase
                phase = k/2/focal * (x_dom-offsets)**2
                return np.exp(-1j*phase) 
        else:
            #If focal lenth = 0, the phase mask does nothing
            return np.ones(sizes)
        
    #The 2-dimensional transversal case
    elif np.size(steps) == 2:
        
        #Check if focal length = 0 
        if focal != 0:
            
            #If it is the case, compute the lens phase mask in Fourier space
            if fft_flag == True:
                
                #Compute the frequencies 
                freqs_x = np.fft.fftshift(np.fft.fftfreq(sizes[0], steps[0]))
                freqs_y = np.fft.fftshift(np.fft.fftfreq(sizes[1], steps[1]))
                x_freqs, y_freqs = np.meshgrid(freqs_x, freqs_y)
                
                #Compute the phase
                phase = (np.exp(-2j*np.pi*x_freqs*offsets[0])*np.exp(-2j*np.pi*y_freqs*offsets[1])*2*np.pi*focal/1j/k)*np.exp(1j*2*np.pi**2*focal/k*(x_freqs**2+y_freqs**2))
                return phase
            
            #If it is the case, compute the lens phase mask in real space
            else:
                
                #If needed compute the transversal spatial domain
                x_dom, y_dom = initial_conditions.standard_initial_conditions.transverse_domain_generator(steps, sizes)
                
                #Compute the phase
                phase = k/2/focal * ((x_dom-offsets[0])**2+(y_dom-offsets[1])**2)
                return np.exp(-1j*phase)
        
        #If the focal length = 0, return a phase mask that does not change the profile
        else:
            return np.ones(sizes) 
        
def linear_phase(slope, steps, sizes, wavelength, fft_flag = False):
    """
    Computes a phase mask that tilts the propagation direction with a given angle.
    
    Inputs:
        slope = [slope_x, slope_y]; [float, float] - The slope for the linear phase.
        wavelength = float - The wavelength of the beam in vacuum.
        n0 = float - The refractive index of the medium.
        dim = int - The number of dimensions for the transverse space.
        fft_flag = boolean - if True, the phase mask is computed in Fourier space.
    Outputs:
        if dim = 1
            phase = 1-dimensional array; complex - The phase mask (complex function) of the lens
        if dim = 2
            phase = 2-dimensional array; complex - The phase mask (complex function) of the lens
    """
    
    #check consistent inputs
    if np.size(steps) != np.size(sizes):
        raise ValueError("Size mismatch between steps and size variables.")
        
    if np.size(steps) != np.size(slope):
        raise ValueError("Size mismatch between steps and slope variables.")
    
    #check if number of dimensions <=2
    if np.size(steps)>2:
        raise ValueError("The maximum number of transverse dimensions is 2.")
        
    #Compute the wave number
    k = 2*np.pi/wavelength
    
    #The 1-dimensional transversal case
    if np.size(slope) == 1:
        try:
            steps= steps[0]
        except:
            pass
        try:
            sizes = sizes[0]
        except:
            pass    
        try:
            slope = slope[0]
        except:
            pass
        
        #Compute the transversal spatial domain
        x = initial_conditions.standard_initial_conditions.transverse_domain_generator(steps, sizes)
        
        #Compute the phase in real space
        phase = x*k*slope
        
        #If needed, ompute the phase in Fourier space
        if fft_flag == True:
            return np.fft.fftshift(np.fft.fft(np.fft.fftshift(np.exp(1j*phase))))
        else:
            return np.exp(1j*phase)
        
    #The 2-dimensional transversal case
    elif np.size(slope) == 2:
        
        #Compute the transversal spatial domain
        x, y = initial_conditions.standard_initial_conditions.transverse_domain_generator(steps, sizes)
        
        #Compute the phase in real space
        phase = x*k*slope[0] + y*k*slope[1]
        
        #If needed, compute the phase in Fourier space
        if fft_flag == True:
            return np.fft.fftshift(np.fft.fft2(np.fft.fftshift(np.exp(1j*phase))))
        else:
            return np.exp(1j*phase)
        
def circular_phase(m, steps, sizes, offsets = [0, 0]):
    """
    Computes a circular phase mask.
    
    Inputs:
        m = int - Number of periods per unit circle.
        invert = boolean - If True the direction of the gradient for the phase mask is reversed.
        x_size = int - Number of pixels on the X axis.
        y_size = int - Number of pixels on the y axis.
        offset_x = float - The offset along the X axis of the lens.
        offset_y = float - The offset along the Y axis of the lens.
    Outputs:
        mask = 2-dimensional array; real - The phase mask (real function).
    """
    #check consistent inputs
    if np.size(steps) != np.size(sizes):
        raise ValueError("Size mismatch between steps and size variables.")
        
    if np.size(offsets) != np.size(sizes):
        raise ValueError("Size mismatch between offsets and size variables.")
        
    #check if number of dimensions <=2
    if np.size(sizes)>2:
        raise ValueError("The maximum number of transverse dimensions is 2.")
    
    #Create domain variables with the corresponding offset.
    x_dom, y_dom = initial_conditions.standard_initial_conditions.transverse_domain_generator(steps, sizes)
    x_dom = x_dom - offsets[0]
    y_dom = y_dom - offsets[1]
    
    #Compute the phase mask.
    mask = -y_dom + 1j*x_dom
    
    #Keep only the phase information
    mask = np.exp(1j * m * np.angle(mask))
    
    return np.angle(mask)