# -*- coding: utf-8 -*-
"""
Created on Sun Nov 13 02:40:09 2022

@author: victor
"""

import numpy as np
from scipy.signal import convolve
import copy
import matplotlib.pyplot as plt

from pyparax.blocks.misc import _is_complex, _is_negative, _is_less_or_equal_than_one_abs

__all__ = ['LensParabolic', 'LensHyperbolic', 'LensSpheric']

"""
 - local _focal_length nu e folosit
 - check-ul de alias face figuri. pare ca e folosit doar in functia de check, dar la calcul nu. 
"""

class LensParabolic:
    def __init__(self,
                 focal_length=0,
                 focal_length_tolerance=0):
        self.type = "lens"
        self.subtype = "parabolic"
        self.focal_length = focal_length
        self.focal_length_tolerance = focal_length_tolerance
        self.offset = 0
        self.offset_tolerance = 0
        self.loss = 0
        self.tilt_x = 0 # Degrees
        # self.tilt_y = 4 # Degrees

    def check_value_error(self):
        error_message = []

        # check if focal_length is complex
        if _is_complex(self.focal_length) == True:
            error_message.append("Focal length should be real.")

        # check if focal_length_tolerance is positive
        if _is_complex(self.focal_length_tolerance) == True:
            error_message.append("Focal length tolerance should be real.")
        else:
            if _is_negative(self.focal_length_tolerance) == True:
                error_message.append("Focal length tolerance should be positive.")
                
        if not _is_less_or_equal_than_one_abs(self.loss):
            error_message.append("Loss should have an absolute value smaller than 1.")
            if _is_negative(self.loss):
                error_message.append("Loss should be positive.")
        
        # Rewrite needed
        #---------------------------------------------------------------------
        # if self.dim == 1:
        #     _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, None, None)

        # if self.dim == 2:
        #     _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, self.y_offset,
        #                               self.y_offset_tolerance)

        # print result of the check
        if len(error_message) != 0:
            print(error_message)
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            raise ValueError(error_message_all)

    def compute_phase(self, domain, wavelength, n0=1, forward = True, alias_flag=False):

        self.check_value_error()

        # Compute the wave number
        k = 2 * np.pi / wavelength * n0
        local_focal_length = self.focal_length * (-1)**(forward + 1)
        
        initial_steps = copy.deepcopy(domain.steps)
        print(initial_steps)
        
        if domain.dim == 1:
            if np.ndim(self.offset) == 1:
                self.offset = max(self.offset)
            dx = domain.steps[0]
            Nx = domain.sizes[0]
            domain.steps[0] = domain.steps[0] * np.cos(self.tilt_x*np.pi/180)
            # print(domain.steps)
        elif domain.dim == 2:
            if np.ndim(self.offset) == 0:
                self.offset = [self.offset, self.offset]
            dx, dy = domain.steps
            Nx, Ny = domain.sizes
            domain.steps[0] = domain.steps[0] * np.cos(self.tilt_x*np.pi/180)
            # print(domain.steps)
            # domain.steps[1] *= np.cos(self.tilt_y*np.pi/180)
        else:
            raise ValueError("Domain dim should have values 1 or 2.")

        # The 1-dimensional transversal case
        if domain.dim == 1:

            # Check if focal length = 0
            if self.focal_length != 0:

                # Compute the phase
                phase = - k / 2 / local_focal_length * (domain.generate_domain() - self.offset) ** 2
                phase = np.exp(1j * phase)
                # plt.plot(np.angle(phase))
                domain.steps = initial_steps
                return phase
            else:
                domain.steps = initial_steps
                # If focal lenth = 0, the phase mask does nothing
                return np.ones(Nx)

        # The 2-dimensional transversal case
        elif domain.dim == 2:

            # Check if focal length = 0
            if self.focal_length != 0:

                # Compute the phase
                phase = - k / 2 / local_focal_length * (
                        (domain.generate_domain()[0] - self.offset[0]) ** 2 + (domain.generate_domain()[1] - self.offset[1]) ** 2)
                phase = np.exp(1j * phase)
                # plt.imshow(np.angle(phase))
                domain.steps = initial_steps
                return phase

            # If the focal length = 0, return a phase mask that does not change the profile
            else:
                domain.steps = initial_steps
                return np.ones([Nx, Ny])
            
    def _compute_phase_at_points(self, points, wavelength, n0 = 1, forward = True):
        
        self.check_value_error()

        # Compute the wave number
        k = 2 * np.pi / wavelength * n0
        local_focal_length = self.focal_length * (-1)**(forward + 1)
        
        if np.ndim(points) == 1:
            if np.ndim(self.offset) == 1:
                self.offset = max(self.offset)
            if self.focal_length != 0:

                # Compute the phase
                phase = - k / 2 / local_focal_length * (points - self.offset) ** 2
                phase = np.exp(1j * phase)
                return phase
            else:
                # If focal lenth = 0, the phase mask does nothing
                return np.ones_like(points)
            
        elif np.ndim(points) == 2:
            if np.ndim(self.offset) == 0:
                self.offset = [self.offset, self.offset]
            if self.focal_length != 0:

                # Compute the phase
                phase = - k / 2 / local_focal_length * (
                        (points[0] - self.offset[0]) ** 2 + (points[1] - self.offset[1]) ** 2)
                phase = np.exp(1j * phase)
                return phase

            # If the focal length = 0, return a phase mask that does not change the profile
            else:
                return np.ones_like(points)
        else:
            raise ValueError("Points np.ndim should have values 1 or 2.")
            
    def _compute_phase_gradient_at_points(self, points, wavelength, n0 = 1, forward = True):
        
        self.check_value_error()

        # Compute the wave number
        k = 2 * np.pi / wavelength * n0
        local_focal_length = self.focal_length * (-1)**(forward + 1)
        
        if np.ndim(points) == 1:
            if np.ndim(self.offset) == 1:
                self.offset = max(self.offset)
            if self.focal_length != 0:

                # Compute the phase
                phase_grad = - k / local_focal_length * (points - self.offset)
                return phase_grad
            else:
                # If focal lenth = 0, the phase mask does nothing
                return np.ones_like(points)
            
        elif np.ndim(points) == 2:
            if np.ndim(self.offset) == 0:
                self.offset = [self.offset, self.offset]
            if self.focal_length != 0:

                # Compute the phase
                phase_x = - k / local_focal_length * (points[0] - self.offset[0])
                phase_y = - k / local_focal_length * (points[1] - self.offset[1])
                return phase_x, phase_y

            # If the focal length = 0, return a phase mask that does not change the profile
            else:
                return np.ones_like(points)
        else:
            raise ValueError("Points np.ndim should have values 1 or 2.")

    def apply_to(self, f0, domain, wavelength, forward = True, alias_flag = False):
        self.check_value_error()

        if alias_flag is None:
            alias_flag = self._check_lens_for_alias(domain, wavelength)
        if alias_flag:
            Warning("Alias may affect application of lens phase.")

        phase = self.compute_phase(domain, wavelength, forward = forward, alias_flag=alias_flag)
        
        if alias_flag is False:
            return f0 * phase * (1-self.loss)
        else:

            # Compute normalization constant for initial beam profile
            norm_const = np.sqrt(sum(abs(f0) ** 2))

            # Apply the lens phase mask by convolution with the initial beam profile
            f0 = convolve(phase, f0, mode='same')

            # Renormalize the resulting profile
            f0 = norm_const * f0 / np.sqrt(sum(abs(f0) ** 2))
            return f0 * (1-self.loss)

    def _check_lens_for_alias(self, domain, wavelength, use_prints=True):
        """
        Description
        """

        # Initialize output variable
        output = False

        # Compute wavenumber
        k = 2 * np.pi / wavelength

        if domain.dim == 1:

            # Compute the phase function in normal space
            phase = k / 2 / self.focal_length * domain.generate_domain() ** 2

            # Differentiate the phase
            diff_phase_x = np.abs(np.diff(phase))

            # Check if the phase changes faster than np.pi.
            # If True, then it is considered that an alias has been found in normal space
            if max(diff_phase_x) > np.pi:
                if use_prints:
                    print('Alias in normal space.')
                output = True
        
        elif domain.dim == 2:

            # Compute the phase function in normal space
            phase = k / 2 / self.focal_length * (domain.generate_domain()[0] ** 2 + domain.generate_domain()[1])

            # Differentiate the phase
            diff_phase_x = np.abs(np.diff(phase))
            diff_phase_y = np.abs(np.diff(np.transpose(phase)))

            # Check if the phase changes faster than np.pi.
            # If True, then it is considered that an alias has been found in normal space
            if np.max(diff_phase_x) > np.pi or np.max(diff_phase_y) > np.pi:
                if use_prints:
                    print('Alias in normal space.')
                output = True
                
        return output

class LensHyperbolic:
    def __init__(self,
                 focal_length=0,
                 focal_length_tolerance=0):
        self.type = "lens"
        self.subtype = "hyperbolic"
        self.focal_length = focal_length
        self.focal_length_tolerance = focal_length_tolerance
        self.offset = 0
        self.offset_tolerance = 0
        self.loss = 0

    def check_value_error(self):
        error_message = []

        # check if focal_length is complex
        if _is_complex(self.focal_length) == True:
            error_message.append("Focal length should be real.")

        # check if focal_length_tolerance is positive
        if _is_complex(self.focal_length_tolerance) == True:
            error_message.append("Focal length tolerance should be real.")
        else:
            if _is_negative(self.focal_length_tolerance) == True:
                error_message.append("Focal length tolerance should be positive.")
                
        if not _is_less_or_equal_than_one_abs(self.loss):
            error_message.append("Loss should have an absolute value smaller than 1.")
            if _is_negative(self.loss):
                error_message.append("Loss should be positive.")
                
        # Rewrite needed
        #---------------------------------------------------------------------
        # if self.dim == 1:
        #     _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, None, None)

        # if self.dim == 2:
        #     _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, self.y_offset,
        #                               self.y_offset_tolerance)

        # print result of the check
        if len(error_message) != 0:
            print(error_message)
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            raise ValueError(error_message_all)

    def compute_phase(self, domain, wavelength, n0=1, forward = True, alias_flag=False):
        self.check_value_error()

        # Compute the wave number
        k = 2 * np.pi / wavelength * n0
        local_focal_length = self.focal_length * (-1)**(forward + 1)
        
        if domain.dim == 1:
            if np.ndim(self.offset) == 1:
                self.offset = max(self.offset)
            dx = domain.steps[0]
            Nx = domain.sizes[0]
        elif domain.dim == 2:
            if np.ndim(self.offset) == 0:
                self.offset = [self.offset, self.offset]
            dx, dy = domain.steps
            Nx, Ny = domain.sizes
        else:
            raise ValueError("Domain dim should have values 1 or 2.")

        # The 1-dimensional transversal case
        if domain.dim == 1:

            # Check if focal length = 0
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(np.sqrt((domain.generate_domain()-self.offset)**2 + self.focal_length**2)-self.focal_length)
                phase = np.exp(1j * phase)
                return phase
            else:
                # If focal lenth = 0, the phase mask does nothing
                return np.ones(Nx)

        # The 2-dimensional transversal case
        elif domain.dim == 2:

            # Check if focal length = 0
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(np.sqrt((domain.generate_domain()[0]-self.offset[0])**2 + (domain.generate_domain()[1]-self.offset[1])**2 + self.focal_length**2)-self.focal_length)
                phase = np.exp(1j * phase)
                return phase

            # If the focal length = 0, return a phase mask that does not change the profile
            else:
                return np.ones([Nx, Ny])
            
    def _compute_phase_at_points(self, points, wavelength, n0 = 1, forward = True):
        
        self.check_value_error()

        # Compute the wave number
        k = 2 * np.pi / wavelength * n0
        local_focal_length = self.focal_length * (-1)**(forward + 1)
        
        if np.ndim(points) == 1:
            if np.ndim(self.offset) == 1:
                self.offset = max(self.offset)
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(np.sqrt((points-self.offset)**2 + self.focal_length**2)-self.focal_length)
                phase = np.exp(1j * phase)
                return phase
            else:
                # If focal lenth = 0, the phase mask does nothing
                return np.ones_like(points)
            
        elif np.ndim(points) == 2:
            if np.ndim(self.offset) == 0:
                self.offset = [self.offset, self.offset]
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(np.sqrt((points[0]-self.offset[0])**2 + (points[1]-self.offset[1])**2 + self.focal_length**2)-self.focal_length)
                phase = np.exp(1j * phase)
                return phase

            # If the focal length = 0, return a phase mask that does not change the profile
            else:
                return np.ones_like(points)
        else:
            raise ValueError("Points np.ndim should have values 1 or 2.")
        
    def apply_to(self, f0, domain, wavelength, forward = True, alias_flag = False):
        self.check_value_error()
        
        if alias_flag is None:
            alias_flag = self._check_lens_for_alias(domain, wavelength)
        if alias_flag:
            Warning("Alias may affect application of lens phase.")
            
        phase = self.compute_phase(domain, wavelength, forward = forward, alias_flag = alias_flag)
        
        if alias_flag is False:
            return f0 * phase * self.loss
        else:

            # Compute normalization constant for initial beam profile
            norm_const = np.sqrt(sum(abs(f0) ** 2))

            # Apply the lens phase mask by convolution with the initial beam profile
            f0 = convolve(phase, f0, mode='same')

            # Renormalize the resulting profile
            f0 = norm_const * f0 / np.sqrt(sum(abs(f0) ** 2))
            return f0 * self.loss

    def _check_lens_for_alias(self, domain, wavelength, use_prints=True):
        raise NotImplementedError()
        
class LensSpheric:
    def __init__(self,
                 focal_length=0,
                 focal_length_tolerance=0,
                 radius = 50,
                 n_lens = 1.5,
                 d = 1):
        self.type = "lens"
        self.subtype = "hyperbolic"
        self.focal_length = focal_length
        self.focal_length_tolerance = focal_length_tolerance
        self.radius = radius
        self.n_lens = n_lens
        self.d = d
        self.offset = 0
        self.offset_tolerance = 0
        self.loss = 0

    def check_value_error(self):
        error_message = []

        # check if focal_length is complex
        if _is_complex(self.focal_length) == True:
            error_message.append("Focal length should be real.")

        # check if focal_length_tolerance is positive
        if _is_complex(self.focal_length_tolerance) == True:
            error_message.append("Focal length tolerance should be real.")
        else:
            if _is_negative(self.focal_length_tolerance) == True:
                error_message.append("Focal length tolerance should be positive.")
                
        if not _is_less_or_equal_than_one_abs(self.loss):
            error_message.append("Loss should have an absolute value smaller than 1.")
            if _is_negative(self.loss):
                error_message.append("Loss should be positive.")

        # Rewrite needed
        #---------------------------------------------------------------------
        # if self.dim == 1:
        #     _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, None, None)

        # if self.dim == 2:
        #     _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, self.y_offset,
        #                               self.y_offset_tolerance)

        # print result of the check
        if len(error_message) != 0:
            print(error_message)
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            raise ValueError(error_message_all)

    def compute_phase(self, domain, wavelength, n0=1, forward = True, alias_flag=False):
        self.check_value_error()

        # Compute the wave number
        k = 2 * np.pi / wavelength * n0
        k_lens = 2 * np.pi / wavelength * self.n_lens
        local_focal_length = self.focal_length * (-1)**(forward + 1)
        
        if domain.dim == 1:
            if np.ndim(self.offset) == 1:
                self.offset = max(self.offset)
            dx = domain.steps[0]
            Nx = domain.sizes[0]
        elif domain.dim == 2:
            if np.ndim(self.offset) == 0:
                self.offset = [self.offset, self.offset]
            dx, dy = domain.steps
            Nx, Ny = domain.sizes
        else:
            raise ValueError("Domain dim should have values 1 or 2.")

        # The 1-dimensional transversal case
        if domain.dim == 1:

            # Check if focal length = 0
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(self.radius - np.sqrt(self.radius**2 - domain.generate_domain()**2)) -k_lens*(self.d - self.radius + np.sqrt(self.radius**2 - domain.generate_domain()**2))
                phase = np.exp(1j * phase)
                return phase
            else:
                # If focal lenth = 0, the phase mask does nothing
                return np.ones(Nx)

        # The 2-dimensional transversal case
        elif domain.dim == 2:

            # Check if focal length = 0
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(np.sqrt((domain.generate_domain()[0]-self.offset[0])**2 + (domain.generate_domain()[1]-self.offset[1])**2 + self.focal_length**2)-self.focal_length)
                phase = np.exp(1j * phase)
                return phase

            # If the focal length = 0, return a phase mask that does not change the profile
            else:
                return np.ones([Nx, Ny])
            
    def _compute_phase_at_points(self, points, wavelength, n0 = 1, forward = True):
        
        self.check_value_error()

        # Compute the wave number
        k = 2 * np.pi / wavelength * n0
        local_focal_length = self.focal_length * (-1)**(forward + 1)
        
        if np.ndim(points) == 1:
            if np.ndim(self.offset) == 1:
                self.offset = max(self.offset)
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(np.sqrt((points-self.offset)**2 + self.focal_length**2)-self.focal_length)
                phase = np.exp(1j * phase)
                return phase
            else:
                # If focal lenth = 0, the phase mask does nothing
                return np.ones_like(points)
            
        elif np.ndim(points) == 2:
            if np.ndim(self.offset) == 0:
                self.offset = [self.offset, self.offset]
            if self.focal_length != 0:

                # Compute the phase
                phase = -k*(np.sqrt((points[0]-self.offset[0])**2 + (points[1]-self.offset[1])**2 + self.focal_length**2)-self.focal_length)
                phase = np.exp(1j * phase)
                return phase

            # If the focal length = 0, return a phase mask that does not change the profile
            else:
                return np.ones_like(points)
        else:
            raise ValueError("Points np.ndim should have values 1 or 2.")
        
    def apply_to(self, f0, domain, wavelength, forward, alias_flag = False):
        self.check_value_error()
        
        if alias_flag is None:
            alias_flag = self._check_lens_for_alias(domain, wavelength)
        if alias_flag:
            Warning("Alias may affect application of lens phase.")
            
        phase = self.compute_phase(domain, wavelength, forward = forward, alias_flag = alias_flag)
        
        if alias_flag is False:
            return f0 * phase * self.loss
        else:

            # Compute normalization constant for initial beam profile
            norm_const = np.sqrt(sum(abs(f0) ** 2))

            # Apply the lens phase mask by convolution with the initial beam profile
            f0 = convolve(phase, f0, mode='same')

            # Renormalize the resulting profile
            f0 = norm_const * f0 / np.sqrt(sum(abs(f0) ** 2))
            return f0 * self.loss

    def _check_lens_for_alias(self, domain, wavelength, use_prints=True):
        raise NotImplementedError()