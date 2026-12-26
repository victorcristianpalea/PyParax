# -*- coding: utf-8 -*-
"""
Created on Sun Nov 13 02:51:31 2022

@author: victor
"""

import numpy as np
from pyparax.blocks.misc import _is_not_ndarray, _check_dim, _check_value_error_offset, _shift

class PhaseMask:
    def __init__(self,
                 phase=0,
                 dim=1):
        self.type = "mask"
        self.subtype = 'phase'
        self.phase = phase
        self.dim = dim
        self.x_offset = 0
        self.x_offset_tolerance = 0
        if dim == 2:
            self.y_offset = 0
            self.y_offset_tolerance = 0

    def check_value_error(self):
        error_message = []

        # check if phase is ndarray
        if _is_not_ndarray(self.phase):
            error_message.append("Phase mask should be an array.")

        # check if dim is 1 or 2
        if _check_dim(self.dim) == False:
            error_message.append("dim variable should be 1 or 2.")

        if self.dim == 1:
            _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, None, None)

        if self.dim == 2:
            _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, self.y_offset,
                                      self.y_offset_tolerance)

        # print result of the check
        if len(error_message) != 0:
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            raise ValueError(error_message_all)

    def apply_to(self, f0, domain, forward = True):
        self.check_value_error()
        if self.dim == domain.dim:
            if domain.dim == 1:
                dx = domain.steps[0]
            elif domain.dim == 2:
                dx, dy = domain.steps

        if np.shape(f0) == np.shape(self.phase):
            phase = _shift(self.phase, dx, self.x_offset, dy, self.y_offset)
            f0 = f0 * phase**((-1)**(forward+1))
        else:
            raise ValueError("Dimension mismatch between function and phase.")
        return f0


class AmplitudeMask:
    def __init__(self,
                 amplitude=0,
                 dim=1):
        self.type = "mask"
        self.subtype = 'amplitude'
        self.amplitude = amplitude
        self.dim = dim
        self.x_offset = 0
        self.x_offset_tolerance = 0
        if self.dim == 2:
            self.y_offset = 0
            self.y_offset_tolerance = 0

    def check_value_error(self):
        error_message = []

        # check if phase is ndarray
        if _is_not_ndarray(self.amplitude):
            error_message.append("Amplitude mask should be an array.")

        if self.dim == 1:
            _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, None, None)

        if self.dim == 2:
            _check_value_error_offset(error_message, self.x_offset, self.x_offset_tolerance, self.y_offset,
                                      self.y_offset_tolerance)

        # print result of the check
        if len(error_message) != 0:
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            raise ValueError(error_message_all)

    def apply_to(self, f0, domain, forward = True):
        self.check_value_error()
        if self.dim == domain.dim:
            if domain.dim == 1:
                dx = domain.steps[0]
            elif domain.dim == 2:
                dx, dy = domain.steps
        if np.shape(f0) == np.shape(self.amplitude):
            if domain.dim == 1:
                amplitude = _shift(self.amplitude, dx, self.x_offset, None, None)
            if domain.dim == 2:
                amplitude = _shift(self.amplitude, dx, self.x_offset, dy, self.y_offset)
            f0 = f0 * amplitude
        else:
            raise ValueError("Dimension mismatch between function and phase.")
        return f0
    
def amp_circular_hole_2d(domain, radius):
    if domain.dim != 2:
        raise ValueError("Domain dimension must be 2.")
    else:
        amp = domain.generate_