# -*- coding: utf-8 -*-
"""
Created on Sun Nov 13 02:56:58 2022

@author: victor
"""
import numpy as np

from pyparax.blocks.misc import _is_complex, _is_negative, _is_int

class TransverseDomain:
    def __init__(self, steps, sizes):
        self.type = 'domain'
        self.steps = steps
        self.sizes = sizes
        self.check_value_error()
        self.dim = len(steps)

    def check_value_error(self):
        error_message = []

        if (len(self.steps) == 1 or len(self.steps) == 2) == False:
            error_message.append("len(steps) can be only 1 or 2.")

        if (len(self.sizes) == 1 or len(self.sizes) == 2) == False:
            error_message.append("len(sizes) can be only 1 or 2.")

        if len(self.sizes) != len(self.steps):
            error_message.append("len(steps) != len(sizes)")

        for i, j in zip(self.steps, self.sizes):
            if _is_complex(i) or _is_negative(i):
                error_message.append("step value must be real and positive")
            if _is_complex(j) or _is_negative(j) or (1 - _is_int(j)):
                error_message.append("size value must be integer and positive")

        if len(error_message) != 0:
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            print(error_message_all)
            raise ValueError(error_message_all)

    def generate_domain(self):
        self.check_value_error()
        if len(self.steps) == 1:
            dx = self.steps[0]
            Nx = self.sizes[0]
            domain = (np.arange(Nx) - Nx / 2. + 0.5) * dx
            self.domain = domain
            return domain
        elif len(self.steps) == 2:
            dx, dy = self.steps
            Nx, Ny = self.sizes
            x_domain = (np.arange(Nx) - Nx / 2. + 0.5) * dx
            y_domain = (np.arange(Ny) - Ny / 2. + 0.5) * dy
            domain = np.meshgrid(x_domain, y_domain)
            self.domain = domain
            return domain
        
    def generate_borders(self):
        self.check_value_error()
        if len(self.steps) == 1:
            dx = self.steps[0]
            Nx = self.sizes[0]
            
            border_left = (-Nx / 2. + 0.5) * dx
            border_right = (Nx / 2. - 0.5) * dx
            
            return border_left, border_right
        if len(self.steps) == 2:
            dx, dy = self.steps
            Nx, Ny = self.sizes
            
            border_left_x = (-Nx / 2. + 0.5) * dx
            border_right_x = (Nx / 2. - 0.5) * dx
            
            border_left_y = (-Ny / 2. + 0.5) * dy
            border_right_y = (Ny / 2. - 0.5) * dy
            
            return border_left_x, border_right_x, border_left_y, border_right_y