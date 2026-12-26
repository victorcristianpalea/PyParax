# -*- coding: utf-8 -*-
"""
Created on Fri Sep 25 01:14:26 2026

@author: ASUS
"""

class VectorField:
    def __init__(self, Ex, Ey, Ez=None):
        self.Ex = Ex  # standard spatial matrix
        self.Ey = Ey  # standard spatial matrix
        self.Ez = Ez if Ez is not None else np.zeros_like(Ex)