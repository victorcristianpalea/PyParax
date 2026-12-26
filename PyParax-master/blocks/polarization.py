# -*- coding: utf-8 -*-
"""
Created on Fri Sep 25 01:13:47 2026

@author: ASUS
"""

from pyparax.solvers.vector import VolumetricVectorSolver

class BulkVolumetricMedia:
    def __init__(self, volume_directory_path, total_length, dz_marching=0.1, name="SSD_Streamed_Volume"):
        self.type = "bulk_volume"
        self.name = name
        self.length = total_length
        self.dz = dz_marching
        self.volume_dir = volume_directory_path

    def apply_to(self, f0, domain, wavelength, forward=True):
        """Passes your field straight through the disk-streaming solver matrix framework."""
        solver_engine = VolumetricVectorSolver(self.volume_dir, self.length, self.dz)
        f0 = solver_engine.run_forward(f0, domain, wavelength)
        self.last_reflection_cache = solver_engine.reflected_data_store
        return f0