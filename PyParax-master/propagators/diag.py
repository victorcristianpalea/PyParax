# -*- coding: utf-8 -*-
"""
Created on Fri Sep 23 21:02:46 2022

@author: victor
"""

import numpy as np
#import pyqtgraph as pg
import matplotlib.pyplot as plt

class mpl_basic_ploters:
    def amplitude_plotter(f, domain):
        if np.ndim(f) != domain.dim:
            raise ValueError('Dimension mismatch.')
        if domain.dim == 1:
            plt.plot(domain.generate_domain(), np.abs(f))
            plt.title('Amplitude')
            plt.xlabel('x[mm]')
        if domain.dim == 2:
            gen_dom = domain.generate_domain()
            plt.imshow(np.abs(f), extent = [np.min(gen_dom[0]), np.max(gen_dom[0]), np.min(gen_dom[1]), np.max(gen_dom[1])])
            plt.title('Amplitude')
            plt.xlabel('x[mm]')
            plt.ylabel('y[mm]')
            plt.colorbar()
            
    def phase_plotter(f, domain):
        if np.ndim(f) != domain.dim:
            raise ValueError('Dimension mismatch.')
        if domain.dim == 1:
            plt.plot(domain.generate_domain(), np.angle(f))
            plt.title('Phase')
            plt.xlabel('x[mm]')
        if domain.dim == 2:
            gen_dom = domain.generate_domain()
            plt.imshow(np.angle(f), extent = [np.min(gen_dom[0]), np.max(gen_dom[0]), np.min(gen_dom[1]), np.max(gen_dom[1])])
            plt.title('Phase')
            plt.xlabel('x[mm]')
            plt.ylabel('y[mm]')
            plt.colorbar()
            
    def jump_plotter(seq_obj, f_start, domain, wavelength, position_start, position_stop, method = 'fft', plot_type = 'abs'):
        f_stop, output_domain = seq_obj.jump(f_start, domain, wavelength, position_start, position_stop, method = 'fft')
        
        if plot_type == 'abs':
            plt.figure()
            mpl_basic_ploters.amplitude_plotter(f_start, seq_obj.domain)
            plt.figure()
            mpl_basic_ploters.amplitude_plotter(f_stop, output_domain)
        elif plot_type == 'phase':
            plt.figure()
            mpl_basic_ploters.phase_plotter(f_start, domain)
            plt.figure()
            mpl_basic_ploters.phase_plotter(f_stop, output_domain)
        else:
            raise ValueError('plot_type can be <abs> or <phase> only.')
        
    def jump_plotter_with_stops(seq_obj, f_start, domain, wavelength, position_start, position_stop, method = 'fft'):
        for idx, i in enumerate(seq_obj.steps_seq[1:]):
            mpl_basic_ploters.jump_plotter(seq_obj, f_start, domain, wavelength, position_start, position_stop, method = 'fft', plot_type = 'abs')

            
class element_diag:
    def lens_diag(lens_obj, domain, wavelength, n0 = 1, forward = True, fft_flag = False):
        if lens_obj.type != 'lens':
            raise ValueError('lens_obj type is not <lens>.')
        phase = lens_obj.compute_phase(domain, wavelength, n0=n0, forward = forward, fft_flag=fft_flag)
        mpl_basic_ploters.phase_plotter(phase, domain)
        
import pyparax as parax

system = [parax.blocks.linear.FreeSpace(1), parax.blocks.linear.LensParabolic(20), parax.blocks.linear.FreeSpace(40), parax.blocks.linear.LensParabolic(20), parax.blocks.linear.FreeSpace(10)]
max_length = 150
domain = parax.blocks.linear.TransverseDomain([0.001], [5000])
f0_original = parax.function_generators.initial_conditions.standard_initial_conditions.generate_gauss_1d(0, 0.1, 0.001, 5000)
f0_scaled = parax.propagators.sequencer.zoom_functions._auto_zoom(f0_original, domain)
seq = parax.propagators.sequencer.sequencer(domain, dim = 1, system = system)
wavelength = 0.0005
# seq.update_zoom(f0_scaled, domain, wavelength)
# for i in (np.arange(10)-4.5)*0.5+21:
#     mpl_basic_ploters.jump_plotter(seq, f0_scaled, domain, wavelength, 0, i)
mpl_basic_ploters.jump_plotter(seq, f0_scaled, domain, wavelength, 0, 41)
mpl_basic_ploters.jump_plotter(seq, f0_scaled, domain, wavelength, 0, 42)
mpl_basic_ploters.jump_plotter(seq, f0_scaled, domain, wavelength, 0, 43)
    

    

    