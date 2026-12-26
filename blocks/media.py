# -*- coding: utf-8 -*-
"""
Created on Fri Mar 26 21:16:56 2021

@author: Victor
"""

import numpy as np
import inspect

import pyparax.solvers.linear as linear_solvers

from pyparax.blocks.misc import _is_complex, _is_negative, _is_int, _is_less_than_one, _is_not_ndarray, _is_complex_any, _is_less_than_one_any

class FreeSpace:
    def __init__(self, solver = None, length=0, length_tolerance=0, refractive_index=1):
        self.type = "space"
        self.solver = solver
        self.length = length
        self.length_tolerance = length_tolerance
        self.refractive_index = refractive_index

    def check_value_error(self):
        error_message = []

        # check if length is complex
        if _is_complex(self.length) == True:
            error_message.append("Free space length should be real.")
        else:
            if _is_negative(self.length) == True:
                error_message.append("Free space length should be positive.")

        # check if length_tolerance is positive
        if _is_complex(self.length_tolerance) == True:
            error_message.append("Free space length tolerance should be real.")
        else:
            if _is_negative(self.length_tolerance) == True:
                error_message.append("Free space length tolerance should be positive.")

        # check if refractive_index is >= 1
        if _is_complex(self.refractive_index) == True:
            error_message.append("Refractive index should be real.")
        else:
            if _is_less_than_one(self.refractive_index) == True:
                error_message.append("Refractive index should be >= 1.")

        # print result of the check
        if len(error_message) != 0:
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            raise ValueError(error_message_all)

    def propagate(self, f0, domain, wavelength, z_positions = None, forward = True, method = 'fft'):
        
        """
        AM MODIFICAT SOLVERELE CA SA FIE IN FORMAT DE CLASA. PROBABIL ESTE MAI 
        OK ASA PT CA KWARGS ACUM SUNT PROPRIETATI IN CLASA RESPECTIVA.
        
        ASTA IMPLICA MODIFICARI IN TOT CODUL CA SA ADAPTEZ LA MODIFICARE.
        """
        
        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")

        if z_positions is None:
            f = self.apply_to(f0, domain, wavelength, forward = forward)
        else:
            if self.solver is None:
                solver = linear_solvers.parax_1()
                solver.fft_input = False
                solver.fft_output = False
                solver.method = 'fft'
                solver.print_progress == False
                f = solver.run(f0,
                                domain,
                                wavelength,
                                z_positions)
            else:
                f = self.solver.run(f0,
                                    domain,
                                    wavelength,
                                    z_positions)
        return f
    
    def apply_to(self, f0, domain, wavelength, forward = True):
        if self.solver is None:
            solver = linear_solvers.parax_1()
            solver.fft_input = False
            solver.fft_output = False
            solver.method = 'fft'
            solver.print_progress == False
            f = solver.run(f0,
                            domain,
                            wavelength,
                            [(-1)**(forward + 1) * self.length])
        else:
            f = self.solver.run(f0,
                        domain,
                        wavelength,
                        [(-1)**(forward + 1) * self.length])
        return f

class RefractiveIndexProfile:
    # WORK IN PROGRESS!!!
    def __init__(self, profile):
        self.type = "refractive_index_profile"
        self.profile = profile

    def check_value_error(self):
        error_message = []

        if _is_not_ndarray(self.profile):
            error_message.append("Refractive index profile should be an array.")

        if _is_complex_any(self.profile):
            error_message.append("Refractive index profile should be real.")

        if _is_less_than_one_any(self.profile):
            error_message.append("Refractive index profile should be >= 1.")

        # print result of the check
        if error_message is not []:
            error_message_all = ''
            for i in error_message:
                error_message_all += (i + "\n")
            print(error_message_all)
            raise ValueError()

class solver_data:
    def __init__(self, solver):
        self.solver = solver
        self.all_args = list(inspect.signature(eval('self.solver')).parameters.values())
        self.args = []
        self.kwargs_str = []
        for i in self.all_args:
            if i.default is i.empty and i.name != 'self':
                self.args.append(str(i))
            elif i.default is not i.empty and i.name != 'self':
                self.kwargs_str.append(str(i))
                
        self.kwargs = {}
        for i in self.kwargs_str:
            self.kwargs[i.split('=')[0]] = eval(i.split('=')[1])
        
        print(self.args)
        print(self.kwargs)
    
