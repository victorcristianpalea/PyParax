#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 16 20:24:12 2022

@author: victor
"""
from copy import deepcopy

import pyparax
import pyparax.blocks as blocks
# from .. import blocks
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import interp2d
import matplotlib.pyplot as plt
import inspect
# import plotly.graph_objs as go
import plotly.graph_objects as go
# import pyvista as pv
import plotly.io as pio

class data_struct:
    def __init__(self, data, domain = None):
        if np.size(np.shape(data)) == np.size(domain.sizes):
            self.f0 = data
            self.domain = domain
        else:
            raise ValueError("Data and domain don't have the same dimension.")
        
class action_struct:
    def __init__(self, obj):
        self.obj = obj
        self.all_args = list(inspect.signature(self.obj.apply_to).parameters.values())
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
        
        # print(self.args)
        # print(self.kwargs)
        
    def run_action(self):
        return self.obj.apply_to(*self.args, **self.kwargs)
    
# class action_struct:
#     def __init__(self, obj):
#         self.obj = obj
#         # Get the actual parameters that this specific object's apply_to expects
#         sig = inspect.signature(self.obj.apply_to)
#         self.required_params = list(sig.parameters.keys())

#     def run_action(self, **global_context):
#         """
#         Dynamically filters the global variables to pass exactly what 
#         this block's apply_to method wants.
#         """
#         # Build a custom keyword dictionary for this specific method call
#         execution_kwargs = {}
#         for param in self.required_params:
#             if param in global_context:
#                 execution_kwargs[param] = global_context[param]
                
#         # Execute natively without a single string eval() statement!
#         return self.obj.apply_to(**execution_kwargs)

class step:
    def __init__(self, 
                 input_step = None, 
                 output_step = None, 
                 action = None, 
                 data = None):
        
        self.input_step = input_step
        self.output_step = output_step
        self.input_pos = None
        self.output_pos = None
        self.action = action
        self.data = data
        self.idx = 0
        self.status = "Idle"
    
    def link_input_step(self, input_step):
        if self._check_io(input_step):
            if self.input_step is not None:
                self.detach_input_step()
            self.input_step = input_step
            input_step.output_step = self
        
    def link_output_step(self, output_step):
        if self._check_io(output_step):
            if self.output_step is not None:
                self.detach_output_step()
            self.output_step = output_step
            output_step.input_step = self
        
    def detach_input_step(self):
        self.input_step.output_step = None
        self.input_step = None
        self.input_pos = None
        
    def detach_output_step(self):
        self.output_step.input_step = None
        self.output_step = None
        self.output_pos = None
        
    def _diag_step(self):
        print('Input:', self.input_step)
        print('Output:', self.output_step)
        print('Action:', self.action)
        print('Data:', self.data)
        
    def _check_io(self, io_arg):
        if isinstance(io_arg, step):
            return True
        else:
            return False
    
    def propagate(self, f0, domain, wavelength):
        k = 0
        for i in self.steps:
            # plt.plot(np.abs(f0)+k)
            for idx, j in enumerate(i.action.args):
                i.action.args[idx] = eval(j)
            f0 = i.action.run_action()
            k += np.max(np.abs(f0))
        # plt.plot(np.abs(f0)+k)
        self.__initialize__()
        return f0
    
class numerical_solution:
    def __init__(self):
        self.data_dict = {}
        self.overwrite = True
    
    def check_position(self, pos):
        if self.data_dict.get(pos) is None:
            return False
        else:
            return True
    
    def add_item(self, pos, f):
        # print("item added")
        if self.overwrite:
            if self.check_position(pos) == False:
                self.data_dict.update({pos: f})
        else:
            if self.check_position(pos) == True:
                print("Position already used and self.overwrite == False.")
            else:
                self.data_dict.update({pos: f})
        # print(self.data_dict.keys())
    
    def return_positions(self):
        return [*self.data_dict.keys()]
    
class propagator_step:
    def __init__(self):
        self.steps = []
        self.length = 0
        
    def insert(self, step, idx = -1):
        self.steps.insert(idx, step)
        self.length += step.action.obj.length
    
    def delete(self, idx = -1):
        self.length -= self.steps[idx].action.obj.length
        self.steps.pop(idx)
    
class sequence:
    def __init__(self, system = None, solver = None):
        self.system = deepcopy(system)
        self.solver = solver
        self.local_data = numerical_solution()
        
        if self.system is not None:
            self.__initialize__()
        
    def __initialize__(self):
        self.input_dict ={}
        self.max_length = 0
        self.steps_positions = [0]
        self.steps = []

        for idx, i in enumerate(self.system):
            self.steps.append(step(action = action_struct(obj = i)))
            self.steps[idx].action.obj.solver = self.solver
            self.steps[idx].idx = idx
            # print(i.length)
            if i.__module__ == 'pyparax.blocks.media':
                self.max_length += i.length
                self.steps_positions += [self.max_length]
            else:
                self.steps_positions += [self.steps_positions[-1]]
            
        self.__link__()
        self.__sync_positions__()
        self.__init_positions__()
        
        for obj in self.system:
            for i in inspect.getmembers(obj, predicate = inspect.ismethod):
                if i[0][0] != '_':
                    methods = list(inspect.signature(eval('obj.' + i[0])).parameters.keys())
                    # print(i[0], ':', methods)
                    for k in methods:
                        if k not in self.input_dict:
                            self.input_dict[k] = None
        # print(self.input_dict)
        
    def __init_positions__(self):
        pos = 0
        for i in self.steps:
            i.input_pos = pos
            if 'length' in i.action.obj.__dict__:
                pos += i.action.obj.length
            i.output_pos = pos
        
    def __link__(self):
        for idx, i in enumerate(self.steps[1:-1]):
            i.link_input_step(self.steps[idx])
            i.link_output_step(self.steps[idx+2])
    
    def __update_local_data__(self, pos, f0):
        self.local_data.add_item(pos, f0)
        
    def __delete_local_data__(self):
        self.local_data = numerical_solution()
    
    def __sync_positions__(self):
        return 0
    
    def _print_link_structure(self):
        print("Step", 0, 'is linked to: \n output = ', self.steps[0].output_step.idx)
        print("Action:", self.steps[0].action.obj)
        for i in self.steps[1:-1]:
            print("Step", i.idx, 'is linked to: \n input = ', i.input_step.idx, '\n output = ', i.output_step.idx)
            print("Action:", i.action.obj)
        print("Step", self.steps[-1].idx, 'is linked to: \n input = ', self.steps[-1].input_step.idx)
        print("Action:", self.steps[-1].action.obj)
            
    def _slice(self, position, domain = None):
        if position < 0 or position > self.max_length:
            raise ValueError("Position out of system.")
        
        if position in self.steps_positions:
            raise ValueError("Position already in system. Slice aborted.")
        
        temp_position = 0
        for idx, i in enumerate(self.system):
            if i.__module__ == 'pyparax.blocks.media':
                temp_position += i.length
            if temp_position > position:
                media_type = self.system[idx].__class__
                length = self.system[idx].length
                self.system.insert(idx, media_type(None, position - (temp_position - length)))
                # print(position - (temp_position - length))
                self.system[idx+1] = media_type(None, temp_position - position)
                # print(temp_position - position)
                break
        self.__initialize__()
        
    def _join(self, position: float):
        if position <= 0 or position >= self.max_length:
            raise ValueError("Position out of system or is edge.")
        
        if position not in self.steps_positions:
            raise ValueError("Position not in system. Join aborted.")
        
        temp_position = 0
        for idx, i in enumerate(self.system):
            if i.__module__ == 'pyparax.blocks.media':
                temp_position += i.length
            if temp_position == position:
                if type(self.system[idx]) == type(self.system[idx+1]) and self.system[idx].__module__ == 'pyparax.blocks.media':
                    length = self.system[idx].length + self.system[idx+1].length
                    self.system[idx] = self.system[idx].__class__(None, length)
                    self.system.pop(idx+1)
                    break
                else:
                    raise ValueError("Position cannot be joined because a " + str(self.system[idx+1].__class__) + ' exists there.')
        self.__initialize__()
        
    def _join_global(self):
        for i in self.steps_positions:
            try:
                self._join(i)
            except:
                pass    
        
    def insert_step(self, step, idx = -1):
        self.steps.insert(idx, step)
        self.system.insert(idx, step.action)
        self.__initialize__()
        
    def delete_step(self, idx = -1):
        self.steps.pop(idx)
        self.system.pop(idx)
        self.__initialize__()
    
    """
    def propagate(self, f0, domain, wavelength, forward=True):
        # 1. Gather the live execution parameters into a context dictionary
        context = {
            "f0": f0,
            "domain": domain,
            "wavelength": wavelength,
            "forward": forward
        }
        
        # 2. Step through the blocks smoothly
        for idx, i in enumerate(self.steps):
            # Pass the whole context; the action will extract what it requires
            f0 = i.action.run_action(**context)
            
            # Update the active field in the context for the next block
            context["f0"] = f0 
            
        return f0
    """
        
    def propagate(self, f0, domain, wavelength):
        
        for idx, i in enumerate(self.steps):
            plt.plot(np.abs(f0)+self.steps_positions[idx], '-r')
            for idx, j in enumerate(i.action.args):
                i.action.args[idx] = eval(j)
            # print(i.action.args)
            # for idx, j in enumerate(i.action.kwargs):
            #     i.action.kwargs[idx] = eval(j)
            f0 = i.action.run_action()
        plt.plot(np.abs(f0)+self.steps_positions[-1],'-r')
        self.__initialize__()
        return f0
    
    def through(self, f0, domain, wavelength, start, stop, final_step_plot = True, color = '-b', which = 'abs', clear = True, fig = None):
        
        if start not in self.steps_positions:
            self._slice(start, domain = None)
        if stop not in self.steps_positions:
            self._slice(stop, domain = None)
        start_idx = self.steps_positions.index(start)
        stop_idx = self.steps_positions.index(stop)
        
        # print(self.steps_positions)
        # print(start_idx)
        # print(stop_idx)
        
        if start_idx == stop_idx:
            print("start_idx == stop_idx", start_idx, stop_idx)
            return f0
        
        if start_idx > stop_idx:
            forward = False
        elif start_idx < stop_idx:
            forward = True
        elif start_idx == stop_idx:
            return f0
        
        start_fixed_flag = False
        stop_fixed_flag = False
        
        for idx, i in enumerate(self.steps):
            if forward:
                if i.input_pos == start:
                    if start_fixed_flag == False:
                        start_steps_idx = idx
                        start_fixed_flag = True
                if i.output_pos == stop:
                    if stop_fixed_flag == False:
                        stop_steps_idx = idx
                        stop_fixed_flag = True
            if not forward:
                if i.input_pos == stop:
                    if start_fixed_flag == False:
                        start_steps_idx = idx
                        start_fixed_flag = True
                if i.output_pos == start:
                    if stop_fixed_flag == False:
                        stop_steps_idx = idx
                        stop_fixed_flag = True
            if start_fixed_flag == True and stop_fixed_flag == True:
                break
        
        through_steps = np.arange(min(start_steps_idx, stop_steps_idx), max(start_steps_idx, stop_steps_idx)+1)[::(-1)**(forward+1)]
        print(through_steps)
        # print(self.steps)

        for i in through_steps:
            self.__update_local_data__(self.steps_positions[i], f0)
#             if final_step_plot:
#                 if forward == True:
#                     self.plotter(f0, domain, self.steps[i].input_pos, color, which, fig = fig)
# #                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].input_pos, '-g')
#                 else:
#                     self.plotter(f0, domain, self.steps[i].output_pos, color, which, fig = fig)
# #                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].output_pos, '-g')
            for idx, j in enumerate(self.steps[i].action.args):
                self.steps[i].action.args[idx] = eval(j)
            self.steps[i].action.kwargs['forward'] = forward
            f0 = self.steps[i].action.run_action()
        self.__update_local_data__(self.steps_positions[i+1], f0)
        # if final_step_plot:
#             if forward == True:
#                 self.plotter(f0, domain, self.steps[through_steps[-1]].output_pos, color, which, fig = fig)
               # plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].output_pos, color)
#             else:
#                 self.plotter(f0, domain, self.steps[through_steps[-1]].input_pos, color, which, fig = fig)
# #            plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].input_pos, color)
        if clear:
            try:
                self._join(start)
            except:
                pass
            try:
                self._join(stop)
            except:
                pass
        self.__initialize__()
        return f0
    
    def jump(self, f0, domain, wavelength, start, stop, final_step_plot = True, color = '-b', which = 'abs', clear = True, fig = None):
        local_sequence = sequence(system = self.system, solver = self.solver)
        local_sequence._join_global()
        if start not in local_sequence.steps_positions:
            local_sequence._slice(start, domain = None)
        if stop not in local_sequence.steps_positions:
            local_sequence._slice(stop, domain = None)
        start_idx = local_sequence.steps_positions.index(start)
        stop_idx = local_sequence.steps_positions.index(stop)
        
        # print(self.steps_positions)
        # print(start_idx)
        # print(stop_idx)
        
        if start_idx == stop_idx:
            print("start_idx == stop_idx", start_idx, stop_idx)
            return f0
        
        if start_idx > stop_idx:
            forward = False
        elif start_idx < stop_idx:
            forward = True
        elif start_idx == stop_idx:
            return f0
            
        for idx, i in enumerate(local_sequence.steps):
            if forward:
                if i.input_pos == start:
                    start_steps_idx = idx
                if i.output_pos == stop:
                    stop_steps_idx = idx
            if not forward:
                if i.input_pos == stop:
                    start_steps_idx = idx
                if i.output_pos == start:
                    stop_steps_idx = idx
                    
        jump_steps = np.arange(min(start_steps_idx, stop_steps_idx), max(start_steps_idx, stop_steps_idx)+1)[::(-1)**(forward+1)]
        
        for i in jump_steps:
            # print(i)
#             if final_step_plot:
#                 if forward == True:
#                     self.plotter(f0, domain, local_sequence.steps[i].input_pos, color, which, fig = fig)
# #                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].input_pos, '-g')
#                 else:
#                     self.plotter(f0, domain, local_sequence.steps[i].output_pos, color, which, fig = fig)
# #                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].output_pos, '-g')
            
            for idx, j in enumerate(local_sequence.steps[i].action.args):
                local_sequence.steps[i].action.args[idx] = eval(j)
            local_sequence.steps[i].action.kwargs['forward'] = forward
            f0 = local_sequence.steps[i].action.run_action()
#         if forward == True:
#             self.plotter(f0, domain, local_sequence.steps[jump_steps[-1]].output_pos, color, which, fig = fig)
# #            plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].output_pos, color)
#         else:
#             self.plotter(f0, domain, local_sequence.steps[jump_steps[-1]].input_pos, color, which, fig = fig)
# #            plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].input_pos, color)
        del local_sequence
        # self.__initialize__()
        return f0
    
    def sweep(self, f0, domain, wavelength, start, color = '-b', which = 'abs', fig = None):
        if start not in self.steps_positions:
            self._slice(start, domain = None)
        # start_idx = self.steps_positions.index(start)
        
        if np.ndim(f0) == 1:
            # print("Start forward.")
            f_forward = self.through(f0, domain, wavelength, start, self.max_length, final_step_plot = False, color = color, which = which, clear = False, fig = fig)
            # print('Start backward.')
            f_backward = self.through(f0, domain, wavelength, start, 0, final_step_plot = False, color = color, which = which, clear = True, fig = fig)
        else:
            f_forward = self.through(f0, domain, wavelength, start, self.max_length, final_step_plot = False, color = color, which = which, clear = False, fig = fig)
            f_backward = self.through(f0, domain, wavelength, start, 0, final_step_plot = False, color = color, which = which, clear = False, fig = fig)
        self.__initialize__()
        
    def _equi_slicer(self, step):
        equi_slicer_steps = np.arange(0, self.max_length + step, step)
        # equi_seq = sequence(self.system, solver = self.solver)
        for i in equi_slicer_steps:
            if i in self.steps_positions:
                pass
            else:
                self._slice(i)    
    
    def cavity_loop(self, f0, domain, wavelength, start, stop, input_t, output_t, count):
        if start not in self.steps_positions:
            raise ValueError("Start position is not in sequence steps.")
        if stop not in self.steps_positions:
            raise ValueError("Stop position is not in sequence steps.")
        if start >= stop:
            raise ValueError("Start position should be before stop position.")
        
        temp_f0 = np.zeros_like(f0)+0j
        
        for i in range(count):
            print("Intensity integral before through: " + str(np.sum(np.abs(temp_f0)**2) * domain.steps[0] * domain.steps[1]))
            new_temp_f0 = f0*input_t*np.exp(2j * np.pi * i * self.max_length/wavelength) + temp_f0
            temp_f0 = self.through(new_temp_f0, domain, wavelength, start, stop)*(1-output_t)
            print("Intensity integral after through: " + str(np.sum(np.abs(temp_f0)**2) * domain.steps[0] * domain.steps[1]))
            # plt.imshow(np.abs(temp_f0)**2)
            # plt.imshow(np.angle(temp_f0))
            # plt.figure()
            # plt.imshow(np.angle(f0*input_t*np.exp(2j * np.pi * i * self.max_length/wavelength)))
            # plt.figure()
            # plt.plot(np.abs(new_temp_f0[1000,:])**2)
            plt.plot(i, np.max(np.abs(temp_f0)), 'or')
        
        return temp_f0
    
    def plot_beam_3d(self, 
                     z_positions,
                     domain,
                     gamma=0.5,
                     threshold=0.1,
                     point_size=5,
                     auto_scale=True,
                     colorscale="Turbo",
                     which='abs'):
        """
        3D visualization of an optical beam using a point cloud.
    
        Parameters
        ----------    
        z_positions : list or ndarray
            z coordinate corresponding to each field.
    
        domain : object
            Should contain
                domain.x
                domain.y
    
        gamma : float
            Gamma correction applied to intensity.
    
        threshold : float
            Keep only pixels with normalized intensity > threshold.
    
        point_size : float
            Marker size.
    
        colorscale : str
            Plotly colorscale.
        """
    
        # ------------------------------------------------------
        # global normalization
        # ------------------------------------------------------
        
        pio.renderers.default = "browser"
        
        z_pos_temp = []
        
        for idx in z_positions:
            if idx in self.local_data.data_dict:
                z_pos_temp.append(idx)
        z_positions = np.copy(z_pos_temp)
        
        Imax = max(np.max(np.abs(self.local_data.data_dict[pos])**2) for pos in z_positions)
        # print(Imax)
        
        X, Y = domain.generate_domain()
        # X, Y = np.meshgrid(x_dom, y_dom)
    
        if auto_scale:
            Lxy = max(
                X.max() - X.min(),
                Y.max() - Y.min()
            )
        
            Lz = max(z_positions) - min(z_positions)
        
            z_scale = Lxy / Lz
        else:
            z_scale = 1.0
            
        fig = go.Figure()
    
        # ------------------------------------------------------
        # loop over propagation planes
        # ------------------------------------------------------
    
        for pos in z_positions:
    
            I = np.abs(self.local_data.data_dict[pos])**2
            I = I / Imax
            print(pos)
            I = I**gamma
    
            mask = I > threshold
            
            if which == 'abs':
                to_plot = I
            elif which == 'angle':
                to_plot = np.angle(self.local_data.data_dict[pos])
            elif which == 'real':
                to_plot = np.real(self.local_data.data_dict[pos])
            elif which == 'imag':
                to_plot = np.imag(self.local_data.data_dict[pos])
            else:
                raise ValueError("which kwarg can only take values: 'abs', 'angle', 'real', or 'imag'.")
    
            fig.add_trace(
    
                go.Scatter3d(
    
                    x=X[mask],
                    y=Y[mask],
                    z=np.full(np.count_nonzero(mask), pos * z_scale),
    
                    mode="markers",
    
                    marker=dict(
    
                        size=point_size,
    
                        color=to_plot[mask],
    
                        colorscale=colorscale,
    
                        cmin=0,
                        cmax=1,
    
                        opacity=0.2,
    
                        colorbar=dict(title="Normalized intensity")
    
                    ),
    
                    showlegend=False,
    
                    hovertemplate=
                    "x=%{x:.3g}<br>"
                    "y=%{y:.3g}<br>"
                    "z=%{z:.3g}<br>"
                    "I=%{marker.color:.3f}"
                    "<extra></extra>"
    
                )
    
            )
    
        fig.update_layout(
    
            scene=dict(
    
                xaxis_title="x",
    
                yaxis_title="y",
    
                zaxis_title=f"Propagation × {z_scale:g}",
    
                aspectmode="data"
    
            ),
    
            margin=dict(l=0, r=0, b=0, t=30),
    
            title="Beam propagation"
    
        )
    
        fig.show()
            
    """
    Trebuie salvate toate solutiile inainte de plot. Altfel plotly coloreaza dupa cum il taie capul,
    adica fie scaleaza per functie, fie coloreaza fiecare culoare cum vrea. - DONE
    
    Doar ca local_data din seq mare nu se updateaza, pt ca lucrez intr-un alt seq spart in pasi egali.
    """
                