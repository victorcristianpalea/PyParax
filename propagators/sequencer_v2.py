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
# import pyvista as pv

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
        self.all_args = list(inspect.signature(eval('self.obj.apply_to')).parameters.values())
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
            plt.plot(np.abs(f0)+k)
            for idx, j in enumerate(i.action.args):
                i.action.args[idx] = eval(j)
            f0 = i.action.run_action()
            k += np.max(np.abs(f0))
        plt.plot(np.abs(f0)+k)
        self.__initialize__()
        return f0
    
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
        self.local_data = []
        self.activated_positions = [False]
        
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
            
    def __delete_local_data__(self):
        self.local_data = []
        self.activated_positions = []
            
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
    
    def through(self, f0, domain, wavelength, start, stop, call_plotter = True, color = '-b', which = 'abs', clear = True):
        self.__delete_local_data__()
        
        if start not in self.steps_positions:
            self._slice(start, domain = None)
        if stop not in self.steps_positions:
            self._slice(stop, domain = None)
        start_idx = self.steps_positions.index(start)
        stop_idx = self.steps_positions.index(stop)
        
        print(self.steps_positions)
        print(start_idx)
        print(stop_idx)
        
        if start_idx == stop_idx:
            print("start_idx == stop_idx", start_idx, stop_idx)
            return f0
        
        if start_idx > stop_idx:
            forward = False
        elif start_idx < stop_idx:
            forward = True
        elif start_idx == stop_idx:
            return f0
            
        for idx, i in enumerate(self.steps):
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
        
        through_steps = np.arange(min(start_steps_idx, stop_steps_idx), max(start_steps_idx, stop_steps_idx)+1)[::(-1)**(forward+1)]
        print(through_steps)
        # print(self.steps)
        self.activated_positions = [False] * (np.size(self.steps_positions))
        
        self.local_data.append(f0)
        
        for i in through_steps:
            # print(i)
            self.activated_positions[i] = self.steps_positions[i]
            if call_plotter:
                if forward == True:
                    self.plotter(f0, domain, self.steps[i].input_pos, color, which)
#                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].input_pos, '-g')
                else:
                    self.plotter(f0, domain, self.steps[i].output_pos, color, which)
#                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].output_pos, '-g')
        
            for idx, j in enumerate(self.steps[i].action.args):
                self.steps[i].action.args[idx] = eval(j)
            self.steps[i].action.kwargs['forward'] = forward
            f0 = self.steps[i].action.run_action()
            self.local_data.append(f0)
        self.activated_positions[i+1] = self.steps_positions[i+1]
        print(self.activated_positions)
        if call_plotter:
            if forward == True:
                self.plotter(f0, domain, self.steps[through_steps[-1]].output_pos, color, which)
    #            plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].output_pos, color)
            else:
                self.plotter(f0, domain, self.steps[through_steps[-1]].input_pos, color, which)
    #            plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].input_pos, color)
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
    
    def jump(self, f0, domain, wavelength, start, stop, call_plotter = True, color = '-b', which = 'abs', clear = True):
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
        print(jump_steps)
        
        for i in jump_steps:
            # print(i)
            if call_plotter:
                if forward == True:
                    self.plotter(f0, domain, local_sequence.steps[i].input_pos, color, which)
#                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].input_pos, '-g')
                else:
                    self.plotter(f0, domain, local_sequence.steps[i].output_pos, color, which)
#                    plt.plot(eval('np.'+ which)(f0)+self.steps[i].output_pos, '-g')
            
            for idx, j in enumerate(local_sequence.steps[i].action.args):
                local_sequence.steps[i].action.args[idx] = eval(j)
            local_sequence.steps[i].action.kwargs['forward'] = forward
            f0 = local_sequence.steps[i].action.run_action()
        if call_plotter:
            if forward == True:
                self.plotter(f0, domain, local_sequence.steps[jump_steps[-1]].output_pos, color, which)
    #            plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].output_pos, color)
            else:
                self.plotter(f0, domain, local_sequence.steps[jump_steps[-1]].input_pos, color, which)
    #            plt.plot(eval('np.'+ which)(f0)+self.steps[through_steps[-1]].input_pos, color)
        del local_sequence
        # self.__initialize__()
        return f0
    
    def sweep(self, f0, domain, wavelength, start, color = '-b', which = 'abs'):
        if start not in self.steps_positions:
            self._slice(start, domain = None)
        # start_idx = self.steps_positions.index(start)
        
        if np.ndim(f0) == 1:
            # print("Start forward.")
            self.through(f0, domain, wavelength, start, self.max_length, call_plotter = True, color = color, which = which, clear = False)
            # print('Start backward.')
            self.through(f0, domain, wavelength, start, 0, call_plotter = True, color = color, which = which, clear = True)
        else:
            self.through(f0, domain, wavelength, start, self.max_length, call_plotter = True, color = color, which = which, clear = False)
        self.__initialize__()
        
    def _equi_slicer(self, step):
        equi_slicer_steps = np.arange(0, self.max_length + step, step)
        equi_seq = sequence(self.system, solver = self.solver)
        for i in equi_slicer_steps:
            try:
                equi_seq._slice(i)
            except:
                pass    
        return equi_seq
    
    def investigate_propagation(self, step, f0, domain, wavelength, start, color = '-b', which = 'abs'):
        equi_seq = self._equi_slicer(step)
        if np.ndim(f0) == 1:
            all_data = np.zeros((len(self.steps_positions), np.size(f0))) + 0j
        fig = plt.figure()
        ax = plt.gca()
        equi_seq.sweep(f0, domain, wavelength, start, color = color, which = which)
        del equi_seq
        self.__initialize__()
    
    def plotter(self, f0, domain, pos, color, which):
        if domain.dim == 1:
            domain_x = domain.generate_domain()
            ax = plt.gca()
            ax.plot(domain.generate_domain(), eval('np.'+ which)(f0) + pos, color)
            # self.local_data.append(f0.tolist())
            # print(np.shape(self.local_data))
            
            # ax.imshow(np.array(self.local_data), cmap = 'gray')

            
        elif domain.dim == 2:
            domain_x, domain_y = domain.generate_domain()
            ax = plt.gca()
            plt.imshow(eval('np.'+ which)(f0), extent = (np.min(domain_x), np.max(domain_x), np.min(domain_y), np.max(domain_y)))
            # ax.contourf(domain_x, domain_y, eval('np.'+ which)(f0), 100, zdir='z', offset=pos, alpha = 0.1)
            
    def plot_local_data(self, domain, color, which):
        if domain.dim == 1:
            domain_x = domain.generate_domain()
            k = 0
            for i in self.activated_positions:
                if i is not False:
                    if which == 'abs':
                        plt.plot(domain_x, np.abs(self.local_data[k])+i, color = color)
                        k += 1
                    if which == 'angle':
                        plt.plot(domain_x, np.angle(self.local_data[k])+i, color = color)
                        k += 1
                    if which == 'real':
                        plt.plot(domain_x, np.real(self.local_data[k])+i, color = color)
                        k += 1
                    if which == 'imag':
                        plt.plot(domain_x, np.imag(self.local_data[k])+i, color = color)
                        k += 1
"""
A existat o problema la through care a fost rezolvata introducand variabila clear
care defineste daca se face join la pozitiile start si stop introduse.

-------------------------------------------------------------------------------
IMPORTANT: toate functiile ce folosesc plot pot fi folosite doar pt 1D. Vezi
cum faci un plotter local pentru a extinde la 2D.
-------------------------------------------------------------------------------
"""
            