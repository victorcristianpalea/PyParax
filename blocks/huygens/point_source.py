# -*- coding: utf-8 -*-
"""
Created on Sat Nov 19 16:58:24 2022

@author: victor
"""

import numpy as np
import matplotlib.pyplot as plt

class point_src:
    def __init__(self, x, y, z, wavelength = 5.*10**-7, vg = 3*10**8, amp = 1):
        self.pos = np.array([x,y,z])
        self.wavelength = wavelength
        self.vg = vg
        self.amp = amp
    
    def propagate2point(self, x, y, z):
        point_pos = np.array([x,y,z])
        r = np.sqrt(np.sum((self.pos - point_pos)**2))
        if np.sum(r) == 0:
            raise ValueError("Cannot compute wave at the same point as the source.")
        else:
            k = np.pi*2/self.wavelength
            wave = self.amp/r * np.exp(1j*(k*r))
            return wave
    
    def propagate2points(self, xs, ys, zs):
        waves = np.zeros_like(xs) + 0j
        for idx, _ in enumerate(xs):
            waves[idx] = self.propagate2point(xs[idx], ys[idx], zs[idx])
        return waves
    
    def propagate2grid(self, x,y,z):
        k = np.pi*2/self.wavelength
        r = np.sqrt((x-self.pos[0])**2 + (y-self.pos[1])**2 + (z-self.pos[2])**2)
        wave = self.amp/r * np.exp(1j*(k*r))
        return wave
        
wavelength = 5.*10**-7
w_order = 4.
a = point_src(wavelength/w_order, 0, 0, amp = 0.125)
a2 = point_src(0, wavelength/w_order, 0, amp = 0.125)
b = point_src(-wavelength/w_order, 0, 0, amp = 0.125)
b2 = point_src(0, -wavelength/w_order, 0, amp = 0.125)
c = point_src(0, 0, 0, amp = 0.5)

order = 10000
order_z = 100

x = np.linspace(-order*wavelength, order*wavelength, 4001)
# y = np.linspace(-order*wavelength, order*wavelength, 2001)
y = np.zeros((4001, 4001))
# z = np.ones((2001, 2001)) * order_z*wavelength
# grid_z = z
z = np.linspace(5000*wavelength, (5000+order_z)*wavelength, 4001)
# grid_x, grid_y = np.meshgrid(x,y)
grid_x, grid_z = np.meshgrid(x,z)
grid_y = y

wave_double = a.propagate2grid(grid_x, grid_y, grid_z) + b.propagate2grid(grid_x, grid_y, grid_z) + a2.propagate2grid(grid_x, grid_y, grid_z) + b2.propagate2grid(grid_x, grid_y, grid_z)
wave_single = c.propagate2grid(grid_x, grid_y, grid_z)

plt.figure()
plt.imshow(np.angle(wave_single))
plt.figure()
plt.imshow(np.angle(wave_double))

plt.figure()
plt.imshow((np.abs(wave_single)))
plt.figure()
plt.imshow((np.abs(wave_double)))

plt.figure()
plt.plot((np.abs(wave_single))[-1,:])
plt.plot((np.abs(wave_double))[-1,:])

plt.figure()
plt.plot((np.abs(wave_single))[:, 2000])
plt.plot((np.abs(wave_double))[:, 2000])

plt.figure()
plt.imshow(np.unwrap(np.unwrap(np.angle(wave_single)), axis = 0) - np.unwrap(np.unwrap(np.angle(wave_double)), axis = 0))