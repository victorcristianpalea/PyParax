# -*- coding: utf-8 -*-
"""
Created on Sun Nov 13 02:41:17 2022

@author: victor
"""

import numpy as np

def _check_dim(value):
    return value == 1 or value == 2


def _is_int(value):
    return int(value) == value


def _is_complex(value):
    return type(value) == complex


def _is_negative(value):
    if _is_complex(value) == False:
        return value < 0


def _is_less_than_one(value):
    if _is_complex(value) == False:
        return value < 1
    
def _is_less_or_equal_than_one_abs(value):
    if _is_complex(value) == False:
        return np.abs(value) <= 1

def _is_less_than_one_any(ndarray):
    return any(ndarray < 1.)


def _is_not_ndarray(value):
    return type(value) is not np.ndarray


def _is_complex_any(ndarray):
    return any(np.iscomplex(ndarray))


def _check_value_error_offset(error_message, x_offset, x_offset_tolerance, y_offset=None, y_offset_tolerance=None):
    # check if x_offset is complex
    if _is_complex(x_offset) == True:
        error_message.append("Offset on X axis should be real.")

    # check if x_offset_tolerance is positive
    if _is_complex(x_offset_tolerance) == True:
        error_message.append("Offset tolerance on X axis should be real.")
    else:
        if _is_negative(x_offset_tolerance) == True:
            error_message.append("Offset tolerance on X axis should be positive.")

    if (y_offset is not None) and (y_offset_tolerance is not None):
        # check if y_offset is complex
        if _is_complex(y_offset) == True:
            error_message.append("Offset on X axis should be real.")

        # check if y_offset_tolerance is positive
        if _is_complex(y_offset_tolerance) == True:
            error_message.append("Offset tolerance on X axis should be real.")
        else: 
            if _is_negative(y_offset_tolerance) == True:
                error_message.append("Offset tolerance on X axis should be positive.")


def _shift(f, dx, x_offset, dy=None, y_offset=None):
    x_offset_pixels = int(round(x_offset / dx))
    if (dy is not None) and (y_offset is not None):
        if f.ndim == 2:
            y_offset_pixels = int(round(y_offset / dy))

            f = np.roll(f, x_offset_pixels, axis=0)
            f = np.roll(f, y_offset_pixels, axis=1)
        else:
            raise ValueError("ndim of f is not 2.")
    else:
        f = np.roll(f, x_offset_pixels)
    return f