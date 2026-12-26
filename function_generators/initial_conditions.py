import numpy as np
import scipy.special as ss

__all__ = [
    'transverse_domain_generator',
    'generate_gauss_1d',
    'generate_gauss_2d',
    'generate_airy_1d',
    'generate_airy_2d',
    'generate_top_hat_1d',
    'generate_top_hat_2d',
    'generate_smooth_top_hat_1d',
    'generate_smooth_top_hat_2d',
    'point_source_at_a_distance_1d',
    'point_source_at_a_distance_2d',
    'n_point_sources_1d',
    'n_point_sources_2d'
]

def _parse_domain_inputs(domain, steps, sizes):
    """Internal helper to allow passing a modern TransverseDomain object OR old steps/sizes lists."""
    if hasattr(domain, 'steps') and hasattr(domain, 'sizes'):
        return domain.steps, domain.sizes
    if steps is None or sizes is None:
        raise ValueError("Must provide either a TransverseDomain object or both steps and sizes variables.")
    return steps, sizes

def transverse_domain_generator(domain=None, steps=None, sizes=None):
    """
    Generate the transversal spatial domain geometry.
    Accepts a modern TransverseDomain object OR old-style steps/sizes lists.
    """
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    
    if np.size(steps) != np.size(sizes):
        raise ValueError("Size mismatch between steps and size variables.")
    if np.size(steps) > 2:
        raise ValueError("The maximum number of transverse dimensions is 2.")
    
    # 1-dimensional case
    if np.size(steps) == 1:
        s_val = sizes[0] if isinstance(sizes, (list, np.ndarray)) else sizes
        dx_val = steps[0] if isinstance(steps, (list, np.ndarray)) else steps
        return (np.arange(0, s_val) - s_val/2. + 0.5) * dx_val
    
    # 2-dimensional case
    elif np.size(steps) == 2:
        ty, tx = np.meshgrid(
            (np.arange(0, sizes[0]) - sizes[0]/2. + 0.5) * steps[0],
            (np.arange(0, sizes[1]) - sizes[1]/2. + 0.5) * steps[1]
        )
        return tx, ty

def generate_gauss_1d(mean, sigma, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    return 1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-(spatial_domain - mean)**2 / (2 * sigma**2))      

def generate_gauss_2d(mean_x, mean_y, sigma_x, sigma_y, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    tx, ty = transverse_domain_generator(steps=steps, sizes=sizes)
    return 1. / (sigma_x * sigma_y * 2 * np.pi) * np.exp(-(tx - mean_x)**2 / (2 * sigma_x**2) - (ty - mean_y)**2 / (2 * sigma_y**2))

def generate_airy_1d(scale, offset, decay, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    if decay == 0:
        return ss.airy((spatial_domain - offset) * scale)[0]
    return ss.airy((spatial_domain - offset) * scale)[0] * np.exp((spatial_domain - offset) / decay)

def generate_airy_2d(scale, offset, decay, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    
    # Clean structural internal calls now that the class overhead is gone!
    f_x = generate_airy_1d(scale, offset, decay, steps=[steps[0]], sizes=[sizes[0]])
    f = np.ones((sizes[0], sizes[1]))
    f = np.transpose(f_x * f)
    
    f_y = generate_airy_1d(scale, offset, decay, steps=[steps[1]], sizes=[sizes[1]])
    return np.transpose(f_y * f)

def generate_top_hat_1d(width, offset, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    if width < 0:
        raise ValueError("Width must be positive.")
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    return ((spatial_domain - offset) < width/2.) * ((spatial_domain - offset) > -width/2.)

def generate_top_hat_2d(width_x, width_y, offset_x, offset_y, domain=None, steps=None, sizes=None, mode='rect'):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    if (width_x < 0) or (width_y < 0):
        raise ValueError("Widths must be positive.")
    
    if mode == 'rect':
        f_x = generate_top_hat_1d(width_x, offset_x, steps=[steps[0]], sizes=[sizes[0]])
        f_y = generate_top_hat_1d(width_y, offset_y, steps=[steps[1]], sizes=[sizes[1]])
        return np.squeeze(np.asarray(np.matmul(np.atleast_2d(f_x).T, np.atleast_2d(f_y))))
    
    elif mode == 'round':
        spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
        return ((spatial_domain[0] - offset_x)**2 / (width_x/2)**2 + (spatial_domain[1] - offset_y)**2 / (width_y/2)**2) < 1

def generate_smooth_top_hat_1d(width, offset, decay, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    if width < 0:
        raise ValueError("Width must be positive.")
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    return 1 / (1 + np.exp((np.abs(spatial_domain - offset) - width/2.) / decay))

def generate_smooth_top_hat_2d(width_x, width_y, offset_x, offset_y, decay, domain=None, steps=None, sizes=None, mode='rect'):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    if (width_x < 0) or (width_y < 0):
        raise ValueError("Widths must be positive.")
    
    if mode == 'rect':
        f_x = generate_smooth_top_hat_1d(width_x, offset_x, decay, steps=[steps[0]], sizes=[sizes[0]])
        f_y = generate_smooth_top_hat_1d(width_y, offset_y, decay, steps=[steps[1]], sizes=[sizes[1]])
        return np.squeeze(np.asarray(np.matmul(np.atleast_2d(f_x).T, np.atleast_2d(f_y))))
    
    elif mode == 'round':
        spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
        r = np.sqrt((spatial_domain[0] - offset_x)**2 / ((width_x/2)**2) + (spatial_domain[1] - offset_y)**2 / ((width_y/2)**2))
        return 1 / (1 + np.exp((r - 1) / decay))

def point_source_at_a_distance_1d(distance, wavelength, offset_x, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    k = 2 * np.pi / wavelength
    r = np.sqrt((spatial_domain - offset_x)**2 + distance**2)
    return np.exp(1j * k * r) / r 
 
def point_source_at_a_distance_2d(distance, wavelength, offset_x, offset_y, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    k = 2 * np.pi / wavelength
    r = np.sqrt((spatial_domain[0] - offset_x)**2 + (spatial_domain[1] - offset_y)**2 + distance**2)
    return np.exp(1j * k * r) / r 

def n_point_sources_1d(distances, wavelength, offsets_x, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    k = 2 * np.pi / wavelength
    f = np.zeros_like(spatial_domain, dtype=complex)
    for idx, dist in enumerate(distances):
        r = np.sqrt((spatial_domain - offsets_x[idx])**2 + dist**2)
        f += np.exp(1j * k * r) / r
    return f 

def n_point_sources_2d(distances, wavelength, offsets_x, offsets_y, domain=None, steps=None, sizes=None):
    steps, sizes = _parse_domain_inputs(domain, steps, sizes)
    spatial_domain = transverse_domain_generator(steps=steps, sizes=sizes)
    k = 2 * np.pi / wavelength
    f = np.zeros_like(spatial_domain[0], dtype=complex)
    for idx, dist in enumerate(distances):
        r = np.sqrt((spatial_domain[0] - offsets_x[idx])**2 + (spatial_domain[1] - offsets_y[idx])**2 + dist**2)
        f += np.exp(1j * k * r) / r
    return f