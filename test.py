import pyparax as px
import pyparax.blocks as blox
import pyparax.function_generators.initial_conditions as ini
import pyparax.function_generators.amplitude_masks as am
import matplotlib.pyplot as plt

wavelength = 0.0005
steps = [2e-3, 2e-3]
sizes = [1000, 1000]

# steps = [1e-3]
# sizes = [5000]

domain = blox.transverse_domains.TransverseDomain(steps, sizes)

f0 = ini.generate_gauss_2d(0, 0, 0.02, 0.02, domain = domain)+0j# - ini.standard_initial_conditions.generate_gauss_2d(0.05, 0.05, 0.2, 0.2, steps, sizes)
#f0 = ini.standard_initial_conditions.point_source_at_a_distance_1d(5, wavelength, 0, steps, sizes)
# f0 = ini.standard_initial_conditions.generate_gauss_1d(0, 0.5, steps, sizes)+0j

# system = [blox.media.FreeSpace(length = 10), blox.masks.AmplitudeMask(am.amplitude_mask_generators.amplitude_mask_circular(domain, 1, smooth = 2), dim = 2), blox.lenses.LensParabolic(50), blox.media.FreeSpace(length = 50)]
# system = [blox.media.FreeSpace(length = 10), blox.lenses.LensParabolic(50), blox.media.FreeSpace(length = 10), blox.media.FreeSpace(length = 40), blox.media.FreeSpace(length = 10), blox.media.FreeSpace(length = 100)]
system = [blox.media.FreeSpace(length = 100), blox.media.FreeSpace(length = 100)]

# solver = px.solvers.linear.fma()
# solver = px.solvers.linear.uppe()
solver = px.solvers.linear.uppe()

seq = px.propagators.sequencer.sequence(system = system, solver = solver)
seq._equi_slicer(10)
# f = seq.sweep(f0, domain, wavelength, 0)
# seq.jump(f0, domain, wavelength, 0, 90)
# seq.through(f0, domain, wavelength, 0)
seq.sweep(f0, domain, wavelength, 100)
z_positions = seq.steps_positions
seq.plot_beam_3d(z_positions, domain)
