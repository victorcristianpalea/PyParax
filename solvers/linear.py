import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.signal as ssg
import scipy.interpolate as sin
import time

"""
Observații:
    
 - Verifica sursa asta poate e de implementat solverul.
J. W. Goodman, Introduction to Fourier Optics (Roberts, 2005).
"""

"""
This collection of classes are meant for the numerical computation of solutions
that are unidirectional (propagation in one direction labeled z). Each class
uses a different solver, namely:
    - parax_1: uses Wave Equation with the paraxial approximation as the propagation model. Does not contain oscillations along the propagation axis.
    - parax_2: uses Forward Maxwell Equation (FME), similar to parax_1 but contains the oscillations along the propagation axis component.
    - parax_3: uses Wave Equation assuming only waves with pozitive k_z components exist.
    
    NOT IMPLEMENTED YET:
    - parax_4: uses Wave Equation with both positive and negative k_z components. Requires 2 initial conditions. 
"""

"""
Notes:
    - use only 'fft' method to compute solution.
    - Crank-Nicholson is to be avoided.
"""

class parax:
    def __init__(self):    
        self.method = 'fft'
        self.n0 = 1
        self.fft_input = False
        self.fft_output = False
        self.print_progress = False
        
    def parax_kernel(self, freqs_sq, k, z):
        # Generates the phase multiplier for a specific z array
        return np.exp(-1j / (2 * k) * freqs_sq * z)
    
    def run(self, f0, domain, wavelength, z_positions):
        """
        Computes the solution for the partial differential equation (PDE) for the Wave Equation using the paraxial approximation with the Fourier Transform.
        Inputs:
            f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
            domain = PyParax TransverseDomain object - Object that contains information regarding the number of points and steps on the domain. Chech PyParax class for more info.
            wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
            z_positions = list of floats - The positions at which the solution is computed along the propagation axis. Starting position is assumed to be at z=0.
        Outputs:
            CONDITION: 
                if domain.dim == 1
                    f = 2-dimensional array; complex - The solution of the PDE for every iteration. The shape is number of steps on transverse axis * len(z_positions)
                if domain.dim == 2
                    f = 3-dimensional array; complex - The solution of the PDE for every iteration. The shape is number of steps on first transverse axis * steps on second transverse axis * len(z_positions)
        """
        
        if domain.dim == 1:
            dx = domain.steps[0]
            size = domain.sizes[0]
        else:
            dx, dy = domain.steps
            size_x, size_y = domain.sizes

        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")
        
        method = self.method
        n0 = self.n0
        fft_input = self.fft_input
        fft_output = self.fft_output
        print_progress = self.print_progress
        
        method_type = ["fft", "convo"]
        if method not in method_type:
            raise ValueError("method variable can be only: ", method_type)
                
        #Compute the wavenumber
        k = 2*np.pi/wavelength*n0
        
        if method == "fft":
            #1-dimensional transverse case
            if domain.dim == 1:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size, dx))
                
                #Prepare the frequencies term
                freqs = freqs_x**2*4*np.pi**2
                
                #Compute the solution
                f = np.empty((len(z_positions), size))+0j
                for idx, i in enumerate(z_positions):
                    #Check if print_progress = True and print the iteration variable if so 
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    f[idx, :] = fft_f0 * self.parax_kernel(freqs, k, i)
                #Return from frequency space by inverse FFT.
                    if fft_output == False:
                        f[idx,:] = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(f[idx,:])))
                
                #Return solution
                if len(z_positions) == 1:
                    return f[0,:]
                else:
                    return f
            
            #2-dimensional transverse case
            elif domain.dim == 2:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid for both axis
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size_x, dx))
                freqs_y = np.fft.fftshift(np.fft.fftfreq(size_y, dy))
                x_freqs, y_freqs = np.meshgrid(freqs_x, freqs_y)
                
                #Prepare the frequencies term
                freqs = (x_freqs**2 + y_freqs**2)*4*np.pi**2
                
                #Compute the solution
                f = np.empty((len(z_positions), size_x, size_y))+0j
                for idx, i in enumerate(z_positions):
                    #Check if print_progress = True and print the iteration variable if so 
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    f[idx, :, :] = fft_f0 * self.parax_kernel(freqs, k, i)
                    #Return from frequency space by inverse FFT.
                    if fft_output == False:
                        f[idx, :, :] = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(f[idx, :, :])))
                
                #Return solution
                if len(z_positions) == 1:
                    return f[0,:]
                else:
                    return f
                
        elif method == "convo":
            if domain.dim == 1:
                
                #Check if input is in FFT or real space
                if fft_input == False:
                    pass
                else:
                    f0 = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(f0)))
                
                f = np.empty([len(z_positions), size])+0j
                for idx, val in enumerate(z_positions):
                    if val == 0.0:
                        f[idx, :] = f0 + 0j
                    else:
                        const = k/(2*1j*np.pi*val)
                        dom = domain.generate_domain()
                        f[idx,:] = ssg.convolve(f0, np.exp(1j*k/(2*val)*(dom**2))*dx, mode = "same") * const**0.5
                        interpolator = sin.interp1d(dom-domain.steps[0]/2., f[idx,:], kind = "cubic", bounds_error=False, fill_value=0)
                        f[idx,:] = interpolator(domain.domain)
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    if fft_output == True:
                        f[idx,:] = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f[idx,:])))
                if len(z_positions) == 1:
                    return f[0,:]
                else:
                    return f
            if domain.dim == 2:
                
                #Check if input is in FFT or real space
                if self.fft_input == False:
                    pass
                else:
                    f0 = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(f0)))
                
                f = np.empty([len(z_positions), size_x, size_y])+0j
                for idx, val in enumerate(z_positions):
                    if val == 0.0:
                        f[idx, :, :] = f0 + 0j
                    else:
                        const = k/(2*1j*np.pi*val)
                        dom = domain.generate_domain()
                        f[idx,:] = ssg.convolve(f0, np.exp(1j*k/(2*val)*(dom[0]**2+dom[1]**2))*dx*dy, mode = "same") * const
                        interpolator = sin.interp2d(dom[0]-domain.steps[0]/2., dom[1]-domain.steps[1]/2., f[idx,:], kind = "cubic", bounds_error=False, fill_value=0)
                        """
                        VERIFICA DACA AI FACUT CORECTIA DE SHIFT BINE LA INTERPOLATOR!!!
                        """
                        f[idx,:,:] = interpolator(domain.domain)
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    if fft_output == True:
                        f[idx,:,:] = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f[idx,:,:])))
                if len(z_positions) == 1:
                    return f[0,:,:]
                else:
                    return f
                
    def run_point_wise(self, f0, domain, wavelength, points):
        """
        Computes the solution for the partial differential equation (PDE) for the Wave Equation assuming only waves with pozitive k_z components exist, using the Fourier Transform.
        Inputs:
            f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
            domain = PyParax TransverseDomain object - Object that contains information regarding the number of points and steps on the domain. Chech PyParax class for more info.
            wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
            points = (N,3) or (N, 2) float array - The positions at which the solution is computed. Distance along the z axis assumes that f0 is at z=0.
        Outputs:
            (N, 1) float array - The values of the solution in the same order as the points positions are given by points variable.
        """
        
        if domain.dim == 1:
            dx = domain.steps[0]
            size = domain.sizes[0]
        else:
            dx, dy = domain.steps
            size_x, size_y = domain.sizes
    
        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")
        
        method = self.method
        n0 = self.n0
        fft_input = self.fft_input
        
        method_type = ["fft", "convo", "hf"]
        if method not in method_type:
            raise ValueError("method variable can be only: ", method_type)
                
        #Compute the wavenumber
        k = 2*np.pi/wavelength*n0
        
        if method == "fft":
            #1-dimensional transverse case
            if domain.dim == 1:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size, dx))
                
                return _evaluate_model_at_nodes_1d(fft_f0, freqs_x, self.parax_kernel, (k,), points)
            
            #2-dimensional transverse case
            elif domain.dim == 2:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid for both axis
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size_x, dx))
                freqs_y = np.fft.fftshift(np.fft.fftfreq(size_y, dy))
                
                return _evaluate_model_at_nodes_2d(fft_f0, freqs_x, freqs_y, self.parax_kernel, (k,), points)
                
        elif method == "convo":
            print("Not implemented")
            return 0

# def diffraction_solver(f0,
#                 domain,
#                 wavelength,
#                 z_positions,
#                 method = "fft",
#                 n0 = 1,
#                 print_progress = False,
#                 fft_input = False,
#                 fft_output = False):
#     """
#     Computes the solution for the partial differential equation (PDE) for the wave equation in the paraxial approximation using the Fourier Transform.
#     Inputs:
#         f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
#         wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
#         steps = [dx] or [dx, dy]; [float] or [float,float] - The step for the spatial domain. First value is for the X axis, the second for the Y axis.
#         dz = float; positive - The step on the propagation axis.
#         iterations = int; natural - The number of iterations the solver has to compute.
#         forward = boolean - If False, the propagation direction is reversed.
#         print_progress = boolean - If True, the iteration at which the solver computing is printed.
#         output_full = boolean - If True, the function returns the solution for each iteration. If False, only the last iteration is returned.
#         fft_input = boolean - If True, f0 is considered to be the FFT of the initial condition, so that no extra FFT is applied on it.
#         fft_output = boolean - If True, the output is returned in Fourier space.
#     Outputs:
#         CONDITION: 
#             if size(steps) = 1
#                 if output_full = True
#                     f = 2-dimensional array; complex - The solution of the PDE for every iteration. The shape is steps on X axis * iterations
#                 if output_full = False
#                     f = 1-dimensional array; complex - The solution of the PDE for the last iteration. 
#             if size(steps) = 2
#                 if output_full = True
#                     f = 3-dimensional array; complex - The solution of the PDE for every iteration. The shape is steps on X axis * steps on Y axis * iterations
#                 if output_full = False
#                     f = 2-dimensional array; complex - The solution of the PDE for the last iteration. 
#     """
    
#     if domain.dim == 1:
#         dx = domain.steps[0]
#         size = domain.sizes[0]
#     else:
#         dx, dy = domain.steps
#         size_x, size_y = domain.sizes

#     for i, j in zip(domain.sizes, np.shape(f0)):
#         if i != j:
#             print(i)
#             print(j)
#             raise ValueError("Transverse domain and input function dimension mismatch.")
    
#     method_type = ["fft", "convo", "hf"]
#     if method not in method_type:
#         raise ValueError("method variable can be only: ", method_type)
            
#     #Compute the wavenumber
#     k = 2*np.pi/wavelength*n0
    
#     if method == "fft":
#         #1-dimensional transverse case
#         if domain.dim == 1:
            
#             #Compute the Fast Fourier Transform (FFT) of the initial condition
#             if fft_input == True:
#                 fft_f0 = np.copy(f0)
#             else:
#                 fft_f0 = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f0)))
#             #Compute the frequencies associated with the transvers spatial grid
#             freqs_x = np.fft.fftshift(np.fft.fftfreq(size, dx))
            
#             #Prepare the frequencies term
#             freqs = freqs_x**2*4*np.pi**2
            
#             #Compute the solution
#             f = np.ones((np.size(z_positions), size))+0j
#             for idx, i in enumerate(z_positions):
#                 #Check if print_progress = True and print the iteration variable if so 
#                 if print_progress == True:
#                     print("Step " + str(idx) + "/" + str(np.size(z_positions)))
#                 f[idx,:] = fft_f0 * np.exp(-1j/2/k*freqs*i)
#             #Return from frequency space by inverse FFT.
#                 if fft_output == False:
#                     f[idx,:] = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(f[idx,:])))
            
#             #Return solution
#             if len(z_positions) == 1:
#                 return f[0,:]
#             else:
#                 return f
        
#         #2-dimensional transverse case
#         elif domain.dim == 2:
            
#             #Compute the Fast Fourier Transform (FFT) of the initial condition
#             if fft_input == True:
#                 fft_f0 = np.copy(f0)
#             else:
#                 fft_f0 = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f0)))
#             #Compute the frequencies associated with the transvers spatial grid for both axis
#             freqs_x = np.fft.fftshift(np.fft.fftfreq(size_x, dx))
#             freqs_y = np.fft.fftshift(np.fft.fftfreq(size_y, dy))
#             x_freqs, y_freqs = np.meshgrid(freqs_x, freqs_y)
            
#             #Prepare the frequencies term
#             freqs = (x_freqs**2 + y_freqs**2)*4*np.pi**2
            
#             #Compute the solution
#             f = np.ones((np.size(z_positions), size_x, size_y))+0j
#             for idx, i in enumerate(z_positions):
#                 #Check if print_progress = True and print the iteration variable if so 
#                 if print_progress == True:
#                     print("Step " + str(idx) + "/" + str(np.size(z_positions)))
#                 f[idx, :, :] = fft_f0 * np.exp(-1j/2/k*freqs*i)
#                 #Return from frequency space by inverse FFT.
#                 if fft_output == False:
#                     f[idx, :, :] = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(f[idx, :, :])))
            
#             #Return solution
#             if len(z_positions) == 1:
#                 return f[0,:]
#             else:
#                 return f
#     elif method == "convo":
#         if domain.dim == 1:
            
#             #Check if input is in FFT or real space
#             if fft_input == False:
#                 pass
#             else:
#                 f0 = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(f0)))
            
#             f = np.zeros([len(z_positions), size])+0j
#             for idx, val in enumerate(z_positions):
#                 if val == 0.0:
#                     f[idx, :] = f0 + 0j
#                 else:
#                     const = k/(2*1j*np.pi*val)
#                     dom = domain.generate_domain()
#                     f[idx,:] = ssg.convolve(f0, np.exp(1j*k/(2*val)*(dom**2))*dx, mode = "same") * const**0.5
#                     interpolator = sin.interp1d(dom-domain.steps[0]/2., f[idx,:], kind = "cubic", bounds_error=False, fill_value=0)
#                     f[idx,:] = interpolator(domain.domain)
#                 if print_progress == True:
#                     print("Step " + str(idx) + "/" + str(np.size(z_positions)))
#                 if fft_output == True:
#                     f[idx,:] = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f[idx,:])))
#             if len(z_positions) == 1:
#                 return f[0,:]
#             else:
#                 return f
#         if domain.dim == 2:
            
#             #Check if input is in FFT or real space
#             if fft_input == False:
#                 pass
#             else:
#                 f0 = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(f0)))
            
#             f = np.zeros([len(z_positions), size_x, size_y])+0j
#             for idx, val in enumerate(z_positions):
#                 if val == 0.0:
#                     f[idx, :] = f0 + 0j
#                 else:
#                     const = k/(2*1j*np.pi*val)
#                     dom = domain.generate_domain()
#                     f[idx,:] = ssg.convolve(f0, np.exp(1j*k/(2*val)*(dom[0]**2+dom[1]**2))*dx*dy, mode = "same") * const
#                     interpolator = sin.interp2d(dom[0]-domain.steps[0]/2., dom[1]-domain.steps[1]/2., f[idx,:], kind = "cubic", bounds_error=False, fill_value=0)
#                     """
#                     VERIFICA DACA AI FACUT CORECTIA DE SHIFT BINE LA INTERPOLATOR!!!
#                     """
#                     f[idx,:] = interpolator(domain.domain)
#                 if print_progress == True:
#                     print("Step " + str(idx) + "/" + str(np.size(z_positions)))
#                 if fft_output == True:
#                     f[idx,:,:] = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f[idx,:])))
#             if len(z_positions) == 1:
#                 return f[0,:,:]
#             else:
#                 return f
            
# #    elif method == "hf":
# #        """
# #        Modifici aici cand te apuci de solverul pt huygens.
# #        
# #        Ideea centrala e ca ai surse punctiforme cu amplitudinea data de 
# #        conditia initiala.
# #        
# #        Poate nu ar strica sa incerci sa implementezi si celelalte moduri de
# #        propagare, gen Rayleigh-Sommerfeld, Fresnel, POATE HELMHOLTZ-KIRKCHOFF
# #        INTEGRAL THEOREM (HKIT).
# #        
# #        Am incercat Fresnel. Probleme de scalare. Trebuie sa trec prin 
# #        Fourier optics a lui Goodman.
# #        
# #        Parcurs Goodman si Born & Wolf. O problema pare sa fie ca nu ai 
# #        definita difractie pentru 1D transversal. Asta se vede si din faptul ca
# #        dimensional formula nu e buna. const are unitate m^-2 desi pt 1D ar fi
# #        trebuit sa fie m^-1.
# #        
# #        ********************
# #        Check daca exista ceva in ecuatii care sa impiedice implementarea unei
# #        proceduri de propagare inversa.
# #        
# #        Check care e ideea cu conservarea amplitudinii. Daca ai surse doar pe 
# #        frontiera, atunci ar trebui ca doar jumatate sa fie data intr-o 
# #        directie a axei, restul mergand inapoi. Deci posibil ca formula sa
# #        necesite modificari.
# #        ********************
# #        
# #        """
# #        if domain.dim == 1:
# #            
# #            #Check if input is in FFT or real space
# #            if fft_input == False:
# #                pass
# #            else:
# #                f0 = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(f0)))
# #            
# #            f = np.zeros([len(z_positions), size])+0j
# #            for idx, val in enumerate(z_positions):
# #                if val == 0.0:
# #                    f[idx, :] = f0 + 0j
# #                else:
# #                    const = val/(1j*wavelength)
# #                    dom = domain.generate_domain()
# #                    g = np.exp(1j*k*np.sqrt(val**2+dom**2))/(val**2+dom**2)
# #                    f[idx,:] = ssg.convolve(f0, g*dx, mode = "same", method = 'direct')*const
# #                    interpolator = sin.interp1d(dom-domain.steps[0]/2., f[idx,:], kind = "cubic", bounds_error=False, fill_value=0)
# #                    f[idx,:] = interpolator(domain.domain)
# #                if print_progress == True:
# #                    print("Step " + str(idx) + "/" + str(np.size(z_positions)))
# #                if fft_output == True:
# #                    f[idx,:] = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f[idx,:])))
# #            if len(z_positions) == 1:
# #                return f[0,:]
# #            else:
# #                return f
# #        if domain.dim == 2:
# #            
# #            #Check if input is in FFT or real space
# #            if fft_input == False:
# #                pass
# #            else:
# #                f0 = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(f0)))
# #            
# #            f = np.zeros([len(z_positions), size_x, size_y])+0j
# #            for idx, val in enumerate(z_positions):
# #                if val == 0.0:
# #                    f[idx, :] = f0 + 0j
# #                else:
# #                    const = k/(2*1j*np.pi*val)
# #                    dom = domain.generate_domain()
# #                    g = np.exp(1j*k*(np.sqrt(val**2 + dom[0]**2 + dom[1]**2)))/(np.sqrt(val**2 + dom[0]**2 + dom[1]**2))
# #                    f[idx,:] = ssg.convolve(f0, g*dx*dy, mode = "same")
# #                    interpolator = sin.interp2d(dom[0]-domain.steps[0]/2., dom[1]-domain.steps[1]/2., f[idx,:], kind = "cubic", bounds_error=False, fill_value=0)
# #                    """
# #                    VERIFICA DACA AI FACUT CORECTIA DE SHIFT BINE LA INTERPOLATOR!!!
# #                    """
# #                    f[idx,:] = interpolator(domain.domain)
# #                if print_progress == True:
# #                    print("Step " + str(idx) + "/" + str(np.size(z_positions)))
# #                if fft_output == True:
# #                    f[idx,:,:] = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f[idx,:])))
# #            if len(z_positions) == 1:
# #                return f[0,:,:]
# #            else:
# #                return f
                
class fma:
    def __init__(self):    
        self.method = 'fft'
        self.n0 = 1
        self.fft_input = False
        self.fft_output = False
        self.print_progress = False
        
    def fma_kernel(self, freqs_sq, k, z):
        # FMA adds the rapid longitudinal carrier phase tracking
        return np.exp(-1j / (2 * k) * freqs_sq * z + 1j * k * z)
    
    def run(self, f0, domain, wavelength, z_positions):
    
        """
        Computes the solution for the partial differential equation (PDE) for the Forward Maxwell Approximation (FMA) using the Fourier Transform.
        Inputs:
            f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
            domain = PyParax TransverseDomain object - Object that contains information regarding the number of points and steps on the domain. Chech PyParax class for more info.
            wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
            z_positions = list of floats - The positions at which the solution is computed along the propagation axis. Starting position is assumed to be at z=0.
        Outputs:
            CONDITION: 
                if domain.dim == 1
                    f = 2-dimensional array; complex - The solution of the PDE for every iteration. The shape is number of steps on transverse axis * len(z_positions)
                if domain.dim == 2
                    f = 3-dimensional array; complex - The solution of the PDE for every iteration. The shape is number of steps on first transverse axis * steps on second transverse axis * len(z_positions)
        """
        
        if domain.dim == 1:
            dx = domain.steps[0]
            size = domain.sizes[0]
        else:
            dx, dy = domain.steps
            size_x, size_y = domain.sizes
    
        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")
        
        method = self.method
        n0 = self.n0
        fft_input = self.fft_input
        fft_output = self.fft_output
        print_progress = self.print_progress
        
        method_type = ["fft", "convo", "hf"]
        if method not in method_type:
            raise ValueError("method variable can be only: ", method_type)
                
        #Compute the wavenumber
        k = 2*np.pi/wavelength*n0
        
        if method == "fft":
            #1-dimensional transverse case
            if domain.dim == 1:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size, dx))
                
                #Prepare the frequencies term
                freqs = freqs_x**2*4*np.pi**2
                
                #Compute the solution
                f = np.empty((len(z_positions), size))+0j
                for idx, i in enumerate(z_positions):
                    #Check if print_progress = True and print the iteration variable if so 
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    f[idx, :] = fft_f0 * self.fma_kernel(freqs, k, i)
                #Return from frequency space by inverse FFT.
                    if fft_output == False:
                        f[idx,:] = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(f[idx,:])))
                
                #Return solution
                if len(z_positions) == 1:
                    return f[0,:]
                else:
                    return f
            
            #2-dimensional transverse case
            elif domain.dim == 2:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid for both axis
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size_x, dx))
                freqs_y = np.fft.fftshift(np.fft.fftfreq(size_y, dy))
                x_freqs, y_freqs = np.meshgrid(freqs_x, freqs_y)
                
                #Prepare the frequencies term
                freqs = (x_freqs**2 + y_freqs**2)*4*np.pi**2
                
                #Compute the solution
                f = np.empty((len(z_positions), size_x, size_y))+0j
                for idx, i in enumerate(z_positions):
                    #Check if print_progress = True and print the iteration variable if so 
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    f[idx, :, :] = fft_f0 * self.fma_kernel(freqs, k, i)
                    #Return from frequency space by inverse FFT.
                    if fft_output == False:
                        f[idx, :, :] = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(f[idx, :, :])))
                
                #Return solution
                if len(z_positions) == 1:
                    return f[0,:]
                else:
                    return f
        elif method == "convo":
            print("Not implemented")
            return 0
        
    def run_point_wise(self, f0, domain, wavelength, points):
        """
        Computes the solution for the partial differential equation (PDE) for the Wave Equation assuming only waves with pozitive k_z components exist, using the Fourier Transform.
        Inputs:
            f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
            domain = PyParax TransverseDomain object - Object that contains information regarding the number of points and steps on the domain. Chech PyParax class for more info.
            wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
            points = (N,3) or (N, 2) float array - The positions at which the solution is computed. Distance along the z axis assumes that f0 is at z=0.
        Outputs:
            (N, 1) float array - The values of the solution in the same order as the points positions are given by points variable.
        """
        
        if domain.dim == 1:
            dx = domain.steps[0]
            size = domain.sizes[0]
        else:
            dx, dy = domain.steps
            size_x, size_y = domain.sizes
    
        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")
        
        method = self.method
        n0 = self.n0
        fft_input = self.fft_input
        
        method_type = ["fft", "convo", "hf"]
        if method not in method_type:
            raise ValueError("method variable can be only: ", method_type)
                
        #Compute the wavenumber
        k = 2*np.pi/wavelength*n0
        
        if method == "fft":
            #1-dimensional transverse case
            if domain.dim == 1:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size, dx))
                
                return _evaluate_model_at_nodes_1d(fft_f0, freqs_x, self.fma_kernel, (k,), points)
            
            #2-dimensional transverse case
            elif domain.dim == 2:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid for both axis
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size_x, dx))
                freqs_y = np.fft.fftshift(np.fft.fftfreq(size_y, dy))
                
                return _evaluate_model_at_nodes_2d(fft_f0, freqs_x, freqs_y, self.fma_kernel, (k,), points)
                
        elif method == "convo":
            print("Not implemented")
            return 0
        
class uppe:
    def __init__(self):    
        self.method = 'fft'
        self.n0 = 1
        self.fft_input = False
        self.fft_output = False
        self.print_progress = False
    
    def uppe_kernel(self, freqs_sq, k, z):
        # UPPE calculates the exact non-local Helmholtz square root
        return np.exp(1j * np.sqrt(k**2 - freqs_sq + 0j) * z)
        
    def run(self, f0, domain, wavelength, z_positions):
    
        """
        Computes the solution for the partial differential equation (PDE) for the Wave Equation assuming only waves with pozitive k_z components exist, using the Fourier Transform.
        Inputs:
            f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
            domain = PyParax TransverseDomain object - Object that contains information regarding the number of points and steps on the domain. Chech PyParax class for more info.
            wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
            z_positions = list of floats - The positions at which the solution is computed along the propagation axis. Starting position is assumed to be at z=0.
        Outputs:
            CONDITION: 
                if domain.dim == 1
                    f = 2-dimensional array; complex - The solution of the PDE for every iteration. The shape is number of steps on transverse axis * len(z_positions)
                if domain.dim == 2
                    f = 3-dimensional array; complex - The solution of the PDE for every iteration. The shape is number of steps on first transverse axis * steps on second transverse axis * len(z_positions)
        """
        
        if domain.dim == 1:
            dx = domain.steps[0]
            size = domain.sizes[0]
        else:
            dx, dy = domain.steps
            size_x, size_y = domain.sizes
    
        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")
        
        method = self.method
        n0 = self.n0
        fft_input = self.fft_input
        fft_output = self.fft_output
        print_progress = self.print_progress
        
        method_type = ["fft", "convo", "hf"]
        if method not in method_type:
            raise ValueError("method variable can be only: ", method_type)
                
        #Compute the wavenumber
        k = 2*np.pi/wavelength*n0
        
        if method == "fft":
            #1-dimensional transverse case
            if domain.dim == 1:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size, dx))
                
                #Prepare the frequencies term
                freqs = freqs_x**2*4*np.pi**2
                kz = np.sqrt(k**2 - freqs + 0j)
                
                #Compute the solution
                f = np.empty((len(z_positions), size))+0j
                for idx, i in enumerate(z_positions):
                    #Check if print_progress = True and print the iteration variable if so 
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    f[idx, :] = fft_f0 * self.uppe_kernel(freqs, k, i)
                #Return from frequency space by inverse FFT.
                    if fft_output == False:
                        f[idx,:] = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(f[idx,:])))
                
                #Return solution
                if len(z_positions) == 1:
                    return f[0,:]
                else:
                    return f
            
            #2-dimensional transverse case
            elif domain.dim == 2:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid for both axis
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size_x, dx))
                freqs_y = np.fft.fftshift(np.fft.fftfreq(size_y, dy))
                x_freqs, y_freqs = np.meshgrid(freqs_x, freqs_y)
                
                #Prepare the frequencies term
                freqs = (x_freqs**2 + y_freqs**2)*4*np.pi**2
                
                #Compute the solution
                f = np.empty((len(z_positions), size_x, size_y))+0j
                for idx, i in enumerate(z_positions):
                    #Check if print_progress = True and print the iteration variable if so 
                    if print_progress == True:
                        print("Step " + str(idx) + "/" + str(np.size(z_positions)))
                    f[idx, :, :] = fft_f0 * self.uppe_kernel(freqs, k, i)
                    #Return from frequency space by inverse FFT.
                    if fft_output == False:
                        f[idx, :, :] = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(f[idx, :, :])))
                
                #Return solution
                if len(z_positions) == 1:
                    return f[0,:]
                else:
                    return f
        elif method == "convo":
            print("Not implemented")
            return 0
        
    def run_point_wise(self, f0, domain, wavelength, points):
        """
        Computes the solution for the partial differential equation (PDE) for the Wave Equation assuming only waves with pozitive k_z components exist, using the Fourier Transform.
        Inputs:
            f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
            domain = PyParax TransverseDomain object - Object that contains information regarding the number of points and steps on the domain. Chech PyParax class for more info.
            wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
            points = (N,3) or (N, 2) float array - The positions at which the solution is computed. Distance along the z axis assumes that f0 is at z=0.
        Outputs:
            (N, 1) float array - The values of the solution in the same order as the points positions are given by points variable.
        """
        
        if domain.dim == 1:
            dx = domain.steps[0]
            size = domain.sizes[0]
        else:
            dx, dy = domain.steps
            size_x, size_y = domain.sizes
    
        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")
        
        method = self.method
        n0 = self.n0
        fft_input = self.fft_input
        
        method_type = ["fft", "convo", "hf"]
        if method not in method_type:
            raise ValueError("method variable can be only: ", method_type)
                
        #Compute the wavenumber
        k = 2*np.pi/wavelength*n0
        
        if method == "fft":
            #1-dimensional transverse case
            if domain.dim == 1:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size, dx))
                
                return _evaluate_model_at_nodes_1d(fft_f0, freqs_x, self.uppe_kernel, (k,), points)
            
            #2-dimensional transverse case
            elif domain.dim == 2:
                
                #Compute the Fast Fourier Transform (FFT) of the initial condition
                if fft_input == True:
                    fft_f0 = np.copy(f0)
                else:
                    fft_f0 = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f0)))
                #Compute the frequencies associated with the transvers spatial grid for both axis
                freqs_x = np.fft.fftshift(np.fft.fftfreq(size_x, dx))
                freqs_y = np.fft.fftshift(np.fft.fftfreq(size_y, dy))
                
                return _evaluate_model_at_nodes_2d(fft_f0, freqs_x, freqs_y, self.uppe_kernel, (k,), points)
                
        elif method == "convo":
            print("Not implemented")
            return 0
            
class crank_nicolson_solver:
    def __init__(self):
        raise ValueError("Nu este implementat corect.")
        self.dz_max = None
        self.n0 = 1
        self.print_progress = False
        
    def run(self, f0, domain, wavelength, z_positions):
    
        # TREBUIE ADAPTAT LA FORMATUL DIN MEDIA, SAU INVERS.
        
        """
        Computes the solution for the partial differential equation (PDE) for the wave equation in the paraxial approximation using the Crank-Nicolson scheme.
        Inputs:
            f0 = 1-dimensional or 2-dimensional array; complex - The initial condition of the PDE.
            wavelength = float; real - The wavelength of the electromagnetic wave in vacuum.
            steps = [dz, dx] or [dz, dx, dy]; [float, float] or [float,float,float] - The step for the spatial domain. First value is for propagation axis, the rest is for the transverse.
            dz = float; positive - The step on the propagation axis.
            iterations = int; natural - The number of iterations the solver has to compute.
            forward = boolean - If False, the propagation direction is reversed.
            print_progress = boolean - If True, the iteration at which the solver computing is printed.
            output_full = boolean - If True, the function returns the solution for each iteration. If False, only the last iteration is returned.
            fft_input = boolean - If True, f0 is considered to be the FFT of the initial condition, so that no extra FFT is applied on it.
            fft_output = boolean - If True, the output is returned in Fourier space.
        Outputs:
            CONDITION: 
                if size(steps) = 1
                    if output_full = True
                        f = 2-dimensional array; complex - The solution of the PDE for every iteration. The shape is steps on X axis * size(f0)
                    if output_full = False
                        f = 1-dimensional array; complex - The solution of the PDE for the last iteration. 
                if size(steps) = 22
                    if output_full = True
                        f = 3-dimensional array; complex - The solution of the PDE for every iteration. The shape is steps on X axis * steps on Y axis * size(f0)
                    if output_full = False
                        f = 2-dimensional array; complex - The solution of the PDE for the last iteration. 
        """
        
        if domain.dim == 1:
            dx = domain.steps[0]
            size = domain.sizes[0]
        else:
            dx, dy = domain.steps
            size_x, size_y = domain.sizes
    
        for i, j in zip(domain.sizes, np.shape(f0)):
            if i != j:
                print(i)
                print(j)
                raise ValueError("Transverse domain and input function dimension mismatch.")
        
        n0 = self.n0
        dz_max = self.dz_max
        print_progress = self.print_progress
        
        #Compute the wavenumber
        k = 2*np.pi/wavelength*n0
        
        if dz_max is None:
            dz_max = 0.1*(4*k*np.min(domain.steps)**2)
        
        print(dz_max)
        
        z_positions = np.sort(z_positions)
        
        if domain.dim == 1:
            z = 0
            idx = 0
            diags = [np.ones(size-1), -2*np.ones(size), np.ones(size-1)]
            kernel_empty = sp.diags(diags, [-1,0,1], format = "csc")
            
            f = np.zeros((np.size(z_positions), size))+0j
            
            if 0 in z_positions:
                for i in np.where(z_positions == 0)[0]:
                    f[i] = f0
            
            f_forward = np.copy(f0)
            
            for idx, z_i in enumerate(z_positions):
                if z_i > z:
                    if z_i-z >= dz_max:
                        dz = dz_max
                        steps = int(np.floor(abs(z_i-z)/dz))
                        r = 1j*dz/(4*k*dx**2)
                        kernel_next = kernel_empty*(-r) + sp.eye(size)
                        kernel_actual = kernel_empty*r + sp.eye(size)
                        
                        for i in range(steps):
                            f_forward = spl.spsolve(kernel_next, kernel_actual.dot(f_forward))
                            z += dz
                            if print_progress:
                                print('Position: ', z)
                        
                    if z_i-z < dz_max: 
                        dz = z_i-z
                        # print('dz: ', dz)
                        r = 1j*dz/(4*k*dx**2)
                        kernel_next = kernel_empty*(-r) + sp.eye(size)
                        kernel_actual = kernel_empty*r + sp.eye(size)
                        
                        f_forward = spl.spsolve(kernel_next, kernel_actual.dot(f_forward))
                        f[idx] = f_forward
                        z += dz
                        
            del f_forward
            
            f_backward = np.copy(f0)
            
            z = 0
            for idx, z_i in enumerate(z_positions[::-1]):
                if z_i < z:
                    if z-z_i >= dz_max:
                        dz = dz_max
                        # print('dz: ', dz)
                        steps = int(np.floor(abs(z-z_i)/dz))
                        # print('steps: ', steps)
                        r = -1j*dz/(4*k*dx**2)
                        kernel_next = kernel_empty*(-r) + sp.eye(size)
                        kernel_actual = kernel_empty*r + sp.eye(size)
                        
                        for i in range(steps):
                            f_backward = spl.spsolve(kernel_next, kernel_actual.dot(f_backward))
                            z -= dz
                            if print_progress:
                                print('Position: ', z)
                        
                    if z-z_i < dz_max: 
                        dz = z-z_i
                        # print('z: ', z)
                        # print('i: ', z_i)
                        # print('dz: ', dz)
                        r = -1j*dz/(4*k*dx**2)
                        kernel_next = kernel_empty*(-r) + sp.eye(size)
                        kernel_actual = kernel_empty*r + sp.eye(size)
                        
                        f_backward = spl.spsolve(kernel_next, kernel_actual.dot(f_backward))
                        f[::-1][idx] = f_backward
                        z -= dz
                        
            del f_backward
                    
        if domain.dim == 2:
            z = 0
            idx = 0
            diags_x = [np.ones(size_x-1), -2*np.ones(size_x), np.ones(size_x-1)]
            diags_y = [np.ones(size_y-1), -2*np.ones(size_y), np.ones(size_y-1)]
            kernel_empty_x = sp.diags(diags_x, [-1,0,1], format = "csc")
            kernel_empty_y = sp.diags(diags_y, [-1,0,1], format = "csc")
            
            f = np.ones((np.size(z_positions), size_x, size_y))+0j
            
            if 0 in z_positions:
                for i in np.where(z_positions == 0)[0]:
                    f[i] = f0
            
            f_forward = np.copy(f0)
            
            for idx, z_i in enumerate(z_positions):
                if z_i > z:
                    if z_i-z >= dz_max:
                        dz = dz_max
                        steps = int(np.floor(abs(z-z_i)/dz))
                        
                        rx = 1j*dz/(4*k*dx**2)
                        ry = 1j*dz/(4*k*dy**2)
                        t = time.time()
                        kernel_next = sp.kron(-rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), -ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        kernel_actual = sp.kron(rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        print("generate matrices: ", time.time()-t)
                        for i in range(steps):
                            t = time.time()
                            f_forward = np.reshape(spl.spsolve(kernel_next, kernel_actual.dot(f_forward.flatten())), (size_x, size_y))
                            print("propagate one step: ", time.time()-t)
                            z += dz
                            if print_progress:
                                print('Position: ', z)
                        
                    if z_i-z < dz_max: 
                        dz = abs(z-z_i)
                    
                        rx = 1j*dz/(4*k*dx**2)
                        ry = 1j*dz/(4*k*dy**2)
                        kernel_next = sp.kron(-rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), -ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        kernel_actual = sp.kron(rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        
                        f_forward = np.reshape(spl.spsolve(kernel_next, kernel_actual.dot(f_forward.flatten())), (size_x, size_y))
                        f[idx] = f_forward
                        
                        z += dz
            
                
            f_backward = np.copy(f0)
            z = 0
            for idx, z_i in enumerate(z_positions[::-1]):
                if z_i < z:
                    if z-z_i >= dz_max:
                        dz = dz_max
                        steps = int(np.floor(abs(z_i-z)/dz))
                        
                        rx = -1j*dz/(4*k*dx**2)
                        ry = -1j*dz/(4*k*dy**2)
                        kernel_next = sp.kron(-rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), -ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        kernel_actual = sp.kron(rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        
                        for i in range(steps):
                            f_backward = np.reshape(spl.spsolve(kernel_next, kernel_actual.dot(f_backward.flatten())), (size_x, size_y))
                            z -= dz
                            if print_progress:
                                print('Position: ', z)
                        
                    if z-z_i < dz_max: 
                        dz = abs(z-z_i)
                    
                        rx = -1j*dz/(4*k*dx**2)
                        ry = -1j*dz/(4*k*dy**2)
                        kernel_next = sp.kron(-rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), -ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        kernel_actual = sp.kron(rx*kernel_empty_x, sp.eye(size_y)) + sp.kron(sp.eye(size_x), ry*kernel_empty_y) + sp.eye(size_x*size_y)
                        
                        f_backward = np.reshape(spl.spsolve(kernel_next, kernel_actual.dot(f_backward.flatten())), (size_x, size_y))
                        f[::-1][idx] = f_backward
                        
                        z -= dz
        
        if np.shape(f)[0] == 1:
            return f[0]
        else:
            return f

def _evaluate_model_at_nodes_1d(fft_f0, freqs_x, model_kernel_func, kernel_args, mesh_points, chunk_size=1000):
    """
    Generalized 1D solver that evaluates ANY Fourier model kernel point-wise at arbitrary nodes.
    
    Inputs:
        fft_f0: 1D complex array (Nx) of the initial profile in Fourier space.
        freqs_x: 1D array of the transverse spatial frequencies along the X axis.
        model_kernel_func: A callable function that returns the model's Fourier multipliers.
                           Signature: func(freqs_sq, *kernel_args, z_chunk)
        kernel_args: tuple - Extra static arguments needed by the physics kernel (like wavenumber k).
        mesh_points: NumPy array of shape (M, 2) containing the scattered [x, z] nodes.
    """
    num_nodes = len(mesh_points)
    E_nodes = np.zeros(num_nodes, dtype=complex)
    
    # --- COMPUTE FREQS_SQ INTERNALLY ---
    freqs_sq = freqs_x**2 * 4 * np.pi**2
    
    # Format axes for fast 2D spatial broadcasting
    kx = freqs_x[:, np.newaxis]       # Shape: (Nx, 1)
    kf = freqs_sq[:, np.newaxis]      # Shape: (Nx, 1)
    
    for start_idx in range(0, num_nodes, chunk_size):
        end_idx = min(start_idx + chunk_size, num_nodes)
        chunk = mesh_points[start_idx:end_idx]
        
        x_chunk = chunk[:, 0][np.newaxis, :]  # Shape: (1, chunk_M)
        z_chunk = chunk[:, 1][np.newaxis, :]  # Shape: (1, chunk_M)
        
        # 1. EVALUATE THE PLUGGABLE KERNEL: Compute the model multipliers just for this chunk
        # Returns an array of shape: (Nx, chunk_M)
        prop_multiplier = model_kernel_func(kf, *kernel_args, z_chunk)
        
        # 2. EVALUATE THE VECTORIZED POINT-WISE IFFT: Compute the spatial mapping phase
        ifft_phase = np.exp(2j * np.pi * kx * x_chunk)  # Shape: (Nx, chunk_M)
        
        # 3. COMBINE OPERATORS AND INTEGRATE Spectrum over single copy of fft_f0
        combined_matrix = fft_f0[:, np.newaxis] * prop_multiplier * ifft_phase
        E_nodes[start_idx:end_idx] = np.sum(combined_matrix, axis=0)
        
    return E_nodes / fft_f0.size

def _evaluate_model_at_nodes_2d(fft_f0, freqs_x, freqs_y, model_kernel_func, kernel_args, mesh_points, chunk_size=1000):
    """
    Generalized 2D solver that evaluates ANY Fourier model kernel point-wise at arbitrary 3D nodes.
    
    Inputs:
        fft_f0: 2D complex array (Nx, Ny) of the initial profile in Fourier space.
        freqs_x: 1D array of the frequencies along the X axis.
        freqs_y: 1D array of the frequencies along the Y axis.
        model_kernel_func: Callable physics function. Signature: func(freqs_sq_2d, *kernel_args, z_chunk)
        mesh_points: NumPy array of shape (M, 3) containing the scattered [x, y, z] nodes.
    """
    num_nodes = len(mesh_points)
    E_nodes = np.zeros(num_nodes, dtype=complex)
    
    # --- COMPUTE FREQS_SQ INTERNALLY ---
    # Generate the 2D frequency coordinate mapping grid on the fly
    x_freqs, y_freqs = np.meshgrid(freqs_x, freqs_y)
    freqs_sq_2d = (x_freqs**2 + y_freqs**2).T * 4 * np.pi**2  # Adjusted to match your .T data orientation
    
    for start_idx in range(0, num_nodes, chunk_size):
        end_idx = min(start_idx + chunk_size, num_nodes)
        chunk = mesh_points[start_idx:end_idx]
        
        x_chunk = chunk[:, 0]
        y_chunk = chunk[:, 1]
        z_chunk = chunk[:, 2]
        
        # 1. EVALUATE THE PLUGGABLE KERNEL: Shape (Nx, Ny, chunk_M)
        prop_multiplier = model_kernel_func(freqs_sq_2d[:, :, np.newaxis], *kernel_args, z_chunk[np.newaxis, np.newaxis, :])
        
        # 2. EVALUATE THE VECTORIZED POINT-WISE IFFT: Shape (Nx, Ny, chunk_M)
        phase_x = np.einsum('i,m->im', freqs_x, x_chunk)
        phase_y = np.einsum('j,m->jm', freqs_y, y_chunk)
        ifft_kernel = np.exp(2j * np.pi * (phase_x[:, np.newaxis, :] + phase_y[np.newaxis, :, :]))
        
        # 3. COMBINE OPERATORS AND INTEGRATE Spectrum over single copy of fft_f0
        combined_kernel = prop_multiplier * ifft_kernel
        E_nodes[start_idx:end_idx] = np.einsum('ij,ijm->m', fft_f0, combined_kernel)
        
    return E_nodes / fft_f0.size