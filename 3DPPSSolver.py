import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Physical Parameters (Fig. 2c)
# -----------------------------
lambda_0 = 800e-9
k0 = 2 * np.pi / lambda_0

D = 200e-6
f0 = 3e-3
theta_0 = np.deg2rad(1.8)
q = 2

# Pump parameters (A and B)
fA = 3e-3
fB = 0.5e-3
thetaA = np.deg2rad(2.0)
thetaB = np.deg2rad(12.0)

wA = lambda_0 / (np.pi * thetaA)
wB = lambda_0 / (np.pi * thetaB)

# -----------------------------
# Numerical Grid (Table I)
# -----------------------------
Nx = Ny = 1728
L_trans = 277e-6
dx = L_trans / Nx

Nz = 40
dz = D / Nz

x = np.linspace(-L_trans/2, L_trans/2, Nx)
y = np.linspace(-L_trans/2, L_trans/2, Ny)
X, Y = np.meshgrid(x, y)
R2 = X**2 + Y**2

freq = np.fft.fftfreq(Nx, dx)
KX, KY = np.meshgrid(2*np.pi*freq, 2*np.pi*freq)
K_perp2 = KX**2 + KY**2

# ---------------------------------
# Build Pump Intensity Distribution
# ---------------------------------

def build_pump_intensity():
    # Gaussian amplitudes at plasma center (z = 0)
    EA = np.exp(-R2 / wA**2) * np.exp(-1j * k0 * R2 / (2 * fA))
    EB = np.exp(-R2 / wB**2) * np.exp(-1j * k0 * R2 / (2 * fB))
    
    IA = np.abs(EA)**2
    IB = np.abs(EB)**2
    
    I_total = IA + IB
    
    # Normalize so peak = 1
    return I_total / np.max(I_total)

I_pump = build_pump_intensity()

# ---------------------------------
# Split-Step Propagation Function
# ---------------------------------

def run_3D_PPS(delta_n):

    # --- 1. Initialize Probe ---
    w0 = lambda_0 / (np.pi * theta_0)
    E = np.exp(-R2 / w0**2).astype(np.complex128)
    E *= np.exp(-1j * k0 * R2 / (2 * f0))

    # --- 2. Generate index profile from BOTH pumps ---
    delta_n_profile = delta_n * (I_pump ** (q/2))

    # --- 3. Propagation through medium ---
    for _ in range(Nz):

        # Phase step
        E *= np.exp(1j * k0 * delta_n_profile * dz)

        # Diffraction step
        E = np.fft.ifft2(
                np.fft.fft2(E) *
                np.exp(-1j * K_perp2 * dz / (2 * k0))
            )

    # --- 4. Propagate to observation plane ---
    z_remain = 0.5e-3 - (D/2)
    E = np.fft.ifft2(
            np.fft.fft2(E) *
            np.exp(-1j * K_perp2 * z_remain / (2 * k0))
        )

    # --- 5. Efficiency ---
    intensity = np.abs(E)**2
    mask = R2 <= (10e-6)**2
    return np.sum(intensity[mask]) / np.sum(intensity)

# ---------------------------------
# Sweep Δn
# ---------------------------------

dn_range = np.linspace(1e-5, 0.009, 30)
norm_x = (D * dn_range) / lambda_0
efficiencies = [run_3D_PPS(dn) for dn in dn_range]

# ---------------------------------
# Plot
# ---------------------------------

plt.figure(figsize=(10,6))
plt.plot(norm_x, efficiencies, 'bo-', label='3D PPS (Two Pumps)')
#plt.axvline(0.8, color='r', linestyle='--', label='PRL Peak Target')
plt.xlabel(r'$D \Delta n / \lambda_0$')
plt.ylabel(r'$\eta_1$')
plt.title('Reproduction of PRL Figure 2(c) - Two Pump Beams')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
