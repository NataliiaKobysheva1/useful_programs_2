
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.special import ellipj

# Equations of motion
def equations(eta, y, kappa):
    f, g, fp, gp = y

    A = 4*g*f**2 - 2*g**3 - 12*kappa*f*g**2
    B = 4*g**2*f - 4*kappa*g**3

    D = 1 + 4*kappa**2

    fpp = (2*kappa*A - B) / D
    gpp = (A + 2*kappa*B) / D

    return [fp, gp, fpp, gpp]


eta = np.linspace(0, 20, 2000)

# ==========================================
# 1. Numerical and analytical solutions
# ==========================================

kappa = 0.0
G = 1.0

initial_conditions = [0, G, 0, 0]

sol = solve_ivp(
    equations,
    (eta[0], eta[-1]),
    initial_conditions,
    args=(kappa,),
    t_eval=eta,
    method="DOP853",
    rtol=1e-10,
    atol=1e-12
)

if not sol.success:
    raise RuntimeError(sol.message)

f, g, fp, gp = sol.y

# Exact Jacobi elliptic solution
sn, cn, dn, ph = ellipj(
    np.sqrt(2)*G*eta, 0.5
)

g_exact = G*cn

plt.figure(figsize=(7, 4))
plt.plot(eta, g, label="Numerical solution")
plt.plot(
    eta, g_exact, "--",
    label="Analytical solution"
)

plt.xlabel(r"Conformal time $\eta$")
plt.ylabel(r"$g(\eta)$")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("analytical_comparison.pdf")
plt.close()

print("Maximum absolute error:",
      np.max(np.abs(g - g_exact)))

# ==========================================
# 2. Coupled gauge field dynamics
# ==========================================

kappa = 0.5

eta_coupled = np.linspace(0, 5, 1000)

initial_conditions = [0.1, 1.0, 0, 0]

sol_coupled = solve_ivp(
    equations,
    (eta_coupled[0], eta_coupled[-1]),
    initial_conditions,
    args=(kappa,),
    t_eval=eta_coupled,
    method="DOP853",
    rtol=1e-10,
    atol=1e-12
)

if not sol_coupled.success:
    raise RuntimeError(sol_coupled.message)

f_c, g_c, fp_c, gp_c = sol_coupled.y

plt.figure(figsize=(7, 4))
plt.plot(eta_coupled, f_c, label=r"$f(\eta)$")
plt.plot(eta_coupled, g_c, label=r"$g(\eta)$")

plt.xlabel(r"Conformal time $\eta$")
plt.ylabel("Gauge field amplitude")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("coupled_dynamics.pdf")
plt.close()

# ==========================================
# 3. Energy conservation
# ==========================================

energy = gp**2 + g**4

relative_error = np.abs(
    (energy - energy[0]) / energy[0]
)

plt.figure(figsize=(7, 4))
plt.plot(eta, relative_error)

plt.xlabel(r"Conformal time $\eta$")
plt.ylabel("Relative energy error")
plt.ticklabel_format(
    axis="y", style="sci", scilimits=(0, 0)
)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("energy_conservation.pdf")
plt.close()

print("Maximum relative energy error:",
      np.max(relative_error))

print("All figures generated successfully.")
