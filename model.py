"""CSTR model (Klatt & Engell, 1998). Time unit: hours.

States x = [cA, cB, theta_R, theta_J]   [mol/L, mol/L, degC, degC]
Inputs u = [F, Q_C]                     [1/h, kJ/h]
Param. p = cA0                          [mol/L]
"""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# Model parameters (Table 1)
rho = 0.9352        # kg/L
A_R = 0.215         # m^2
k_W = 4032.0        # kJ/(h m^2 K)
V_R = 10.01         # L
m_J = 5.0           # kg
Cp = 3.01           # kJ/(kg K)
Cp_J = 2.0          # kJ/(kg K)
E1_R, E2_R, E3_R = 9758.3, 9758.3, 8560.0   # K
k01, k02 = 1.287e12, 1.287e12               # 1/h
k03 = 9.043e9                               # L/(mol h)
dH1, dH2, dH3 = 4.2, -11.0, -41.85          # kJ/mol
theta_0 = 130.0     # degC
cA0_nom = 5.1       # mol/L


def ode(x, u, p):
    """Right-hand side dx/dt, equations (1)-(5)."""
    # Unpack states, inputs and feed concentration
    cA, cB, th_R, th_J = x[0], x[1], x[2], x[3]
    F, Q_C = u[0], u[1]
    cA0 = p

    # Arrhenius rate constants (temperature must be in kelvin)
    # Reactions: A -> B (k1), B -> C (k2), 2A -> D (k3)
    T = th_R + 273.15
    k1 = k01 * ca.exp(-E1_R / T)
    k2 = k02 * ca.exp(-E2_R / T)
    k3 = k03 * ca.exp(-E3_R / T)

    # Mass balances: in/out flow and reaction terms
    dcA = F * (cA0 - cA) - k1 * cA - k3 * cA**2
    dcB = -F * cB + k1 * cA - k2 * cB
    # Reactor energy balance: feed flow, heat exchange with jacket, reaction heat
    dth_R = (F * (theta_0 - th_R)
             + k_W * A_R / (rho * Cp * V_R) * (th_J - th_R)
             - (k1 * cA * dH1 + k2 * cB * dH2 + k3 * cA**2 * dH3) / (rho * Cp))
    # Jacket energy balance: cooling rate (Q_C <= 0) and heat from reactor
    dth_J = (Q_C + k_W * A_R * (th_R - th_J)) / (m_J * Cp_J)

    return ca.vertcat(dcA, dcB, dth_R, dth_J)


def make_simulator(dt):
    """Return a CasADi integrator that advances the plant by dt hours."""
    # Symbolic variables used to build the ODE
    x = ca.SX.sym("x", 4)
    u = ca.SX.sym("u", 2)
    p = ca.SX.sym("p")
    # Inputs and cA0 are held constant during each time step
    dae = {"x": x, "p": ca.vertcat(u, p), "ode": ode(x, u, p)}
    return ca.integrator("sim", "cvodes", dae, 0.0, dt)


def step(sim, x, u, cA0=cA0_nom):
    """Simulate one time step and return the new state as a NumPy array."""
    res = sim(x0=x, p=ca.vertcat(u, cA0))
    return np.array(res["xf"]).flatten()


if __name__ == "__main__":
    # Open-loop test with constant inputs
    dt = 0.005                              # h (18 s)
    N = 100                                 # 0.5 h in total
    # Initial state [cA, cB, theta_R, theta_J] and constant inputs [F, Q_C]
    x0 = np.array([0.8, 0.5, 134.14, 130.0])
    u = np.array([20, -4500])

    # Build the simulator once and reuse it at every step
    sim = make_simulator(dt)
    # State trajectory: one row per time instant, one column per state
    X = np.zeros((N + 1, 4))
    X[0] = x0
    for k in range(N):
        X[k + 1] = step(sim, X[k], u)

    print("Final state:", np.round(X[-1], 3))

    # Plot the four states over time
    t = np.arange(N + 1) * dt
    labels = ["cA [mol/L]", "cB [mol/L]", "theta_R [degC]", "theta_J [degC]"]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(7, 9))
    for i, ax in enumerate(axes):
        ax.plot(t, X[:, i])
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[-1].set_xlabel("time [h]")
    fig.tight_layout()
    plt.show()
