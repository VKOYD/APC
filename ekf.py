"""Extended Kalman Filter for the CSTR. Measurements: theta_R and theta_J."""
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

from model import ode, make_simulator, step, cA0_nom

# Measurement matrix: y = H x (only the two temperatures are measured)
H = np.array([[0.0, 0.0, 1.0, 0.0],
              [0.0, 0.0, 0.0, 1.0]])
sigma = 0.5                                  # measurement noise std [K]
R = sigma**2 * np.eye(2)                     # measurement noise covariance
Q = np.diag([1e-4, 1e-4, 1e-2, 1e-2])        # process noise covariance (tuning)


def make_predictor(dt, substeps=10):
    """Return a function (x, u) -> (x_next, A), where A = d x_next / d x."""
    x = ca.SX.sym("x", 4)
    u = ca.SX.sym("u", 2)

    # Runge-Kutta 4 discretization of the model with nominal cA0
    h = dt / substeps
    xk = x
    for _ in range(substeps):
        k1 = ode(xk, u, cA0_nom)
        k2 = ode(xk + h / 2 * k1, u, cA0_nom)
        k3 = ode(xk + h / 2 * k2, u, cA0_nom)
        k4 = ode(xk + h * k3, u, cA0_nom)
        xk = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return ca.Function("predict", [x, u], [xk, ca.jacobian(xk, x)])


def ekf_step(predict, x_est, P, u, y):
    """One EKF iteration: predict with input u, then correct with measurement y."""
    # Prediction
    x_pred, A = predict(x_est, u)
    x_pred = np.array(x_pred).flatten()
    A = np.array(A)
    P_pred = A @ P @ A.T + Q

    # Correction
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)          # Kalman gain
    x_new = x_pred + K @ (y - H @ x_pred)
    I_KH = np.eye(4) - K @ H
    P_new = I_KH @ P_pred @ I_KH.T + K @ R @ K.T  # Joseph form (stays symmetric)
    return x_new, P_new


if __name__ == "__main__":
    dt = 0.005                                   # h (18 s)
    N = 200                                      # 1 h in total
    u = np.array([20, -4500])                    # constant inputs [F, Q_C]
    rng = np.random.default_rng(0)               # fixed seed: repeatable noise

    sim = make_simulator(dt)
    predict = make_predictor(dt)

    X = np.zeros((N + 1, 4))                     # true states
    X_est = np.zeros((N + 1, 4))                 # estimated states
    Y = np.full((N + 1, 2), np.nan)              # noisy measurements
    X[0] = [0.8, 0.5, 134.14, 130.0]
    X_est[0] = [1.2, 0.7, 134.14, 130.0]         # wrong initial concentrations
    P = np.diag([0.2, 0.1, 1.0, 1.0])            # initial uncertainty

    for k in range(N):
        X[k + 1] = step(sim, X[k], u)            # "real plant"
        Y[k + 1] = H @ X[k + 1] + rng.normal(0.0, sigma, 2)
        X_est[k + 1], P = ekf_step(predict, X_est[k], P, u, Y[k + 1])

    rmse = np.sqrt(np.mean((X - X_est)**2, axis=0))
    print("RMSE [cA, cB, theta_R, theta_J]:", np.round(rmse, 3))
    print("Final error:", np.round(X_est[-1] - X[-1], 3))

    t = np.arange(N + 1) * dt
    labels = ["cA [mol/L]", "cB [mol/L]", "theta_R [degC]", "theta_J [degC]"]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 9))
    for i, ax in enumerate(axes):
        if i >= 2:
            ax.plot(t, Y[:, i - 2], ".", color="gray", label="measured")
        ax.plot(t, X[:, i], label="true")
        ax.plot(t, X_est[:, i], "--", label="estimated")
        ax.set_ylabel(labels[i])
        ax.grid(True)
        ax.legend()
    axes[-1].set_xlabel("time [h]")
    fig.tight_layout()
    plt.show()