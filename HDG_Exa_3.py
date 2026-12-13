"""
Benchmark 3: Cyclic Thermal Shock Driven Bouncing Dynamics
"""
import numpy as np
import matplotlib.pyplot as plt


def run_cyclic_thermal_contact():
    N_elem = 50
    h = 1.0 / N_elem
    nodes = np.linspace(0.0, 1.0, N_elem + 1)
    dt = 2e-3
    T = 1.0
    N_steps = int(np.round(T / dt))

    alpha = 0.3
    mu = 0.4
    gap_g = 0.015
    tau = 1.0
    kappa_robin = 2.0
    omega = 4.0 * np.pi
    Q0 = 60.0

    M = (h / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
    M_inv = np.linalg.inv(M)
    G = 0.5 * np.array([[-1.0, 1.0], [-1.0, 1.0]])
    B_bd = np.diag([1.0, 1.0])

    p_elem = np.zeros((N_elem, 2))
    u_elem = np.zeros((N_elem, 2))
    theta_elem = np.zeros((N_elem, 2))

    u_hat = np.zeros(N_elem + 1)
    theta_hat = np.zeros(N_elem + 1)

    t_data, u_end_data, stress_data, heat_drive = [], [], [], []

    for step in range(1, N_steps + 1):
        t = step * dt
        q_flux_in = Q0 * np.sin(omega * t)

        for picard in range(25):
            norm_p_sq = sum(np.dot(p_elem[e], M @ p_elem[e]) for e in range(N_elem))
            lam_p = 1.0 + norm_p_sq
            eff_lam = lam_p + mu / dt

            K_th = np.zeros((N_elem + 1, N_elem + 1))
            F_th = np.zeros(N_elem + 1)
            K_me = np.zeros((N_elem + 1, N_elem + 1))
            F_me = np.zeros(N_elem + 1)

            rec_th = []
            rec_me = []

            for e in range(N_elem):
                K_th_loc = (1.0 / dt) * M + G.T @ M_inv @ G + tau * B_bd
                rhs_th_loc = (1.0 / dt) * (M @ theta_elem[e])
                inv_K_th = np.linalg.inv(K_th_loc)
                rec_th.append((inv_K_th, rhs_th_loc))

                K_th[e:e + 2, e:e + 2] += tau * B_bd - tau * (tau * inv_K_th)
                F_th[e:e + 2] += tau * (inv_K_th @ rhs_th_loc)

                K_me_loc = eff_lam * (G.T @ M_inv @ G) + tau * B_bd
                rhs_me_loc = (mu / dt) * (G.T @ p_elem[e]) + alpha * (G.T @ theta_elem[e])
                inv_K_me = np.linalg.inv(K_me_loc)
                rec_me.append((inv_K_me, rhs_me_loc, M_inv @ G))

                K_me[e:e + 2, e:e + 2] += tau * B_bd - tau * (tau * inv_K_me)
                F_me[e:e + 2] += tau * (inv_K_me @ rhs_me_loc)

            # Inflow Neumann Heat Flux at x=0
            F_th[0] += q_flux_in
            # Robin Heat Loss at x=1
            K_th[-1, -1] += kappa_robin

            theta_hat = np.linalg.solve(K_th, F_th)

            # Signorini Inequality
            K_sub = K_me[1:, 1:]
            F_sub = F_me[1:]
            u_trial = np.linalg.solve(K_sub, F_sub)

            if u_trial[-1] <= gap_g:
                u_hat[1:] = u_trial
                sigma_contact = 0.0
            else:
                u_hat[-1] = gap_g
                F_mod = F_sub[:-1] - K_sub[:-1, -1] * gap_g
                u_hat[1:-1] = np.linalg.solve(K_sub[:-1, :-1], F_mod)
                sigma_contact = -(np.dot(K_sub[-1, :], u_hat[1:]) - F_sub[-1])

            p_new = np.zeros_like(p_elem)
            for e in range(N_elem):
                th_h_e = theta_hat[e:e + 2]
                theta_elem[e] = rec_th[e][0] @ (rec_th[e][1] + tau * th_h_e)

                u_h_e = u_hat[e:e + 2]
                u_elem[e] = rec_me[e][0] @ (rec_me[e][1] + tau * u_h_e)
                p_new[e] = rec_me[e][2] @ u_elem[e]

            p_elem = p_new

        t_data.append(t)
        u_end_data.append(u_hat[-1])
        stress_data.append(sigma_contact)
        heat_drive.append(q_flux_in)

    print("Cyclic bouncing simulation complete! Plotting results...")

    # Plot cyclic bouncing and contact events
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(t_data, heat_drive, 'm--', lw=1.8, label=r"Heat Flux Inflow $q_b(t) = Q_0 \sin(\omega t)$")
    ax1.set_ylabel("Thermal Inflow")
    ax1.grid(True);
    ax1.legend(loc="upper right")
    ax1.set_title("Repeated Contact Bouncing under Cyclic Thermal Loading")

    ax2.plot(t_data, u_end_data, 'b-', lw=1.8, label=r"End Displacement $u(1, t)$")
    ax2.axhline(gap_g, color='r', ls='--', lw=1.5, label=r"Obstacle Gap $g$")
    ax2.plot(t_data, np.array(stress_data) * 0.005, 'g-', alpha=0.7,
             label=r"Scaled Contact Force $\sigma(1, t) \times 5\cdot 10^{-3}$")
    ax2.set_xlabel("Time $t$");
    ax2.set_ylabel("Kinematic State")
    ax2.grid(True);
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_cyclic_thermal_contact()