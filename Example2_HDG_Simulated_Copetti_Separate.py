"""
Numerical Benchmark: Thermoviscoelastic Unilateral Contact Problem in 1D
========================================================================
Reference: M.I.M. Copetti, Comput. Methods Appl. Mech. Engrg. 196 (2007) 1085-1094.

Features:
  - Extended time horizon up to t = 0.50 for Experiment 2A.
  - Generates individual comparison plots (NL vs Lin) for each time step.
  - Generates the original combined 2x2 publication figure.
"""

import time
import os
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt


class CopettiHDGContactSimulation:
    def __init__(self, N=100, k_deg=1, alpha=0.17, gamma=0.5, gap=0.0086,
                 case='A', theta_A=20.0, k_robin=1.0, is_nonlinear=True):
        self.N = N
        self.k_deg = k_deg
        self.dim = k_deg + 1
        self.alpha = alpha
        self.gamma = gamma
        self.gap = gap
        self.case = case.upper()
        self.theta_A = theta_A
        self.k_robin = k_robin
        self.is_nonlinear = is_nonlinear

        self.h = 1.0 / N
        self.nodes = np.linspace(0.0, 1.0, N + 1)
        self.tau_theta = 1.0 / self.h

        # Gauss-Legendre quadrature (8 points)
        self.xi_q, self.w_q = np.polynomial.legendre.leggauss(8)
        self.phi_q = np.zeros((self.dim, len(self.xi_q)))
        self.dphi_q = np.zeros((self.dim, len(self.xi_q)))
        for i in range(self.dim):
            c = [0.0] * (i + 1)
            c[i] = 1.0
            self.phi_q[i, :] = np.polynomial.legendre.legval(self.xi_q, c)
            self.dphi_q[i, :] = np.polynomial.legendre.legval(self.xi_q, np.polynomial.legendre.legder(c))

        self.b_L = np.array([np.polynomial.legendre.legval(-1.0, [0.0] * i + [1.0]) for i in range(self.dim)])
        self.b_R = np.array([np.polynomial.legendre.legval(1.0, [0.0] * i + [1.0]) for i in range(self.dim)])
        self.B_n = np.column_stack([-self.b_L, self.b_R])
        self.B_m = np.column_stack([self.b_L, self.b_R])
        self.E_bd = np.outer(self.b_L, self.b_L) + np.outer(self.b_R, self.b_R)

        # Reference element mass and derivative matrices
        self.M_ref = np.diag([2.0 / (2 * i + 1) for i in range(self.dim)])
        self.D_ref = np.zeros((self.dim, self.dim))
        for i in range(self.dim):
            for j in range(self.dim):
                self.D_ref[i, j] = np.sum(self.w_q * self.dphi_q[i, :] * self.phi_q[j, :])

        self.M_K = (self.h / 2.0) * self.M_ref
        self.D_K = self.D_ref.copy()

    def step(self, dt, th_elem_old, u_nodes_old, tol=1e-8, max_iter=30):
        N, dim = self.N, self.dim
        h, alpha, gamma = self.h, self.alpha, self.gamma

        u_nodes = u_nodes_old.copy()
        th_elem = th_elem_old.copy()
        th_hat = np.zeros(N + 1)

        # Strain integral: int_0^1 (u_x)^2 dx
        ux_old = np.diff(u_nodes_old) / h
        I_ux2 = np.sum(ux_old ** 2) * h if self.is_nonlinear else 0.0

        sigma_c = 0.0
        u_end = u_nodes[-1]

        for _ in range(max_iter):
            kappa = 1.0 + I_ux2 + (gamma / dt)

            # ------------------------------------------------------------------
            # 1. HDG Temperature Solver
            # ------------------------------------------------------------------
            ux_curr = np.diff(u_nodes) / h
            d_ux = (ux_curr - ux_old) / dt

            F_th = np.zeros((N, dim))
            for e in range(N):
                F_th[e, :] = (1.0 / dt) * (th_elem_old[e, :] @ self.M_K.T)
                F_th[e, 0] -= alpha * d_ux[e] * h

            A_th = np.zeros((2 * dim, 2 * dim))
            A_th[0:dim, 0:dim] = self.M_K
            A_th[0:dim, dim:2 * dim] = -self.D_K
            A_th[dim:2 * dim, 0:dim] = self.D_K.T
            A_th[dim:2 * dim, dim:2 * dim] = (1.0 / dt) * self.M_K + self.tau_theta * self.E_bd

            B_th = np.zeros((2 * dim, 2))
            B_th[0:dim, 0:2] = -self.B_n
            B_th[dim:2 * dim, 0:2] = self.tau_theta * self.B_m

            LU_th = la.lu_factor(A_th)
            Q_elem = la.lu_solve(LU_th, B_th)

            C_th = np.zeros((2, 2 * dim))
            C_th[0, 0:dim] = self.b_L
            C_th[0, dim:2 * dim] = -self.tau_theta * self.b_L
            C_th[1, 0:dim] = -self.b_R
            C_th[1, dim:2 * dim] = -self.tau_theta * self.b_R

            D_tr = np.diag([self.tau_theta, self.tau_theta])
            K_elem = C_th @ Q_elem + D_tr

            U0_all = np.zeros((2 * dim, N))
            for e in range(N):
                f_loc = np.concatenate([np.zeros(dim), F_th[e, :]])
                U0_all[:, e] = la.lu_solve(LU_th, f_loc)

            F_elem_all = -(C_th @ U0_all)

            K_glob = np.zeros((N + 1, N + 1))
            F_glob = np.zeros(N + 1)
            for e in range(N):
                idx = [e, e + 1]
                K_glob[np.ix_(idx, idx)] += K_elem
                F_glob[idx] += F_elem_all[:, e]

            # Temperature Boundary Conditions
            K_glob[0, :] = 0.0
            K_glob[0, 0] = 1.0
            F_glob[0] = 0.0

            if self.case == 'A':
                K_glob[N, :] = 0.0
                K_glob[N, N] = 1.0
                F_glob[N] = 0.0
            else:
                K_glob[N, N] += self.k_robin
                F_glob[N] += self.k_robin * self.theta_A

            th_hat = la.solve(K_glob, F_glob)

            for e in range(N):
                tr_loc = th_hat[[e, e + 1]]
                U_sol = Q_elem @ tr_loc + U0_all[:, e]
                th_elem[e, :] = U_sol[dim:2 * dim]

            # ------------------------------------------------------------------
            # 2. Signorini Contact Projection for Displacement Field
            # ------------------------------------------------------------------
            th_avg = th_elem[:, 0]
            int_th = np.concatenate(([0.0], np.cumsum(th_avg) * h))
            total_int_th = int_th[-1]

            u_trial_end = (alpha * total_int_th + (gamma / dt) * u_nodes_old[-1]) / kappa

            if u_trial_end <= self.gap:
                u_end = u_trial_end
                sigma_c = 0.0
            else:
                u_end = self.gap
                sigma_c = kappa * self.gap - (alpha * total_int_th + (gamma / dt) * u_nodes_old[-1])
                sigma_c = -abs(sigma_c)

            u_nodes_new = np.zeros(N + 1)
            u_nodes_new[0] = 0.0
            for i in range(1, N + 1):
                xi = self.nodes[i]
                u_nodes_new[i] = (sigma_c * xi + alpha * int_th[i] + (gamma / dt) * u_nodes_old[i]) / kappa
            u_nodes_new[-1] = u_end

            ux_new = np.diff(u_nodes_new) / h
            I_calc = np.sum(ux_new ** 2) * h if self.is_nonlinear else 0.0

            err = np.max(np.abs(u_nodes_new - u_nodes))
            u_nodes = u_nodes_new

            if err < tol:
                break
            I_ux2 = 0.5 * (I_ux2 + I_calc)

        return th_elem, u_nodes, th_hat, u_end, sigma_c


# ==============================================================================
# BENCHMARK SIMULATION AND PLOTTING
# ==============================================================================
def run_benchmarks():
    print("=" * 115)
    print("  HIGH-ORDER HDG SIMULATION: COPETTI (CMAME 2007) BENCHMARK")
    print("=" * 115)

    N = 100
    dt = 2e-4
    x = np.linspace(0.0, 1.0, N + 1)
    x_mid = 0.5 * (x[:-1] + x[1:])
    h = 1.0 / N

    # --------------------------------------------------------------------------
    # EXPERIMENT 2A: Cooling & Detachment (Extended to t = 0.50)
    # --------------------------------------------------------------------------
    gap_A = 0.0086
    alpha_A = 0.17
    T_final_A = 0.50
    steps_A = int(np.round(T_final_A / dt))
    t_span_A = np.linspace(0, T_final_A, steps_A + 1)

    sim_2A_nl = CopettiHDGContactSimulation(N=N, k_deg=1, alpha=alpha_A, gamma=0.5, gap=gap_A, case='A',
                                            is_nonlinear=True)
    sim_2A_li = CopettiHDGContactSimulation(N=N, k_deg=1, alpha=alpha_A, gamma=0.5, gap=gap_A, case='A',
                                            is_nonlinear=False)

    th_elem_0 = np.zeros((N, 2))
    th_elem_0[:, 0] = 100.0 * np.sin(np.pi * x_mid)
    th_elem_0[:, 1] = 100.0 * np.pi * np.cos(np.pi * x_mid) * (h / 2.0)
    u_nodes_0 = gap_A * x
    sigma_init = -alpha_A * (200.0 / np.pi)

    th_nl, u_nl = th_elem_0.copy(), u_nodes_0.copy()
    th_li, u_li = th_elem_0.copy(), u_nodes_0.copy()

    u_end_2A_nl, sigma_2A_nl = [gap_A], [sigma_init]
    u_end_2A_li, sigma_2A_li = [gap_A], [sigma_init]

    checkpoints_A = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    prof_u_2A_nl = {0.0: u_nodes_0.copy()}
    prof_u_2A_li = {0.0: u_nodes_0.copy()}
    prof_th_2A_nl = {0.0: 100.0 * np.sin(np.pi * x)}
    prof_th_2A_li = {0.0: 100.0 * np.sin(np.pi * x)}

    print("\n[Simulating Experiment 2A: Cooling & Detachment (t in [0, 0.50])] ...")
    t0 = time.time()
    for s in range(1, steps_A + 1):
        t = s * dt
        th_nl, u_nl, th_hat_nl, ue_nl, s_nl = sim_2A_nl.step(dt, th_nl, u_nl)
        th_li, u_li, th_hat_li, ue_li, s_li = sim_2A_li.step(dt, th_li, u_li)

        u_end_2A_nl.append(ue_nl)
        sigma_2A_nl.append(s_nl)
        u_end_2A_li.append(ue_li)
        sigma_2A_li.append(s_li)

        for cp in checkpoints_A:
            if abs(t - cp) < dt / 2:
                prof_u_2A_nl[cp] = u_nl.copy()
                prof_u_2A_li[cp] = u_li.copy()
                prof_th_2A_nl[cp] = th_hat_nl.copy()
                prof_th_2A_li[cp] = th_hat_li.copy()

    print(f"Exp 2A finished in {time.time() - t0:.2f} s.")

    # --------------------------------------------------------------------------
    # EXPERIMENT 2B: Heating & Expansion
    # --------------------------------------------------------------------------
    gap_B = 0.08
    alpha_B = 0.17
    T_final_B = 0.30
    steps_B = int(np.round(T_final_B / dt))
    t_span_B = np.linspace(0, T_final_B, steps_B + 1)

    sim_2B_nl = CopettiHDGContactSimulation(N=N, k_deg=1, alpha=alpha_B, gamma=0.5, gap=gap_B,
                                            case='B', theta_A=20.0, k_robin=1.0, is_nonlinear=True)
    sim_2B_li = CopettiHDGContactSimulation(N=N, k_deg=1, alpha=alpha_B, gamma=0.5, gap=gap_B,
                                            case='B', theta_A=20.0, k_robin=1.0, is_nonlinear=False)

    th_nl_B, u_nl_B = np.zeros((N, 2)), np.zeros(N + 1)
    th_li_B, u_li_B = np.zeros((N, 2)), np.zeros(N + 1)

    u_end_2B_nl, sigma_2B_nl = [0.0], [0.0]
    u_end_2B_li, sigma_2B_li = [0.0], [0.0]

    checkpoints_B = [0.05, 0.10, 0.20, 0.30]
    prof_u_2B_nl = {}
    prof_u_2B_li = {}

    print("\n[Simulating Experiment 2B: Heating & Expansion] ...")
    t0 = time.time()
    for s in range(1, steps_B + 1):
        t = s * dt
        th_nl_B, u_nl_B, _, ue_nl, s_nl = sim_2B_nl.step(dt, th_nl_B, u_nl_B)
        th_li_B, u_li_B, _, ue_li, s_li = sim_2B_li.step(dt, th_li_B, u_li_B)

        u_end_2B_nl.append(ue_nl)
        sigma_2B_nl.append(s_nl)
        u_end_2B_li.append(ue_li)
        sigma_2B_li.append(s_li)

        for cp in checkpoints_B:
            if abs(t - cp) < dt / 2:
                prof_u_2B_nl[cp] = u_nl_B.copy()
                prof_u_2B_li[cp] = u_li_B.copy()

    print(f"Exp 2B finished in {time.time() - t0:.2f} s.")

    # ==========================================================================
    # NEW: INDIVIDUAL VISUALIZATION FOR EACH TIME STEP
    # ==========================================================================
    output_dir = 'individual_plots'
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nGenerating individual plots and saving to '{output_dir}/' ...")

    # 1. Experiment 2A: Displacement (Graph a)
    for cp in checkpoints_A:
        fig, ax = plt.subplots(figsize=(8, 6))

        # Plot NL and Lin for the specific moment
        ax.plot(x, prof_u_2A_nl[cp], '--', color='red', lw=2.5, label='Nonlinear (NL)')
        ax.plot(x, prof_u_2A_li[cp], '-', color='blue', lw=1.5, alpha=0.85, label='Linear (Lin)')

        # Obstacle line
        ax.axhline(gap_A, color='gray', linestyle=':', lw=2.0, label=f'Obstacle g={gap_A}')

        ax.set_title(f'Cooling: Displacement at t = {cp}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Spatial coordinate x', fontsize=12)
        ax.set_ylabel('Displacement u(x, t)', fontsize=12)
        ax.set_ylim(-0.195, 0.185)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='upper left', fontsize=11)

        plt.tight_layout()
        filename = f"{output_dir}/Exp2A_Displacement_t_{cp:.2f}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

    # 2. Experiment 2A: Temperature (Graph b)
    for cp in checkpoints_A:
        fig, ax = plt.subplots(figsize=(8, 6))

        ax.plot(x, prof_th_2A_nl[cp], '--', color='red', lw=2.5, label='Nonlinear (NL)')
        ax.plot(x, prof_th_2A_li[cp], '-', color='blue', lw=1.5, alpha=0.85, label='Linear (Lin)')

        ax.set_title(f'Cooling: Temperature at t = {cp}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Spatial coordinate x', fontsize=12)
        ax.set_ylabel('Temperature θ(x, t)', fontsize=12)

        # Dynamic ylim for t=0 initial condition
        ax.set_ylim(-2.0, 105.0 if cp == 0.0 else 75.0)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='upper right', fontsize=11)

        plt.tight_layout()
        filename = f"{output_dir}/Exp2A_Temperature_t_{cp:.2f}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

    # 3. Experiment 2B: Expansion & Contact (Graph c)
    for cp in checkpoints_B:
        fig, ax = plt.subplots(figsize=(8, 6))

        ax.plot(x, prof_u_2B_nl[cp], '--', color='red', lw=2.5, label='Nonlinear (NL)')
        ax.plot(x, prof_u_2B_li[cp], '-', color='blue', lw=1.5, alpha=0.85, label='Linear (Lin)')

        ax.axhline(gap_B, color='gray', linestyle=':', lw=2.0, label=f'Obstacle g={gap_B}')

        ax.set_title(f'Heating: Displacement at t = {cp}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Spatial coordinate x', fontsize=12)
        ax.set_ylabel('Displacement u(x, t)', fontsize=12)
        ax.set_ylim(-0.030, 0.098)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='upper left', fontsize=11)

        plt.tight_layout()
        filename = f"{output_dir}/Exp2B_Displacement_t_{cp:.2f}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

    print(f"All individual plots successfully generated.")

    # ==========================================================================
    # ORIGINAL COMBINED VISUALIZATION (4-Panel Figure)
    # ==========================================================================
    print("\nGenerating combined publication figure...")
    fig, axs = plt.subplots(2, 2, figsize=(15, 11))

    # --- Panel (a) ---
    colors_A = {0.0: 'k', 0.05: 'b', 0.10: 'g', 0.20: 'm', 0.30: 'r', 0.50: 'goldenrod'}
    for cp in checkpoints_A:
        axs[0, 0].plot(x, prof_u_2A_nl[cp], '--', color=colors_A[cp], lw=2.0, label=f't={cp} (NL)')
        axs[0, 0].plot(x, prof_u_2A_li[cp], '-', color=colors_A[cp], lw=1.2, alpha=0.85, label=f't={cp} (Lin)')
    axs[0, 0].axhline(gap_A, color='gray', linestyle=':', lw=1.5, label=f'Obstacle g={gap_A}')
    axs[0, 0].set_title('(a) Cooling: Displacement Evolution', fontsize=12, fontweight='bold')
    axs[0, 0].set_xlabel('Spatial coordinate x', fontsize=11)
    axs[0, 0].set_ylabel('Displacement u(x, t)', fontsize=11)
    axs[0, 0].set_ylim(-0.195, 0.185)
    axs[0, 0].grid(True, linestyle='--', alpha=0.6)
    axs[0, 0].legend(loc='upper left', fontsize=8.0, ncol=2, framealpha=0.92)

    # --- Panel (b) ---
    for cp in [0.05, 0.10, 0.20, 0.30, 0.50]:
        axs[0, 1].plot(x, prof_th_2A_nl[cp], '--', color=colors_A[cp], lw=2.0, label=f't={cp} (NL)')
        axs[0, 1].plot(x, prof_th_2A_li[cp], '-', color=colors_A[cp], lw=1.2, alpha=0.85, label=f't={cp} (Lin)')
    axs[0, 1].set_title('(b) Cooling: Temperature Profiles', fontsize=12, fontweight='bold')
    axs[0, 1].set_xlabel('Spatial coordinate x', fontsize=11)
    axs[0, 1].set_ylabel('Temperature θ(x, t)', fontsize=11)
    axs[0, 1].set_ylim(-2.0, 75.0)
    axs[0, 1].grid(True, linestyle='--', alpha=0.6)
    axs[0, 1].legend(loc='upper right', fontsize=8.0, ncol=2, framealpha=0.92)

    # --- Panel (c) ---
    colors_B = {0.05: 'b', 0.10: 'g', 0.20: 'm', 0.30: 'r'}
    for cp in checkpoints_B:
        axs[1, 0].plot(x, prof_u_2B_nl[cp], '--', color=colors_B[cp], lw=2.0, label=f't={cp} (NL)')
        axs[1, 0].plot(x, prof_u_2B_li[cp], '-', color=colors_B[cp], lw=1.2, alpha=0.85, label=f't={cp} (Lin)')
    axs[1, 0].axhline(gap_B, color='blue', linestyle=':', lw=1.5, label=f'Obstacle g={gap_B}')
    axs[1, 0].set_title('(c) Heating: Expansion & Contact', fontsize=12, fontweight='bold')
    axs[1, 0].set_xlabel('Spatial coordinate x', fontsize=11)
    axs[1, 0].set_ylabel('Displacement u(x, t)', fontsize=11)
    axs[1, 0].set_ylim(-0.030, 0.098)
    axs[1, 0].grid(True, linestyle='--', alpha=0.6)
    axs[1, 0].legend(loc='upper left', fontsize=8.5, ncol=2, framealpha=0.92)

    # --- Panel (d) ---
    c_u = 'tab:blue'
    axs[1, 1].set_xlabel('Time t', fontsize=11)
    axs[1, 1].set_ylabel('Displacement u(1, t)', color=c_u, fontsize=11)
    line1 = axs[1, 1].plot(t_span_B, u_end_2B_nl, '--', color=c_u, lw=2.0, label='u(1,t) NL')
    line2 = axs[1, 1].plot(t_span_B, u_end_2B_li, '-', color=c_u, lw=1.5, alpha=0.85, label='u(1,t) Lin')
    line3 = [axs[1, 1].axhline(gap_B, color='gray', linestyle=':', lw=1.5, label=f'Gap g={gap_B}')]
    axs[1, 1].set_ylim(-0.005, 0.095)
    axs[1, 1].tick_params(axis='y', labelcolor=c_u)

    ax2 = axs[1, 1].twinx()
    c_s = 'tab:red'
    ax2.set_ylabel('Contact Compressive Stress σ(1, t)', color=c_s, fontsize=11)
    line4 = ax2.plot(t_span_B, sigma_2B_nl, '--', color=c_s, lw=2.0, label='σ(1,t) NL')
    line5 = ax2.plot(t_span_B, sigma_2B_li, '-', color=c_s, lw=1.5, alpha=0.85, label='σ(1,t) Lin')
    ax2.set_ylim(-0.58, 0.05)
    ax2.tick_params(axis='y', labelcolor=c_s)

    all_lines = line1 + line2 + line3 + line4 + line5
    all_labels = [l.get_label() for l in all_lines]
    axs[1, 1].legend(all_lines, all_labels, loc='center left', bbox_to_anchor=(0.04, 0.68),
                     fontsize=8.5, ncol=2, framealpha=0.92)

    axs[1, 1].set_title('(d) Contact Transition and Compressive Stress at x = 1', fontsize=12, fontweight='bold')
    axs[1, 1].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig('copetti_hdg_verified.png', dpi=300, bbox_inches='tight')
    print("Combined graph successfully generated and saved as 'copetti_hdg_verified.png'.")
    plt.show()


if __name__ == '__main__':
    run_benchmarks()