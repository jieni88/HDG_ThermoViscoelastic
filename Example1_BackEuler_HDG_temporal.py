
"""
HDG Scheme for 1D Nonlinear Integro-Differential Thermoviscoelasticity
====================================================================
Pure Temporal Convergence Verification via Reference Solution Method
(Isolates O(dt^1) temporal truncation error from spatial mesh discretization)

Features:
  - Eliminates spatial error saturation for k = 1 and k = 2.
  - Verifies first-order convergence for all four variables:
      ||u - u_ref||, ||ε - ε_ref||, ||θ - θ_ref||, and ||q - q_ref||.
  - Accelerated damped Picard iteration (omega = 0.5).
"""

import time
import numpy as np
import scipy.linalg as la

# ==============================================================================
# 1. MANUFACTURED PROBLEM SPECIFICATIONS
# ==============================================================================
class ManufacturedProblem:
    def __init__(self, alpha=0.5, zeta=0.1, c0 = 0.25, g = 0.5):
        self.alpha = alpha
        self.zeta = zeta
        self.c0 = c0
        self.g = g

    def u_exact(self, x, t):
        return self.c0 * np.cos(t) * np.sin(0.5 * np.pi * x) ** 2

    def theta_exact(self, x, t):
        return self.c0 * 0.5 * np.pi * np.cos(t) * np.sin(np.pi * x)

    def eps_exact(self, x, t):
        return self.c0 * 0.5 * np.pi * np.cos(t) * np.sin(np.pi * x)

    def q_exact(self, x, t):
        return -2.0 * np.pi * np.cos(2.0 * np.pi * x) * np.exp(-t)

    def I_exact(self, t):
        return self.c0 ** 2 * np.pi ** 2 * np.cos(t) ** 2 / 8.0

    def sigma_at_right(self, t):
        """
        sigma(1,t) = (1+I(t)) eps(1,t) + zeta eps_t(1,t) - a theta(1,t).
        For the separation-phase MMS:
             eps(1,t)   = c0 pi/2 cos(t) sin(pi)  = 0
             eps_t(1,t) = -c0 pi/2 sin(t) sin(pi) = 0
             theta(1,t) = sin(2 pi) exp(-t)       = 0
        Hence sigma(1,t) = 0 identically.
         """
        return 0
# ==============================================================================
# 2. HDG ELEMENT BASIS FUNCTIONS (LEGENDRE)
# ==============================================================================
class HDGElementBasis:
    def __init__(self, k, n_quad=16):
        self.k = k
        self.dim = k + 1
        self.xi_q, self.w_q = np.polynomial.legendre.leggauss(n_quad)
        self.phi_q = np.zeros((self.dim, len(self.xi_q)))
        self.dphi_q = np.zeros((self.dim, len(self.xi_q)))
        for i in range(self.dim):
            c = [0.0] * (i + 1)
            c[i] = 1.0
            self.phi_q[i, :] = np.polynomial.legendre.legval(self.xi_q, c)
            self.dphi_q[i, :] = np.polynomial.legendre.legval(self.xi_q, np.polynomial.legendre.legder(c))

        self.b_L = np.array([np.polynomial.legendre.legval(-1.0, [0.0]*i + [1.0]) for i in range(self.dim)])
        self.b_R = np.array([np.polynomial.legendre.legval(1.0,  [0.0]*i + [1.0]) for i in range(self.dim)])
        self.B_n = np.column_stack([-self.b_L, self.b_R])
        self.B_m = np.column_stack([self.b_L, self.b_R])
        self.E_bd = np.outer(self.b_L, self.b_L) + np.outer(self.b_R, self.b_R)

# ==============================================================================
# 3. VECTORIZED BACKWARD-EULER HDG SOLVER
# ==============================================================================
class FastBackwardEulerHDG:
    def __init__(self, prob, k=1, N_elem=32):
        self.prob = prob
        self.k = k
        self.N = N_elem
        self.nodes = np.linspace(0.0, 1.0, self.N + 1)
        self.h = 1.0 / self.N
        self.tau_theta = 1.0 / self.h
        self.tau_u = 1.0 / self.h

        self.basis = HDGElementBasis(k, n_quad=16)
        self.dim = self.basis.dim

        self.M_ref = np.diag([2.0 / (2 * i + 1) for i in range(self.dim)])
        self.D_ref = np.zeros((self.dim, self.dim))
        for i in range(self.dim):
            for j in range(self.dim):
                self.D_ref[i, j] = np.sum(self.basis.w_q * self.basis.dphi_q[i, :] * self.basis.phi_q[j, :])

        self.M_K = (self.h / 2.0) * self.M_ref
        self.D_K = self.D_ref.copy()

        x_mid = 0.5 * (self.nodes[:-1] + self.nodes[1:])
        self.x_q_all = x_mid[:, None] + 0.5 * self.h * self.basis.xi_q[None, :]

        e_idx = np.arange(self.N)
        self.dof_map = np.vstack([e_idx, e_idx + 1, (self.N + 1) + e_idx, (self.N + 1) + e_idx + 1]).T

        # Precompute spatial projection integrals
        v_sin2pi = np.sin(2.0 * np.pi * self.x_q_all)
        v_cospi  = np.cos(np.pi * self.x_q_all)
        v_sinpi  = np.sin(np.pi * self.x_q_all)
        v_cos2pi = np.cos(2.0 * np.pi * self.x_q_all)

        w, phi = self.basis.w_q, self.basis.phi_q
        self.P_th1 = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_sin2pi, phi)
        self.P_th2 = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_sinpi, phi)
        self.P_u1  = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_cospi, phi)
        self.P_u2  = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_cos2pi, phi)

    def solve_timestep(self, t_new, dt, q_old, th_old, eps_old, u_old, max_picard=25, tol_picard=1e-9):
        N, dim, M_K, D_K = self.N, self.dim, self.M_K, self.D_K
        alpha, zeta, c0 = self.prob.alpha, self.prob.zeta,self.prob.c0
        b_L, b_R = self.basis.b_L, self.basis.b_R

        C_th1 = (4.0 * (np.pi ** 2) - 1.0) * np.exp(-t_new)
        C_th2 = -alpha * c0 * 0.5 * np.pi * np.sin(t_new)
        f_th_vec = C_th1 * self.P_th1 + C_th2 * self.P_th2

        I_val = self.prob.I_exact(t_new)
        C_u1 = -c0 * 0.5 * np.pi ** 2 * ((1.0 + I_val) * np.cos(t_new) - zeta * np.sin(t_new))
        C_u2 = 2.0 * np.pi * alpha * np.exp(-t_new)
        f_u_vec = C_u1 * self.P_u1 + C_u2 * self.P_u2

        F_th_all = f_th_vec + (1.0 / dt) * (th_old @ M_K.T) + (alpha / dt) * (eps_old @ M_K.T)
        F_u_all = f_u_vec - (zeta / dt) * (eps_old @ D_K)
        zeros_N_dim = np.zeros((N, dim))
        F_local_all = np.hstack([zeros_N_dim, F_th_all, zeros_N_dim, F_u_all]).T

        H_K_all = np.zeros((4, N))
        H_K_all[2, :] = (zeta / dt) * (eps_old @ b_L)
        H_K_all[3, :] = -(zeta / dt) * (eps_old @ b_R)

        eps_curr = eps_old.copy()
        I_curr = np.sum(eps_curr * (eps_curr @ M_K.T))
        omega = 0.5  # Under-relaxation

        for _ in range(max_picard):
            kappa = 1.0 + I_curr + zeta / dt

            A_K = np.zeros((4 * dim, 4 * dim))
            A_K[0:dim, 0:dim] = M_K
            A_K[0:dim, dim:2*dim] = -D_K
            A_K[dim:2*dim, 0:dim] = D_K.T
            A_K[dim:2*dim, dim:2*dim] = (1.0 / dt) * M_K + self.tau_theta * self.basis.E_bd
            A_K[dim:2*dim, 2*dim:3*dim] = (alpha / dt) * M_K
            A_K[2*dim:3*dim, 2*dim:3*dim] = M_K
            A_K[2*dim:3*dim, 3*dim:4*dim] = D_K
            A_K[3*dim:4*dim, dim:2*dim] = alpha * D_K.T
            A_K[3*dim:4*dim, 2*dim:3*dim] = -kappa * D_K.T
            A_K[3*dim:4*dim, 3*dim:4*dim] = self.tau_u * self.basis.E_bd

            B_K = np.zeros((4 * dim, 4))
            B_K[0:dim, 0:2] = -self.basis.B_n
            B_K[dim:2*dim, 0:2] = self.tau_theta * self.basis.B_m
            B_K[2*dim:3*dim, 2:4] = self.basis.B_n
            B_K[3*dim:4*dim, 2:4] = self.tau_u * self.basis.B_m

            LU_K = la.lu_factor(A_K)
            Q_elem = la.lu_solve(LU_K, B_K)
            U0_all = la.lu_solve(LU_K, F_local_all)

            C_K = np.zeros((4, 4 * dim))
            C_K[0, 0:dim] = b_L
            C_K[0, dim:2*dim] = -self.tau_theta * b_L
            C_K[1, 0:dim] = -b_R
            C_K[1, dim:2*dim] = -self.tau_theta * b_R
            C_K[2, dim:2*dim] = alpha * b_L
            C_K[2, 2*dim:3*dim] = -kappa * b_L
            C_K[2, 3*dim:4*dim] = -self.tau_u * b_L
            C_K[3, dim:2*dim] = -alpha * b_R
            C_K[3, 2*dim:3*dim] = kappa * b_R
            C_K[3, 3*dim:4*dim] = -self.tau_u * b_R

            D_K_tr = np.diag([self.tau_theta, self.tau_theta, self.tau_u, self.tau_u])
            K_elem = np.dot(C_K, Q_elem) + D_K_tr
            F_elem_all = -(np.dot(C_K, U0_all) + H_K_all)

            n_dof = 2 * (N + 1)
            K_glob = np.zeros((n_dof, n_dof))
            F_glob = np.zeros(n_dof)
            for i_loc in range(4):
                I_glb = self.dof_map[:, i_loc]
                np.add.at(F_glob, I_glb, F_elem_all[i_loc, :])
                for j_loc in range(4):
                    J_glb = self.dof_map[:, j_loc]
                    np.add.at(K_glob, (I_glb, J_glb), K_elem[i_loc, j_loc])

            for dof in [0, N, N + 1, 2 * N + 1]:
                K_glob[dof, :] = 0.0
                K_glob[dof, dof] = 1.0
                F_glob[dof] = 0.0

            Lambda = la.solve(K_glob, F_glob)
            theta_hat = Lambda[0:N + 1]
            u_hat = Lambda[N + 1:2 * (N + 1)]

            tr_all = np.vstack([theta_hat[:-1], theta_hat[1:], u_hat[:-1], u_hat[1:]])
            U_all = np.dot(Q_elem, tr_all) + U0_all

            q_new = U_all[0:dim, :].T
            th_new = U_all[dim:2*dim, :].T
            eps_new = U_all[2*dim:3*dim, :].T
            u_new = U_all[3*dim:4*dim, :].T

            I_calc = np.sum(eps_new * (eps_new @ M_K.T))
            if np.abs(I_calc - I_curr) < tol_picard:
                break
            I_curr = (1.0 - omega) * I_curr + omega * I_calc

        return q_new, th_new, eps_new, u_new

    def run_simulation(self, T_final, dt):
        """Runs the simulation up to T_final and returns final solution tensors."""
        dim = self.dim
        norm_factor = 2.0 / (2 * np.arange(dim) + 1)
        th_curr = np.einsum('q, eq, iq -> ei', self.basis.w_q, self.prob.theta_exact(self.x_q_all, 0.0), self.basis.phi_q) / norm_factor
        eps_curr = np.einsum('q, eq, iq -> ei', self.basis.w_q, self.prob.eps_exact(self.x_q_all, 0.0), self.basis.phi_q) / norm_factor
        u_curr = np.einsum('q, eq, iq -> ei', self.basis.w_q, self.prob.u_exact(self.x_q_all, 0.0), self.basis.phi_q) / norm_factor
        q_curr = np.einsum('q, eq, iq -> ei', self.basis.w_q, self.prob.q_exact(self.x_q_all, 0.0), self.basis.phi_q) / norm_factor

        n_steps = int(np.round(T_final / dt))
        t = 0.0
        for _ in range(n_steps):
            t_next = t + dt
            q_curr, th_curr, eps_curr, u_curr = self.solve_timestep(
                t_next, dt, q_curr, th_curr, eps_curr, u_curr
            )
            t = t_next
        return q_curr, th_curr, eps_curr, u_curr

    def compute_relative_errors(self, sol, sol_ref):
        """Computes discrete L2 norm between solution and reference solution on same mesh."""
        M_K = self.M_K
        out = {}
        for key, i in (('q', 0), ('theta', 1), ('eps', 2), ('u', 3)):
            diff = sol[i] - sol_ref[i]
            err_sq = np.sum(diff * (diff @ M_K.T))  # ||v-v_ref||^2
            ref_sq = np.sum(sol_ref[i] * (sol_ref[i] @ M_K.T))  # ||v_ref||^2
            denom = np.sqrt(ref_sq)
            out[key] = np.sqrt(err_sq) / denom if denom > 1e-14 else np.sqrt(err_sq)
        return out

# ==============================================================================
# 4. TEMPORAL CONVERGENCE TEST RUNNER
# ==============================================================================
def run_reference_temporal_study(k=1, N=32, T_final=1.0, dt_list=[0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125], dt_ref=1.0e-4):
    prob = ManufacturedProblem(alpha=0.5, zeta=0.1)
    solver = FastBackwardEulerHDG(prob, k=k, N_elem=N)

    # --- VI admissibility diagnostic ---
    print(f"\n[VI check] u(1,t) = c0 cos(t) in [-{prob.c0}, {prob.c0}],  g = {prob.g}")
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        u1 = prob.u_exact(np.array([1.0]), t)[0]
        s1 = prob.sigma_at_right(t)
        print(f"  t={t:4.2f}  u(1,t)={u1:+.6e}  sigma(1,t)={s1:+.3e}")
        assert u1 < prob.g, f"u(1,t) >= g at t={t}"
        assert abs(s1) < 1e-10, f"|sigma(1,t)| >= 1e-10 at t={t}"
    print("[VI check] OK: u(1,t)<g and sigma(1,t)=0 on [0,T]\n")

    # 1. Compute reference solution on the same spatial mesh with small dt_ref
    n_ref = int(np.round(T_final / dt_ref))  # 640 steps
    print(f"Computing reference (dt_ref = {dt_ref}, {n_ref} steps)... ", end="", flush=True)
    t0_ref = time.time()
    sol_ref = solver.run_simulation(T_final, dt_ref)
    print(f" Done ({time.time() - t0_ref:.2f}s)")

    print("=" * 125)
    print(f"  TEMPORAL CONVERGENCE (RELATIVE L2 ERROR), BACKWARD EULER, "
          f"k = {k}, N = {N}, T = {T_final}, VI-admissible MMS")
    print("=" * 125)
    print(f"{'dt':>8} | {'Steps':>6} "
          f"| {'rel.u':>10} {'EOC':>5} "
          f"| {'rel.e':>10} {'EOC':>5} "
          f"| {'rel.th':>10} {'EOC':>5} "
          f"| {'rel.q':>10} {'EOC':>5} | {'Time':>7}")
    print("-" * 125)

    prev_dt = None
    prev_err = {}

    for dt in dt_list:
        t0 = time.time()
        sol = solver.run_simulation(T_final, dt)
        errs = solver.compute_relative_errors(sol, sol_ref)
        elapsed = time.time() - t0
        n_steps = int(np.round(T_final / dt))

        if prev_dt is not None:
            eoc = {key: np.log(errs[key] / prev_err[key]) / np.log(dt / prev_dt)
                   for key in errs}
            print(f"{dt:8.5f} | {n_steps:6d} "
                  f"| {errs['u']:10.3e} {eoc['u']:5.2f} "
                  f"| {errs['eps']:10.3e} {eoc['eps']:5.2f} "
                  f"| {errs['theta']:10.3e} {eoc['theta']:5.2f} "
                  f"| {errs['q']:10.3e} {eoc['q']:5.2f} | {elapsed:6.2f}s")
        else:
            print(f"{dt:8.5f} | {n_steps:6d} "
                  f"| {errs['u']:10.3e} {'--':>5} "
                  f"| {errs['eps']:10.3e} {'--':>5} "
                  f"| {errs['theta']:10.3e} {'--':>5} "
                  f"| {errs['q']:10.3e} {'--':>5} | {elapsed:6.2f}s")

        prev_dt, prev_err = dt, errs

    print("=" * 115)
    print("Expected EOC: 1.00 for all four variables (backward Euler, first order in time).")
    print(f"Reference: dt_ref = {dt_ref} ({n_ref} steps), "
          f"dt_finest/dt_ref = {dt_list[-1] / dt_ref:.0f}")

# ==============================================================================
# 5. MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    dt_list = (0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125)
    dt_ref = 1.0e-4    # 10,000 steps: keeps reference bias below the dt-scaling

    # Test linear elements (k = 1, N = 32)
    run_reference_temporal_study(k=1, N=32, T_final=1.0, dt_list=dt_list, dt_ref = dt_ref)

    # Test quadratic elements (k = 2, N = 32)
    run_reference_temporal_study(k=2, N=32, T_final=1.0, dt_list=dt_list, dt_ref = dt_ref)