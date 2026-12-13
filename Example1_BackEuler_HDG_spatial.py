"""
HDG Scheme for 1D Nonlinear Integro-Differential Thermoviscoelasticity
====================================================================
Spatial Convergence Verification at T_final = 1.0 using pure Backward Euler.
Includes complete error evaluations for:
  - Displacement:  ||u - u_h||   (O(h^{k+1}))
  - Strain:        ||ε - ε_h||   (O(h^{k+1}))
  - Temperature:   ||θ - θ_h||   (O(h^{k+1}))
  - Heat Flux:     ||q - q_h||   (O(h^{k+1}))
  - Postprocessed: ||u - u*||    (O(h^{k+2}) Superconvergence)

Precomputes load basis projections so 65,536 time steps run in ~14 seconds.
"""

import time
import numpy as np
import scipy.linalg as la

# ==============================================================================
# 1. PHYSICAL & MANUFACTURED PROBLEM
# ==============================================================================
class ManufacturedProblem:
    def __init__(self, alpha=0.5, zeta=0.1, c0 = 0.25, g = 0.5):
        self.alpha, self.zeta, self.c0, self.g = alpha,zeta,c0,g

    def u_exact(self, x, t):
        return self.c0 * np.cos(t) * np.sin(0.5 * np.pi * x) ** 2

    def theta_exact(self, x, t):
        return np.sin(2.0 * np.pi * x) * np.exp(-t)

    def eps_exact(self, x, t):
        return self.c0 * np.cos(t) * 0.5 * np.pi * np.sin(np.pi * x)

    def q_exact(self, x, t):
        return -2.0 * np.pi * np.cos(2.0 * np.pi * x) * np.exp(-t)

    def I_exact(self, t):
        return self.c0 ** 2 * np.pi ** 2 * np.cos(t) ** 2 / 8.0

# ==============================================================================
# 2. ELEMENT BASIS (1D LEGENDRE POLYNOMIALS)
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
# 3. HIGH-SPEED VECTORIZED BACKWARD-EULER HDG SOLVER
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

        # Standard reference mass & stiffness matrices
        self.M_ref = np.diag([2.0 / (2 * i + 1) for i in range(self.dim)])
        self.D_ref = np.zeros((self.dim, self.dim))
        for i in range(self.dim):
            for j in range(self.dim):
                self.D_ref[i, j] = np.sum(self.basis.w_q * self.basis.dphi_q[i, :] * self.basis.phi_q[j, :])

        self.M_K = (self.h / 2.0) * self.M_ref
        self.D_K = self.D_ref.copy()

        # Quadrature points across all elements: shape (N, n_quad)
        x_mid = 0.5 * (self.nodes[:-1] + self.nodes[1:])
        self.x_q_all = x_mid[:, None] + 0.5 * self.h * self.basis.xi_q[None, :]

        # Assembly DOF map for skeletons
        e_idx = np.arange(self.N)
        self.dof_map = np.vstack([e_idx, e_idx + 1, (self.N + 1) + e_idx, (self.N + 1) + e_idx + 1]).T

        # --- PRECOMPUTE SPATIAL PROJECTION INTEGRALS ---
        # f_theta(x, t) = C_th1(t)*sin(2pi x) + C_th2(t)*cos(pi x)
        # f_u(x, t)     = C_u1(t)*sin(pi x)   + C_u2(t)*cos(2pi x)
        v_sin2pi = np.sin(2.0 * np.pi * self.x_q_all)
        v_sinpi = np.sin(np.pi * self.x_q_all)
        v_cospi = np.cos(np.pi * self.x_q_all)
        v_cos2pi = np.cos(2.0 * np.pi * self.x_q_all)

        w, phi = self.basis.w_q, self.basis.phi_q
        self.P_th1 = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_sin2pi, phi)  # sin(2πx)
        self.P_th2 = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_sinpi, phi)  # sin(πx)   ← changed
        self.P_u1 = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_cospi, phi)  # cos(πx)   ← changed
        self.P_u2 = 0.5 * self.h * np.einsum('q, eq, iq -> ei', w, v_cos2pi, phi)  # cos(2πx)

    def solve_timestep(self, t_new, dt, q_old, th_old, eps_old, u_old, max_picard=15, tol_picard=1e-10):
        N, dim, M_K, D_K = self.N, self.dim, self.M_K, self.D_K
        alpha, zeta = self.prob.alpha, self.prob.zeta
        b_L, b_R = self.basis.b_L, self.basis.b_R

        # 1. Instant load vector evaluation via precomputed spatial integrals
        C_th1 = (4.0 * np.pi ** 2 - 1.0) * np.exp(-t_new)
        C_th2 = -alpha * self.prob.c0 * 0.5 * np.pi * np.sin(t_new)
        f_th_vec = C_th1 * self.P_th1 + C_th2 * self.P_th2

        I_val = self.prob.I_exact(t_new)  # c0^2 π^2 cos^2(t) / 8
        C_u1 = -self.prob.c0 * 0.5 * np.pi ** 2 * ((1.0 + I_val) * np.cos(t_new)
                                                   - zeta * np.sin(t_new))
        C_u2 = 2.0 * np.pi * alpha * np.exp(-t_new)
        f_u_vec = C_u1 * self.P_u1 + C_u2 * self.P_u2

        # 2. History load contributions
        F_th_all = f_th_vec + (1.0 / dt) * (th_old @ M_K.T) + (alpha / dt) * (eps_old @ M_K.T)
        F_u_all = f_u_vec - (zeta / dt) * (eps_old @ D_K)
        zeros_N_dim = np.zeros((N, dim))
        F_local_all = np.hstack([zeros_N_dim, F_th_all, zeros_N_dim, F_u_all]).T  # (4*dim, N)

        H_K_all = np.zeros((4, N))
        H_K_all[2, :] = (zeta / dt) * (eps_old @ b_L)
        H_K_all[3, :] = -(zeta / dt) * (eps_old @ b_R)

        # 3. Picard nonlinear iteration
        eps_curr = eps_old.copy()
        I_curr = np.sum(eps_curr * (eps_curr @ M_K.T))

        for _ in range(max_picard):
            kappa = 1.0 + I_curr + zeta / dt

            # Element matrix A_K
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

            # BLAS-3 LU factor & multi-RHS solve across all elements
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

            # Global assembly
            n_dof = 2 * (N + 1)
            K_glob = np.zeros((n_dof, n_dof))
            F_glob = np.zeros(n_dof)
            for i_loc in range(4):
                I_glb = self.dof_map[:, i_loc]
                np.add.at(F_glob, I_glb, F_elem_all[i_loc, :])
                for j_loc in range(4):
                    J_glb = self.dof_map[:, j_loc]
                    np.add.at(K_glob, (I_glb, J_glb), K_elem[i_loc, j_loc])

            # Homogeneous Dirichlet BCs: u(0)=0, theta(0)=theta(1)=0
            for dof in [0, N, N + 1]:
                K_glob[dof, :] = 0.0
                K_glob[dof, dof] = 1.0
                F_glob[dof] = 0.0

            Lambda = la.solve(K_glob, F_glob)
            theta_hat = Lambda[0:N + 1]
            u_hat = Lambda[N + 1:2 * (N + 1)]

            # Vectorized back-substitution
            tr_all = np.vstack([theta_hat[:-1], theta_hat[1:], u_hat[:-1], u_hat[1:]])
            U_all = np.dot(Q_elem, tr_all) + U0_all

            q_new = U_all[0:dim, :].T
            th_new = U_all[dim:2*dim, :].T
            eps_new = U_all[2*dim:3*dim, :].T
            u_new = U_all[3*dim:4*dim, :].T

            I_new = np.sum(eps_new * (eps_new @ M_K.T))
            if np.abs(I_new - I_curr) < tol_picard:
                break
            I_curr = I_new

        return q_new, th_new, eps_new, u_new

    # ==========================================================================
    # 4. SUPERCONVERGENT POST-PROCESSING
    # ==========================================================================
    def postprocess(self, u_h, eps_h, theta_h, q_h):
        dim, h = self.dim, self.h
        k_post = self.k + 1
        dim_post = k_post + 1
        basis_p = HDGElementBasis(k_post, n_quad=16)

        S_post = np.zeros((k_post, k_post))
        for i in range(k_post):
            for j in range(k_post):
                S_post[i, j] = (2.0 / h) * np.sum(basis_p.w_q * basis_p.dphi_q[i + 1, :] * basis_p.dphi_q[j + 1, :])
        LU_post = la.lu_factor(S_post)

        eps_q = np.dot(eps_h, basis_p.phi_q[0:dim, :])
        q_q = np.dot(q_h, basis_p.phi_q[0:dim, :])

        b_u_all = np.einsum('q, eq, iq -> ie', basis_p.w_q, eps_q, basis_p.dphi_q[1:dim_post, :])
        b_th_all = -np.einsum('q, eq, iq -> ie', basis_p.w_q, q_q, basis_p.dphi_q[1:dim_post, :])

        modes_u = la.lu_solve(LU_post, b_u_all).T
        modes_th = la.lu_solve(LU_post, b_th_all).T

        u_star = np.column_stack([u_h[:, 0], modes_u])
        theta_star = np.column_stack([theta_h[:, 0], modes_th])
        return u_star, theta_star

    # ==========================================================================
    # 5. ERROR EVALUATION (ALL 5 VARIABLES)
    # ==========================================================================
    def compute_errors(self, t_final, q_h, theta_h, eps_h, u_h, u_star):
        h, dim = self.h, self.dim
        dim_p = self.k + 2
        basis_p = HDGElementBasis(self.k + 1, n_quad=16)

        x_mid = 0.5 * (self.nodes[:-1] + self.nodes[1:])
        x_q = x_mid[:, None] + 0.5 * h * basis_p.xi_q[None, :]

        u_ex = self.prob.u_exact(x_q, t_final)
        th_ex = self.prob.theta_exact(x_q, t_final)
        eps_ex = self.prob.eps_exact(x_q, t_final)
        q_ex = self.prob.q_exact(x_q, t_final)

        u_num = np.dot(u_h, basis_p.phi_q[0:dim, :])
        th_num = np.dot(theta_h, basis_p.phi_q[0:dim, :])
        eps_num = np.dot(eps_h, basis_p.phi_q[0:dim, :])
        q_num = np.dot(q_h, basis_p.phi_q[0:dim, :])
        ustar_num = np.dot(u_star, basis_p.phi_q[0:dim_p, :])

        w = basis_p.w_q
        err_u = np.sqrt(0.5 * h * np.sum(w[None, :] * (u_ex - u_num) ** 2))
        err_eps = np.sqrt(0.5 * h * np.sum(w[None, :] * (eps_ex - eps_num) ** 2))
        err_th = np.sqrt(0.5 * h * np.sum(w[None, :] * (th_ex - th_num) ** 2))
        err_q = np.sqrt(0.5 * h * np.sum(w[None, :] * (q_ex - q_num) ** 2))
        err_ustar = np.sqrt(0.5 * h * np.sum(w[None, :] * (u_ex - ustar_num) ** 2))

        return {
            'u': err_u,
            'eps': err_eps,
            'theta': err_th,
            'q': err_q,
            'u_star': err_ustar
        }

# ==============================================================================
# 6. BENCHMARK DRIVER FUNCTION AT T_final = 1.0
# ==============================================================================
def run_benchmark_T1(k=1, mesh_list=[4, 8, 16, 32, 64], T_final=1.0):
    prob = ManufacturedProblem(alpha=0.5, zeta=0.1)

    print("\n" + "=" * 135)
    print(f"  BACKWARD EULER SPATIAL CONVERGENCE STUDY: DEGREE k = {k}, FINAL TIME T = {T_final}")
    print("=" * 135)
    print(f"{'N':>4} | {'Steps':>7} | {'||u - u_h||':>11} {'EOC':>5} | {'||ε - ε_h||':>11} {'EOC':>5} | {'||θ - θ_h||':>11} {'EOC':>5} | {'||q - q_h||':>11} {'EOC':>5} | {'||u - u*||':>11} {'EOC':>5} | {'Runtime':>8}")
    print("-" * 135)

    prev_h = None
    prev_err = {}

    for N in mesh_list:
        t_start = time.time()
        h = 1.0 / N
        dt = 0.5 * (h ** (k + 1))
        n_steps = max(1, int(np.ceil(T_final / dt)))
        dt = T_final / n_steps

        solver = FastBackwardEulerHDG(prob, k=k, N_elem=N)
        dim = solver.dim

        # Initial projections at t = 0
        norm_factor = 2.0 / (2 * np.arange(dim) + 1)
        th_curr = np.einsum('q, eq, iq -> ei', solver.basis.w_q, prob.theta_exact(solver.x_q_all, 0.0), solver.basis.phi_q) / norm_factor
        eps_curr = np.einsum('q, eq, iq -> ei', solver.basis.w_q, prob.eps_exact(solver.x_q_all, 0.0), solver.basis.phi_q) / norm_factor
        u_curr = np.einsum('q, eq, iq -> ei', solver.basis.w_q, prob.u_exact(solver.x_q_all, 0.0), solver.basis.phi_q) / norm_factor
        q_curr = np.einsum('q, eq, iq -> ei', solver.basis.w_q, prob.q_exact(solver.x_q_all, 0.0), solver.basis.phi_q) / norm_factor

        t = 0.0
        for _ in range(n_steps):
            t_next = t + dt
            q_curr, th_curr, eps_curr, u_curr = solver.solve_timestep(
                t_next, dt, q_curr, th_curr, eps_curr, u_curr
            )
            t = t_next

        u_star, _ = solver.postprocess(u_curr, eps_curr, th_curr, q_curr)
        errs = solver.compute_errors(T_final, q_curr, th_curr, eps_curr, u_curr, u_star)
        elapsed = time.time() - t_start

        if prev_h is not None:
            eoc_u = np.log(errs['u'] / prev_err['u']) / np.log(h / prev_h)
            eoc_eps = np.log(errs['eps'] / prev_err['eps']) / np.log(h / prev_h)
            eoc_th = np.log(errs['theta'] / prev_err['theta']) / np.log(h / prev_h)
            eoc_q = np.log(errs['q'] / prev_err['q']) / np.log(h / prev_h)
            eoc_ustar = np.log(errs['u_star'] / prev_err['u_star']) / np.log(h / prev_h)
            print(f"{N:4d} | {n_steps:7d} | {errs['u']:11.3e} {eoc_u:5.2f} | {errs['eps']:11.3e} {eoc_eps:5.2f} | {errs['theta']:11.3e} {eoc_th:5.2f} | {errs['q']:11.3e} {eoc_q:5.2f} | {errs['u_star']:11.3e} {eoc_ustar:5.2f} | {elapsed:7.2f}s")
        else:
            print(f"{N:4d} | {n_steps:7d} | {errs['u']:11.3e} {'--':>5} | {errs['eps']:11.3e} {'--':>5} | {errs['theta']:11.3e} {'--':>5} | {errs['q']:11.3e} {'--':>5} | {errs['u_star']:11.3e} {'--':>5} | {elapsed:7.2f}s")

        prev_h = h
        prev_err = errs

    print("=" * 135)

if __name__ == "__main__":
    # k = 1: Mesh levels N = 8, 16, 32, 64 (Total runtime: ~2 seconds)
    run_benchmark_T1(k=1, mesh_list=[4, 8, 16, 32, 64], T_final=1.0)

    # k = 2: Mesh levels N = 4, 8, 16, 32 (Total runtime: ~16 seconds)
    run_benchmark_T1(k=2, mesh_list=[4, 8, 16, 32,64], T_final=1.0)