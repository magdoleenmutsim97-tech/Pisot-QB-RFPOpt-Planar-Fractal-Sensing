"""
Reproducible Benchmark Suite for:
"Diophantine Quasi-Brillouin Riesz-Kernel Sensing and Beurling-Calibrated Sparse
Recovery on Planar Pisot Self-Similar Measures with Dense Rotations"

Author: Magdoleen Mutseam Mudawi
Affiliation: Department of Mathematics, Sudan International University
ORCID: https://orcid.org/0009-0002-7409-9835
"""

import time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t
import matplotlib.pyplot as plt


def exp_neg_i(phase):
    """Evaluates exp(-i * phase) accurately for real phase arrays."""
    return np.cos(phase) - 1j * np.sin(phase)


def build_complex_pisot_ifs(poly_coeffs, k_l_pairs, weights):
    """
    Constructs a 4-branch symmetric planar complex Pisot IFS on C:
        phi_j(z) = lambda * z + c_j,   lambda = theta^(-1),
    where theta is a cubic unit complex Pisot root of poly_coeffs.
    """
    roots = np.roots(poly_coeffs)
    idx_pisot = np.where((np.abs(roots) > 1.0) & (np.imag(roots) > 1e-6))[0][0]
    theta = roots[idx_pisot]
    idx_real = np.where(np.abs(np.imag(roots)) < 1e-8)[0][0]
    alpha_gal = float(np.real(roots[idx_real]))

    lam = 1.0 / theta
    a1 = k_l_pairs[0][0] * (lam ** k_l_pairs[0][1])
    a2 = k_l_pairs[1][0] * (lam ** k_l_pairs[1][1])
    shifts = np.array([a1, -a1, a2, -a2], dtype=np.complex128)

    p = np.array(weights, dtype=np.float64)
    p = p / np.sum(p)

    c_max = float(np.max(np.abs(shifts)))
    r_inv = c_max / (1.0 - abs(lam))
    r_child = abs(lam) * r_inv
    min_center_dist = min(
        abs(shifts[u] - shifts[v]) for u in range(4) for v in range(u + 1, 4)
    )
    ssc_gap = float(min_center_dist - 2.0 * r_child)

    s_hausdorff = float(np.log(4.0) / np.log(abs(theta)))
    p_max = float(np.max(p))
    eps_bias = max(0.0, p_max * (abs(theta) ** s_hausdorff) - 1.0)
    s_beurling_bound = float(s_hausdorff - np.log(1.0 + eps_bias) / np.log(abs(theta)))

    return {
        "theta": theta,
        "lam": lam,
        "alpha_gal": alpha_gal,
        "rho_gal": abs(alpha_gal),
        "shifts": shifts,
        "p": p,
        "q": 4,
        "dim_H": s_hausdorff,
        "dim_B_bound": s_beurling_bound,
        "ssc_gap": ssc_gap,
    }


def generate_tree_leaves_2d(ifs, n):
    """Generates depth-n planar leaf centers d_sigma in C and measure weights p_sigma."""
    lam = ifs["lam"]
    shifts = ifs["shifts"]
    p = ifs["p"]

    d = np.array([0.0 + 0.0j], dtype=np.complex128)
    w = np.array([1.0], dtype=np.float64)
    for k in range(n):
        step_shifts = (lam ** k) * shifts
        d = (d[:, None] + step_shifts[None, :]).ravel()
        w = (w[:, None] * p[None, :]).ravel()
    return d, w


def fractal_fourier_mask_2d(ifs, zeta_complex, k_trunc=28):
    """Evaluates the infinite rotational Riesz product F(mu)(zeta) (Eq. 7)."""
    zeta = np.asarray(zeta_complex, dtype=np.complex128)
    lam_conj = np.conj(ifs["lam"])
    shifts_conj = np.conj(ifs["shifts"])
    p = ifs["p"]

    prod_val = np.ones(zeta.shape, dtype=np.complex128)
    for k in range(k_trunc):
        zk = (lam_conj ** k) * zeta
        phase = np.real(zk[..., None] * shifts_conj)
        prod_val *= np.sum(exp_neg_i(phase) * p, axis=-1)
    return prod_val


def riesz_kernel_2d(ifs, n, delta_xi):
    """Evaluates the exact O(n q) planar tree Riesz kernel R_n^(2D)(Delta_xi) (Theorem 3.2)."""
    dxi = np.asarray(delta_xi, dtype=np.complex128)
    lam = ifs["lam"]
    shifts = ifs["shifts"]

    rk = np.ones(dxi.shape, dtype=np.complex128)
    for k in range(n):
        lk_conj = np.conj((lam ** k) * shifts)
        phase = np.real(dxi[..., None] * lk_conj)
        rk *= np.mean(exp_neg_i(phase), axis=-1)
    return rk


def compute_qbz_radius(ifs, delta_target=0.55):
    """Computes maximal isotropic Quasi-Brillouin radius R_QBZ for energy floor delta_target."""
    angles = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    radii = np.linspace(0.05, 3.8, 240)
    r_safe = 0.1
    for r in radii:
        z_ring = r * np.exp(1j * angles)
        m2 = np.abs(fractal_fourier_mask_2d(ifs, z_ring)) ** 2
        if np.min(m2) >= delta_target:
            r_safe = float(r)
        else:
            break
    return r_safe


def design_pisot_qb_rfpopt(
    ifs,
    n,
    m,
    delta_base=0.52,
    m_pool=2048,
    k_swap=3,
    t_lse=40,
    gamma_mask=0.04,
    tau=110.0,
    seed=42,
):
    """Algorithm 1: Two-Stage Planar Beurling-Calibrated Pisot-QB-RFPOpt Spectrum Design."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    theta_conj_n = np.conj(ifs["theta"]) ** n

    ratio_b = ifs["dim_B_bound"] / ifs["dim_H"]
    delta_cal = min(0.72, delta_base + 0.16 * (1.0 - ratio_b))
    r_qbz = compute_qbz_radius(ifs, delta_target=delta_cal)

    idx = np.arange(1, m_pool + 1, dtype=np.float64)
    r_pool = r_qbz * np.sqrt(
        (idx - 0.5 + 0.25 * rng.uniform(-1.0, 1.0, m_pool)).clip(1e-4, m_pool) / m_pool
    )
    phi_golden = np.pi * (3.0 - np.sqrt(5.0))
    ang_pool = idx * phi_golden + rng.uniform(-0.03, 0.03, m_pool)
    zeta_pool = r_pool * np.exp(1j * ang_pool)
    xi_pool = theta_conj_n * zeta_pool

    w_pool = np.abs(fractal_fourier_mask_2d(ifs, zeta_pool)) ** 2

    sel = np.zeros(m, dtype=int)
    in_sel = np.zeros(m_pool, dtype=bool)
    i1 = int(np.argmax(w_pool))
    sel[0] = i1
    in_sel[i1] = True

    p_acc = np.abs(riesz_kernel_2d(ifs, n, xi_pool - xi_pool[i1])) ** 2

    for t in range(1, m):
        scores = 2.0 * p_acc - gamma_mask * w_pool
        scores[in_sel] = np.inf
        it = int(np.argmin(scores))
        sel[t] = it
        in_sel[it] = True
        p_acc += np.abs(riesz_kernel_2d(ifs, n, xi_pool - xi_pool[it])) ** 2

    for _ in range(k_swap):
        improved = False
        for j in range(m):
            old_idx = sel[j]
            k_old = np.abs(riesz_kernel_2d(ifs, n, xi_pool - xi_pool[old_idx])) ** 2
            p_minus = p_acc - k_old
            cur_obj = 2.0 * p_minus[old_idx] - gamma_mask * w_pool[old_idx]

            cand_scores = 2.0 * p_minus - gamma_mask * w_pool
            in_sel[old_idx] = False
            cand_scores[in_sel] = np.inf
            u_star = int(np.argmin(cand_scores))

            if cand_scores[u_star] < cur_obj - 1e-9:
                sel[j] = u_star
                in_sel[u_star] = True
                p_acc = p_minus + np.abs(riesz_kernel_2d(ifs, n, xi_pool - xi_pool[u_star])) ** 2
                improved = True
            else:
                in_sel[old_idx] = True
        if not improved:
            break

    xi_stage1 = xi_pool[sel].copy()
    if t_lse <= 0:
        return xi_stage1, time.perf_counter() - t0, r_qbz

    if n <= 4:
        d_leaves, _ = generate_tree_leaves_2d(ifs, n)
        diff_mat = d_leaves[:, None] - d_leaves[None, :]
        iu, ju = np.triu_indices(len(d_leaves), k=1)
        lags = diff_mat[iu, ju]
        if len(lags) > 3600:
            mag_l = np.abs(lags)
            order = np.argsort(mag_l)
            finest_idx = order[:1800]
            rest_idx = rng.choice(order[1800:], size=1800, replace=False)
            lags = lags[np.concatenate([finest_idx, rest_idx])]
    else:
        d_full, _ = generate_tree_leaves_2d(ifs, n)
        lags_list = []
        for base_idx in range(0, min(len(d_full), 1536), 4):
            for a in range(4):
                for b_idx in range(a + 1, 4):
                    lags_list.append(d_full[base_idx + a] - d_full[base_idx + b_idx])
        idx_a = rng.integers(0, len(d_full), size=1800)
        idx_b = rng.integers(0, len(d_full), size=1800)
        valid = idx_a != idx_b
        lags_list.extend(list(d_full[idx_a[valid]] - d_full[idx_b[valid]]))
        lags = np.array(lags_list[:3000], dtype=np.complex128)

    scale_complex = theta_conj_n * r_qbz
    l_eff = lags * np.conj(scale_complex)
    lx = np.real(l_eff)
    ly = np.imag(l_eff)

    u0 = xi_stage1 / scale_complex
    z0_vec = np.concatenate([np.real(u0), np.imag(u0)])

    def lse_obj_and_grad(z_vec):
        ux = z_vec[:m]
        uy = z_vec[m:]
        phase = ux[:, None] * lx[None, :] + uy[:, None] * ly[None, :]
        c_mat = np.cos(phase)
        s_mat = np.sin(phase)
        rc = np.mean(c_mat, axis=0)
        rs = np.mean(s_mat, axis=0)
        c_lags = rc ** 2 + rs ** 2

        max_c = np.max(c_lags)
        exp_c = np.exp(tau * (c_lags - max_c))
        sum_exp = np.sum(exp_c)
        lse_val = max_c + np.log(sum_exp) / tau
        mean_val = np.mean(c_lags)

        rad2 = ux ** 2 + uy ** 2
        excess = np.maximum(0.0, rad2 - 1.0)
        pen_val = 4.0 * np.sum(excess ** 2)

        obj = 0.72 * lse_val + 0.28 * mean_val + pen_val

        w_grad = 0.72 * (exp_c / sum_exp) + (0.28 / len(c_lags))
        dc_dphase = (2.0 / m) * (-rc[None, :] * s_mat + rs[None, :] * c_mat) * w_grad[None, :]
        grad_ux = np.sum(dc_dphase * lx[None, :], axis=1) + 16.0 * excess * ux
        grad_uy = np.sum(dc_dphase * ly[None, :], axis=1) + 16.0 * excess * uy
        return obj, np.concatenate([grad_ux, grad_uy])

    res = minimize(
        lse_obj_and_grad,
        z0_vec,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": t_lse, "ftol": 1e-7},
    )
    u_opt = res.x[:m] + 1j * res.x[m:]
    mags = np.abs(u_opt)
    over = mags > 1.0
    u_opt[over] /= mags[over]

    xi_final = scale_complex * u_opt
    return xi_final, time.perf_counter() - t0, r_qbz


def design_baselines_2d(ifs, n, m, seed=100, include_dopt=True):
    """Generates reference 2D baseline frequency designs."""
    rng = np.random.default_rng(seed)
    theta_conj_n = np.conj(ifs["theta"]) ** n

    r_wide = 5.6
    zw_list = []
    while len(zw_list) < m:
        zx_w = rng.uniform(-r_wide, r_wide, 4 * m)
        zy_w = rng.uniform(-r_wide, r_wide, 4 * m)
        zw = zx_w + 1j * zy_w
        zw_list.extend(list(zw[np.abs(zw) <= r_wide]))
    xi_wide = theta_conj_n * np.array(zw_list[:m], dtype=np.complex128)

    accepted = []
    while len(accepted) < m:
        zx = rng.uniform(-4.8, 4.8, 4 * m)
        zy = rng.uniform(-4.8, 4.8, 4 * m)
        zc = zx + 1j * zy
        zc = zc[np.abs(zc) <= 4.8]
        m2 = np.abs(fractal_fourier_mask_2d(ifs, zc)) ** 2
        accepted.extend(list(zc[m2 >= 0.15]))
    xi_za = theta_conj_n * np.array(accepted[:m], dtype=np.complex128)

    ang_pisot = -np.angle(ifs["theta"])
    dirs = [np.exp(1j * ang_pisot), np.exp(2j * ang_pisot)]
    m_half = m // 2
    t1 = np.linspace(-3.6, 3.6, m_half)
    t2 = np.linspace(-3.6, 3.6, m - m_half)
    xi_radon = theta_conj_n * np.concatenate([t1 * dirs[0], t2 * dirs[1]])

    out = {
        "Zero-Avoiding 2D Random": xi_za,
        "Wideband 2D Uniform": xi_wide,
        "Singular-Ray Radon": xi_radon,
    }

    if include_dopt:
        g1d = np.linspace(-4.2, 4.2, 36)
        gx, gy = np.meshgrid(g1d, g1d)
        z_cand = (gx + 1j * gy).ravel()
        xi_cand = theta_conj_n * z_cand
        d_sub, _ = generate_tree_leaves_2d(ifs, min(n, 4))
        mask_cand = fractal_fourier_mask_2d(ifs, z_cand)
        v_cand = (
            mask_cand[:, None]
            * exp_neg_i(np.real(xi_cand[:, None] * np.conj(d_sub[None, :])))
            / np.sqrt(m)
        )

        n_sub = v_cand.shape[1]
        h_inv = (1.0 / 1e-6) * np.eye(n_sub, dtype=np.complex128)
        used = np.zeros(len(z_cand), dtype=bool)
        sel_d = []
        for _ in range(m):
            hv = v_cand @ h_inv
            gains = np.real(np.sum(hv * np.conj(v_cand), axis=1))
            gains[used] = -np.inf
            best = int(np.argmax(gains))
            used[best] = True
            sel_d.append(best)
            v = v_cand[best : best + 1, :]
            hv_b = h_inv @ v.conj().T
            denom = 1.0 + np.real((v @ hv_b)[0, 0])
            h_inv = h_inv - (hv_b @ hv_b.conj().T) / denom
        out["2D Classical D-Optimal"] = xi_cand[np.array(sel_d)]

    return out


def build_sensing_operators(ifs, n, xi_set, d_leaves=None, p_leaves=None):
    """Constructs exact factorized operators Phi = D_F * A * W_p^(1/2) (Eq. 9)."""
    if d_leaves is None or p_leaves is None:
        d_leaves, p_leaves = generate_tree_leaves_2d(ifs, n)
    m = len(xi_set)
    zeta = (np.conj(ifs["lam"]) ** n) * xi_set
    mask = fractal_fourier_mask_2d(ifs, zeta)

    phase = np.real(xi_set[:, None] * np.conj(d_leaves[None, :]))
    a_mat = exp_neg_i(phase) / np.sqrt(m)
    b_mat = mask[:, None] * a_mat
    phi_mat = b_mat * np.sqrt(p_leaves)[None, :]
    return a_mat, b_mat, phi_mat, mask, d_leaves, p_leaves


def evaluate_spectral_geometry(a_mat, b_mat, mask):
    """Computes mask energy bounds, noise inflation factor, mutual coherence, and kappa_2(B)."""
    m2 = np.abs(mask) ** 2
    min_m2 = float(np.min(m2))
    mean_m2 = float(np.mean(m2))
    noise_infl = float(np.mean(1.0 / np.maximum(m2, 1e-12)))

    gram = np.abs(a_mat.conj().T @ a_mat)
    np.fill_diagonal(gram, 0.0)
    coh = float(np.max(gram))

    svals = np.linalg.svd(b_mat, compute_uv=False)
    cond_b = float(svals[0] / max(svals[-1], 1e-14))
    return min_m2, mean_m2, noise_infl, coh, cond_b


def solve_omp(phi_mat, y, s_target):
    """Orthogonal Matching Pursuit (OMP) solver."""
    _, n_cols = phi_mat.shape
    col_norms = np.linalg.norm(phi_mat, axis=0) + 1e-15
    phi_n = phi_mat / col_norms[None, :]
    r = y.copy()
    support = []
    used = np.zeros(n_cols, dtype=bool)

    for _ in range(s_target):
        corr = np.abs(phi_n.conj().T @ r)
        corr[used] = -1.0
        j = int(np.argmax(corr))
        used[j] = True
        support.append(j)
        phi_s = phi_mat[:, support]
        x_s, _, _, _ = np.linalg.lstsq(phi_s, y, rcond=1e-10)
        r = y - phi_s @ x_s

    x_hat = np.zeros(n_cols, dtype=np.complex128)
    x_hat[support] = x_s
    return x_hat


def solve_fista_lasso(b_mat, p_leaves, y, sigma_eta, max_iter=180):
    """Column-equilibrated FISTA solver for convex l1 LASSO / BPDN."""
    _, n_cols = b_mat.shape
    col_norms = np.linalg.norm(b_mat, axis=0) + 1e-12
    b_tilde = b_mat / col_norms[None, :]
    l_lip = float(np.linalg.norm(b_tilde, ord=2) ** 2) + 1e-8

    lam_l1 = 1.15 * sigma_eta * np.sqrt(2.0 * np.log(n_cols))
    u = np.zeros(n_cols, dtype=np.complex128)
    z = u.copy()
    t_k = 1.0

    for _ in range(max_iter):
        grad = b_tilde.conj().T @ (b_tilde @ z - y)
        v = z - grad / l_lip
        mag = np.abs(v)
        thresh = lam_l1 / l_lip
        u_next = np.where(mag > thresh, (1.0 - thresh / np.maximum(mag, 1e-15)) * v, 0.0 + 0.0j)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k ** 2))
        z = u_next + ((t_k - 1.0) / t_next) * (u_next - u)
        u = u_next
        t_k = t_next

    return (u / col_norms) / np.sqrt(p_leaves)


def solve_htg_admm(b_mat, p_leaves, y, mask, s_target, sigma_eta):
    """Mask-whitened Hybrid Tree-Greedy + Log-Sum Proximal Pursuit with BLUE debiasing."""
    m, n_cols = b_mat.shape
    inv_mask = 1.0 / np.where(np.abs(mask) > 1e-4, mask, 1e-4)
    y_w = inv_mask * y
    a_est = inv_mask[:, None] * b_mat

    m2 = np.sum(np.abs(b_mat) ** 2, axis=0) + 1e-12
    b_norm = b_mat / np.sqrt(m2)[None, :]
    kappa = 1.05

    u = np.zeros(n_cols, dtype=np.complex128)
    r_w = y_w.copy()
    support = np.array([], dtype=int)

    for _ in range(20):
        proxy = 0.55 * (a_est.conj().T @ r_w) + 0.45 * (b_norm.conj().T @ (mask * r_w))
        k_cand = min(n_cols, max(2 * s_target, 34))
        cand = np.argpartition(np.abs(proxy), -k_cand)[-k_cand:]
        omega = np.union1d(support, cand)

        b_om = b_mat[:, omega]
        gram = b_om.conj().T @ b_om + 1e-9 * np.eye(len(omega))
        b_sub = np.linalg.solve(gram, b_om.conj().T @ y)

        nu_k = max(sigma_eta * 0.85, np.linalg.norm(y - b_om @ b_sub) / np.sqrt(max(m, 1)) * 0.35)
        lam_thr = max(1.90 * nu_k, 1e-5)
        mag = np.abs(b_sub) * np.sqrt(m2[omega])
        disc = (mag - kappa) ** 2 - 4.0 * (lam_thr - kappa * mag)
        shrink = np.where(
            (mag > 1e-12) & (disc > 0),
            0.5 * ((mag - kappa) + np.sqrt(np.maximum(disc, 0.0))) / np.maximum(mag, 1e-15),
            0.0,
        )
        b_shrunk = b_sub * np.clip(shrink, 0.0, 1.0)

        if len(omega) > s_target:
            top_local = np.argpartition(np.abs(b_shrunk) * np.sqrt(m2[omega]), -s_target)[-s_target:]
            support = omega[top_local]
        else:
            support = omega

        b_s = b_mat[:, support]
        u_s, _, _, _ = np.linalg.lstsq(b_s, y, rcond=None)
        u.fill(0.0)
        u[support] = u_s
        r_w = inv_mask * (y - b_s @ u_s)
        if np.linalg.norm(y - b_s @ u_s) < 0.88 * np.sqrt(m) * sigma_eta:
            break

    return u / np.sqrt(p_leaves)


def sample_multiscale_support(rng_obj, n_total, s_num):
    """Generates multiscale sparse support (50% fine sibling pairs + 50% scattered leaves)."""
    n_pairs = s_num // 4
    parents = rng_obj.choice(n_total // 4, size=n_pairs, replace=False)
    sib_idx = []
    for p_id in parents:
        ch = rng_obj.choice(4, size=2, replace=False)
        sib_idx.extend([4 * p_id + ch[0], 4 * p_id + ch[1]])
    rem_pool = np.setdiff1d(np.arange(n_total), np.array(sib_idx, dtype=int))
    scat_idx = rng_obj.choice(rem_pool, size=s_num - len(sib_idx), replace=False)
    return np.concatenate([np.array(sib_idx, dtype=int), scat_idx])


def save_publication_figures(fig1_data, ifs_unif, ifs_bias):
    """Generates 300-DPI publication Figures 1 and 2."""
    fig1, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)

    d6, _ = generate_tree_leaves_2d(ifs_unif, 6)
    axes[0].scatter(np.real(d6), np.imag(d6), s=1.6, c="#1b6ca8", alpha=0.75)
    axes[0].set_title(r"Planar Complex Pisot Attractor ($\mathrm{dim}_H = 1.2089$)", fontsize=10.5)
    axes[0].set_xlabel(r"$\mathrm{Re}(z)$")
    axes[0].set_ylabel(r"$\mathrm{Im}(z)$")
    axes[0].axis("equal")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    grid_1d = np.linspace(-5.5, 5.5, 160)
    gx, gy = np.meshgrid(grid_1d, grid_1d)
    gz = gx + 1j * gy
    m2 = np.abs(fractal_fourier_mask_2d(ifs_unif, gz, k_trunc=22)) ** 2
    im = axes[1].contourf(gx, gy, m2, levels=24, cmap="viridis")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label=r"$|\mathcal{F}(\mu)(\zeta)|^2$")

    r_qbz = fig1_data["r_qbz"]
    circ = plt.Circle(
        (0, 0), r_qbz, color="white", fill=False, linestyle="--", linewidth=1.8, label="Quasi-Brillouin Disk"
    )
    axes[1].add_patch(circ)
    z_sel = (np.conj(ifs_unif["lam"]) ** 4) * fig1_data["xi_prop"]
    axes[1].scatter(
        np.real(z_sel), np.imag(z_sel), c="#ff5722", edgecolors="white", s=24, zorder=5, label="Pisot-QB-RFPOpt"
    )
    axes[1].set_title("2D Fourier Mask Zeros & Quasi-Brillouin Spectrum", fontsize=10.5)
    axes[1].set_xlabel(r"$\mathrm{Re}(\zeta)$")
    axes[1].set_ylabel(r"$\mathrm{Im}(\zeta)$")
    axes[1].legend(loc="upper right", fontsize=7.5)

    short_names = [
        "Proposed\nQB-RFPOpt",
        "Zero-Avoid\n2D Rand",
        "Wideband\n2D Unif",
        "Singular-Ray\nRadon",
        "2D Classical\nD-Optimal",
    ]
    x_pos = np.arange(len(short_names))
    htg_raw = fig1_data["htg"]
    omp_raw = fig1_data["omp"]
    cap = 1.30
    htg_vals = [min(v, cap) for v in htg_raw]
    omp_vals = [min(v, cap) for v in omp_raw]
    w = 0.36
    axes[2].bar(x_pos - w / 2, htg_vals, width=w, color="#1b9e77", label="HTG-ADMM")
    axes[2].bar(x_pos + w / 2, omp_vals, width=w, color="#7570b3", label="Greedy OMP")
    for idx_b, val in enumerate(htg_raw):
        if val > cap:
            axes[2].text(
                idx_b - w / 2,
                cap + 0.02,
                f"↑{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#b2182b",
                fontweight="bold",
            )
    axes[2].set_ylim(0, cap + 0.16)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(short_names, fontsize=8)
    axes[2].set_ylabel(r"Mean Relative $L^2(\mu)$ Error")
    axes[2].set_title(r"30-Trial Planar Recovery ($N=256, m=58, s=20$)", fontsize=10.5)
    axes[2].legend(fontsize=8.5)
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35)

    fig1.tight_layout()
    fig1.savefig("paper3_pisot_attractor_and_qbz.png", dpi=300)
    plt.close(fig1)

    m_grid = [44, 52, 58, 66, 74, 82]
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    for idx_reg, (title_r, ifs_r) in enumerate(
        [
            (r"Uniform Complex Pisot ($\mathrm{dim}_B \leq \mathrm{dim}_H = 1.2089$)", ifs_unif),
            (r"Biased Complex Pisot ($\mathrm{dim}_B \leq 0.6772 < \mathrm{dim}_H$)", ifs_bias),
        ]
    ):
        d_l, p_l = generate_tree_leaves_2d(ifs_r, 4)
        n_leaves = len(d_l)
        curve_prop, curve_za, curve_wide = [], [], []
        for m_val in m_grid:
            xi_p, _, _ = design_pisot_qb_rfpopt(ifs_r, 4, m_val, t_lse=25, seed=42)
            ep, ez, ew = [], [], []
            for tr in range(15):
                rng_t = np.random.default_rng(7000 + tr)
                supp = sample_multiscale_support(rng_t, n_leaves, 20)
                amps = rng_t.uniform(0.65, 1.35, size=20) * np.exp(1j * rng_t.uniform(0, 2 * np.pi, size=20))
                xt = np.zeros(n_leaves, dtype=np.complex128)
                xt[supp] = amps
                xt /= np.linalg.norm(xt)
                sig_e = np.sum(p_l * (np.abs(xt) ** 2)) / m_val
                sig_n = np.sqrt(sig_e * (10.0 ** (-25.0 / 10.0)))
                nu = (rng_t.standard_normal(m_val) + 1j * rng_t.standard_normal(m_val)) / np.sqrt(2.0)

                b_tr = design_baselines_2d(ifs_r, 4, m_val, seed=7500 + tr, include_dopt=False)
                for xi_cur, lst in [
                    (xi_p, ep),
                    (b_tr["Zero-Avoiding 2D Random"], ez),
                    (b_tr["Wideband 2D Uniform"], ew),
                ]:
                    _, b_c, phi_c, mask_c, _, _ = build_sensing_operators(ifs_r, 4, xi_cur, d_l, p_l)
                    yc = phi_c @ xt + sig_n * nu
                    xh = solve_htg_admm(b_c, p_l, yc, mask_c, 20, sig_n)
                    lst.append(float(np.linalg.norm(xh - xt)))
            curve_prop.append(np.mean(ep))
            curve_za.append(np.mean(ez))
            curve_wide.append(np.mean(ew))

        ax = axes2[idx_reg]
        ax.semilogy(m_grid, curve_prop, "o-", color="#1b9e77", linewidth=2, label="Proposed Pisot-QB-RFPOpt")
        ax.semilogy(m_grid, curve_za, "s--", color="#d95f02", linewidth=1.8, label="Zero-Avoiding 2D Random")
        ax.semilogy(m_grid, curve_wide, "^:", color="#e7298a", linewidth=1.8, label="Wideband 2D Uniform")
        ax.set_title(title_r, fontsize=10.5)
        ax.set_xlabel("Number of 2D Fourier Measurements $m$")
        ax.set_ylabel(r"Mean Relative $L^2(\mu)$ Error")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)

    fig2.tight_layout()
    fig2.savefig("paper3_beurling_phase_transition.png", dpi=300)
    plt.close(fig2)


def run_benchmark_suite():
    """Executes all experiments reproducing Tables 1-4 and Figures 1-2 of the manuscript."""
    ifs_reg1 = build_complex_pisot_ifs([1, 1, 10, 1], [(2, 1), (6, 2)], [0.25, 0.25, 0.25, 0.25])
    ifs_reg2 = build_complex_pisot_ifs([1, 1, 10, 1], [(2, 1), (6, 2)], [0.46, 0.24, 0.18, 0.12])
    ifs_reg3 = build_complex_pisot_ifs([1, -1, 7, -1], [(2, 1), (5, 2)], [0.25, 0.25, 0.25, 0.25])

    regimes = [
        ("Exp. 1: Uniform Pisot (X^3+X^2+10X+1)", ifs_reg1),
        ("Exp. 2: Biased Pisot (dim_B < dim_H)", ifs_reg2),
        ("Exp. 3: Alt. Pisot (X^3-X^2+7X-1)", ifs_reg3),
    ]

    print("=== Diophantine Trace Decay Verification (Theorem 3.1a) ===")
    theta = ifs_reg1["theta"]
    for k_shift in [1, 2, 3, 4]:
        dist_z = abs(2.0 * np.real(theta ** k_shift) - np.round(2.0 * np.real(theta ** k_shift)))
        print(f"k={k_shift}: dist(2 Re(theta^k), Z) = {dist_z:.6e} | rho_gal^k = {ifs_reg1['rho_gal']**k_shift:.6e}")

    print("\n=== TABLE 1: Planar Spectral Geometry (N=256, m=64) ===")
    for name, ifs in regimes:
        d_l, p_l = generate_tree_leaves_2d(ifs, 4)
        xi_prop, t_des, r_qbz = design_pisot_qb_rfpopt(ifs, 4, 64, seed=42)
        a_m, b_m, _, mask, _, _ = build_sensing_operators(ifs, 4, xi_prop, d_l, p_l)
        gp = evaluate_spectral_geometry(a_m, b_m, mask)
        print(f"\n[{name}] (R_QBZ = {r_qbz:.3f}, design_time = {t_des:.3f}s)")
        print(f"  Proposed Pisot-QB-RFPOpt : min|F|^2={gp[0]:.4f}, mean|F|^2={gp[1]:.4f}, Infl={gp[2]:.3f}, coh={gp[3]:.4f}, cond={gp[4]:.3f}")

        za_list, wb_list = [], []
        for s_draw in range(20):
            bd = design_baselines_2d(ifs, 4, 64, seed=100 + s_draw, include_dopt=False)
            az, bz, _, mz, _, _ = build_sensing_operators(ifs, 4, bd["Zero-Avoiding 2D Random"], d_l, p_l)
            za_list.append(evaluate_spectral_geometry(az, bz, mz))
            aw, bw, _, mw, _, _ = build_sensing_operators(ifs, 4, bd["Wideband 2D Uniform"], d_l, p_l)
            wb_list.append(evaluate_spectral_geometry(aw, bw, mw))
        zm, wm = np.mean(za_list, axis=0), np.mean(wb_list, axis=0)
        print(f"  Zero-Avoiding 2D (Mean)  : min|F|^2={zm[0]:.4f}, mean|F|^2={zm[1]:.4f}, Infl={zm[2]:.3f}, coh={zm[3]:.4f}, cond={zm[4]:.3f}")
        print(f"  Wideband 2D Unif (Mean)  : min|F|^2={wm[0]:.4f}, mean|F|^2={wm[1]:.4f}, Infl={wm[2]:.3f}, coh={wm[3]:.4f}, cond={wm[4]:.3f}")

        b0 = design_baselines_2d(ifs, 4, 64, seed=100, include_dopt=True)
        for bname in ["Singular-Ray Radon", "2D Classical D-Optimal"]:
            ab, bb, _, mb, _, _ = build_sensing_operators(ifs, 4, b0[bname], d_l, p_l)
            gb = evaluate_spectral_geometry(ab, bb, mb)
            print(f"  {bname:<24}: min|F|^2={gb[0]:.4f}, mean|F|^2={gb[1]:.4f}, Infl={gb[2]:.3f}, coh={gb[3]:.4f}, cond={gb[4]:.3f}")

    print("\n=== TABLE 2: 30-Trial Paired 2D Sparse Recovery (N=256, m=58, s=20, SNR=25 dB) ===")
    n_rec, m_rec, s_rec, n_trials = 4, 58, 20, 30
    t_crit = student_t.ppf(0.975, df=n_trials - 1)
    fig1_data = {}

    for name, ifs in regimes:
        d_l, p_l = generate_tree_leaves_2d(ifs, n_rec)
        n_leaves = len(d_l)
        xi_prop, t_des, r_qbz = design_pisot_qb_rfpopt(ifs, n_rec, m_rec, seed=42)
        base_fixed = design_baselines_2d(ifs, n_rec, m_rec, seed=2026, include_dopt=True)

        methods = [
            "Proposed Pisot-QB-RFPOpt",
            "Zero-Avoiding 2D Random",
            "Wideband 2D Uniform",
            "Singular-Ray Radon",
            "2D Classical D-Optimal",
        ]
        errs_htg = {k: [] for k in methods}
        errs_l1 = {k: [] for k in methods}
        errs_omp = {k: [] for k in methods}
        conds_s = {k: [] for k in methods}

        for tr in range(n_trials):
            rng_tr = np.random.default_rng(5000 + tr)
            supp = sample_multiscale_support(rng_tr, n_leaves, s_rec)
            amps = rng_tr.uniform(0.65, 1.35, size=s_rec) * np.exp(1j * rng_tr.uniform(0, 2 * np.pi, size=s_rec))
            x_true = np.zeros(n_leaves, dtype=np.complex128)
            x_true[supp] = amps
            x_true /= np.linalg.norm(x_true)

            sig_energy = np.sum(p_l * (np.abs(x_true) ** 2)) / m_rec
            sigma_eta = np.sqrt(sig_energy * (10.0 ** (-25.0 / 10.0)))
            noise_unit = (rng_tr.standard_normal(m_rec) + 1j * rng_tr.standard_normal(m_rec)) / np.sqrt(2.0)

            base_tr = design_baselines_2d(ifs, n_rec, m_rec, seed=8000 + tr, include_dopt=False)
            xi_map = {
                "Proposed Pisot-QB-RFPOpt": xi_prop,
                "Zero-Avoiding 2D Random": base_tr["Zero-Avoiding 2D Random"],
                "Wideband 2D Uniform": base_tr["Wideband 2D Uniform"],
                "Singular-Ray Radon": base_fixed["Singular-Ray Radon"],
                "2D Classical D-Optimal": base_fixed["2D Classical D-Optimal"],
            }

            for mname in methods:
                _, b_m, phi_m, mask_m, _, _ = build_sensing_operators(ifs, n_rec, xi_map[mname], d_l, p_l)
                y = phi_m @ x_true + sigma_eta * noise_unit
                sv_s = np.linalg.svd(phi_m[:, supp], compute_uv=False)
                conds_s[mname].append(float(sv_s[0] / max(sv_s[-1], 1e-14)))

                errs_htg[mname].append(float(np.linalg.norm(solve_htg_admm(b_m, p_l, y, mask_m, s_rec, sigma_eta) - x_true)))
                errs_l1[mname].append(float(np.linalg.norm(solve_fista_lasso(b_m, p_l, y, sigma_eta) - x_true)))
                errs_omp[mname].append(float(np.linalg.norm(solve_omp(phi_m, y, s_rec) - x_true)))

        print(f"\n[{name}] (Design time: {t_des:.3f}s)")
        prop_arr = np.array(errs_htg["Proposed Pisot-QB-RFPOpt"])
        for mname in methods:
            arr_h = np.array(errs_htg[mname])
            if mname == "Proposed Pisot-QB-RFPOpt":
                ci_str = "---"
            else:
                diff = arr_h - prop_arr
                se = np.std(diff, ddof=1) / np.sqrt(n_trials)
                ci_str = f"[{np.mean(diff) - t_crit*se:+.4f}, {np.mean(diff) + t_crit*se:+.4f}]"
            print(
                f"  {mname:<25} | med_k2={np.median(conds_s[mname]):6.3f} | HTG={np.mean(arr_h):8.5f} | "
                f"CI={ci_str:<19} | LASSO={np.mean(errs_l1[mname]):7.5f} | OMP={np.mean(errs_omp[mname]):7.5f}"
            )

        if "Exp. 1" in name:
            fig1_data = {
                "ifs": ifs,
                "xi_prop": xi_prop,
                "r_qbz": r_qbz,
                "methods": methods,
                "htg": [float(np.mean(errs_htg[k])) for k in methods],
                "omp": [float(np.mean(errs_omp[k])) for k in methods],
            }

    print("\n=== TABLE 3: Large-Scale O(n q) Planar Scalability (10 Paired Trials) ===")
    for n_sc, m_sc, s_sc, pool_sc, lse_sc in [(5, 132, 36, 1536, 20), (6, 300, 75, 2048, 25)]:
        d_l, p_l = generate_tree_leaves_2d(ifs_reg1, n_sc)
        n_total = len(d_l)
        xi_prop, t_sc, _ = design_pisot_qb_rfpopt(
            ifs_reg1, n_sc, m_sc, m_pool=pool_sc, k_swap=2, t_lse=lse_sc, seed=42
        )

        sc_methods = ["Proposed Pisot-QB-RFPOpt", "Zero-Avoiding 2D Random", "Wideband 2D Uniform"]
        sc_errs = {k: [] for k in sc_methods}
        sc_k2 = {k: [] for k in sc_methods}

        for tr in range(10):
            rng_tr = np.random.default_rng(9100 + tr)
            supp = sample_multiscale_support(rng_tr, n_total, s_sc)
            amps = rng_tr.uniform(0.65, 1.35, size=s_sc) * np.exp(1j * rng_tr.uniform(0, 2 * np.pi, size=s_sc))
            x_true = np.zeros(n_total, dtype=np.complex128)
            x_true[supp] = amps
            x_true /= np.linalg.norm(x_true)

            sig_energy = np.sum(p_l * (np.abs(x_true) ** 2)) / m_sc
            sigma_eta = np.sqrt(sig_energy * (10.0 ** (-25.0 / 10.0)))
            noise_unit = (rng_tr.standard_normal(m_sc) + 1j * rng_tr.standard_normal(m_sc)) / np.sqrt(2.0)

            base_tr = design_baselines_2d(ifs_reg1, n_sc, m_sc, seed=9500 + tr, include_dopt=False)
            xmap = {
                "Proposed Pisot-QB-RFPOpt": xi_prop,
                "Zero-Avoiding 2D Random": base_tr["Zero-Avoiding 2D Random"],
                "Wideband 2D Uniform": base_tr["Wideband 2D Uniform"],
            }
            for mname in sc_methods:
                _, b_m, phi_m, mask_m, _, _ = build_sensing_operators(ifs_reg1, n_sc, xmap[mname], d_l, p_l)
                y = phi_m @ x_true + sigma_eta * noise_unit
                sv_s = np.linalg.svd(phi_m[:, supp], compute_uv=False)
                sc_k2[mname].append(float(sv_s[0] / max(sv_s[-1], 1e-14)))
                xh = solve_htg_admm(b_m, p_l, y, mask_m, s_sc, sigma_eta)
                sc_errs[mname].append(float(np.linalg.norm(xh - x_true)))

        print(f"\nScale N={n_total} (n={n_sc}, m={m_sc}, s={s_sc}) | Design Time = {t_sc:.4f}s")
        for mname in sc_methods:
            print(f"  {mname:<25} | med_k2={np.median(sc_k2[mname]):6.3f} | HTG_Mean_Err={np.mean(sc_errs[mname]):8.5f}")

    print("\n=== TABLE 4: 30-Trial Component Ablation on Biased Planar Pisot (N=256, m=58, s=20) ===")
    d_ab, p_ab = generate_tree_leaves_2d(ifs_reg2, 4)
    xi_full, _, r_cal = design_pisot_qb_rfpopt(ifs_reg2, 4, 58, seed=42)
    xi_stg1, _, _ = design_pisot_qb_rfpopt(ifs_reg2, 4, 58, t_lse=0, seed=42)
    xi_uncal, _, r_uncal = design_pisot_qb_rfpopt(ifs_reg2, 4, 58, delta_base=0.18, seed=42)

    ab_variants = {
        "Full Beurling-Calibrated QB-RFPOpt": xi_full,
        "Stage 1 Only (2D Riesz Exchange)": xi_stg1,
        "Uncalibrated QBZ (Ignoring dim_B Drop)": xi_uncal,
    }
    all_keys = list(ab_variants.keys()) + ["QBZ 2D Uniform Random (No Opt.)"]
    ab_htg = {k: [] for k in all_keys}
    ab_omp = {k: [] for k in all_keys}
    ab_k2 = {k: [] for k in all_keys}
    ab_coh = {}

    for k, xi_v in ab_variants.items():
        av, bv, _, mv, _, _ = build_sensing_operators(ifs_reg2, 4, xi_v, d_ab, p_ab)
        ab_coh[k] = evaluate_spectral_geometry(av, bv, mv)[3]

    qbz_rand_cohs = []
    theta_conj_4 = np.conj(ifs_reg2["theta"]) ** 4
    for tr in range(30):
        rng_tr = np.random.default_rng(5000 + tr)
        supp = sample_multiscale_support(rng_tr, len(d_ab), 20)
        amps = rng_tr.uniform(0.65, 1.35, size=20) * np.exp(1j * rng_tr.uniform(0, 2 * np.pi, size=20))
        xt = np.zeros(len(d_ab), dtype=np.complex128)
        xt[supp] = amps
        xt /= np.linalg.norm(xt)
        sig_e = np.sum(p_ab * (np.abs(xt) ** 2)) / 58
        sig_n = np.sqrt(sig_e * (10.0 ** (-25.0 / 10.0)))
        nu = (rng_tr.standard_normal(58) + 1j * rng_tr.standard_normal(58)) / np.sqrt(2.0)

        rng_q = np.random.default_rng(6200 + tr)
        rq = r_cal * np.sqrt(rng_q.uniform(0, 1, 58))
        aq = rng_q.uniform(0, 2 * np.pi, 58)
        xi_qrand = theta_conj_4 * rq * np.exp(1j * aq)
        aq_m, bq_m, _, mq, _, _ = build_sensing_operators(ifs_reg2, 4, xi_qrand, d_ab, p_ab)
        qbz_rand_cohs.append(evaluate_spectral_geometry(aq_m, bq_m, mq)[3])

        run_dict = dict(ab_variants)
        run_dict["QBZ 2D Uniform Random (No Opt.)"] = xi_qrand
        for k, xi_v in run_dict.items():
            _, bv, phiv, mv, _, _ = build_sensing_operators(ifs_reg2, 4, xi_v, d_ab, p_ab)
            yv = phiv @ xt + sig_n * nu
            sv = np.linalg.svd(phiv[:, supp], compute_uv=False)
            ab_k2[k].append(float(sv[0] / max(sv[-1], 1e-14)))
            ab_htg[k].append(float(np.linalg.norm(solve_htg_admm(bv, p_ab, yv, mv, 20, sig_n) - xt)))
            ab_omp[k].append(float(np.linalg.norm(solve_omp(phiv, yv, 20) - xt)))

    ab_coh["QBZ 2D Uniform Random (No Opt.)"] = float(np.mean(qbz_rand_cohs))
    print(f"(Calibrated R_QBZ = {r_cal:.3f} vs Uncalibrated R_QBZ = {r_uncal:.3f})")
    for k in all_keys:
        print(
            f"  {k:<38} | coh={ab_coh[k]:.4f} | med_k2={np.median(ab_k2[k]):6.3f} | "
            f"HTG={np.mean(ab_htg[k]):7.5f} | OMP={np.mean(ab_omp[k]):7.5f}"
        )

    save_publication_figures(fig1_data, ifs_reg1, ifs_reg2)
    print("\nSaved 300-DPI figures: paper3_pisot_attractor_and_qbz.png, paper3_beurling_phase_transition.png")


if __name__ == "__main__":
    run_benchmark_suite()
