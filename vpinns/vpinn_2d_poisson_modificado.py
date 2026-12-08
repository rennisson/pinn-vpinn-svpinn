# -*- coding: utf-8 -*-
"""
vpinn_2d_poisson_modificado.py

Versao de vpinn_2d_poisson.py adaptada para salvar snapshots intermediarios
da superficie aproximada em escala logaritmica (.npz) na ultima run de cada
arquitetura/metodo, mantendo todos os arquivos JSON originais.
"""
import jax
import jax.flatten_util
import jax.numpy as jnp
import jaxopt
import json
import numpy as np
import os
import time

from jax import random, config
from scipy.stats import qmc

from pathlib import Path

config.update("jax_enable_x64", True)
config.update("jax_default_matmul_precision", "highest")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

activation_function = jax.nn.tanh

K_TEST_FUNCTIONS = 12
Q_QUADRATURE = 60
N_G_BOUNDARY = 250  # pontos de colocacao por aresta (mesmo N_g de pinn_poisson_2d.py)
NUM_STEPS = 20000
EVAL_FREQ = 30
NUM_SNAPSHOTS = 100  # quantidade aproximada de frames em escala logaritmica (alem do passo 0)
NUM_RUNS = 5
HIDDEN_LAYER_CONFIGS = [2, 3, 4, 5]

NEURONS_PER_LAYER = [20, 60]
LEARNING_RATE = 1e-3
TAU_VPINN = 0.01

LBFGS_HISTORY_SIZE = 200
LBFGS_TOL = 1e-12

X_LEFT, X_RIGHT = 0.0, 1.0
Y_BOTTOM, Y_TOP = 0.0, 1.0

GT_JSON_PATH = "gt_poisson_2d.json"  # gerado por ground_truth_poisson_2d.py

# Passos de avaliacao da curva de treino (lineares) e snapshots (escala logaritmica)
EVAL_STEPS = np.arange(EVAL_FREQ, NUM_STEPS + 1, EVAL_FREQ, dtype=np.int64)
LOG_STEPS = np.unique(np.geomspace(1, NUM_STEPS, NUM_SNAPSHOTS).astype(np.int64))
if LOG_STEPS[-1] != NUM_STEPS:
    LOG_STEPS = np.append(LOG_STEPS, NUM_STEPS)

ALL_STEPS = np.union1d(EVAL_STEPS, LOG_STEPS)
STEP_DELTAS = jnp.array(np.diff(np.concatenate(([0], ALL_STEPS))), dtype=jnp.int32)
EVAL_MASK = np.isin(ALL_STEPS, EVAL_STEPS)
SNAP_MASK = np.isin(ALL_STEPS, LOG_STEPS)
SNAPSHOT_STEPS = np.concatenate(([0], LOG_STEPS))

main_key = random.PRNGKey(42)


# ==========================================
# 1. SOLUCAO EXATA E TERMO DE FORCAMENTO (Eq. 6/7 do TCC)
# ==========================================
def u_exact_fn(x, y):
    """u_exact(x, y) = x^2 (x-1)^2 y (y-1)^2."""
    return x ** 2 * (x - 1) ** 2 * y * (y - 1) ** 2


def make_force_term_2d(u_exact_fn):
    du_dx_exact = jax.grad(u_exact_fn, argnums=0)
    du_dy_exact = jax.grad(u_exact_fn, argnums=1)

    def f_fn(x, y):
        u_xx = jax.grad(du_dx_exact, argnums=0)(x, y)
        u_yy = jax.grad(du_dy_exact, argnums=1)(x, y)
        return u_xx + u_yy

    return f_fn, du_dx_exact, du_dy_exact


# ==========================================
# 2. FUNCOES TESTE DE LEGENDRE (eq. 4.20), PRODUTO TENSORIAL 2D
# ==========================================
def legendre_stack(xi, kmax):
    P0 = jnp.ones_like(xi)
    P1 = xi
    Ps = [P0, P1]
    for k in range(2, kmax + 1):
        Pk = ((2 * k - 1) * xi * Ps[-1] - (k - 1) * Ps[-2]) / k
        Ps.append(Pk)
    return jnp.stack(Ps)


def v_vector(xi, K):
    P = legendre_stack(xi, K + 1)
    return P[2:] - P[:-2]


def make_test_function_tables(xi_q, K):
    def v_and_vx(xi_scalar):
        v = v_vector(xi_scalar, K)
        dv_dxi = jax.jacfwd(lambda xx: v_vector(xx, K))(xi_scalar)
        return v, dv_dxi

    V, dV_dxi = jax.vmap(v_and_vx)(xi_q)
    Vx_phys = 2.0 * dV_dxi
    return V, Vx_phys


def build_2d_test_function_tables(V, Vx_phys, Q, K):
    V2D = jnp.einsum("qk,rl->qrkl", V, V)
    Vx2D = jnp.einsum("qk,rl->qrkl", Vx_phys, V)
    Vy2D = jnp.einsum("qk,rl->qrkl", V, Vx_phys)
    QQ, KK = Q * Q, K * K
    return (V2D.reshape(QQ, KK), Vx2D.reshape(QQ, KK), Vy2D.reshape(QQ, KK))


# ==========================================
# 3. QUADRATURA DE GAUSS-LEGENDRE MAPEADA PARA (0, 1), TENSORIAL 2D
# ==========================================
def gauss_legendre_quadrature_unit_interval(Q, dtype=jnp.float64):
    xi_q, w_q = np.polynomial.legendre.leggauss(Q)
    xi_q = jnp.asarray(xi_q, dtype=dtype)
    w_q = jnp.asarray(w_q, dtype=dtype)
    x_q = 0.5 * (xi_q + 1.0)
    w_q_phys = 0.5 * w_q
    return xi_q, x_q, w_q_phys


# ==========================================
# 4. REDE NEURAL (MLP) E DERIVADAS VIA AUTODIFF
# ==========================================
def init_mlp_params(key, widths, dtype=jnp.float64):
    initializer = jax.nn.initializers.glorot_normal()
    keys = random.split(key, len(widths) - 1)
    params = []
    for k, lin, lout in zip(keys, widths[:-1], widths[1:]):
        W = initializer(k, (lin, lout), dtype)
        B = initializer(k, (1, lout), dtype)
        params.append({"W": W, "B": B})
    return params


@jax.jit
def forward(xy, params):
    x = xy
    *hidden, output = params
    for layer in hidden:
        x = activation_function(x @ layer["W"] + layer["B"])
    return x @ output["W"] + output["B"]


def u_scalar(x, y, params):
    return forward(jnp.array([[x, y]]), params)[0, 0]


def u_x_scalar(x, y, params):
    return jax.grad(lambda x_: u_scalar(x_, y, params), argnums=0)(x)


def u_y_scalar(x, y, params):
    return jax.grad(lambda y_: u_scalar(x, y_, params), argnums=0)(y)


def laplacian_scalar(x, y, params):
    u_xx = jax.grad(lambda x_: u_x_scalar(x_, y, params), argnums=0)(x)
    u_yy = jax.grad(lambda y_: u_y_scalar(x, y_, params), argnums=0)(y)
    return u_xx + u_yy


# ==========================================
# 5. RESIDUOS/PERDAS (formulacao variacional 2D)
# ==========================================
def compute_F_2d(xy_quad_flat, W_flat, V2D_flat, f_fn):
    f_vals = jax.vmap(lambda pt: f_fn(pt[0], pt[1]))(xy_quad_flat)
    return jnp.einsum("q,q,qk->k", W_flat, f_vals, V2D_flat)


def compute_boundary_losses(params, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn):
    r_x0 = jax.vmap(lambda pt: u_x_scalar(pt[0], pt[1], params) - du_dx_exact(pt[0], pt[1]))(xy_x0)
    r_x1 = jax.vmap(lambda pt: u_x_scalar(pt[0], pt[1], params) - du_dx_exact(pt[0], pt[1]))(xy_x1)
    r_y0 = jax.vmap(lambda pt: u_scalar(pt[0], pt[1], params) - g_fn(pt[0]))(xy_y0)
    r_y1 = jax.vmap(lambda pt: u_y_scalar(pt[0], pt[1], params) - du_dy_exact(pt[0], pt[1]))(xy_y1)
    return (
        jnp.mean(r_x0 ** 2),
        jnp.mean(r_x1 ** 2),
        jnp.mean(r_y0 ** 2),
        jnp.mean(r_y1 ** 2),
    )


def boundary_loss(params, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn):
    loss_x0, loss_x1, loss_y0, loss_y1 = compute_boundary_losses(
        params, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn
    )
    return loss_x0 + loss_x1 + loss_y0 + loss_y1


def compute_R1(params, xy_quad_flat, W_flat, V2D_flat):
    lap_vals = jax.vmap(lambda pt: laplacian_scalar(pt[0], pt[1], params))(xy_quad_flat)
    return jnp.einsum("q,q,qk->k", W_flat, lap_vals, V2D_flat)


def compute_R2(params, xy_quad_flat, W_flat, Vx2D_flat, Vy2D_flat):
    ux_vals = jax.vmap(lambda pt: u_x_scalar(pt[0], pt[1], params))(xy_quad_flat)
    uy_vals = jax.vmap(lambda pt: u_y_scalar(pt[0], pt[1], params))(xy_quad_flat)
    return (-jnp.einsum("q,q,qk->k", W_flat, ux_vals, Vx2D_flat)
            - jnp.einsum("q,q,qk->k", W_flat, uy_vals, Vy2D_flat))


def vpinn_loss_R1(params, xy_quad_flat, W_flat, V2D_flat, F, tau,
                  xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn):
    R = compute_R1(params, xy_quad_flat, W_flat, V2D_flat)
    L_R = jnp.mean((R - F) ** 2)
    L_b = boundary_loss(params, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn)
    return L_R + tau * L_b


def vpinn_loss_R2(params, xy_quad_flat, W_flat, Vx2D_flat, Vy2D_flat, F, tau,
                  xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn):
    R = compute_R2(params, xy_quad_flat, W_flat, Vx2D_flat, Vy2D_flat)
    L_R = jnp.mean((R - F) ** 2)
    L_b = boundary_loss(params, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn)
    return L_R + tau * L_b


def print_boundary_losses(params, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn, L_R_value=None):
    loss_x0, loss_x1, loss_y0, loss_y1 = compute_boundary_losses(
        params, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn
    )
    labels = ["x=0 (Neumann)", "x=1 (Neumann)", "y=0 (Dirichlet)", "y=1 (Neumann)"]
    print("  Perda residual por condicao de fronteira:")
    for label, val in zip(labels, [loss_x0, loss_x1, loss_y0, loss_y1]):
        print(f"    {label:<18s}: {float(val):.6e}")

    if L_R_value is not None:
        print(f"    L_R (residuo interior, sem tau)      : {float(L_R_value):.6e}")


def generate_boundary_points(n_g, key):
    sub = int(jax.random.randint(key, (), 0, 2 ** 31 - 1))
    sampler_g = qmc.LatinHypercube(d=1, seed=sub)

    y_x0 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_x0 = jnp.column_stack([jnp.full(n_g, X_LEFT), y_x0])

    y_x1 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_x1 = jnp.column_stack([jnp.full(n_g, X_RIGHT), y_x1])

    x_y0 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_y0 = jnp.column_stack([x_y0, jnp.full(n_g, Y_BOTTOM)])

    x_y1 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_y1 = jnp.column_stack([x_y1, jnp.full(n_g, Y_TOP)])

    return xy_x0, xy_x1, xy_y0, xy_y1


# ==========================================
# 6. OTIMIZADOR L-BFGS (jaxopt.LBFGS)
# ==========================================
def train_lbfgs(params, loss_fn, interior_loss_fn, bc_losses_fn, num_steps, step_deltas,
                XY_test, U_test, mesh_shape,
                history_size=LBFGS_HISTORY_SIZE, tol=LBFGS_TOL):
    p_flat, unflatten_fn = jax.flatten_util.ravel_pytree(params)

    def objective(p_flat_):
        return loss_fn(unflatten_fn(p_flat_))

    lbfgs = jaxopt.LBFGS(fun=objective, maxiter=num_steps, history_size=history_size, tol=tol)

    def block_fn(carry, n_steps):
        p, state = carry

        def inner_step(_, val):
            p_in, state_in = val
            step = lbfgs.update(p_in, state_in)
            return step.params, step.state

        p_next, state_next = jax.lax.fori_loop(0, n_steps, inner_step, (p, state))

        params_ = unflatten_fn(p_next)
        U_nn = forward(XY_test, params_)
        l2_err = jnp.linalg.norm(U_nn - U_test) / jnp.linalg.norm(U_test)
        interior_mse = interior_loss_fn(params_)
        bc_x0, bc_x1, bc_y0, bc_y1 = bc_losses_fn(params_)
        return (p_next, state_next), (
            state_next.value, l2_err, interior_mse, bc_x0, bc_x1, bc_y0, bc_y1,
            U_nn.reshape(mesh_shape)
        )

    init_state = lbfgs.init_state(p_flat)
    run_fn = jax.jit(lambda p, s: jax.lax.scan(block_fn, (p, s), xs=step_deltas))
    (p_final, _), (
        loss_traj, err_traj, interior_mse_traj, bc_x0_traj, bc_x1_traj, bc_y0_traj, bc_y1_traj, u_traj
    ) = run_fn(p_flat, init_state)
    return (
        unflatten_fn(p_final),
        np.asarray(loss_traj),
        np.asarray(err_traj),
        np.asarray(interior_mse_traj),
        np.asarray(bc_x0_traj),
        np.asarray(bc_x1_traj),
        np.asarray(bc_y0_traj),
        np.asarray(bc_y1_traj),
        np.asarray(u_traj),
    )


# ==========================================
# 7. GROUND TRUTH (ground_truth_poisson_2d.py) E LOOP PRINCIPAL
# ==========================================
def load_ground_truth(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Ground truth '{path}' nao encontrado. Rode "
            f"ground_truth_poisson_2d.py antes deste script."
        )
    with open(path, "r", encoding="utf-8") as f_gt:
        gt_data = json.load(f_gt)
    X = jnp.asarray(gt_data["X"], dtype=jnp.float64)
    Y = jnp.asarray(gt_data["Y"], dtype=jnp.float64)
    U_true = jnp.asarray(gt_data["U_true"], dtype=jnp.float64)
    return X, Y, U_true


X_MESH_GT, Y_MESH_GT, U_TRUE_GT = load_ground_truth(GT_JSON_PATH)
XY_TEST = jnp.stack([X_MESH_GT.ravel(), Y_MESH_GT.ravel()], axis=-1)
U_TEST = U_TRUE_GT.ravel().reshape(-1, 1)

f_fn, du_dx_exact, du_dy_exact = make_force_term_2d(u_exact_fn)
g_fn = lambda x: u_exact_fn(x, jnp.asarray(Y_BOTTOM))

xi_q, x_q, w_q_phys = gauss_legendre_quadrature_unit_interval(Q_QUADRATURE)
V, Vx_phys = make_test_function_tables(xi_q, K_TEST_FUNCTIONS)
V2D_flat, Vx2D_flat, Vy2D_flat = build_2d_test_function_tables(
    V, Vx_phys, Q_QUADRATURE, K_TEST_FUNCTIONS
)
XY_QUAD_FLAT = jnp.stack(jnp.meshgrid(x_q, x_q, indexing="ij"), axis=-1).reshape(-1, 2)
W_FLAT = jnp.outer(w_q_phys, w_q_phys).reshape(-1)
F_2D = compute_F_2d(XY_QUAD_FLAT, W_FLAT, V2D_flat, f_fn)

for L in HIDDEN_LAYER_CONFIGS:
    for NEURONS in NEURONS_PER_LAYER:
        width = [2] + [NEURONS] * L + [1]

        for method_tag in ["R1", "R2"]:
            print("\n" + "=" * 20)
            print(f"PROBLEMA=poisson_2d | METODO={method_tag} | ARQ={width}")
            print("=" * 20)

            loss_trajectories, err_trajectories, l2_errors = [], [], []
            interior_mse_runs = []
            bc_x0_runs = []
            bc_x1_runs = []
            bc_y0_runs = []
            bc_y1_runs = []
            acc_train_time, acc_eval_time = 0.0, 0.0
            U_nn_final, params_final_flat = None, None
            snapshots_u, snapshots_loss, snapshots_l2_err = None, None, None

            for run in range(NUM_RUNS):
                run_key = random.fold_in(main_key, hash((method_tag, L, run)) % (2 ** 31))
                param_key, boundary_key = random.split(run_key)
                params = init_mlp_params(param_key, width)

                xy_x0, xy_x1, xy_y0, xy_y1 = generate_boundary_points(N_G_BOUNDARY, boundary_key)

                bc_losses_fn_run = lambda p: compute_boundary_losses(
                    p, xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn
                )

                if method_tag == "R1":
                    loss_fn_run = lambda p: vpinn_loss_R1(
                        p, XY_QUAD_FLAT, W_FLAT, V2D_flat, F_2D, TAU_VPINN,
                        xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn
                    )
                    interior_loss_fn_run = lambda p: jnp.mean(
                        (compute_R1(p, XY_QUAD_FLAT, W_FLAT, V2D_flat) - F_2D) ** 2
                    )
                else:
                    loss_fn_run = lambda p: vpinn_loss_R2(
                        p, XY_QUAD_FLAT, W_FLAT, Vx2D_flat, Vy2D_flat, F_2D, TAU_VPINN,
                        xy_x0, xy_x1, xy_y0, xy_y1, du_dx_exact, du_dy_exact, g_fn
                    )
                    interior_loss_fn_run = lambda p: jnp.mean(
                        (compute_R2(p, XY_QUAD_FLAT, W_FLAT, Vx2D_flat, Vy2D_flat) - F_2D) ** 2
                    )

                # Snapshot inicial (passo 0, antes do L-BFGS) para a ultima run
                if run == NUM_RUNS - 1:
                    u_nn_0 = np.asarray(forward(XY_TEST, params).reshape(X_MESH_GT.shape))
                    loss_0 = float(loss_fn_run(params))
                    l2_err_0 = float(jnp.linalg.norm(u_nn_0 - U_TRUE_GT) / jnp.linalg.norm(U_TRUE_GT))

                t0 = time.perf_counter()
                (params, loss_traj_all, err_traj_all, run_interior_mse_all,
                 run_bc_x0_all, run_bc_x1_all, run_bc_y0_all, run_bc_y1_all,
                 u_traj_all) = train_lbfgs(
                    params, loss_fn_run, interior_loss_fn_run, bc_losses_fn_run,
                    NUM_STEPS, STEP_DELTAS, XY_TEST, U_TEST, X_MESH_GT.shape
                )
                jax.block_until_ready(params)
                t_train = time.perf_counter() - t0
                acc_train_time += t_train

                loss_trajectories.append(loss_traj_all[EVAL_MASK])
                err_trajectories.append(err_traj_all[EVAL_MASK])
                interior_mse_runs.append(run_interior_mse_all[EVAL_MASK])
                bc_x0_runs.append(run_bc_x0_all[EVAL_MASK])
                bc_x1_runs.append(run_bc_x1_all[EVAL_MASK])
                bc_y0_runs.append(run_bc_y0_all[EVAL_MASK])
                bc_y1_runs.append(run_bc_y1_all[EVAL_MASK])

                if run == NUM_RUNS - 1:
                    snapshots_u = np.concatenate([u_nn_0[None, ...], u_traj_all[SNAP_MASK]], axis=0)
                    snapshots_loss = np.concatenate([[loss_0], loss_traj_all[SNAP_MASK]])
                    snapshots_l2_err = np.concatenate([[l2_err_0], err_traj_all[SNAP_MASK]])

                _ = forward(XY_TEST, params).block_until_ready()
                t0 = time.perf_counter()
                U_nn = forward(XY_TEST, params)
                U_nn.block_until_ready()
                acc_eval_time += time.perf_counter() - t0

                rel_l2 = float(jnp.linalg.norm(U_nn - U_TEST) / jnp.linalg.norm(U_TEST))
                l2_errors.append(rel_l2)
                L_R_final = run_interior_mse_all[EVAL_MASK][-1]

                print(f"Run {run + 1}/{NUM_RUNS}: erro L2 relativo = {rel_l2:.6e} "
                      f"(treino: {t_train:.2f}s)")
                print_boundary_losses(params, xy_x0, xy_x1, xy_y0, xy_y1,
                                      du_dx_exact, du_dy_exact, g_fn, L_R_final)

                if run == NUM_RUNS - 1:
                    U_nn_final = np.asarray(U_nn)
                    flat_params, _ = jax.flatten_util.ravel_pytree(params)
                    params_final_flat = np.asarray(flat_params)

            avg_rel_l2 = float(np.mean(l2_errors))
            median_rel_l2 = float(np.median(l2_errors))
            avg_train_time = acc_train_time / NUM_RUNS
            avg_eval_time = acc_eval_time / NUM_RUNS

            print(f"--- Erro L2 relativo medio: {avg_rel_l2:.6e} | "
                  f"mediana: {median_rel_l2:.6e} ---")

            arch_str = "_".join(map(str, width))
            tag = f"poisson_2d_{method_tag}_{arch_str}"

            output_dir = Path("vpinn_poisson_2d")
            output_dir.mkdir(exist_ok=True)

            nome_arquivo = output_dir / f"dados_vpinn_{tag}.json"
            results = {
                "architecture": width,
                "num_hidden_layers": L,
                "method": f"VPINN {method_tag[-2:]} - Legendre (L-BFGS)",
                "problem": "poisson_2d",
                "domain": [[X_LEFT, X_RIGHT], [Y_BOTTOM, Y_TOP]],
                "n_test_functions_per_axis": K_TEST_FUNCTIONS,
                "n_test_functions": K_TEST_FUNCTIONS ** 2,
                "n_quadrature_points_per_axis": Q_QUADRATURE,
                "n_quadrature_points": Q_QUADRATURE ** 2,
                "n_boundary_points": N_G_BOUNDARY,
                "tau": TAU_VPINN,
                "learning_rate": LEARNING_RATE,
                "num_iterations": NUM_STEPS,
                "num_runs_avg": NUM_RUNS,
                "error_relativo_medio": avg_rel_l2,
                "error_relativo_mediana": median_rel_l2,
                "time_training": avg_train_time,
                "time_evaluation": avg_eval_time,
                "num_params": int(params_final_flat.shape[0]),
            }
            with open(nome_arquivo, "w") as fjson:
                json.dump(results, fjson, indent=4)

            nome_arquivo = output_dir / f"pontos_vpinn_{tag}.json"
            points = {
                "x": np.asarray(X_MESH_GT).ravel().tolist(),
                "y": np.asarray(Y_MESH_GT).ravel().tolist(),
                "u_exact": np.asarray(U_TRUE_GT).ravel().tolist(),
                "u_nn": U_nn_final.ravel().tolist(),
                "network_weights": params_final_flat.tolist(),
            }
            with open(nome_arquivo, "w") as fjson:
                json.dump(points, fjson, indent=4)

            nome_arquivo = output_dir / f"curva_treino_vpinn_{tag}.json"
            loss_trajectories = np.stack(loss_trajectories, axis=0)
            err_trajectories = np.stack(err_trajectories, axis=0)
            all_interior_mse_trajectories = np.stack(interior_mse_runs, axis=0)
            all_bc_x0_trajectories = np.stack(bc_x0_runs, axis=0)
            all_bc_x1_trajectories = np.stack(bc_x1_runs, axis=0)
            all_bc_y0_trajectories = np.stack(bc_y0_runs, axis=0)
            all_bc_y1_trajectories = np.stack(bc_y1_runs, axis=0)

            training_curve = {
                "architecture": width,
                "method": f"VPINN {method_tag[-2:]} - Legendre (L-BFGS)",
                "problem": "poisson_2d",
                "num_iterations": NUM_STEPS,
                "num_runs": NUM_RUNS,
                "steps": list(range(EVAL_FREQ, NUM_STEPS + 1, EVAL_FREQ)),
                "l2_relative_error_per_run": err_trajectories.tolist(),
                "loss_per_run": loss_trajectories.tolist(),
                "l2_relative_error_mean": err_trajectories.mean(axis=0).tolist(),
                "l2_relative_error_std": err_trajectories.std(axis=0).tolist(),
                "interior_loss_per_run": all_interior_mse_trajectories.tolist(),
                "interior_loss_mean": all_interior_mse_trajectories.mean(axis=0).tolist(),
                "interior_loss_std": all_interior_mse_trajectories.std(axis=0).tolist(),
                "bc_loss_x0_per_run": all_bc_x0_trajectories.tolist(),
                "bc_loss_x0_mean": all_bc_x0_trajectories.mean(axis=0).tolist(),
                "bc_loss_x0_std": all_bc_x0_trajectories.std(axis=0).tolist(),
                "bc_loss_x1_per_run": all_bc_x1_trajectories.tolist(),
                "bc_loss_x1_mean": all_bc_x1_trajectories.mean(axis=0).tolist(),
                "bc_loss_x1_std": all_bc_x1_trajectories.std(axis=0).tolist(),
                "bc_loss_y0_per_run": all_bc_y0_trajectories.tolist(),
                "bc_loss_y0_mean": all_bc_y0_trajectories.mean(axis=0).tolist(),
                "bc_loss_y0_std": all_bc_y0_trajectories.std(axis=0).tolist(),
                "bc_loss_y1_per_run": all_bc_y1_trajectories.tolist(),
                "bc_loss_y1_mean": all_bc_y1_trajectories.mean(axis=0).tolist(),
                "bc_loss_y1_std": all_bc_y1_trajectories.std(axis=0).tolist(),
            }
            with open(nome_arquivo, "w") as fjson:
                json.dump(training_curve, fjson, indent=4)

            nome_snapshots = output_dir / f"snapshots_vpinn_{tag}.npz"
            np.savez_compressed(
                nome_snapshots,
                x=np.asarray(X_MESH_GT),
                y=np.asarray(Y_MESH_GT),
                u_true=np.asarray(U_TRUE_GT),
                steps=SNAPSHOT_STEPS,
                u_snapshots=snapshots_u,
                loss=snapshots_loss,
                l2_error=snapshots_l2_err,
            )

            print(f"Dados salvos para tag={tag}")
            print(f"Snapshots intermediários salvos como: {nome_snapshots}")

print("\nConcluido. Todos os arquivos JSON e NPZ foram salvos em vpinn_poisson_2d/.")
