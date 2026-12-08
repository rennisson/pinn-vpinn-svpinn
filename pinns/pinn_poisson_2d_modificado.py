# -*- coding: utf-8 -*-
"""
pinn_poisson_2d_modificado.py

Versao de pinn_poisson_2d.py adaptada para salvar snapshots intermediarios
da superficie aproximada em escala logaritmica (.npz) na ultima run de cada
arquitetura (cobrindo Adam + L-BFGS), mantendo todos os arquivos JSON originais.
"""
import os

import jax
import jax.numpy as jnp
from jax import config
import optax
import jaxopt

from scipy.stats import qmc
import numpy as np
import time
import json
from pathlib import Path

config.update("jax_enable_x64", True)
config.update("jax_default_matmul_precision", "highest")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# ==========================================
# 1. CARREGAMENTO DO GROUND TRUTH E PDE
# ==========================================
gt_file = "gt_poisson_2d.json"
if not os.path.exists(gt_file):
    raise FileNotFoundError(f"Arquivo '{gt_file}' não encontrado. Gere o Ground Truth primeiro.")

with open(gt_file, 'r') as f:
    gt_data = json.load(f)

X_mesh_gt = jnp.array(gt_data["X"])
Y_mesh_gt = jnp.array(gt_data["Y"])
U_true_gt = jnp.array(gt_data["U_true"])

xy_points_gt = jnp.stack([X_mesh_gt.ravel(), Y_mesh_gt.ravel()], axis=-1)
U_true_flat = U_true_gt.ravel()

print(f"Ground truth carregado. Shape da malha de avaliação: {X_mesh_gt.shape}")

def pde_rhs(x, y):
    return 2 * (x**4 * (3*y - 2) + x**3 * (4 - 6*y) + x**2 * (6*y**3 - 12*y**2 + 9*y - 2)
                - 6*x*(y - 1)**2 * y + (y - 1)**2 * y)

# ==========================================
# 2. DEFINIÇÕES GERAIS DA REDE E OTIMIZADOR
# ==========================================
activation_function = jax.nn.tanh
lr = 1e-3
epochs_adam = 5000
lbfgs_maxiter = 15000
eval_freq = 30
num_snapshots = 100        # quantidade aproximada de frames em escala logaritmica (alem do passo 0)
num_runs = 5
main_key = jax.random.PRNGKey(42)

# Passos de snapshot em escala logaritmica ao longo do treino total (Adam + L-BFGS)
total_steps = epochs_adam + lbfgs_maxiter
log_steps_total = np.unique(np.geomspace(1, total_steps, num_snapshots).astype(np.int64))
if log_steps_total[-1] != total_steps:
    log_steps_total = np.append(log_steps_total, total_steps)

adam_snap_steps = log_steps_total[log_steps_total <= epochs_adam]
adam_snap_set = set(adam_snap_steps.tolist())

lbfgs_eval_steps = np.arange(eval_freq, lbfgs_maxiter + 1, eval_freq, dtype=np.int64)
lbfgs_log_steps = log_steps_total[log_steps_total > epochs_adam] - epochs_adam
lbfgs_all_steps = np.union1d(lbfgs_eval_steps, lbfgs_log_steps)
lbfgs_step_deltas = jnp.array(np.diff(np.concatenate(([0], lbfgs_all_steps))), dtype=jnp.int32)
lbfgs_eval_mask = np.isin(lbfgs_all_steps, lbfgs_eval_steps)
lbfgs_snap_mask = np.isin(lbfgs_all_steps, lbfgs_log_steps)

snapshot_steps = np.concatenate(([0], log_steps_total))

N_f = 2000
N_g = 250

optimizer = optax.adam(lr, b1=0.9, b2=0.999, eps=1e-08)

@jax.jit
def forward(xy, params):
    x = xy
    *hidden, output = params
    for layer in hidden:
        x = activation_function(x @ layer['W'] + layer['B'])
    return x @ output['W'] + output['B']

def u_net(x, y, params):
    xy = jnp.array([[x, y]])
    return forward(xy, params)[0, 0]

def laplacian_u(x, y, params):
    u_xx = jax.grad(jax.grad(lambda x_: u_net(x_, y, params), 0), 0)(x)
    u_yy = jax.grad(jax.grad(lambda y_: u_net(x, y_, params), 0), 0)(y)
    return u_xx + u_yy

def du_dx(x, y, params): return jax.grad(lambda x_: u_net(x_, y, params), 0)(x)
def du_dy(x, y, params): return jax.grad(lambda y_: u_net(x, y_, params), 0)(y)

def loss_function_interior(params, xy_interior):
    def residual(xy):
        x, y = xy[0], xy[1]
        return (laplacian_u(x, y, params) - pde_rhs(x, y))**2
    return jnp.mean(jax.vmap(residual)(xy_interior))

def loss_bc_x0(params, xy): return jnp.mean(jax.vmap(lambda pt: du_dx(pt[0], pt[1], params)**2)(xy))
def loss_bc_x1(params, xy): return jnp.mean(jax.vmap(lambda pt: du_dx(pt[0], pt[1], params)**2)(xy))
def loss_bc_y0(params, xy): return jnp.mean(jax.vmap(lambda pt: u_net(pt[0], pt[1], params)**2)(xy))
def loss_bc_y1(params, xy): return jnp.mean(jax.vmap(lambda pt: du_dy(pt[0], pt[1], params)**2)(xy))


def compute_boundary_losses(params, xy_x0, xy_x1, xy_y0, xy_y1):
    return (
        loss_bc_x0(params, xy_x0),
        loss_bc_x1(params, xy_x1),
        loss_bc_y0(params, xy_y0),
        loss_bc_y1(params, xy_y1),
    )


def print_boundary_losses(params, xy_x0, xy_x1, xy_y0, xy_y1):
    loss_x0, loss_x1, loss_y0, loss_y1 = compute_boundary_losses(params, xy_x0, xy_x1, xy_y0, xy_y1)
    labels = ["x=0 (Neumann)", "x=1 (Neumann)", "y=0 (Dirichlet)", "y=1 (Neumann)"]
    losses = [loss_x0, loss_x1, loss_y0, loss_y1]
    print("  Perda residual por condicao de fronteira:")
    for label, val in zip(labels, losses):
        print(f"    {label:<18s}: {float(val):.6e}")


@jax.jit
def loss_function(params, xy_interior, xy_x0, xy_x1, xy_y0, xy_y1):
    return (loss_function_interior(params, xy_interior) +
            loss_bc_x0(params, xy_x0) + loss_bc_x1(params, xy_x1) +
            loss_bc_y0(params, xy_y0) + loss_bc_y1(params, xy_y1))

grad_loss = jax.jit(jax.grad(loss_function, 0))

@jax.jit
def update(opt_state, params, xy_interior, xy_x0, xy_x1, xy_y0, xy_y1):
    grads = grad_loss(params, xy_interior, xy_x0, xy_x1, xy_y0, xy_y1)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
    return opt_state, params

def generate_lhs_points(n_f, n_g):
    sampler_f = qmc.LatinHypercube(d=2)
    xy_interior = jnp.array(sampler_f.random(n=n_f), dtype=jnp.float64)

    sampler_g = qmc.LatinHypercube(d=1)
    y_x0 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_x0 = jnp.column_stack([jnp.zeros(n_g), y_x0])
    y_x1 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_x1 = jnp.column_stack([jnp.ones(n_g), y_x1])
    x_y0 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_y0 = jnp.column_stack([x_y0, jnp.zeros(n_g)])
    x_y1 = jnp.array(sampler_g.random(n=n_g), dtype=jnp.float64).flatten()
    xy_y1 = jnp.column_stack([x_y1, jnp.ones(n_g)])

    return xy_interior, xy_x0, xy_x1, xy_y0, xy_y1

# ==========================================
# 3. LOOP PRINCIPAL DE TREINAMENTO
# ==========================================
architectures = [
    [20, 20, 1], [60, 60, 1],
    [20, 20, 20, 1], [60, 60, 60, 1],
    [20, 20, 20, 20, 1], [60, 60, 60, 60, 1],
    [20, 20, 20, 20, 20, 1], [60, 60, 60, 60, 60, 1],
    [120, 120, 120, 120, 120, 1]
]

output_dir = Path("pinn_poisson_2d")
output_dir.mkdir(exist_ok=True)

for arch in architectures:
    width = [2] + arch
    arch_str = "_".join(map(str, width))

    print("\n" + "="*50)
    print(f"INICIANDO: ARQUITETURA {width} | {num_runs} EXECUÇÕES")
    print("="*50)

    acc_train_adam = 0.0
    acc_train_lbfgs = 0.0
    acc_eval_time = 0.0
    l2_errors = []

    all_loss_trajectories = []
    all_l2_error_trajectories = []
    all_interior_mse_trajectories = []
    all_bc_x0_trajectories = []
    all_bc_x1_trajectories = []
    all_bc_y0_trajectories = []
    all_bc_y1_trajectories = []

    all_adam_loss_trajectories = []
    all_adam_l2_error_trajectories = []
    all_adam_interior_mse_trajectories = []
    all_adam_bc_x0_trajectories = []
    all_adam_bc_x1_trajectories = []
    all_adam_bc_y0_trajectories = []
    all_adam_bc_y1_trajectories = []

    U_nn_final = None
    params_final_flat = None
    snapshots_u = None
    snapshots_loss = None
    snapshots_l2_err = None

    initializer = jax.nn.initializers.glorot_normal()
    dummy_key = jax.random.split(main_key, len(width) - 1)
    dummy_params = []
    for k, lin, lout in zip(dummy_key, width[:-1], width[1:]):
        dummy_params.append({'W': jnp.zeros((lin, lout), dtype=jnp.float64),
                             'B': jnp.zeros((1, lout), dtype=jnp.float64)})

    _, unflatten_fn = jax.flatten_util.ravel_pytree(dummy_params)

    @jax.jit
    def objective_lbfgs(p_flat, xy_interior, xy_x0, xy_x1, xy_y0, xy_y1):
        return loss_function(unflatten_fn(p_flat), xy_interior, xy_x0, xy_x1, xy_y0, xy_y1)

    lbfgs = jaxopt.LBFGS(fun=objective_lbfgs, maxiter=lbfgs_maxiter, history_size=200, tol=1e-12)

    @jax.jit
    def lbfgs_segment_with_trajectory(p_flat, xy_interior, xy_x0, xy_x1, xy_y0, xy_y1):
        init_state = lbfgs.init_state(p_flat, xy_interior=xy_interior, xy_x0=xy_x0,
                                      xy_x1=xy_x1, xy_y0=xy_y0, xy_y1=xy_y1)

        def block_fn(carry, n_steps):
            p, state = carry

            def inner_step(i, val):
                p_in, state_in = val
                p_out, state_out = lbfgs.update(p_in, state_in, xy_interior=xy_interior,
                                                xy_x0=xy_x0, xy_x1=xy_x1, xy_y0=xy_y0, xy_y1=xy_y1)
                return p_out, state_out

            p_next, state_next = jax.lax.fori_loop(0, n_steps, inner_step, (p, state))

            params_ = unflatten_fn(p_next)
            u_nn_mesh = forward(xy_points_gt, params_).reshape(X_mesh_gt.shape)
            l2_err = jnp.linalg.norm(u_nn_mesh - U_true_gt) / jnp.linalg.norm(U_true_gt)

            interior_mse = loss_function_interior(params_, xy_interior)
            bc_x0, bc_x1, bc_y0, bc_y1 = compute_boundary_losses(params_, xy_x0, xy_x1, xy_y0, xy_y1)

            return (p_next, state_next), (
                state_next.value, l2_err, interior_mse, bc_x0, bc_x1, bc_y0, bc_y1, u_nn_mesh
            )

        (p_final, state_final), (
            loss_traj, err_traj, interior_mse_traj, bc_x0_traj, bc_x1_traj, bc_y0_traj, bc_y1_traj, u_traj
        ) = jax.lax.scan(block_fn, (p_flat, init_state), xs=lbfgs_step_deltas)

        return (p_final, state_final, loss_traj, err_traj,
                interior_mse_traj, bc_x0_traj, bc_x1_traj, bc_y0_traj, bc_y1_traj, u_traj)

    # --- LOOP DE EXECUÇÕES (RUNS) ---
    for run in range(num_runs):
        print(f"\n--- Run {run+1}/{num_runs} ---")

        run_key = jax.random.fold_in(main_key, run)
        layer_keys = jax.random.split(run_key, len(width) - 1)
        params = []
        for k, lin, lout in zip(layer_keys, width[:-1], width[1:]):
            W = initializer(k, (lin, lout), jnp.float64)
            B = initializer(k, (1, lout), dtype=jnp.float64)
            params.append({'W': W, 'B': B})

        opt_state = optimizer.init(params)

        adam_loss_traj_run = []
        adam_l2_traj_run = []
        adam_interior_mse_traj_run = []
        adam_bc_x0_traj_run = []
        adam_bc_x1_traj_run = []
        adam_bc_y0_traj_run = []
        adam_bc_y1_traj_run = []

        # Snapshot inicial (passo 0, antes do Adam) para a ultima run
        if run == num_runs - 1:
            xy_int_0, x0_0, x1_0, y0_0, y1_0 = generate_lhs_points(N_f, N_g)
            u_nn_0 = np.asarray(forward(xy_points_gt, params).reshape(X_mesh_gt.shape))
            loss_0 = float(loss_function(params, xy_int_0, x0_0, x1_0, y0_0, y1_0))
            l2_err_0 = float(jnp.linalg.norm(u_nn_0 - U_true_gt) / jnp.linalg.norm(U_true_gt))
            adam_snap_u = [u_nn_0]
            adam_snap_loss = [loss_0]
            adam_snap_l2 = [l2_err_0]

        # 2. Treinamento Adam
        t_start_adam = time.perf_counter()
        for e in range(epochs_adam):
            xy_int, x0, x1, y0, y1 = generate_lhs_points(N_f, N_g)
            opt_state, params = update(opt_state, params, xy_int, x0, x1, y0, y1)
            step_num = e + 1

            need_eval = (step_num % eval_freq == 0)
            need_snap = (run == num_runs - 1) and (step_num in adam_snap_set)

            if need_eval or need_snap:
                u_nn_mesh = forward(xy_points_gt, params).reshape(X_mesh_gt.shape)
                l2_err_step = float(jnp.linalg.norm(u_nn_mesh - U_true_gt) / jnp.linalg.norm(U_true_gt))
                loss_step = float(loss_function(params, xy_int, x0, x1, y0, y1))

                if need_eval:
                    int_mse_step = loss_function_interior(params, xy_int)
                    bc_x0_step, bc_x1_step, bc_y0_step, bc_y1_step = compute_boundary_losses(
                        params, x0, x1, y0, y1
                    )
                    adam_loss_traj_run.append(loss_step)
                    adam_l2_traj_run.append(l2_err_step)
                    adam_interior_mse_traj_run.append(float(int_mse_step))
                    adam_bc_x0_traj_run.append(float(bc_x0_step))
                    adam_bc_x1_traj_run.append(float(bc_x1_step))
                    adam_bc_y0_traj_run.append(float(bc_y0_step))
                    adam_bc_y1_traj_run.append(float(bc_y1_step))

                if need_snap:
                    adam_snap_u.append(np.asarray(u_nn_mesh))
                    adam_snap_loss.append(loss_step)
                    adam_snap_l2.append(l2_err_step)

        t_adam = time.perf_counter() - t_start_adam
        acc_train_adam += t_adam

        xy_int, x0, x1, y0, y1 = generate_lhs_points(N_f, N_g)
        loss_adam = loss_function(params, xy_int, x0, x1, y0, y1).block_until_ready()
        print(f"Adam concluído em {t_adam:.2f}s | Loss: {loss_adam:.8e}")

        all_adam_loss_trajectories.append(np.asarray(adam_loss_traj_run))
        all_adam_l2_error_trajectories.append(np.asarray(adam_l2_traj_run))
        all_adam_interior_mse_trajectories.append(np.asarray(adam_interior_mse_traj_run))
        all_adam_bc_x0_trajectories.append(np.asarray(adam_bc_x0_traj_run))
        all_adam_bc_x1_trajectories.append(np.asarray(adam_bc_x1_traj_run))
        all_adam_bc_y0_trajectories.append(np.asarray(adam_bc_y0_traj_run))
        all_adam_bc_y1_trajectories.append(np.asarray(adam_bc_y1_traj_run))

        # 3. Refinamento L-BFGS
        params_flat, _ = jax.flatten_util.ravel_pytree(params)

        xy_int_lbfgs, x0_lbfgs, x1_lbfgs, y0_lbfgs, y1_lbfgs = generate_lhs_points(N_f, N_g)

        t_start_lbfgs = time.perf_counter()
        (params_flat, state, loss_traj_run, err_traj_run, interior_mse_traj_run,
         bc_x0_traj_run, bc_x1_traj_run, bc_y0_traj_run, bc_y1_traj_run,
         u_traj_run) = lbfgs_segment_with_trajectory(
            params_flat, xy_int_lbfgs, x0_lbfgs, x1_lbfgs, y0_lbfgs, y1_lbfgs
        )
        t_lbfgs = time.perf_counter() - t_start_lbfgs
        acc_train_lbfgs += t_lbfgs

        params = unflatten_fn(params_flat).copy()
        loss_lbfgs = loss_function(params, xy_int_lbfgs, x0_lbfgs, x1_lbfgs, y0_lbfgs, y1_lbfgs).block_until_ready()

        loss_traj_np = np.asarray(loss_traj_run)
        err_traj_np = np.asarray(err_traj_run)
        loss_trajectory_run = loss_traj_np[lbfgs_eval_mask]
        l2_error_trajectory_run = err_traj_np[lbfgs_eval_mask]
        interior_mse_trajectory_run = np.asarray(interior_mse_traj_run)[lbfgs_eval_mask]
        bc_x0_trajectory_run = np.asarray(bc_x0_traj_run)[lbfgs_eval_mask]
        bc_x1_trajectory_run = np.asarray(bc_x1_traj_run)[lbfgs_eval_mask]
        bc_y0_trajectory_run = np.asarray(bc_y0_traj_run)[lbfgs_eval_mask]
        bc_y1_trajectory_run = np.asarray(bc_y1_traj_run)[lbfgs_eval_mask]

        all_loss_trajectories.append(loss_trajectory_run)
        all_l2_error_trajectories.append(l2_error_trajectory_run)
        all_interior_mse_trajectories.append(interior_mse_trajectory_run)
        all_bc_x0_trajectories.append(bc_x0_trajectory_run)
        all_bc_x1_trajectories.append(bc_x1_trajectory_run)
        all_bc_y0_trajectories.append(bc_y0_trajectory_run)
        all_bc_y1_trajectories.append(bc_y1_trajectory_run)

        if run == num_runs - 1:
            snapshots_u = np.concatenate(
                [np.stack(adam_snap_u, axis=0), np.asarray(u_traj_run)[lbfgs_snap_mask]], axis=0
            )
            snapshots_loss = np.concatenate([np.asarray(adam_snap_loss), loss_traj_np[lbfgs_snap_mask]])
            snapshots_l2_err = np.concatenate([np.asarray(adam_snap_l2), err_traj_np[lbfgs_snap_mask]])

        print(f"L-BFGS concluído em {t_lbfgs:.2f}s | Loss: {loss_lbfgs:.8e}")
        print(f"  MSE residual do interior: {float(interior_mse_trajectory_run[-1]):.6e}")
        print_boundary_losses(params, x0_lbfgs, x1_lbfgs, y0_lbfgs, y1_lbfgs)

        # 4. Avaliação e Erro L2
        _ = forward(xy_points_gt, params).block_until_ready()

        t_start_eval = time.perf_counter()
        u_nn_flat = forward(xy_points_gt, params)
        u_nn = u_nn_flat.reshape(X_mesh_gt.shape)
        u_nn.block_until_ready()
        t_eval = time.perf_counter() - t_start_eval
        acc_eval_time += t_eval

        norma_erro = jnp.linalg.norm(u_nn - U_true_gt)
        norma_exata = jnp.linalg.norm(U_true_gt)
        rel_l2_error = float(norma_erro / norma_exata)
        l2_errors.append(rel_l2_error)
        print(f"Erro L2 Relativo (Run {run+1}): {rel_l2_error:.8e}")

        if run == num_runs - 1:
            U_nn_final = np.asarray(u_nn)
            params_final_flat = np.asarray(params_flat)

    # --- CÁLCULO DAS MÉDIAS E EXPORTAÇÃO ---
    avg_train_adam = float(acc_train_adam / num_runs)
    avg_train_lbfgs = float(acc_train_lbfgs / num_runs)
    avg_train_total = float(avg_train_adam + avg_train_lbfgs)
    avg_eval_time = float(acc_eval_time / num_runs)

    avg_rel_l2 = float(np.mean(l2_errors))
    median_rel_l2 = float(np.median(l2_errors))

    print("\n" + "-"*30)
    print(f"RESUMO DAS MÉDIAS ({num_runs} RUNS) - ARQUITETURA {width}")
    print(f"Erro L2 Relativo Médio: {avg_rel_l2:.8e}")
    print(f"Tempo Médio Treino Total: {avg_train_total:.3f}s")
    print("-" * 30)

    results = {
        'architecture': width,
        'num_hidden_layers': len(width) - 1,
        'epochs_adam': epochs_adam,
        'lbfgs_maxiter': lbfgs_maxiter,
        'num_runs_avg': num_runs,
        'error_relativo_medio': avg_rel_l2,
        'error_relativo_mediana': median_rel_l2,
        'time_training': avg_train_adam,
        'time_training_lbfgs': avg_train_total,
        'time_evaluation': avg_eval_time,
        'num_params': int(len(params_final_flat))
    }

    nome_arquivo = output_dir / f'dados_pinn_2d_{arch_str}.json'
    with open(nome_arquivo, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)

    points = {
        'x': X_mesh_gt.ravel().tolist(),
        'y': Y_mesh_gt.ravel().tolist(),
        'u_nn': U_nn_final.ravel().tolist(),
        'network_weights': params_final_flat.tolist()
    }

    nome_arquivo = output_dir / f'pontos_pinn_2d_{arch_str}.json'
    with open(nome_arquivo, 'w', encoding='utf-8') as f:
        json.dump(points, f, indent=4)

    all_loss_trajectories = np.stack(all_loss_trajectories, axis=0)
    all_l2_error_trajectories = np.stack(all_l2_error_trajectories, axis=0)
    all_interior_mse_trajectories = np.stack(all_interior_mse_trajectories, axis=0)
    all_bc_x0_trajectories = np.stack(all_bc_x0_trajectories, axis=0)
    all_bc_x1_trajectories = np.stack(all_bc_x1_trajectories, axis=0)
    all_bc_y0_trajectories = np.stack(all_bc_y0_trajectories, axis=0)
    all_bc_y1_trajectories = np.stack(all_bc_y1_trajectories, axis=0)

    all_adam_loss_trajectories = np.stack(all_adam_loss_trajectories, axis=0)
    all_adam_l2_error_trajectories = np.stack(all_adam_l2_error_trajectories, axis=0)
    all_adam_interior_mse_trajectories = np.stack(all_adam_interior_mse_trajectories, axis=0)
    all_adam_bc_x0_trajectories = np.stack(all_adam_bc_x0_trajectories, axis=0)
    all_adam_bc_x1_trajectories = np.stack(all_adam_bc_x1_trajectories, axis=0)
    all_adam_bc_y0_trajectories = np.stack(all_adam_bc_y0_trajectories, axis=0)
    all_adam_bc_y1_trajectories = np.stack(all_adam_bc_y1_trajectories, axis=0)

    training_curve = {
        'architecture': width,
        'method': 'PINN',
        'epochs_adam': epochs_adam,
        'lbfgs_maxiter': lbfgs_maxiter,
        'num_runs': num_runs,
        'steps_adam': list(range(eval_freq, epochs_adam + 1, eval_freq)),
        'l2_relative_error_per_run_adam': all_adam_l2_error_trajectories.tolist(),
        'loss_per_run_adam': all_adam_loss_trajectories.tolist(),
        'l2_relative_error_mean_adam': all_adam_l2_error_trajectories.mean(axis=0).tolist(),
        'l2_relative_error_std_adam': all_adam_l2_error_trajectories.std(axis=0).tolist(),
        'interior_loss_per_run_adam': all_adam_interior_mse_trajectories.tolist(),
        'interior_loss_mean_adam': all_adam_interior_mse_trajectories.mean(axis=0).tolist(),
        'interior_loss_std_adam': all_adam_interior_mse_trajectories.std(axis=0).tolist(),
        'bc_loss_x0_per_run_adam': all_adam_bc_x0_trajectories.tolist(),
        'bc_loss_x0_mean_adam': all_adam_bc_x0_trajectories.mean(axis=0).tolist(),
        'bc_loss_x0_std_adam': all_adam_bc_x0_trajectories.std(axis=0).tolist(),
        'bc_loss_x1_per_run_adam': all_adam_bc_x1_trajectories.tolist(),
        'bc_loss_x1_mean_adam': all_adam_bc_x1_trajectories.mean(axis=0).tolist(),
        'bc_loss_x1_std_adam': all_adam_bc_x1_trajectories.std(axis=0).tolist(),
        'bc_loss_y0_per_run_adam': all_adam_bc_y0_trajectories.tolist(),
        'bc_loss_y0_mean_adam': all_adam_bc_y0_trajectories.mean(axis=0).tolist(),
        'bc_loss_y0_std_adam': all_adam_bc_y0_trajectories.std(axis=0).tolist(),
        'bc_loss_y1_per_run_adam': all_adam_bc_y1_trajectories.tolist(),
        'bc_loss_y1_mean_adam': all_adam_bc_y1_trajectories.mean(axis=0).tolist(),
        'bc_loss_y1_std_adam': all_adam_bc_y1_trajectories.std(axis=0).tolist(),
        'steps': list(range(eval_freq, lbfgs_maxiter + 1, eval_freq)),
        'l2_relative_error_per_run': all_l2_error_trajectories.tolist(),
        'loss_per_run': all_loss_trajectories.tolist(),
        'l2_relative_error_mean': all_l2_error_trajectories.mean(axis=0).tolist(),
        'l2_relative_error_std': all_l2_error_trajectories.std(axis=0).tolist(),
        'interior_loss_per_run': all_interior_mse_trajectories.tolist(),
        'interior_loss_mean': all_interior_mse_trajectories.mean(axis=0).tolist(),
        'interior_loss_std': all_interior_mse_trajectories.std(axis=0).tolist(),
        'bc_loss_x0_per_run': all_bc_x0_trajectories.tolist(),
        'bc_loss_x0_mean': all_bc_x0_trajectories.mean(axis=0).tolist(),
        'bc_loss_x0_std': all_bc_x0_trajectories.std(axis=0).tolist(),
        'bc_loss_x1_per_run': all_bc_x1_trajectories.tolist(),
        'bc_loss_x1_mean': all_bc_x1_trajectories.mean(axis=0).tolist(),
        'bc_loss_x1_std': all_bc_x1_trajectories.std(axis=0).tolist(),
        'bc_loss_y0_per_run': all_bc_y0_trajectories.tolist(),
        'bc_loss_y0_mean': all_bc_y0_trajectories.mean(axis=0).tolist(),
        'bc_loss_y0_std': all_bc_y0_trajectories.std(axis=0).tolist(),
        'bc_loss_y1_per_run': all_bc_y1_trajectories.tolist(),
        'bc_loss_y1_mean': all_bc_y1_trajectories.mean(axis=0).tolist(),
        'bc_loss_y1_std': all_bc_y1_trajectories.std(axis=0).tolist(),
    }

    nome_arquivo = output_dir / f'curva_treino_pinn_2d_{arch_str}.json'
    with open(nome_arquivo, 'w', encoding='utf-8') as f:
        json.dump(training_curve, f, indent=4)

    nome_snapshots = output_dir / f'snapshots_pinn_2d_{arch_str}.npz'
    np.savez_compressed(
        nome_snapshots,
        x=np.asarray(X_mesh_gt),
        y=np.asarray(Y_mesh_gt),
        u_true=np.asarray(U_true_gt),
        steps=snapshot_steps,
        u_snapshots=snapshots_u,
        loss=snapshots_loss,
        l2_error=snapshots_l2_err,
    )

    print(f"Dados salvos como: {nome_arquivo}")
    print(f"Snapshots intermediários salvos como: {nome_snapshots}\n")
