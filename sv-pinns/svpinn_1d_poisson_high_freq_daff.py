# -*- coding: utf-8 -*-
"""
Amostra das funções de teste para as SV-PINNs em dominios de hipercubo (0,1)^d.

As funçoes de teste sao realizacoes do processo Whittle-Matern process

    Phi(xi, x) = tau * sum_k (1 + lambda_k)^{-1/2} w_k(xi) phi_k(x)

aproximado sobre o grid Omega = (0,1)^d pela solução da SPDE discretizada

    (1 - Delta_h)^{1/2} Phi^(h) = tau * W

via DST-1 (Transformada de Seno Discreta do Tipo 1)

Experimento 1 (Sec. 6.1): Equação de Poisson 1D multi-escala de alta frequência (Eq. 6.3)
    u_xx(x) = -4 * pi^2 * sin(2 * pi * x) - 0.1 * (a * pi)^2 * sin(a * pi * x),  x in (0, 1)
    u(0) = u(1) = 0
com solução exata:
    u(x) = sin(2 * pi * x) + 0.1 * sin(a * pi * x)
"""
import jax
import jax.flatten_util
import jax.numpy as jnp
import jaxopt
import json
import numpy as np
import os
import sys
import time

from jax import random, config
from pathlib import Path

config.update("jax_enable_x64", True)
config.update("jax_default_matmul_precision", "highest")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

activation_function = jax.nn.tanh

# Parâmetro de frequência da EDP (Eq. 6.3)
a = 1

architectures = [
    [264, 264, 1],
    [264, 264, 264, 1],
    [512, 512, 1],
    [512, 512, 512, 1]
]

n_colloc = 1024            # pontos de colocação = grid da DST-I (Table A.8, caso 1D)
N_test_functions = 25000   # numero de funcoes teste amostradas (Table A.8, caso 1D)
num_runs = 5              # repeticoes do protocolo experimental
lbfgs_maxiter = 5000       # SV-PINNs treinadas por L-BFGS por 5,000 passos (Sec. 6)
tau = 0.1                  # escala fixa de Phi; o equilibrio dos termos da perda e feito via lambda
eval_freq = 20


def u(x, a=a):
    """Solucao exata da EDP (Eq. 6.3)"""
    return jnp.sin(2.0 * jnp.pi * x) + 0.1 * jnp.sin(a * jnp.pi * x)


def rhs(x, a=a):
    """Define o lado direito da equação (Eq. 6.3)"""
    return (
        -4.0 * (jnp.pi ** 2) * jnp.sin(2.0 * jnp.pi * x)
        - 0.1 * ((a * jnp.pi) ** 2) * jnp.sin(a * jnp.pi * x)
    )


# ==========================================
# 1. CONFIGURAÇÕES DO DOMÍNIO E GROUND TRUTH
# ==========================================
x_lower = 0.0
x_upper = 1.0

# Carrega o Ground Truth gerado por fem/ground_truth_poisson_1d_high_freq.py
gt_filename = f"gt_poisson_1d_high_freq_a{a}.json"
gt_candidates = [
    Path(gt_filename),
    Path(__file__).resolve().parent / gt_filename
]
gt_path = next((p for p in gt_candidates if p.exists()), None)

if gt_path is None:
    fem_dir = str(Path(__file__).resolve().parent.parent / "fem")
    if fem_dir not in sys.path:
        sys.path.insert(0, fem_dir)
    from ground_truth_poisson_1d_high_freq import generate_analytical_solution

    gt_path = Path(gt_filename)
    generate_analytical_solution(a=a, filename=str(gt_path))

with open(gt_path, "r", encoding="utf-8") as f_in:
    gt_data = json.load(f_in)

# Assegurar que os arrays estão no formato de coluna, como esperado pela SV-PINN
X_test = jnp.array(gt_data["X"]).reshape(-1, 1)
Y_test = jnp.array(gt_data["U_true"]).reshape(-1, 1)

print(f"Ground truth '{gt_path}' carregado (a = {a}) com {X_test.shape[0]} pontos.")


# ==========================================
# 1. DST-I (orthonormal, self-inverse)
# ==========================================
def dst1_matrix(n, dtype=jnp.float64):
    """
    Matriz ortonormal DST-I (n x n), S @ S == I (self-inverse).

    Matriz para 1-dimensão. Consequencia da separabilidade da DST-1.
    Conseguimos usar a mesma matriz e aplicá-la eixo por eixo, ajustando assim
    os custos computacionais desta implementação para niveis razoáveis.

    Parametros
    --------
    n: numero de pontos de colocação

    Retorna
    --------
    S: matrix DST-I (n x n)
    """
    h = 1.0 / (n + 1)
    idx = jnp.arange(1, n + 1, dtype=dtype)
    S = jnp.sqrt(2 * h) * jnp.sin(jnp.pi * jnp.outer(idx, idx) * h)
    return S


def dst1_nd(u, S):
    """
    Aplica a DST ortonormal e d-dimensional em um tensor u, um eixo por vez.
    (autofunções do Laplaciano de Dirichlet em (0,1)^d
    sao produtos de seno em 1 dimensao, pela equacao 4.2)
    """
    out = u
    for axis in range(u.ndim):
        out = jnp.moveaxis(jnp.tensordot(S, out, axes=([1], [axis])), 0, axis)
    return out


# ==========================================
# 2. Discretised eigenvalues of the Dirichlet Laplacian (between Eq. 4.9-4.10)
# ==========================================
def discrete_eigenvalues(n, d, dtype=jnp.float64):
    """
    lambda_k^(h) do Laplaciano Discreto no grid, para o dominio no hipercubo (0,1)^d, k_j = 1..n.

    Parametros
    ----------
    n: numero de pontos de colocação
    d: dimensão

    Retorna
    ----------
    Autovalores discretizados
    """
    h = 1.0 / (n + 1)  # tamanho do passo
    k = jnp.arange(1, n + 1, dtype=dtype)
    lam_1d = (4.0 / (h ** 2)) * (jnp.sin(jnp.pi * k * h / 2.0) ** 2)
    grids = jnp.meshgrid(*([lam_1d] * d), indexing="ij")
    return sum(grids)


# ==========================================
# 3. Sampling realisations of Phi^(h) (Eq. 4.10)
# ==========================================
def sample_test_function(key, n, d, tau=1.0, dtype=jnp.float64):
    """
    Cria uma realização da função de teste Phi^(h) no grid x^(k), k_j = 1,...,n,
    no dominio do hipercubo (0,1)^d (Eq. 4.10).

    Parametros
    ----------
    n: numero de pontos de colocação
    d: dimensão
    tau: fator de escala

    Retorna
    ----------
    Phi(h), função de teste
    """
    h = 1.0 / (n + 1)
    S = dst1_matrix(n, dtype=dtype)
    lam_k = discrete_eigenvalues(n, d, dtype=dtype)
    weight = (1.0 + lam_k) ** (-0.5)

    W = random.normal(key, (n,) * d, dtype=dtype)    # white noise on the grid
    W_hat = dst1_nd(W, S)                             # DST-I of the white noise
    Phi_hat = weight * W_hat                          # solve in spectral space
    Phi = dst1_nd(Phi_hat, S)                         # DST^{-1} = DST-I (self-inverse)
    return (h ** (-d / 2.0)) * tau * Phi


def sample_test_functions(key, n, d, N, tau=1.0, dtype=jnp.float64):
    """
    Constroi N realizações iid phi_1, ..., phi_N de Phi^(h),
    empilhadas ao longo do eixo 0, e shape (N,) + (n,)*d.

    Estas são as funções teste empiricas da perda da SV-PINN. (eq. 4.4).
    """

    # A partir da matrix S, seremos capazes de gerar a DST-1 em n-dimensões,
    # apenas aplicando a S eixo por eixo.
    S = dst1_matrix(n, dtype=dtype)

    lam_k = discrete_eigenvalues(n, d, dtype=dtype)
    weight = (1.0 + lam_k) ** (-0.5)
    h = 1.0 / (n + 1)
    scale = (h ** (-d / 2.0)) * tau

    keys = random.split(key, N)

    def _one(k):
        W = random.normal(k, (n,) * d, dtype=dtype)
        Phi = dst1_nd(weight * dst1_nd(W, S), S)
        return scale * Phi

    return jax.vmap(_one)(keys)


# ==========================================
# 4. Grid of collocation points x^(k) in (0,1)^d (matching the test functions)
# ==========================================
def grid_points(n, d, dtype=jnp.float64):
    h = 1.0 / (n + 1)
    coords = (jnp.arange(1, n + 1, dtype=dtype) * h,) * d
    mesh = jnp.meshgrid(*coords, indexing="ij")
    return jnp.stack(mesh, axis=-1)  # shape (n,)*d + (d,)


# ==========================================
# 1. Empirical Phi-stochastically weak norm squared (Eq. 4.4)
# ==========================================
def sv_pinn_norm_squared(residual, phi_samples):
    """
    L_{Phi^(n)}(theta) = (1/N) sum_j [ (1/N_c) sum_i R(x_c^i) phi_j(x_c^i) ]^2

    Parametros
    ----------
    residual: R(x_c^(i)) = L u_theta(x_c^(i)) - f(x_c^(i)) no grid de
              colocacao, shape (n,)*d (mesmo grid dos phi_samples).
    phi_samples: N realizacoes de Phi^(h), shape (N,) + (n,)*d
                 (saida de sample_test_functions).

    Retorna
    ----------
    Escalar, a perda empirica L_{Phi^(n)}(theta) (Eq. 4.4).
    """

    # A tupla nao contempla o eixo 0 (o range começa a partir de 1),
    # porque o eixo 0 indexa qual é a realização N da função de teste phi_j
    # Portanto, a tupla 'axes' guarda apenas os eixos dos pontos de colocação N_c
    axes = tuple(range(1, phi_samples.ndim))  # todos os eixos espaciais

    # média dos produtos internos sobre o eixo dos pontos de colocação
    inner_products = jnp.mean(residual[None, ...] * phi_samples, axis=axes)  # (N,)

    # retorna a media sobre o eixo j (o mesmo que foi ignorado na construção da tupla inicial)
    return jnp.mean(inner_products ** 2)


# ==========================================
# 5. DAFF (DOMAIN-AWARE FOURIER FEATURES), ARQUITETURA DA REDE E RESÍDUO DA EDP
#    Codificação DAFF (Sec. 4.1.1, Eq. 4.2, d=1):
#        phi_k(x) = sqrt(2) * sin(k * pi * x),  k = 1, ..., n_daff
#    Aqui devolvemos o RESÍDUO BRUTO R(x) = u_xx(x) - rhs(x), pois a perda
#    SV-PINN (Eq. 4.4) precisa do resíduo ponderado pelas funções de teste,
#    não do seu MSE.
# ==========================================
n_daff = 64  # número de funções de base DAFF (Table A.8, caso 1D)


def daff_encoding(x, n_daff=n_daff):
    """
    Mapeia a coordenada x in (0,1) para o vetor de características DAFF
    pelas autofunções do Laplaciano de Dirichlet em (0,1) (Eq. 4.2, d=1):
        phi_k(x) = sqrt(2) * sin(k * pi * x),  k = 1, ..., n_daff.

    Parametros
    ----------
    x: tensor de entrada, shape (batch, 1)
    n_daff: número de autofunções (frequências) utilizadas na codificação

    Retorna
    ----------
    phi_I(x): tensor codificado, shape (batch, n_daff)
    """
    k = jnp.arange(1, n_daff + 1, dtype=x.dtype)
    return jnp.sqrt(2.0) * jnp.sin(jnp.pi * k * x)


@jax.jit
def forward(x, params):
    """MLP sem termos de viés (bias): com DAFF + tanh(0) = 0, garante
    u_theta(0) = u_theta(1) = 0 por construção (hard constraint)."""
    x = daff_encoding(x, n_daff=n_daff)
    *hidden, output = params
    for layer in hidden:
        x = activation_function(x @ layer['W'])
    return x @ output['W']


def laplacian(f, argnum=0):
    return jax.grad(jax.grad(f, argnums=argnum), argnums=argnum)


def pde(u_fn):
    return lambda x: laplacian(f=lambda x_: jnp.sum(u_fn(x_)), argnum=0)(x)


def residual_interior(params, x_grid):
    """R(x_c^(i)) = u_xx(x_c^(i)) - rhs(x_c^(i)) no grid de colocação x_grid
    (shape (n,)), que deve coincidir com o grid usado para amostrar phi_samples."""
    def u_net(x_val):
        x_v = x_val.reshape(1, 1)
        return forward(x_v, params)[0, 0]

    u_xx = jax.vmap(pde(u_net))(x_grid)
    return u_xx - rhs(x_grid, a=a)


def boundary_residual(params):
    """u_theta(0) - u(0) e u_theta(1) - u(1) (condição de contorno u(0) = u(1) = 0)."""
    b0 = forward(jnp.array([[0.0]]), params)[0, 0] - u(jnp.array(0.0), a=a)
    b1 = forward(jnp.array([[1.0]]), params)[0, 0] - u(jnp.array(1.0), a=a)
    return jnp.array([b0, b1])


def compute_boundary_losses(params):
    """Retorna os resíduos quadráticos (MSE) de cada condição de fronteira:
    x=0 (Dirichlet: u(0)=0) e x=1 (Dirichlet: u(1)=0)."""
    Rb = boundary_residual(params)
    return Rb[0] ** 2, Rb[1] ** 2


def print_boundary_losses(params):
    """Perda MSE de cada condição de fronteira separadamente, para comparação rápida."""
    loss_x0, loss_x1 = compute_boundary_losses(params)
    labels = ["x=0 (Dirichlet)", "x=1 (Dirichlet)"]
    losses = [loss_x0, loss_x1]
    print("  Perda residual por condicao de fronteira:")
    for label, val in zip(labels, losses):
        print(f"    {label:<18s}: {float(val):.6e}")


# ==========================================
# 6. TREINAMENTO DAS SV-PINNs (SOMENTE L-BFGS, OBJETIVO ÚNICO SEM L_b)
#    Como as DAFFs sem bias + tanh garantem u_theta(0) = u_theta(1) = 0 por
#    construção, não há termo de penalidade de contorno L_b nem lambda.
# ==========================================

main_key = jax.random.PRNGKey(42)

# grid de colocacao x_c^(i), fixo, identico ao grid usado para amostrar phi (Sec. 4.3.1)
x_grid = grid_points(n_colloc, d=1)[:, 0]

for arch in architectures:
    width = [1] + arch
    layer_dims = [n_daff] + arch  # primeira camada recebe as `n_daff` características DAFF
    arch_str = "_".join(map(str, width))

    print("\n" + "=" * 20)
    print(f"INICIANDO: ARQUITETURA {width} (DAFF={n_daff}) | a = {a} | {num_runs} EXECUÇÕES (SV-PINN, L-BFGS)")
    print("=" * 20)

    acc_train_lbfgs = 0.0
    acc_eval_time = 0.0
    l2_errors = []
    all_loss_trajectories = []       # (num_runs, lbfgs_maxiter // eval_freq), curva de treino
    all_l2_error_trajectories = []   # (num_runs, lbfgs_maxiter // eval_freq), curva de treino
    interior_mse_runs = []           # trajetoria MSE residual do interior
    bc_x0_runs = []                  # trajetoria MSE contorno x=0
    bc_x1_runs = []                  # trajetoria MSE contorno x=1

    Y_nn_final = None
    params_final_flat = None

    # Inicializador auxiliar apenas para obter a função unflatten (estrutura fixa por arquitetura, sem bias)
    initializer = jax.nn.initializers.glorot_normal()
    dummy_key = jax.random.split(main_key, len(layer_dims) - 1)
    dummy_params = []
    for k, lin, lout in zip(dummy_key, layer_dims[:-1], layer_dims[1:]):
        dummy_params.append({'W': jnp.zeros((lin, lout))})

    _, unflatten_fn = jax.flatten_util.ravel_pytree(dummy_params)

    @jax.jit
    def objective_lbfgs(p_flat, phi_samples_run):
        # Objetivo único: apenas o resíduo no interior via norma SV-PINN (hard BC via DAFF sem bias).
        params = unflatten_fn(p_flat)
        R = residual_interior(params, x_grid)
        return sv_pinn_norm_squared(R, phi_samples_run)

    lbfgs = jaxopt.LBFGS(fun=objective_lbfgs, maxiter=lbfgs_maxiter, history_size=200, tol=1e-12)

    # Captura o erro L2, MSE do interior e verificação das perdas de contorno a cada eval_freq passos.
    @jax.jit
    def lbfgs_segment_with_trajectory(p_flat, phi_samples_run):
        init_state = lbfgs.init_state(p_flat, phi_samples_run=phi_samples_run)

        # Reduz o tamanho do scan para iterar sobre blocos de passos
        num_blocks = lbfgs_maxiter // eval_freq

        def block_fn(carry, _):
            p, state = carry

            # Loop interno: executa eval_freq iteracoes apenas atualizando os pesos (sem inferencia)
            def inner_step(i, val):
                p_in, state_in = val
                p_out, state_out = lbfgs.update(p_in, state_in, phi_samples_run=phi_samples_run)
                return p_out, state_out

            p_next, state_next = jax.lax.fori_loop(0, eval_freq, inner_step, (p, state))

            # Avaliacao: ocorre apenas 1x ao final do bloco de passos
            params_ = unflatten_fn(p_next)
            Y_nn_step = forward(X_test, params_)
            l2_err = jnp.linalg.norm(Y_nn_step - Y_test) / jnp.linalg.norm(Y_test)

            # MSE residual do interior (EDP) e de cada condicao de contorno (apenas monitoramento)
            r_int = residual_interior(params_, x_grid)
            interior_mse = jnp.mean(r_int ** 2)
            bc_x0, bc_x1 = compute_boundary_losses(params_)

            return (p_next, state_next), (state_next.value, l2_err, interior_mse, bc_x0, bc_x1)

        (p_final, state_final), (
            loss_traj, err_traj, interior_mse_traj, bc_x0_traj, bc_x1_traj
        ) = jax.lax.scan(block_fn, (p_flat, init_state), xs=None, length=num_blocks)

        return p_final, state_final, loss_traj, err_traj, interior_mse_traj, bc_x0_traj, bc_x1_traj

    for run in range(num_runs):
        print(f"\n--- Run {run + 1}/{num_runs} ---")

        # 1. Inicializar parâmetros com uma semente diferente por run (sem bias)
        run_key = jax.random.fold_in(main_key, run)
        layer_keys = jax.random.split(run_key, len(layer_dims) - 1)
        params = []
        for k, lin, lout in zip(layer_keys, layer_dims[:-1], layer_dims[1:]):
            W = initializer(k, (lin, lout), jnp.float64)
            params.append({'W': W})

        params_flat, _ = jax.flatten_util.ravel_pytree(params)

        # 2. Amostrar as N funções teste (fixas durante todo o treino desta run, Sec. 4.5)
        run_key, sub = jax.random.split(run_key)
        phi_samples_run = sample_test_functions(sub, n=n_colloc, d=1, N=N_test_functions, tau=tau)

        # 3. Otimização via L-BFGS, de uma unica vez, por lbfgs_maxiter passos (objetivo único)
        t_start_lbfgs = time.perf_counter()
        (
            params_flat, state, loss_traj_run, err_traj_run,
            interior_mse_traj_run, bc_x0_traj_run, bc_x1_traj_run
        ) = lbfgs_segment_with_trajectory(params_flat, phi_samples_run)
        params = unflatten_fn(params_flat)

        loss_lbfgs = objective_lbfgs(params_flat, phi_samples_run).block_until_ready()
        t_lbfgs = time.perf_counter() - t_start_lbfgs

        loss_trajectory_run = np.asarray(loss_traj_run)       # (lbfgs_maxiter // eval_freq,)
        l2_error_trajectory_run = np.asarray(err_traj_run)
        run_interior_mse_traj = np.asarray(interior_mse_traj_run)
        run_bc_x0_traj = np.asarray(bc_x0_traj_run)
        run_bc_x1_traj = np.asarray(bc_x1_traj_run)

        all_loss_trajectories.append(loss_trajectory_run)
        all_l2_error_trajectories.append(l2_error_trajectory_run)
        interior_mse_runs.append(run_interior_mse_traj)
        bc_x0_runs.append(run_bc_x0_traj)
        bc_x1_runs.append(run_bc_x1_traj)

        acc_train_lbfgs += t_lbfgs
        print(f"L-BFGS concluído em {t_lbfgs:.2f}s | Loss: {loss_lbfgs:.8e}")
        print(f"  MSE residual do interior: {float(run_interior_mse_traj[-1]):.6e}")
        print_boundary_losses(params)

        # 5. Avaliação nos pontos Ground Truth
        t_start_eval = time.perf_counter()
        Y_nn = forward(X_test, params).reshape(X_test.shape)
        Y_nn.block_until_ready()
        t_eval = time.perf_counter() - t_start_eval
        acc_eval_time += t_eval

        norma_erro = jnp.linalg.norm(Y_nn - Y_test)
        norma_exata = jnp.linalg.norm(Y_test)
        rel_l2_error = float(norma_erro / norma_exata)
        l2_errors.append(rel_l2_error)
        print(f"Erro L2 Relativo (Run {run + 1}): {rel_l2_error:.8e}")

        if run == num_runs - 1:
            Y_nn_final = np.asarray(Y_nn)
            params_final_flat = np.asarray(params_flat)

    avg_train_lbfgs = float(acc_train_lbfgs / num_runs)
    avg_eval_time = float(acc_eval_time / num_runs)
    avg_rel_l2 = float(np.mean(l2_errors))
    median_rel_l2 = float(np.median(l2_errors))

    print("\n" + "-" * 20)
    print(f"RESUMO DAS MÉDIAS ({num_runs} RUNS)")
    print(f"Erro L2 Relativo Médio: {avg_rel_l2:.8e}")
    print(f"Tempo Médio Treino L-BFGS: {avg_train_lbfgs:.3f}s")
    print(f"Tempo Médio Avaliação: {avg_eval_time:.5f}s")
    print("-" * 20)

    output_dir = Path(f"svpinn_daff_poisson_1d_high_freq_a{a}")
    output_dir.mkdir(exist_ok=True)

    results = {
        'architecture': width,
        'num_hidden_layers': len(width) - 1,
        'method': 'SV-PINN (L-BFGS)',
        'features': 'DAFF',
        'n_daff': n_daff,
        'a': a,
        'n_colloc': n_colloc,
        'n_test_functions': N_test_functions,
        'lbfgs_maxiter': lbfgs_maxiter,
        'num_runs_avg': num_runs,
        'error_relativo_medio': avg_rel_l2,
        'error_relativo_mediana': median_rel_l2,
        'time_training_lbfgs': avg_train_lbfgs,
        'time_evaluation': avg_eval_time,
        'num_params': int(len(params_final_flat))
    }

    nome_arquivo = output_dir / f'dados_svpinn_1d_a{a}_{arch_str}.json'
    with open(nome_arquivo, 'w') as f:
        json.dump(results, f, indent=4)

    points = {
        'x': X_test.flatten().tolist(),
        'y_true': Y_test.flatten().tolist(),
        'y_nn': Y_nn_final.tolist(),
        'network_weights': params_final_flat.tolist()
    }

    nome_arquivo = output_dir / f'pontos_svpinn_1d_a{a}_{arch_str}.json'
    with open(nome_arquivo, 'w') as f:
        json.dump(points, f, indent=4)

    # ---------------------------------------------------------
    # Exportação das trajetórias (L2, Loss, Interior e Condições de Contorno)
    # ---------------------------------------------------------
    all_loss_trajectories = np.stack(all_loss_trajectories, axis=0)
    all_l2_error_trajectories = np.stack(all_l2_error_trajectories, axis=0)
    all_interior_mse_trajectories = np.stack(interior_mse_runs, axis=0)
    all_bc_x0_trajectories = np.stack(bc_x0_runs, axis=0)
    all_bc_x1_trajectories = np.stack(bc_x1_runs, axis=0)

    training_curve = {
        'architecture': width,
        'method': 'SV-PINN (L-BFGS)',
        'features': 'DAFF',
        'n_daff': n_daff,
        'a': a,
        'n_colloc': n_colloc,
        'n_test_functions': N_test_functions,
        'lbfgs_maxiter': lbfgs_maxiter,
        'num_runs': num_runs,
        'steps': list(range(eval_freq, lbfgs_maxiter + 1, eval_freq)),
        'l2_relative_error_per_run': all_l2_error_trajectories.tolist(),
        'loss_per_run': all_loss_trajectories.tolist(),
        'l2_relative_error_mean': all_l2_error_trajectories.mean(axis=0).tolist(),
        'l2_relative_error_std': all_l2_error_trajectories.std(axis=0).tolist(),
        # Interior (MSE do resíduo da EDP)
        'interior_loss_per_run': all_interior_mse_trajectories.tolist(),
        'interior_loss_mean': all_interior_mse_trajectories.mean(axis=0).tolist(),
        'interior_loss_std': all_interior_mse_trajectories.std(axis=0).tolist(),
        # Condições de contorno (MSE em x=0 e x=1)
        'bc_loss_x0_per_run': all_bc_x0_trajectories.tolist(),
        'bc_loss_x0_mean': all_bc_x0_trajectories.mean(axis=0).tolist(),
        'bc_loss_x0_std': all_bc_x0_trajectories.std(axis=0).tolist(),
        'bc_loss_x1_per_run': all_bc_x1_trajectories.tolist(),
        'bc_loss_x1_mean': all_bc_x1_trajectories.mean(axis=0).tolist(),
        'bc_loss_x1_std': all_bc_x1_trajectories.std(axis=0).tolist(),
    }

    nome_arquivo = output_dir / f'curva_treino_svpinn_1d_a{a}_{arch_str}.json'
    with open(nome_arquivo, 'w') as f:
        json.dump(training_curve, f, indent=4)

    print(f"Dados salvos como: {nome_arquivo}\n")
