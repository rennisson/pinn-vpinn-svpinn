# -*- coding: utf-8 -*-
"""
vpinn_1d_poisson_high_freq.py

VPINN (Variational Physics-Informed Neural Network) para o problema de
Poisson 1D multi-escala de alta frequência (Experimento 1, Eq. 6.3):

    u''(x) = -4 * pi^2 * sin(2 * pi * x) - 0.1 * (a * pi)^2 * sin(a * pi * x),  x in (0, 1)
    u(0) = 0
    u(1) = 0

Solucao analitica: u_exact(x) = sin(2 * pi * x) + 0.1 * sin(a * pi * x).

As funcoes teste de Legendre (eq. 4.20 do artigo) sao definidas no
dominio de referencia xi in (-1,1), onde vivem naturalmente
(v_k(+-1)=0), e mapeadas para o dominio fisico x in (0,1) via a
transformacao afim

    x = (xi + 1) / 2,  dx = (1/2) dxi,  dxi/dx = 2.

Formulacao variacional (multiplica-se a EDO por v_k e integra-se em
(0,1)); como v_k(0) = v_k(1) = 0, o termo de contorno da integracao por
partes desaparece:

    R_k^(1) =  (u_xx, v_k)_(0,1)            (sem IBP)
    R_k^(2) = -(u_x,  v_k')_(0,1)           (uma IBP)
    F_k     =  (f, v_k)_(0,1)

    L = L_R = (1/K) sum_k (R_k - F_k)^2  (objetivo unico; u(0)=u(1)=0
                                          imposto de forma hard via DAFF sem bias + tanh)

O erro L2 relativo (avaliacao e curva de treino) e calculado contra o
ground truth gerado por `fem/ground_truth_poisson_1d_high_freq.py`
(arquivo `gt_poisson_1d_high_freq_a{a}.json`, campos "X" e "U_true").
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
a = 300

K_TEST_FUNCTIONS = 512
Q_QUADRATURE = 2048
NUM_STEPS = 5000
EVAL_FREQ = 20
NUM_RUNS = 3
HIDDEN_LAYER_CONFIGS = [2, 3]

NEURONS_PER_LAYER = [264, 512]
# Nao usada para treinar (L-BFGS nao tem taxa de aprendizagem fixa);
# mantida apenas para preservar a estrutura do JSON de saida ("dados_...").
LEARNING_RATE = 1e-3
# Peso da penalidade de contorno: 0.0 pois u(0)=u(1)=0 e' imposto de forma
# hard via DAFF sem bias + tanh (mantido apenas no JSON de saida).
TAU_VPINN = 0.0

LBFGS_HISTORY_SIZE = 200
LBFGS_TOL = 1e-12

X_LEFT, X_RIGHT = 0.0, 1.0

GT_JSON_PATH = f"gt_poisson_1d_high_freq_a{a}.json"

main_key = random.PRNGKey(42)


# ==========================================
# 1. SOLUCAO EXATA E TERMO DE FORCAMENTO (Eq. 6.3)
# ==========================================
def u_exact_fn(x):
    """u_exact(x) = sin(2 * pi * x) + 0.1 * sin(a * pi * x)."""
    return jnp.sin(2.0 * jnp.pi * x) + 0.1 * jnp.sin(a * jnp.pi * x)


def make_force_term(u_exact_fn):
    """f(x) = u_exact''(x), via diferenciacao automatica (2x jax.grad).
    Observe o sinal: a EDO e u''(x) = f(x), sem o sinal negativo de
    -u''=f usado no Example 5.1 do artigo."""
    du_dx = jax.grad(u_exact_fn)
    d2u_dx2 = jax.grad(du_dx)

    def f_fn(x):
        return d2u_dx2(x)

    return f_fn


# ==========================================
# 2. FUNCOES TESTE DE LEGENDRE (eq. 4.20) NO DOMINIO DE REFERENCIA
# ==========================================
def legendre_stack(xi, kmax):
    """[P_0(xi), ..., P_kmax(xi)] via recursao de Legendre (eq. B.1)."""
    P0 = jnp.ones_like(xi)
    P1 = xi
    Ps = [P0, P1]
    for k in range(2, kmax + 1):
        Pk = ((2 * k - 1) * xi * Ps[-1] - (k - 1) * Ps[-2]) / k
        Ps.append(Pk)
    return jnp.stack(Ps)


def v_vector(xi, K):
    """v_k(xi) = P_{k+1}(xi) - P_{k-1}(xi), k=1..K (eq. 4.20), definidas
    no dominio de referencia xi in (-1,1) -> v_k(+-1) = 0."""
    P = legendre_stack(xi, K + 1)
    return P[2:] - P[:-2]


def make_test_function_tables(xi_q, K):
    """
    Avalia v_k(xi_q) e a derivada fisica dv_k/dx(xi_q) = dv_k/dxi * 2
    (regra da cadeia de x = (xi+1)/2) para todos os k=1..K e todos os
    pontos de quadratura de referencia xi_q, via autodiff (jax.jacfwd).

    Retorna V, Vx_phys com shape (Q, K).
    """
    def v_and_vx(xi_scalar):
        v = v_vector(xi_scalar, K)
        dv_dxi = jax.jacfwd(lambda xx: v_vector(xx, K))(xi_scalar)
        return v, dv_dxi

    V, dV_dxi = jax.vmap(v_and_vx)(xi_q)
    Vx_phys = 2.0 * dV_dxi  # dxi/dx = 2 no mapeamento x = (xi+1)/2
    return V, Vx_phys


# ==========================================
# 3. QUADRATURA DE GAUSS-LEGENDRE MAPEADA PARA (0, 1)
# ==========================================
def gauss_legendre_quadrature_unit_interval(Q, dtype=jnp.float64):
    """
    Pontos/pesos de Gauss-Legendre em (-1,1), mapeados para o dominio
    fisico (0,1) via x = (xi+1)/2, dx = (1/2) dxi.

    Retorna:
        xi_q      -- pontos no dominio de referencia (para as funcoes teste)
        x_q       -- pontos fisicos correspondentes (para a rede)
        w_q_phys  -- pesos ja escalados pelo jacobiano (1/2)
    """
    xi_q, w_q = np.polynomial.legendre.leggauss(Q)
    xi_q = jnp.asarray(xi_q, dtype=dtype)
    w_q = jnp.asarray(w_q, dtype=dtype)
    x_q = 0.5 * (xi_q + 1.0)
    w_q_phys = 0.5 * w_q
    return xi_q, x_q, w_q_phys


# ==========================================
# 4. DAFF (DOMAIN-AWARE FOURIER FEATURES), REDE NEURAL (MLP) E DERIVADAS VIA AUTODIFF
#    Codificação DAFF (Sec. 4.1.1, Eq. 4.2, d=1):
#        phi_k(x) = sqrt(2) * sin(k * pi * x),  k = 1, ..., n_daff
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


def init_mlp_params(key, widths, dtype=jnp.float64):
    """widths = [n_in, n_hidden_1, ..., n_hidden_L, n_out], sem termos de vies
    (bias) para garantir u(0) = u(1) = 0 de forma hard via DAFF + tanh."""
    initializer = jax.nn.initializers.glorot_normal()
    keys = random.split(key, len(widths) - 1)
    params = []
    for k, lin, lout in zip(keys, widths[:-1], widths[1:]):
        W = initializer(k, (lin, lout), dtype)
        params.append({"W": W})
    return params


@jax.jit
def forward(x, params):
    """x: shape (batch, 1). Retorna shape (batch, 1)."""
    x = daff_encoding(x, n_daff=n_daff)
    *hidden, output = params
    for layer in hidden:
        x = activation_function(x @ layer["W"])
    return x @ output["W"]


def u_scalar(x, params):
    """u_NN avaliado em um ponto escalar x."""
    return forward(x.reshape(1, 1), params)[0, 0]


def u_x_scalar(x, params):
    return jax.grad(u_scalar, argnums=0)(x, params)


def u_xx_scalar(x, params):
    return jax.grad(u_x_scalar, argnums=0)(x, params)


# ==========================================
# 5. RESIDUOS/PERDAS
# ==========================================
def compute_F(x_q, w_q_phys, V, f_fn):
    """F_k = sum_q W_q f(x_q) v_k(x_q) (nao depende dos parametros da
    rede, calculado uma unica vez)."""
    f_q = jax.vmap(f_fn)(x_q)
    return jnp.einsum("q,q,qk->k", w_q_phys, f_q, V)


def compute_boundary_losses(params, g=0.0, h=0.0):
    """Retorna os resíduos quadráticos (MSE) de cada condição de fronteira:
    x=0 (Dirichlet: u(0)=0) e x=1 (Dirichlet: u(1)=0)."""
    u_left = u_scalar(jnp.asarray(X_LEFT), params)
    u_right = u_scalar(jnp.asarray(X_RIGHT), params)
    return (u_left - g) ** 2, (u_right - h) ** 2


def print_boundary_losses(params, g=0.0, h=0.0):
    """Perda MSE de cada condição de fronteira separadamente, para comparação rápida."""
    loss_x0, loss_x1 = compute_boundary_losses(params, g=g, h=h)
    labels = ["x=0 (Dirichlet)", "x=1 (Dirichlet)"]
    losses = [loss_x0, loss_x1]
    print("  Perda residual por condicao de fronteira:")
    for label, val in zip(labels, losses):
        print(f"    {label:<18s}: {float(val):.6e}")


def compute_interior_mse(params, x_q, f_q):
    """MSE residual da EDP no interior: media de |u_xx(x_q) - f(x_q)|^2."""
    uxx_q = jax.vmap(u_xx_scalar, in_axes=(0, None))(x_q, params)
    return jnp.mean((uxx_q - f_q) ** 2)


def vpinn_loss_R1(params, x_q, w_q_phys, V, F):
    """L^(1): R_k^(1) = sum_q W_q u_xx(x_q) v_k(x_q) (sem IBP). Sinal
    positivo pois a EDO e u''=f (nao -u''=f, como no Example 5.1).
    Objetivo único (sem L_b): hard BC garantida por DAFF sem bias + tanh."""
    uxx_q = jax.vmap(u_xx_scalar, in_axes=(0, None))(x_q, params)
    R = jnp.einsum("q,q,qk->k", w_q_phys, uxx_q, V)
    return jnp.mean((R - F) ** 2)


def vpinn_loss_R2(params, x_q, w_q_phys, Vx_phys, F):
    """L^(2): R_k^(2) = -sum_q W_q u_x(x_q) v_k'(x_q) (uma IBP; o termo
    de contorno se anula pois v_k(0)=v_k(1)=0).
    Objetivo único (sem L_b): hard BC garantida por DAFF sem bias + tanh."""
    ux_q = jax.vmap(u_x_scalar, in_axes=(0, None))(x_q, params)
    R = -jnp.einsum("q,q,qk->k", w_q_phys, ux_q, Vx_phys)
    return jnp.mean((R - F) ** 2)


# ==========================================
# 6. OTIMIZADOR L-BFGS (jaxopt.LBFGS)
# ==========================================
def train_lbfgs(params, loss_fn, num_steps, eval_freq, X_test, Y_test,
                x_q, f_q, g=0.0, h=0.0,
                history_size=LBFGS_HISTORY_SIZE, tol=LBFGS_TOL):
    """
    Treina `params` minimizando `loss_fn(params)` via L-BFGS
    (jaxopt.LBFGS), registrando a loss, o erro L2 relativo (contra
    X_test/Y_test), o MSE residual no interior e o MSE das condições de
    contorno a cada `eval_freq` passos.
    """
    p_flat, unflatten_fn = jax.flatten_util.ravel_pytree(params)

    def objective(p_flat_):
        return loss_fn(unflatten_fn(p_flat_))

    lbfgs = jaxopt.LBFGS(fun=objective, maxiter=num_steps, history_size=history_size, tol=tol)
    num_blocks = num_steps // eval_freq

    def block_fn(carry, _):
        p, state = carry

        def inner_step(_, val):
            p_in, state_in = val
            step = lbfgs.update(p_in, state_in)  # OptStep(params, state)
            return step.params, step.state

        p_next, state_next = jax.lax.fori_loop(0, eval_freq, inner_step, (p, state))

        params_ = unflatten_fn(p_next)
        Y_nn = forward(X_test, params_)
        l2_err = jnp.linalg.norm(Y_nn - Y_test) / jnp.linalg.norm(Y_test)

        # MSE residual do interior (EDP) e de cada condicao de contorno
        interior_mse = compute_interior_mse(params_, x_q, f_q)
        bc_x0, bc_x1 = compute_boundary_losses(params_, g=g, h=h)

        return (p_next, state_next), (state_next.value, l2_err, interior_mse, bc_x0, bc_x1)

    init_state = lbfgs.init_state(p_flat)
    run_fn = jax.jit(lambda p, s: jax.lax.scan(block_fn, (p, s), xs=None, length=num_blocks))
    (p_final, _), (loss_traj, err_traj, interior_mse_traj, bc_x0_traj, bc_x1_traj) = run_fn(p_flat, init_state)
    return (
        unflatten_fn(p_final),
        np.asarray(loss_traj),
        np.asarray(err_traj),
        np.asarray(interior_mse_traj),
        np.asarray(bc_x0_traj),
        np.asarray(bc_x1_traj),
    )


# ==========================================
# 7. GROUND TRUTH (fem/ground_truth_poisson_1d_high_freq.py) E LOOP PRINCIPAL
# ==========================================
def load_ground_truth(filename):
    """Carrega X e U_true gerados por fem/ground_truth_poisson_1d_high_freq.py
    e usados como referencia para o erro L2 relativo (avaliacao e curva de treino)."""
    candidates = [
        Path(filename),
        Path(__file__).resolve().parent / filename,
        Path(__file__).resolve().parent.parent / "fem" / filename,
    ]
    gt_path = next((p for p in candidates if p.exists()), None)

    if gt_path is None:
        fem_dir = str(Path(__file__).resolve().parent.parent / "fem")
        if fem_dir not in sys.path:
            sys.path.insert(0, fem_dir)
        from ground_truth_poisson_1d_high_freq import generate_analytical_solution

        gt_path = Path(filename)
        generate_analytical_solution(a=a, filename=str(gt_path))

    with open(gt_path, "r", encoding="utf-8") as f_gt:
        gt_data = json.load(f_gt)
    X = jnp.asarray(gt_data["X"], dtype=jnp.float64)
    U_true = jnp.asarray(gt_data["U_true"], dtype=jnp.float64)
    print(f"Ground truth '{gt_path}' carregado (a = {a}) com {X.shape[0]} pontos.")
    return X, U_true


X_TEST, Y_TEST = load_ground_truth(GT_JSON_PATH)

f_fn = make_force_term(u_exact_fn)
# Condições de contorno homogêneas: u(0) = u(1) = 0 (Eq. 6.3)
g = 0.0
h = 0.0

# ------ dados fixos da formulacao variacional (nao dependem da rede) ------
xi_q, x_q, w_q_phys = gauss_legendre_quadrature_unit_interval(Q_QUADRATURE)
V, Vx_phys = make_test_function_tables(xi_q, K_TEST_FUNCTIONS)
F = compute_F(x_q, w_q_phys, V, f_fn)
f_q = jax.vmap(f_fn)(x_q)

for L in HIDDEN_LAYER_CONFIGS:
    for NEURONS in NEURONS_PER_LAYER:
        width = [1] + [NEURONS] * L + [1]
        layer_dims = [n_daff] + [NEURONS] * L + [1]  # primeira camada recebe as `n_daff` características DAFF

        methods = {
            "R1": lambda p: vpinn_loss_R1(p, x_q, w_q_phys, V, F),
            # "R2": lambda p: vpinn_loss_R2(p, x_q, w_q_phys, Vx_phys, F),
        }

        for method_tag, loss_builder in methods.items():
            print("\n" + "=" * 20)
            print(f"PROBLEMA=poisson_1d_high_freq (a={a}) | METODO={method_tag} | ARQ={width} (DAFF={n_daff})")
            print("=" * 20)

            loss_trajectories, err_trajectories, l2_errors = [], [], []
            interior_mse_runs, bc_x0_runs, bc_x1_runs = [], [], []
            acc_train_time, acc_eval_time = 0.0, 0.0
            Y_nn_final, params_final_flat = None, None

            for run in range(NUM_RUNS):
                run_key = random.fold_in(main_key, hash((method_tag, L, run)) % (2 ** 31))
                params = init_mlp_params(run_key, layer_dims)

                t0 = time.perf_counter()
                (
                    params, loss_traj, err_traj,
                    interior_mse_traj, bc_x0_traj, bc_x1_traj
                ) = train_lbfgs(
                    params, loss_builder, NUM_STEPS, EVAL_FREQ, X_TEST, Y_TEST,
                    x_q=x_q, f_q=f_q, g=g, h=h
                )
                jax.block_until_ready(params)
                t_train = time.perf_counter() - t0
                acc_train_time += t_train

                loss_trajectories.append(loss_traj)
                err_trajectories.append(err_traj)
                interior_mse_runs.append(interior_mse_traj)
                bc_x0_runs.append(bc_x0_traj)
                bc_x1_runs.append(bc_x1_traj)

                t0 = time.perf_counter()
                Y_nn = forward(X_TEST, params)
                Y_nn.block_until_ready()
                acc_eval_time += time.perf_counter() - t0

                rel_l2 = float(jnp.linalg.norm(Y_nn - Y_TEST) / jnp.linalg.norm(Y_TEST))
                l2_errors.append(rel_l2)
                print(f"Run {run + 1}/{NUM_RUNS}: erro L2 relativo = {rel_l2:.6e} "
                      f"(treino: {t_train:.2f}s)")
                print(f"  MSE residual do interior: {float(interior_mse_traj[-1]):.6e}")
                print_boundary_losses(params, g=g, h=h)

                if run == NUM_RUNS - 1:
                    Y_nn_final = np.asarray(Y_nn)
                    flat_params, _ = jax.flatten_util.ravel_pytree(params)
                    params_final_flat = np.asarray(flat_params)

            avg_rel_l2 = float(np.mean(l2_errors))
            median_rel_l2 = float(np.median(l2_errors))
            avg_train_time = acc_train_time / NUM_RUNS
            avg_eval_time = acc_eval_time / NUM_RUNS

            print(f"--- Erro L2 relativo medio: {avg_rel_l2:.6e} | "
                  f"mediana: {median_rel_l2:.6e} ---")

            arch = [NEURONS] * L + [1]
            arch_str = "_".join(map(str, width))
            tag = f"poisson_1d_a{a}_{method_tag}_{arch_str}"

            output_dir = Path(f"vpinn_daff_poisson_1d_high_freq_a{a}")
            output_dir.mkdir(exist_ok=True)

            nome_arquivo = output_dir / f"dados_vpinn_{tag}.json"
            results = {
                "architecture": width,
                "num_hidden_layers": L,
                "method": f"VPINN {method_tag[-2:]} - Legendre (L-BFGS)",
                "features": "DAFF",
                "n_daff": n_daff,
                "problem": "poisson_1d_high_freq",
                "a": a,
                "domain": [X_LEFT, X_RIGHT],
                "n_test_functions": K_TEST_FUNCTIONS,
                "n_quadrature_points": Q_QUADRATURE,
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
                "x": X_TEST.flatten().tolist(),
                "y_exact": np.asarray(Y_TEST).flatten().tolist(),
                "y_nn": Y_nn_final.flatten().tolist(),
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

            training_curve = {
                "architecture": width,
                "method": f"VPINN {method_tag[-2:]} - Legendre (L-BFGS)",
                "features": "DAFF",
                "n_daff": n_daff,
                "problem": "poisson_1d_high_freq",
                "a": a,
                "num_iterations": NUM_STEPS,
                "num_runs": NUM_RUNS,
                "steps": list(range(EVAL_FREQ, NUM_STEPS + 1, EVAL_FREQ)),
                "l2_relative_error_per_run": err_trajectories.tolist(),
                "loss_per_run": loss_trajectories.tolist(),
                "l2_relative_error_mean": err_trajectories.mean(axis=0).tolist(),
                "l2_relative_error_std": err_trajectories.std(axis=0).tolist(),
                # Interior (MSE do resíduo da EDP)
                "interior_loss_per_run": all_interior_mse_trajectories.tolist(),
                "interior_loss_mean": all_interior_mse_trajectories.mean(axis=0).tolist(),
                "interior_loss_std": all_interior_mse_trajectories.std(axis=0).tolist(),
                # Condições de contorno (MSE em x=0 e x=1)
                "bc_loss_x0_per_run": all_bc_x0_trajectories.tolist(),
                "bc_loss_x0_mean": all_bc_x0_trajectories.mean(axis=0).tolist(),
                "bc_loss_x0_std": all_bc_x0_trajectories.std(axis=0).tolist(),
                "bc_loss_x1_per_run": all_bc_x1_trajectories.tolist(),
                "bc_loss_x1_mean": all_bc_x1_trajectories.mean(axis=0).tolist(),
                "bc_loss_x1_std": all_bc_x1_trajectories.std(axis=0).tolist(),
            }
            with open(nome_arquivo, "w") as fjson:
                json.dump(training_curve, fjson, indent=4)

            print(f"Dados salvos para tag={tag}")

print("\nConcluido. Todos os arquivos JSON foram salvos.")
