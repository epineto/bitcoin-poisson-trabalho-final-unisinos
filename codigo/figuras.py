"""Gera as figuras (PNG) a partir de ../resultados e ../dados. Identidade Unisinos, título à esquerda, vírgula decimal."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import stats

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI.parents[3] / "tools" / "templates"))
try:
    from plot_theme import aplicar, COR
except ImportError:  # cópia mínima do tema, para uso autônomo (Colab)
    COR = {"azul": "#1D2369", "azul2": "#4A5AB8", "vermelho": "#C0392B", "cinza": "#666666", "claro": "#E9ECF3", "verde": "#2E7D5B"}
    def aplicar(): pass
import analise as A

LOGO = AQUI / "logo-unisinos.png"
FIG = RAIZ / "figuras"; RES = RAIZ / "resultados"
FIG.mkdir(exist_ok=True)


def tema():
    aplicar()
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 9.5,
                         "axes.titleweight": "bold", "axes.titlecolor": COR["azul"]})


def br(x, n=1):
    return f"{x:,.{n}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt(n=0):
    return FuncFormatter(lambda v, _p: br(v, n))


def salvar(fig, nome, titulo, sub=None):
    """Título grande à esquerda, subtítulo cinza, logo à direita."""
    fig.suptitle(titulo, x=0.01, y=0.995, ha="left", va="top", fontsize=14, fontweight="bold", color=COR["azul"])
    if sub:
        fig.text(0.01, 0.925, sub, ha="left", va="top", fontsize=10, color=COR["cinza"])
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    if LOGO.exists():
        ax = fig.add_axes([0.86, 0.90, 0.13, 0.085]); ax.imshow(plt.imread(str(LOGO))); ax.axis("off")
    fig.savefig(FIG / nome, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    tema()
    R = json.loads((RES / "resumo.json").read_text())
    df = A.carregar(); t, _ = A.limpeza(df); m = t / 60; mu = m.mean()

    # 1 histograma + densidade exponencial
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(m, bins=np.arange(0, 61, 2), density=True, color=COR["azul2"], alpha=.55, edgecolor="white", label="Intervalos observados")
    x = np.linspace(0, 60, 300); ax.plot(x, np.exp(-x / mu) / mu, color=COR["vermelho"], lw=2.4, label=f"Exponencial ajustada (média {br(mu)} min)")
    ax.set_xlim(0, 60); ax.set_xlabel("Minutos entre blocos"); ax.set_ylabel("Densidade")
    ax.yaxis.set_major_formatter(fmt(2)); ax.legend()
    salvar(fig, "fig01-histograma.png", "Os intervalos têm a forma da Exponencial", f"{br(len(t), 0)} intervalos: muitos curtos, poucos muito longos")

    # 2 QQ
    q = pd.read_csv(RES / "qq-dados.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    lim = 1.02 * max(q.q_emp_min.max(), q.q_exp_min.max())
    ax.plot([0, lim], [0, lim], color=COR["cinza"], ls="--", label="Ajuste perfeito")
    ax.scatter(q.q_exp_min, q.q_emp_min, s=10, color=COR["azul"], label="Quantis dos dados")
    ax.set_xlabel("Quantil da Exponencial (min)"); ax.set_ylabel("Quantil observado (min)"); ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(fmt()); ax.yaxis.set_major_formatter(fmt())
    salvar(fig, "fig02-qq.png", "Gráfico quantil-quantil", "Pontos sobre a diagonal indicam boa aderência")

    # 3 sobrevivência em escala log
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.sort(m); S = 1 - np.arange(1, len(xs) + 1) / len(xs)
    ax.step(xs[:-1], S[:-1], color=COR["azul"], lw=1.8, label="Observado")
    g = np.linspace(0, xs.max(), 300); ax.plot(g, np.exp(-g / mu), color=COR["vermelho"], lw=2, ls="--", label="Exponencial")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.2); ax.set_xlabel("Minutos"); ax.set_ylabel("Probabilidade de esperar mais que x")
    ax.xaxis.set_major_formatter(fmt()); ax.legend()
    salvar(fig, "fig03-sobrevivencia.png", "Probabilidade de espera longa", "Na escala log, a Exponencial vira uma reta")

    # 4 contagem por hora vs Poisson
    tc = pd.read_csv(RES / "contagem-vs-poisson.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = .38
    ax.bar(tc.k - w / 2, tc.observado, w, color=COR["azul2"], label="Observado")
    ax.bar(tc.k + w / 2, tc.poisson, w, color=COR["vermelho"], alpha=.85, label="Poisson esperado")
    ax.plot(tc.k, tc.bin_negativa, color=COR["verde"], marker="o", ms=4, lw=1.4, label="Binomial Negativa")
    ax.set_xlabel("Blocos numa hora"); ax.set_ylabel("Número de horas"); ax.set_xticks(tc.k); ax.legend()
    ct = R["contagem"]
    salvar(fig, "fig04-contagem-poisson.png", "Blocos por hora contra a Poisson", f"Índice de dispersão = {br(ct['indice_dispersao'], 2)} (Poisson: 1,00)")

    # 5 AIC
    mo = pd.read_csv(RES / "modelos-aic-bic.csv").sort_values("AIC")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    cores = [COR["vermelho"] if n == "Exponencial" else COR["azul2"] for n in mo.modelo]
    lim = 12
    vals = mo.dAIC.to_numpy()[::-1]; nomes = mo.modelo.to_numpy()[::-1]
    ax.barh(nomes, np.minimum(vals, lim), color=cores[::-1])
    for i, v in enumerate(vals):
        ax.text(min(v, lim) + .2, i, br(v, 1) + (" (fora da escala)" if v > lim else ""), va="center", fontsize=10)
    ax.set_xlabel("AIC menos o menor AIC (menor é melhor)"); ax.xaxis.set_major_formatter(fmt()); ax.set_xlim(0, lim * 1.5)
    salvar(fig, "fig05-modelos-aic.png", "Comparação de modelos", "Exponencial (vermelho) contra alternativas com um parâmetro a mais")

    # 6 taxa por ciclo
    ci = pd.read_csv(RES / "ciclos.csv"); cm = pd.read_csv(RES / "ciclos-mediantime.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xx = np.arange(len(ci))
    ax.axhline(10, color=COR["cinza"], ls="--", lw=1.2, label="Alvo do protocolo (10 min)")
    ax.plot(xx, ci.intervalo_medio_min, marker="o", color=COR["azul"], label="Intervalo médio no ciclo")
    ax.plot(xx, cm.intervalo_medio_min, marker="s", ms=4, color=COR["azul2"], alpha=.5, lw=1, label="Idem, pelo mediantime")
    ax.set_xticks(xx); ax.set_xticklabels([d[5:].replace("-", "/") for d in ci.data_ini], rotation=0, fontsize=9)
    ax.set_xlabel("Início do ciclo de 2.016 blocos (mês/dia)"); ax.set_ylabel("Minutos"); ax.yaxis.set_major_formatter(fmt(1)); ax.legend()
    salvar(fig, "fig06-ciclos.png", "A taxa muda a cada ciclo de dificuldade", f"Permutação: p = {br(R['ciclos']['p_permutacao'], 3)}")

    # 7 Monte Carlo
    disp = pd.read_csv(RES / "mc-dispersao-nula.csv").indice_dispersao; ks = pd.read_csv(RES / "mc-ks-nulo.csv").ks
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, v, obs, nome in ((axs[0], disp, R["mc"]["disp_obs"], "Índice de dispersão"), (axs[1], ks, R["ajuste"]["KS_obs"], "Estatística KS")):
        ax.hist(v, bins=40, color=COR["azul2"], alpha=.6, edgecolor="white", label="Séries simuladas")
        ax.axvline(obs, color=COR["vermelho"], lw=2.4, label=f"Observado: {br(obs, 3 if 'KS' in nome else 2)}")
        ax.set_xlabel(nome); ax.set_ylabel("Séries"); ax.xaxis.set_major_formatter(fmt(2 if 'KS' not in nome else 3))
        lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + (hi - lo) * .55); ax.legend(loc="upper right")
    salvar(fig, "fig07-monte-carlo.png", "Monte Carlo: o que o acaso produz", f"{br(R['mc']['B'], 0)} séries exponenciais do mesmo tamanho")

    # 8 caudas
    ca = pd.read_csv(RES / "caudas.csv")
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.8))
    for ax, (_, r) in zip(axs, ca.iterrows()):
        for y, col, lo, hi, nome, cor in ((1, "empirica", "emp_ic_inf", "emp_ic_sup", "Observado", COR["azul"]), (0, "modelo_exp", "mod_ic_inf", "mod_ic_sup", "Exponencial", COR["vermelho"])):
            v = 100 * r[col]
            ax.errorbar([v], [y], xerr=[[v - 100 * r[lo]], [100 * r[hi] - v]], fmt="o", color=cor, capsize=5, ms=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Exponencial", "Observado"]); ax.set_ylim(-.6, 1.6)
        ax.set_title(f"Espera acima de {int(r.limite_min)} min"); ax.set_xlabel("Probabilidade (%)")
        ax.xaxis.set_major_formatter(fmt(2 if r.limite_min < 90 else 3)); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, ax.get_xlim()[1])
    salvar(fig, "fig08-caudas.png", "Chance de um intervalo longo", "Pontos com IC de 95% por bootstrap")


if __name__ == "__main__":
    main()
