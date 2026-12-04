"""Análise estatística: os blocos do Bitcoin chegam como um processo de Poisson?

Módulo com funções pequenas. Uso:  python analise.py   (variável RAPIDO=1 reduz as repetições).
Lê ../dados/blocos.csv e grava ../resultados/*.csv e ../resultados/resumo.json.
Todas as sementes são fixas.
"""
import json, math, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize, special

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
DADOS, RES = RAIZ / "dados", RAIZ / "resultados"
SEMENTE = 20261204
CICLO = 2016            # blocos entre ajustes de dificuldade (protocolo)
ALVO = 600.0            # intervalo-alvo do protocolo, em segundos
RAPIDO = os.environ.get("RAPIDO", "0") == "1"
B_BOOT = 200 if RAPIDO else 1000      # repetições de bootstrap
B_MC = 300 if RAPIDO else 2000        # séries simuladas (Monte Carlo)
B_COB = 100 if RAPIDO else 400        # séries para a cobertura dos IC


# ---------------------------------------------------------------- (a) dados e limpeza
def carregar(caminho=None):
    """Lê o CSV de blocos, ordena pela altura e confere se a janela é contínua."""
    df = pd.read_csv(caminho or DADOS / "blocos.csv").sort_values("altura").reset_index(drop=True)
    assert (df.altura.diff().dropna() == 1).all(), "janela de alturas não contínua"
    return df


def intervalos(df, coluna="timestamp"):
    """Intervalo (s) entre cada bloco e o anterior, na ordem das alturas."""
    return df[coluna].diff().iloc[1:].astype(float).to_numpy()


def limpeza(df):
    """Conta intervalos não positivos e devolve (intervalos usados, resumo).
    O timestamp é declarado pelo minerador e pode sair de ordem: 'bloco seguinte com hora anterior' gera intervalo negativo.
    Tratamento principal: ORDENAR os instantes e medir a distância entre instantes vizinhos (preserva o tempo total da janela);
    os poucos intervalos iguais a zero são descartados. Alternativas (descartar na ordem das alturas; trocar por 1 s)
    entram como sensibilidade em sensibilidade_limpeza()."""
    bruto = intervalos(df)
    ordenado = np.diff(np.sort(df.timestamp.to_numpy())).astype(float)
    t = ordenado[ordenado > 0]
    info = {"n_blocos": int(len(df)), "n_intervalos": int(len(bruto)),
            "n_negativos": int((bruto < 0).sum()), "n_zeros": int((bruto == 0).sum()),
            "n_nao_positivos": int((bruto <= 0).sum()), "pct_nao_positivos": float(100 * (bruto <= 0).mean()),
            "menor_intervalo_s": float(bruto.min()), "maior_intervalo_s": float(bruto.max()),
            "n_zeros_apos_ordenar": int((ordenado == 0).sum()), "n_usados": int(len(t))}
    return t, info


# ---------------------------------------------------------------- (b) descritiva
def descritiva(t):
    """Medidas-resumo dos intervalos (em minutos) e quantis."""
    m = t / 60
    q = np.quantile(m, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
    return {"media_min": m.mean(), "mediana_min": float(np.median(m)), "desvio_min": m.std(ddof=1),
            "cv": m.std(ddof=1) / m.mean(), "assimetria": float(stats.skew(m)),
            "curtose_excesso": float(stats.kurtosis(m)), "max_min": m.max(), "min_min": m.min(),
            "quantis": dict(zip(["q1", "q5", "q25", "q50", "q75", "q95", "q99", "q999"], map(float, q))),
            "razao_mediana_media": float(np.median(m) / m.mean()),
            "mediana_teorica_exp": float(m.mean() * math.log(2))}


# ---------------------------------------------------------------- (c) ajuste por máxima verossimilhança
def ajustar_modelos(t):
    """Ajusta Exponencial, Gama, Weibull e log-normal (loc=0) por MV; devolve tabela com AIC/BIC."""
    n = len(t)
    modelos = {"Exponencial": (stats.expon, 1), "Gama": (stats.gamma, 2),
               "Weibull": (stats.weibull_min, 2), "Log-normal": (stats.lognorm, 2)}
    linhas, params = [], {}
    for nome, (d, k) in modelos.items():
        p = (0.0, t.mean()) if nome == "Exponencial" else d.fit(t, floc=0)
        ll = float(d.logpdf(t, *p).sum())
        linhas.append({"modelo": nome, "k_parametros": k, "loglik": ll,
                       "AIC": 2 * k - 2 * ll, "BIC": k * math.log(n) - 2 * ll,
                       "parametros": json.dumps([float(x) for x in p if x != 0 or nome == ""])})
        params[nome] = p
    tab = pd.DataFrame(linhas)
    tab["dAIC"] = tab.AIC - tab.AIC.min()
    tab["dBIC"] = tab.BIC - tab.BIC.min()
    return tab, params


def razao_verossimilhanca_gama(t, params):
    """Teste da razão de verossimilhança: Exponencial é o caso especial da Gama com forma = 1."""
    ll_e = stats.expon.logpdf(t, 0, t.mean()).sum()
    ll_g = stats.gamma.logpdf(t, *params["Gama"]).sum()
    lr = 2 * (ll_g - ll_e)
    return {"forma_gama": float(params["Gama"][0]), "LR": float(lr), "p_valor": float(stats.chi2.sf(lr, 1))}


# ---------------------------------------------------------------- (d) qualidade do ajuste
def ks_exp(x):
    """Estatística KS contra Exponencial com média estimada pela própria amostra."""
    x = np.sort(x); n = len(x); F = 1 - np.exp(-x / x.mean())
    i = np.arange(1, n + 1)
    return max((i / n - F).max(), (F - (i - 1) / n).max())


def ad_exp(x):
    """Estatística de Anderson-Darling para Exponencial (média estimada)."""
    x = np.sort(x); n = len(x); F = np.clip(1 - np.exp(-x / x.mean()), 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    return -n - np.mean((2 * i - 1) * (np.log(F) + np.log(1 - F[::-1])))


def bootstrap_parametrico(t, rng, B):
    """p-valores de KS e AD por bootstrap paramétrico (reestimando a média a cada série simulada),
    o que corrige o p-valor usual do KS quando os parâmetros são estimados."""
    n, mu = len(t), t.mean()
    ks_o, ad_o = ks_exp(t), ad_exp(t)
    ks_s = np.empty(B); ad_s = np.empty(B)
    for b in range(B):
        x = rng.exponential(mu, n)
        ks_s[b], ad_s[b] = ks_exp(x), ad_exp(x)
    return {"KS_obs": float(ks_o), "KS_p_boot": float((1 + (ks_s >= ks_o).sum()) / (B + 1)),
            "KS_p_ingenuo": float(stats.kstwo.sf(ks_o, n)),
            "KS_nulo_q95": float(np.quantile(ks_s, .95)),
            "AD_obs": float(ad_o), "AD_p_boot": float((1 + (ad_s >= ad_o).sum()) / (B + 1)), "B": B}, ks_s


def dados_qq(t, n_pontos=400):
    """Quantis empíricos vs. exponenciais ajustados (para o QQ-plot), em minutos."""
    p = (np.arange(1, n_pontos + 1) - 0.5) / n_pontos
    p = np.unique(np.r_[p, 0.995, 0.999, 0.9995])
    return pd.DataFrame({"p": p, "q_emp_min": np.quantile(t, p) / 60, "q_exp_min": -np.log(1 - p) * t.mean() / 60})


# ---------------------------------------------------------------- (e) ausência de memória
def ausencia_memoria(t, rng, B, pares=((10, 10), (10, 20), (20, 10), (20, 20), (30, 10), (30, 20), (45, 15))):
    """Compara P(T>s+t | T>s) com P(T>t) (s,t em minutos); IC de 95% por bootstrap para a diferença."""
    linhas = []
    for s, u in pares:
        S, U = s * 60, u * 60
        def est(x):
            ms = x > S
            return (x[ms] > S + U).mean() if ms.sum() else np.nan, (x > U).mean()
        c, i = est(t)
        dif = np.empty(B)
        for b in range(B):
            cb, ib = est(rng.choice(t, len(t)))
            dif[b] = cb - ib
        mu = t.mean()
        linhas.append({"s_min": s, "t_min": u, "n_sobreviventes": int((t > S).sum()),
                       "P_condicional": c, "P_incondicional": i, "diferenca": c - i,
                       "ic_inf": float(np.nanquantile(dif, .025)), "ic_sup": float(np.nanquantile(dif, .975)),
                       "P_teorica_exp": math.exp(-U / mu)})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- (f) contagem por hora
def contagem_por_hora(df):
    """Número de blocos por hora cheia (UTC) pelo timestamp declarado; descarta as horas das pontas."""
    h = (df.timestamp // 3600).astype(int)
    c = h.value_counts().sort_index()
    c = c.reindex(range(c.index.min() + 1, c.index.max()), fill_value=0)   # só horas completas
    return c


def teste_dispersao(c):
    """Índice de dispersão (var/média), qui-quadrado de dispersão, e qui-quadrado de aderência à Poisson."""
    n, m, v = len(c), c.mean(), c.var(ddof=1)
    ind = v / m
    chi = (n - 1) * ind
    p_disp = 2 * min(stats.chi2.sf(chi, n - 1), stats.chi2.cdf(chi, n - 1))
    obs = np.bincount(c.to_numpy())
    ks = np.arange(len(obs))
    esp = stats.poisson.pmf(ks, m) * n
    esp[-1] += n * stats.poisson.sf(ks[-1], m)  # cauda direita no último grupo
    o, e = list(obs.astype(float)), list(esp)
    while len(e) > 2 and e[0] < 5: e[1] += e[0]; o[1] += o[0]; e.pop(0); o.pop(0)
    while len(e) > 2 and e[-1] < 5: e[-2] += e[-1]; o[-2] += o[-1]; e.pop(); o.pop()
    q = sum((a - b) ** 2 / b for a, b in zip(o, e))
    gl = len(e) - 1 - 1
    return {"n_horas": int(n), "media": float(m), "variancia": float(v), "indice_dispersao": float(ind),
            "chi2_dispersao": float(chi), "p_dispersao_bilateral": float(p_disp),
            "chi2_aderencia": float(q), "gl_aderencia": int(gl), "p_aderencia": float(stats.chi2.sf(q, gl))}


def ajustar_binneg(c):
    """Binomial Negativa por MV (parametrização média mu e dispersão r): var = mu + mu^2/r."""
    x = c.to_numpy(); m = x.mean()
    def nll(lr):
        r = math.exp(lr); p = r / (r + m)
        return -stats.nbinom.logpmf(x, r, p).sum()
    res = optimize.minimize_scalar(nll, bounds=(-2, 12), method="bounded")
    r = math.exp(res.x); ll_nb = -res.fun
    ll_po = stats.poisson.logpmf(x, m).sum()
    return {"r": r, "loglik_NB": ll_nb, "loglik_Poisson": ll_po,
            "AIC_NB": 4 - 2 * ll_nb, "AIC_Poisson": 2 - 2 * ll_po,
            "var_NB": m + m * m / r}


def tabela_contagens(c):
    """Frequências observadas vs. esperadas (Poisson e Binomial Negativa) por número de blocos na hora."""
    nb = ajustar_binneg(c); m = c.mean(); n = len(c)
    ks = np.arange(0, int(c.max()) + 1)
    obs = np.bincount(c.to_numpy(), minlength=len(ks))
    return pd.DataFrame({"k": ks, "observado": obs, "poisson": stats.poisson.pmf(ks, m) * n,
                         "bin_negativa": stats.nbinom.pmf(ks, nb["r"], nb["r"] / (nb["r"] + m)) * n})


# ---------------------------------------------------------------- (g) probabilidade de espera longa
def caudas(t, rng, B, limites=(30, 60, 90)):
    """P(T > x min): empírica vs. modelo Exponencial, com IC de 95% por bootstrap (reamostragem dos intervalos)."""
    n, mu = len(t), t.mean()
    idx = rng.integers(0, n, (B, n))
    amostras = t[idx]
    mus = amostras.mean(axis=1)
    linhas = []
    for x in limites:
        X = x * 60
        emp = (t > X).mean(); mod = math.exp(-X / mu)
        emp_b = (amostras > X).mean(axis=1); mod_b = np.exp(-X / mus)
        linhas.append({"limite_min": x, "n_acima": int((t > X).sum()), "empirica": emp,
                       "emp_ic_inf": float(np.quantile(emp_b, .025)), "emp_ic_sup": float(np.quantile(emp_b, .975)),
                       "modelo_exp": mod, "mod_ic_inf": float(np.quantile(mod_b, .025)),
                       "mod_ic_sup": float(np.quantile(mod_b, .975)),
                       "um_em_cada": float(1 / emp) if emp > 0 else float("nan"),
                       "esperado_exp_n": mod * n})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- (h) ajuste de dificuldade
def por_ciclo(df, coluna="timestamp"):
    """Intervalo médio (min) em cada ciclo de 2016 blocos (alturas // 2016); só ciclos completos.
    Usa a diferença entre o primeiro e o último bloco do ciclo (robusto a timestamps fora de ordem no meio)."""
    g = df.assign(ciclo=df.altura // CICLO).groupby("ciclo")
    linhas = []
    for c, d in g:
        if len(d) < CICLO: continue
        span = d[coluna].iloc[-1] - d[coluna].iloc[0]
        linhas.append({"ciclo": int(c), "altura_ini": int(d.altura.iloc[0]), "data_ini": pd.to_datetime(d.timestamp.iloc[0], unit="s").strftime("%Y-%m-%d"),
                       "intervalo_medio_min": span / (len(d) - 1) / 60, "dificuldade": float(d.difficulty.iloc[0])})
    r = pd.DataFrame(linhas)
    r["blocos_por_hora"] = 60 / r.intervalo_medio_min
    r["desvio_vs_10min_pct"] = 100 * (r.intervalo_medio_min / 10 - 1)
    return r


def teste_ciclos(df, ciclos, rng, B):
    """Teste de permutação: os intervalos médios diferem entre ciclos mais do que o acaso (exponencial) permitiria?
    Estatística: variância entre as médias dos ciclos. Permuta os intervalos entre ciclos. Mais regressão linear
    do intervalo médio contra o índice do ciclo."""
    d = df.assign(ciclo=df.altura // CICLO)
    d["t"] = d.timestamp.diff()
    d = d[(d.t > 0) & d.ciclo.isin(ciclos.ciclo)]
    t, lab = d.t.to_numpy(), d.ciclo.to_numpy()
    cs = np.unique(lab)
    def estat(l):
        return np.var([t[l == c].mean() for c in cs], ddof=1)
    obs = estat(lab)
    nulo = np.array([estat(rng.permutation(lab)) for _ in range(B)])
    reg = stats.linregress(np.arange(len(ciclos)), ciclos.intervalo_medio_min)
    # mudança de dificuldade entre ciclos consecutivos (reflete a variação do hashrate)
    dif = ciclos.dificuldade.to_numpy()
    mud = dif[1:] / dif[:-1] - 1
    return {"n_ciclos": int(len(cs)), "var_obs_s2": float(obs), "p_permutacao": float((1 + (nulo >= obs).sum()) / (B + 1)),
            "nulo_media_s2": float(nulo.mean()), "reg_inclinacao_min_por_ciclo": float(reg.slope),
            "reg_p": float(reg.pvalue), "reg_r2": float(reg.rvalue ** 2),
            "ciclo_min_intervalo": float(ciclos.intervalo_medio_min.min()), "ciclo_max_intervalo": float(ciclos.intervalo_medio_min.max()),
            "mudanca_dificuldade_min_pct": float(100 * mud.min()), "mudanca_dificuldade_max_pct": float(100 * mud.max()),
            "mudanca_dificuldade_total_pct": float(100 * (dif[-1] / dif[0] - 1))}, nulo


def sensibilidade_mediantime(df, ciclos):
    """Repete a taxa por ciclo com mediantime (mediana das 11 horas anteriores; monótona) e compara."""
    cm = por_ciclo(df, "mediantime")
    t = intervalos(df, "mediantime")
    return {"corr_ciclos_timestamp_vs_mediantime": float(np.corrcoef(ciclos.intervalo_medio_min, cm.intervalo_medio_min)[0, 1]),
            "maior_dif_abs_ciclo_min": float((ciclos.intervalo_medio_min.to_numpy() - cm.intervalo_medio_min.to_numpy()).__abs__().max()),
            "mediantime_zeros_pct": float(100 * (t == 0).mean()), "mediantime_negativos": int((t < 0).sum()),
            "mediantime_media_min": float(t[t > 0].mean() / 60), "mediantime_cv_positivos": float(t[t > 0].std() / t[t > 0].mean()),
            "mediantime_media_min_todos": float(t.mean() / 60)}, cm


def sensibilidade_limpeza(df, rng, B=200):
    """Efeito do tratamento dos intervalos <= 0 em média, forma da Gama, KS e P(T>60 min):
    (1) ordenar os instantes [principal]; (2) descartar os não positivos na ordem das alturas; (3) trocá-los por 1 s."""
    bruto = intervalos(df)
    var = {"ordenar": np.diff(np.sort(df.timestamp.to_numpy())).astype(float),
           "descartar": bruto[bruto > 0], "trocar_por_1s": np.where(bruto <= 0, 1.0, bruto)}
    var["ordenar"] = var["ordenar"][var["ordenar"] > 0]
    out = {}
    for k, x in var.items():
        g = stats.gamma.fit(x, floc=0)
        ks_o = ks_exp(x)
        ks_s = np.array([ks_exp(rng.exponential(x.mean(), len(x))) for _ in range(B)])
        out[k] = {"n": int(len(x)), "media_min": float(x.mean() / 60), "forma_gama": float(g[0]),
                  "KS": float(ks_o), "KS_p_boot": float((1 + (ks_s >= ks_o).sum()) / (B + 1)),
                  "P60": float((x > 3600).mean()), "P30": float((x > 1800).mean())}
    out["media_pelo_span_min"] = float((df.timestamp.max() - df.timestamp.min()) / (len(df) - 1) / 60)
    return out


# ---------------------------------------------------------------- (i) Monte Carlo
def indice_dispersao_serie(tempos, n_horas):
    """Índice de dispersão de contagens por hora numa série de instantes (s) simulados."""
    c = np.bincount((tempos // 3600).astype(int))[1:-1]
    return c.var(ddof=1) / c.mean()


def monte_carlo(t, c_obs, rng, B, ks_nulo):
    """Séries exponenciais do mesmo tamanho e média: distribuição nula do índice de dispersão e do KS."""
    n, mu = len(t), t.mean()
    disp = np.empty(B)
    for b in range(B):
        tempos = np.cumsum(rng.exponential(mu, n))
        disp[b] = indice_dispersao_serie(tempos, None)
    ind_obs = c_obs.var(ddof=1) / c_obs.mean()
    return {"B": B, "disp_nulo_media": float(disp.mean()), "disp_nulo_q025": float(np.quantile(disp, .025)),
            "disp_nulo_q975": float(np.quantile(disp, .975)), "disp_obs": float(ind_obs),
            "disp_p_unilateral": float((1 + (disp >= ind_obs).sum()) / (B + 1)),
            "ks_nulo_media": float(ks_nulo.mean()), "ks_nulo_q95": float(np.quantile(ks_nulo, .95))}, disp


def cobertura(n, mu, rng, B_series, B_boot, limite_min=60):
    """Cobertura dos IC (percentil, 95%) por bootstrap quando os dados SÃO exponenciais com média mu:
    IC da média e IC da proporção P(T > limite). Devolve fração de séries cujo IC contém o valor verdadeiro."""
    X = limite_min * 60
    verd_p = math.exp(-X / mu)
    ok_m = ok_p = ok_pm = 0
    for _ in range(B_series):
        x = rng.exponential(mu, n)
        mb = x[rng.integers(0, n, (B_boot, n))].mean(axis=1)
        ok_m += np.quantile(mb, .025) <= mu <= np.quantile(mb, .975)
        k = (x > X).sum()
        pb = rng.binomial(n, k / n, B_boot) / n        # bootstrap exato de uma proporção
        ok_p += np.quantile(pb, .025) <= verd_p <= np.quantile(pb, .975)
        pm = np.exp(-X / mb)                           # IC do modelo (via média reamostrada)
        ok_pm += np.quantile(pm, .025) <= verd_p <= np.quantile(pm, .975)
    return {"n": n, "series": B_series, "cobertura_media": ok_m / B_series,
            "cobertura_prop_empirica": ok_p / B_series, "cobertura_prop_modelo": ok_pm / B_series}


# ---------------------------------------------------------------- execução completa
def _num(o):
    if isinstance(o, dict): return {k: _num(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_num(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o


def executar():
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEMENTE)
    df = carregar()
    t, info = limpeza(df)
    R = {"semente": SEMENTE, "RAPIDO": RAPIDO, "limpeza": info}
    d0 = lambda x: pd.to_datetime(x, unit="s").strftime("%Y-%m-%d")
    R["janela"] = {"altura_ini": int(df.altura.iloc[0]), "altura_fim": int(df.altura.iloc[-1]),
                   "data_ini": d0(df.timestamp.min()), "data_fim": d0(df.timestamp.max())}
    R["sens_limpeza"] = sensibilidade_limpeza(df, rng)
    R["descritiva"] = descritiva(t)
    tab, par = ajustar_modelos(t); tab.to_csv(RES / "modelos-aic-bic.csv", index=False)
    R["exp"] = {"media_min": float(t.mean() / 60), "taxa_por_hora": float(3600 / t.mean())}
    R["gama"] = razao_verossimilhanca_gama(t, par)
    R["weibull_forma"] = float(par["Weibull"][0])
    R["melhor_AIC"] = tab.sort_values("AIC").modelo.iloc[0]
    R["ajuste"], ks_s = bootstrap_parametrico(t, rng, B_BOOT)
    dados_qq(t).to_csv(RES / "qq-dados.csv", index=False)
    ausencia_memoria(t, rng, B_BOOT).to_csv(RES / "ausencia-memoria.csv", index=False)
    c = contagem_por_hora(df)
    c.rename("blocos").to_csv(RES / "contagem-por-hora.csv", header=True)
    R["contagem"] = teste_dispersao(c)
    R["contagem"]["binneg"] = ajustar_binneg(c)
    tabela_contagens(c).to_csv(RES / "contagem-vs-poisson.csv", index=False)
    caudas(t, rng, B_BOOT).to_csv(RES / "caudas.csv", index=False)
    ciclos = por_ciclo(df); ciclos.to_csv(RES / "ciclos.csv", index=False)
    R["ciclos"], nulo = teste_ciclos(df, ciclos, rng, B_BOOT)
    np.save(RES / "_nulo_ciclos.npy", nulo)
    # índice de dispersão ajustado pela taxa de cada ciclo (descontando o reajuste de dificuldade)
    d = df.assign(ciclo=df.altura // CICLO); hr = d.timestamp // 3600
    lam = d.groupby(hr).ciclo.agg(lambda s: s.mode().iloc[0]).reindex(c.index)
    taxa = ciclos.set_index("ciclo").blocos_por_hora
    lam_h = lam.map(taxa)
    ok = lam_h.notna()
    R["contagem"]["indice_ajustado_por_ciclo"] = float((((c[ok] - lam_h[ok]) ** 2) / lam_h[ok]).sum() / (ok.sum() - 1))
    R["contagem"]["horas_ajustadas"] = int(ok.sum())
    R["mediantime"], cm = sensibilidade_mediantime(df, ciclos)
    cm.to_csv(RES / "ciclos-mediantime.csv", index=False)
    R["mc"], disp = monte_carlo(t, c, rng, B_MC, ks_s)
    pd.DataFrame({"indice_dispersao": disp}).to_csv(RES / "mc-dispersao-nula.csv", index=False)
    pd.DataFrame({"ks": ks_s}).to_csv(RES / "mc-ks-nulo.csv", index=False)
    R["cobertura"] = [cobertura(len(t), t.mean(), rng, B_COB, 200), cobertura(500, t.mean(), rng, B_COB * 3, 500)]
    pd.DataFrame(R["cobertura"]).to_csv(RES / "mc-cobertura.csv", index=False)
    (RES / "resumo.json").write_text(json.dumps(_num(R), indent=2, ensure_ascii=False, default=str))
    return R


if __name__ == "__main__":
    r = executar()
    print(json.dumps(_num(r), indent=2, ensure_ascii=False, default=str))
