"""Gera Trabalho-Final-Bitcoin-Poisson.ipynb (sem saídas). Uso: python construir-notebook.py"""
from pathlib import Path
import nbformat as nbf

AQUI = Path(__file__).resolve().parent
FONTE = (AQUI / "analise.py").read_text()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Os blocos do Bitcoin chegam como um processo de Poisson?
**Probabilidade e Inferência Estatística, PPGCA/Unisinos, 2026/2** · Trabalho final individual · Epitácio Vicente do Nascimento Neto

**Pergunta.** O tempo entre dois blocos consecutivos do Bitcoin se comporta como o de um processo de Poisson, isto é, com intervalos Exponenciais (média próxima de 10 min) e contagem de blocos por hora seguindo a Poisson? Qual a chance de uma espera longa (30, 60, 90 min)? E o reajuste de dificuldade a cada 2.016 blocos muda o ritmo?

**Ideia em uma frase.** Se os blocos surgem "ao acaso, sem memória, a uma taxa constante", o tempo entre eles é Exponencial e o número por hora é Poisson. O notebook confere isso com 20.000 blocos reais.

**Roteiro (uma seção por pergunta).**
1. Dados e o problema da hora declarada
2. Intervalos entre blocos e o modelo Exponencial
3. Ausência de memória
4. Contagem por hora e a Poisson
5. Probabilidade de espera longa
6. Dificuldade e hashrate (o ritmo muda?)
7. Monte Carlo (o que o acaso sozinho produziria)
8. Conclusões e limitações

**Onde estão os critérios da planilha:** objetivo (esta célula), dados (seção 1), método (seções 2 a 7), resultados (interpretação ao fim de cada seção), conclusão e limitações (seção 8).
""")

md("## 0. Preparação\nA célula abaixo escolhe o modo. `RAPIDO = True` reduz as repetições de bootstrap e Monte Carlo (e, no Colab sem arquivo de dados, baixa menos blocos); os números mudam um pouco. O modo completo roda em cerca de 1 minuto.")
code('''
import os
RAPIDO = False  # @param {type:"boolean"}
RAPIDO = os.environ.get("RAPIDO", "1" if RAPIDO else "0") == "1"
os.environ["RAPIDO"] = "1" if RAPIDO else "0"   # lido pelo módulo analise.py
print("Modo RAPIDO:", RAPIDO)
''')
code('''
# Dependências: instala só o que faltar (no Colab, em geral nada).
import importlib.util, subprocess, sys
pacotes = (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("matplotlib", "matplotlib"), ("requests", "requests"))
faltam = [p for p, m in pacotes if importlib.util.find_spec(m) is None]
if faltam:
    subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", *faltam])
print("dependências OK; instaladas agora:", faltam or "nenhuma")
''')
md("""
A célula seguinte grava o módulo `analise.py` (funções pequenas de estatística usadas ao longo do notebook). Com isso o notebook é autossuficiente: no Colab basta executar, sem enviar outros arquivos. Localmente, o conteúdo é idêntico ao do arquivo da pasta `codigo/`.
""")
cells.append(nbf.v4.new_code_cell("%%writefile analise.py\n" + FONTE.rstrip("\n")))
code('''
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, ".")
import analise as A

AZUL, AZUL2, VERM, VERDE, CINZA, CLARO = "#1D2369", "#4A5AB8", "#C0392B", "#2E7D5B", "#666666", "#E9ECF3"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "axes.titlecolor": AZUL, "axes.grid": True, "grid.color": CLARO,
                     "axes.edgecolor": CINZA, "font.size": 10})
br = lambda x, n=2: f"{x:,.{n}f}".replace(",", "X").replace(".", ",").replace("X", ".")   # vírgula decimal
mil = lambda n: f"{int(n):,}".replace(",", ".")                                    # separador de milhar
print("Sementes fixas: SEMENTE =", A.SEMENTE, "| bootstrap B =", A.B_BOOT, "| Monte Carlo B =", A.B_MC)
''')

md("""
## 1. Dados e o problema da hora declarada
**Fonte.** API pública do mempool.space: cada bloco traz altura, `timestamp` (hora declarada pelo minerador), `mediantime` e dificuldade. A janela usada tem 20.000 blocos consecutivos (cerca de 4,5 meses).

**Cuidado importante.** O `timestamp` é escrito pelo minerador e pode sair de ordem: um bloco posterior pode ter hora anterior ao bloco anterior. Isso gera intervalos negativos ou nulos, que não existem fisicamente. Três tratamentos são comparados:
1. **ordenar** os horários e medir a distância entre vizinhos (preserva o tempo total da janela; é o tratamento principal);
2. **descartar** os intervalos não positivos;
3. **trocar** esses intervalos por 1 s.

O código procura `dados/blocos.csv` (ao lado do notebook). Se não existir (caso típico do Colab), baixa os blocos do mempool.space; se a rede falhar, pede o envio do arquivo.
""")
code('''
def obter_blocos(n=None):
    """Usa dados/blocos.csv se existir; senão baixa do mempool.space (15 blocos por chamada, com pausa e nova tentativa)."""
    for p in (Path("dados/blocos.csv"), Path("../dados/blocos.csv")):
        if p.exists():
            print("usando", p); return A.carregar(p)
    import requests, time
    n = n or (3000 if RAPIDO else 20000)
    print(f"dados/blocos.csv não encontrado: baixando {n} blocos de mempool.space (pode levar alguns minutos)")
    try:
        topo = int(requests.get("https://mempool.space/api/blocks/tip/height", timeout=30).text) - 6
        linhas, h = [], topo
        while len(linhas) < n:
            for k in range(8):
                r = requests.get(f"https://mempool.space/api/v1/blocks/{h}", timeout=30)
                if r.status_code == 200: break
                time.sleep(min(2 ** k, 60))
            else:
                raise RuntimeError("falha repetida na API")
            linhas += [(b["height"], b["timestamp"], b["mediantime"], b["tx_count"], b["difficulty"]) for b in r.json()]
            h -= 15; time.sleep(0.35)
        df = pd.DataFrame(linhas, columns=["altura", "timestamp", "mediantime", "tx_count", "difficulty"]).drop_duplicates("altura")
        df = df.sort_values("altura").tail(n)
        Path("dados").mkdir(exist_ok=True); df.to_csv("dados/blocos.csv", index=False)
        return A.carregar("dados/blocos.csv")
    except Exception as e:
        print("download falhou:", e)
        from google.colab import files        # fallback: enviar blocos.csv manualmente
        files.upload(); return A.carregar("blocos.csv")

df = obter_blocos()
rng = np.random.default_rng(A.SEMENTE)       # um único gerador, usado em ordem ao longo do notebook
t, info = A.limpeza(df)                      # intervalos (s) após ordenar os horários
sens = A.sensibilidade_limpeza(df, rng)
print(f"{mil(info['n_blocos'])} blocos, alturas {mil(df.altura.iloc[0])} a {mil(df.altura.iloc[-1])}")
print(f"Intervalos não positivos: {info['n_nao_positivos']} de {mil(info['n_intervalos'])} ({br(info['pct_nao_positivos'],1)}%): "
      f"{info['n_negativos']} negativos e {info['n_zeros']} zeros")
tab = pd.DataFrame({k: {"n usado": v["n"], "média (min)": round(v["media_min"], 2), "forma da Gama": round(v["forma_gama"], 3),
                        "KS p (bootstrap)": round(v["KS_p_boot"], 3)} for k, v in sens.items() if isinstance(v, dict)}).T
tab
''')
md("""
**Interpretação.** Cerca de 3% dos intervalos saem negativos ou nulos. Descartá-los tira justamente intervalos curtos e infla a média; trocá-los por 1 s cria um excesso de intervalos minúsculos. Ordenar os horários mantém o tempo total e dá a média mais próxima do alvo do protocolo (10 min). Na execução completa: média de 9,96 min ao ordenar, 10,36 ao descartar e 10,03 ao trocar por 1 s. **A escolha altera a conclusão** (o KS rejeita fortemente a Exponencial nos outros dois tratamentos), por isso é declarada e testada como sensibilidade. A partir daqui, usa-se o tratamento por ordenação.
""")

md("""
## 2. Intervalos entre blocos e o modelo Exponencial
**Ideia.** Na Exponencial, a média e o desvio-padrão são iguais, a mediana vale cerca de 69% da média (ln 2) e a curva é mais alta perto de zero e decai rápido. O parâmetro é estimado por **máxima verossimilhança** (o valor que torna os dados mais prováveis); para a Exponencial, é simplesmente a média. Comparam-se Exponencial, Gama, Weibull e log-normal por **AIC e BIC** (quanto menor, melhor; penalizam parâmetros extras). Em seguida, o teste de **Kolmogorov-Smirnov (KS)** mede a maior distância entre a curva observada e a do modelo; como a média foi estimada dos próprios dados, o p-valor correto vem de um **bootstrap paramétrico** (simular muitas séries do modelo e reestimar a cada vez).
""")
code('''
d = A.descritiva(t)
print(f"média {br(d['media_min'])} min | desvio {br(d['desvio_min'])} min | razão desvio/média {br(d['cv'])}")
print(f"mediana {br(d['mediana_min'],1)} min (teórica da Exponencial: {br(d['mediana_teorica_exp'],1)}) | assimetria {br(d['assimetria'])}")
tab_aic, par = A.ajustar_modelos(t)
print(tab_aic[["modelo", "k_parametros", "AIC", "BIC", "dAIC", "dBIC"]].round(1).to_string(index=False))
g = A.razao_verossimilhanca_gama(t, par)
print(f"\\nForma da Gama = {br(g['forma_gama'],3)} (1 = Exponencial); razão de verossimilhança p = {br(g['p_valor'])}")
aj, ks_s = A.bootstrap_parametrico(t, rng, A.B_BOOT)
print(f"KS = {br(aj['KS_obs'],4)} | crítico de 5% sob o modelo = {br(aj['KS_nulo_q95'],4)} | p (bootstrap) = {br(aj['KS_p_boot'],3)} "
      f"| p ingênuo = {br(aj['KS_p_ingenuo'],2)} | Anderson-Darling p = {br(aj['AD_p_boot'],3)}")

m = t / 60
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(m, bins=np.arange(0, 70, 2), density=True, color=AZUL2, alpha=.85, label="blocos reais")
x = np.linspace(0, 70, 300); ax[0].plot(x, stats.expon.pdf(x, scale=m.mean()), color=VERM, lw=2.2, label="Exponencial ajustada")
ax[0].set(xlabel="minutos entre blocos", ylabel="densidade", title="Intervalos: dados contra o modelo"); ax[0].legend(frameon=False)
qq = A.dados_qq(t)
ax[1].plot(qq.q_exp_min, qq.q_emp_min, ".", color=AZUL2, ms=4); lim = qq.q_exp_min.max()
ax[1].plot([0, lim], [0, lim], color=VERM, lw=1.6); ax[1].set(xlabel="quantil da Exponencial (min)", ylabel="quantil observado (min)", title="QQ-plot: colado na diagonal")
plt.tight_layout(); plt.show()
''')
md("""
**Interpretação.** A média (9,96 min) e o desvio (10,10 min) são quase iguais (razão 1,01), como a Exponencial exige, e a mediana observada (6,8 min) coincide com a teórica (6,9). AIC e BIC escolhem a Exponencial: a Gama não melhora (forma 1,004; p = 0,67) e a log-normal é bem pior. O KS com bootstrap dá p = 0,035 (Anderson-Darling: 0,030): há um desvio pequeno, detectável porque são 20.000 observações. O p-valor "ingênuo" (0,16) enganaria, pois ignora que a média foi estimada. **Leitura prática:** a Exponencial é uma excelente aproximação, com desvio pequeno e estatisticamente detectável.
""")

md("""
## 3. Ausência de memória
**Ideia.** Uma propriedade típica da Exponencial: quem já esperou *s* minutos tem a mesma chance de esperar mais *t* minutos que quem acabou de chegar, ou seja, P(T > s+t | T > s) = P(T > t). Para cada par (s, t) calcula-se a diferença entre as duas probabilidades, com intervalo de 95% por bootstrap (reamostrar os intervalos com reposição).
""")
code('''
am = A.ausencia_memoria(t, rng, A.B_BOOT)
am["difer. (p.p.)"] = (100 * am.diferenca).round(1); am["IC95 (p.p.)"] = [f"{100*a:.1f} a {100*b:.1f}" for a, b in zip(am.ic_inf, am.ic_sup)]
am["exclui zero?"] = np.where((am.ic_inf > 0) | (am.ic_sup < 0), "sim", "não")
print(am[["s_min", "t_min", "n_sobreviventes", "P_condicional", "P_incondicional", "difer. (p.p.)", "IC95 (p.p.)", "exclui zero?"]].round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
y = np.arange(len(am)); ax.errorbar(100 * am.diferenca, y, xerr=[100 * (am.diferenca - am.ic_inf), 100 * (am.ic_sup - am.diferenca)], fmt="o", color=AZUL2, ecolor=AZUL2, capsize=3)
ax.axvline(0, color=VERM, lw=1.6); ax.set_yticks(y, [f"s={s}, t={u}" for s, u in zip(am.s_min, am.t_min)]); ax.invert_yaxis()
ax.set(xlabel="P(condicional) - P(incondicional), em pontos percentuais", title="Ausência de memória: diferenças perto de zero"); plt.tight_layout(); plt.show()
''')
md("""
**Interpretação.** As diferenças ficam entre -0,5 e +2,5 pontos percentuais: esperar 10 ou 20 min quase não muda a chance de esperar mais. Em 3 dos 7 pares o intervalo exclui o zero (por exemplo, s = 10 e t = 10: 37,5% contra 36,1%), sempre com a espera condicional um pouco maior. Com vários testes, o achado pede cautela; é um efeito pequeno, compatível com taxa que varia um pouco ao longo do tempo (seção 6).
""")

md("""
## 4. Contagem por hora e a Poisson
**Ideia.** Se os intervalos são Exponenciais, o número de blocos em janelas de 1 hora é Poisson, cuja variância é igual à média. O **índice de dispersão** (variância dividida pela média) vale 1 na Poisson; acima de 1 indica "agrupamento" (taxa variando), abaixo de 1 indica regularidade. Usa-se também o **qui-quadrado de aderência** e a **Binomial Negativa** (que permite variância maior) como alternativa.
""")
code('''
c = A.contagem_por_hora(df)
r = A.teste_dispersao(c); nb = A.ajustar_binneg(c)
print(f"{mil(r['n_horas'])} horas completas | média {br(r['media'])} | variância {br(r['variancia'])} | índice de dispersão {br(r['indice_dispersao'])} (p = {br(r['p_dispersao_bilateral'],3)})")
print(f"Aderência à Poisson: qui-quadrado {br(r['chi2_aderencia'],1)} com {r['gl_aderencia']} gl, p = {br(r['p_aderencia'])}")
print(f"AIC Poisson {br(nb['AIC_Poisson'],1)} | AIC Binomial Negativa {br(nb['AIC_NB'],1)}")
tc = A.tabela_contagens(c)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(tc.k, tc.observado, color=AZUL2, alpha=.85, label="horas observadas"); ax.plot(tc.k, tc.poisson, "o-", color=VERM, lw=2, label="Poisson esperada")
ax.set(xlabel="blocos na hora", ylabel="número de horas", title="Blocos por hora: dados contra a Poisson"); ax.legend(frameon=False); plt.tight_layout(); plt.show()
''')
md("""
**Interpretação.** Em 3.318 horas, a média é 6,02 blocos e a variância 6,27: índice 1,04 (p = 0,093). O qui-quadrado não rejeita a Poisson (p = 0,52) e a Binomial Negativa não ganha (AIC 15.424,4 contra 15.425,2). **Resultado nulo:** a contagem por hora é compatível com Poisson, com no máximo um leve excesso de dispersão.
""")

md("""
## 5. Probabilidade de espera longa
**Ideia.** A pergunta prática: com que frequência passa-se de 30, 60 ou 90 min sem bloco? Compara-se a frequência observada com a prevista pela Exponencial, P(T > x) = exp(-x / média), com intervalos de 95% por bootstrap.
""")
code('''
cd = A.caudas(t, rng, A.B_BOOT)
cd["observado (%)"] = (100 * cd.empirica).round(3); cd["modelo (%)"] = (100 * cd.modelo_exp).round(3)
cd["IC95 modelo (%)"] = [f"{100*a:.3f} a {100*b:.3f}" for a, b in zip(cd.mod_ic_inf, cd.mod_ic_sup)]
cd["esperados"] = cd.esperado_exp_n.round(0).astype(int)
print(cd[["limite_min", "n_acima", "esperados", "observado (%)", "modelo (%)", "IC95 modelo (%)"]].to_string(index=False))
xs = np.sort(m); S = 1 - np.arange(1, len(xs) + 1) / len(xs)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.semilogy(xs, S, color=AZUL2, lw=2, label="observado"); ax.semilogy(xs, np.exp(-xs / m.mean()), color=VERM, lw=1.6, ls="--", label="Exponencial")
ax.set(xlabel="minutos", ylabel="P(T > x) (escala log)", title="Probabilidade de esperar mais de x minutos", ylim=(1e-4, 1)); ax.legend(frameon=False); plt.tight_layout(); plt.show()
''')
md("""
**Interpretação.** Acima de 30 min: 5,20% observado contra 4,92% do modelo (cerca de 1 intervalo em 19). Acima de 60 min: 0,295% (59 casos) contra 0,242% (48 esperados): há um excesso discreto de esperas longas. Acima de 90 min só há 2 casos, e o intervalo de confiança é largo demais para distinguir qualquer coisa.
""")

md("""
## 6. Dificuldade e hashrate: o ritmo muda?
**Ideia.** O protocolo ajusta a dificuldade a cada 2.016 blocos para manter 10 min por bloco, mas o poder de mineração (hashrate) varia no meio do caminho. Calcula-se o intervalo médio de cada ciclo completo e usa-se um **teste de permutação** (embaralhar os intervalos entre ciclos e ver se as médias diferem mais que o acaso). Como verificação, repete-se a taxa com o `mediantime`, que não sai de ordem.
""")
code('''
ci = A.por_ciclo(df)
tc_, nulo = A.teste_ciclos(df, ci, rng, A.B_BOOT)
mm, cm = A.sensibilidade_mediantime(df, ci)
print(ci[["ciclo", "data_ini", "intervalo_medio_min", "desvio_vs_10min_pct"]].round(2).to_string(index=False))
print(f"\\nPermutação: p = {br(tc_['p_permutacao'],3)} | tendência linear: {br(tc_['reg_inclinacao_min_por_ciclo'],3)} min por ciclo (p = {br(tc_['reg_p'])})")
print(f"Correlação por ciclo, timestamp vs mediantime: {br(mm['corr_ciclos_timestamp_vs_mediantime'],3)}")
fig, ax = plt.subplots(figsize=(8, 3.6))
cores = [VERM if v > 10 else AZUL2 for v in ci.intervalo_medio_min]
ax.bar(ci.data_ini, ci.intervalo_medio_min, color=cores); ax.axhline(10, color=CINZA, ls="--", lw=1.5)
ax.set(ylim=(8.5, 11.5), ylabel="intervalo médio (min)", title="Intervalo médio por ciclo de 2.016 blocos (alvo: 10 min)")
plt.xticks(rotation=30); plt.tight_layout(); plt.show()
''')
md("""
**Interpretação.** Nos 9 ciclos completos, o intervalo médio varia de 9,45 a 11,01 min, mais do que o acaso permitiria (permutação, p = 0,001): o processo **não é estritamente estacionário**. Não há tendência linear (p = 0,77). O ciclo mais recente (início em 29/10) ficou em 11,0 min, cerca de 10% acima do alvo; a causa (hashrate) não é verificada aqui. O `mediantime` dá praticamente os mesmos valores (correlação 0,999). Taxa variando entre ciclos ajuda a explicar o leve excesso de esperas longas e de dispersão.
""")

md("""
## 7. Monte Carlo: o que o acaso sozinho produziria
**Ideia.** Para saber se 1,04 de índice de dispersão é "grande", simulam-se muitas séries realmente Exponenciais do mesmo tamanho e mede-se o índice de cada uma. Também se verifica a **cobertura** dos intervalos de confiança: se os dados fossem Exponenciais, quantas vezes o IC de 95% acertaria o valor verdadeiro?
""")
code('''
mc, disp = A.monte_carlo(t, c, rng, A.B_MC, ks_s)
print(f"Índice de dispersão sob o modelo: 95% central de {br(mc['disp_nulo_q025'],3)} a {br(mc['disp_nulo_q975'],3)} | observado {br(mc['disp_obs'],3)} | p unilateral = {br(mc['disp_p_unilateral'],3)}")
cob = [A.cobertura(len(t), t.mean(), rng, A.B_COB, 200), A.cobertura(500, t.mean(), rng, A.B_COB * 3, 500)]
for k in cob:
    print(f"n = {mil(k['n'])}: IC da média cobre {br(100*k['cobertura_media'],2)}% | IC da proporção P(T>60) por bootstrap cobre {br(100*k['cobertura_prop_empirica'],1)}%")
fig, ax = plt.subplots(figsize=(7.5, 3.5))
ax.hist(disp, bins=40, color=AZUL2, alpha=.85); ax.axvline(mc["disp_obs"], color=VERM, lw=2.2)
ax.text(mc["disp_obs"], ax.get_ylim()[1] * .92, "  observado", color=VERM, ha="left")
ax.set(xlabel="índice de dispersão", ylabel="séries simuladas", title="Índice de dispersão sob o modelo Exponencial"); plt.tight_layout(); plt.show()
''')
md("""
**Interpretação.** Com 2.000 séries simuladas, o índice de dispersão varia de 0,95 a 1,05 (95% central); o observado (1,04) está dentro, no limite superior (p unilateral = 0,050). Quanto à cobertura, o IC de 95% da média acerta 94,3% das vezes (n grande). Já o IC por bootstrap da proporção P(T > 60 min) acerta 92,0% com n grande e apenas 70,5% com n = 500: **evento raro com amostra pequena torna esse IC pouco confiável.**
""")

md("""
## 8. Conclusões e limitações
**Conclusões.**
- Os blocos chegam **quase** como um processo de Poisson: intervalos Exponenciais (AIC/BIC preferem a Exponencial; razão desvio/média 1,01) e contagem por hora compatível com Poisson (dispersão 1,04; p = 0,52).
- O desvio existe e é pequeno: KS com bootstrap p = 0,035, leve excesso de esperas longas (59 contra 48 esperados acima de 60 min) e ausência de memória levemente positiva.
- O ritmo varia entre ciclos de dificuldade (9,45 a 11,01 min), o que é coerente com taxa não constante e com o pequeno desvio observado.

**Limitações.**
- Um único período de 4,5 meses; nada garante o mesmo comportamento em outros períodos.
- A hora do bloco é declarada pelo minerador; ordenar os horários é uma correção, não a verdade, e o resultado depende dela (seção 1).
- Com 20.000 observações, qualquer teste detecta desvios minúsculos: o tamanho do desvio importa mais que o p-valor.
- Os resultados descrevem ajuste a um modelo, sem relação causal, e nada dizem sobre preço ou mercado.

**Referências.** Nakamoto (2008), *Bitcoin: A Peer-to-Peer Electronic Cash System*; Ross, *Introduction to Probability Models*; Casella e Berger, *Statistical Inference*. Dados: mempool.space.
""")
code('''
# Conferência final: os números deste notebook contra resultados/resumo.json (quando o arquivo existe e o modo é completo).
rp = next((p for p in (Path("../resultados/resumo.json"), Path("resultados/resumo.json")) if p.exists()), None)
if rp and not RAPIDO:
    R = json.loads(rp.read_text())
    checks = {"média (min)": (t.mean() / 60, R["exp"]["media_min"]), "KS p bootstrap": (aj["KS_p_boot"], R["ajuste"]["KS_p_boot"]),
              "índice de dispersão": (r["indice_dispersao"], R["contagem"]["indice_dispersao"]), "p permutação": (tc_["p_permutacao"], R["ciclos"]["p_permutacao"]),
              "p unilateral MC": (mc["disp_p_unilateral"], R["mc"]["disp_p_unilateral"]), "cobertura prop n=500": (cob[1]["cobertura_prop_empirica"], R["cobertura"][1]["cobertura_prop_empirica"])}
    for k, (a, b) in checks.items():
        print(f"{k:24s} notebook {a:.6f} | resumo.json {b:.6f} | {'OK' if abs(a - b) < 1e-9 else 'DIFERE'}")
else:
    print("Conferência ignorada (sem resumo.json ou modo RAPIDO).")
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, AQUI / "_nb_sem_saidas.ipynb")
print("ok", len(cells), "células")
