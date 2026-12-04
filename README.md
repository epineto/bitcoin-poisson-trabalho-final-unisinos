# Os blocos da Rede Bitcoin chegam como um processo de Poisson?

Trabalho final de **Probabilidade e Inferência Estatística**, PPGCA/Unisinos 2026/2 (Prof. Dr. Daniel Capella Zanotta). Autor: Epitácio Vicente do Nascimento Neto. Apresentação em 04/12/2026.

**Laboratório interativo:** https://epineto.github.io/bitcoin-poisson-unisinos/ (código: https://github.com/epineto/bitcoin-poisson-unisinos)

## Pergunta
Com dados reais, os blocos da Rede Bitcoin chegam "ao acaso", como num processo de Poisson? Três perguntas mensuráveis:
1. Os intervalos entre blocos seguem a distribuição Exponencial (média-alvo de 10 min)?
2. A contagem de blocos por hora segue a distribuição de Poisson?
3. Qual a chance de uma espera acima de 30, 60 e 90 min, com margem de erro?

## Conteúdo
| Pasta | Conteúdo |
|---|---|
| [`slides/`](slides/Slides-Trabalho-Final-Probabilidade.pdf) | Apresentação (PDF, 10 slides) |
| [`relatorio/`](relatorio/Relatorio-Trabalho-Final-Probabilidade.pdf) | Relatório (PDF, 7 páginas) |
| [`codigo/`](codigo/) | `analise.py` (funções), `baixar-dados.py` (download), `figuras.py`, notebook executado e seu construtor |
| [`dados/`](dados/) | `blocos.csv` (20.000 blocos), `LEIAME-DADOS.txt` (origem, parâmetros, SHA-256) e `download.log` |
| [`resultados/`](resultados/) | CSV e `resumo.json` com os números citados |
| [`figuras/`](figuras/) | Gráficos em PNG |

## Dados
- Fonte: API pública `https://mempool.space/api/v1/blocks/{altura}`.
- Janela: 20.000 blocos consecutivos, alturas 956.812 a 976.811 (05/07/2026 a 21/11/2026), sem blocos ausentes.
- Colunas: altura, timestamp, mediantime, tx_count, difficulty.
- SHA-256 de `dados/blocos.csv`: `cf5f75ce34ccde73e8b1d2db26b15d7d97e13fba02be2850a06c0a8f8af9ef38`.
- O horário do bloco é declarado pelo minerador: 641 dos 19.999 intervalos (3,2%) ficaram negativos ou nulos. O tratamento adotado ordena os horários; descartar e trocar por 1 s foram testados como sensibilidade.

## Métodos da apresentação e onde estão
| Método | Função em `codigo/analise.py` | Resultado em `resultados/` |
|---|---|---|
| Média, desvio-padrão e mediana dos intervalos (Exponencial) | `descritiva` | `resumo.json` |
| Histograma e função de sobrevivência vs. Exponencial | `descritiva`, `dados_qq` | `qq-dados.csv`, `figuras/` |
| Contagem por hora e índice de dispersão | `contagem_por_hora`, `teste_dispersao` | `contagem-por-hora.csv` |
| Teste de hipóteses para a Poisson | `tabela_contagens` | `contagem-vs-poisson.csv` |
| Probabilidade condicional vs. simples (teste da memória) | `ausencia_memoria` | `ausencia-memoria.csv` |
| Chance de espera longa, observado vs. esperado | `caudas` | `caudas.csv` |
| Bootstrap para intervalos de confiança | `caudas`, `ausencia_memoria` | `caudas.csv`, `ausencia-memoria.csv` |
| Ciclos de dificuldade (2.016 blocos) e teste por simulação | `por_ciclo`, `teste_ciclos` | `ciclos.csv` |
| Sensibilidade ao horário (mediantime e tratamento dos negativos) | `sensibilidade_mediantime`, `sensibilidade_limpeza` | `ciclos-mediantime.csv`, `resumo.json` |
| Monte Carlo do índice de dispersão | `monte_carlo` | `mc-dispersao-nula.csv` |
| Cobertura dos intervalos de confiança | `cobertura` | `mc-cobertura.csv` |

O relatório e o código também trazem análises complementares que não entraram na apresentação (comparação de modelos alternativos e testes de aderência adicionais). Por isso `resumo.json` guarda o registro numérico completo da execução.

## Principais resultados
- **Intervalos:** média de 9,96 min e desvio de 10,10 min (na Exponencial os dois são iguais; razão de 1,01). Mediana de 6,8 min observada contra 6,9 prevista.
- **Contagem por hora:** 3.318 horas completas, média de 6,02 blocos e índice de dispersão de 1,04 (Poisson: 1,00). O teste de hipóteses não rejeita a Poisson (p = 0,52).
- **Memória:** as diferenças entre a probabilidade condicional e a simples ficam entre −0,5 e +2,5 pontos percentuais; em 3 dos 7 pares o intervalo exclui o zero, o que pede cautela.
- **Espera longa:** acima de 30 min, 5,20% contra 4,92% esperado; acima de 60 min, 59 casos contra 48; acima de 90 min só 2 casos, sem conclusão possível.
- **Dificuldade:** o intervalo médio varia de 9,45 a 11,01 min entre os 9 ciclos de 2.016 blocos; o último ciclo ficou 10% mais lento que o alvo.
- **Monte Carlo:** o índice 1,04 está dentro da faixa do acaso, mas no limite (p = 0,050). O intervalo por bootstrap de um evento raro com 500 blocos cobre só 70,5% das vezes.

## Como reproduzir
Python 3 com numpy, scipy, pandas, matplotlib e statsmodels. A partir de `codigo/`:
```
python -m jupyter nbconvert --to notebook --execute Trabalho-Final-Bitcoin-Poisson.ipynb
```
O notebook lê `dados/blocos.csv`, usa sementes fixas e leva cerca de 1 minuto. Com `RAPIDO=1` roda mais depressa, com menos repetições e números um pouco diferentes. No Colab, abrir o notebook e executar a célula de preparação. Um novo download (`python baixar-dados.py [N_BLOCOS]`) produz números diferentes dos reportados.

## Limitações
- Um único período de 4,5 meses.
- O horário declarado tem ruído; ordenar os horários é uma correção, não uma verdade.
- A taxa varia entre ciclos, o que explica em parte o pequeno excesso de esperas longas.
- Com amostras grandes, qualquer teste detecta desvios pequenos; o tamanho do desvio pesa mais que o p-valor.
- Os resultados não indicam causalidade e nada dizem sobre a moeda ou o mercado.

## Licença
[MIT](LICENSE).
