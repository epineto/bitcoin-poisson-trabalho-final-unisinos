"""Baixa uma janela contínua de blocos do Bitcoin via API pública do mempool.space.

Uso: python baixar-dados.py [N_BLOCOS]   (padrão 20000)
Cada chamada devolve 15 blocos. O script pausa entre chamadas, repete com espera
crescente (backoff) em caso de erro/limite e retoma de onde parou (arquivo parcial).
Saídas: ../dados/blocos.csv e ../dados/LEIAME-DADOS.txt
"""
import csv, hashlib, sys, time, datetime as dt
from pathlib import Path
import requests

BASE = "https://mempool.space/api"
DADOS = Path(__file__).resolve().parent.parent / "dados"
PARCIAL = DADOS / "blocos_parcial.csv"
FINAL = DADOS / "blocos.csv"
CAMPOS = ["altura", "timestamp", "mediantime", "tx_count", "difficulty"]
PAUSA = 0.35  # segundos entre chamadas (educado)


def pegar(url, tentativas=8):
    espera = 2.0
    for k in range(tentativas):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "trabalho-academico-probabilidade"})
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code} em {url}; esperando {espera:.0f}s", flush=True)
        except requests.RequestException as e:
            print(f"  erro {type(e).__name__}; esperando {espera:.0f}s", flush=True)
        time.sleep(espera)
        espera = min(espera * 2, 120)
    raise RuntimeError(f"Falha após {tentativas} tentativas: {url}")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    DADOS.mkdir(exist_ok=True)
    topo = int(requests.get(f"{BASE}/blocks/tip/height", timeout=30).text)
    fim = topo - 6          # evita blocos recentes sujeitos a reorganização
    ini = fim - n + 1
    linhas = {}
    if PARCIAL.exists():  # retomada
        with open(PARCIAL) as f:
            for r in csv.DictReader(f):
                linhas[int(r["altura"])] = r
        print(f"Retomando: {len(linhas)} blocos já salvos")
    altura = fim
    t0 = time.time()
    while altura >= ini:
        if altura in linhas:
            altura -= 15
            continue
        for b in pegar(f"{BASE}/v1/blocks/{altura}"):
            if ini <= b["height"] <= fim:
                linhas[b["height"]] = {"altura": b["height"], "timestamp": b["timestamp"],
                                       "mediantime": b["mediantime"], "tx_count": b["tx_count"],
                                       "difficulty": b["difficulty"]}
        altura -= 15
        if len(linhas) % 600 < 15:
            with open(PARCIAL, "w", newline="") as f:
                w = csv.DictWriter(f, CAMPOS); w.writeheader()
                for h in sorted(linhas): w.writerow(linhas[h])
            print(f"{len(linhas)}/{n} blocos ({time.time()-t0:.0f}s)", flush=True)
        time.sleep(PAUSA)
    faltam = [h for h in range(ini, fim + 1) if h not in linhas]
    if faltam:
        print(f"AVISO: {len(faltam)} alturas ausentes (ex.: {faltam[:5]})")
    with open(FINAL, "w", newline="") as f:
        w = csv.DictWriter(f, CAMPOS); w.writeheader()
        for h in sorted(linhas): w.writerow(linhas[h])
    PARCIAL.unlink(missing_ok=True)
    sha = hashlib.sha256(FINAL.read_bytes()).hexdigest()
    hs = sorted(linhas)
    ts = [int(linhas[h]["timestamp"]) for h in hs]
    d = lambda x: dt.datetime.fromtimestamp(x, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    texto = f"""Dados: blocos do Bitcoin (mempool.space)
Download: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}
Fonte: {BASE}/v1/blocks/{{altura}} (15 blocos por chamada)
Altura do topo na hora do download: {topo} (janela termina 6 blocos antes)
Janela: alturas {hs[0]} a {hs[-1]} ({len(hs)} blocos; {len(faltam)} ausentes)
Datas (timestamp declarado): {d(min(ts))} a {d(max(ts))}
Colunas: {', '.join(CAMPOS)}
Pausa entre chamadas: {PAUSA}s; backoff exponencial ate 120s; 8 tentativas
SHA-256 de blocos.csv: {sha}
"""
    (DADOS / "LEIAME-DADOS.txt").write_text(texto)
    print(texto)


if __name__ == "__main__":
    main()
