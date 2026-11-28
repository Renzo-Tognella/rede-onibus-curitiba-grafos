#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5", "matplotlib==3.11.2"]
# ///
"""Sensibilidade ao raio de agrupamento e às exclusões, e teste entre anos (ruído entre dias e jackknife)."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import linregress

from cenarios import RedeCenarios, por_bairro
from comum import CORES_ANO, PASTA, SEED, SEMENTE_MAX, argumentos, ler_csv, salvar_csv, salvar_figura
from redes import gini, l_medio_saltos, n50, nao_dirigida, paradas_e_linhas, rede_L, rede_P

RAIOS = [0, 30, 100]          # 50 m é a análise principal
RAIO_PRINCIPAL_M = 50
BASE_COPIAR = ["stops.csv", "route_stops.csv", "lines.csv", "schedules.csv", "line_freq.csv"]
PRACA_RUI = "rui barbosa"
PONTOS_CHAVE = ("praca_rui_barbosa", "terminal_pinheirinho")
FONTES_INTERMED_P = 500
TOP_N = 10
LIMITE_CASAMENTO_M = 300      # dois nós do top-10 "são o mesmo lugar" se estão a até 300 m
CONJUNTOS = ["raios", "exclusoes", "datas", "jackknife"]
JK_METRICAS = ["N", "k_medio", "clustering", "l_medio_saltos", "baldeacoes_medias",
               "dE_praca_rui_barbosa", "dE_terminal_pinheirinho"]
COLUNAS_MUDANCA = ["N", "k_medio", "clustering", "assort_grau", "l_medio_saltos", "gini_intermed_dist",
                   "n50_intermed_dist", "gini_intermed_aula", "n50_intermed_P", "beta_sk", "baldeacoes_medias",
                   "dE_praca_rui_barbosa", "dE_terminal_pinheirinho"]


# ---------------------------------------------------------------- montar variantes

def rodar(script, *extra):
    """Roda um script do pipeline com uv e para se ele falhar."""
    resultado = subprocess.run(["uv", "run", "--quiet", str(PASTA / script), *map(str, extra)],
                               capture_output=True, text=True)
    if resultado.returncode:
        raise SystemExit(f"falhou {script} {extra}:\n{resultado.stderr[-2000:]}")


def config_com(cfg, destino, **mudancas):
    """Grava em `destino` uma cópia do config com as mudanças pedidas."""
    caminho = destino / "config.json"
    caminho.write_text(json.dumps({**cfg, **mudancas}, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho


def montar_raio(base: Path, destino: Path, cfg, raio, raw):
    """Refaz agrupamento, rede L e bairros com outro raio."""
    destino.mkdir(parents=True, exist_ok=True)
    for arquivo in BASE_COPIAR:
        shutil.copy2(base / arquivo, destino / arquivo)
    config = config_com(cfg, destino, raio_agrupamento_m=raio)
    for script in ("02_agrupar_paradas.py", "04_rede_L.py", "05_parada_bairro.py"):
        rodar(script, "--out", destino, "--raw", raw, "--config", config)


def montar_sem_exclusoes(base: Path, destino: Path, anos):
    """Usa as arestas com todas as linhas como rede principal e esvazia a lista de exclusões."""
    destino.mkdir(parents=True, exist_ok=True)
    for arquivo in BASE_COPIAR + ["nodes.csv", "stop_groups.csv", "node_bairro.csv"]:
        shutil.copy2(base / arquivo, destino / arquivo)
    for ano in anos:
        shutil.copy2(base / f"edges_L_{ano}_todas.csv", destino / f"edges_L_{ano}.csv")
        shutil.copy2(base / f"edges_L_{ano}_todas.csv", destino / f"edges_L_{ano}_todas.csv")
        pd.DataFrame({"ano": [], "COD": []}).to_csv(destino / f"linhas_excluidas_{ano}.csv", index=False)


def montar_data(destino: Path, cfg, dia, raw):
    """Pipeline completo (01 a 05) para outra data; o agrupamento é refeito para essa data."""
    destino.mkdir(parents=True, exist_ok=True)
    config = config_com(cfg, destino)
    rodar("01_parse_urbs.py", "--out", destino, "--raw", raw, "--config", config, "--dia", dia)
    for nome in ["stops", "route_stops", "lines", "schedules"]:
        (destino / f"{nome}_{dia}.csv").replace(destino / f"{nome}.csv")
    for script in ("02_agrupar_paradas.py", "03_frequencia.py", "04_rede_L.py", "05_parada_bairro.py"):
        rodar(script, "--out", destino, "--raw", raw, "--config", config)


def definir_variantes(cfg, sens, conjuntos):
    """Nome -> (pasta, raio, dia) de cada variante, na ordem em que são calculadas."""
    snapshot = cfg["snapshot"]
    variantes = {"principal": (sens.parent, {"raio_m": RAIO_PRINCIPAL_M, "dia": snapshot})}
    if "raios" in conjuntos:
        variantes |= {f"raio_{r}": (sens / f"raio_{r}", {"raio_m": r, "dia": snapshot}) for r in RAIOS}
    if "exclusoes" in conjuntos:
        variantes["sem_exclusoes"] = (sens / "sem_exclusoes", {"raio_m": RAIO_PRINCIPAL_M, "dia": snapshot})
    if "datas" in conjuntos:
        variantes |= {f"dia_{d}": (sens / f"dia_{d}", {"raio_m": RAIO_PRINCIPAL_M, "dia": d})
                      for d in cfg["datas_vizinhas"]}
    return variantes


def montar_variantes(variantes, args):
    """Monta as pastas das variantes que ainda não existem."""
    for nome, (pasta, info) in variantes.items():
        if nome == "principal" or (pasta / "node_bairro.csv").exists():
            continue
        inicio = time.time()
        if nome.startswith("raio_"):
            montar_raio(args.out, pasta, args.cfg, info["raio_m"], args.raw)
        elif nome == "sem_exclusoes":
            montar_sem_exclusoes(args.out, pasta, args.anos)
        else:
            montar_data(pasta, args.cfg, info["dia"], args.raw)
        print(f"montado {nome} em {time.time() - inicio:.0f} s")


# ---------------------------------------------------------------- métricas

def grupos_de_fechamento(out: Path, ano: int, rede: RedeCenarios):
    """Nós a fechar juntos: cada terminal (por nome) e a Praça Rui Barbosa (por nome das paradas)."""
    paradas = ler_csv(out, "stops.csv", ano).merge(ler_csv(out, "stop_groups.csv", ano), on=["ano", "NUM"])
    rui = set(paradas.loc[paradas["nome"].str.lower().str.contains(PRACA_RUI, na=False), "node_id"]) & set(rede.idx)
    saida = {"praca_rui_barbosa": {rede.idx[n] for n in rui}} if rui else {}
    for i, terminal in enumerate(rede.terminal):
        if isinstance(terminal, str) and rede.tipo[i] == "terminal":
            saida.setdefault(f"terminal_{terminal}", set()).add(i)
    return saida


def expoente_sk(rede_l):
    """β da reta log s(k) × log k sobre as médias de s por valor de k (sem bootstrap)."""
    grau = {n: rede_l.in_degree(n) + rede_l.out_degree(n) for n in rede_l}
    forca = {n: rede_l.in_degree(n, weight="partidas") + rede_l.out_degree(n, weight="partidas") for n in rede_l}
    tab = pd.DataFrame({"k": grau, "s": forca})
    medias = tab[(tab["k"] > 0) & (tab["s"] > 0)].groupby("k")["s"].mean()
    return float(linregress(np.log(medias.index.to_numpy(float)), np.log(medias.to_numpy(float))).slope)


def ranking_de_fechamentos(out, ano):
    """ΔE da cidade ao fechar cada terminal e a Praça Rui Barbosa; devolve danos, baldeações e nós da praça."""
    rede = RedeCenarios(out, ano)
    base = rede.impacto_de("skip")
    grupos = grupos_de_fechamento(out, ano, rede)
    danos = {nome: por_bairro(rede, base, rede.impacto_de("skip", removidos))[1] for nome, removidos in grupos.items()}
    return danos, base[2], len(grupos.get("praca_rui_barbosa", ()))


def metricas(out: Path, ano: int, rng, k_p=FONTES_INTERMED_P):
    """Métricas-chave de uma variante e ano, e as posições dos 10 nós mais centrais."""
    rede_l = rede_L(out, ano)
    rede_nd = nao_dirigida(rede_l)
    intermed_dist = nx.betweenness_centrality(rede_l, weight="dist_m", normalized=True)
    intermed_aula = nx.betweenness_centrality(rede_nd, normalized=True)
    rede_p = rede_P(paradas_e_linhas(out, ano)[0])
    intermed_p = nx.betweenness_centrality(rede_p, k=min(k_p, len(rede_p)), normalized=True,
                                           seed=int(rng.integers(SEMENTE_MAX)))
    top = sorted(intermed_dist, key=intermed_dist.get, reverse=True)[:TOP_N]
    danos, baldeacoes, nos_rui = ranking_de_fechamentos(out, ano)
    ranking = sorted(danos, key=danos.get, reverse=True)
    resultado = {"N": rede_nd.number_of_nodes(), "M": rede_nd.number_of_edges(),
                 "k_medio": 2 * rede_nd.number_of_edges() / len(rede_nd),
                 "clustering": nx.average_clustering(rede_nd),
                 "assort_grau": nx.degree_assortativity_coefficient(rede_nd),
                 "l_medio_saltos": l_medio_saltos(rede_nd), "gini_intermed_dist": gini(list(intermed_dist.values())),
                 "n50_intermed_dist": n50(list(intermed_dist.values())),
                 "gini_intermed_aula": gini(list(intermed_aula.values())),
                 "n50_intermed_P": n50(list(intermed_p.values())),
                 "beta_sk": expoente_sk(rede_l), "baldeacoes_medias": baldeacoes,
                 "dE_praca_rui_barbosa": danos.get("praca_rui_barbosa", np.nan), "nos_praca_rui_barbosa": nos_rui,
                 "dE_terminal_pinheirinho": danos.get("terminal_pinheirinho", np.nan),
                 "posicao_rui_barbosa": (ranking.index("praca_rui_barbosa") + 1
                                         if "praca_rui_barbosa" in ranking else np.nan),
                 "primeiro": ranking[0], "segundo": ranking[1], "terceiro": ranking[2]}
    return resultado, np.array([(rede_l.nodes[n]["x"], rede_l.nodes[n]["y"]) for n in top])


def calcular_metricas(variantes, args, sens, rng):
    """Métricas de cada variante e ano, com cache por variante."""
    for nome, (pasta, info) in variantes.items():
        cache = sens / f"metricas_{nome}.csv"
        # A referência é calculada só pelo processo dos raios, para dois processos não gravarem o mesmo arquivo.
        if cache.exists() or (nome == "principal" and "raios" not in args.conjuntos):
            continue
        linhas = []
        for ano in args.anos:
            inicio = time.time()
            resultado, xy_top = metricas(pasta, ano, rng)
            linhas.append({"conjunto": nome, "ano": ano, **info, **resultado})
            np.save(sens / f"top10_{nome}_{ano}.npy", xy_top)
            print(f"{nome} {ano}: {time.time() - inicio:.0f} s")
        salvar_csv(pd.DataFrame(linhas), cache)


def casar_top10(xy_a, xy_ref, limite_m=LIMITE_CASAMENTO_M):
    """Fração dos 10 nós mais centrais que têm um par no top-10 de referência a até 300 m."""
    dist = np.hypot(xy_a[:, None, 0] - xy_ref[None, :, 0], xy_a[:, None, 1] - xy_ref[None, :, 1])
    return float((dist.min(axis=1) <= limite_m).mean())


def casamento_com_principal(sens, conjunto, ano):
    """casar_top10 contra a referência do mesmo ano; NaN se a referência ainda não existe."""
    referencia = sens / f"top10_principal_{ano}.npy"
    if not referencia.exists():
        return np.nan
    return casar_top10(np.load(sens / f"top10_{conjunto}_{ano}.npy"), np.load(referencia))


# ---------------------------------------------------------------- jackknife de linhas

def metricas_sem_linhas(rede: RedeCenarios, fora, grupos):
    """Métricas baratas com as linhas `fora` retiradas (topologia sem peso + baldeações e fechamentos)."""
    arestas = set()
    for cod, itins in rede.itinerarios.items():
        if cod in fora:
            continue
        for seq in itins:
            arestas |= {(min(u, v), max(u, v)) for u, v in zip(seq[:-1], seq[1:]) if u != v}
    topologia = nx.Graph(list(arestas))
    base = rede.impacto_de("skip", linhas_fora=frozenset(fora))
    n_nos = topologia.number_of_nodes()
    resultado = {"N": n_nos, "k_medio": 2 * topologia.number_of_edges() / n_nos,
                 "clustering": nx.average_clustering(topologia), "l_medio_saltos": l_medio_saltos(topologia),
                 "baldeacoes_medias": base[2]}
    for nome in PONTOS_CHAVE:
        cenario = rede.impacto_de("skip", grupos.get(nome, set()), frozenset(fora))
        resultado[f"dE_{nome}"] = por_bairro(rede, base, cenario)[1]
    return resultado


def jackknife(out, ano, n_amostra, rng):
    """Retira uma linha por vez (amostra de linhas); a variância do jackknife sai da média das réplicas."""
    rede = RedeCenarios(out, ano)
    grupos = grupos_de_fechamento(out, ano, rede)
    cods = np.array(sorted(rede.itinerarios))
    amostra = rng.choice(cods, size=min(n_amostra, len(cods)), replace=False)
    linhas = [{"ano": ano, "linha_retirada": "nenhuma", "n_linhas": len(cods),
               **metricas_sem_linhas(rede, set(), grupos)}]
    linhas += [{"ano": ano, "linha_retirada": cod, "n_linhas": len(cods), **metricas_sem_linhas(rede, {cod}, grupos)}
               for cod in amostra]
    return pd.DataFrame(linhas)


def erro_jackknife(replicas):
    """EP² = (n − 1) · média[(θ_i − θ̄)²], com a média estimada na amostra de linhas."""
    saida = {}
    for ano, do_ano in replicas.groupby("ano"):
        retiradas = do_ano[do_ano["linha_retirada"] != "nenhuma"]
        n = int(do_ano["n_linhas"].iloc[0])
        inteira = do_ano[do_ano["linha_retirada"] == "nenhuma"]
        saida[ano] = {m: float(np.sqrt((n - 1) * ((retiradas[m] - retiradas[m].mean()) ** 2).mean()))
                      for m in JK_METRICAS}
        saida[ano] |= {f"{m}_inteira": float(inteira[m].iloc[0]) for m in JK_METRICAS}
    return saida


def teste_jackknife(erro, anos):
    """Diferença entre anos contra 2·√(EP_a² + EP_b²)."""
    linhas = []
    for metrica in JK_METRICAS:
        for ano_a, ano_b in combinations(anos, 2):
            valor_a, valor_b = erro[ano_a][f"{metrica}_inteira"], erro[ano_b][f"{metrica}_inteira"]
            limiar = 2 * np.sqrt(erro[ano_a][metrica] ** 2 + erro[ano_b][metrica] ** 2)
            linhas.append({"metrica": metrica, "ano_a": ano_a, "ano_b": ano_b, "valor_a": valor_a, "valor_b": valor_b,
                           "delta": valor_b - valor_a, "ep_jackknife_a": erro[ano_a][metrica],
                           "ep_jackknife_b": erro[ano_b][metrica], "limiar_2ep": limiar,
                           "acima_da_variacao_por_linha": bool(abs(valor_b - valor_a) > limiar)})
    return pd.DataFrame(linhas)


def rodar_jackknife(args, sens, rng):
    """Jackknife de cada ano, com cache por ano."""
    for ano in args.anos:
        cache = sens / f"jackknife_{ano}.csv"
        if not cache.exists():
            inicio = time.time()
            salvar_csv(jackknife(args.out, ano, args.jk_linhas, rng), cache)
            print(f"jackknife {ano}: {time.time() - inicio:.0f} s")


# ---------------------------------------------------------------- teste entre anos pelo ruído entre dias

def teste_entre_anos(tab, anos, colunas):
    """Δ entre anos contra o ruído entre dias: |Δ| > 2·√(s_a² + s_b²) e permutação nos valores diários."""
    linhas = []
    principal = tab[tab["conjunto"] == "principal"].set_index("ano")
    for metrica in colunas:
        for ano_a, ano_b in combinations(anos, 2):
            dias_a = tab.loc[tab["ano"] == ano_a, metrica].astype(float).to_numpy()
            dias_b = tab.loc[tab["ano"] == ano_b, metrica].astype(float).to_numpy()
            delta = float(principal.at[ano_b, metrica]) - float(principal.at[ano_a, metrica])
            dp_a, dp_b = dias_a.std(ddof=1), dias_b.std(ddof=1)
            limiar = 2 * np.sqrt(dp_a ** 2 + dp_b ** 2)
            juntos = np.r_[dias_a, dias_b]
            observada = abs(dias_b.mean() - dias_a.mean())
            difs = [abs(juntos[list(set(range(len(juntos))) - set(grupo))].mean() - juntos[list(grupo)].mean())
                    for grupo in combinations(range(len(juntos)), len(dias_a))]
            linhas.append({"metrica": metrica, "ano_a": ano_a, "ano_b": ano_b,
                           "valor_a": float(principal.at[ano_a, metrica]),
                           "valor_b": float(principal.at[ano_b, metrica]),
                           "delta": delta, "dp_dias_a": dp_a, "dp_dias_b": dp_b, "limiar_2sigma": limiar,
                           "acima_do_ruido": bool(abs(delta) > limiar),
                           "p_permutacao": float(np.mean(np.array(difs) >= observada - 1e-12)),
                           "dias_por_ano": len(dias_a)})
    return pd.DataFrame(linhas)


def figura_raio(tab, caminho):
    """Métricas-chave em função do raio de agrupamento, por ano."""
    cols = [("N", "N (nós)"), ("k_medio", "⟨k⟩"), ("clustering", "clustering"), ("assort_grau", "r de grau"),
            ("gini_intermed_dist", "Gini intermediação"), ("top10_casado_com_50m", "top-10 igual ao de 50 m"),
            ("dE_praca_rui_barbosa", "ΔE ao fechar a Rui Barbosa"), ("baldeacoes_medias", "baldeações médias")]
    fig, eixos = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, (col, titulo) in zip(eixos.ravel(), cols):
        for ano, curva in tab.groupby("ano"):
            curva = curva.sort_values("raio_m")
            ax.plot(curva["raio_m"], curva[col], "o-", ms=4, color=CORES_ANO.get(ano), label=str(ano))
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("raio de agrupamento (m)")
        ax.axvline(RAIO_PRINCIPAL_M, color="0.6", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
    eixos[0, 0].legend(fontsize=7)
    salvar_figura(fig, caminho)


def juntar(args, sens, variantes):
    """Junta as métricas das variantes, o teste do jackknife e o teste por dias; desenha a figura dos raios."""
    jk = [sens / f"jackknife_{ano}.csv" for ano in args.anos]
    if all(f.exists() for f in jk):
        replicas = pd.concat([pd.read_csv(f) for f in jk], ignore_index=True)
        salvar_csv(teste_jackknife(erro_jackknife(replicas), args.anos),
                   args.results / "tab_mudanca_anos_jackknife.csv")
    tab = pd.concat([pd.read_csv(sens / f"metricas_{nome}.csv") for nome in variantes
                     if (sens / f"metricas_{nome}.csv").exists()], ignore_index=True)
    tab["top10_casado_com_50m"] = [casamento_com_principal(sens, r.conjunto, r.ano) for r in tab.itertuples()]
    salvar_csv(tab, args.results / "tab_sensibilidade.csv")
    raios = tab[tab["conjunto"].str.startswith("raio_") | (tab["conjunto"] == "principal")]
    if raios["raio_m"].nunique() > 1:
        figura_raio(raios, args.results / "figuras" / "fig_sens_raio.png")
    eh_dia = tab["conjunto"].str.startswith("dia_") | (tab["conjunto"] == "principal")
    dias = tab[(tab["raio_m"] == RAIO_PRINCIPAL_M) & eh_dia]
    if dias["conjunto"].nunique() > 1:
        salvar_csv(teste_entre_anos(dias, args.anos, COLUNAS_MUDANCA), args.results / "tab_mudanca_anos.csv")


def main():
    args = argumentos(__doc__, com_resultados=True, conjuntos={"nargs": "+", "default": CONJUNTOS},
                      jk_linhas={"type": int, "default": 80},
                      so_montar={"action": "store_true"}, so_juntar={"action": "store_true"})
    rng = np.random.default_rng(SEED)
    sens = args.out / "sensibilidade"
    if args.so_juntar:
        juntar(args, sens, definir_variantes(args.cfg, sens, CONJUNTOS))
        return
    variantes = definir_variantes(args.cfg, sens, args.conjuntos)
    montar_variantes(variantes, args)
    if args.so_montar:
        return
    calcular_metricas(variantes, args, sens, rng)
    if "jackknife" in args.conjuntos:
        rodar_jackknife(args, sens, rng)
    juntar(args, sens, variantes)


if __name__ == "__main__":
    main()
