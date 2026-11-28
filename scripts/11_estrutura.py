#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5",
#                 "matplotlib==3.11.2", "powerlaw==2.0.0"]
# ///
"""Estrutura das redes L, P e C: básicas, grau, nulos, mundo pequeno e assortatividade."""

from __future__ import annotations

import math
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import powerlaw
from scipy.stats import binom, linregress

from comum import CORES_ANO, SEED, argumentos, salvar_csv, salvar_figura, salvar_json
from redes import (TIPOS_NO, RedesDoAno, carregar_redes, distancias, limite_espacial, nulos_de_grau,
                   resumo_distancias)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", module="powerlaw")
warnings.filterwarnings("ignore", message="Initial guess is not within")

ESCALAS = [("saltos", None, 1), ("km", "dist_m", 1000)]  # (sufixo, peso de caminho, divisor)


# ---------------------------------------------------------------- 2.2.1 básicas

def maior_componente(rede):
    """Maior componente forte (dirigida) ou conexo (não dirigida)."""
    comps = nx.strongly_connected_components(rede) if rede.is_directed() else nx.connected_components(rede)
    return rede.subgraph(max(comps, key=len)).copy()


def descricao(ano, nome, versao, rede):
    """N, M, ⟨k⟩, densidade, componentes e, na não dirigida, clustering."""
    n, m = rede.number_of_nodes(), rede.number_of_edges()
    k = m / n if rede.is_directed() else 2 * m / n
    linha = {"ano": ano, "rede": nome, "versao": versao, "N": n, "M": m, "k_medio": round(k, 3),
             "densidade": nx.density(rede), "ln_N_sobre_ln_k": round(math.log(n) / math.log(k), 3)}
    if rede.is_directed():
        fracos = list(nx.weakly_connected_components(rede))
        fortes = list(nx.strongly_connected_components(rede))
        linha.update(reciprocidade=nx.reciprocity(rede), n_comp_fracos=len(fracos),
                     maior_fraco=max(map(len, fracos)), n_comp_fortes=len(fortes), maior_forte=max(map(len, fortes)))
    else:
        comps = list(nx.connected_components(rede))
        linha.update(n_comp=len(comps), maior_comp=max(map(len, comps)),
                     clustering_medio=nx.average_clustering(rede), transitividade=nx.transitivity(rede))
    return linha


def caminhos_saltos_e_km(rede):
    """⟨ℓ⟩ e diâmetro em saltos e em km, no maior componente."""
    componente = maior_componente(rede)
    saida = {}
    for sufixo, peso, divisor in ESCALAS:
        resumo = resumo_distancias(distancias(componente, peso=peso)[0] / divisor)
        saida[f"l_medio_{sufixo}"], saida[f"diametro_{sufixo}"] = resumo["l_medio"], resumo["diametro"]
    return saida


def basicas(ano, redes: RedesDoAno):
    """Uma linha por rede e versão (tabela 2.2.1)."""
    l_dir = descricao(ano, "L", "dirigida", redes.rede_l) | caminhos_saltos_e_km(redes.rede_l)
    l_nd = descricao(ano, "L", "nao_dirigida", redes.rede_l_nd) | caminhos_saltos_e_km(redes.rede_l_nd)
    l_nd["eficiencia_global_saltos"] = resumo_distancias(distancias(redes.rede_l_nd)[0])["eficiencia_global"]

    resumo_p = resumo_distancias(distancias(redes.rede_p)[0])
    p = descricao(ano, "P", "nao_dirigida", redes.rede_p)
    p.update(l_medio_saltos=resumo_p["l_medio"], diametro_saltos=resumo_p["diametro"],
             baldeacoes_medias=resumo_p["l_medio"] - 1, eficiencia_global_saltos=resumo_p["eficiencia_global"])

    resumo_c = resumo_distancias(distancias(maior_componente(redes.rede_c))[0])
    c = descricao(ano, "C", "nao_dirigida", redes.rede_c)
    c.update(l_medio_saltos=resumo_c["l_medio"], diametro_saltos=resumo_c["diametro"])
    return [l_dir, l_nd, p, c]


# ---------------------------------------------------------------- 2.2.2 grau

def variaveis_de_grau(redes: RedesDoAno):
    """Grau no L, linhas por parada, paradas por linha e força em partidas."""
    rede_l = redes.rede_l
    forca = {n: rede_l.in_degree(n, weight="partidas") + rede_l.out_degree(n, weight="partidas") for n in rede_l}
    return {
        "grau_L": np.array([grau for _, grau in redes.rede_l_nd.degree()]),
        # Paradas alcançáveis sem baldeação; a literatura acha cauda exponencial no P-space.
        "grau_P": np.array([grau for _, grau in redes.rede_p.degree()]),
        "linhas_por_parada": np.array([len(redes.linhas_da_parada[p]) for p in redes.paradas]),
        "paradas_por_linha": np.array([len(redes.paradas_da_linha[linha]) for linha in redes.linhas]),
        "forca_partidas_L": np.array([v for v in forca.values() if v > 0]),
    }


def ajuste_grau(ano, nome, k):
    """Ajuste da aula (reta em log-log de p(k)) e teste de Clauset et al. com o pacote powerlaw."""
    valores, contagem = np.unique(k[k > 0], return_counts=True)
    pk = contagem / contagem.sum()
    reta = linregress(np.log(valores), np.log(pk))
    linha = {"ano": ano, "variavel": nome, "n": int(len(k)), "k_min": int(k.min()), "k_max": int(k.max()),
             "k_medio": float(k.mean()), "decadas": round(float(np.log10(k.max() / max(k.min(), 1))), 2),
             "alpha_reta_loglog": round(-reta.slope, 3), "r2_reta_loglog": round(reta.rvalue ** 2, 3)}
    if nome == "grau_L":
        er = binom(len(k) - 1, k.mean() / (len(k) - 1))
        linha["ks_contra_binomial_ER"] = round(float(np.max(np.abs(np.cumsum(pk) - er.cdf(valores)))), 3)
    ajuste = powerlaw.Fit(k[k > 0], discrete=True, verbose=False)
    linha.update(gamma_mle=round(float(ajuste.power_law.alpha), 3), xmin=float(ajuste.power_law.xmin),
                 n_cauda=int((k >= ajuste.power_law.xmin).sum()))
    for alternativa in ["exponential", "lognormal", "truncated_power_law"]:
        razao, p_valor = ajuste.distribution_compare("power_law", alternativa, normalized_ratio=True)
        linha[f"R_vs_{alternativa}"], linha[f"p_vs_{alternativa}"] = round(float(razao), 3), round(float(p_valor), 4)
    return linha


def figura_ccdf(dados, caminho):
    """CCDF log-log de cada variável de grau, com os anos sobrepostos."""
    nomes = list(next(iter(dados.values())))
    fig, eixos = plt.subplots(1, len(nomes), figsize=(4.2 * len(nomes), 3.6))
    for ax, nome in zip(eixos, nomes):
        for ano, variaveis in dados.items():
            k = np.sort(variaveis[nome][variaveis[nome] > 0])
            ax.loglog(k, 1 - np.arange(len(k)) / len(k), ".", ms=3, color=CORES_ANO.get(ano), label=str(ano))
        ax.set_title(nome.replace("_", " "))
        ax.set_xlabel("k")
        ax.grid(alpha=0.3, which="both")
    eixos[0].set_ylabel("P(K ≥ k)")
    eixos[0].legend()
    salvar_figura(fig, caminho)


# ---------------------------------------------------------------- 2.2.3 nulos

def metricas_nulo(rede):
    """Métricas sem peso usadas para comparar observado e nulos."""
    resumo = resumo_distancias(distancias(rede)[0])
    comunidades = nx.community.louvain_communities(rede, resolution=1, seed=SEED)
    return {"clustering_medio": nx.average_clustering(rede), "transitividade": nx.transitivity(rede),
            "assortatividade_grau": nx.degree_assortativity_coefficient(rede),
            "l_medio_saltos": resumo["l_medio"], "eficiencia_global": resumo["eficiencia_global"],
            "modularidade_louvain": nx.community.modularity(rede, comunidades)}


def tabela_z(ano, observado, amostras):
    """z e p empíricos de cada métrica contra cada nulo."""
    linhas = []
    for nulo, lista in amostras.items():
        for metrica in observado:
            valores = np.array([a[metrica] for a in lista])
            media, desvio = float(valores.mean()), float(valores.std(ddof=1))
            obs = observado[metrica]
            linhas.append({"ano": ano, "nulo": nulo, "metrica": metrica, "obs": obs, "media": media,
                           "desvio": desvio, "z": (obs - media) / desvio if desvio > 0 else np.nan,
                           "p_maior_ou_igual": (1 + (valores >= obs).sum()) / (1 + len(valores)),
                           "p_menor_ou_igual": (1 + (valores <= obs).sum()) / (1 + len(valores)),
                           "replicas": len(valores)})
    return linhas


def rodar_nulos(rede_l_nd, replicas, rng):
    """Métricas no observado e nos nulos de configuração e espacial (2.2.3)."""
    observado = metricas_nulo(nx.Graph(rede_l_nd.edges()))
    amostras = {"configuracao": [], "espacial": []}
    trocas = []
    for configuracao, espacial, frac_trocas in nulos_de_grau(rede_l_nd, replicas, rng):
        amostras["configuracao"].append(metricas_nulo(configuracao))
        amostras["espacial"].append(metricas_nulo(espacial))
        trocas.append(frac_trocas)
    info = {"limite_espacial_m": round(limite_espacial(rede_l_nd), 1),
            "frac_trocas_espacial": round(float(np.mean(trocas)), 3)}
    return observado, amostras, info


def mundo_pequeno(observado, amostras):
    """sigma contra cada nulo; o de configuração quase zera C_r e infla sigma em rede espacial."""
    saida = {}
    for nulo in ("configuracao", "espacial"):
        c_nulo = np.mean([a["clustering_medio"] for a in amostras[nulo]])
        l_nulo = np.mean([a["l_medio_saltos"] for a in amostras[nulo]])
        saida[f"sigma_{nulo}"] = round(float(
            (observado["clustering_medio"] / c_nulo) / (observado["l_medio_saltos"] / l_nulo)), 3)
        saida[f"C_nulo_{nulo}"], saida[f"l_nulo_{nulo}"] = c_nulo, l_nulo
    return saida | {"C_obs": observado["clustering_medio"], "l_obs": observado["l_medio_saltos"]}


def assortatividade_tipo(rede_nd):
    """Assortatividade por tipo de nó, calculada sobre um código inteiro do tipo."""
    # Com o tipo em texto, o networkx soma a matriz de mistura na ordem de um conjunto de strings,
    # que muda a cada execução (hash aleatório); com inteiros a ordem é fixa e o coeficiente é o mesmo.
    codigo = {tipo: i for i, tipo in enumerate(TIPOS_NO)}
    rotulada = nx.Graph(rede_nd.edges())
    nx.set_node_attributes(rotulada, {n: codigo[rede_nd.nodes[n]["tipo"]] for n in rotulada}, "tipo_codigo")
    return nx.attribute_assortativity_coefficient(rotulada, "tipo_codigo")


def assortatividade(ano, redes: RedesDoAno):
    """Assortatividade de grau (L e P) e de tipo de nó (L)."""
    rede_l, rede_l_nd = redes.rede_l, redes.rede_l_nd
    linhas = [
        {"ano": ano, "medida": "r_grau_nao_dirigida", "valor": nx.degree_assortativity_coefficient(rede_l_nd)},
        {"ano": ano, "medida": "r_grau_dirigida_out_in",
         "valor": nx.degree_pearson_correlation_coefficient(rede_l, x="out", y="in")},
        {"ano": ano, "medida": "r_tipo_nao_dirigida", "valor": assortatividade_tipo(rede_l_nd)},
        # Em P o sinal muda com o tamanho: positivo acima de ~500 nós nas cidades polonesas.
        {"ano": ano, "medida": "r_grau_P", "valor": nx.degree_assortativity_coefficient(redes.rede_p)},
    ]
    return linhas


def main():
    args = argumentos(__doc__, com_resultados=True, replicas={"type": int, "default": 50})
    rng = np.random.default_rng(SEED)
    tabelas = {"basicas": [], "ajuste": [], "nulos": [], "assort": []}
    graus, resumo = {}, {}
    for ano in args.anos:
        redes = carregar_redes(args.out, ano)
        tabelas["basicas"] += basicas(ano, redes)
        graus[ano] = variaveis_de_grau(redes)
        tabelas["ajuste"] += [ajuste_grau(ano, nome, k) for nome, k in graus[ano].items()]
        tabelas["assort"] += assortatividade(ano, redes)
        observado, amostras, info = rodar_nulos(redes.rede_l_nd, args.replicas, rng)
        tabelas["nulos"] += tabela_z(ano, observado, amostras)
        resumo[ano] = info | mundo_pequeno(observado, amostras)
        print(f"{ano}: básicas, ajuste, nulos ({args.replicas} réplicas) ok; "
              f"sigma espacial={resumo[ano]['sigma_espacial']:.2f}; "
              f"trocas espaciais={info['frac_trocas_espacial']:.0%}")

    res = args.results
    for nome, arquivo in [("basicas", "tab_basicas"), ("ajuste", "tab_ajuste_grau"), ("nulos", "tab_nulos"),
                          ("assort", "tab_assortatividade")]:
        salvar_csv(pd.DataFrame(tabelas[nome]), res / f"{arquivo}.csv")
    figura_ccdf(graus, res / "figuras" / "fig_ccdf_grau.png")
    salvar_json({"por_ano": resumo, "parametros": {"seed": SEED, "replicas": args.replicas,
                                                   "networkx": nx.__version__, "powerlaw": powerlaw.__version__}},
                res / "metricas_estrutura.json")


if __name__ == "__main__":
    main()
