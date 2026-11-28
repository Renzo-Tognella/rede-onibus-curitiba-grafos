#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5", "scikit-learn==1.7.2",
#                 "igraph", "leidenalg", "geopandas==1.2.0", "pyogrio==0.13.0", "shapely==2.2.0",
#                 "pyproj==3.8.0", "matplotlib==3.11.2"]
# ///
"""Comunidades no L-space: Louvain e Leiden, varredura de resolução, estabilidade e bairros."""

from __future__ import annotations

from itertools import combinations

import igraph as ig
import leidenalg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

from comum import CORES_ANO, SEED, SEMENTE_MAX, argumentos, salvar_csv, salvar_figura, salvar_json
from geo import malha_curitiba
from redes import nao_dirigida, rede_L

GAMAS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
PESO = "n_linhas"


def rotulos(particao, nos):
    """Vetor com a comunidade de cada nó, na ordem de `nos`."""
    comunidade_de = {n: k for k, com in enumerate(particao) for n in com}
    return np.array([comunidade_de[n] for n in nos])


def louvain(rede, gama, semente, peso=PESO):
    """Como nos exercícios 4 e 5: nx.community.louvain_communities."""
    return nx.community.louvain_communities(rede, weight=peso, resolution=gama, seed=semente)


def leiden(rede_igraph, nos, gama, semente, peso=PESO):
    """Como no notebook deteccao-comunidades: leidenalg sobre igraph (modularidade com resolução)."""
    particao = leidenalg.find_partition(rede_igraph, leidenalg.RBConfigurationVertexPartition, weights=peso,
                                        resolution_parameter=gama, seed=semente)
    return [{nos[i] for i in com} for com in particao]


def para_igraph(rede, nos, peso):
    """Converte a rede para igraph, na ordem de `nos`, levando o peso das arestas."""
    posicao = {n: i for i, n in enumerate(nos)}
    convertida = ig.Graph(n=len(nos), edges=[(posicao[u], posicao[v]) for u, v in rede.edges()])
    convertida.es[peso] = [float(attrs[peso]) for *_, attrs in rede.edges(data=True)]
    return convertida


def pureza(rotulos_com, rotulos_bairro):
    """Fração dos nós que estão no bairro mais frequente da sua comunidade."""
    tab = pd.crosstab(rotulos_com, rotulos_bairro)
    return float(tab.max(axis=1).sum() / tab.to_numpy().sum())


def media_ari_entre_pares(lista_rotulos):
    """ARI médio entre todos os pares de partições (estabilidade entre sementes)."""
    return float(np.mean([adjusted_rand_score(lista_rotulos[i], lista_rotulos[j])
                          for i, j in combinations(range(len(lista_rotulos)), 2)]))


def varredura(ano, rede_nd, sementes, rng):
    """Louvain e Leiden em cada resolução: nº de comunidades, Q, estabilidade e acordo com os bairros."""
    nos = sorted(rede_nd)
    bairro = np.array([rede_nd.nodes[n].get("CD_BAIRRO") for n in nos], dtype=object)
    dentro = np.array([isinstance(cd, str) for cd in bairro])
    bairro_dentro = bairro[dentro].astype(str)
    rede_igraph = para_igraph(rede_nd, nos, PESO)
    linhas = []
    for algoritmo in ("louvain", "leiden"):
        for gama in GAMAS:
            particoes = []
            for _ in range(sementes):
                semente = int(rng.integers(SEMENTE_MAX))
                particoes.append(louvain(rede_nd, gama, semente) if algoritmo == "louvain"
                                 else leiden(rede_igraph, nos, gama, semente))
            rots = [rotulos(p, nos)[dentro] for p in particoes]
            linhas.append({
                "ano": ano, "algoritmo": algoritmo, "gama": gama,
                "n_comunidades": float(np.mean([len(p) for p in particoes])),
                "Q_gama": float(np.mean([nx.community.modularity(rede_nd, p, weight=PESO, resolution=gama)
                                         for p in particoes])),
                "Q_gama1": float(np.mean([nx.community.modularity(rede_nd, p, weight=PESO) for p in particoes])),
                "ARI_entre_sementes": media_ari_entre_pares([rotulos(p, nos) for p in particoes]),
                "AMI_bairros": float(np.mean([adjusted_mutual_info_score(bairro_dentro, r) for r in rots])),
                "ARI_bairros": float(np.mean([adjusted_rand_score(bairro_dentro, r) for r in rots])),
                "NMI_bairros": float(np.mean([normalized_mutual_info_score(bairro_dentro, r) for r in rots])),
                "pureza_bairro": float(np.mean([pureza(r, bairro_dentro) for r in rots]))})
    return pd.DataFrame(linhas), nos


def entre_anos(principal, anos):
    """ARI e AMI entre as partições principais de cada par de anos, nos nós comuns."""
    linhas = []
    for ano_a, ano_b in combinations(anos, 2):
        comuns = principal[ano_a].index.intersection(principal[ano_b].index)
        linhas.append({"ano_a": ano_a, "ano_b": ano_b, "nos_comuns": len(comuns),
                       "ARI": adjusted_rand_score(principal[ano_a][comuns], principal[ano_b][comuns]),
                       "AMI": adjusted_mutual_info_score(principal[ano_a][comuns], principal[ano_b][comuns])})
    return pd.DataFrame(linhas)


def figura_varredura(tab, caminho):
    """Nº de comunidades, Q, ARI entre sementes e AMI com bairros em função de γ."""
    fig, eixos = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, col, titulo in zip(eixos, ["n_comunidades", "Q_gama", "ARI_entre_sementes", "AMI_bairros"],
                               ["nº de comunidades", "modularidade Q(γ)", "ARI entre sementes", "AMI com bairros"]):
        for (ano, algoritmo), curva in tab.groupby(["ano", "algoritmo"]):
            ax.plot(curva["gama"], curva[col], marker="o", ms=3, color=CORES_ANO[ano],
                    ls="-" if algoritmo == "louvain" else "--", label=f"{algoritmo} {ano}")
        ax.set_xscale("log")
        ax.set_xlabel("resolução γ")
        ax.set_title(titulo)
        ax.grid(alpha=0.3)
    eixos[0].set_yscale("log")
    eixos[-1].legend(fontsize=6.5)
    salvar_figura(fig, caminho)


def figura_mapa(rede_nd, nos, rot, malha, ano, caminho):
    """Nós coloridos pela comunidade sobre os limites de bairro."""
    xy = np.array([(rede_nd.nodes[n]["x"], rede_nd.nodes[n]["y"]) for n in nos])
    fig, ax = plt.subplots(figsize=(7.5, 9))
    malha.boundary.plot(ax=ax, color="0.6", lw=0.4)
    for u, v in rede_nd.edges():
        ax.plot([rede_nd.nodes[u]["x"], rede_nd.nodes[v]["x"]], [rede_nd.nodes[u]["y"], rede_nd.nodes[v]["y"]],
                color="0.85", lw=0.3)
    cores = plt.get_cmap("tab20")(np.arange(20))
    paleta = cores[np.random.default_rng(SEED).integers(0, 20, size=rot.max() + 1)]
    ax.scatter(xy[:, 0], xy[:, 1], s=3, c=paleta[rot], linewidths=0)
    ax.set_title(f"Comunidades Louvain (γ = 1, seed = {SEED}) no L-space, {ano}\n{rot.max() + 1} comunidades; "
                 "linhas cinza = limites de bairro")
    ax.set_aspect("equal")
    ax.axis("off")
    salvar_figura(fig, caminho)


def main():
    args = argumentos(__doc__, com_resultados=True, sementes={"type": int, "default": 30})
    rng = np.random.default_rng(SEED)
    res, figs = args.results, args.results / "figuras"
    malha = malha_curitiba(args.raw, args.cfg)

    varreduras, principal, resumo = [], {}, {}
    for ano in args.anos:
        rede_nd = nao_dirigida(rede_L(args.out, ano))
        tab, nos = varredura(ano, rede_nd, args.sementes, rng)
        varreduras.append(tab)
        # Partição principal como nos exercícios: Louvain, resolution=1, seed=42.
        particao = louvain(rede_nd, 1.0, SEED)
        rot = rotulos(particao, nos)
        principal[ano] = pd.Series(rot, index=nos)
        salvar_csv(pd.DataFrame({"node_id": nos, "comunidade": rot}), args.out / f"comunidades_{ano}.csv")
        resumo[ano] = {"n_comunidades": len(particao), "Q": nx.community.modularity(rede_nd, particao, weight=PESO),
                       "maior_comunidade": max(map(len, particao))}
        figura_mapa(rede_nd, nos, rot, malha, ano, figs / f"fig_mapa_comunidades_{ano}.png")
        print(f"{ano}: {len(particao)} comunidades, Q = {resumo[ano]['Q']:.3f}")

    varreduras = pd.concat(varreduras, ignore_index=True)
    tab_entre = entre_anos(principal, args.anos)
    salvar_csv(varreduras, res / "tab_comunidades_vs_bairros.csv")
    salvar_csv(tab_entre, res / "tab_comunidades_entre_anos.csv")
    figura_varredura(varreduras, figs / "fig_varredura_resolucao.png")
    salvar_json({"principal_louvain_gama1_seed42": resumo,
                 "parametros": {"seed": SEED, "sementes": args.sementes, "gamas": GAMAS, "peso": PESO,
                                "networkx": nx.__version__, "leidenalg": leidenalg.version}},
                res / "metricas_comunidades.json")
    print(varreduras[varreduras["gama"] == 1.0].round(3).to_string(index=False))
    print(tab_entre.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
