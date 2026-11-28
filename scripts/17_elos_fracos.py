#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5",
#                 "matplotlib==3.11.2"]
# ///
"""Testa se a oferta foi para os elos fortes ou fracos e se as pontes da rede são fracas ou fortes."""

from __future__ import annotations

import json
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from comum import SEED, argumentos, ler_csv, salvar_csv, salvar_figura, salvar_json
from redes import gini

PASSO = 0.02          # fração de arestas removida por ponto da curva de Onnela
SORTEIOS_NULO = 50    # ordens aleatórias de remoção
QUARTIS = ["Q1_fraco", "Q2", "Q3", "Q4_forte"]
NIVEL_COLAPSO = 0.5   # a rede "se parte" quando S cai abaixo de metade dos nós
PERMUTACOES_QUARTIS = 1000
COR_FRACOS, COR_FORTES, COR_BACKBONE = "#c0392b", "#1f4e79", "#e67e22"
ALFA_BACKBONE = 0.05  # Disparity Filter (Serrano, Boguñá e Vespignani, 2009), como em Neal (2024)


def ler_arestas(out, ano):
    """Arestas L da análise principal com serviço em dia útil (peso > 0)."""
    arestas = ler_csv(out, f"edges_L_{ano}.csv")
    return arestas[arestas["peso"] > 0].reset_index(drop=True), int((arestas["peso"] == 0).sum())


def arestas_nao_dirigidas(arestas):
    """Junta u->v e v->u numa aresta só (colunas a, b); força = soma das partidas dos dois sentidos."""
    pares = pd.DataFrame(np.sort(arestas[["u", "v"]].to_numpy(), axis=1), columns=["a", "b"])
    pares["peso"] = arestas["peso"].to_numpy()
    return pares.groupby(["a", "b"], as_index=False)["peso"].sum()


def curva_remocao(nos, a, b, ordem):
    """S (fração no maior componente) após remover as arestas na `ordem`, de PASSO em PASSO.

    Usa union-find de trás para frente: recolocar as arestas na ordem inversa dá o tamanho do
    maior componente para cada fração removida em O(E).
    """
    idx = {n: i for i, n in enumerate(nos)}
    pai, tam = list(range(len(nos))), [1] * len(nos)

    def achar(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    m = len(ordem)
    fracs = np.round(np.arange(0, 1 + 1e-9, PASSO), 4)
    alvo = {int(round(f * m)): f for f in fracs}
    maior, s = 1, {}
    if m in alvo:
        s[alvo[m]] = maior / len(nos)
    for k in range(m - 1, -1, -1):   # recoloca a aresta ordem[k]; restam removidas as k primeiras
        ra, rb = achar(idx[a[ordem[k]]]), achar(idx[b[ordem[k]]])
        if ra != rb:
            if tam[ra] < tam[rb]:
                ra, rb = rb, ra
            pai[rb], tam[ra] = ra, tam[ra] + tam[rb]
            maior = max(maior, tam[ra])
        if k in alvo:
            s[alvo[k]] = maior / len(nos)
    return pd.Series(s).sort_index()


def alfa_disparidade(arestas_nd):
    """Menor α do Disparity Filter entre as duas pontas; α baixo = peso alto para o padrão daquele nó."""
    pontas = pd.concat([arestas_nd[["a", "peso"]].rename(columns={"a": "no"}),
                        arestas_nd[["b", "peso"]].rename(columns={"b": "no"})])
    forca, grau = pontas.groupby("no")["peso"].sum(), pontas.groupby("no").size()

    def alfa(no):
        k = grau[arestas_nd[no]].to_numpy()
        alfa_no = (1 - arestas_nd["peso"].to_numpy() / forca[arestas_nd[no]].to_numpy()) ** (k - 1)
        return np.where(k > 1, alfa_no, 1.0)   # ponta de grau 1 não torna o trecho significativo

    return np.minimum(alfa("a"), alfa("b"))


def teste_onnela(arestas_nd, rng):
    """S ao remover os trechos dos mais fracos aos mais fortes (peso bruto e backbone), ao contrário e ao acaso."""
    nos = sorted(set(arestas_nd["a"]) | set(arestas_nd["b"]))
    a, b, w = arestas_nd["a"].to_numpy(), arestas_nd["b"].to_numpy(), arestas_nd["peso"].to_numpy()
    desempate = rng.random(len(w))   # empates de peso em ordem aleatória fixa
    fracos = np.lexsort((desempate, w))
    curvas = {"fracos_primeiro": curva_remocao(nos, a, b, fracos),
              "fortes_primeiro": curva_remocao(nos, a, b, fracos[::-1]),
              # Fraco pelo backbone: α alto (peso comum para as duas pontas) sai primeiro.
              "fracos_backbone_primeiro": curva_remocao(nos, a, b,
                                                        np.lexsort((desempate, -alfa_disparidade(arestas_nd))))}
    nulos = pd.concat([curva_remocao(nos, a, b, rng.permutation(len(w)))
                       for _ in range(SORTEIOS_NULO)], axis=1)
    curvas["aleatorio_media"] = nulos.mean(axis=1)
    curvas["aleatorio_p025"] = nulos.quantile(0.025, axis=1)
    curvas["aleatorio_p975"] = nulos.quantile(0.975, axis=1)
    tab = pd.DataFrame(curvas)
    tab.index.name = "frac_removida"
    return tab


def limiar(curva, nivel=NIVEL_COLAPSO):
    """Menor fração removida em que S cai abaixo de `nivel`; None se nunca cair."""
    abaixo = curva[curva < nivel]
    return float(abaixo.index.min()) if len(abaixo) else None


def intermediacao_aresta(arestas):
    """Intermediação de aresta no L-space dirigido, custo = distância (normalizada, como na aula)."""
    rede = nx.DiGraph()
    rede.add_weighted_edges_from(arestas[["u", "v", "dist_m"]].itertuples(index=False), weight="dist_m")
    intermed = nx.edge_betweenness_centrality(rede, weight="dist_m", normalized=True)
    return arestas.assign(intermediacao=[intermed[(u, v)] for u, v in zip(arestas["u"], arestas["v"])])


def overlap_c_space(out, ano, excluidas):
    """C-space: linhas ligadas pelo nº de nós em comum; overlap de vizinhança de Onnela."""
    rotas = ler_csv(out, "route_stops.csv")
    grupos = ler_csv(out, "stop_groups.csv")
    rotas = rotas[(rotas["ano"] == ano) & ~rotas["COD"].isin(excluidas)].merge(grupos, on=["ano", "NUM"])
    nos_da_linha = rotas.groupby("COD")["node_id"].agg(set)
    rede_c = nx.Graph()
    for (linha_1, nos_1), (linha_2, nos_2) in combinations(nos_da_linha.items(), 2):
        em_comum = len(nos_1 & nos_2)
        if em_comum:
            rede_c.add_edge(linha_1, linha_2, weight=em_comum)
    linhas = []
    for u, v, peso in rede_c.edges(data="weight"):
        vizinhos_u, vizinhos_v = set(rede_c[u]) - {v}, set(rede_c[v]) - {u}
        uniao = len(vizinhos_u | vizinhos_v)
        linhas.append((u, v, peso, len(vizinhos_u & vizinhos_v) / uniao if uniao else 0.0))
    return pd.DataFrame(linhas, columns=["linha_a", "linha_b", "nos_em_comum", "overlap"])


def variacao_persistentes(base, persiste, rotulos):
    """Variação % da força, por rótulo de quartil, só nas arestas que persistem."""
    soma = base[persiste].groupby(rotulos[persiste], observed=True)[["peso_a", "peso_b"]].sum()
    return (soma["peso_b"] / soma["peso_a"] - 1) * 100


def mudanca_por_quartil(arestas, anos, rng, permutacoes=PERMUTACOES_QUARTIS):
    """Para cada período a->b: quartis de força no ano a e variação até b, com nulo por permutação."""
    # Separa as arestas que persistem das que somem: uma parada nova divide o trecho e faz a aresta
    # antiga "sumir" sem que a oferta mude. O nulo embaralha os quartis e testa se a variação depende
    # deles; ele não controla a regressão à média, que precisa do ruído entre datas (plano, seção 3.3).
    linhas, valores_p = [], {}
    for a, b in zip(anos, anos[1:]):
        base = arestas[a][["u", "v", "peso"]].rename(columns={"peso": "peso_a"}).merge(
            arestas[b][["u", "v", "peso"]].rename(columns={"peso": "peso_b"}), on=["u", "v"],
            how="left").fillna({"peso_b": 0})
        base["quartil"] = pd.qcut(base["peso_a"].rank(method="first"), 4, labels=QUARTIS)
        persiste = base["peso_b"] > 0

        obs = variacao_persistentes(base, persiste, base["quartil"])
        for q in QUARTIS:
            g = base[base["quartil"] == q]
            linhas.append({
                "periodo": f"{a}-{b}", "quartil": q, "arestas": len(g),
                "peso_mediano_inicio": float(g["peso_a"].median()),
                "sumiram": int((g["peso_b"] == 0).sum()),
                "pct_sumiram": round(100 * float((g["peso_b"] == 0).mean()), 1),
                "var_pct_persistentes": round(float(obs[q]), 1),
                "var_pct_todas": round(100 * (g["peso_b"].sum() / g["peso_a"].sum() - 1), 1)})
        d_obs = obs["Q1_fraco"] - obs["Q4_forte"]
        nulo = []
        for _ in range(permutacoes):
            perm = variacao_persistentes(base, persiste, pd.Series(rng.permutation(base["quartil"].to_numpy()),
                                              index=base.index))
            nulo.append(perm["Q1_fraco"] - perm["Q4_forte"])
        nulo = np.abs(np.array(nulo))
        valores_p[f"{a}_{b}"] = {
            "diferenca_Q1_menos_Q4_pp": round(float(d_obs), 2),
            "p_permutacao": float((1 + (nulo >= abs(d_obs)).sum()) / (1 + permutacoes)),
            "arestas_novas_em_b": int(len(arestas[b].merge(arestas[a][["u", "v"]], on=["u", "v"],
                                                           how="left", indicator=True)
                                         .query("_merge == 'left_only'")))}
    return pd.DataFrame(linhas), valores_p


def figura(curvas, caminho):
    """S contra a fração de trechos removidos, por ano, com a faixa do aleatório."""
    fig, eixos = plt.subplots(1, len(curvas), figsize=(4.2 * len(curvas), 3.6), sharey=True)
    eixos = np.atleast_1d(eixos)
    for ax, (ano, curva) in zip(eixos, curvas.items()):
        ax.fill_between(curva.index, curva["aleatorio_p025"], curva["aleatorio_p975"], color="0.85",
                        label="aleatório (95%)")
        ax.plot(curva.index, curva["fracos_primeiro"], color=COR_FRACOS, label="fracos primeiro")
        ax.plot(curva.index, curva["fortes_primeiro"], color=COR_FORTES, label="fortes primeiro")
        ax.plot(curva.index, curva["fracos_backbone_primeiro"], color=COR_BACKBONE, ls="--",
                label="fracos pelo backbone primeiro")
        ax.set_title(str(ano))
        ax.set_xlabel("fração de trechos removidos")
        ax.grid(alpha=0.3)
    eixos[0].set_ylabel("S (maior componente / nós)")
    eixos[0].legend(fontsize=8)
    salvar_figura(fig, caminho)


def backbone(arestas_nd):
    """Tamanho do backbone e quanto ele discorda dos quartis de peso bruto (Neal, 2024)."""
    no_backbone = alfa_disparidade(arestas_nd) < ALFA_BACKBONE
    quartil = pd.qcut(arestas_nd["peso"].rank(method="first"), 4, labels=QUARTIS).to_numpy()
    return {"frac_trechos_no_backbone": round(float(no_backbone.mean()), 4),
            "frac_Q4_forte_fora_do_backbone": round(float((~no_backbone[quartil == "Q4_forte"]).mean()), 4),
            "frac_Q1_fraco_no_backbone": round(float(no_backbone[quartil == "Q1_fraco"].mean()), 4)}


def resumo_ano(args, ano, arestas, sem_servico, arestas_nd, curva):
    """Gini da força, limiar de Onnela, backbone, intermediação de aresta × força e overlap no C-space de um ano."""
    forca_no = pd.concat([arestas.groupby("u")["peso"].sum(), arestas.groupby("v")["peso"].sum()],
                         axis=1).fillna(0).sum(axis=1)
    resumo = {"arestas_dirigidas_com_servico": len(arestas), "arestas_sem_servico_du": sem_servico,
              "arestas_nao_dirigidas": len(arestas_nd),
              "gini_forca_aresta": round(gini(arestas["peso"]), 4),
              "gini_forca_no": round(gini(forca_no), 4),
              "S50_fracos_primeiro": limiar(curva["fracos_primeiro"]),
              "S50_fortes_primeiro": limiar(curva["fortes_primeiro"]),
              "S50_fracos_backbone_primeiro": limiar(curva["fracos_backbone_primeiro"]),
              "S50_aleatorio": limiar(curva["aleatorio_media"])} | backbone(arestas_nd)
    if not args.sem_intermediacao:
        com_intermed = intermediacao_aresta(arestas)
        rho, p_valor = spearmanr(com_intermed["intermediacao"], com_intermed["peso"])
        resumo["spearman_intermediacao_aresta_x_forca"] = round(float(rho), 4)
        resumo["p_spearman"] = float(p_valor)
        com_intermed["quartil"] = pd.qcut(com_intermed["peso"].rank(method="first"), 4, labels=QUARTIS)
        resumo["intermediacao_media_por_quartil"] = {
            q: float(v) for q, v in com_intermed.groupby("quartil", observed=True)["intermediacao"].mean().items()}
        salvar_csv(com_intermed, args.out / f"intermediacao_aresta_{ano}.csv")
    excluidas = set(ler_csv(args.out, f"linhas_excluidas_{ano}.csv")["COD"])
    overlap = overlap_c_space(args.out, ano, excluidas)
    rho_overlap, p_overlap = spearmanr(overlap["nos_em_comum"], overlap["overlap"])
    resumo["c_space_arestas"] = len(overlap)
    resumo["spearman_overlap_x_peso_c_space"] = round(float(rho_overlap), 4)
    resumo["p_overlap"] = float(p_overlap)
    return resumo


def main():
    args = argumentos(__doc__, com_resultados=True,
                      sem_intermediacao={"action": "store_true",
                                         "help": "pula a intermediação de aresta (~1 min por ano)"})
    rng = np.random.default_rng(SEED)
    arestas, curvas, resumo = {}, {}, {}
    for ano in args.anos:
        arestas_ano, sem_servico = ler_arestas(args.out, ano)
        arestas[ano] = arestas_ano
        arestas_nd = arestas_nao_dirigidas(arestas_ano)
        curvas[ano] = teste_onnela(arestas_nd, rng)
        resumo[ano] = resumo_ano(args, ano, arestas_ano, sem_servico, arestas_nd, curvas[ano])
        print(f"{ano}: {json.dumps(resumo[ano], ensure_ascii=False)}")
        salvar_csv(curvas[ano].reset_index(), args.results / f"tab_onnela_{ano}.csv")

    quartis, valores_p = mudanca_por_quartil(arestas, args.anos, rng)
    print(quartis.to_string(index=False))
    print(json.dumps(valores_p, ensure_ascii=False))
    salvar_csv(quartis, args.results / "tab_elos_fracos_quartis.csv")
    figura(curvas, args.results / "figuras" / "fig_onnela.png")
    salvar_json({"por_ano": resumo, "mudanca_quartis": valores_p,
                 "parametros": {"seed": SEED, "passo": PASSO, "sorteios_nulo": SORTEIOS_NULO,
                                "alfa_backbone": ALFA_BACKBONE, "networkx": nx.__version__,
                                "quartis": "força no ano de início de cada período, peso > 0"}},
                args.results / "metricas_elos_fracos.json")


if __name__ == "__main__":
    main()
