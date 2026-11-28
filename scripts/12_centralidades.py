#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5",
#                 "matplotlib==3.11.2"]
# ///
"""Centralidades, concentração da intermediação, intermediação × grau, tipos no topo, s(k), eficiência e base por bairro."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom, linregress

from comum import CD_BAIRRO_CENTRO, CORES_ANO, SEED, SEMENTE_MAX, argumentos, salvar_csv, salvar_figura, salvar_json
from redes import RedesDoAno, carregar_redes, distancias, gini, n50, nulos_de_grau

TOP = 100                            # tamanho do topo nos testes de tipo
TOPS_JACCARD = (10, 50, 100)
TOP_TABELA = 30                      # linhas da tabela de nós mais centrais
TOP_ROTULADOS = 20                   # nós rotulados no mapa
GRAU_MAX_ESTRATO = 8                 # graus >= 8 formam um estrato só na permutação
PERMUTACOES = 10000
BOOTSTRAP = 1000
TIPOS_TESTADOS = ["terminal", "estacao_tubo", "plataforma"]
COLS_RANK = ["grau_total", "forca", "linhas_por_parada", "intermed_dist", "intermed_aula", "intermed_P"]


# ---------------------------------------------------------------- 2.2.6 centralidades

def centralidades(redes: RedesDoAno, k_p, rng):
    """Uma linha por nó. Caminhos usam dist_m (custo); a força usa partidas."""
    rede_l, rede_l_nd = redes.rede_l, redes.rede_l_nd
    tab = pd.DataFrame(index=sorted(rede_l))
    tab["grau_in"] = pd.Series(dict(rede_l.in_degree()))
    tab["grau_out"] = pd.Series(dict(rede_l.out_degree()))
    tab["grau_total"] = tab["grau_in"] + tab["grau_out"]
    tab["grau_nao_dirigido"] = pd.Series(dict(rede_l_nd.degree()))
    tab["forca_in"] = pd.Series(dict(rede_l.in_degree(weight="partidas")))
    tab["forca_out"] = pd.Series(dict(rede_l.out_degree(weight="partidas")))
    tab["forca"] = tab["forca_in"] + tab["forca_out"]
    tab["linhas_por_parada"] = pd.Series({p: len(linhas) for p, linhas in redes.linhas_da_parada.items()})
    tab["intermed_dist"] = pd.Series(nx.betweenness_centrality(rede_l, weight="dist_m", normalized=True))
    # Versão da aula (exercício 3): não dirigida, sem peso, normalizada.
    tab["intermed_aula"] = pd.Series(nx.betweenness_centrality(rede_l_nd, normalized=True))
    tab["intermed_P"] = pd.Series(nx.betweenness_centrality(
        redes.rede_p, k=min(k_p, redes.rede_p.number_of_nodes()), normalized=True,
        seed=int(rng.integers(SEMENTE_MAX))))
    for col in ["x", "y", "tipo", "terminal", "CD_BAIRRO", "NM_BAIRRO", "em_curitiba"]:
        tab[col] = pd.Series(dict(rede_l.nodes(data=col)))
    tab.index.name = "node_id"
    return tab


# ---------------------------------------------------------------- concentração

def concentracao(valores):
    """Gini, fatia do top-1% e do top-5% e n50 da intermediação."""
    ordenados = np.sort(np.asarray(valores, dtype=float))[::-1]
    total, n = ordenados.sum(), len(ordenados)
    metade = n50(ordenados)
    return {"gini": gini(ordenados), "frac_top1pct": float(ordenados[: max(1, n // 100)].sum() / total),
            "frac_top5pct": float(ordenados[: max(1, n // 20)].sum() / total),
            "n50": metade, "n50_frac": float(metade / n)}


def concentracao_nulos(rede_l_nd, replicas, rng):
    """Concentração da intermediação da aula nos nulos de 2.2.3, a Lorenz média e a média por grau no nulo espacial."""
    saida, lorenz_espacial, por_grau = {"configuracao": [], "espacial": []}, [], []
    for configuracao, espacial, _ in nulos_de_grau(rede_l_nd, replicas, rng):
        for nome, rede in (("configuracao", configuracao), ("espacial", espacial)):
            intermed = nx.betweenness_centrality(rede, normalized=True)
            saida[nome].append(concentracao(list(intermed.values())))
            if nome == "espacial":
                lorenz_espacial.append(np.sort(list(intermed.values())))
                grau = dict(rede.degree())
                por_grau.append(pd.Series(intermed).groupby(pd.Series(grau)).mean())
    return saida, np.mean(lorenz_espacial, axis=0), pd.concat(por_grau, axis=1)


def tabela_concentracao(ano, tab, nulos):
    """Concentração de cada intermediação; a versão da aula vem com z contra os dois nulos."""
    linhas = []
    for chave in ["intermed_dist", "intermed_aula", "intermed_P"]:
        for metrica, valor in concentracao(tab[chave]).items():
            linha = {"ano": ano, "centralidade": chave, "metrica": metrica, "obs": valor}
            if chave == "intermed_aula":
                for nulo, lista in nulos.items():
                    valores = np.array([x[metrica] for x in lista], dtype=float)
                    media, desvio = valores.mean(), valores.std(ddof=1)
                    linha[f"media_{nulo}"] = media
                    linha[f"z_{nulo}"] = (valor - media) / desvio if desvio > 0 else np.nan
            linhas.append(linha)
    return linhas


# ---------------------------------------------------------------- 2.2.7 rankings

def sobreposicao(tab, ano):
    """Spearman entre centralidades e Jaccard dos tops."""
    rho = tab[COLS_RANK].rank().corr(method="pearson")  # Spearman = Pearson dos postos
    linhas = []
    for i, col_a in enumerate(COLS_RANK):
        for col_b in COLS_RANK[i + 1:]:
            linha = {"ano": ano, "a": col_a, "b": col_b, "spearman": round(float(rho.at[col_a, col_b]), 3)}
            for k in TOPS_JACCARD:
                top_a, top_b = set(tab[col_a].nlargest(k).index), set(tab[col_b].nlargest(k).index)
                linha[f"jaccard_top{k}"] = round(len(top_a & top_b) / len(top_a | top_b), 3)
            linhas.append(linha)
    return linhas


# ---------------------------------------------------------------- 2.2.8 tubos e terminais

def holm(p_valores):
    """Correção de Holm-Bonferroni para vários testes."""
    p = np.asarray(p_valores, dtype=float)
    m = len(p)
    ajustados = np.empty(m)
    acumulado = 0.0
    for posicao, i in enumerate(np.argsort(p)):
        acumulado = max(acumulado, min(1.0, (m - posicao) * p[i]))
        ajustados[i] = acumulado
    return ajustados


def contagens_permutadas(rotulos, topo, estratos_idx, rng, permutacoes):
    """Nº de nós de cada tipo no topo quando os nós são permutados dentro de cada estrato de grau."""
    contagens = {tipo: np.empty(permutacoes) for tipo in rotulos}
    perm = np.arange(len(topo))
    for r in range(permutacoes):
        for idx in estratos_idx:
            perm[idx] = rng.permutation(idx)
        for tipo, rotulo in rotulos.items():
            contagens[tipo][r] = (rotulo[perm] & topo).sum()
    return contagens


def super_representacao(tab, ano, rng, permutacoes=PERMUTACOES):
    """Teste hipergeométrico e permutação estratificada por grau para o top-100."""
    linhas = []
    estratos = tab["grau_nao_dirigido"].clip(upper=GRAU_MAX_ESTRATO).to_numpy()
    estratos_idx = [np.flatnonzero(estratos == e) for e in np.unique(estratos)]
    rotulos = {tipo: (tab["tipo"] == tipo).to_numpy() for tipo in TIPOS_TESTADOS}
    n_total = len(tab)
    for cent in ["intermed_dist", "intermed_P"]:
        topo = np.zeros(n_total, dtype=bool)
        topo[np.argsort(-tab[cent].to_numpy(), kind="stable")[:TOP]] = True
        # O tipo está no topo além do que o grau explica?
        contagens = contagens_permutadas(rotulos, topo, estratos_idx, rng, permutacoes)
        for tipo, rotulo in rotulos.items():
            k_tipo, no_topo = int(rotulo.sum()), int((rotulo & topo).sum())
            if k_tipo == 0:
                continue
            odds, _ = fisher_exact([[no_topo, TOP - no_topo], [k_tipo - no_topo, n_total - k_tipo - TOP + no_topo]],
                                   alternative="greater")
            linhas.append({"ano": ano, "centralidade": cent, "tipo": tipo, "N": n_total, "K_tipo": k_tipo,
                           "x_no_top100": no_topo, "esperado": round(TOP * k_tipo / n_total, 2),
                           "esperado_dado_grau": round(float(contagens[tipo].mean()), 2),
                           "odds_ratio": float(odds), "p_hiper": float(hypergeom.sf(no_topo - 1, n_total, k_tipo, TOP)),
                           "p_perm_estrat_grau": float((1 + (contagens[tipo] >= no_topo).sum()) / (1 + permutacoes))})
    return linhas


# ---------------------------------------------------------------- 2.2.9 s(k)

def expoente_sk(grau, forca, indices):
    """β da reta log s(k) × log k sobre as médias de s por valor de k."""
    medias = pd.DataFrame({"k": grau[indices], "s": forca[indices]}).groupby("k")["s"].mean()
    return linregress(np.log(medias.index.to_numpy(float)), np.log(medias.to_numpy(float))).slope


def forca_grau(tab, ano, rng, bootstrap=BOOTSTRAP):
    """β de s(k) em partidas e em nº de linhas, com IC95% por bootstrap de nós."""
    linhas = []
    grau = tab["grau_total"].to_numpy()
    for peso, forca in [("partidas", tab["forca"].to_numpy()), ("n_linhas", tab["linhas_por_parada"].to_numpy())]:
        validos = np.flatnonzero((grau > 0) & (forca > 0))
        beta = expoente_sk(grau, forca, validos)
        amostras = [expoente_sk(grau, forca, rng.choice(validos, size=len(validos), replace=True))
                    for _ in range(bootstrap)]
        linhas.append({"ano": ano, "peso": peso, "beta": round(float(beta), 3),
                       "ic95_inf": round(float(np.quantile(amostras, 0.025)), 3),
                       "ic95_sup": round(float(np.quantile(amostras, 0.975)), 3)})
    return linhas


# ---------------------------------------------------------------- 2.2.10 e 2.2.11

def _soma_inversos(dist):
    """Soma por linha de 1/d fora da diagonal (1/inf = 0); altera `dist` no lugar para poupar memória."""
    np.fill_diagonal(dist, np.inf)
    with np.errstate(divide="ignore"):
        np.reciprocal(dist, out=dist)
    return dist.sum(axis=1)


def eficiencias(ano, redes: RedesDoAno, tab):
    """Eficiência global em saltos, em km e normalizada pela linha reta; uma matriz por vez."""
    nos = list(tab.index)
    n = len(nos)
    dist_km, _ = distancias(redes.rede_l, nos=nos, peso="dist_m")
    eficiencia_km_por_no = _soma_inversos(dist_km / 1000) / (n - 1)
    del dist_km
    xy = tab[["x", "y"]].to_numpy() / 1000
    reta = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    reta[reta == 0] = np.inf  # nós distintos no mesmo ponto não contam
    e_ideal = _soma_inversos(reta).sum() / (n * (n - 1))
    del reta
    dist_saltos, _ = distancias(redes.rede_l_nd, nos=nos)
    e_saltos = _soma_inversos(dist_saltos).sum() / (n * (n - 1))
    del dist_saltos
    resumo = {"ano": ano, "E_glob_saltos_nao_dirigida": float(e_saltos),
              "E_glob_km_dirigida": float(eficiencia_km_por_no.mean()), "E_ideal_km": float(e_ideal)}
    resumo["E_glob_km_normalizada"] = resumo["E_glob_km_dirigida"] / resumo["E_ideal_km"]
    return resumo, eficiencia_km_por_no


def base_por_bairro(ano, redes: RedesDoAno, tab, eficiencia_km_por_no):
    """Por bairro: eficiência em km (saída), baldeações médias no P-space e maior intermediação."""
    nos = list(tab.index)
    posicao = {n: i for i, n in enumerate(redes.paradas)}
    dist_p, _ = distancias(redes.rede_p, nos=redes.paradas)
    ix = [posicao[n] for n in nos]
    baldeacoes = dist_p[np.ix_(ix, ix)] - 1
    del dist_p
    np.fill_diagonal(baldeacoes, np.inf)
    alcancavel = np.isfinite(baldeacoes)
    baldeacoes[~alcancavel] = 0
    por_no = pd.DataFrame({"node_id": nos, "E_km": eficiencia_km_por_no,
                           "baldeacoes_medias": baldeacoes.sum(axis=1) / alcancavel.sum(axis=1),
                           "intermed_dist": tab["intermed_dist"].to_numpy(),
                           "CD_BAIRRO": tab["CD_BAIRRO"].to_numpy(), "NM_BAIRRO": tab["NM_BAIRRO"].to_numpy()})
    del baldeacoes, alcancavel
    base = (por_no.dropna(subset=["CD_BAIRRO"]).groupby(["CD_BAIRRO", "NM_BAIRRO"])
            .agg(n_nos=("node_id", "size"), E_km_medio=("E_km", "mean"),
                 baldeacoes_medias=("baldeacoes_medias", "mean"),
                 intermed_max=("intermed_dist", "max")).reset_index())
    base.insert(0, "ano", ano)
    return base


# ---------------------------------------------------------------- figuras

def rotulo(tab, node_id):
    """Nome do terminal, ou o nó com o bairro."""
    linha = tab.loc[node_id]
    if isinstance(linha["terminal"], str):
        return linha["terminal"].replace("_", " ")
    return f"{node_id} ({linha['NM_BAIRRO']})" if isinstance(linha["NM_BAIRRO"], str) else node_id


def mapa(rede_l, tab, ano, caminho):
    """Mapa dos nós com cor e tamanho pela intermediação; top-20 rotulados."""
    fig, ax = plt.subplots(figsize=(8, 9))
    for u, v in rede_l.edges():
        ax.plot([tab.at[u, "x"], tab.at[v, "x"]], [tab.at[u, "y"], tab.at[v, "y"]], color="0.85", lw=0.4, zorder=1)
    intermed = tab["intermed_dist"]
    ordem = intermed.sort_values().index
    pontos = ax.scatter(tab.loc[ordem, "x"], tab.loc[ordem, "y"], c=np.log10(intermed[ordem] + 1e-5),
                        s=2 + 400 * intermed[ordem] / intermed.max(), cmap="viridis", zorder=2, linewidths=0)
    for node_id in intermed.nlargest(TOP_ROTULADOS).index:
        ax.annotate(rotulo(tab, node_id), (tab.at[node_id, "x"], tab.at[node_id, "y"]), fontsize=6, zorder=3,
                    xytext=(3, 3), textcoords="offset points")
    fig.colorbar(pontos, ax=ax, shrink=0.6, label="log10 intermediação (dist_m, normalizada)")
    ax.set_title(f"Intermediação no L-space, {ano} (top-20 rotulados)")
    ax.set_aspect("equal")
    ax.axis("off")
    salvar_figura(fig, caminho, dpi=160)


def lorenz(curvas, nulos, caminho):
    """Curvas de Lorenz da intermediação; na versão da aula, também o nulo espacial."""
    fig, eixos = plt.subplots(1, 2, figsize=(9, 4))
    for ax, chave, titulo in [(eixos[0], "intermed_dist", "principal: dirigida, custo em metros"),
                              (eixos[1], "intermed_aula", "versão da aula: não dirigida, saltos")]:
        for ano, tab in curvas.items():
            valores = np.sort(tab[chave].to_numpy())
            ax.plot(np.linspace(0, 1, len(valores)), np.cumsum(valores) / valores.sum(), color=CORES_ANO[ano],
                    label=str(ano))
        if chave == "intermed_aula":
            for ano, valores in nulos.items():
                ax.plot(np.linspace(0, 1, len(valores)), np.cumsum(valores) / valores.sum(), "--",
                        color=CORES_ANO[ano], lw=0.8, label=f"nulo espacial {ano}")
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.6)
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("fração dos nós (menor → maior)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    eixos[0].set_ylabel("fração acumulada da intermediação")
    salvar_figura(fig, caminho)


def figura_intermed_grau(tab, por_grau_nulo, ano, caminho):
    """Intermediação da aula × grau, cor pela distância ao Centro, com a faixa de 95% do nulo espacial por grau."""
    centro = tab.loc[tab["CD_BAIRRO"] == CD_BAIRRO_CENTRO, ["x", "y"]].mean()
    dist_km = np.hypot(tab["x"] - centro["x"], tab["y"] - centro["y"]) / 1000
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    faixa = por_grau_nulo.quantile([0.025, 0.5, 0.975], axis=1).T.sort_index()
    ax.fill_between(faixa.index, faixa[0.025], faixa[0.975], color="0.85", label="nulo espacial (95%)")
    ax.plot(faixa.index, faixa[0.5], color="0.5", lw=1)
    ordem = dist_km.sort_values(ascending=False).index
    jitter = np.random.default_rng(SEED).uniform(-0.15, 0.15, len(ordem))
    pontos = ax.scatter(tab.loc[ordem, "grau_nao_dirigido"] + jitter, tab.loc[ordem, "intermed_aula"],
                        c=dist_km[ordem], cmap="viridis_r", s=6, linewidths=0)
    terminais = tab[tab["tipo"] == "terminal"]
    ax.scatter(terminais["grau_nao_dirigido"], terminais["intermed_aula"], s=22, facecolors="none",
               edgecolors="#c0392b", lw=0.8, label="terminais")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xlabel("grau no L-space (não dirigido)")
    ax.set_ylabel("intermediação (versão da aula)")
    ax.set_title(f"Intermediação × grau, {ano}")
    fig.colorbar(pontos, ax=ax, label="distância ao Centro (km)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    salvar_figura(fig, caminho)


def figura_sk(curvas, betas, caminho):
    """s(k) em log-log, com o β de cada ano na legenda."""
    fig, ax = plt.subplots(figsize=(5, 4))
    for ano, tab in curvas.items():
        medias = tab[(tab["grau_total"] > 0) & (tab["forca"] > 0)].groupby("grau_total")["forca"].mean()
        beta = betas[(betas["ano"] == ano) & (betas["peso"] == "partidas")]["beta"].iloc[0]
        ax.loglog(medias.index, medias.to_numpy(), "o", ms=4, color=CORES_ANO[ano], label=f"{ano} (β = {beta:.2f})")
    ax.set_xlabel("grau total k (in + out)")
    ax.set_ylabel("força média s(k), partidas/dia útil")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    salvar_figura(fig, caminho)


# ---------------------------------------------------------------- execução

def processar_ano(args, ano, rng, saidas):
    """Calcula tudo de um ano, grava as tabelas por ano e acumula as tabelas gerais em `saidas`."""
    res, figs = args.results, args.results / "figuras"
    redes = carregar_redes(args.out, ano)
    tab = centralidades(redes, args.k_p, rng)
    saidas["curvas"][ano] = tab
    salvar_csv(tab.reset_index(), args.out / f"centralidades_{ano}.csv")
    top = tab.nlargest(TOP_TABELA, "intermed_dist")[["tipo", "terminal", "NM_BAIRRO", "intermed_dist",
                                                     "intermed_P", "linhas_por_parada", "forca"]]
    top.insert(0, "posicao", range(1, len(top) + 1))
    top.insert(0, "ano", ano)
    salvar_csv(top.reset_index(), res / f"tab_top30_intermediacao_{ano}.csv")

    nulos, saidas["lorenz_nulo"][ano], por_grau_nulo = concentracao_nulos(redes.rede_l_nd, args.replicas, rng)
    saidas["concentracao"] += tabela_concentracao(ano, tab, nulos)
    saidas["rankings"] += sobreposicao(tab, ano)
    figura_intermed_grau(tab, por_grau_nulo, ano, figs / f"fig_intermed_grau_{ano}.png")
    saidas["superrep"] += super_representacao(tab, ano, rng)
    saidas["sk"] += forca_grau(tab, ano, rng)
    resumo_ef, eficiencia_km_por_no = eficiencias(ano, redes, tab)
    saidas["eficiencia"].append(resumo_ef)
    salvar_csv(base_por_bairro(ano, redes, tab, eficiencia_km_por_no), res / f"tab_base_bairro_{ano}.csv")
    mapa(redes.rede_l, tab, ano, figs / f"fig_mapa_intermediacao_{ano}.png")


def main():
    args = argumentos(__doc__, com_resultados=True, replicas={"type": int, "default": 20},
                      k_p={"type": int, "default": 500, "help": "fontes da intermediação no P-space"})
    rng = np.random.default_rng(SEED)
    res, figs = args.results, args.results / "figuras"
    figs.mkdir(parents=True, exist_ok=True)
    saidas = {"curvas": {}, "lorenz_nulo": {}, "concentracao": [], "rankings": [], "superrep": [], "sk": [],
              "eficiencia": []}
    for ano in args.anos:
        processar_ano(args, ano, rng, saidas)
        print(f"{ano}: centralidades, concentração ({args.replicas} réplicas), testes e base por bairro ok")

    superrep = pd.DataFrame(saidas["superrep"])
    superrep["p_holm_hiper"] = holm(superrep["p_hiper"])
    superrep["p_holm_perm"] = holm(superrep["p_perm_estrat_grau"])
    betas = pd.DataFrame(saidas["sk"])
    salvar_csv(pd.DataFrame(saidas["concentracao"]), res / "tab_concentracao.csv")
    salvar_csv(pd.DataFrame(saidas["rankings"]), res / "tab_jaccard_topk.csv")
    salvar_csv(superrep, res / "tab_superrep_tipos.csv")
    salvar_csv(betas, res / "tab_sk.csv")
    salvar_csv(pd.DataFrame(saidas["eficiencia"]), res / "tab_eficiencia.csv")
    lorenz(saidas["curvas"], saidas["lorenz_nulo"], figs / "fig_lorenz_intermediacao.png")
    figura_sk(saidas["curvas"], betas, figs / "fig_sk.png")
    salvar_json({"parametros": {"seed": SEED, "replicas_nulo": args.replicas, "k_P": args.k_p, "top": TOP,
                                "networkx": nx.__version__}},
                res / "metricas_centralidades.json")


if __name__ == "__main__":
    main()
