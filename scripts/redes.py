"""Monta as redes L (dirigida e não dirigida), P e C de um ano e gera os modelos nulos."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from comum import SEMENTE_MAX, ler_csv

TIPOS_NO = ["terminal", "estacao_tubo", "plataforma", "outro"]
TIPOS_TUBO = {"estacao_tubo"}
TROCAS_POR_ARESTA = 10          # trocas duplas por aresta em cada réplica de nulo
TENTATIVAS_POR_ARESTA = 100     # teto de tentativas do nulo de configuração
TENTATIVAS_POR_TROCA = 50       # teto de tentativas do nulo espacial
QUANTIL_LIMITE_ESPACIAL = 0.95  # aresta nova do nulo espacial não passa do p95 dos comprimentos


def tipo_dos_nos(out: Path, ano: int) -> pd.DataFrame:
    """Tipo de cada nó no ano: terminal > estação-tubo > plataforma > outro."""
    paradas = ler_csv(out, "stops.csv", ano).merge(ler_csv(out, "stop_groups.csv", ano), on=["ano", "NUM"])
    paradas["eh_terminal"] = paradas["nome"].fillna("").str.strip().str.lower().str.startswith("terminal")

    def classificar(grupo):
        if grupo["eh_terminal"].any():
            return "terminal"
        if grupo["tipo"].isin(TIPOS_TUBO).any():
            return "estacao_tubo"
        if (grupo["tipo"] == "plataforma").any():
            return "plataforma"
        return "outro"

    return paradas.groupby("node_id").apply(classificar, include_groups=False).rename("tipo").reset_index()


def atributos_nos(out: Path, ano: int) -> pd.DataFrame:
    """Posição, terminal, bairro e tipo de cada nó no ano."""
    nos = ler_csv(out, "nodes.csv")[["node_id", "x", "y", "lat", "lon", "terminal"]]
    bairro = ler_csv(out, "node_bairro.csv")[["node_id", "CD_BAIRRO", "NM_BAIRRO", "em_curitiba"]]
    return nos.merge(bairro, on="node_id").merge(tipo_dos_nos(out, ano), on="node_id", how="left")


def rede_L(out: Path, ano: int, todas: bool = False) -> nx.DiGraph:
    """L-space dirigido: partidas e n_linhas são força; dist_m é custo."""
    sufixo = "_todas" if todas else ""
    arestas = ler_csv(out, f"edges_L_{ano}{sufixo}.csv")
    rede = nx.DiGraph(ano=ano)
    for aresta in arestas.itertuples(index=False):
        rede.add_edge(aresta.u, aresta.v, partidas=int(aresta.peso), n_linhas=int(aresta.n_linhas),
                      dist_m=float(aresta.dist_m))
    attrs = atributos_nos(out, ano).set_index("node_id")
    for col in attrs.columns:
        nx.set_node_attributes(rede, {n: _valor_python(attrs.at[n, col]) for n in rede if n in attrs.index}, col)
    return rede


def _valor_python(valor):
    """Converte escalar numpy/pandas em tipo Python; nulos viram None (o GraphML não aceita NaN)."""
    if isinstance(valor, np.bool_):
        return bool(valor)
    if isinstance(valor, np.integer):
        return int(valor)
    if isinstance(valor, np.floating):
        return None if np.isnan(valor) else float(valor)
    return None if valor is pd.NA or (isinstance(valor, float) and np.isnan(valor)) else valor


def nao_dirigida(rede: nx.DiGraph) -> nx.Graph:
    """{i, j} se i->j ou j->i; forças somam os dois sentidos, dist_m fica com o menor."""
    simples = nx.Graph(ano=rede.graph.get("ano"))
    simples.add_nodes_from(rede.nodes(data=True))
    for i, j, attrs in rede.edges(data=True):
        if simples.has_edge(i, j):
            existente = simples[i][j]
            existente["partidas"] += attrs["partidas"]
            existente["n_linhas"] += attrs["n_linhas"]
            existente["dist_m"] = min(existente["dist_m"], attrs["dist_m"])
        else:
            simples.add_edge(i, j, **attrs)
    return simples


def paradas_e_linhas(out: Path, ano: int) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Paradas de cada linha e linhas de cada parada (só linhas da análise principal), na ordem das rotas."""
    rotas = ler_csv(out, "route_stops.csv", ano)
    grupos = ler_csv(out, "stop_groups.csv", ano)
    fora = set(ler_csv(out, f"linhas_excluidas_{ano}.csv")["COD"])
    pares = (rotas[~rotas["COD"].isin(fora)].merge(grupos, on=["ano", "NUM"])
             [["node_id", "COD"]].drop_duplicates())
    paradas_da_linha: dict[str, list[str]] = {}
    linhas_da_parada: dict[str, list[str]] = {}
    for parada, linha in zip(pares["node_id"], pares["COD"]):
        paradas_da_linha.setdefault(linha, []).append(parada)
        linhas_da_parada.setdefault(parada, []).append(linha)
    return paradas_da_linha, linhas_da_parada


def ligar_por_grupo(grupos: dict[str, list[str]]) -> nx.Graph:
    """Liga os membros de um mesmo grupo; peso = nº de grupos em comum; nós e arestas em ordem fixa."""
    nos = sorted({membro for membros in grupos.values() for membro in membros})
    posicao = {n: i for i, n in enumerate(nos)}
    em_comum: Counter[tuple[int, int]] = Counter()
    for membros in grupos.values():
        em_comum.update(combinations(sorted(posicao[m] for m in membros), 2))
    rede = nx.Graph()
    rede.add_nodes_from(nos)
    rede.add_edges_from((nos[i], nos[j], {"weight": peso}) for (i, j), peso in sorted(em_comum.items()))
    return rede


def rede_P(paradas_da_linha: dict[str, list[str]]) -> nx.Graph:
    """P-space: paradas ligadas quando uma mesma linha passa pelas duas; peso = nº de linhas em comum."""
    return ligar_por_grupo(paradas_da_linha)


def rede_C(linhas_da_parada: dict[str, list[str]]) -> nx.Graph:
    """C-space: linhas ligadas quando param numa mesma parada; peso = nº de paradas em comum."""
    return ligar_por_grupo(linhas_da_parada)


@dataclass
class RedesDoAno:
    """As redes de um ano: L dirigida e não dirigida, P e C, e as paradas de cada linha."""

    rede_l: nx.DiGraph
    rede_l_nd: nx.Graph
    paradas_da_linha: dict[str, list[str]]
    linhas_da_parada: dict[str, list[str]]
    rede_p: nx.Graph
    rede_c: nx.Graph

    @property
    def paradas(self) -> list[str]:
        """Paradas atendidas por alguma linha, em ordem (os nós do P-space)."""
        return list(self.rede_p)

    @property
    def linhas(self) -> list[str]:
        """Códigos das linhas, em ordem (os nós do C-space)."""
        return list(self.rede_c)


def carregar_redes(out: Path, ano: int) -> RedesDoAno:
    """Monta as redes de um ano a partir de data/processed."""
    rede_l = rede_L(out, ano)
    paradas_da_linha, linhas_da_parada = paradas_e_linhas(out, ano)
    return RedesDoAno(rede_l, nao_dirigida(rede_l), paradas_da_linha, linhas_da_parada,
                      rede_P(paradas_da_linha), rede_C(linhas_da_parada))


def categorias_do_ano(out: Path, ano: int) -> pd.Series:
    """Categoria da URBS de cada linha (COD) no ano."""
    return ler_csv(out, "lines.csv", ano).set_index("COD")["categoria"]


def matriz(rede, nos, peso=None, dirigida=True):
    """Matriz esparsa de adjacência na ordem de `nos` (peso=None -> 1 por aresta)."""
    posicao = {n: i for i, n in enumerate(nos)}
    origem, destino, valores = [], [], []
    for i, j, attrs in rede.edges(data=True):
        origem.append(posicao[i])
        destino.append(posicao[j])
        valores.append(1.0 if peso is None else float(attrs[peso]))
    m = csr_matrix((valores, (origem, destino)), shape=(len(nos), len(nos)))
    return m if dirigida or rede.is_directed() else m.maximum(m.T)


def distancias(rede, nos=None, peso=None):
    """Todas as distâncias (BFS sem peso, Dijkstra com peso); inf = sem caminho."""
    nos = list(rede) if nos is None else nos
    return shortest_path(matriz(rede, nos, peso), directed=rede.is_directed(), unweighted=peso is None), nos


def resumo_distancias(dist):
    """<l> nos pares alcançáveis, diâmetro e eficiência global (1/d, com 1/inf = 0)."""
    n = dist.shape[0]
    finito = np.isfinite(dist) & ~np.eye(n, dtype=bool)
    inversos = np.zeros_like(dist)
    inversos[finito] = 1.0 / dist[finito]
    return {"l_medio": float(dist[finito].mean()), "diametro": float(dist[finito].max()),
            "eficiencia_global": float(inversos.sum() / (n * (n - 1))),
            "frac_pares_alcancaveis": float(finito.sum() / (n * (n - 1)))}


def l_medio_saltos(rede, nos=None) -> float:
    """Caminho médio em saltos nos pares alcançáveis de uma rede não dirigida."""
    nos = sorted(rede) if nos is None else nos
    dist = shortest_path(matriz(rede, nos, dirigida=False), directed=False, unweighted=True)
    finito = np.isfinite(dist) & ~np.eye(len(nos), dtype=bool)
    return float(dist[finito].mean())


def gini(valores):
    """Coeficiente de Gini pela fórmula dos postos; 0 se a soma for zero."""
    ordenados = np.sort(np.asarray(valores, dtype=float))
    n = len(ordenados)
    if ordenados.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(ordenados) / (n * ordenados.sum()))


def n50(valores) -> int:
    """Menor nº de nós que soma metade do total (valores do maior para o menor)."""
    ordenados = np.sort(np.asarray(valores, dtype=float))[::-1]
    return int(np.searchsorted(np.cumsum(ordenados) / ordenados.sum(), 0.5) + 1)


class TrocaEspacial:
    """Troca dupla que preserva o grau e só aceita arestas novas com comprimento <= limite_m."""

    def __init__(self, rede: nx.Graph, xy: dict, limite_m: float):
        from scipy.spatial import cKDTree
        self.rede, self.limite = rede, limite_m
        self.nos = list(rede)
        self.pos = np.array([xy[n] for n in self.nos])
        self.idx = {n: i for i, n in enumerate(self.nos)}
        # A árvore é sobre os nós, que não se movem, então é montada uma vez.
        arvore = cKDTree(self.pos)
        self.perto = [[self.nos[j] for j in viz if j != i]
                      for i, viz in enumerate(arvore.query_ball_point(self.pos, limite_m))]

    def amostra(self, nswap: int, rng, max_tentativas=None):
        """Faz até `nswap` trocas e devolve (rede trocada, trocas feitas, tentativas)."""
        # Sortear duas arestas quaisquer quase nunca dá arestas novas curtas. Por isso: sorteia (a, b),
        # sorteia c perto de b e d vizinho de c; a troca (a,b),(c,d) -> (a,d),(c,b) só vale se |a - d| <= limite.
        trocada = self.rede.copy()
        arestas = list(trocada.edges())
        posicao_aresta = {frozenset(e): k for k, e in enumerate(arestas)}
        max_tentativas = max_tentativas or TENTATIVAS_POR_TROCA * nswap
        feitas = tentativas = 0
        while feitas < nswap and tentativas < max_tentativas:
            tentativas += 1
            i = int(rng.integers(len(arestas)))
            a, b = arestas[i]
            if rng.random() < 0.5:
                a, b = b, a
            candidatos = self.perto[self.idx[b]]
            if not candidatos:
                continue
            c = candidatos[int(rng.integers(len(candidatos)))]
            vizinhos_c = list(trocada[c])
            if not vizinhos_c:
                continue
            d = vizinhos_c[int(rng.integers(len(vizinhos_c)))]
            if len({a, b, c, d}) < 4 or trocada.has_edge(a, d) or trocada.has_edge(c, b):
                continue
            pos_a, pos_d = self.pos[self.idx[a]], self.pos[self.idx[d]]
            if np.hypot(pos_a[0] - pos_d[0], pos_a[1] - pos_d[1]) > self.limite:
                continue
            trocada.remove_edge(a, b)
            trocada.remove_edge(c, d)
            trocada.add_edge(a, d)
            trocada.add_edge(c, b)
            j = posicao_aresta.pop(frozenset((c, d)))
            del posicao_aresta[frozenset((a, b))]
            arestas[i], arestas[j] = (a, d), (c, b)
            posicao_aresta[frozenset((a, d))], posicao_aresta[frozenset((c, b))] = i, j
            feitas += 1
        return trocada, feitas, tentativas


def limite_espacial(rede_nd: nx.Graph) -> float:
    """Comprimento máximo de aresta nova no nulo espacial (p95 dos trechos observados)."""
    return float(np.quantile([attrs["dist_m"] for *_, attrs in rede_nd.edges(data=True)],
                             QUANTIL_LIMITE_ESPACIAL))


def nulos_de_grau(rede_nd: nx.Graph, replicas: int, rng):
    """Gera (nulo de configuração, nulo espacial, fração de trocas espaciais) com a mesma semente."""
    simples = nx.Graph(rede_nd.edges())
    trocas = TROCAS_POR_ARESTA * simples.number_of_edges()
    xy = {n: (rede_nd.nodes[n]["x"], rede_nd.nodes[n]["y"]) for n in rede_nd}
    espacial = TrocaEspacial(simples, xy, limite_espacial(rede_nd))
    for _ in range(replicas):
        semente = int(rng.integers(SEMENTE_MAX))
        configuracao = nx.double_edge_swap(simples.copy(), nswap=trocas,
                                           max_tries=TENTATIVAS_POR_ARESTA * simples.number_of_edges(),
                                           seed=semente)
        rede_espacial, feitas, _ = espacial.amostra(trocas, np.random.default_rng(semente))
        yield configuracao, rede_espacial, feitas / trocas
