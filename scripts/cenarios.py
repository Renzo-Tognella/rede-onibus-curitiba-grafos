"""Rede de um ano para cenários de falha: baldeações via C-space e métricas do L-space após remoções."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree

from comum import CD_BAIRRO_CENTRO, SEED, ler_csv
from redes import nao_dirigida, rede_L

CAMINHADA_M = 500          # quem perde o ponto caminha até o nó servido mais próximo a até 500 m
FONTES_EFICIENCIA = 400    # fontes sorteadas para estimar a eficiência global do L-space
BLOCO_LINHAS = 800         # linhas da matriz h calculadas por vez (memória)


class RedeCenarios:
    """Rede de um ano pronta para os cenários: itinerários, nós, bairros e L-space."""

    def __init__(self, out: Path, ano: int):
        self.ano = ano
        self.rede_l = rede_L(out, ano)
        self.rede_l_nd = nao_dirigida(self.rede_l)
        self.nos = sorted(self.rede_l)
        self.idx = {n: i for i, n in enumerate(self.nos)}
        self.n0 = len(self.nos)
        grupos = ler_csv(out, "stop_groups.csv", ano)
        self.itinerarios = self._itinerarios(out, ano, grupos)
        self.categoria = ler_csv(out, "lines.csv", ano).set_index("COD")["categoria"].to_dict()
        self.n_num = grupos.groupby("node_id").size().reindex(self.nos).fillna(0).to_numpy()
        attrs = pd.DataFrame([self.rede_l.nodes[n] for n in self.nos], index=self.nos)
        self.xy = attrs[["x", "y"]].to_numpy()
        self.tipo = attrs["tipo"].to_numpy()
        self.terminal = attrs["terminal"].to_numpy()
        self.bairro = attrs["CD_BAIRRO"].where(attrs["em_curitiba"].astype(bool)).to_numpy()
        self.centro = np.flatnonzero(self.bairro == CD_BAIRRO_CENTRO)
        self.adj = self._adjacencia()
        self.k0 = np.asarray(self.adj.sum(axis=1)).ravel()

    def _itinerarios(self, out, ano, grupos):
        """COD -> lista de itinerários como sequências de índices de nó, sem repetição consecutiva."""
        rotas = ler_csv(out, "route_stops.csv", ano)
        fora = set(ler_csv(out, f"linhas_excluidas_{ano}.csv")["COD"])
        sequencias = (rotas[~rotas["COD"].isin(fora)].merge(grupos, on=["ano", "NUM"])
                      .sort_values(["COD", "ITINERARY_ID", "SEQ"]))
        itinerarios = {}
        for (cod, _), seq in sequencias.groupby(["COD", "ITINERARY_ID"])["node_id"]:
            ids = [self.idx[n] for n in seq if n in self.idx]
            ids = [x for k, x in enumerate(ids) if k == 0 or x != ids[k - 1]]
            itinerarios.setdefault(cod, []).append(np.array(ids))
        return itinerarios

    def _adjacencia(self):
        """Matriz de adjacência simétrica do L-space não dirigido."""
        origem, destino = zip(*[(self.idx[u], self.idx[v]) for u, v in self.rede_l_nd.edges()])
        m = csr_matrix((np.ones(len(origem)), (origem, destino)), shape=(self.n0, self.n0))
        return (m + m.T).tocsr()

    # ------------------------------------------------ baldeações via C-space

    def unidades(self, modo, removidos, linhas_fora=frozenset()):
        """Conjuntos de nós de cada unidade de linha depois da remoção (modo skip ou cut)."""
        removido = np.zeros(self.n0, dtype=bool)
        removido[list(removidos)] = True
        saida = []
        for cod, itins in self.itinerarios.items():
            if cod in linhas_fora:
                continue
            saida += _unidades_skip(itins, removido) if modo == "skip" else _unidades_cut(itins, removido)
        return saida

    def _membros_com_caminhada(self, unidades):
        """Unidades de cada nó; nó sem serviço herda as do nó servido mais próximo a até CAMINHADA_M."""
        membros = [[] for _ in range(self.n0)]
        for k, nos in enumerate(unidades):
            for n in nos:
                membros[n].append(k)
        servido = np.array([bool(m) for m in membros])
        if servido.any():
            arvore = cKDTree(self.xy[servido])
            ids_servidos = np.flatnonzero(servido)
            for n in np.flatnonzero(~servido):
                dist, j = arvore.query(self.xy[n], distance_upper_bound=CAMINHADA_M)
                if np.isfinite(dist):
                    membros[n] = membros[ids_servidos[j]]
        return membros, servido.any()

    def _distancias_entre_unidades(self, unidades):
        """BFS no C-space: duas unidades se ligam se dividem um nó."""
        origem, destino = [], []
        for k, nos in enumerate(unidades):
            origem += [k] * len(nos)
            destino += list(nos)
        membro = csr_matrix((np.ones(len(origem)), (origem, destino)), shape=(len(unidades), self.n0))
        adj_c = (membro @ membro.T).tocsr()
        adj_c.setdiag(0)
        adj_c.eliminate_zeros()
        return shortest_path(adj_c, directed=False, unweighted=True).astype(np.float32)

    def baldeacoes(self, unidades, bloco=BLOCO_LINHAS):
        """h(a, b) = menor nº de baldeações; nós sem serviço usam o nó servido a até 500 m."""
        membros, algum_servido = self._membros_com_caminhada(unidades)
        if not algum_servido:
            return np.full((self.n0, self.n0), np.inf, dtype=np.float32)
        dist_c = self._distancias_entre_unidades(unidades)
        com = np.array([n for n in range(self.n0) if membros[n]])
        plano = np.concatenate([membros[n] for n in com])          # unidades de cada nó, em sequência
        inicio = np.r_[0, np.cumsum([len(membros[n]) for n in com])[:-1]]
        # D(ℓ, b) = min sobre as unidades ℓ' de b de d_C(ℓ, ℓ'): mínimo por blocos de colunas.
        unidade_no = np.minimum.reduceat(dist_c[:, plano], inicio, axis=1)   # U x |com|
        h = np.full((self.n0, self.n0), np.inf, dtype=np.float32)
        for k in range(0, len(com), bloco):
            # h(a, b) = min sobre as unidades ℓ de a de D(ℓ, b): mínimo por blocos de linhas.
            sub = com[k:k + bloco]
            fim = inicio[k + bloco] if k + bloco < len(com) else len(plano)
            linhas_plano = plano[inicio[k]:fim]
            inicios_bloco = inicio[k:k + bloco] - inicio[k]
            h[np.ix_(sub, com)] = np.minimum.reduceat(unidade_no[linhas_plano, :], inicios_bloco, axis=0)
        return h

    def impacto(self, h):
        """E_h e h_c por nó, h médio da cidade."""
        inversos = 1.0 / (1.0 + h)
        np.fill_diagonal(inversos, 0)
        eficiencia = inversos.sum(axis=1) / (self.n0 - 1)
        ao_centro = h[:, self.centro].min(axis=1)
        finito = np.isfinite(h) & ~np.eye(self.n0, dtype=bool)
        return eficiencia, ao_centro, float(h[finito].mean())

    def impacto_de(self, modo, removidos=frozenset(), linhas_fora=frozenset()):
        """Atalho: unidades -> baldeações -> impacto."""
        return self.impacto(self.baldeacoes(self.unidades(modo, removidos, linhas_fora)))

    # ------------------------------------------------ L-space após remoção

    def l_space(self, removidos, rng=None, com_eficiencia=True):
        """S, kappa e eficiência (amostrada) no L-space não dirigido sem os nós removidos."""
        manter = np.ones(self.n0, dtype=bool)
        manter[list(removidos)] = False
        sub = self.adj[manter][:, manter]
        if sub.shape[0] == 0:
            return {"S": 0.0, "kappa": 0.0, "E_glob": 0.0}
        _, rotulos = connected_components(sub, directed=False)
        grau = np.asarray(sub.sum(axis=1)).ravel()
        resultado = {"S": float(np.bincount(rotulos).max() / self.n0),
                     "kappa": float((grau ** 2).mean() / grau.mean()) if grau.mean() > 0 else 0.0}
        if com_eficiencia:
            rng = rng or np.random.default_rng(SEED)
            n_restantes = sub.shape[0]
            fontes = rng.choice(n_restantes, size=min(FONTES_EFICIENCIA, n_restantes), replace=False)
            dist = shortest_path(sub, directed=False, unweighted=True, indices=fontes)
            dist[dist == 0] = np.inf
            resultado["E_glob"] = float((1 / dist).sum() * (n_restantes / len(fontes)) / (self.n0 * (self.n0 - 1)))
        return resultado


def _unidades_skip(itins, removido):
    """Skip: a linha passa direto pelos nós removidos; uma unidade por linha."""
    nos = np.unique(np.concatenate(itins))
    nos = nos[~removido[nos]]
    return [nos] if len(nos) else []


def _unidades_cut(itins, removido):
    """Cut: parte cada itinerário nos nós removidos; pedaços da linha que dividem um nó viram uma unidade."""
    pedacos = []
    for seq in itins:
        for parte in np.split(seq, np.flatnonzero(removido[seq])):
            parte = parte[~removido[parte]]
            if len(parte) >= 2:
                pedacos.append(set(parte.tolist()))
    juntos = []
    for pedaco in pedacos:
        for encostado in [j for j in juntos if j & pedaco]:
            pedaco |= encostado
            juntos.remove(encostado)
        juntos.append(pedaco)
    return [np.array(sorted(j)) for j in juntos]


def por_bairro(rede: RedeCenarios, base, cenario):
    """ΔE_b, Δh_c e f_sem por bairro; ΔE_cidade = média simples dos bairros."""
    eficiencia0, centro0, _ = base
    eficiencia1, centro1, _ = cenario
    por_no = pd.DataFrame({"bairro": rede.bairro, "perda": (eficiencia0 - eficiencia1) / eficiencia0,
                           "hc0": centro0, "hc1": centro1}).dropna(subset=["bairro"])
    acesso = np.isfinite(por_no["hc0"]) & np.isfinite(por_no["hc1"])
    por_no["dhc"] = np.where(acesso, por_no["hc1"] - por_no["hc0"], np.nan)
    por_no["sem"] = np.isfinite(por_no["hc0"]) & ~np.isfinite(por_no["hc1"])
    bairros = por_no.groupby("bairro").agg(dE=("perda", "mean"), dh_c=("dhc", "mean"), f_sem=("sem", "mean"))
    return bairros, float(bairros["dE"].mean())
