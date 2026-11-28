#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "pyproj==3.8.0"]
# ///
"""Agrupa paradas do mesmo lugar (mesmo GRUPO ou a até 50 m) em nós estáveis para os três anos."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from comum import argumentos, ascii_slug, salvar_csv


class UniaoBusca:
    """Union-find com compressão de caminho."""

    def __init__(self, n):
        self.pai = list(range(n))

    def achar(self, i):
        while self.pai[i] != i:
            self.pai[i] = self.pai[self.pai[i]]
            i = self.pai[i]
        return i

    def unir(self, a, b):
        ra, rb = self.achar(a), self.achar(b)
        if ra != rb:
            self.pai[max(ra, rb)] = min(ra, rb)


def nome_terminal(nome):
    """'Terminal Pinheirinho- 684-Rio Bonito' -> 'pinheirinho'; None se não for terminal."""
    if not isinstance(nome, str) or not nome.strip().lower().startswith("terminal"):
        return None
    resto = re.split(r"[-(/,]", nome.strip()[len("terminal"):], maxsplit=1)[0]
    return ascii_slug(resto) or None


def agrupar(stops, raio, crs):
    """Une paradas do mesmo GRUPO ou a até `raio` m; devolve NUM -> node_id e x, y em metros."""
    # Uma linha por NUM, na posição do ano mais recente: a posição antiga de uma parada que mudou
    # de lugar encadearia lugares que nunca coexistiram (reproduz as contagens do plano, seção 1.2).
    if stops["NUM"].duplicated().any():
        raise ValueError("agrupar espera uma linha por NUM")
    nums = sorted(stops["NUM"].unique())
    indice = {num: i for i, num in enumerate(nums)}
    uf = UniaoBusca(len(nums))

    # Mesmo GRUPO no mesmo ano -> mesmo lugar.
    com_grupo = stops.dropna(subset=["grupo"])
    for _, membros in com_grupo.groupby(["ano", "grupo"])["NUM"]:
        ids = [indice[n] for n in membros]
        for outro in ids[1:]:
            uf.unir(ids[0], outro)

    # Pares a até `raio` metros entre quaisquer posições (de qualquer ano).
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        stops["lon"].to_numpy(), stops["lat"].to_numpy())
    pontos = np.column_stack([x, y])
    dono = stops["NUM"].map(indice).to_numpy()
    for a, b in cKDTree(pontos).query_pairs(raio, output_type="ndarray"):
        uf.unir(dono[a], dono[b])

    raiz = np.array([uf.achar(i) for i in range(len(nums))])
    # node_id estável: ordem do menor NUM do grupo.
    ordem = {r: k for k, r in enumerate(dict.fromkeys(raiz))}
    mapa = pd.DataFrame({"NUM": nums, "node_id": [f"N{ordem[r]:05d}" for r in raiz]})
    xy = pd.DataFrame({"NUM": stops["NUM"], "x": x, "y": y})
    return mapa.merge(xy, on="NUM")


def atributos_dos_nos(stops, mapa):
    """Centróide, nº de NUMs, extensão, terminal e presença em cada ano de cada nó."""
    recente = stops.sort_values("ano").drop_duplicates("NUM", keep="last").merge(mapa, on="NUM")
    s = stops.merge(mapa[["NUM", "node_id"]], on="NUM")
    s["terminal"] = s["nome"].map(nome_terminal)
    terminais = (s.dropna(subset=["terminal"]).sort_values("ano")
                 .groupby("node_id")["terminal"].agg(lambda v: v.value_counts().index[0]))
    nos = recente.groupby("node_id").agg(x=("x", "mean"), y=("y", "mean"),
                                         lat=("lat", "mean"), lon=("lon", "mean"),
                                         n_num=("NUM", "nunique"))
    extensao = recente.groupby("node_id").apply(
        lambda g: float(np.hypot(g["x"].max() - g["x"].min(), g["y"].max() - g["y"].min())),
        include_groups=False)
    nos["extensao_m"] = extensao.round(1)
    nos["terminal"] = terminais
    nos["eh_terminal"] = nos["terminal"].notna()
    for ano, grupo in s.groupby("ano"):
        nos[f"em_{ano}"] = nos.index.isin(grupo["node_id"])
    return nos.reset_index()


def main():
    args = argumentos(__doc__, raio={"type": float, "default": None})
    raio = args.raio if args.raio is not None else args.cfg["raio_agrupamento_m"]
    stops = pd.read_csv(args.out / "stops.csv", dtype={"NUM": str, "grupo": str})
    stops = stops[stops["ano"].isin(args.anos)].reset_index(drop=True)

    recente = stops.sort_values("ano").drop_duplicates("NUM", keep="last").reset_index(drop=True)
    mapa = agrupar(recente, raio, args.cfg["crs_metrico"])
    nos = atributos_dos_nos(stops, mapa)
    grupos = stops[["ano", "NUM"]].merge(mapa[["NUM", "node_id"]], on="NUM")

    por_ano = ", ".join(f"{ano}={int(nos[f'em_{ano}'].sum()):,}" for ano in args.anos)
    em_todos = int(nos[[f"em_{ano}" for ano in args.anos]].all(axis=1).sum())
    print(f"raio {raio:g} m: {len(nos):,} nós na união; {por_ano}; nos três anos={em_todos:,}; "
          f"maior grupo={int(nos['n_num'].max())} NUMs; terminais={int(nos['eh_terminal'].sum())}")
    sufixo = "" if raio == args.cfg["raio_agrupamento_m"] else f"_r{raio:g}"
    salvar_csv(grupos, args.out / f"stop_groups{sufixo}.csv")
    salvar_csv(nos, args.out / f"nodes{sufixo}.csv")


if __name__ == "__main__":
    main()
