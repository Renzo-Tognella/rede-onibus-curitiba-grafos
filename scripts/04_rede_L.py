#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4"]
# ///
"""Monta as arestas dirigidas do L-space (nó -> próximo nó do itinerário) de cada ano."""

from __future__ import annotations

import numpy as np
import pandas as pd

from comum import argumentos, ler_csv, salvar_csv


def linhas_excluidas(cadastro, exc):
    """CODs fora da análise principal: categorias, CODs fixos e linhas sem cadastro."""
    fora = cadastro["categoria"].isin(exc["categorias"]) | cadastro["COD"].isin(exc["cods"])
    if exc["sem_cadastro"]:
        fora |= ~cadastro["tem_cadastro"]
    return set(cadastro.loc[fora, "COD"])


def arestas(rotas, freq, grupos, nos):
    """Liga cada parada à seguinte no mesmo itinerário e soma partidas por par de nós."""
    sequencia = rotas.sort_values(["COD", "ITINERARY_ID", "SEQ"]).merge(grupos, on="NUM", how="left")
    if sequencia["node_id"].isna().any():
        raise ValueError("parada sem node_id")
    chave = ["COD", "ITINERARY_ID"]
    sequencia["v"] = sequencia.groupby(chave)["node_id"].shift(-1)
    sequencia["v_num"] = sequencia.groupby(chave)["NUM"].shift(-1)
    pares = sequencia.dropna(subset=["v"]).rename(columns={"node_id": "u"})
    lacos_num = int((pares["NUM"] == pares["v_num"]).sum())
    arestas_num = pares.loc[pares["NUM"] != pares["v_num"], ["NUM", "v_num"]].drop_duplicates()
    lacos_no = int((pares["u"] == pares["v"]).sum())
    pares = pares[pares["u"] != pares["v"]].merge(freq, on=chave, how="left")
    # Um itinerário que passa duas vezes pelo mesmo par conta uma vez.
    pares = pares.drop_duplicates(["u", "v", "COD", "ITINERARY_ID"])
    # Partidas vêm por linha e ponto de controle; itinerários da mesma linha no mesmo trecho herdam
    # as mesmas partidas (ex.: voltas da 023). Por isso: máximo dentro da linha, soma entre linhas.
    por_linha = pares.groupby(["u", "v", "COD"], as_index=False).agg(
        partidas_du=("partidas_du", "max"), n_itinerarios=("ITINERARY_ID", "size"))

    agregadas = por_linha.groupby(["u", "v"]).agg(
        peso=("partidas_du", "sum"), n_linhas=("COD", "size"),
        n_itinerarios=("n_itinerarios", "sum"),
        cods=("COD", lambda cods: ";".join(sorted(cods)))).reset_index()
    xy = nos.set_index("node_id")[["x", "y"]]
    xy_u, xy_v = xy.loc[agregadas["u"]].to_numpy(), xy.loc[agregadas["v"]].to_numpy()
    agregadas["dist_m"] = np.hypot(*(xy_u - xy_v).T).round(1)
    contagens = {"arestas_num": len(arestas_num), "lacos_num": lacos_num, "lacos_no": lacos_no}
    return agregadas, contagens


def main():
    args = argumentos(__doc__)
    rotas = ler_csv(args.out, "route_stops.csv")
    freq = ler_csv(args.out, "line_freq.csv")
    cadastro = ler_csv(args.out, "lines.csv")
    grupos = ler_csv(args.out, "stop_groups.csv")
    nos = ler_csv(args.out, "nodes.csv")

    for ano in args.anos:
        rotas_ano = rotas[rotas["ano"] == ano].drop(columns="ano")
        freq_ano = freq[freq["ano"] == ano][["COD", "ITINERARY_ID", "partidas_du"]]
        grupos_ano = grupos[grupos["ano"] == ano][["NUM", "node_id"]]
        fora = linhas_excluidas(cadastro[cadastro["ano"] == ano], args.cfg["exclusoes"])

        todas, contagens = arestas(rotas_ano, freq_ano, grupos_ano, nos)
        principal, _ = arestas(rotas_ano[~rotas_ano["COD"].isin(fora)], freq_ano, grupos_ano, nos)
        print(f"{ano}: arestas entre NUMs={contagens['arestas_num']:,} lacos_NUM={contagens['lacos_num']} "
              f"lacos_no={contagens['lacos_no']} | arestas L todas={len(todas):,} "
              f"principal={len(principal):,} (excluidas {len(fora)} linhas)")
        salvar_csv(principal, args.out / f"edges_L_{ano}.csv")
        salvar_csv(todas, args.out / f"edges_L_{ano}_todas.csv")
        salvar_csv(pd.DataFrame({"ano": ano, "COD": sorted(fora)}),
                   args.out / f"linhas_excluidas_{ano}.csv")


if __name__ == "__main__":
    main()
