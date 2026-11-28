#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "pyproj==3.8.0"]
# ///
"""Calcula as partidas por dia útil de cada itinerário a partir dos horários dos pontos de controle."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer

from comum import argumentos, ler_csv, salvar_csv


def partidas_do_itinerario(num_inicio, pontos, xy, raio):
    """Partidas de dia útil de um itinerário e o método usado (exato, proximo ou linha)."""
    exato = pontos.loc[pontos["ponto_key"] == num_inicio, "n"]
    if len(exato):
        return int(exato.iloc[0]), "exato"
    origem = xy.get(num_inicio)
    if origem is not None:
        perto = [(np.hypot(xy[p][0] - origem[0], xy[p][1] - origem[1]), n)
                 for p, n in pontos[["ponto_key", "n"]].itertuples(index=False) if p in xy]
        perto = [par for par in perto if par[0] <= raio]
        if perto:
            return int(min(perto)[1]), "proximo"
    return int(pontos["n"].max()), "linha"


def frequencia_do_ano(rotas, horarios, paradas, raio, crs):
    """Partidas de dia útil por itinerário, contadas no primeiro ponto de controle (plano, passo 3)."""
    dia_util = horarios[horarios["DIA"] == 1]
    contagem = dia_util.groupby(["COD", "ponto_key"]).size().rename("n").reset_index()
    pontos_da_linha = dict(tuple(contagem.groupby("COD")))

    para_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = para_xy.transform(paradas["lon"].to_numpy(), paradas["lat"].to_numpy())
    xy = dict(zip(paradas["NUM"], zip(x, y)))

    primeiras = rotas.sort_values("SEQ").groupby(["COD", "ITINERARY_ID"], as_index=False).first()
    saida = []
    for cod, itin, num in primeiras[["COD", "ITINERARY_ID", "NUM"]].itertuples(index=False):
        pontos = pontos_da_linha.get(cod)
        if pontos is None:
            saida.append((cod, itin, 0, "sem_horario"))
        else:
            saida.append((cod, itin, *partidas_do_itinerario(num, pontos, xy, raio)))
    return pd.DataFrame(saida, columns=["COD", "ITINERARY_ID", "partidas_du", "metodo"])


def main():
    args = argumentos(__doc__)
    rotas = ler_csv(args.out, "route_stops.csv")
    horarios = ler_csv(args.out, "schedules.csv")
    paradas = ler_csv(args.out, "stops.csv")
    partes = []
    for ano in args.anos:
        freq = frequencia_do_ano(rotas[rotas["ano"] == ano], horarios[horarios["ano"] == ano],
                                 paradas[paradas["ano"] == ano], args.cfg["raio_ponto_controle_m"],
                                 args.cfg["crs_metrico"])
        freq.insert(0, "ano", ano)
        partes.append(freq)
        metodos = freq["metodo"].value_counts().to_dict()
        print(f"{ano}: itinerarios={len(freq)} {metodos}")
    salvar_csv(pd.concat(partes, ignore_index=True), args.out / "line_freq.csv")


if __name__ == "__main__":
    main()
