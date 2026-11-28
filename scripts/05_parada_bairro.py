#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "geopandas==1.2.0", "pyogrio==0.13.0", "shapely==2.2.0",
#                 "pyproj==3.8.0"]
# ///
"""Põe cada parada e cada nó num bairro de Curitiba pela malha de bairros do IBGE 2022."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from comum import argumentos, salvar_csv


def ler_malha(caminho, crs):
    malha = gpd.read_file(caminho, engine="pyogrio")
    malha = malha[["CD_BAIRRO", "NM_BAIRRO", "CD_MUN", "NM_MUN", "geometry"]].to_crs(crs)
    return malha.astype({"CD_BAIRRO": str, "CD_MUN": str})


def atribuir(pontos, malha, cd_curitiba, tolerancia):
    """Junção espacial; paradas a até `tolerancia` m da divisa vão ao bairro mais próximo."""
    dentro = gpd.sjoin(pontos, malha, predicate="within", how="left").drop(columns="index_right")
    dentro = dentro[~dentro.index.duplicated(keep="first")]
    em_cwb = dentro["CD_MUN"] == cd_curitiba
    dentro["ajustada"] = False

    cwb = malha[malha["CD_MUN"] == cd_curitiba]
    fora = dentro[~em_cwb]
    if len(fora):
        perto = gpd.sjoin_nearest(fora[["geometry"]], cwb, max_distance=tolerancia,
                                  distance_col="dist_divisa_m").drop(columns="index_right")
        perto = perto[~perto.index.duplicated(keep="first")]
        for col in ["CD_BAIRRO", "NM_BAIRRO", "CD_MUN", "NM_MUN"]:
            dentro.loc[perto.index, col] = perto[col]
        dentro.loc[perto.index, "ajustada"] = True

    em_cwb = dentro["CD_MUN"] == cd_curitiba
    dentro["municipio"] = dentro["NM_MUN"].fillna("sem_malha")
    dentro.loc[~em_cwb, ["CD_BAIRRO", "NM_BAIRRO"]] = pd.NA
    dentro["em_curitiba"] = em_cwb
    return pd.DataFrame(dentro.drop(columns=["geometry", "CD_MUN", "NM_MUN"]))


def main():
    args = argumentos(__doc__)
    crs, cd, tol = args.cfg["crs_metrico"], args.cfg["cd_mun_curitiba"], args.cfg["tolerancia_divisa_m"]
    malha = ler_malha(args.raw / "ibge" / "PR_bairros_CD2022.gpkg", crs)

    stops = pd.read_csv(args.out / "stops.csv", dtype={"NUM": str})
    stops = stops[stops["ano"].isin(args.anos)]
    pontos = gpd.GeoDataFrame(stops[["ano", "NUM"]],
                              geometry=gpd.points_from_xy(stops["lon"], stops["lat"]),
                              crs="EPSG:4326").to_crs(crs)
    parada_bairro = atribuir(pontos, malha, cd, tol)
    for ano, do_ano in parada_bairro.groupby("ano"):
        print(f"{ano}: em Curitiba={int(do_ano['em_curitiba'].sum()):,} (ajustadas na divisa="
              f"{int(do_ano['ajustada'].sum())}) fora={int((~do_ano['em_curitiba']).sum())} "
              f"sem_malha={int((do_ano['municipio'] == 'sem_malha').sum())} "
              f"bairros com parada={do_ano['CD_BAIRRO'].nunique()}")
    salvar_csv(parada_bairro, args.out / "stop_bairro.csv")

    nos = pd.read_csv(args.out / "nodes.csv")
    gnos = gpd.GeoDataFrame(nos[["node_id"]], geometry=gpd.points_from_xy(nos["x"], nos["y"]),
                            crs=crs)
    no_bairro = atribuir(gnos, malha, cd, tol)
    print(f"nós: em Curitiba={int(no_bairro['em_curitiba'].sum()):,} "
          f"fora={int((~no_bairro['em_curitiba']).sum())} bairros={no_bairro['CD_BAIRRO'].nunique()}")
    salvar_csv(no_bairro, args.out / "node_bairro.csv")


if __name__ == "__main__":
    main()
