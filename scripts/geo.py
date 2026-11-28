"""Malha de bairros de Curitiba (IBGE 2022) para mapas e distâncias."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd


def malha_curitiba(raw: Path, cfg: dict) -> gpd.GeoDataFrame:
    """Bairros de Curitiba no CRS métrico do projeto, com CD_BAIRRO como texto."""
    malha = gpd.read_file(raw / "ibge" / "PR_bairros_CD2022.gpkg", engine="pyogrio").to_crs(cfg["crs_metrico"])
    malha = malha[malha["CD_MUN"].astype(str) == cfg["cd_mun_curitiba"]]
    return malha.astype({"CD_BAIRRO": str})
