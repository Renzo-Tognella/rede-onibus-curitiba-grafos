#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0"]
# ///
"""Lê os JSON da URBS de cada ano e grava paradas, itinerários, linhas e horários normalizados."""

from __future__ import annotations

import json
import lzma
import re

import pandas as pd

from comum import argumentos, ascii_slug, salvar_csv

# Vocabulário fixo; os nomes de 2018 perderam acentos ('?'), então a junção é por padrão.
CATEGORIAS = ["alimentador", "circular_centro", "convencional", "expresso", "interbairros",
              "jardineira", "ligeirao", "linha_direta", "madrugueiro", "troncal",
              "servico_aos_operadores"]
TIPOS = ["chapeu_chines", "concreto", "domus", "especial_madrugueiro", "estacao_tubo",
         "fora_do_padrao", "linha_turismo", "novo_mobiliario", "outros", "placa_em_cano",
         "placa_em_poste", "plataforma", "sem_demarcacao"]
HORA = re.compile(r"^\d{2}:\d{2}$")


def mapear(valor, vocabulario, campo):
    """Leva o texto bruto a um termo do vocabulário; falha se nenhum ou mais de um casar."""
    slug = ascii_slug(valor)
    if not slug:
        return None
    padrao = re.compile("^" + slug.replace("?", ".") + "$")
    casados = [v for v in vocabulario if padrao.match(v)]
    if len(casados) != 1:
        raise ValueError(f"{campo}: valor {valor!r} casou com {casados}")
    return casados[0]


def numero(texto):
    """Converte LAT/LON aceitando ponto (2018) ou vírgula (2022, 2026)."""
    return float(str(texto).replace(",", "."))


def ler(raw, ano, dia, tipo):
    """Lê um JSON compactado da URBS com tudo como texto."""
    with lzma.open(raw / "urbs" / f"{ano}_{dia}_{tipo}.json.xz", "rt", encoding="utf-8") as f:
        return pd.DataFrame(json.load(f), dtype=str)


def paradas_e_itinerarios(pontos, ano, caixa):
    """Uma linha por parada (NUM) e uma por (itinerário, SEQ); falha se alguma parada sair da caixa."""
    pontos = pontos.copy()
    pontos["SEQ"] = pontos["SEQ"].astype(int)
    pontos["lat"] = pontos["LAT"].map(numero)
    pontos["lon"] = pontos["LON"].map(numero)
    pontos = pontos.sort_values(["COD", "ITINERARY_ID", "SEQ"], kind="stable")

    fora = pontos[~pontos["lat"].between(*caixa["lat"]) | ~pontos["lon"].between(*caixa["lon"])]
    if len(fora):
        raise ValueError(f"{ano}: {len(fora)} paradas fora da caixa de Curitiba")

    n_coords = pontos.groupby("NUM")[["lat", "lon"]].nunique().max(axis=1)
    for num in n_coords[n_coords > 1].index:
        print(f"  aviso {ano}: NUM {num} tem mais de uma coordenada; fica a primeira")

    stops = pontos.drop_duplicates("NUM", keep="first")
    stops = pd.DataFrame({
        "ano": ano, "NUM": stops["NUM"], "lat": stops["lat"], "lon": stops["lon"],
        "nome": stops["NOME"], "tipo": stops["TIPO"].map(lambda v: mapear(v, TIPOS, "TIPO")),
        "grupo": stops["GRUPO"].replace("", pd.NA),
    })
    rotas = pontos[["COD", "ITINERARY_ID", "SEQ", "NUM"]].drop_duplicates()
    duplicatas = len(pontos) - len(rotas)
    if duplicatas:
        print(f"  aviso {ano}: {duplicatas} linhas duplicadas removidas de pontosLinha")
    rotas.insert(0, "ano", ano)
    return stops, rotas


def horarios(tabela, ano):
    """Horários sem duplicatas exatas, com a chave do ponto de controle; devolve também os sem NUM."""
    tabela = tabela.copy()
    invalidas = ~tabela["HORA"].str.match(HORA)
    if invalidas.any():
        raise ValueError(f"{ano}: {invalidas.sum()} horas fora do formato HH:MM")
    # Sem NUM, cada PONTO vira uma chave própria; sem isso as partidas se somam num ponto vazio.
    tabela["ponto_key"] = tabela["NUM"].where(tabela["NUM"] != "", "PONTO:" + tabela["PONTO"])
    sched = tabela[["COD", "ponto_key", "HORA", "DIA", "TABELA"]].drop_duplicates()
    sched["DIA"] = sched["DIA"].astype(int)
    sched.insert(0, "ano", ano)
    return sched, int((tabela["NUM"] == "").sum())


def linhas_do_ano(cadastro, rotas, sched, ano):
    """Linhas do cadastro e das rotas, com categoria e se têm itinerário e horário de dia útil."""
    cad = cadastro.assign(categoria=cadastro["CATEGORIA_SERVICO"].map(
        lambda v: mapear(v, CATEGORIAS, "CATEGORIA_SERVICO")))
    cods = sorted(set(cad["COD"]) | set(rotas["COD"]))
    com_du = set(sched.loc[sched["DIA"] == 1, "COD"])
    base = pd.DataFrame({"ano": ano, "COD": cods})
    base = base.merge(cad[["COD", "NOME", "categoria"]].rename(columns={"NOME": "nome"}),
                      on="COD", how="left")
    base["tem_cadastro"] = base["COD"].isin(cad["COD"])
    base["tem_itinerario"] = base["COD"].isin(rotas["COD"])
    base["tem_horario_du"] = base["COD"].isin(com_du)
    return base


def main():
    args = argumentos(__doc__, dia={"default": None, "help": "data MM_DD (padrão: snapshot)"})
    dia = args.dia or args.cfg["snapshot"]
    tabelas = {"stops": [], "route_stops": [], "lines": [], "schedules": []}
    for ano in args.anos:
        print(f"{ano}:")
        pontos = ler(args.raw, ano, dia, "pontosLinha")
        stops, rotas = paradas_e_itinerarios(pontos, ano, args.cfg["caixa"])
        sched, sem_num = horarios(ler(args.raw, ano, dia, "tabelaLinha"), ano)
        lines = linhas_do_ano(ler(args.raw, ano, dia, "linhas"), rotas, sched, ano)
        print(f"  pontosLinha={len(pontos):,} NUM={len(stops):,} itinerarios="
              f"{rotas[['COD', 'ITINERARY_ID']].drop_duplicates().shape[0]} "
              f"horarios={len(sched):,} sem_NUM={sem_num:,}")
        for nome, df in zip(tabelas, (stops, rotas, lines, sched)):
            tabelas[nome].append(df)

    sufixo = "" if dia == args.cfg["snapshot"] else f"_{dia}"
    for nome, partes in tabelas.items():
        salvar_csv(pd.concat(partes, ignore_index=True), args.out / f"{nome}{sufixo}.csv")


if __name__ == "__main__":
    main()
