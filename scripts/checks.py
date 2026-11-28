#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0"]
# ///
"""Confere as contagens esperadas do pipeline (plano, seção 1.4) e a integridade das tabelas."""

from __future__ import annotations

import pandas as pd

from comum import argumentos

# Valores medidos em 03/11/2026 e confirmados pelos scripts em 25/11/2026 (sha256 iguais).
ESPERADO = {
    "registros_pontosLinha": {2018: 20683, 2022: 18453, 2026: 17485},
    "num_distintos": {2018: 7022, 2022: 6998, 2026: 7248},
    "linhas_em_pontos": {2018: 316, 2022: 298, 2026: 313},
    "linhas_cadastradas": {2018: 309, 2022: 288, 2026: 309},
    "itinerarios": {2018: 789, 2022: 697, 2026: 693},
    "registros_tabelaLinha": {2018: 83723, 2022: 66078, 2026: 70826},
    "horarios_du": {2018: 37992, 2022: 30599, 2026: 33312},
    "horarios_sem_num": {2018: 2512, 2022: 0, 2026: 0},
    # 2018: o plano citava 14.598; os 4 horários iguais com TABELA diferente (linhas 603 e 650)
    # contam como veículos distintos, conforme a regra do passo 1, e dão 14.602.
    "partidas_du_max_por_linha": {2018: 14602, 2022: 11652, 2026: 12563},
    "metodo_exato": {2018: 686, 2022: 636, 2026: 644},
    "sem_horario": {2018: 78, 2022: 47, 2026: 41},
    # Agrupamento único (50 m, posição mais recente de cada NUM).
    "nos_no_ano": {2018: 4270, 2022: 4282, 2026: 4450},
    "arestas_L_todas": {2018: 7714, 2022: 7649, 2026: 8072},
    "linhas_excluidas": {2018: 28, 2022: 30, 2026: 29},
    "paradas_fora_cwb_antes_ajuste": {2018: 63, 2022: 89, 2026: 93},
    "bairros_com_parada": {2018: 75, 2022: 75, 2026: 75},
}
TOTAL_NOS = 4626
NOS_NOS_TRES_ANOS = 4074


def medir(p, ano):
    tipos = {"NUM": str, "COD": str, "ITINERARY_ID": str, "ponto_key": str, "node_id": str}
    ler = lambda nome: pd.read_csv(p / nome, dtype=tipos)  # noqa: E731
    rotas = ler("route_stops.csv").query("ano == @ano")
    sched = ler("schedules.csv").query("ano == @ano")
    lines = ler("lines.csv").query("ano == @ano")
    freq = ler("line_freq.csv").query("ano == @ano")
    sb = ler("stop_bairro.csv").query("ano == @ano")
    nos = pd.read_csv(p / "nodes.csv")
    du = sched[sched["DIA"] == 1]
    max_linha = du.groupby(["COD", "ponto_key"]).size().groupby("COD").max().sum()
    return {
        "registros_pontosLinha": len(rotas),
        "num_distintos": rotas["NUM"].nunique(),
        "linhas_em_pontos": rotas["COD"].nunique(),
        "linhas_cadastradas": int(lines["tem_cadastro"].sum()),
        "itinerarios": len(rotas[["COD", "ITINERARY_ID"]].drop_duplicates()),
        "registros_tabelaLinha": len(sched),
        "horarios_du": len(du),
        "horarios_sem_num": int(sched["ponto_key"].str.startswith("PONTO:").sum()),
        "partidas_du_max_por_linha": int(max_linha),
        "metodo_exato": int((freq["metodo"] == "exato").sum()),
        "sem_horario": int((freq["metodo"] == "sem_horario").sum()),
        "nos_no_ano": int(nos[f"em_{ano}"].sum()),
        "arestas_L_todas": len(pd.read_csv(p / f"edges_L_{ano}_todas.csv")),
        "linhas_excluidas": len(pd.read_csv(p / f"linhas_excluidas_{ano}.csv")),
        "paradas_fora_cwb_antes_ajuste": int((~sb["em_curitiba"] | sb["ajustada"]).sum()),
        "bairros_com_parada": sb["CD_BAIRRO"].nunique(),
    }


def integridade(p, ano, cfg):
    erros = []
    nos = set(pd.read_csv(p / "nodes.csv")["node_id"])
    grupos = pd.read_csv(p / "stop_groups.csv")
    if not set(grupos["node_id"]) <= nos:
        erros.append("stop_groups tem node_id fora de nodes.csv")
    excluidas = set(pd.read_csv(p / f"linhas_excluidas_{ano}.csv", dtype={"COD": str})["COD"])
    for nome in (f"edges_L_{ano}.csv", f"edges_L_{ano}_todas.csv"):
        e = pd.read_csv(p / nome, dtype={"cods": str})
        if (e["u"] == e["v"]).any():
            erros.append(f"{nome}: laço u == v")
        if (e["peso"] < 0).any() or e["peso"].isna().any():
            erros.append(f"{nome}: peso negativo ou nulo")
        if not (set(e["u"]) | set(e["v"])) <= nos:
            erros.append(f"{nome}: nó fora de nodes.csv")
        if e.duplicated(["u", "v"]).any():
            erros.append(f"{nome}: par (u, v) repetido")
        if nome == f"edges_L_{ano}.csv":
            usados = set(";".join(e["cods"]).split(";"))
            if usados & excluidas:
                erros.append(f"{nome}: linhas excluídas presentes: {sorted(usados & excluidas)}")
    stops = pd.read_csv(p / "stops.csv").query("ano == @ano")
    (la0, la1), (lo0, lo1) = cfg["caixa"]["lat"], cfg["caixa"]["lon"]
    if not (stops["lat"].between(la0, la1).all() and stops["lon"].between(lo0, lo1).all()):
        erros.append("parada fora da caixa de Curitiba")
    return erros


def main():
    args = argumentos(__doc__)
    falhas = []
    nos = pd.read_csv(args.out / "nodes.csv")
    if len(nos) != TOTAL_NOS:
        falhas.append(f"total de nós: {len(nos)} != {TOTAL_NOS}")
    tres = int(nos[[f"em_{a}" for a in (2018, 2022, 2026)]].all(axis=1).sum())
    if tres != NOS_NOS_TRES_ANOS:
        falhas.append(f"nós nos três anos: {tres} != {NOS_NOS_TRES_ANOS}")
    for ano in args.anos:
        medido = medir(args.out, ano)
        for nome, por_ano in ESPERADO.items():
            if medido[nome] != por_ano[ano]:
                falhas.append(f"{ano} {nome}: medido {medido[nome]} != esperado {por_ano[ano]}")
        falhas += [f"{ano} {e}" for e in integridade(args.out, ano, args.cfg)]
        print(f"{ano}: {len(ESPERADO)} contagens conferidas")
    if falhas:
        raise SystemExit("FALHOU:\n" + "\n".join(falhas))
    print("ok: todas as checagens passaram")


if __name__ == "__main__":
    main()
