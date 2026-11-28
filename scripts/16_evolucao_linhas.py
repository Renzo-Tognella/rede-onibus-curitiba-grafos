#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0"]
# ///
"""Compara cada linha entre 2018, 2022 e 2026: se manteve, sumiu, é nova ou mudou de trajeto, e a oferta."""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from comum import argumentos, ler_csv, salvar_csv

LIMIAR_MESMO_TRAJETO = 0.8  # Jaccard dos nós atendidos
DESTINOS = ["manteve", "mudou_trajeto", "sumiu", "nova"]


def destino(nos_a, nos_b):
    """Classifica a passagem de um ano a outro pelo conjunto de nós que a linha atende."""
    if not nos_a and not nos_b:
        return "ausente", None
    if not nos_b:
        return "sumiu", None
    if not nos_a:
        return "nova", None
    jaccard = len(nos_a & nos_b) / len(nos_a | nos_b)
    return ("manteve" if jaccard >= LIMIAR_MESMO_TRAJETO else "mudou_trajeto"), round(jaccard, 3)


def tabela_destino(out, anos):
    """Uma linha por COD: partidas, nós, categoria e exclusão por ano, e o destino entre cada par de anos."""
    cadastro = ler_csv(out, "lines.csv")
    horarios = ler_csv(out, "schedules.csv")
    nos = (ler_csv(out, "route_stops.csv").merge(ler_csv(out, "stop_groups.csv"), on=["ano", "NUM"])
           .groupby(["ano", "COD"])["node_id"].agg(frozenset).to_dict())
    # Partidas da linha = maior nº de horários DU num ponto de controle (mesma regra do checks.py).
    partidas = (horarios[horarios["DIA"] == 1].groupby(["ano", "COD", "ponto_key"]).size()
                .groupby(["ano", "COD"]).max().to_dict())
    excluidas = {(ano, cod) for ano in anos for cod in ler_csv(out, f"linhas_excluidas_{ano}.csv")["COD"]}

    # Categoria do próprio ano (uma linha pode ser reclassificada); "categoria" = a mais recente.
    com_categoria = cadastro.dropna(subset=["categoria"])
    categoria_no_ano = com_categoria.set_index(["ano", "COD"])["categoria"].to_dict()
    categoria_recente = (com_categoria.sort_values("ano").drop_duplicates("COD", keep="last")
                         .set_index("COD")["categoria"])
    linhas = []
    for cod in sorted(set(cadastro["COD"])):
        linha = {"COD": cod, "categoria": categoria_recente.get(cod, "sem_cadastro")}
        for ano in anos:
            linha[f"partidas_{ano}"] = int(partidas.get((ano, cod), 0))
            linha[f"nos_{ano}"] = len(nos.get((ano, cod), ()))
            linha[f"excluida_{ano}"] = (ano, cod) in excluidas
            linha[f"categoria_{ano}"] = categoria_no_ano.get((ano, cod), linha["categoria"])
        for ano_a, ano_b in combinations(anos, 2):
            situacao, jaccard = destino(nos.get((ano_a, cod), frozenset()), nos.get((ano_b, cod), frozenset()))
            linha[f"destino_{ano_a}_{ano_b}"], linha[f"jaccard_{ano_a}_{ano_b}"] = situacao, jaccard
        linhas.append(linha)
    return pd.DataFrame(linhas)


def resumo_destino(tab, anos):
    """Quantas linhas mantiveram, mudaram de trajeto, sumiram ou são novas em cada par de anos."""
    linhas = []
    for ano_a, ano_b in combinations(anos, 2):
        contagem = tab[f"destino_{ano_a}_{ano_b}"].value_counts()
        linhas.append({"de": ano_a, "para": ano_b, **{d: int(contagem.get(d, 0)) for d in DESTINOS}})
    return pd.DataFrame(linhas)


def oferta_por_categoria(tab, anos):
    """Linhas e partidas por categoria (análise principal de cada ano), com a variação entre anos e o total."""
    linhas = []
    for categoria in sorted(set(tab[[f"categoria_{ano}" for ano in anos]].stack())):
        linha = {"categoria": categoria}
        for ano in anos:
            ativa = (tab[f"categoria_{ano}"] == categoria) & (tab[f"nos_{ano}"] > 0) & ~tab[f"excluida_{ano}"]
            linha[f"linhas_{ano}"] = int(ativa.sum())
            linha[f"partidas_{ano}"] = int(tab.loc[ativa, f"partidas_{ano}"].sum())
        linhas.append(linha)
    oferta = pd.DataFrame(linhas)
    oferta = oferta[oferta.drop(columns="categoria").sum(axis=1) > 0]
    for ano_a, ano_b in zip(anos, anos[1:]):
        base = oferta[f"partidas_{ano_a}"].where(oferta[f"partidas_{ano_a}"] > 0)
        oferta[f"var_pct_{ano_a}_{ano_b}"] = ((oferta[f"partidas_{ano_b}"] / base - 1) * 100).round(1)
    total = {k: int(v) for k, v in oferta.filter(regex=r"^(linhas|partidas)_").sum().items()}
    for ano_a, ano_b in zip(anos, anos[1:]):
        variacao = (total[f"partidas_{ano_b}"] / total[f"partidas_{ano_a}"] - 1) * 100
        total[f"var_pct_{ano_a}_{ano_b}"] = round(variacao, 1)
    return pd.concat([oferta, pd.DataFrame([{"categoria": "TOTAL", **total}])], ignore_index=True)


def main():
    args = argumentos(__doc__, com_resultados=True)
    tab = tabela_destino(args.out, args.anos)
    salvar_csv(tab, args.results / "tab_destino_linhas.csv")
    resumo = resumo_destino(tab, args.anos)
    print(resumo.to_string(index=False))
    salvar_csv(resumo, args.results / "tab_destino_resumo.csv")
    oferta = oferta_por_categoria(tab, args.anos)
    print(oferta.to_string(index=False))
    salvar_csv(oferta, args.results / "tab_partidas_categoria.csv")


if __name__ == "__main__":
    main()
