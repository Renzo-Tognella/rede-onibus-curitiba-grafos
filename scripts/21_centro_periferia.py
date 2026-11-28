#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "geopandas==1.2.0",
#                 "pyogrio==0.13.0", "shapely==2.2.0", "pyproj==3.8.0", "matplotlib==3.11.2"]
# ///
"""Junta os cenários de falha: limiar f_c, curvas, pontos críticos, categorias, centro × periferia e bacias."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from comum import CD_BAIRRO_CENTRO, CORES_ANO, SEED, argumentos, ler_csv, salvar_csv, salvar_figura, salvar_json
from geo import malha_curitiba

LIMIAR_S = 0.05               # componente gigante "some" quando S < 5% dos nós
PERMUTACOES_SPEARMAN = 2000
FRACAO_MAX_CURVA = 0.2        # as curvas da figura vão até 20% dos nós removidos
ESCALA_CIRCULO = 4000         # área do círculo no mapa = ESCALA_CIRCULO × ΔE da cidade
ROTULOS_MAPA = 8
ESTILOS_CURVA = {"intermed_dist_estatico": ("#1f4e79", "-"), "intermed_dist_adaptativo": ("#1f4e79", "--"),
                 "grau_total_estatico": ("#c0392b", "-"), "grau_total_adaptativo": ("#c0392b", "--"),
                 "forca_estatico": ("#27ae60", "-"), "linhas_por_parada_estatico": ("#8e44ad", "-")}


def ler_cenario(cache, ano, nome, **kw):
    """Lê um CSV do cache do 20_cenarios_falha.py."""
    return pd.read_csv(cache / f"{ano}_{nome}.csv", **kw)


def fracao_ate_sumir(curva):
    """Menor fração removida em que S < LIMIAR_S; NaN se nunca."""
    abaixo = curva[curva["S"] < LIMIAR_S]
    return float(abaixo["c"].min()) if len(abaixo) else np.nan


def area_sob_curva(curva):
    """A = 100 ∫ S(c) dc (von Ferber et al., 2012): resume a curva de remoção num número; maior = mais robusta."""
    curva = curva.sort_values("c")
    return float(100 * np.trapezoid(curva["S"], curva["c"]))


def malha_com_distancia(raw, cfg):
    """Bairros de Curitiba com a distância do centróide ao centróide do Centro, em km."""
    malha = malha_curitiba(raw, cfg)
    centro = malha.loc[malha["CD_BAIRRO"] == CD_BAIRRO_CENTRO, "geometry"].centroid.iloc[0]
    malha["dist_centro_km"] = malha.centroid.distance(centro) / 1000
    return malha[["CD_BAIRRO", "NM_BAIRRO", "dist_centro_km", "geometry"]]


def permutacao_spearman(x, y, rng, n=PERMUTACOES_SPEARMAN):
    """Spearman e p bilateral por permutação de x."""
    rho = spearmanr(x, y).statistic
    nulo = np.array([spearmanr(rng.permutation(x), y).statistic for _ in range(n)])
    return float(rho), float((1 + (np.abs(nulo) >= abs(rho)).sum()) / (1 + n))


def molloy_reed(ano, resumo, aleatorio, ataque_longo):
    """f_c teórico (Molloy-Reed) contra o medido e a área sob a curva, na falha aleatória e nos ataques."""
    # Molloy-Reed só prevê a falha aleatória; para ataque por intermediação o critério a priori falha (Berche et al., 2009).
    media_aleatorio = aleatorio.groupby("c", as_index=False)["S"].mean()
    grau = ataque_longo[ataque_longo["estrategia"] == "grau_total_estatico"]
    intermed = ataque_longo[ataque_longo["estrategia"] == "intermed_dist_estatico"]
    return {"ano": ano, "kappa0": resumo["kappa0"], "fc_teorico_molloy_reed": resumo["fc_molloy_reed"],
            "fc_medido_aleatorio": fracao_ate_sumir(media_aleatorio), "fc_ataque_grau": fracao_ate_sumir(grau),
            "fc_ataque_intermediacao": fracao_ate_sumir(intermed), "A_aleatorio": area_sob_curva(media_aleatorio),
            "A_ataque_grau": area_sob_curva(grau), "A_ataque_intermediacao": area_sob_curva(intermed),
            "c_max": float(media_aleatorio["c"].max())}


def dano_por_bairro(ano, pontos_bairros, malha):
    """Dano médio e máximo (skip), f_sem médio (cut) e a bacia de cada bairro."""
    skip = pontos_bairros[pontos_bairros["modo"] == "skip"]
    dano = (skip.groupby("bairro")["dE"].mean().rename("dE_medio").to_frame()
            .join(pontos_bairros[pontos_bairros["modo"] == "cut"].groupby("bairro")["f_sem"].mean()
                  .rename("f_sem_medio_cut"))
            .join(skip.groupby("bairro")["dE"].max().rename("dE_max")))
    # Bacia: o ponto cujo fechamento mais tira eficiência do bairro.
    dano["bacia"] = skip.loc[skip.groupby("bairro")["dE"].idxmax(), ["bairro", "ponto"]].set_index("bairro")["ponto"]
    dano = dano.reset_index().rename(columns={"bairro": "CD_BAIRRO"}).merge(
        malha.drop(columns="geometry"), on="CD_BAIRRO", how="left")
    dano.insert(0, "ano", ano)
    return dano


def bacias(ano, dano):
    """Quantas bacias distintas e quantos bairros as 3 e as 5 maiores cobrem."""
    contagem = dano["bacia"].value_counts()
    return {"ano": ano, "bacias_distintas": int(len(contagem)), "bairros_nas_3_maiores": int(contagem.head(3).sum()),
            "bairros_nas_5_maiores": int(contagem.head(5).sum()),
            "maiores": "; ".join(f"{ponto} ({n})" for ponto, n in contagem.head(5).items())}


def juntar_ano(cache, ano, malha, rng):
    """Lê o cache de um ano e devolve as tabelas e resumos desse ano."""
    resumo = json.loads((cache / f"{ano}_resumo.json").read_text(encoding="utf-8"))
    pontos = ler_cenario(cache, ano, "pontos")
    nulo_linhas = ler_cenario(cache, ano, "nulo_linhas")
    # O ponto supera os 30 nós não terminais com mais linhas fechados sozinhos?
    pontos["nulo_linhas_max"] = nulo_linhas["dE_cidade"].max()
    pontos["nulo_linhas_percentil"] = pontos["dE_cidade"].map(lambda de: float((nulo_linhas["dE_cidade"] < de).mean()))
    aleatorio = ler_cenario(cache, ano, "aleatorio")
    dano = dano_por_bairro(ano, ler_cenario(cache, ano, "pontos_bairros", dtype={"bairro": str}), malha)
    rho, p_valor = permutacao_spearman(dano["dist_centro_km"].to_numpy(), dano["dE_medio"].to_numpy(), rng)
    return {"resumo": resumo, "pontos": pontos, "nulo_linhas": nulo_linhas, "curvas": ler_cenario(cache, ano, "curvas"),
            "aleatorio": aleatorio, "categorias": ler_cenario(cache, ano, "categorias"), "dano": dano,
            "molloy_reed": molloy_reed(ano, resumo, aleatorio, ler_cenario(cache, ano, "ataque_longo")),
            "centro_periferia": {"ano": ano, "spearman_dist_centro_x_dE": rho, "p_permutacao": p_valor,
                                 "bairros": len(dano)},
            "bacias": bacias(ano, dano)}


def resumir_aleatorio(aleatorio):
    """Média e faixa de 95% de S e médias de eficiência e kappa por fração removida."""
    return (aleatorio.groupby(["ano", "c"]).agg(S_media=("S", "mean"), S_p025=("S", lambda s: s.quantile(0.025)),
                                                S_p975=("S", lambda s: s.quantile(0.975)),
                                                E_rel_media=("E_rel", "mean"), kappa_media=("kappa", "mean"))
            .reset_index())


def figura_curvas(resumo_aleatorio, curvas, anos, caminho):
    """S e eficiência contra a fração removida: ataques top-k e a faixa da remoção aleatória."""
    fig, eixos = plt.subplots(2, len(anos), figsize=(4.3 * len(anos), 7), sharey="row")
    eixos = np.atleast_2d(eixos).reshape(2, -1)
    for j, ano in enumerate(anos):
        aleatorio = resumo_aleatorio[(resumo_aleatorio["ano"] == ano) & (resumo_aleatorio["c"] <= FRACAO_MAX_CURVA)]
        for i, (col, rotulo) in enumerate([("S", "S (maior componente / N₀)"), ("E_rel", "E_glob / E_glob⁰")]):
            ax = eixos[i, j]
            if col == "S":
                ax.fill_between(aleatorio["c"], aleatorio["S_p025"], aleatorio["S_p975"], color="0.85",
                                label="aleatório (95%)")
            else:
                ax.plot(aleatorio["c"], aleatorio["E_rel_media"], color="0.5", label="aleatório (média)")
            for estrategia, (cor, traco) in ESTILOS_CURVA.items():
                curva = curvas[(curvas["ano"] == ano) & (curvas["estrategia"] == estrategia)]
                ax.plot(curva["c"], curva[col], color=cor, ls=traco, lw=1.2, label=estrategia.replace("_", " "))
            ax.set_title(f"{ano}")
            ax.set_xlabel("fração de nós removidos")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(rotulo)
    eixos[0, 0].legend(fontsize=6.5)
    salvar_figura(fig, caminho)


def figura_mapa_dano(malha, dano, pontos, posicoes, ano, caminho):
    """Bairros pelo dano médio e círculos pelo ΔE da cidade ao fechar cada ponto."""
    mapa = malha.merge(dano[dano["ano"] == ano], on=["CD_BAIRRO"], how="left", suffixes=("", "_d"))
    pts = pontos[(pontos["ano"] == ano) & (pontos["modo"] == "skip")].copy()
    pts[["x", "y"]] = posicoes.loc[pts["node_id"], ["x", "y"]].to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 9))
    mapa.plot(column="dE_medio", cmap="OrRd", legend=True, ax=ax, edgecolor="white", linewidth=0.4,
              legend_kwds={"label": "perda média de eficiência em baldeações (ΔE_b)", "shrink": 0.6})
    ax.scatter(pts["x"], pts["y"], s=ESCALA_CIRCULO * pts["dE_cidade"].clip(lower=0), facecolors="none",
               edgecolors="#1f4e79", lw=1)
    for ponto in pts.nlargest(ROTULOS_MAPA, "dE_cidade").itertuples():
        ax.annotate(ponto.ponto.replace("terminal_", "").replace("_", " "), (ponto.x, ponto.y), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_title(f"Dano médio por bairro ao fechar cada ponto de integração, {ano}\n"
                 "círculos: ΔE da cidade ao fechar o ponto")
    ax.axis("off")
    salvar_figura(fig, caminho)


def figura_centro_periferia(dano, centro_periferia, anos, caminho):
    """Dano médio do bairro contra a distância ao Centro, com o Spearman de cada ano."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    por_ano = {linha["ano"]: linha for linha in centro_periferia}
    for ano in anos:
        do_ano = dano[dano["ano"] == ano]
        teste = por_ano[ano]
        ax.scatter(do_ano["dist_centro_km"], 100 * do_ano["dE_medio"], s=12, color=CORES_ANO[ano],
                   label=f"{ano} (ρ = {teste['spearman_dist_centro_x_dE']:.2f}, p = {teste['p_permutacao']:.3f})")
    ax.set_xlabel("distância do bairro ao Centro (km)")
    ax.set_ylabel("ΔE_b médio (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    salvar_figura(fig, caminho)


def main():
    args = argumentos(__doc__, com_resultados=True)
    rng = np.random.default_rng(SEED)
    cache, res, figs = args.out / "cenarios", args.results, args.results / "figuras"
    malha = malha_com_distancia(args.raw, args.cfg)
    anos = {ano: juntar_ano(cache, ano, malha, rng) for ano in args.anos}

    def juntar(chave):
        return pd.concat([partes[chave] for partes in anos.values()], ignore_index=True)

    def lista(chave):
        return [partes[chave] for partes in anos.values()]

    pontos, curvas, dano = juntar("pontos"), juntar("curvas"), juntar("dano")
    resumo_aleatorio = resumir_aleatorio(juntar("aleatorio"))
    molloy, centro_periferia, tab_bacias = lista("molloy_reed"), lista("centro_periferia"), lista("bacias")
    salvar_csv(pontos, res / "tab_pontos_integracao.csv")
    salvar_csv(juntar("nulo_linhas"), res / "tab_nulo_linhas.csv")
    salvar_csv(curvas, res / "tab_curvas_topk.csv")
    salvar_csv(resumo_aleatorio, res / "tab_curvas_aleatorio.csv")
    salvar_csv(juntar("categorias"), res / "tab_categorias.csv")
    salvar_csv(pd.DataFrame(molloy), res / "tab_molloy_reed.csv")
    salvar_csv(dano, res / "tab_dano_bairro.csv")
    salvar_csv(pd.DataFrame(centro_periferia), res / "tab_centro_periferia.csv")
    salvar_csv(pd.DataFrame(tab_bacias), res / "tab_bacias.csv")

    ultimo = args.anos[-1]
    figura_curvas(resumo_aleatorio, curvas, args.anos, figs / "fig_curvas_remocao.png")
    figura_mapa_dano(malha, dano, pontos, ler_csv(args.out, "nodes.csv").set_index("node_id"), ultimo,
                     figs / f"fig_mapa_dano_{ultimo}.png")
    figura_centro_periferia(dano, centro_periferia, args.anos, figs / "fig_centro_periferia.png")
    salvar_json({"por_ano": {ano: partes["resumo"] for ano, partes in anos.items()}, "molloy_reed": molloy,
                 "centro_periferia": centro_periferia, "bacias": tab_bacias, "limiar_S": LIMIAR_S},
                res / "metricas_falhas.json")
    print(pd.DataFrame(molloy).round(3).to_string(index=False))
    print(pd.DataFrame(centro_periferia).round(3).to_string(index=False))
    print(pd.DataFrame(tab_bacias).to_string(index=False))


if __name__ == "__main__":
    main()
