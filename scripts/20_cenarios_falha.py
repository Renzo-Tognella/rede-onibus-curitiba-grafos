#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5"]
# ///
"""Cenários de falha: fechar pontos de integração, ataques top-k, remoção aleatória e categorias de linha."""

from __future__ import annotations

import time

import networkx as nx
import numpy as np
import pandas as pd

from cenarios import CAMINHADA_M, FONTES_EFICIENCIA, RedeCenarios, por_bairro
from comum import SEED, SEMENTE_MAX, argumentos, ler_csv, salvar_csv, salvar_json

PRACAS = {"N00004": "praca_rui_barbosa", "N00000": "praca_tiradentes", "N00003": "praca_carlos_gomes"}
PASSO_FRACAO = 0.005
FRACOES = np.round(np.arange(0, 0.2001, PASSO_FRACAO), 4)                    # curvas detalhadas
FRACOES_LONGAS = np.round(np.r_[FRACOES, np.arange(0.22, 0.9001, 0.02)], 4)  # limiar f_c
FRACAO_COM_EFICIENCIA = 0.2       # acima disso a remoção aleatória mede só S e kappa
RANKINGS = ["intermed_dist", "grau_total", "forca", "linhas_por_parada"]
RANKINGS_ADAPTATIVOS = ("intermed_dist", "grau_total")
FONTES_INTERMED_ADAPTATIVA = 300  # fontes da intermediação aproximada no ataque adaptativo
HUBS_EXTRAS = 10                  # nós não terminais com mais linhas que entram como pontos
TOP_NULO_LINHAS = 30              # nós não terminais com mais linhas usados no nulo de linhas
ORDEM_BLOCOS = ["pontos", "curvas", "aleatorio", "categorias"]


# ---------------------------------------------------------------- pontos de integração

def pontos_de_integracao(rede: RedeCenarios, cent: pd.DataFrame):
    """Terminais do ano, praças centrais e os 10 nós não terminais com mais linhas."""
    pontos = {i: f"terminal_{rede.terminal[i]}" for i in range(rede.n0) if rede.tipo[i] == "terminal"}
    for node_id, nome in PRACAS.items():
        if node_id in rede.idx:
            pontos.setdefault(rede.idx[node_id], nome)
    outros = cent[~cent["node_id"].isin([rede.nos[i] for i in pontos])].nlargest(HUBS_EXTRAS, "linhas_por_parada")
    for node_id in outros["node_id"]:
        pontos.setdefault(rede.idx[node_id], f"hub_{node_id}")
    return pontos


def resumo_nulo(amostra, observado, prefixo):
    """Média, p97,5 e p empírico (fração do nulo >= observado) de uma amostra nula."""
    amostra = np.array(amostra)
    return {f"{prefixo}media": float(amostra.mean()), f"{prefixo}p975": float(np.quantile(amostra, 0.975)),
            f"{prefixo}p_maior": float((1 + (amostra >= observado).sum()) / (1 + len(amostra)))}


def nulo_paradas(rede, base, i, candidatos, rng, sorteios):
    """ΔE da cidade ao fechar nós comuns sorteados até somar as mesmas paradas (NUMs) do ponto i."""
    amostra = []
    for _ in range(sorteios):
        perm = rng.permutation(candidatos)
        removidos = set(perm[: int(np.searchsorted(np.cumsum(rede.n_num[perm]), rede.n_num[i])) + 1].tolist())
        amostra.append(por_bairro(rede, base, rede.impacto_de("skip", removidos))[1])
    return amostra


def cenario_ponto(rede, base, i, nome, modo, linhas_no):
    """Fecha o ponto i num modo; devolve a linha da cidade e a tabela por bairro."""
    cenario = rede.impacto_de(modo, {i})
    bairros, de_cidade = por_bairro(rede, base, cenario)
    linha = {"ano": rede.ano, "ponto": nome, "node_id": rede.nos[i], "modo": modo,
             "n_num": int(rede.n_num[i]), "linhas": int(linhas_no[i]), "dE_cidade": de_cidade,
             "h_medio": cenario[2], "S": rede.l_space({i}, com_eficiencia=False)["S"],
             "f_sem_max_bairro": float(bairros["f_sem"].max()),
             "bairro_mais_afetado": bairros["dE"].idxmax(), "dE_bairro_max": float(bairros["dE"].max())}
    return linha, bairros.assign(ano=rede.ano, ponto=nome, modo=modo).reset_index()


def bloco_pontos(rede: RedeCenarios, base, cent, rng, sorteios_nulo):
    """Fecha cada ponto (skip e cut) com o nulo de paradas e calcula o nulo de linhas (30 nós comuns com mais linhas)."""
    pontos = pontos_de_integracao(rede, cent)
    candidatos = np.array([i for i in range(rede.n0) if i not in pontos and rede.tipo[i] != "terminal"])
    linhas_no = cent.set_index("node_id").loc[rede.nos, "linhas_por_parada"].to_numpy()
    cidade, bairros = [], []
    for i, nome in pontos.items():
        for modo in ("skip", "cut"):
            linha, tab_bairros = cenario_ponto(rede, base[modo], i, nome, modo, linhas_no)
            if modo == "skip" and sorteios_nulo:
                amostra = nulo_paradas(rede, base[modo], i, candidatos, rng, sorteios_nulo)
                linha.update(resumo_nulo(amostra, linha["dE_cidade"], "nuloA_"))
                media = float(np.mean(amostra))
                linha["razao_nuloA"] = linha["dE_cidade"] / media if media > 0 else np.nan
            cidade.append(linha)
            bairros.append(tab_bairros)
    mais_linhas = [i for i in np.argsort(-linhas_no) if i not in pontos][:TOP_NULO_LINHAS]
    nulo_linhas = [{"ano": rede.ano, "node_id": rede.nos[i], "linhas": int(linhas_no[i]),
               "dE_cidade": por_bairro(rede, base["skip"], rede.impacto_de("skip", {i}))[1]} for i in mais_linhas]
    return pd.DataFrame(cidade), pd.concat(bairros, ignore_index=True), pd.DataFrame(nulo_linhas)


# ---------------------------------------------------------------- curvas de remoção

def remocao_adaptativa(rede, ranking, removidos, alvo, rng):
    """Remove de 0,5% em 0,5% dos nós, recalculando o ranking na rede restante (como no Girvan–Newman)."""
    while len(removidos) < alvo:
        ja_removidos = set(removidos)
        restantes = [n for n in rede.nos if rede.idx[n] not in ja_removidos]
        sub = rede.rede_l.subgraph(restantes)
        if ranking == "intermed_dist":
            scores = nx.betweenness_centrality(sub, k=min(FONTES_INTERMED_ADAPTATIVA, len(restantes)),
                                               weight="dist_m", normalized=True, seed=int(rng.integers(SEMENTE_MAX)))
        else:
            scores = dict(sub.degree())
        lote = min(alvo - len(removidos), max(1, int(round(PASSO_FRACAO * rede.n0))))
        removidos = removidos + [rede.idx[n] for n, _ in sorted(scores.items(), key=lambda par: -par[1])[:lote]]
    return removidos


def bloco_curvas(rede: RedeCenarios, base_skip, cent, rng):
    """Ataques top-k estáticos e adaptativos: S, kappa, eficiência relativa e ΔE em baldeações."""
    linhas = []
    eficiencia0 = rede.l_space(set())["E_glob"]
    valores = cent.set_index("node_id").loc[rede.nos]
    for ranking in RANKINGS:
        estrategias = ["estatico"] + (["adaptativo"] if ranking in RANKINGS_ADAPTATIVOS else [])
        for estrategia in estrategias:
            removidos = []
            ordem = list(np.argsort(-valores[ranking].to_numpy(), kind="stable"))
            for c in FRACOES:
                alvo = int(round(c * rede.n0))
                removidos = (ordem[:alvo] if estrategia == "estatico"
                             else remocao_adaptativa(rede, ranking, removidos, alvo, rng))
                l_space = rede.l_space(set(removidos), np.random.default_rng(SEED))
                de_cidade = por_bairro(rede, base_skip, rede.impacto_de("skip", set(removidos)))[1]
                linhas.append({"ano": rede.ano, "estrategia": f"{ranking}_{estrategia}", "c": c, "S": l_space["S"],
                               "kappa": l_space["kappa"], "E_rel": l_space["E_glob"] / eficiencia0,
                               "dE_cidade_skip": de_cidade})
    return pd.DataFrame(linhas)


def bloco_aleatorio(rede: RedeCenarios, eficiencia0, rng, sorteios):
    """Remoção aleatória em ordem fixa por sorteio, até 90% dos nós (limiar f_c)."""
    linhas = []
    for s in range(sorteios):
        ordem = rng.permutation(rede.n0)
        rng_eficiencia = np.random.default_rng(int(rng.integers(SEMENTE_MAX)))
        for c in FRACOES_LONGAS:
            removidos = set(ordem[: int(round(c * rede.n0))].tolist())
            l_space = rede.l_space(removidos, rng_eficiencia, com_eficiencia=c <= FRACAO_COM_EFICIENCIA)
            linhas.append({"ano": rede.ano, "sorteio": s, "c": c, "S": l_space["S"], "kappa": l_space["kappa"],
                           "E_rel": l_space.get("E_glob", np.nan) / eficiencia0})
    return pd.DataFrame(linhas)


def bloco_ataque_longo(rede: RedeCenarios, cent):
    """Ataque estático por grau e por intermediação até 90% (para o limiar f_c)."""
    valores = cent.set_index("node_id").loc[rede.nos]
    linhas = []
    for ranking in ("grau_total", "intermed_dist"):
        ordem = np.argsort(-valores[ranking].to_numpy(), kind="stable")
        for c in FRACOES_LONGAS:
            l_space = rede.l_space(set(ordem[: int(round(c * rede.n0))].tolist()), com_eficiencia=False)
            linhas.append({"ano": rede.ano, "estrategia": f"{ranking}_estatico", "c": c, "S": l_space["S"],
                           "kappa": l_space["kappa"]})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- categorias de linha

def bloco_categorias(rede: RedeCenarios, base_skip, rng, sorteios_nulo):
    """Retira todas as linhas de cada categoria; nulo = o mesmo nº de linhas sorteadas fora dela."""
    linhas = []
    cods = np.array(sorted(rede.itinerarios))
    categoria_de = pd.Series({cod: rede.categoria.get(cod) for cod in cods})
    for categoria in sorted(categoria_de.dropna().unique()):
        fora = frozenset(categoria_de[categoria_de == categoria].index)
        unidades = rede.unidades("skip", set(), fora)
        bairros, de_cidade = por_bairro(rede, base_skip, rede.impacto(rede.baldeacoes(unidades)))
        servidos = np.zeros(rede.n0, dtype=bool)
        for nos in unidades:
            servidos[nos] = True
        l_space = rede.l_space(set(np.flatnonzero(~servidos).tolist()), com_eficiencia=False)
        outras = cods[~np.isin(cods, list(fora))]
        amostra = [por_bairro(rede, base_skip, rede.impacto_de(
            "skip", linhas_fora=frozenset(rng.choice(outras, size=min(len(fora), len(outras)), replace=False))))[1]
                   for _ in range(sorteios_nulo)]
        nulo = (resumo_nulo(amostra, de_cidade, "nulo_") if sorteios_nulo
                else {"nulo_media": np.nan, "nulo_p975": np.nan, "nulo_p_maior": np.nan})
        linhas.append({"ano": rede.ano, "categoria": categoria, "linhas": len(fora), "dE_cidade": de_cidade,
                       "nos_sem_servico": int((~servidos).sum()), "S": l_space["S"],
                       "f_sem_max_bairro": float(bairros["f_sem"].max()),
                       "nulo_media": nulo["nulo_media"], "nulo_p975": nulo["nulo_p975"],
                       "p_maior": nulo["nulo_p_maior"]})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- execução

def rodar_pontos(rede, base, cent, rng, args, cache):
    cidade, bairros, nulo_linhas = bloco_pontos(rede, base, cent, rng, args.nulos)
    salvar_csv(bairros, cache / f"{rede.ano}_pontos_bairros.csv")
    salvar_csv(nulo_linhas, cache / f"{rede.ano}_nulo_linhas.csv")
    salvar_csv(cidade, cache / f"{rede.ano}_pontos.csv")


def rodar_curvas(rede, base, cent, rng, args, cache):
    curvas = bloco_curvas(rede, base["skip"], cent, rng)
    salvar_csv(bloco_ataque_longo(rede, cent), cache / f"{rede.ano}_ataque_longo.csv")
    salvar_csv(curvas, cache / f"{rede.ano}_curvas.csv")


def rodar_aleatorio(rede, base, cent, rng, args, cache):
    eficiencia0 = rede.l_space(set())["E_glob"]
    salvar_csv(bloco_aleatorio(rede, eficiencia0, rng, args.sorteios), cache / f"{rede.ano}_aleatorio.csv")


def rodar_categorias(rede, base, cent, rng, args, cache):
    salvar_csv(bloco_categorias(rede, base["skip"], rng, args.nulos), cache / f"{rede.ano}_categorias.csv")


BLOCOS = {"pontos": rodar_pontos, "curvas": rodar_curvas, "aleatorio": rodar_aleatorio,
          "categorias": rodar_categorias}


def resumo_base(rede, base):
    """N₀, baldeações médias, kappa₀ e o limiar teórico de Molloy-Reed da rede intacta."""
    kappa0 = float((rede.k0 ** 2).mean() / rede.k0.mean())
    return {"N0": rede.n0, "h_medio_intacta": base["skip"][2], "kappa0": kappa0,
            "fc_molloy_reed": 1 - 1 / (kappa0 - 1), "E_glob0_amostra": rede.l_space(set())["E_glob"],
            "terminais": int((rede.tipo == "terminal").sum())}


def main():
    args = argumentos(__doc__, nulos={"type": int, "default": 50}, sorteios={"type": int, "default": 50},
                      blocos={"nargs": "+", "default": ORDEM_BLOCOS}, refazer={"action": "store_true"})
    rng = np.random.default_rng(SEED)
    cache = args.out / "cenarios"
    cache.mkdir(parents=True, exist_ok=True)
    for ano in args.anos:
        inicio = time.time()
        rede = RedeCenarios(args.out, ano)
        cent = ler_csv(args.out, f"centralidades_{ano}.csv")
        base = {modo: rede.impacto_de(modo) for modo in ("skip", "cut")}
        resumo = resumo_base(rede, base)
        print(f"{ano}: base pronta em {time.time() - inicio:.0f} s; h médio={resumo['h_medio_intacta']:.3f}; "
              f"kappa0={resumo['kappa0']:.2f}; f_c teórico={resumo['fc_molloy_reed']:.2f}")
        for nome in ORDEM_BLOCOS:  # ordem fixa: os blocos dividem o mesmo gerador aleatório
            arquivo = cache / f"{ano}_{nome}.csv"
            if nome not in args.blocos or (arquivo.exists() and not args.refazer):
                continue
            inicio = time.time()
            BLOCOS[nome](rede, base, cent, rng, args, cache)
            print(f"  {nome} em {time.time() - inicio:.0f} s")
        # Um resumo por ano: dois processos (um ano cada) não disputam o mesmo arquivo.
        salvar_json({**resumo, "parametros": {"seed": SEED, "nulos": args.nulos, "sorteios": args.sorteios,
                                              "caminhada_m": CAMINHADA_M, "fontes_eficiencia": FONTES_EFICIENCIA,
                                              "networkx": nx.__version__}},
                    cache / f"{ano}_resumo.json")
        del rede, base


if __name__ == "__main__":
    main()
