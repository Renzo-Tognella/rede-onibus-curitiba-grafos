#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5", "scikit-learn==1.7.2",
#                 "torch", "torch_geometric", "matplotlib==3.11.2"]
# ///
"""GNN das aulas 7 a 9: previsão de ligações (GAE, Feedforward, heurísticas) no L-space, entre anos e no C-space."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch_geometric
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.nn import GAE, GCNConv
from torch_geometric.transforms import RandomLinkSplit

from comum import SEED, argumentos, ler_csv, salvar_csv, salvar_figura, salvar_json
from redes import categorias_do_ano, nao_dirigida, paradas_e_linhas, rede_C, rede_L

TIPOS = ["terminal", "estacao_tubo", "plataforma", "outro"]
EPOCAS_GAE, EPOCAS_FF = 300, 100
TAXA_APRENDIZADO = 0.01          # Adam, como no notebook
FRACAO_VALIDACAO, FRACAO_TESTE = 0.05, 0.10
QUANTIL_NEGATIVOS = 0.95         # negativos "próximos": pares a até o p95 do comprimento das arestas
# Reprodutível: 1 thread e algoritmos determinísticos (somas em ordem fixa no CPU).
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def semear(semente):
    """Semeia o torch e o `random` do Python (o PyG sorteia negativos com random.sample)."""
    torch.manual_seed(semente)
    random.seed(semente)


# ---------------------------------------------------------------- dados

class RedeComFeatures:
    """L-space não dirigido de um ano com features dos nós (posição e tipo, nada da estrutura)."""

    def __init__(self, out: Path, ano: int, nos=None, media_xy=None, desvio_xy=None, tipo_extra=None):
        self.ano = ano
        self.rede_nd = nx.Graph(nao_dirigida(rede_L(out, ano)))
        posicoes = ler_csv(out, "nodes.csv").set_index("node_id")
        self.nos = sorted(self.rede_nd) if nos is None else list(nos)
        self.idx = {n: i for i, n in enumerate(self.nos)}
        self.xy = posicoes.loc[self.nos, ["x", "y"]].to_numpy()
        self.media_xy = self.xy.mean(axis=0) if media_xy is None else media_xy
        self.desvio_xy = self.xy.std(axis=0) if desvio_xy is None else desvio_xy
        tipo_extra = tipo_extra or {}
        tipos = [self.rede_nd.nodes[n].get("tipo", "outro") if n in self.rede_nd else tipo_extra.get(n, "outro")
                 for n in self.nos]
        onehot = np.array([[tipo == k for k in TIPOS] for tipo in tipos], dtype=float)
        self.x = torch.tensor(np.c_[(self.xy - self.media_xy) / self.desvio_xy, onehot], dtype=torch.float)
        self.arestas = np.array([(self.idx[u], self.idx[v]) for u, v in self.rede_nd.edges()
                                 if u in self.idx and v in self.idx])

    def data(self):
        """Grafo do PyTorch Geometric com as arestas nos dois sentidos."""
        return Data(x=self.x, edge_index=indice_arestas(self.arestas), num_nodes=len(self.nos))


def indice_arestas(arestas):
    """edge_index do PyG (2 × 2M) a partir de pares não dirigidos."""
    return torch.tensor(np.r_[arestas, arestas[:, ::-1]].T.copy(), dtype=torch.long)


def limite_negativos(xy, pares):
    """Distância máxima dos negativos próximos: p95 do comprimento dos pares dados."""
    return float(np.quantile(np.hypot(*(xy[pares[:, 0]] - xy[pares[:, 1]]).T), QUANTIL_NEGATIVOS))


def negativos_proximos(xy, existentes, n, limite_m, rng):
    """Pares sem aresta a até `limite_m` metros (a geometria não basta para separar)."""
    pares = cKDTree(xy).query_pairs(limite_m, output_type="ndarray")
    sem_aresta = np.array([(a, b) not in existentes and (b, a) not in existentes for a, b in pares])
    pares = pares[sem_aresta]
    return pares[rng.choice(len(pares), size=min(n, len(pares)), replace=False)]


def negativos_aleatorios(n_nos, existentes, n, rng):
    """`n` pares de nós sorteados entre os que não têm aresta."""
    saida = set()
    while len(saida) < n:
        a, b = rng.integers(n_nos, size=2)
        if a != b and (a, b) not in existentes and (b, a) not in existentes:
            saida.add((min(a, b), max(a, b)))
    return np.array(sorted(saida))


# ---------------------------------------------------------------- modelos

class Encoder(torch.nn.Module):
    """Encoder GCN de duas camadas (aula 9: GAE = encoder GCN + decoder produto interno)."""

    def __init__(self, entrada, oculta=64, saida=32):
        super().__init__()
        self.conv1, self.conv2 = GCNConv(entrada, oculta), GCNConv(oculta, saida)

    def forward(self, x, edge_index):
        return self.conv2(self.conv1(x, edge_index).relu(), edge_index)


def treinar_gae(data, semente, epocas=EPOCAS_GAE):
    """Treina o GAE reconstruindo as arestas e devolve os embeddings dos nós."""
    semear(semente)
    modelo = GAE(Encoder(data.num_features))
    otimizador = torch.optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO)
    for _ in range(epocas):
        modelo.train()
        otimizador.zero_grad()
        z = modelo.encode(data.x, data.edge_index)
        perda = modelo.recon_loss(z, data.edge_index)  # amostra negativos internamente
        perda.backward()
        otimizador.step()
    modelo.eval()
    with torch.no_grad():
        return modelo.encode(data.x, data.edge_index)


def score_gae(z, pares):
    """Decoder do GAE: sigmoide do produto interno dos embeddings."""
    with torch.no_grad():
        return torch.sigmoid((z[pares[:, 0]] * z[pares[:, 1]]).sum(dim=1)).numpy()


class Feedforward(torch.nn.Module):
    """Mesma rede do notebook link-prediction-rede-neural: 4 camadas, ReLU e sigmoide."""

    def __init__(self, entrada, oculta=64):
        super().__init__()
        self.rede = torch.nn.Sequential(
            torch.nn.Linear(entrada, oculta), torch.nn.ReLU(), torch.nn.Linear(oculta, oculta), torch.nn.ReLU(),
            torch.nn.Linear(oculta, oculta), torch.nn.ReLU(), torch.nn.Linear(oculta, 1), torch.nn.Sigmoid())

    def forward(self, x):
        return self.rede(x)


def treinar_ff(x_nos, pares_treino, rotulos, semente):
    """Como no notebook: feature da aresta = soma das features dos dois nós (one-hot), BCE, Adam 0,01."""
    semear(semente)
    modelo = Feedforward(x_nos.shape[1])
    otimizador = torch.optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO)
    entradas = x_nos[pares_treino[:, 0]] + x_nos[pares_treino[:, 1]]
    alvo = torch.tensor(rotulos, dtype=torch.float).reshape(-1, 1)
    perda_fn = torch.nn.BCELoss()
    for _ in range(EPOCAS_FF):
        otimizador.zero_grad()
        perda = perda_fn(modelo(entradas), alvo)
        perda.backward()
        otimizador.step()
    modelo.eval()

    def prever(pares):
        return modelo(x_nos[pares[:, 0]] + x_nos[pares[:, 1]]).detach().numpy().ravel()

    return prever


def heuristicas(grafo_treino: nx.Graph, nos, pares, xy):
    """Heurísticas do notebook link-prediction-v3, calculadas no grafo de treino, e a distância."""
    ebunch = [(nos[a], nos[b]) for a, b in pares]
    saida = {}
    for nome, funcao in [("jaccard", nx.jaccard_coefficient), ("adamic_adar", nx.adamic_adar_index),
                         ("resource_allocation", nx.resource_allocation_index),
                         ("preferential_attachment", nx.preferential_attachment)]:
        saida[nome] = np.array([score for *_, score in funcao(grafo_treino, ebunch)], dtype=float)
    saida["vizinhos_comuns"] = np.array([len(list(nx.common_neighbors(grafo_treino, u, v))) for u, v in ebunch],
                                        dtype=float)
    saida["distancia_invertida"] = -np.hypot(*(xy[pares[:, 0]] - xy[pares[:, 1]]).T)
    return saida


def metricas(rotulos, scores):
    """AUC e precisão média."""
    return {"AUC": roc_auc_score(rotulos, scores), "AP": average_precision_score(rotulos, scores)}


def grafo_de_treino(nos, edge_index):
    """Grafo do networkx com as arestas de treino, para as heurísticas."""
    grafo = nx.Graph()
    grafo.add_nodes_from(nos)
    grafo.add_edges_from((nos[a], nos[b]) for a, b in edge_index.numpy().T)
    return grafo


def dividir_e_treinar(data, nos, semente):
    """Divide as arestas como no notebook e treina GAE e Feedforward no treino."""
    semear(semente)
    treino, _, teste = RandomLinkSplit(num_val=FRACAO_VALIDACAO, num_test=FRACAO_TESTE, is_undirected=True,
                                       add_negative_train_samples=True)(data)
    z = treinar_gae(Data(x=treino.x, edge_index=treino.edge_index, num_nodes=len(nos)), semente)
    prever_ff = treinar_ff(torch.eye(len(nos)), treino.edge_label_index.numpy().T, treino.edge_label.numpy(), semente)
    return teste, z, prever_ff, grafo_de_treino(nos, treino.edge_index)


# ---------------------------------------------------------------- experimentos

def previsao_estatica(rede: RedeComFeatures, sementes, rng):
    """RandomLinkSplit como no notebook; teste com negativos aleatórios e com negativos próximos."""
    linhas = []
    limite = limite_negativos(rede.xy, rede.arestas)
    existentes = set(map(tuple, rede.arestas))
    for s in range(sementes):
        teste, z, prever_ff, grafo_treino = dividir_e_treinar(rede.data(), rede.nos, SEED + s)
        rotulos = teste.edge_label.numpy()
        positivos = teste.edge_label_index.numpy().T[rotulos == 1]
        negativos = {"aleatorios": teste.edge_label_index.numpy().T[rotulos == 0],
                     "proximos": negativos_proximos(rede.xy, existentes, len(positivos), limite, rng)}
        for nome_neg, neg in negativos.items():
            pares = np.r_[positivos, neg]
            alvo = np.r_[np.ones(len(positivos)), np.zeros(len(neg))]
            scores = {"GAE_GCN": score_gae(z, torch.tensor(pares)),
                      "feedforward_onehot": prever_ff(torch.tensor(pares)),
                      **heuristicas(grafo_treino, rede.nos, pares, rede.xy)}
            for modelo, score in scores.items():
                resultado = metricas(alvo, score)
                if modelo in ("GAE_GCN", "feedforward_onehot"):
                    resultado["F1_0.5"] = f1_score(alvo, score > 0.5)
                linhas.append({"ano": rede.ano, "semente": s, "negativos": nome_neg, "modelo": modelo, **resultado})
    return pd.DataFrame(linhas)


def previsao_temporal(out, ano_de, ano_para, sementes, rng):
    """Treina no ano de origem e prevê as arestas novas do seguinte; paradas novas entram só pelas features."""
    rede_de, rede_para = RedeComFeatures(out, ano_de), RedeComFeatures(out, ano_para)
    nos = sorted(set(rede_de.nos) | set(rede_para.nos))
    # Paradas novas entram isoladas, com posição e tipo (o tipo é do próprio ponto, não da estrutura).
    ampliada = RedeComFeatures(out, ano_de, nos=nos, media_xy=rede_de.media_xy, desvio_xy=rede_de.desvio_xy,
                               tipo_extra=dict(rede_para.rede_nd.nodes(data="tipo")))
    idx = ampliada.idx
    arestas_de = {tuple(sorted((idx[u], idx[v]))) for u, v in rede_de.rede_nd.edges()}
    arestas_para = {tuple(sorted((idx[u], idx[v]))) for u, v in rede_para.rede_nd.edges()}
    novos = set(rede_para.nos) - set(rede_de.nos)
    positivos = np.array(sorted(arestas_para - arestas_de))
    tem_novo = np.array([nos[p] in novos or nos[q] in novos for p, q in positivos])
    limite = limite_negativos(ampliada.xy, positivos)
    existentes = arestas_de | arestas_para
    grafo_de = nx.Graph()
    grafo_de.add_nodes_from(nos)
    grafo_de.add_edges_from(rede_de.rede_nd.edges())
    linhas = []
    for s in range(sementes):
        z = treinar_gae(ampliada.data(), SEED + s)
        negativos = {"aleatorios": negativos_aleatorios(len(nos), existentes, len(positivos), rng),
                     "proximos": negativos_proximos(ampliada.xy, existentes, len(positivos), limite, rng)}
        for nome_neg, neg in negativos.items():
            for grupo, mascara in [("entre_paradas_antigas", ~tem_novo), ("com_parada_nova", tem_novo)]:
                pos_grupo = positivos[mascara]
                if len(pos_grupo) == 0:
                    continue
                pares = np.r_[pos_grupo, neg[: len(pos_grupo)]]
                alvo = np.r_[np.ones(len(pos_grupo)), np.zeros(len(pares) - len(pos_grupo))]
                scores = {"GAE_GCN": score_gae(z, torch.tensor(pares)),
                          **heuristicas(grafo_de, nos, pares, ampliada.xy)}
                for modelo, score in scores.items():
                    linhas.append({"de": ano_de, "para": ano_para, "semente": s, "negativos": nome_neg, "grupo": grupo,
                                   "positivos": len(pos_grupo), "modelo": modelo, **metricas(alvo, score)})
    return pd.DataFrame(linhas)


def features_rede_c(out, ano, paradas_da_linha, nos):
    """Features das linhas: centróide padronizado, categoria (one-hot) e log do nº de paradas."""
    categoria = categorias_do_ano(out, ano)
    categorias = sorted(set(categoria.dropna()))
    posicoes = ler_csv(out, "nodes.csv").set_index("node_id")[["x", "y"]]
    centroides = np.array([posicoes.loc[paradas_da_linha[linha]].to_numpy().mean(axis=0) for linha in nos])
    onehot = np.array([[categoria.get(linha) == k for k in categorias] for linha in nos], dtype=float)
    tamanho = np.log1p([[len(paradas_da_linha[linha])] for linha in nos])
    x = torch.tensor(np.c_[(centroides - centroides.mean(0)) / centroides.std(0), onehot, tamanho], dtype=torch.float)
    return x, centroides


def previsao_rede_c(out, ano, sementes):
    """Mesma previsão na rede de linhas (C-space), onde há fechamento triádico (clustering ~0,7)."""
    paradas_da_linha, linhas_da_parada = paradas_e_linhas(out, ano)
    rede_c = rede_C(linhas_da_parada)
    nos = sorted(rede_c)
    idx = {n: i for i, n in enumerate(nos)}
    x, centroides = features_rede_c(out, ano, paradas_da_linha, nos)
    arestas = np.array([(idx[u], idx[v]) for u, v in rede_c.edges()])
    data = Data(x=x, edge_index=torch.tensor(np.r_[arestas, arestas[:, ::-1]].T.copy()), num_nodes=len(nos))
    linhas = []
    for s in range(sementes):
        teste, z, prever_ff, grafo_treino = dividir_e_treinar(data, nos, SEED + s)
        pares, alvo = teste.edge_label_index.numpy().T, teste.edge_label.numpy()
        scores = {"GAE_GCN": score_gae(z, torch.tensor(pares)), "feedforward_onehot": prever_ff(torch.tensor(pares)),
                  **heuristicas(grafo_treino, nos, pares, centroides)}
        for modelo, score in scores.items():
            linhas.append({"ano": ano, "semente": s, "rede": "C", "modelo": modelo, **metricas(alvo, score)})
    return pd.DataFrame(linhas)


def figura(tab_estatica, tab_temporal, tab_c, caminho):
    """AUC por modelo: L-space estático, ligações novas entre anos e C-space."""
    fig, eixos = plt.subplots(1, 3, figsize=(17, 4.2))
    estatica = tab_estatica.groupby(["negativos", "modelo"])["AUC"].mean().unstack(0)
    estatica.loc[estatica["proximos"].sort_values().index].plot.barh(ax=eixos[0], color=["#7f8c8d", "#c0392b"])
    eixos[0].set_title("Previsão de ligações no L-space (média dos anos e sementes)")
    proximos = tab_temporal[tab_temporal["negativos"] == "proximos"]
    temporal = proximos.groupby(["grupo", "modelo"])["AUC"].mean().unstack(0)
    temporal.loc[temporal.max(axis=1).sort_values().index].plot.barh(ax=eixos[1], color=["#1f4e79", "#27ae60"])
    eixos[1].set_title("Ligações novas no ano seguinte (negativos próximos)")
    tab_c.groupby("modelo")["AUC"].mean().sort_values().plot.barh(ax=eixos[2], color="#8e44ad", label="C-space")
    eixos[2].set_title("Previsão de ligações na rede de linhas (C-space)")
    for ax in eixos:
        ax.set_xlabel("AUC")
        ax.axvline(0.5, color="0.4", lw=0.8, ls="--")
        ax.grid(alpha=0.3, axis="x")
        ax.legend(fontsize=7)
    salvar_figura(fig, caminho)


def resumir(tab, chaves, extras):
    """Média e desvio da AUC (e extras) por grupo de chaves."""
    return tab.groupby(chaves).agg(**extras).reset_index()


def main():
    args = argumentos(__doc__, com_resultados=True, sementes={"type": int, "default": 5})
    rng = np.random.default_rng(SEED)
    res, figs = args.results, args.results / "figuras"
    estatica, temporal, rede_c = [], [], []
    for ano in args.anos:
        estatica.append(previsao_estatica(RedeComFeatures(args.out, ano), args.sementes, rng))
        rede_c.append(previsao_rede_c(args.out, ano, args.sementes))
        print(f"{ano}: previsão estática e no C-space ok")
    for ano_de, ano_para in zip(args.anos, args.anos[1:]):
        temporal.append(previsao_temporal(args.out, ano_de, ano_para, args.sementes, rng))
        print(f"{ano_de} -> {ano_para}: previsão temporal ok")
    estatica, rede_c = pd.concat(estatica, ignore_index=True), pd.concat(rede_c, ignore_index=True)
    temporal = pd.concat(temporal, ignore_index=True) if temporal else pd.DataFrame()

    resumo_estatica = resumir(estatica, ["ano", "negativos", "modelo"],
                              {"AUC": ("AUC", "mean"), "AUC_dp": ("AUC", "std"), "AP": ("AP", "mean"),
                               "F1": ("F1_0.5", "mean")})
    salvar_csv(resumo_estatica, res / "tab_previsao_ligacoes.csv")
    if len(temporal):
        salvar_csv(resumir(temporal, ["de", "para", "negativos", "grupo", "modelo"],
                           {"positivos": ("positivos", "first"), "AUC": ("AUC", "mean"), "AUC_dp": ("AUC", "std"),
                            "AP": ("AP", "mean")}), res / "tab_previsao_temporal.csv")
        figura(estatica, temporal, rede_c, figs / "fig_previsao_ligacoes.png")
    salvar_csv(resumir(rede_c, ["ano", "modelo"], {"AUC": ("AUC", "mean"), "AUC_dp": ("AUC", "std"),
                                                    "AP": ("AP", "mean")}), res / "tab_previsao_ligacoes_C.csv")
    features = "x, y padronizados + tipo do nó (one-hot); FF usa one-hot do nó, como no notebook"
    salvar_json({"parametros": {"seed": SEED, "sementes": args.sementes, "epocas_gae": EPOCAS_GAE,
                                "epocas_ff": EPOCAS_FF, "features": features,
                                "torch": torch.__version__, "torch_geometric": torch_geometric.__version__}},
                res / "metricas_gnn.json")
    print(resumo_estatica[resumo_estatica["ano"] == args.anos[-1]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
