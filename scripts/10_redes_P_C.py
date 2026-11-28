#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas==3.1.0", "numpy==2.5.4", "scipy==1.18.1", "networkx==3.5"]
# ///
"""Grava as redes L e C de cada ano em GraphML (para Gephi) e mostra o tamanho de L, P e C."""

from __future__ import annotations

import networkx as nx

from comum import argumentos
from redes import carregar_redes


def sem_atributos_nulos(rede):
    """Cópia sem atributos None nos nós (o GraphML não aceita None)."""
    limpa = rede.copy()
    for _, attrs in limpa.nodes(data=True):
        for chave in [k for k, v in attrs.items() if v is None]:
            del attrs[chave]
    return limpa


def main():
    args = argumentos(__doc__)
    pasta = args.out / "grafos"
    pasta.mkdir(parents=True, exist_ok=True)
    for ano in args.anos:
        redes = carregar_redes(args.out, ano)
        fora_do_l = set(redes.paradas) - set(redes.rede_l)
        print(f"{ano}: L {redes.rede_l.number_of_nodes():,} nós {redes.rede_l.number_of_edges():,} arestas | "
              f"P {len(redes.paradas):,} nós {redes.rede_p.number_of_edges():,} arestas | "
              f"C {len(redes.linhas)} linhas {redes.rede_c.number_of_edges():,} arestas | "
              f"paradas do P fora do L: {len(fora_do_l)}")
        for nome, rede in [("L", redes.rede_l), ("Lu", redes.rede_l_nd), ("C", redes.rede_c)]:
            nx.write_graphml(sem_atributos_nulos(rede), pasta / f"{nome}_{ano}.graphml")
    print(f"GraphML em {pasta}")


if __name__ == "__main__":
    main()
