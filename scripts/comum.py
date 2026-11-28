"""Funções compartilhadas pelos scripts: config, argumentos, leitura e gravação de CSV, JSON e figuras."""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

SEED = 42
SEMENTE_MAX = 2**31  # teto das sementes sorteadas para funções que pedem um inteiro
PASTA = Path(__file__).resolve().parent
RESULTADOS = PASTA.parent / "results"
CD_BAIRRO_CENTRO = "4106902001"
CORES_ANO = {2018: "#7f8c8d", 2022: "#c0392b", 2026: "#1f4e79"}

# Identificadores lidos sempre como texto: COD "010" perderia o zero, e IDs não são números.
TIPOS_ID = {"NUM": str, "COD": str, "ITINERARY_ID": str, "ponto_key": str, "node_id": str,
            "CD_BAIRRO": str, "cods": str, "grupo": str}


def argumentos(descricao: str, com_resultados: bool = False, **extras) -> argparse.Namespace:
    """Cria o parser padrão (--config, --raw, --out, --anos e, se pedido, --results) e aplica os extras."""
    parser = argparse.ArgumentParser(description=descricao)
    parser.add_argument("--config", type=Path, default=PASTA / "config.json")
    parser.add_argument("--raw", type=Path, default=PASTA.parent / "data" / "raw")
    parser.add_argument("--out", type=Path, default=PASTA.parent / "data" / "processed")
    parser.add_argument("--anos", type=int, nargs="+", default=None)
    if com_resultados:
        parser.add_argument("--results", type=Path, default=RESULTADOS)
    for nome, opcoes in extras.items():
        parser.add_argument(f"--{nome.replace('_', '-')}", **opcoes)
    args = parser.parse_args()
    args.cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.anos = args.anos or args.cfg["anos"]
    return args


def ler_csv(pasta: Path, nome: str, ano: int | None = None, **kw):
    """Lê um CSV de `pasta` com os IDs como texto; com `ano`, devolve só as linhas desse ano."""
    import pandas as pd

    df = pd.read_csv(pasta / nome, dtype=TIPOS_ID, **kw)
    return df if ano is None else df[df["ano"] == ano]


def salvar_csv(df, caminho: Path) -> None:
    """Grava CSV UTF-8 com quebra de linha \\n, criando a pasta se preciso."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n")
    print(f"  {caminho.name}: {len(df):,} linhas")


def salvar_json(dados, caminho: Path) -> None:
    """Grava JSON legível em UTF-8; tipos numpy viram float."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(dados, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")


def salvar_figura(fig, caminho: Path, dpi: int = 150) -> None:
    """Ajusta o layout, grava a figura e libera a memória."""
    import matplotlib.pyplot as plt

    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(caminho, dpi=dpi)
    plt.close(fig)


def ascii_slug(texto: str | None) -> str | None:
    """Converte texto para slug ASCII minúsculo; '?' (acento perdido em 2018) vira coringa '.'."""
    if texto is None:
        return None
    base = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    base = base.lower().strip()
    saida = []
    for ch in base:
        if ch.isalnum():
            saida.append(ch)
        elif ch == "?":
            saida.append(".")
        else:
            saida.append("_")
    return "_".join(filter(None, "".join(saida).split("_")))
