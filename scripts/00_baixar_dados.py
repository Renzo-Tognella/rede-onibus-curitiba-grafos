#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Baixa os arquivos da URBS (C3SL) e a malha de bairros do IBGE e confere o sha256 no manifesto."""

from __future__ import annotations

import csv
import hashlib
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

from comum import argumentos

COLUNAS = ["url", "arquivo", "sha256", "bytes", "baixado_em"]


def lista_downloads(cfg, anos, datas, com_od):
    """Monta (url, caminho relativo) de cada arquivo pedido."""
    itens = []
    for ano in anos:
        for dia in datas:
            for tipo in cfg["urbs_tipos"]:
                nome = f"{ano}_{dia}_{tipo}.json.xz"
                itens.append((cfg["urbs_base"] + nome, f"urbs/{nome}"))
    itens.append((cfg["malha_bairros_url"], "ibge/PR_bairros_CD2022.gpkg"))
    if com_od:
        itens.append((cfg["od_url"], "ippuc/Viagens.zip"))
    return itens


def baixar(url, destino: Path, tentativas=3):
    """Baixa com timeout e até 3 tentativas; grava em .part e renomeia no fim."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(destino.suffix + ".part")
    for tentativa in range(1, tentativas + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, parcial.open("wb") as f:
                while bloco := resp.read(1 << 16):
                    f.write(bloco)
            parcial.rename(destino)
            return
        except OSError as erro:
            print(f"  tentativa {tentativa} falhou para {url}: {erro}", file=sys.stderr)
            time.sleep(2 * tentativa)
    parcial.unlink(missing_ok=True)
    raise SystemExit(f"Falha ao baixar {url}")


def sha256(caminho: Path) -> str:
    """sha256 do arquivo, lido em blocos de 1 MB."""
    resumo = hashlib.sha256()
    with caminho.open("rb") as f:
        while bloco := f.read(1 << 20):
            resumo.update(bloco)
    return resumo.hexdigest()


def main():
    args = argumentos(
        __doc__,
        manifest={"type": Path, "default": None},
        vizinhas={"action": "store_true", "help": "baixa também as datas vizinhas (ruído entre dias)"},
        com_od={"action": "store_true", "help": "baixa também a pesquisa OD do IPPUC"},
    )
    manifest = args.manifest or args.raw.parent / "manifest.csv"
    linhas = {}
    if manifest.exists():
        with manifest.open(encoding="utf-8") as f:
            linhas = {r["arquivo"]: r for r in csv.DictReader(f)}

    datas = [args.cfg["snapshot"]] + (args.cfg["datas_vizinhas"] if args.vizinhas else [])
    erros = []
    for url, rel in lista_downloads(args.cfg, args.anos, datas, args.com_od):
        destino = args.raw / rel
        if not destino.exists():
            print(f"baixando {rel}")
            baixar(url, destino)
        digest = sha256(destino)
        anterior = linhas.get(rel)
        if anterior and anterior["sha256"] and anterior["sha256"] != digest:
            erros.append(f"{rel}: sha256 {digest} difere do manifesto {anterior['sha256']}")
            continue
        linhas[rel] = {
            "url": url, "arquivo": rel, "sha256": digest,
            "bytes": destino.stat().st_size,
            "baixado_em": (anterior or {}).get("baixado_em") or date.today().isoformat(),
        }

    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLUNAS, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(linhas.values(), key=lambda r: r["arquivo"]))
    if erros:
        raise SystemExit("Arquivo diferente do manifesto:\n" + "\n".join(erros))
    print(f"ok: {len(linhas)} arquivos no manifesto")


if __name__ == "__main__":
    main()
