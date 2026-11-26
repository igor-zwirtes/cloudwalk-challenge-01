
"""Seleciona casos representativos de baixo, médio e alto risco."""
from pathlib import Path

import numpy as np
import pandas as pd

from predizer import carregar_modelo, predizer

BASE_DIR = Path(__file__).resolve().parent

def main():
    model, manifest = carregar_modelo()

    validacao = pd.read_csv(BASE_DIR / "dados" / "validacao.csv")

    probabilidades = predizer(validacao, model, manifest)

    resultados = pd.DataFrame({
        manifest["id"]: validacao[manifest["id"]],
        "probabilidade_inadimplencia": probabilidades,
        "inadimplente_90d": validacao[manifest["target"]],
    })

    percentis = {
        "baixo": 0.10,
        "medio": 0.50,
        "alto": 0.90,
    }

    print("\nDistribuição das probabilidades previstas:")
    print(resultados["probabilidade_inadimplencia"].describe())

    selecionados = []

    for categoria, percentil in percentis.items():
        alvo = resultados["probabilidade_inadimplencia"].quantile(percentil)

        indice = (
            resultados["probabilidade_inadimplencia"] - alvo
        ).abs().idxmin()

        caso = resultados.loc[indice].copy()
        caso["categoria"] = categoria
        caso["percentil_referencia"] = percentil

        selecionados.append(caso)

    selecao = pd.DataFrame(selecionados)

    colunas = [
        "categoria",
        manifest["id"],
        "probabilidade_inadimplencia",
        "inadimplente_90d",
        "percentil_referencia",
    ]

    print("\nCasos selecionados:")
    print(selecao[colunas].to_string(index=False))

    caminho = BASE_DIR / "resultados"
    caminho.mkdir(exist_ok=True)

    arquivo = caminho / "casos_selecionados.csv"
    selecao[colunas].to_csv(arquivo, index=False)

    print(f"\nArquivo salvo em: {arquivo}")


if __name__ == "__main__":
    main()
