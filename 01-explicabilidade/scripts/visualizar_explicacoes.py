
"""Gera gráficos comparativos das explicações SHAP."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ARQUIVO = BASE_DIR / "resultados" / "explicacoes_shap.csv"
SAIDA = BASE_DIR / "resultados" / "comparacao_shap.png"


def main():
    dados = pd.read_csv(ARQUIVO)

    casos = [
        ("S0007173", "Baixo risco"),
        ("S0016371", "Risco intermediário"),
        ("S0005455", "Alto risco"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 9))

    for ax, (solicitacao_id, titulo) in zip(axes, casos):
        grupo = dados[
            dados["solicitacao_id"] == solicitacao_id
        ].copy()

        grupo["shap_absoluto"] = grupo["shap"].abs()

        grupo = grupo.nlargest(8, "shap_absoluto")
        grupo = grupo.sort_values("shap")

        valores = grupo["shap"].to_numpy()
        features = grupo["feature"].to_numpy()

        cores = [
            "#d95f59" if valor > 0 else "#3978a8"
            for valor in valores
        ]

        ax.barh(features, valores, color=cores)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(titulo)
        ax.set_xlabel("Contribuição SHAP (log-odds)")
        ax.grid(axis="x", alpha=0.25)

        probabilidade = grupo["probabilidade"].iloc[0]
        ax.text(
            0.02,
            0.98,
            f"P(inadimplência) = {probabilidade:.2%}",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
        )

    fig.suptitle(
        "Principais contribuições SHAP por solicitação",
        fontsize=15,
    )
    fig.tight_layout()

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Gráfico salvo em: {SAIDA}")


if __name__ == "__main__":
    main()
