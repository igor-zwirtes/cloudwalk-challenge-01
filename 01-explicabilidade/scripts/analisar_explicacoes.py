
"""Resume as principais contribuições SHAP de cada caso."""
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ARQUIVO = BASE_DIR / "resultados" / "explicacoes_shap.csv"


def main():
    dados = pd.read_csv(ARQUIVO)

    for (solicitacao_id, categoria), grupo in dados.groupby(
        ["solicitacao_id", "categoria"],
        sort=False,
    ):
        grupo = grupo.copy()
        grupo["shap_absoluto"] = grupo["shap"].abs()

        probabilidade = grupo["probabilidade"].iloc[0]
        valor_base = grupo["valor_base"].iloc[0]

        print("\n" + "=" * 75)
        print(
            f"{solicitacao_id} | {categoria.upper()} | "
            f"Probabilidade: {probabilidade:.2%}"
        )
        print(f"Valor-base (log-odds): {valor_base:.6f}")

        print("\nMaiores contribuições que AUMENTAM o risco:")
        positivas = grupo[grupo["shap"] > 0].nlargest(5, "shap_absoluto")

        if positivas.empty:
            print("Nenhuma contribuição positiva.")
        else:
            print(
                positivas[
                    ["feature", "valor_feature", "shap"]
                ].to_string(index=False)
            )

        print("\nMaiores contribuições que REDUZEM o risco:")
        negativas = grupo[grupo["shap"] < 0].nsmallest(5, "shap")

        if negativas.empty:
            print("Nenhuma contribuição negativa.")
        else:
            print(
                negativas[
                    ["feature", "valor_feature", "shap"]
                ].to_string(index=False)
            )

        print("\nCinco maiores contribuições em magnitude absoluta:")
        principais = grupo.nlargest(5, "shap_absoluto")

        print(
            principais[
                ["feature", "valor_feature", "shap"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
