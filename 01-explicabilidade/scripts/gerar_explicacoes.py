
"""Gera explicações SHAP locais para os casos selecionados."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from catboost import Pool

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from predizer import carregar_modelo, preparar_features

BASE_DIR = PROJECT_DIR
SEED = 42
THREADS = 2
BACKGROUND_SIZE = 100


def main():
    model, manifest = carregar_modelo()

    # Background extraído exclusivamente do conjunto de treino.
    treino = pd.read_csv(BASE_DIR / "dados" / "treino.csv")
    background_raw = treino.sample(
        n=BACKGROUND_SIZE,
        random_state=SEED,
    )
    background = preparar_features(background_raw, manifest)

    background_pool = Pool(
        data=background,
        label=background_raw[manifest["target"]].to_numpy(),
        cat_features=manifest["categorical_features"],
    )

    # Recupera os três casos selecionados na validação.
    selecao = pd.read_csv(
        BASE_DIR / "resultados" / "casos_selecionados.csv"
    )
    validacao = pd.read_csv(BASE_DIR / "dados" / "validacao.csv")

    resultados = []

    for _, caso in selecao.iterrows():
        solicitacao_id = caso[manifest["id"]]

        linha = validacao.loc[
            validacao[manifest["id"]] == solicitacao_id
        ]

        if len(linha) != 1:
            raise ValueError(
                f"Solicitação {solicitacao_id} não encontrada unicamente."
            )

        features = preparar_features(linha, manifest)

        example_pool = Pool(
            data=features,
            label=linha[manifest["target"]].to_numpy(),
            cat_features=manifest["categorical_features"],
        )

        shap_values = model.get_feature_importance(
            data=example_pool,
            reference_data=background_pool,
            type="ShapValues",
            thread_count=THREADS,
        )

        contributions = shap_values[0, :-1]
        base_value = shap_values[0, -1]

        raw_prediction = model.predict(
            features,
            prediction_type="RawFormulaVal",
            thread_count=THREADS,
        )[0]

        probability = model.predict_proba(
            features,
            thread_count=THREADS,
        )[0, 1]

        reconstructed = base_value + contributions.sum()

        np.testing.assert_allclose(
            reconstructed,
            raw_prediction,
            rtol=1e-5,
            atol=1e-5,
        )

        for feature, value, contribution in zip(
            manifest["features"],
            features.iloc[0].to_numpy(),
            contributions,
        ):
            resultados.append({
                "solicitacao_id": solicitacao_id,
                "categoria": caso["categoria"],
                "probabilidade": probability,
                "valor_base": base_value,
                "previsao_raw": raw_prediction,
                "feature": feature,
                "valor_feature": value,
                "shap": contribution,
            })

        print(
            f"{solicitacao_id} ({caso['categoria']}): "
            f"probabilidade={probability:.4f}, "
            f"reconstrução={reconstructed:.6f}, "
            f"erro={abs(reconstructed - raw_prediction):.2e}"
        )

    saida = BASE_DIR / "resultados"
    saida.mkdir(exist_ok=True)

    arquivo = saida / "explicacoes_shap.csv"
    pd.DataFrame(resultados).to_csv(arquivo, index=False)

    print(f"\nExplicações salvas em: {arquivo}")


if __name__ == "__main__":
    main()
