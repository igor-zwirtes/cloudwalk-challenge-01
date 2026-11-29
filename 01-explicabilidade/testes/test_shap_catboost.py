
"""Teste de compatibilidade do SHAP nativo do CatBoost."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from catboost import Pool
from scipy.special import expit

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from predizer import carregar_modelo, preparar_features


BASE_DIR = PROJECT_DIR
SEED = 20261117
BACKGROUND_SIZE = 100


def main():
    model, manifest = carregar_modelo()

    # Background exclusivamente do conjunto de treino.
    train = pd.read_csv(BASE_DIR / "dados" / "treino.csv")
    background_raw = train.sample(
        n=BACKGROUND_SIZE,
        random_state=SEED,
    )

    background = preparar_features(background_raw, manifest)

    # Usamos uma observação da validação apenas para o teste técnico.
    validation = pd.read_csv(BASE_DIR / "dados" / "validacao.csv")
    example_raw = validation.iloc[[0]]
    example = preparar_features(example_raw, manifest)

    categorical_features = manifest["categorical_features"]

    background_pool = Pool(
        data=background,
        label=background_raw[manifest["target"]].to_numpy(),
        cat_features=categorical_features,
    )

    example_pool = Pool(
        data=example,
        label=example_raw[manifest["target"]].to_numpy(),
        cat_features=categorical_features,
    )

    # Independent Tree SHAP com referência do conjunto de treino.
    shap_values = model.get_feature_importance(
        data=example_pool,
        reference_data=background_pool,
        type="ShapValues",
        thread_count=2,
    )

    # A última coluna contém o valor de referência.
    contributions = shap_values[0, :-1]
    base_value = shap_values[0, -1]

    # Saída bruta do modelo (log-odds).
    raw_prediction = float(
        model.predict(
            example,
            prediction_type="RawFormulaVal",
            thread_count=2,
        )[0]
    )

    # Probabilidade prevista pelo modelo.
    probability = float(
        model.predict_proba(
            example,
            thread_count=2,
        )[0, 1]
    )

    reconstructed = base_value + contributions.sum()
    reconstructed_probability = float(expit(reconstructed))

    error = abs(reconstructed - raw_prediction)

    print("=== TESTE SHAP CATBOOST ===")
    print(f"Versão CatBoost: {model.__class__.__module__}")
    print(f"Quantidade de features: {len(manifest['features'])}")
    print(f"Background: {len(background)} observações")
    print(f"Formato SHAP: {shap_values.shape}")
    print(f"Valor de referência: {base_value:.8f}")
    print(f"Previsão RawFormulaVal: {raw_prediction:.8f}")
    print(f"Previsão reconstruída: {reconstructed:.8f}")
    print(f"Erro de reconstrução: {error:.12f}")
    print(f"Probabilidade original: {probability:.8f}")
    print(f"Probabilidade reconstruída: {reconstructed_probability:.8f}")

    np.testing.assert_allclose(
        reconstructed,
        raw_prediction,
        rtol=1e-5,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        reconstructed_probability,
        probability,
        rtol=1e-5,
        atol=1e-5,
    )

    print("\nSUCESSO: as contribuições SHAP reconstruíram a previsão.")


if __name__ == "__main__":
    main()
