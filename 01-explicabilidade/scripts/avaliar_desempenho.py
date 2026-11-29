from pathlib import Path
import sys
import time

import pandas as pd
from catboost import Pool

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from predizer import carregar_modelo, preparar_features


# Configurações
BASE_DIR = PROJECT_DIR
DADOS_DIR = BASE_DIR / "dados"
RESULTADOS_DIR = BASE_DIR / "resultados"

TAMANHO_BACKGROUND = 100
SEMENTE = 42
THREADS = 2

REPETICOES_PREPARACAO = 5
REPETICOES_EXPLICACAO = 10


def preparar_ambiente():
    """Carrega o modelo e prepara o background usado pelo SHAP."""
    model, manifest = carregar_modelo()

    treino = pd.read_csv(DADOS_DIR / "treino.csv")

    background_frame = treino.sample(
        n=TAMANHO_BACKGROUND,
        random_state=SEMENTE,
    )

    background_features = preparar_features(
        background_frame,
        manifest,
    )

    background_labels = (
        background_frame[manifest["target"]].astype(int).tolist()
    )

    background_pool = Pool(
        data=background_features,
        label=background_labels,
        cat_features=manifest["categorical_features"],
    )

    return model, manifest, background_pool


def explicar_caso(model, manifest, background_pool, caso_frame):
    """Calcula os valores SHAP de uma solicitação."""
    features = preparar_features(caso_frame, manifest)

    labels = caso_frame[manifest["target"]].astype(int).tolist()

    caso_pool = Pool(
        data=features,
        label=labels,
        cat_features=manifest["categorical_features"],
    )

    return model.get_feature_importance(
        data=caso_pool,
        reference_data=background_pool,
        type="ShapValues",
        thread_count=THREADS,
    )


def resumir_tempos(etapa, tempos, solicitacao_id=None):
    return {
        "etapa": etapa,
        "solicitacao_id": solicitacao_id,
        "repeticoes": len(tempos),
        "media_ms": pd.Series(tempos).mean() * 1000,
        "mediana_ms": pd.Series(tempos).median() * 1000,
        "desvio_padrao_ms": pd.Series(tempos).std() * 1000,
        "minimo_ms": min(tempos) * 1000,
        "maximo_ms": max(tempos) * 1000,
    }


def main():
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    # Carrega os casos e os dados de validação.
    casos = pd.read_csv(
        RESULTADOS_DIR / "casos_selecionados.csv"
    )

    validacao = pd.read_csv(
        DADOS_DIR / "validacao.csv"
    )

    # ---------------------------------------------------------
    # 1. Benchmark da preparação
    # ---------------------------------------------------------

    print("Aquecendo preparação...")

    preparar_ambiente()

    tempos_preparacao = []
    ambiente = None

    print("Medindo preparação...")

    for repeticao in range(REPETICOES_PREPARACAO):
        inicio = time.perf_counter()

        ambiente = preparar_ambiente()

        fim = time.perf_counter()
        tempo = fim - inicio
        tempos_preparacao.append(tempo)

        print(
            f"Preparação {repeticao + 1}: "
            f"{tempo * 1000:.2f} ms"
        )

    model, manifest, background_pool = ambiente

    # ---------------------------------------------------------
    # 2. Benchmark das explicações individuais
    # ---------------------------------------------------------

    detalhes_explicacoes = []

    print("\nMedindo explicações individuais...")

    for _, caso in casos.iterrows():
        solicitacao_id = str(caso["solicitacao_id"])

        caso_frame = validacao.loc[
            validacao[manifest["id"]].astype(str) == solicitacao_id
        ]

        if caso_frame.empty:
            raise ValueError(
                f"Solicitação não encontrada: {solicitacao_id}"
            )

        # Aquecimento: não entra nas estatísticas.
        explicar_caso(
            model,
            manifest,
            background_pool,
            caso_frame,
        )

        tempos = []

        for repeticao in range(REPETICOES_EXPLICACAO):
            inicio = time.perf_counter()

            explicar_caso(
                model,
                manifest,
                background_pool,
                caso_frame,
            )

            fim = time.perf_counter()
            tempo = fim - inicio
            tempos.append(tempo)

            print(
                f"{solicitacao_id} - "
                f"Repetição {repeticao + 1}: "
                f"{tempo * 1000:.2f} ms"
            )

        detalhes_explicacoes.append(
            resumir_tempos(
                "explicacao_individual",
                tempos,
                solicitacao_id,
            )
        )

    # ---------------------------------------------------------
    # 3. Salva resultados
    # ---------------------------------------------------------

    resumo_preparacao = resumir_tempos(
        "preparacao",
        tempos_preparacao,
    )

    resumo = pd.DataFrame(
        [resumo_preparacao] + detalhes_explicacoes
    )

    resumo.to_csv(
        RESULTADOS_DIR / "desempenho_resumo.csv",
        index=False,
    )

    pd.DataFrame({
        "repeticao": range(1, len(tempos_preparacao) + 1),
        "tempo_ms": [t * 1000 for t in tempos_preparacao],
    }).to_csv(
        RESULTADOS_DIR / "desempenho_preparacao.csv",
        index=False,
    )

    print("\nResumo do desempenho:")
    print(resumo.to_string(index=False))

    print(
        "\nResultados salvos em:",
        RESULTADOS_DIR,
    )


if __name__ == "__main__":
    main()
    