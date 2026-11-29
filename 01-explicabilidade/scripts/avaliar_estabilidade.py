
"""Avalia a estabilidade das explicações SHAP sob pequenas perturbações."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from catboost import Pool
from scipy.stats import spearmanr

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from predizer import carregar_modelo, preparar_features

BASE_DIR = PROJECT_DIR
SEED = 42
THREADS = 2
BACKGROUND_SIZE = 100
N_PERTURBACOES = 20
TOP_K = 5

LIMITES = {
    "receita_mensal": (2000, 300000),
    "variacao_receita_3m": (-0.65, 0.65),
    "volatilidade_receita_6m": (0.025, 0.65),
    "margem_liquida": (-0.15, 0.50),
    "comprometimento_receita": (0.001, 0.90),
    "percentual_vendas_cartao": (0.03, 0.99),
    "taxa_chargeback_90d": (0, 0.20),
    "atrasos_12m": (0, 12),
    "consultas_credito_6m": (0, 20),
    "ticket_medio": (10, 2500),
}

PRAZOS_VALIDOS = [6, 12, 18, 24]


def perturbar_linha(linha, rng):
    """Gera uma observação próxima, respeitando os domínios conhecidos."""
    perturbada = linha.copy()

    # Escala conjunta para preservar as proporções entre valores monetários.
    receita = float(linha["receita_mensal"])
    fator_min = 2000 / receita
    fator_max = 300000 / receita

    fator = rng.uniform(0.98, 1.02)
    fator = np.clip(fator, fator_min, fator_max)

    monetarias_relacionadas = [
        "receita_mensal",
        "saldo_medio",
        "despesas_fixas_mensais",
        "divida_atual",
        "valor_solicitado",
    ]

    for coluna in monetarias_relacionadas:
        perturbada[coluna] = float(linha[coluna]) * fator

    # Variações e indicadores em escala de fração.
    perturbada["variacao_receita_3m"] = np.clip(
        linha["variacao_receita_3m"] + rng.normal(0, 0.015),
        *LIMITES["variacao_receita_3m"],
    )

    perturbada["volatilidade_receita_6m"] = np.clip(
        linha["volatilidade_receita_6m"] + rng.normal(0, 0.015),
        *LIMITES["volatilidade_receita_6m"],
    )

    perturbada["percentual_vendas_cartao"] = np.clip(
        linha["percentual_vendas_cartao"] + rng.normal(0, 0.015),
        *LIMITES["percentual_vendas_cartao"],
    )

    perturbada["taxa_chargeback_90d"] = np.clip(
        linha["taxa_chargeback_90d"] + rng.normal(0, 0.003),
        *LIMITES["taxa_chargeback_90d"],
    )

    # Contagens inteiras.
    perturbada["atrasos_12m"] = int(np.clip(
        linha["atrasos_12m"] + rng.integers(-1, 2),
        *LIMITES["atrasos_12m"],
    ))

    perturbada["consultas_credito_6m"] = int(np.clip(
        linha["consultas_credito_6m"] + rng.integers(-1, 2),
        *LIMITES["consultas_credito_6m"],
    ))

    perturbada["relacionamento_meses"] = int(np.clip(
        linha["relacionamento_meses"] + rng.integers(-1, 2),
        0,
        linha["tempo_atividade_meses"],
    ))

    # O prazo só pode assumir os valores definidos no dicionário.
    prazo_atual = int(linha["prazo_meses"])
    indice = PRAZOS_VALIDOS.index(prazo_atual)
    novo_indice = int(np.clip(
        indice + rng.choice([-1, 0, 1]),
        0,
        len(PRAZOS_VALIDOS) - 1,
    ))
    perturbada["prazo_meses"] = PRAZOS_VALIDOS[novo_indice]

    # Ticket médio: alteração independente dentro do domínio permitido.
    perturbada["ticket_medio"] = np.clip(
        linha["ticket_medio"] * rng.uniform(0.98, 1.02),
        *LIMITES["ticket_medio"],
    )

    return perturbada


def calcular_shap(model, features, label, background_pool, manifest):
    """Calcula SHAP para uma única observação."""
    pool = Pool(
        data=features,
        label=[label],
        cat_features=manifest["categorical_features"],
    )

    valores = model.get_feature_importance(
        data=pool,
        reference_data=background_pool,
        type="ShapValues",
        thread_count=THREADS,
    )

    return valores[0, :-1]


def calcular_metricas(shap_original, shap_perturbado):
    """Compara duas explicações locais."""
    correlacao = spearmanr(
        shap_original,
        shap_perturbado,
    ).statistic

    top_original = set(
        np.argsort(np.abs(shap_original))[-TOP_K:]
    )
    top_perturbado = set(
        np.argsort(np.abs(shap_perturbado))[-TOP_K:]
    )

    uniao = top_original | top_perturbado
    intersecao = top_original & top_perturbado

    similaridade_top = len(intersecao) / len(uniao)

    denominador = np.abs(shap_original).sum()
    variacao_relativa = (
        np.abs(shap_perturbado - shap_original).sum() / denominador
        if denominador > 0
        else np.nan
    )

    return correlacao, similaridade_top, variacao_relativa


def main():
    rng = np.random.default_rng(SEED)

    model, manifest = carregar_modelo()

    treino = pd.read_csv(BASE_DIR / "dados" / "treino.csv")
    validacao = pd.read_csv(BASE_DIR / "dados" / "validacao.csv")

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

    selecao = pd.read_csv(
        BASE_DIR / "resultados" / "casos_selecionados.csv"
    )

    resultados = []

    for _, caso in selecao.iterrows():
        solicitacao_id = caso[manifest["id"]]
        categoria = caso["categoria"]

        linha = validacao.loc[
            validacao[manifest["id"]] == solicitacao_id
        ]

        if len(linha) != 1:
            raise ValueError(
                f"Solicitação {solicitacao_id} não encontrada unicamente."
            )

        linha_original = linha.iloc[0]
        features_originais = preparar_features(linha, manifest)

        label = int(linha_original[manifest["target"]])

        shap_original = calcular_shap(
            model,
            features_originais,
            label,
            background_pool,
            manifest,
        )

        prob_original = model.predict_proba(
            features_originais,
            thread_count=THREADS,
        )[0, 1]

        print(
            f"\nAnalisando {solicitacao_id} ({categoria})..."
        )

        for repeticao in range(1, N_PERTURBACOES + 1):
            perturbada = perturbar_linha(
                linha_original,
                rng,
            )

            features_perturbadas = preparar_features(
                pd.DataFrame([perturbada]),
                manifest,
            )

            shap_perturbado = calcular_shap(
                model,
                features_perturbadas,
                label,
                background_pool,
                manifest,
            )

            raw_perturbado = model.predict(
                features_perturbadas,
                prediction_type="RawFormulaVal",
                thread_count=THREADS,
            )[0]

            valor_base_perturbado = (
                model.get_feature_importance(
                    data=Pool(
                        data=features_perturbadas,
                        label=[label],
                        cat_features=manifest["categorical_features"],
                    ),
                    reference_data=background_pool,
                    type="ShapValues",
                    thread_count=THREADS,
                )[0, -1]
            )

            erro_reconstrucao = abs(
                valor_base_perturbado
                + shap_perturbado.sum()
                - raw_perturbado
            )

            prob_perturbada = model.predict_proba(
                features_perturbadas,
                thread_count=THREADS,
            )[0, 1]

            correlacao, similaridade_top, variacao = (
                calcular_metricas(
                    shap_original,
                    shap_perturbado,
                )
            )

            resultados.append({
                "solicitacao_id": solicitacao_id,
                "categoria": categoria,
                "repeticao": repeticao,
                "probabilidade_original": prob_original,
                "probabilidade_perturbada": prob_perturbada,
                "variacao_probabilidade_pp": (
                    prob_perturbada - prob_original
                ) * 100,
                "spearman": correlacao,
                "similaridade_top5": similaridade_top,
                "variacao_relativa_shap": variacao,
                "erro_reconstrucao": erro_reconstrucao,
            })

    saida = BASE_DIR / "resultados"
    saida.mkdir(exist_ok=True)

    detalhes = pd.DataFrame(resultados)
    detalhes_path = saida / "estabilidade_detalhes.csv"
    detalhes.to_csv(detalhes_path, index=False)

    print("\nFidelidade das explicações:")
    print(f"Erro médio: {detalhes['erro_reconstrucao'].mean():.3e}")
    print(f"Erro máximo: {detalhes['erro_reconstrucao'].max():.3e}")

    resumo = (
        detalhes.groupby(["solicitacao_id", "categoria"])
        .agg(
            spearman_media=("spearman", "mean"),
            spearman_desvio=("spearman", "std"),
            top5_media=("similaridade_top5", "mean"),
            top5_desvio=("similaridade_top5", "std"),
            variacao_shap_media=("variacao_relativa_shap", "mean"),
            variacao_shap_desvio=("variacao_relativa_shap", "std"),
            variacao_probabilidade_media_pp=(
                "variacao_probabilidade_pp",
                lambda x: x.abs().mean(),
            ),
        )
        .reset_index()
    )

    resumo_path = saida / "estabilidade_resumo.csv"
    resumo.to_csv(resumo_path, index=False)

    print("\nResumo da estabilidade:")
    print(resumo.to_string(index=False))

    print(f"\nDetalhes salvos em: {detalhes_path}")
    print(f"Resumo salvo em: {resumo_path}")


if __name__ == "__main__":
    main()
