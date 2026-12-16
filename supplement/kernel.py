"""Kernel and imputation routines used in the archived forecast check."""
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR
from study_inputs import PREVIOUS_STAGE
def _make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    except TypeError:
        return OneHotEncoder(sparse=False, handle_unknown="ignore")

def _ses_analitico_array(y: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """SES analítico causal idêntico ao s2_criar_csv_treino_e_teste.py de referência."""
    n = len(y)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= 1:
        return out
    for i in range(1, n):
        hist = y[:i]
        m = len(hist)
        if m == 1:
            out[i] = hist[0]
        else:
            exps = np.arange(m - 1, dtype=np.float64)
            pesos = np.empty(m, dtype=np.float64)
            pesos[:-1] = alpha * ((1.0 - alpha) ** exps)
            pesos[-1] = (1.0 - alpha) ** (m - 1)
            out[i] = float(np.dot(pesos, hist[::-1]))
    return out

def add_causal_ses_and_cohort(panel: pd.DataFrame, max_year: int) -> pd.DataFrame:
    """Adiciona ses_pred (alpha=0.65) e coorte_lag1_real estritamente causais até max_year."""
    df = panel.loc[panel["year"] <= max_year].copy()
    df = df.sort_values(["cod_entidade", "cod_etapa_ensino", "year"], kind="mergesort").reset_index(drop=True)
    df["ses_pred"] = (
        df.groupby(["cod_entidade", "cod_etapa_ensino"], sort=False)["target"]
        .transform(lambda s: _ses_analitico_array(s.to_numpy(dtype=np.float64), alpha=0.65))
    )
    feat = df.dropna(subset=["ses_pred"]).copy()
    feat["prev_stage"] = feat["cod_etapa_ensino"].map(PREVIOUS_STAGE)

    lookup = df[["cod_entidade", "cod_etapa_ensino", "year", "target"]].copy()
    lookup["year"] = lookup["year"] + 1
    lookup = lookup.rename(columns={"cod_etapa_ensino": "prev_stage", "target": "coorte_lag1_real"})
    feat = feat.merge(lookup, on=["cod_entidade", "prev_stage", "year"], how="left")
    return feat

def fit_poisson_cohort_imputer(
    tr_ses: np.ndarray,
    tr_cohort: np.ndarray,
) -> PoissonRegressor:
    """Ajusta GLM Poisson (coorte_lag1_real ~ log1p(ses_pred)) estritamente no treino."""
    mask = np.isfinite(tr_ses) & np.isfinite(tr_cohort) & (tr_ses >= 0) & (tr_cohort >= 0)
    X_imp = np.log1p(tr_ses[mask]).reshape(-1, 1)
    y_imp = tr_cohort[mask]
    model = PoissonRegressor(alpha=0.0, max_iter=1000)
    model.fit(X_imp, y_imp)
    return model

def apply_poisson_cohort_imputation(
    df: pd.DataFrame,
    imp_model: PoissonRegressor,
    ses_col: str,
    cohort_col: str,
) -> np.ndarray:
    ses_vals = np.maximum(pd.to_numeric(df[ses_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    est = imp_model.predict(np.log1p(ses_vals).reshape(-1, 1))
    real = pd.to_numeric(df[cohort_col], errors="coerce").to_numpy(dtype=np.float64)
    return np.where(np.isfinite(real), real, est)

def fit_predict_reference_svr(
    panel: pd.DataFrame,
    test_year: int,
    test_keys_df: pd.DataFrame,
    cost: float = 5.0,
    gamma: float = 0.3,
    epsilon: float = 0.05,
) -> pd.DataFrame:
    """
    Treina o SVR RBF de 3 variáveis de referência estritamente em year < test_year
    e gera predições para (cod_entidade, cod_etapa_ensino) em test_year.
    """
    # Garante que todas as chaves de teste existam em test_year (mesmo que target ainda não esteja no panel)
    feat = add_causal_ses_and_cohort(panel, max_year=test_year)
    df_tr = feat.loc[feat["year"] < test_year].copy()
    df_te = feat.loc[feat["year"] == test_year].copy()

    # Alinha exatamente com test_keys_df
    keys_target = test_keys_df[["cod_entidade", "cod_etapa_ensino"]].drop_duplicates().copy()
    df_te = keys_target.merge(df_te, on=["cod_entidade", "cod_etapa_ensino"], how="left")

    # Imputação GLM Poisson da coorte ajustada EXCLUSIVAMENTE no treino (< test_year)
    imp = fit_poisson_cohort_imputer(
        df_tr["ses_pred"].to_numpy(dtype=np.float64),
        df_tr["coorte_lag1_real"].to_numpy(dtype=np.float64),
    )
    df_tr["coorte_lag1_misto"] = apply_poisson_cohort_imputation(df_tr, imp, "ses_pred", "coorte_lag1_real")
    df_te["coorte_lag1_misto"] = apply_poisson_cohort_imputation(df_te, imp, "ses_pred", "coorte_lag1_real")

    # Se alguma série de teste não teve ses_pred no panel (ex.: fallback raro), usa ses_065 de test_keys_df se fornecido
    if df_te["ses_pred"].isna().any() and "ses_065" in test_keys_df.columns:
        ses_map = test_keys_df.set_index(["cod_entidade", "cod_etapa_ensino"])["ses_065"].to_dict()
        for idx in df_te.index[df_te["ses_pred"].isna()]:
            k = (int(df_te.at[idx, "cod_entidade"]), int(df_te.at[idx, "cod_etapa_ensino"]))
            df_te.at[idx, "ses_pred"] = float(ses_map.get(k, 0.0))
        df_te["coorte_lag1_misto"] = apply_poisson_cohort_imputation(df_te, imp, "ses_pred", "coorte_lag1_real")

    # Padronização log1p exclusiva do treino (ddof=1 replicando o R / atualizado_python)
    x1_tr = np.log1p(np.maximum(df_tr["ses_pred"].to_numpy(dtype=np.float64), 0.0))
    x2_tr = np.log1p(np.maximum(df_tr["coorte_lag1_misto"].to_numpy(dtype=np.float64), 0.0))
    mu1, sd1 = float(np.mean(x1_tr)), float(np.std(x1_tr, ddof=1))
    mu2, sd2 = float(np.mean(x2_tr)), float(np.std(x2_tr, ddof=1))

    z1_tr = (x1_tr - mu1) / sd1
    z2_tr = (x2_tr - mu2) / sd2

    x1_te = np.log1p(np.maximum(df_te["ses_pred"].to_numpy(dtype=np.float64), 0.0))
    x2_te = np.log1p(np.maximum(df_te["coorte_lag1_misto"].to_numpy(dtype=np.float64), 0.0))
    z1_te = (x1_te - mu1) / sd1
    z2_te = (x2_te - mu2) / sd2

    ohe = _make_ohe()
    et_tr = ohe.fit_transform(df_tr[["cod_etapa_ensino"]].astype(int))
    et_te = ohe.transform(df_te[["cod_etapa_ensino"]].astype(int))

    X_tr = np.column_stack([z1_tr, z2_tr, et_tr])
    X_te = np.column_stack([z1_te, z2_te, et_te])
    y_tr = np.log1p(np.maximum(df_tr["target"].to_numpy(dtype=np.float64), 0.0))

    svr = SVR(kernel="rbf", C=cost, gamma=gamma, epsilon=epsilon, cache_size=1024.0)
    svr.fit(X_tr, y_tr)
    pred_svr = np.maximum(np.expm1(svr.predict(X_te)), 0.0)

    return pd.DataFrame(
        {
            "cod_entidade": df_te["cod_entidade"].astype(int).to_numpy(),
            "cod_etapa_ensino": df_te["cod_etapa_ensino"].astype(int).to_numpy(),
            "svr_prediction": pred_svr,
            "coorte_lag1_misto": df_te["coorte_lag1_misto"].to_numpy(dtype=np.float64),
        }
    )
