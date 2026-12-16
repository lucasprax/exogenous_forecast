"""Study mappings and readers extracted from the supplied experiment modules."""
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np

PREVIOUS_STAGE = {
    15: 14, 16: 15, 17: 16, 18: 17, 19: 18, 20: 19, 21: 20,
    41: 21, 26: 25, 27: 26, 28: 27, 70: 69, 71: 70,
}

PREVIOUS_STAGE_STEP2 = {
    16: 14, 17: 15, 18: 16, 19: 17, 20: 18, 21: 19, 41: 20,
    27: 25, 28: 26, 71: 69,
}

STAGE_CENSUS_COLS = {
    1: ("QT_MAT_INF_CRE",),
    2: ("QT_MAT_INF_PRE",),
    14: ("QT_MAT_FUND_AI_1",),
    15: ("QT_MAT_FUND_AI_2",),
    16: ("QT_MAT_FUND_AI_3",),
    17: ("QT_MAT_FUND_AI_4",),
    18: ("QT_MAT_FUND_AI_5",),
    19: ("QT_MAT_FUND_AF_6",),
    20: ("QT_MAT_FUND_AF_7",),
    21: ("QT_MAT_FUND_AF_8",),
    41: ("QT_MAT_FUND_AF_9",),
    25: ("QT_MAT_MED_PROP_1", "QT_MAT_MED_CT_1", "QT_MAT_MED_NM_1"),
    26: ("QT_MAT_MED_PROP_2", "QT_MAT_MED_CT_2", "QT_MAT_MED_NM_2"),
    27: ("QT_MAT_MED_PROP_3", "QT_MAT_MED_CT_3", "QT_MAT_MED_NM_3"),
    28: ("QT_MAT_MED_PROP_4", "QT_MAT_MED_CT_4", "QT_MAT_MED_NM_4"),
    69: ("QT_MAT_EJA_FUND_AI",),
    70: ("QT_MAT_EJA_FUND_AF",),
    71: ("QT_MAT_EJA_MED_NPROF",),
}

KEYS = ["cod_entidade", "cod_etapa_ensino"]

INEP_2025_STAGE_COLUMNS = {
    1: ("QT_MAT_INF_CRE",),
    2: ("QT_MAT_INF_PRE",),
    14: ("QT_MAT_FUND_AI_1",),
    15: ("QT_MAT_FUND_AI_2",),
    16: ("QT_MAT_FUND_AI_3",),
    17: ("QT_MAT_FUND_AI_4",),
    18: ("QT_MAT_FUND_AI_5",),
    19: ("QT_MAT_FUND_AF_6",),
    20: ("QT_MAT_FUND_AF_7",),
    21: ("QT_MAT_FUND_AF_8",),
    41: ("QT_MAT_FUND_AF_9",),
    25: (
        "QT_MAT_MED_PROP_1",
        "QT_MAT_MED_IFTP_CT_1",
        "QT_MAT_MED_IFTP_QP_1",
        "QT_MAT_MED_NM_1",
    ),
    26: (
        "QT_MAT_MED_PROP_2",
        "QT_MAT_MED_IFTP_CT_2",
        "QT_MAT_MED_IFTP_QP_2",
        "QT_MAT_MED_NM_2",
    ),
    27: (
        "QT_MAT_MED_PROP_3",
        "QT_MAT_MED_IFTP_CT_3",
        "QT_MAT_MED_IFTP_QP_3",
        "QT_MAT_MED_NM_3",
    ),
    28: (
        "QT_MAT_MED_PROP_4",
        "QT_MAT_MED_IFTP_CT_4",
        "QT_MAT_MED_IFTP_QP_4",
        "QT_MAT_MED_NM_4",
    ),
    69: ("QT_MAT_EJA_FUND_AI",),
    70: ("QT_MAT_EJA_FUND_AF",),
    71: ("QT_MAT_EJA_MED_NPROF",),
}

STAGE_GROUPS = {
    1: "early_childhood",
    2: "early_childhood",
    14: "elementary_early",
    15: "elementary_early",
    16: "elementary_early",
    17: "elementary_early",
    18: "elementary_early",
    19: "elementary_late",
    20: "elementary_late",
    21: "elementary_late",
    41: "elementary_late",
    25: "high_school",
    26: "high_school",
    27: "high_school",
    28: "high_school",
    69: "adult_education",
    70: "adult_education",
    71: "adult_education",
}

DEPENDENCY_LABELS = {
    1: "federal",
    2: "state",
    3: "municipal",
    4: "private",
}

LOCATION_LABELS = {1: "urban", 2: "rural"}

def read_inep_2025_targets(path: Path, keys: list[tuple[int, int]]) -> pd.DataFrame:
    member = "microdados_censo_escolar_2025/dados/Tabela_Matricula_2025.csv"
    columns = sorted(
        {column for cols in INEP_2025_STAGE_COLUMNS.values() for column in cols}
    )
    with ZipFile(path) as archive:
        with archive.open(member) as stream:
            census = pd.read_csv(
                stream,
                sep=";",
                encoding="latin1",
                usecols=["CO_ENTIDADE", *columns],
                low_memory=False,
            )
    census["CO_ENTIDADE"] = pd.to_numeric(
        census["CO_ENTIDADE"], errors="raise"
    ).astype(int)
    if census["CO_ENTIDADE"].duplicated().any():
        raise ValueError("INEP 2025 enrollment table has duplicate school IDs")
    census = census.set_index("CO_ENTIDADE")

    records = []
    for school, stage in keys:
        stage_columns = INEP_2025_STAGE_COLUMNS.get(stage)
        if stage_columns is None or school not in census.index:
            continue
        values = pd.to_numeric(
            census.loc[school, list(stage_columns)], errors="coerce"
        )
        if values.isna().all():
            continue
        records.append(
            {
                "cod_entidade": school,
                "cod_etapa_ensino": stage,
                "target": float(values.fillna(0).sum()),
            }
        )
    result = pd.DataFrame(records, columns=[*KEYS, "target"])
    if result.duplicated(KEYS).any():
        raise ValueError("INEP target mapping created duplicate sample keys")
    return result

def read_school_metadata(path: Path, keys: list[tuple[int, int]]) -> dict[int, dict]:
    member = "microdados_censo_escolar_2025/dados/Tabela_Escola_2025.csv"
    columns = ["CO_ENTIDADE", "SG_UF", "TP_DEPENDENCIA", "TP_LOCALIZACAO"]
    sample_schools = {school for school, _ in keys}
    with ZipFile(path) as archive:
        with archive.open(member) as stream:
            schools = pd.read_csv(
                stream,
                sep=";",
                encoding="latin1",
                usecols=columns,
                low_memory=False,
            )
    schools["CO_ENTIDADE"] = pd.to_numeric(
        schools["CO_ENTIDADE"], errors="raise"
    ).astype(int)
    schools = schools.loc[schools["CO_ENTIDADE"].isin(sample_schools)]
    if schools["CO_ENTIDADE"].duplicated().any():
        raise ValueError("INEP 2025 school table has duplicate sample school IDs")
    return {
        int(row.CO_ENTIDADE): {
            "state": str(row.SG_UF) if pd.notna(row.SG_UF) else None,
            "analysis_dependency": (
                DEPENDENCY_LABELS.get(int(row.TP_DEPENDENCIA), "other")
                if pd.notna(row.TP_DEPENDENCIA)
                else None
            ),
            "analysis_location": (
                LOCATION_LABELS.get(int(row.TP_LOCALIZACAO), "other")
                if pd.notna(row.TP_LOCALIZACAO)
                else None
            ),
        }
        for row in schools.itertuples(index=False)
    }

HYBRID_COHORT_EXT = {
    "ideb_flow_diff_lag1",
    "ideb_eb_csm_diff_lag1",
    "inse_adjusted_ideb_flow_diff_lag1",
    "ideb_consensus_diff_lag1",
    "ideb_flow_lag1",
    "ideb_flow_ratio_lag1",
}
