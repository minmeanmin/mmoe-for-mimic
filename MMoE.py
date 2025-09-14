"""
Multi-gate Mixture-of-Experts demo with census income data.

Copyright (c) 2018 Drawbridge, Inc
Licensed under the MIT License (see LICENSE for details)
Written by Alvin Deng
"""

import random

import os
import re
import pandas as pd
import numpy as np
import tensorflow as tf

from keras.optimizers import Adam
from keras.initializers import VarianceScaling
from keras.layers import Input, Dense, Concatenate, Lambda, Layer
from keras.models import Model
from keras.callbacks import Callback
from keras.metrics import AUC

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix, mean_absolute_error

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from typing import Dict, Optional, List, Tuple, Any, Union

from mmoe import MMoE

#시드 고정
SEED = 1
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


# ROC-AUC
class ROCCallback(Callback):
    def __init__(self, training_data, validation_data, test_data):
        self.train_X = training_data[0]
        self.train_Y = training_data[1]
        self.validation_X = validation_data[0]
        self.validation_Y = validation_data[1]
        self.test_X = test_data[0]
        self.test_Y = test_data[1]

    def on_train_begin(self, logs={}):
        return

    def on_train_end(self, logs={}):
        return

    def on_epoch_begin(self, epoch, logs={}):
        return

    def on_epoch_end(self, epoch, logs={}):
        train_prediction = self.model.predict(self.train_X)
        validation_prediction = self.model.predict(self.validation_X)
        test_prediction = self.model.predict(self.test_X)

        for index, output_name in enumerate(self.model.output_names):
            train_roc_auc = roc_auc_score(self.train_Y[index], train_prediction[index])
            validation_roc_auc = roc_auc_score(self.validation_Y[index], validation_prediction[index])
            test_roc_auc = roc_auc_score(self.test_Y[index], test_prediction[index])
            print(
                'ROC-AUC-{}-Train: {} ROC-AUC-{}-Validation: {} ROC-AUC-{}-Test: {}'.format(
                    output_name, round(train_roc_auc, 4),
                    output_name, round(validation_roc_auc, 4),
                    output_name, round(test_roc_auc, 4)
                )
            )

        return

    def on_batch_begin(self, batch, logs={}):
        return

    def on_batch_end(self, batch, logs={}):
        return


# 태그 생성
def add_er_icd_tags(df, icd_col="primary_icd_code", ver_col="primary_icd_version"):

    # 1) 코드 정규화
    def norm_code(x: str) -> str:
        if pd.isna(x): return ""
        return str(x).strip().upper().replace(".", "")

    code_norm = df[icd_col].astype(str).map(norm_code) if icd_col in df.columns else pd.Series("", index=df.index)

    # 2) 매핑 정의 
    MAP = {
        "tag_chest_pain": {
            "R072", "R0782", "R0789", "R079", "78650", "78651", "78652", "78659",
        },

        "tag_sepsis": {
            "A40", "A41", "A021", "A207", "A217", "A227", "A241", "A267", "A327", "A394",
            "A427", "A548", "B377", "B007", "O85", "P36", "T8144", "R652",
            "038", "78552", "99591", "99592", "77181", "99859",
        },

        "tag_depression": {
            "F320", "F321", "F322", "F323", "F324", "F325", "F3281", "F3289", "F329",
            "F330", "F331", "F332", "F333",
            "29620", "29621", "29622", "29623", "29624", "29625", "29626",
            "29630", "29631", "29632", "29633", "29634", "29635", "29636",
        },

        "tag_alcohol_intox": {
            "F10120", "F10121", "F10129", "F10920", "F10921", "F10929", "T5191XA",
            "30300", "30301", "30302", "30303",
            "2910", "2911", "2912", "2913", "2914", "2915", "2918", "2919",
        },

        "tag_alcohol_abuse": {
            "F1010", "F10120", "F10121", "F10122", "F10129",
            "F1014", "F10150", "F10159", "F10180", "F10188", "F1019",
            "30390", "30391", "30392", "30393",
            "30500", "30501", "30502", "30503",
        },

        "tag_hearing_loss": {
            "H900", "H901", "H902", "H903", "H904", "H905", "H906", "H907", "H908",
            "H910", "H911", "H912", "H913", "H918", "H919",
            "38900", "38901", "38902", "38903", "38904", "38905", "38906", "38907", "38908",
            "38910", "38911", "38912", "38914", "38918", "3892", "3897", "3898", "3899",
        },

        "tag_pneumonia": {
            "B012", "B250", "B59",
            "J120", "J121", "J122", "J123", "J128", "J129",
            "J13", "J14",
            "J150", "J151", "J152", "J153", "J154", "J155", "J156", "J157", "J158", "J159",
            "J160", "J168", "J17", "J180", "J181", "J182", "J188", "J189",
            "J851",
            "4800", "4801", "4802", "4803", "4808", "4809",
            "481",
            "4820", "4821", "4822", "4823", "4824", "4828", "4829",
            "4830", "4831", "4838",
            "4841", "4843", "4845", "4846", "4847", "4848",
            "485", "486",
        },

        "tag_dka": {
            "E101", "E1010", "E1011",
            "E111", "E1110", "E1111",
            "E131", "E1310", "E1311",
            "E141", "E1410", "E1411",
            "25010", "25011", "25012", "25013",
        },

        "tag_mi_acute": {
            "I2101", "I2102", "I2109", "I2111", "I2119", "I2121", "I2129", "I213", "I214", "I219",
            "I220", "I221", "I222", "I228", "I229", "I230", "I231", "I232", "I233", "I234", "I235", "I236", "I237", "I238", "I252",
            "4100", "41000", "41001", "41002",
            "4101", "41010", "41011", "41012",
            "4102", "41020", "41021", "41022",
            "4103", "41030", "41031", "41032",
            "4104", "41040", "41041", "41042",
            "4105", "41050", "41051", "41052",
            "4106", "41060", "41061", "41062",
            "4107", "41070", "41071", "41072",
            "4108", "41080", "41081", "41082",
            "4109", "41090", "41091", "41092",
            "412",
        },

        "tag_shock_general": {
            "R570", "R571", "R578", "R579", "T794", "T780", "T782", "T805", "T882", "T886", "O751", "A483",
            "78550", "78551", "78559", "9584", "9950", "9994", "9954",
        },

        "tag_metabolic_acidosis": {
            "E872", "O903", "P190", "P740", "T794",
            "2762", "6694", "7755", "7756", "9585",
        },

        "tag_hyperkalemia": {
            "E875", "P7431", "P7432",
            "2767", "7756",
        },

        "tag_chf": {
            "I50", "428",
        },

        "tag_pulmonary_edema": {
            "J81", "J810", "J811", "J818",
            "514", "5184", "5185", "51882", "4281",
        },

        "tag_septic_shock": {
            "R572",  
            "78552", 
        },

        "tag_aki": {
            "N170", "N171", "N172", "N178", "N179", "O904", "O084", "T795",
            "5845", "5846", "5847", "5848", "5849",
        },

        "tag_chf_chronic": {
            "I5022", "I5032", "I5042", "42822", "42832", "42842",
        },

        "tag_hf_acute": {
            "I5021", "I5031", "I5041", "42821", "42831", "42841",
        },

        "tag_acidosis_unspecified": {
            "E8720", "2762",
        },
    }

    # 3) 태그 생성 
    for tag, exact_set in MAP.items():
        if tag in df.columns:
            df.drop(columns=[tag], inplace=True)
        df[tag] = code_norm.isin(exact_set).astype(int)

    return df


# 시간 변화에 따른 특징 생성 (바이탈 변화 계산)
def add_time_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    # 0) 시간 컬럼 파싱 
    if "first_vs_time" in df.columns and df["first_vs_time"].dtype == object:
        df["first_vs_time"] = pd.to_datetime(df["first_vs_time"], errors="coerce")
    if "near_vs_time" in df.columns and df["near_vs_time"].dtype == object:
        df["near_vs_time"] = pd.to_datetime(df["near_vs_time"], errors="coerce")
        
    # 시간 컬럼 없으면 스킵
    if "first_vs_time" not in df.columns or "near_vs_time" not in df.columns:
        return df  

    # 1) delta_time_hr 
    a, b = df["first_vs_time"], df["near_vs_time"]
    if np.issubdtype(a.dtype, np.datetime64) and np.issubdtype(b.dtype, np.datetime64):
        df["delta_time_hr"] = ((b - a).dt.total_seconds() / 3600.0).astype(float)
    else:
        a_num = pd.to_numeric(a, errors="coerce")
        b_num = pd.to_numeric(b, errors="coerce")
        df["delta_time_hr"] = (b_num - a_num).astype(float)

    df["delta_time_hr"] = df["delta_time_hr"].clip(lower=0.0).fillna(0.0)

    # 2) first_/near_ 쌍 탐색
    first_cols = [c for c in df.columns if c.endswith("_first")]
    pairs = []
    for fcol in first_cols:
        base = fcol[:-len("_first")]
        ncol = base + "_near"
        if ncol in df.columns:
            pairs.append((base, fcol, ncol))

    # 3) 변화량/변화율 생성 
    for base, fcol, ncol in pairs:
        dcol = f"delta_{base}"
        rcol = f"rate_{base}_per_hr"

        # 절대 변화량
        df[dcol] = pd.to_numeric(df[ncol], errors="coerce") - pd.to_numeric(df[fcol], errors="coerce")

        # 시간당 변화율 
        safe_dt = df["delta_time_hr"].where(df["delta_time_hr"] > 0, np.nan)
        rate = df[dcol] / safe_dt
        df[rcol] = rate.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        for c in (dcol, rcol):
            s = pd.to_numeric(df[c], errors="coerce")
            lo, hi = s.quantile(0.001), s.quantile(0.999)
            df[c] = s.clip(lo, hi).fillna(0.0)

    # 4) 임상 플래그(악화 신호)
    def _has(c): return c in df.columns
    def _mk_flag(name, cond): df[name] = cond.astype(int)

    if _has("delta_sbp"):   _mk_flag("flag_worse_hypotension_sbp", df["delta_sbp"] <= -20)
    if _has("delta_map"):   _mk_flag("flag_worse_hypotension_map", df["delta_map"] <= -10)
    if _has("delta_spo2"):  _mk_flag("flag_worse_spo2",            df["delta_spo2"] <= -3)
    if _has("delta_rr"):    _mk_flag("flag_worse_tachypnea",       df["delta_rr"]   >= 5)
    if _has("delta_hr"):    _mk_flag("flag_worse_tachycardia",     df["delta_hr"]   >= 20)
    if _has("delta_temp"):  _mk_flag("flag_worse_fever",           df["delta_temp"] >= 1.0)

    # 5) 측정 1회 → rate_* 0, flag_* 0
    zero_dt = (df["delta_time_hr"] <= 0)
    if zero_dt.any():
        rate_cols = [c for c in df.columns if c.startswith("rate_") and c.endswith("_per_hr")]
        flag_cols = [c for c in df.columns if c.startswith("flag_worse_")]
        if rate_cols: df.loc[zero_dt, rate_cols] = 0.0
        if flag_cols: df.loc[zero_dt, flag_cols] = 0

    return df


# 학습에 필요한 데이터 준비 
def data_preparation():

    base_csv = os.path.join("./", "medi_data.csv")
    df = pd.read_csv(base_csv, low_memory=False)
    
    # ICD 태깅
    df = add_er_icd_tags(df, icd_col="primary_icd_code", ver_col="primary_icd_version")
    
    # 시간 변화에 따른 특징 생성
    df = add_time_delta_features(df)

    # 멀티라벨 라벨 만들기
    has_cols = [c for c in df.columns if c.startswith("has_")]
    for c in has_cols:
        newc = "tag_" + c[len("has_"):]           
        df[newc] = (pd.to_numeric(df[c], errors="coerce").fillna(0.0) > 0).astype(int)

    tag_cols = sorted([c for c in df.columns if c.startswith("tag_")])

    # 라벨이 없으면 에러
    icu_col = "icu_transfer" if "icu_transfer" in df.columns else None
    hh_col  = "HH" if "HH" in df.columns else None
    if len(tag_cols) == 0 and (icu_col is None) and (hh_col is None):
        raise ValueError("라벨이 없습니다. has_* → tag_* 생성 또는 icu_transfer/HH가 필요합니다.")

    # 입력/제외 컬럼 정의
    drop_cols = set(tag_cols + has_cols + [
        "subject_id","hadm_id","ed_stay_id",
        "first_vs_time","near_vs_time","lab_charttime",
        "other_disease","hosp_primary_long_title",
        "primary_icd_code","primary_icd_version", 
    ])
    if icu_col: drop_cols.add(icu_col)
    if hh_col:  drop_cols.add(hh_col)

    # X 선택: *_z(표준화 수치) + 약물 투여 플래그 + 시간/추세 파생
    z_cols = [c for c in df.columns if c.endswith("_z")]
    drug_cols_all = ["norepinephrine","epinephrine","dopamine","dobutamine","phenylephrine","vasopressin","milrinone"]
    drug_cols = [c for c in drug_cols_all if c in df.columns]
    USE_DRUG_FLAGS = True
    candidate_X = z_cols + (drug_cols if USE_DRUG_FLAGS else [])

    delta_cols = [c for c in df.columns if c.startswith("delta_")]
    rate_cols  = [c for c in df.columns if c.startswith("rate_") and c.endswith("_per_hr")]
    flag_cols  = [c for c in df.columns if c.startswith("flag_worse_")]
    time_cols  = ["delta_time_hr"] if "delta_time_hr" in df.columns else []
    candidate_X += delta_cols + rate_cols + flag_cols + time_cols

    # 혹시 값이 없을 경우
    if len(candidate_X) == 0:
        candidate_X = [c for c in df.columns if c not in drop_cols and df[c].dtype != "object"]

    X = (df[candidate_X]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0))
    
    # 비수치 컬럼 제거
    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_cols:
        X = X.drop(columns=non_numeric_cols)

    # 타깃 구성: 멀티라벨(tag_*), + ICU 이진, + HH 회귀(마스크)
    y_list = [df[c].astype(int).values for c in tag_cols]
    output_names = tag_cols.copy()

    if icu_col:
        y_list.append(df[icu_col].astype(int).values)
        output_names.append(icu_col)

    def _make_class_weights(y):
        p = float(np.mean(y))
        if p <= 0 or p >= 1: 
            return np.ones_like(y, dtype=float)
        w_pos = 0.5 / p
        w_neg = 0.5 / (1 - p)
        return np.where(y==1, w_pos, w_neg)

    # 클래스 가중치로 기본 sample_weights 먼저 생성
    task_weights = [_make_class_weights(y) for y in y_list]         # 분류/ICU만 포함(회귀 제외)
    sample_weights = np.column_stack(task_weights)                  # shape: (N, len(output_names))

    # 가이드라인 vs ICD 합치도 기반 가중치 곱하기
    # 룰용 컬럼 매핑
    colmap_rules = _pick_raw_feature_columns(df)
    # 전체 행 룰 기반 0/1/None 태그 생성
    guide_rows = []
    for _, r in df.iterrows():
        guide_rows.append(_rule_bool_tags_for_row(r, colmap_rules))
    df_guide = pd.DataFrame(guide_rows, index=df.index)

    # 합치도 가중치 행렬
    agree_W = np.ones((len(df), len(output_names)), dtype=float)
    tag_index = {name: i for i, name in enumerate(output_names)}
    for t in [c for c in output_names if c.startswith("tag_")]:
        if t not in df.columns: 
            continue
        if t not in df_guide.columns: 
            continue

        g_raw  = df_guide[t]                               # 0/1/None
        g_num  = pd.to_numeric(g_raw, errors="coerce")
        g_safe = g_num.fillna(-1).astype(int).values       # -1 = 정보부족
        y_int  = df[t].astype(int).values                  # ICD 라벨

        w = np.ones(len(df), dtype=float)
        mismatch = (g_safe != y_int) & (g_safe != -1)      # 정보 있는 것만 비교
        w[mismatch] = 0.5                                  

        j = tag_index[t]
        agree_W[:, j] *= w

    sample_weights = sample_weights * agree_W             

    # HH(회귀) 추가
    if hh_col:
        y_hh_raw = pd.to_numeric(df[hh_col], errors="coerce").values
        # 회귀 타깃: 결측은 0으로 대체 후 log1p 스케일
        y_hh = np.log1p(np.nan_to_num(y_hh_raw, nan=0.0))
        y_list.append(y_hh)
        output_names.append("transfer_time")

        # 회귀 학습 마스크: (ICU 전원 케이스만) 또는 값이 있는 행
        if icu_col:
            mask_hh = (df[icu_col].astype(int).values == 1).astype(float)
        else:
            mask_hh = (~np.isnan(y_hh_raw)).astype(float)

        # 기존 분류/ICU 가중치 보존 + 회귀 마스크 열만 추가
        sample_weights = np.column_stack([sample_weights, mask_hh])

    # 멀티라벨 분할 — 분류 태스크만 사용해 계층 분할
    cls_idx = [i for i, n in enumerate(output_names) if n != "transfer_time"]
    Y_all_cls = np.column_stack([y_list[i].astype(int) for i in cls_idx])

    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, temp_idx = next(msss.split(X.values, Y_all_cls))

    # Train / Temp
    X_train, X_temp = X.iloc[train_idx], X.iloc[temp_idx]
    y_trains = [y[train_idx] for y in y_list]
    y_temps  = [y[temp_idx]  for y in y_list]
    SW_train, SW_temp = sample_weights[train_idx], sample_weights[temp_idx]

    # Temp → Valid / Test (50:50)
    Y_temp_cls = np.column_stack([y_temps[i].astype(int) for i in cls_idx])
    msss2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    valid_idx, test_idx = next(msss2.split(X_temp.values, Y_temp_cls))

    X_valid, X_test = X_temp.iloc[valid_idx], X_temp.iloc[test_idx]
    y_valids = [y[valid_idx] for y in y_temps]
    y_tests  = [y[test_idx]  for y in y_temps]
    SW_valid, SW_test = SW_temp[valid_idx], SW_temp[test_idx]

    # sample_weights 분리
    train_sw = [SW_train[:, i] for i in range(SW_train.shape[1])]
    valid_sw = [SW_valid[:, i] for i in range(SW_valid.shape[1])]
    test_sw  = [SW_test[:,  i] for i in range(SW_test.shape[1])]

    # 극단적으로 희소한 태그는 drop
    MIN_POS = 3
    keep_idx = []
    for i, name in enumerate(output_names):
        if name == 'transfer_time':   
            keep_idx.append(i)
            continue
        pos_tr = int(np.sum(y_trains[i]))
        pos_va = int(np.sum(y_valids[i]))
        if pos_tr >= MIN_POS and pos_va >= MIN_POS:
            keep_idx.append(i)
        else:
            print(f"[DROP TAG] {name}: train_pos={pos_tr}, valid_pos={pos_va}")

    # 필터 적용
    output_names = [output_names[i] for i in keep_idx]
    y_trains     = [y_trains[i]     for i in keep_idx]
    y_valids     = [y_valids[i]     for i in keep_idx]
    y_tests      = [y_tests[i]      for i in keep_idx]
    if train_sw is not None:
        train_sw = [train_sw[i] for i in keep_idx]
        valid_sw = [valid_sw[i] for i in keep_idx]
        test_sw  = [test_sw[i]  for i in keep_idx]

    # output_info: (units, name) — 분류(1, sigmoid) / 회귀(1, linear)
    output_info = [(1, name) for name in output_names]

    return (X_train, y_trains,
            X_valid, y_valids,
            X_test,  y_tests,
            output_info,
            (train_sw, valid_sw, test_sw),
            {"df_raw": df})
    

# 모델 학습
def main():
    tf.keras.backend.clear_session()

    # 데이터 가져오기
    train_data, train_label, validation_data, validation_label, test_data, test_label, output_info, sw_tuple, raw_ctx = data_preparation()
    sw_train, sw_valid, sw_test = sw_tuple
    num_features = train_data.shape[1]

    print('Training data shape = {}'.format(train_data.shape))
    print('Validation data shape = {}'.format(validation_data.shape))
    print('Test data shape = {}'.format(test_data.shape))

    # 입력층
    input_layer = Input(shape=(num_features,))

    # 동적 태스크 수
    num_tasks = len(output_info)

    print("num_tasks:", len(output_info), "names:", [n for _, n in output_info])

    if num_tasks == 0:
        raise RuntimeError("태스크가 0개입니다. data_preparation()에서 라벨 생성 확인 필요.")

    # MMoE
    MMOE_UNITS = 16
    mmoe_layers = MMoE(
        units=MMOE_UNITS,
        num_experts=8,
        num_tasks=num_tasks
    )(input_layer)

    if isinstance(mmoe_layers, (list, tuple)):
        mmoe_layers = list(mmoe_layers)
    else:
        mmoe_layers = [mmoe_layers]

    print("MMoE outputs shapes:", [t.shape for t in mmoe_layers])

    # task별 타워 + 출력층
    output_layers = []

    # 출력층: 질병/ICU는 sigmoid(1유닛), HH는 linear(1유닛)
    for i, task_layer in enumerate(mmoe_layers):
      units_i, name_i = output_info[i]

      # task별 attention 
      att_i = FeatureAttention(name=f"att_{name_i}")(input_layer)     

      # attention 요약을 작은 차원으로 압축해 결합 
      att_i_proj = Dense(16, activation='relu',
                        kernel_initializer=VarianceScaling(),
                        name=f"att_proj_{name_i}")(att_i)            

      # MMoE task 표현과 결합
      merged = Concatenate(name=f"concat_{name_i}")([task_layer, att_i_proj])

      tower_layer = Dense(
          units=8,
          activation='relu',
          kernel_initializer=VarianceScaling(),
          name=f"tower_{name_i}"
      )(merged)

      if name_i == 'transfer_time': # 회귀 task
          output_layer = Dense(
              units=1,
              name=name_i,
              activation='linear',
              kernel_initializer=VarianceScaling()
          )(tower_layer)
      else: # 분류 task(이진/멀티라벨)
          output_layer = Dense(
              units=1,
              name=name_i,
              activation='sigmoid', # multi-label
              kernel_initializer=VarianceScaling()
          )(tower_layer)

      output_layers.append(output_layer)

    # 모델 컴파일
    model = Model(inputs=[input_layer], outputs=output_layers)

    # 손실/지표를 task별 dict로 구성
    losses = {name: ('mse' if name=='transfer_time' else 'binary_crossentropy') for (_, name) in output_info}
    metrics = {name: ([] if name=='transfer_time' else [AUC(name='AUC')]) for (_, name) in output_info}
    loss_weights = {name: (0.2 if name == 'transfer_time' else 1.0)
                for (_, name) in output_info}

    adam_optimizer = Adam()
    model.compile(
        loss=losses,
        optimizer=adam_optimizer,
        metrics=metrics,
        loss_weights=loss_weights
    )

    # 모델 구조 출력
    model.summary()

    # 모델 학습
    if sw_train is not None:
        model.fit(
            x=train_data,
            y=train_label,
            sample_weight=sw_train,   # 리스트 형태로 전달
            validation_data=(validation_data, validation_label),
            epochs=100,
            batch_size=256
        )
    else:
        model.fit(
            x=train_data,
            y=train_label,
            validation_data=(validation_data, validation_label),
            epochs=100,
            batch_size=256
        )


    task_names = [name for _, name in output_info]


    #########################################################################################

    # 검증셋으로 각 task 최적 threshold 찾기 (F1 최대)
    pred_valid = model.predict(validation_data, batch_size=1024)
    best_thr = {}

    for i, name in enumerate(task_names):
        if name == "transfer_time":
            continue  # 회귀는 threshold 불필요
        yv = validation_label[i].ravel()
        pv = pred_valid[i].ravel()
        p, r, t = precision_recall_curve(yv, pv)
        f1 = (2*p*r)/(p+r+1e-9)
        thr = 0.5 if len(t) == 0 else t[np.argmax(f1)]
        best_thr[name] = float(thr)


    # 테스트셋 성능 지표
    pred_test = model.predict(test_data, batch_size=1024)

    print("\n=== Test metrics ===")

    for i, name in enumerate(task_names):

        pt = pred_test[i].ravel()

        if name == "transfer_time":

            # ICU 간 케이스만 회귀 평가 
            if "icu_transfer" in task_names:
                icu_idx = task_names.index("icu_transfer")
                icu_mask = (test_label[icu_idx].ravel() == 1)
            else:
                icu_mask = np.ones_like(pt, dtype=bool)

            yt = test_label[i].ravel()
            yt_hours = np.expm1(yt)           
            pt_hours = np.expm1(pt)

            if icu_mask.sum() > 0:
                mae = mean_absolute_error(yt_hours[icu_mask], pt_hours[icu_mask])
                print(f"[{name}] MAE (hours) on ICU cases: {mae:.3f}  (N={icu_mask.sum()})")
            else:
                print(f"[{name}] No ICU cases in test set to evaluate.")
        else:
            yt = test_label[i].ravel()

            auroc = roc_auc_score(yt, pt) if len(np.unique(yt)) > 1 else float("nan")
            ap    = average_precision_score(yt, pt) if len(np.unique(yt)) > 1 else float("nan")
            thr   = best_thr.get(name, 0.5)
            yhat  = (pt >= thr).astype(int)

            tn, fp, fn, tp = confusion_matrix(yt, yhat).ravel()

            prec = tp / (tp + fp + 1e-9)
            rec  = tp / (tp + fn + 1e-9)

            print(f"[{name}] AUROC={auroc:.3f}  AP={ap:.3f}  thr={thr:.3f}  "
                  f"Prec={prec:.3f}  Rec={rec:.3f}  (TP={tp}, FP={fp}, FN={fn}, TN={tn})")

    # 샘플 환자 예측 보기 (테스트 상위 5명)
    n_show = 5
    X_show = test_data.iloc[:n_show]
    pred_show = model.predict(X_show, batch_size=32)

    # 분류 확률 표
    rows = []

    for i in range(n_show):
        row = {"row_idx": int(X_show.index[i])}

        for j, name in enumerate(task_names):

            if name == "transfer_time":
                continue

            row[name] = float(pred_show[j][i, 0])

        rows.append(row)

    df_probs = pd.DataFrame(rows).set_index("row_idx").round(4)

    print("\n=== Sample classification probabilities (first 5 test rows) ===")
    print(df_probs.to_string())

    # ICU 확률 & 이송시간 함께 보기
    out = []
    icu_idx = task_names.index("icu_transfer") if "icu_transfer" in task_names else None
    tt_idx  = task_names.index("transfer_time") if "transfer_time" in task_names else None

    for i in range(n_show):
        item = {"row_idx": int(X_show.index[i])}

        if icu_idx is not None:
            item["icu_prob"] = float(pred_show[icu_idx][i, 0])

        if tt_idx is not None:
            item["transfer_time_hours_pred"] = float(np.expm1(pred_show[tt_idx][i, 0]))

        out.append(item)

    df_icu_tt = pd.DataFrame(out).set_index("row_idx").round(3)

    print("\n=== ICU prob & Predicted transfer time (hours) ===")
    print(df_icu_tt.to_string())
    


    # Guideline-based evidence for TOP disease 
    cls_task_idx = [i for i, name in enumerate(task_names) if name != "transfer_time"]
    raw_df = raw_ctx["df_raw"]
    colmap = _pick_raw_feature_columns(raw_df)

    print("\n=== Guideline-based evidence for TOP disease (multi-disease) ===")
    for i in range(n_show):
        ridx = int(X_show.index[i])

        prob_map = {task_names[j]: float(pred_show[j][i, 0]) for j in cls_task_idx}
        top_task, top_prob = max(prob_map.items(), key=lambda kv: kv[1])

        print(f"\n[Row {ridx}] Top task: {top_task}  (p={top_prob:.3f})")

        if ridx not in raw_df.index:
            print("  • 원시 DF에서 해당 행을 찾을 수 없습니다(인덱스 불일치).")
            continue

        row_raw = raw_df.loc[ridx]
        tt = top_task.lower()

        def _print_used(vals: Dict[str, Any]) -> str:
            out = []
            for k, v in vals.items():
                if v is None: out.append(f"{k}=?")
                elif isinstance(v, float) or isinstance(v, int): out.append(f"{k}={v:.3f}" if isinstance(v,float) else f"{k}={v}")
                else: out.append(f"{k}={v}")
            return ", ".join(out)

        if tt in {"tag_sepsis","sepsis","has_sepsis"}:
            flags, vals = sepsis_guideline_evidence_for_row(row_raw, colmap)
        elif tt in {"tag_septic_shock","septic_shock","tag_shock_septic"} or tt in {"tag_shock_general","shock_general","shock"}:
            flags, vals = septic_shock_guideline_evidence_for_row(row_raw, colmap)
        elif tt in {"tag_dka","dka"}:
            flags, vals = dka_guideline_evidence_for_row(row_raw, colmap)
        elif tt in {"tag_metabolic_acidosis","metabolic_acidosis","tag_acidosis","acidosis"}:
            flags, vals = meta_acid_guideline_evidence_for_row(row_raw, colmap)
        elif tt in {"tag_shock_general", "shock_general", "has_shock_general"}:
            flags, vals = shock_general_guideline_evidence_for_row(row_raw, colmap)
        else:
            print("  • 해당 질환에 대한 가이드라인 모듈이 아직 연결되지 않았습니다.")
            continue

        print(f"  • Raw used: {_print_used(vals)}")
        print("  • Applied criteria:")
        for tline in flags:
            print(f"    - {tline}")

# Attention Layer
class FeatureAttention(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.W = None
        self.b = None

    def build(self, input_shape):
        d_features = int(input_shape[-1])
        # 점수 e = tanh(x W + b), alpha = softmax(e), attended = x * alpha
        self.W = self.add_weight(
            name="W",
            shape=(d_features, d_features),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="b",
            shape=(d_features,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        e = tf.tanh(tf.linalg.matmul(x, self.W) + self.b)   
        alpha = tf.nn.softmax(e, axis=-1)                   
        return x * alpha                                    

    def compute_output_shape(self, input_shape):
        # 입력과 동일 shape 반환
        return input_shape

# ===========================================
# Shock (기타: 저혈량/심인성/폐쇄성/분포성) 근거 함수
# 공통 진단 축:
#  • SBP<90 또는 MAP<70
#  • 저관류 증거(의식저하, 차갑고 축축한 피부, 핍뇨/무뇨, Lactate 상승)
#  • SBP 감소량 > 40mmHg
#  • inotrope/vasopressor 필요(투여)
# ※ 데이터 가용성에 맞춰: 의식저하/피부징후는 미보유 → Lactate/UO로 저관류 근거를 평가
# ===========================================

def _pick_raw_feature_columns(df: pd.DataFrame) -> dict[str, Any]:
    """
    데이터셋 변수명 기준으로 가이드라인 평가에 필요한 컬럼 자동 매핑.
    """
    def _first(cands): 
        for c in cands:
            if c in df.columns: return c
        return None

    # 초기 바이탈 (first_)
    t_first = _first(["first_vs_time"])
    temp_first = _first(["first_temperature"])
    hr_first = _first(["first_heartrate"])
    rr_first = _first(["first_resprate"])
    spo2_first = _first(["first_o2sat"])
    sbp_first = _first(["first_sbp"])
    dbp_first = _first(["first_dbp"])
    map_first = _first(["first_map"])

    # 최근 바이탈 (near_)
    t_near = _first(["near_vs_time"])
    temp_near = _first(["near_temperature"])
    hr_near = _first(["near_heartrate"])
    rr_near = _first(["near_resprate"])
    spo2_near = _first(["near_o2sat"])
    sbp_near = _first(["near_sbp"])
    dbp_near = _first(["near_dbp"])
    map_near = _first(["near_map"])

    # 주요 검사 결과 (LAB)
    lab_time = _first(["lab_charttime"])
    lact = _first(["lactate"])
    glu = _first(["glucose"])
    ph = _first(["pH"])
    hco3 = _first(["bicarbonate"])
    agap = _first(["aniongap"])
    troponin = _first(["troponin"])
    wbc = _first(["wbc"])
    creat = _first(["creatinine"])
    k = _first(["potassium"])
    bnp = _first(["bnp"])
    uket = _first(["uketone"])
    bhb = _first(["hydroxybutyrate"])

    # 투여 약물 (바소프레서/강심제)
    vaso_candidates = [
        "norepinephrine","epinephrine","dopamine","dobutamine",
        "phenylephrine","vasopressin","milrinone"
    ]
    vaso_cols = [c for c in vaso_candidates if c in df.columns]

    return {
        # 초기 바이탈
        "Time_first": t_first, "Temp_first": temp_first, "HR_first": hr_first,
        "RR_first": rr_first, "SpO2_first": spo2_first,
        "SBP_first": sbp_first, "DBP_first": dbp_first, "MAP_first": map_first,
        # 최근 바이탈
        "Time_near": t_near, "Temp_near": temp_near, "HR_near": hr_near,
        "RR_near": rr_near, "SpO2_near": spo2_near,
        "SBP_near": sbp_near, "DBP_near": dbp_near, "MAP_near": map_near,
        # 검사 결과
        "Lab_time": lab_time, "Lactate": lact, "Glucose": glu, "pH": ph,
        "HCO3": hco3, "AnionGap": agap, "Troponin": troponin, "WBC": wbc,
        "Creatinine": creat, "K": k, "BNP": bnp, "Uketone": uket,
        "Hydroxybutyrate": bhb,
        # 약물
        "VasoCols": vaso_cols if vaso_cols else None,
    }

## util ##
def _get_float(row: pd.Series, col: Optional[str]) -> Optional[float]:
    
    if col is None or col not in row.index: return None
    try:
        v = float(row[col])
        if np.isnan(v): return None
        return v
    except Exception:
        return None
    
def _row_has_vasopressor(row: pd.Series, vaso_cols: Optional[List[str]]) -> Optional[int]:
    if not vaso_cols: return None
    any_seen = False
    any_pos = False
    for c in vaso_cols:
        if c not in row.index: continue
        any_seen = True
        val = row[c]
        # 숫자: >0 → 투여
        try:
            fv = float(val)
            if not np.isnan(fv) and fv > 0: any_pos = True; break
            continue
        except Exception:
            pass
        if isinstance(val, str) and val.strip().lower() in {"1","y","yes","true","t"}:
            any_pos = True; break
    if not any_seen: return None
    return 1 if any_pos else 0

def _row_yesno(row: pd.Series, col: Optional[str]) -> Optional[int]:
    if col is None or col not in row.index: return None
    v = row[col]
    try:
        fv = float(v)
        if not np.isnan(fv): return 1 if fv != 0 else 0
    except Exception:
        pass
    if isinstance(v, str) and v.strip() != "":
        s = v.strip().lower()
        if s in {"1","y","yes","true","t","positive","pos"}: return 1
        if s in {"0","n","no","false","f","negative","neg"}: return 0
    return None

def _parse_urine_ketone_level(v: Any) -> Optional[float]:
    """ '2+' → 2, 'trace'→0.5 등 느슨히 파싱 """
    if v is None: return None
    try:
        fv = float(v); 
        if not np.isnan(fv): return fv
    except Exception:
        pass
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"neg","negative","none"}: return 0.0
        if s in {"trace","tr"}: return 0.5
        m = re.match(r"(\d+)\s*\+?", s)
        if m: return float(m.group(1))
        if s in {"+","+1"}: return 1.0
        if s in {"++","+2","2+"}: return 2.0
        if s in {"+++","+3","3+"}: return 3.0
        if s in {"++++","+4","4+"}: return 4.0
    return None

def _compute_anion_gap(row: pd.Series, colmap: Dict[str, Any]) -> Optional[float]:
    na = _get_float(row, colmap.get("Na"))
    cl = _get_float(row, colmap.get("Cl"))
    hco3 = _get_float(row, colmap.get("HCO3"))
    if None in (na, cl, hco3): return None
    return na - (cl + hco3)

def _uo_mlkgh(row: pd.Series, colmap: Dict[str, Any]) -> Optional[float]:
    uo_direct = _get_float(row, colmap.get("UO_mLkg_h"))
    if uo_direct is not None: return uo_direct
    # mL/h 와 체중이 있으면 환산
    uo_h = _get_float(row, colmap.get("UO_mL_h"))
    wt = _get_float(row, colmap.get("Weight_kg"))
    if None in (uo_h, wt) or wt == 0: return None
    return uo_h / wt

def _sbp_drop_from_row(row: pd.Series, colmap: Dict[str, Any]) -> Optional[float]:
    """ SBP 감소량(+) = first_sbp - near_sbp. delta_sbp(near-first)가 있으면 -delta로 계산 """
    # delta_sbp가 있으면 사용(near - first)
    if "delta_sbp" in row.index:
        try:
            ds = float(row["delta_sbp"])
            if not np.isnan(ds):
                return -ds  # 감소량(+)
        except Exception:
            pass
    # 없으면 직접 계산
    sbp_near  = _get_float(row, colmap.get("SBP"))  
    sbp_first = _get_float(row, "first_sbp") if "first_sbp" in row.index else None
    if sbp_near is not None and sbp_first is not None:
        return sbp_first - sbp_near
    return None

# Shock General 
def shock_general_guideline_evidence_for_row(row: pd.Series, colmap: Dict[str, Any]) -> tuple[list[str], dict]:
    flags: list[str] = []
    vals: dict = {}

    # 값 수집
    sbp  = _get_float(row, colmap.get("SBP"))
    mapv = _get_float(row, colmap.get("MAP"))
    hr   = _get_float(row, colmap.get("HR"))
    hb   = _get_float(row, colmap.get("Hb"))  
    lact = _get_float(row, colmap.get("Lactate"))
    uok  = _uo_mlkgh(row, colmap)            
    vaso_any = _row_has_vasopressor(row, colmap.get("VasoCols")) 
    drop_sbp = _sbp_drop_from_row(row, colmap)

    vals.update({
        "SBP_mmHg": sbp, "MAP_mmHg": mapv, "HR_bpm": hr, "Hb_g/dL": hb,
        "Lactate_mmol_L": lact, "UO_mL/kg/h": uok,
        "SBP_drop_mmHg": drop_sbp,
        "Any_Inotrope_Vasopressor": (None if vaso_any is None else bool(vaso_any)),
    })

    flags.append("[Shock(기타)] 공통 기준: SBP<90 또는 MAP<70, 저관류 증거, SBP↓>40, inotrope/vasopressor 필요")

    # 개별 항목 판정 
    # 저혈압
    hypo = False
    if sbp is None and mapv is None:
        flags.append("• 저혈압: 불명 (SBP/MAP 없음)")
    else:
        hitems = []
        if sbp is not None:
            hitems.append(f"SBP={sbp:.0f}")
            if sbp < 90: hypo = True
        if mapv is not None:
            hitems.append(f"MAP={mapv:.0f}")
            if mapv < 70: hypo = True
        flags.append("• 저혈압: " + ("✓ " if hypo else "✗ ") + ", ".join(hitems))

    # SBP 급락 > 40
    big_drop = False
    if drop_sbp is None:
        flags.append("• SBP 감소량>40: 불명 (first/near 부족 또는 계산 불가)")
    else:
        big_drop = (drop_sbp > 40)
        flags.append(f"• SBP 감소량={drop_sbp:.0f} mmHg → " + ("✓ (>40)" if big_drop else "✗ (≤40)"))

    # 저관류 증거: Lactate>2 또는 UO<0.5 mL/kg/h
    hypoperfusion = False
    subnotes = []
    if lact is None:
        subnotes.append("Lactate 불명")
    else:
        subnotes.append(f"Lactate={lact:.2f}" + ("(>2)✓" if lact>2 else "(≤2)✗"))
        if lact > 2: hypoperfusion = True
    if uok is None:
        subnotes.append("UO 불명")
    else:
        subnotes.append(f"UO={uok:.2f} mL/kg/h" + ("(<0.5)✓" if uok<0.5 else "(≥0.5)✗"))
        if uok < 0.5: hypoperfusion = True
    flags.append("• 저관류 증거: " + ("✓ " if hypoperfusion else "✗ ") + "; ".join(subnotes))

    # 승압제/이노트로프 필요
    pressor = (vaso_any == 1)
    if vaso_any == 1:
        flags.append("• inotrope/vasopressor 사용: ✓ (any)")
    elif vaso_any == 0:
        flags.append("• inotrope/vasopressor 사용: ✗")
    else:
        flags.append("• inotrope/vasopressor 사용: 불명")

    # 보조: HR/Hb (참고만, 판정은 아님)
    if hr is not None:
        flags.append(f"• HR={hr:.0f} bpm (빈맥은 보조 소견)")
    if hb is not None:
        flags.append(f"• Hb={hb:.1f} g/dL (단독 해석 금지)")

    # 종합 판단(보수적)
    # Rule: (저혈압 OR SBP급락 OR 승압제)  AND  (저관류 증거)
    hemo_axis = (hypo or big_drop or pressor)
    if hemo_axis and hypoperfusion:
        flags.append("→ 쇼크 기준 충족 가능성 높음 (데이터 상).")
    elif hemo_axis and not hypoperfusion:
        flags.append("→ 저혈압/급락/승압제 근거는 있으나 저관류 증거 부족/미확인 → 가능성, 추가 평가 필요.")
    else:
        flags.append("→ 저혈압·SBP급락·승압제 근거 미흡 → 기준 미충족/정보 부족.")

    # 주의/권고 
    flags.append("[주의] 원인 규명 필요(초음파/혈액량 반응성/에코/CT). Hb 단독 해석 금지.")
    flags.append("※ 분류(저혈량/심인성/폐쇄성/분포성)는 추가 검사가 필수 — 초음파/에코/CT/PE 평가 등 임상 경로에 따르세요.")

    return flags, vals

# ===========================================
# Metabolic Acidosis (대사성 산증) 근거 함수
# 기준:
#  • pH < 7.35 AND HCO3 < 20 mmol/L
#  • AND (AG > 12 OR Lactate > 2 mmol/L)
#  • 보상평가: Winters 공식 pCO2 ≈ 1.5*HCO3 + 8 ± 2
# ===========================================

def _anion_gap_from_row(row: pd.Series, colmap: Dict[str, Any]) -> tuple[Optional[float], Optional[str]]:
    """
    우선순위: colmap['AnionGap'] 직접값 → (없으면) Na-Cl-HCO3로 계산(_compute_anion_gap)
    반환: (AG 값, 'direct'|'computed'|None)
    """
    ag_direct = _get_float(row, colmap.get("AnionGap"))
    if ag_direct is not None:
        return ag_direct, "direct"
    ag_calc = _compute_anion_gap(row, colmap)  # Na/Cl/HCO3 모두 있어야 계산됨
    return (ag_calc, "computed" if ag_calc is not None else None)

def _winters_expected_pco2(hco3: float) -> tuple[float, float, float]:
    center = 1.5 * hco3 + 8.0
    return center - 2.0, center, center + 2.0  # (low, center, high)

def meta_acid_guideline_evidence_for_row(row: pd.Series, colmap: Dict[str, Any]) -> tuple[list[str], dict]:
    flags: list[str] = []
    vals: dict = {}

    # 주요 값 추출
    ph   = _get_float(row, colmap.get("pH"))
    hco3 = _get_float(row, colmap.get("HCO3"))
    lact = _get_float(row, colmap.get("Lactate"))
    ag, ag_src = _anion_gap_from_row(row, colmap)

    vals.update({
        "pH": ph,
        "HCO3_mmol_L": hco3,
        "AnionGap_mmol_L": ag,
        "AnionGap_source": ag_src,
        "Lactate_mmol_L": lact,
    })

    flags.append("[Metabolic Acidosis] pH<7.35 & HCO3<20  AND  (AG>12 OR Lactate>2)")

    # 산증/중탄산 저하 확인
    acidemia = (ph is not None and ph < 7.35)
    low_hco3 = (hco3 is not None and hco3 < 20.0)

    if ph is None:
        flags.append("• pH: 불명")
    else:
        flags.append(f"• pH={ph:.2f} → " + ("✓ (<7.35)" if acidemia else "✗ (≥7.35)"))

    if hco3 is None:
        flags.append("• HCO₃⁻: 불명")
    else:
        flags.append(f"• HCO₃⁻={hco3:.1f} mmol/L → " + ("✓ (<20)" if low_hco3 else "✗ (≥20)"))

    # AG / Lactate
    ag_high = False
    if ag is None:
        flags.append("• AG: 불명 (Na/Cl/HCO₃⁻ 부족 또는 미제공)")
    else:
        ag_note = "직접값" if ag_src == "direct" else ("계산값" if ag_src == "computed" else "불명출처")
        ag_high = ag > 12.0
        flags.append(f"• AG={ag:.1f} mmol/L ({ag_note}) → " + ("✓ (>12)" if ag_high else "✗ (≤12)"))

    lact_high = False
    if lact is None:
        flags.append("• Lactate: 불명")
    else:
        lact_high = lact > 2.0
        flags.append(f"• Lactate={lact:.2f} mmol/L → " + ("✓ (>2)" if lact_high else "✗ (≤2)"))

    # Winters 보상 평가 (측정 pCO2 없으면 예상범위만 제시)
    if hco3 is not None:
        lo, cen, hi = _winters_expected_pco2(hco3)
        flags.append(f"[Winters] 예상 pCO₂ ≈ 1.5×HCO₃⁻+8 ±2 → {lo:.1f}–{hi:.1f} mmHg (중심 {cen:.1f})")
        # 측정 pCO2 시도
        pco2 = None
        for key in ("PaCO2","pCO2","pco2","PaCO2_arterial","arterial_pco2","paco2"):
            col = colmap.get(key)
            if col:
                pco2 = _get_float(row, col)
                if pco2 is not None: break
        if pco2 is not None:
            vals["PaCO2_mmHg"] = pco2
            if pco2 < lo:
                flags.append(f"• 측정 pCO₂={pco2:.1f} mmHg < {lo:.1f} → 과보상/동반 호흡성 알칼로시스 의심")
            elif pco2 > hi:
                flags.append(f"• 측정 pCO₂={pco2:.1f} mmHg > {hi:.1f} → 보상부족/동반 호흡성 산증 의심")
            else:
                flags.append(f"• 측정 pCO₂={pco2:.1f} mmHg → 보상 적절 범위 내")
        else:
            flags.append("• pCO₂ 미측정 → 보상 상태는 예상범위 참고(임상 확인 필요)")

    # 5) 최종 판정 로직
    base_met_acid = (acidemia and low_hco3)
    add_support   = (ag_high or lact_high)

    if base_met_acid and add_support:
        flags.append("→ 기준 충족 가능성 높음 (데이터 상).")
    else:
        lacking = []
        if not acidemia: lacking.append("pH<7.35")
        if not low_hco3: lacking.append("HCO₃⁻<20")
        if not (ag_high or lact_high):
            if ag is None and lact is None:
                lacking.append("AG/Lactate 정보")
            elif (ag is not None and not ag_high) and (lact is not None and not lact_high):
                lacking.append("AG>12 또는 Lactate>2")
            elif ag is None and (lact is not None and not lact_high):
                lacking.append("AG 값")
            elif lact is None and (ag is not None and not ag_high):
                lacking.append("Lactate 값")
        if base_met_acid and (ag is not None and ag <= 12.0) and (lact is not None and lact <= 2.0):
            flags.append("※ pH↓ & HCO₃⁻↓지만 AG 정상/젖산 정상 → 정상 AG 대사성 산증 가능(RTA, 설사 등) — 염소상승/요인 평가 권장.")
        flags.append("→ 근거 미충족/정보 부족: " + (", ".join(lacking) if lacking else "없음"))

    # 주의사항
    flags.append("[주의] DKA·패혈증·신부전 감별, 저산소/저체온 병발 시 예후 불량. 정확한 전해질·혈액가스 확인 권장.")

    return flags, vals

# Rule-based boolean tags 
def _rule_bool_tags_for_row(row: pd.Series, colmap: Dict[str, Any]) -> Dict[str, Optional[int]]:
    out: Dict[str, Optional[int]] = {}

    # Septic shock: Sepsis + MAP<70 + Vasopressor + Lactate>2
    mapv  = _get_float(row, colmap.get("MAP"))
    lact  = _get_float(row, colmap.get("Lactate"))
    vaso  = _row_has_vasopressor(row, colmap.get("VasoCols"))
    seps  = _label01_from_row(row, ["has_sepsis", "tag_sepsis"])
    if (mapv is not None) and (lact is not None) and (vaso is not None) and (seps is not None):
        out["tag_septic_shock"] = int((seps == 1) and (mapv < 70) and (vaso == 1) and (lact > 2))
    else:
        out["tag_septic_shock"] = None  # 정보 부족 → 가중치 중립

    # Metabolic acidosis: pH<7.35 & HCO3<20 AND (AG>12 OR Lactate>2)
    ph    = _get_float(row, colmap.get("pH"))
    hco3  = _get_float(row, colmap.get("HCO3"))
    lact2 = _get_float(row, colmap.get("Lactate"))
    ag, _ = _anion_gap_from_row(row, colmap)
    if (ph is not None) and (hco3 is not None) and (ag is not None or lact2 is not None):
        cond = (ph < 7.35) and (hco3 < 20.0) and ( (ag is not None and ag > 12.0) or (lact2 is not None and lact2 > 2.0) )
        out["tag_metabolic_acidosis"] = int(cond)
    else:
        out["tag_metabolic_acidosis"] = None

    # DKA (ADA 2025): (혈당≥200 or DM 병력) AND (β-HB≥3.0 or Uketone≥2+) AND (pH<7.30 or HCO3<18)
    glu_mgdl, _ = _glucose_mgdl_with_unit(row, colmap)
    bhb   = _get_float(row, colmap.get("BHB"))
    uket  = _urine_ketone_level(row, colmap)
    ph2   = _get_float(row, colmap.get("pH"))
    hco3b = _get_float(row, colmap.get("HCO3"))
    dm_hx = _diabetes_history_flag(row, colmap)
    have1 = ((glu_mgdl is not None) or (dm_hx is not None))
    have2 = ((bhb is not None) or (uket is not None))
    have3 = ((ph2 is not None) or (hco3b is not None))
    if have1 and have2 and have3:
        cond1 = (glu_mgdl is not None and glu_mgdl >= 200.0) or (dm_hx == 1)
        cond2 = (bhb is not None and bhb >= 3.0) or (uket is not None and uket >= 2.0)
        cond3 = (ph2 is not None and ph2 < 7.30) or (hco3b is not None and hco3b < 18.0)
        out["tag_dka"] = int(cond1 and cond2 and cond3)
    else:
        out["tag_dka"] = None

    # Shock (general): (저혈압 or SBP 급락>40 or 승압제) AND (저관류 증거: Lactate>2 or UO<0.5)
    sbp   = _get_float(row, colmap.get("SBP"))
    mapv2 = _get_float(row, colmap.get("MAP"))
    lact3 = _get_float(row, colmap.get("Lactate"))
    uok   = _uo_mlkgh(row, colmap)
    vaso2 = _row_has_vasopressor(row, colmap.get("VasoCols"))
    drop  = _sbp_drop_from_row(row, colmap)
    hemo_axis = ((sbp is not None and sbp < 90) or (mapv2 is not None and mapv2 < 70) or
                 (drop is not None and drop > 40) or (vaso2 == 1))
    hypoperf  = ((lact3 is not None and lact3 > 2) or (uok is not None and uok < 0.5))
    if ((sbp is not None) or (mapv2 is not None) or (drop is not None) or (vaso2 is not None)) and ((lact3 is not None) or (uok is not None)):
        out["tag_shock_general"] = int(hemo_axis and hypoperf)
    else:
        out["tag_shock_general"] = None

    return out


# ===========================================
# Septic Shock (패혈성 쇼크) 근거 함수
# - 기준: Sepsis + (적절 수액 후에도) MAP < 70 + Vasopressor 사용 + Lactate > 2
# - 반환: (flags: List[str], vals: Dict[str, Any])
# ===========================================

def _label01_from_row(row: pd.Series, keys: List[str]) -> Optional[int]:
    """ 여러 후보 라벨 컬럼 중 첫 유효값을 1/0/None으로 반환 """
    for k in keys:
        if k not in row.index:
            continue
        v = row[k]
        try:
            fv = float(v)
            if not np.isnan(fv):
                return 1 if fv > 0 else 0
        except Exception:
            pass
        if isinstance(v, str) and v.strip() != "":
            s = v.strip().lower()
            if s in {"1","y","yes","true","t","positive","pos"}: return 1
            if s in {"0","n","no","false","f","negative","neg"}: return 0
    return None

def septic_shock_guideline_evidence_for_row(row: pd.Series, colmap: Dict[str, Any]) -> tuple[list[str], dict]:
    """
    Septic Shock 근거 라인과 사용값 반환.
    사용 컬럼:
      - MAP: near_map → first_map 폴백 (colmap["MAP"])
      - Vasopressor any: (norepinephrine, epinephrine, dopamine, dobutamine, phenylephrine, vasopressin, milrinone)
      - Lactate: lactate
      - Sepsis: has_sepsis 또는 tag_sepsis 있으면 사용
    """
    flags: list[str] = []
    vals: dict = {}

    # 값 수집
    mapv = _get_float(row, colmap.get("MAP"))
    lact = _get_float(row, colmap.get("Lactate"))
    vaso_any = _row_has_vasopressor(row, colmap.get("VasoCols"))  
    sepsis_lbl = _label01_from_row(row, ["has_sepsis", "tag_sepsis"])

    vals.update({
        "MAP_mmHg": mapv,
        "Lactate": lact,
        "AnyVasopressor": (None if vaso_any is None else bool(vaso_any)),
        "Sepsis_label": (None if sepsis_lbl is None else bool(sepsis_lbl)),
    })

    # 각 기준 플래그
    # Sepsis
    if sepsis_lbl == 1:
        flags.append("Sepsis 진단/의심: ✓ (라벨/모델/임상 근거)")
    elif sepsis_lbl == 0:
        flags.append("Sepsis 진단/의심: ✗ (라벨에 따르면 아님)")
    else:
        flags.append("Sepsis 진단/의심: 불명 (라벨/모델 결과 필요)")

    # MAP < 70 mmHg (수액 후 지속 저혈압 가정 문구)
    if mapv is not None:
        if mapv < 70:
            flags.append(f"MAP={mapv:.0f} mmHg < 70 ✓ (수액 적정성 정보 없음→임상 판단 필요)")
        else:
            flags.append(f"MAP={mapv:.0f} mmHg ≥ 70 ✗ (수액 적정성 정보 없음)")
    else:
        flags.append("MAP: 불명 (측정값 없음)")

    # Vasopressor 사용
    if vaso_any == 1:
        flags.append("승압제 사용: ✓ (any)")
    elif vaso_any == 0:
        flags.append("승압제 사용: ✗")
    else:
        flags.append("승압제 사용: 불명")

    # Lactate > 2 mmol/L
    if lact is not None:
        flags.append(f"Lactate={lact:.2f} mmol/L → " + ("✓ (>2)" if lact > 2 else "✗ (≤2)"))
    else:
        flags.append("Lactate: 불명")

    # 진단 기준 요약 & 충족 여부 안내
    flags.append("[진단 기준 요약] Sepsis + (적절 수액 후에도) MAP<70 + 승압제 필요 + Lactate>2")

    cond_sepsis = (sepsis_lbl == 1)
    cond_map    = (mapv is not None and mapv < 70)
    cond_vaso   = (vaso_any == 1)
    cond_lact   = (lact is not None and lact > 2)

    if cond_sepsis and cond_map and cond_vaso and cond_lact:
        flags.append("→ 기준 충족 가능성 높음 (데이터 상).")
    else:
        lacking = []
        if sepsis_lbl is None or sepsis_lbl == 0: lacking.append("Sepsis")
        if mapv is None or not cond_map: lacking.append("MAP<70")
        if vaso_any is None or not cond_vaso: lacking.append("승압제")
        if lact is None or not cond_lact: lacking.append("Lactate>2")
        flags.append("→ 일부 미충족/정보 부족: " + (", ".join(lacking) if lacking else "없음"))

    # 주의사항
    flags.append("[주의] 저혈량성·심인성 쇼크와 감별 필요(체액반응성, 심장 기능, 초음파 평가 권장).")

    return flags, vals

# ===========================================
# DKA (당뇨성 케톤산증) — ADA 2025 근거 함수
# 기준(모두 충족):
#  1) 혈당 ≥ 200 mg/dL (11.1 mmol/L) 또는 기존 당뇨병 병력
#  2) β-HB ≥ 3.0 mmol/L 또는 소변 케톤 ≥ 2+
#  3) pH < 7.30 또는 HCO3- < 18 mmol/L
# ※ Anion gap은 필수 진단/해소 기준에서 제외(보조로 사용 가능)
# ===========================================

def _diabetes_history_flag(row: pd.Series, colmap: Dict[str, Any]) -> Optional[int]:
    """
    당뇨병 병력 후보 컬럼들에서 1/0/None 추출 (있으면 1 우선)
    데이터셋에 없을 가능성이 높아, 안전하게 None 허용.
    """
    cands = [
        (colmap.get("DM_history") if isinstance(colmap, dict) else None),
        "dm_history","diabetes_history","dm","t2dm","t1dm",
        "known_diabetes","has_dm","tag_diabetes"
    ]
    seen_zero = False
    for k in cands:
        if not k or k not in row.index:
            continue
        v = _row_yesno(row, k)
        if v is None:
            continue
        if v == 1:
            return 1
        if v == 0:
            seen_zero = True
    return 0 if seen_zero else None

def _glucose_mgdl_with_unit(row: pd.Series, colmap: Dict[str, Any]) -> tuple[Optional[float], Optional[str]]:
    """
    glucose 값이 mmol/L로 들어오면 mg/dL로 환산(×18).
    보수적 규칙: 값 ≤ 35이면 mmol/L로 간주.
    반환: (mg/dL 값, 단위설명)
    """
    g = _get_float(row, colmap.get("Glucose"))
    if g is None:
        return None, None
    if g <= 35.0:
        return g * 18.0, "mmol/L→mg/dL 환산(×18)"
    return g, "mg/dL"

def _urine_ketone_level(row: pd.Series, colmap: Dict[str, Any]) -> Optional[float]:
    """ 소변 케톤 정성값을 0,0.5,1,2,3,4 등 수치로 환산 """
    uk = row.get(colmap.get("Uketone")) if isinstance(colmap.get("Uketone"), str) and colmap.get("Uketone") in row.index else row.get("uketone", None)
    return _parse_urine_ketone_level(uk)

def dka_guideline_evidence_for_row(row: pd.Series, colmap: Dict[str, Any]) -> tuple[list[str], dict]:
    flags: list[str] = []
    vals: dict = {}

    #  주요 값들
    glu_mgdl, g_note = _glucose_mgdl_with_unit(row, colmap)
    bhb   = _get_float(row, colmap.get("BHB"))        
    uket  = _urine_ketone_level(row, colmap)        
    ph    = _get_float(row, colmap.get("pH"))
    hco3  = _get_float(row, colmap.get("HCO3"))
    dm_hx = _diabetes_history_flag(row, colmap)

    # (보조) AG
    ag_direct = _get_float(row, colmap.get("AnionGap"))
    ag = ag_direct if ag_direct is not None else _compute_anion_gap(row, colmap)

    vals.update({
        "Glucose_mg_dL": glu_mgdl, "Glucose_unit_note": g_note,
        "BHB_mmol_L": bhb,
        "UrineKetone_level": uket,  
        "pH": ph, "HCO3_mmol_L": hco3,
        "DM_history": (None if dm_hx is None else bool(dm_hx)),
        "AG_mmol_L": ag
    })

    flags.append("[DKA | ADA 2025] 모두 충족: (1) 혈당≥200mg/dL 또는 당뇨병 병력  (2) β-HB≥3.0 또는 소변 케톤≥2+  (3) pH<7.30 또는 HCO₃⁻<18")

    # 혈당 또는 병력
    cond1_glu = (glu_mgdl is not None and glu_mgdl >= 200.0)
    cond1_dm  = (dm_hx == 1)
    if glu_mgdl is None and dm_hx is None:
        flags.append("① 혈당/병력: 불명")
    else:
        gtxt = f"혈당={glu_mgdl:.0f} mg/dL" if glu_mgdl is not None else "혈당=불명"
        if g_note: gtxt += f" ({g_note})"
        dmtxt = "당뇨병 병력=있음" if cond1_dm else ("당뇨병 병력=없음" if dm_hx == 0 else "당뇨병 병력=불명")
        flags.append(f"① {gtxt}, {dmtxt} → " + ("✓" if (cond1_glu or cond1_dm) else "✗"))

    # 케톤증
    cond2_bhb = (bhb is not None and bhb >= 3.0)
    cond2_uk  = (uket is not None and uket >= 2.0)
    if bhb is None and uket is None:
        flags.append("② 케톤: 불명 (β-HB/소변 케톤 없음)")
    else:
        bhbtxt = (f"β-HB={bhb:.2f} mmol/L" if bhb is not None else "β-HB=불명")
        uktxt  = (f"Uketone={uket:.1f}+" if uket is not None else "Uketone=불명")
        flags.append(f"② {bhbtxt}, {uktxt} → " + ("✓" if (cond2_bhb or cond2_uk) else "✗"))

    #  산증
    cond3_acid = ((ph is not None and ph < 7.30) or (hco3 is not None and hco3 < 18.0))
    if ph is None and hco3 is None:
        flags.append("③ 산증: 불명 (pH/HCO₃⁻ 없음)")
    else:
        ptxt  = (f"pH={ph:.2f}" if ph is not None else "pH=불명")
        htxt  = (f"HCO₃⁻={hco3:.1f} mmol/L" if hco3 is not None else "HCO₃⁻=불명")
        flags.append(f"③ {ptxt}, {htxt} → " + ("✓" if cond3_acid else "✗"))

    # 보조: AG 
    if ag is None:
        flags.append("※ AG: 불명(보조 지표)")
    else:
        flags.append(f"※ AG={ag:.1f} mmol/L (보조 지표)")

    #  최종 종합
    if (cond1_glu or cond1_dm) and (cond2_bhb or cond2_uk) and cond3_acid:
        # 정상혈당성 DKA 안내
        if (glu_mgdl is not None and glu_mgdl < 200.0) or (glu_mgdl is None and cond1_dm):
            flags.append("→ 기준 충족: **정상혈당성 DKA 가능성** (SGLT2i/임신/금식 등 고려).")
        else:
            flags.append("→ 기준 충족: DKA 가능성 높음 (데이터 상).")
    else:
        lacking = []
        if not (cond1_glu or cond1_dm):
            lacking.append("혈당≥200 또는 당뇨병 병력")
        if not (cond2_bhb or cond2_uk):
            lacking.append("β-HB≥3.0 또는 Uketone≥2+")
        if not cond3_acid:
            lacking.append("pH<7.30 또는 HCO₃⁻<18")
        flags.append("→ 근거 미충족/정보 부족: " + ", ".join(lacking) if lacking else "→ 근거 미충족/정보 부족")

    # 주의사항
    flags.append("※ 혈당만으로 배제 금지 — **정상혈당성 DKA** 가능.")
    flags.append("※ 총 칼륨 결핍 흔함 — 인슐린 치료 중 **저칼륨 위험 주의 요망**.")
    return flags, vals

# 패혈증
# 데이터셋 전용 컬럼 매핑
def sepsis_pick_raw_feature_columns(df: pd.DataFrame) -> dict:
    vaso_cols = [c for c in [
        "norepinephrine","epinephrine","dopamine","dobutamine",
        "phenylephrine","vasopressin","milrinone"
    ] if c in df.columns]

    return {
        # Vital (near → first)
        "RR":   ["near_resprate","first_resprate"],
        "SBP":  ["near_sbp","first_sbp"],
        "MAP":  ["near_map","first_map"],
        "GCS":  None,  
        # Labs 
        "Lactate":   "lactate",
        "Platelet":  None,             
        "Bilirubin": None,
        "Cr_now":    "creatinine",
        "UO_mLkg_h": None,             
        "FiO2":      None,
        "PF_ratio":  None,
        # 승압제 묶음
        "VasoCols": vaso_cols if vaso_cols else None,
    }

# 유틸: colmap 키가 [list]면 순서대로 첫 유효값 사용 
def _get_from_map(row: pd.Series, colmap: Dict[str, Any], key: str) -> Optional[float]:
    spec = colmap.get(key)
    if spec is None:
        return None
    if isinstance(spec, (list, tuple)):
        for c in spec:
            v = _get_float(row, c)
            if v is not None:
                return v
        return None
    return _get_float(row, spec)

# PF ratio 산출 
def _pf_ratio_from_row(row: pd.Series, colmap: Dict[str, Any]) -> Optional[float]:
    pf = _get_from_map(row, colmap, "PF_ratio")
    if pf is not None:
        return pf
    pao2 = _get_from_map(row, colmap, "PaO2")
    fio2 = _get_from_map(row, colmap, "FiO2")
    if pao2 is None or fio2 is None:
        return None
    if 1.0 < fio2 <= 100.0:
        fio2 = fio2 / 100.0
    if fio2 <= 0:
        return None
    return pao2 / fio2

# qSOFA 
def _qsofa_summary(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, List[str], Dict[str, Any]]:
    rr  = _get_from_map(row, colmap, "RR")
    sbp = _get_from_map(row, colmap, "SBP")
    gcs = _get_from_map(row, colmap, "GCS")
    used = {"RR": rr, "SBP": sbp, "GCS": gcs}

    cnt = 0; flags = []
    if rr  is not None and rr  >= 22: cnt += 1; flags.append("RR≥22 ✓")
    else: flags.append("RR≥22 ✗" + ("" if rr is None else f" (RR={rr:.0f})"))

    if sbp is not None and sbp <= 100: cnt += 1; flags.append("SBP≤100 ✓")
    else: flags.append("SBP≤100 ✗" + ("" if sbp is None else f" (SBP={sbp:.0f})"))

    # GCS 미보유 시 미충족 처리
    if gcs is not None and gcs < 15: cnt += 1; flags.append("GCS<15 ✓")
    else: flags.append("GCS<15 ✗" + ("" if gcs is None else f" (GCS={gcs:.0f})"))

    return cnt, flags, used

# SOFA 
def _sofa2_respiratory(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, str, Dict[str, Any]]:
    pf = _pf_ratio_from_row(row, colmap)
    used = {"PF_ratio": pf}
    if pf is None:
        return 0, "Resp(0–2): PF 불명 → 0점", used
    score = 0
    if pf < 400: score = 1
    if pf < 300: score = 2
    return score, f"Resp(0–2): PF={pf:.0f} → {score}점", used

def _sofa2_coag(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, str, Dict[str, Any]]:
    pl = _get_from_map(row, colmap, "Platelet")
    used = {"Platelet_x10^3/uL": pl}
    if pl is None:
        return 0, "Coag(0–2): 혈소판 불명 → 0점", used
    score = 0
    if pl < 150: score = 1
    if pl < 100: score = 2
    return score, f"Coag(0–2): Platelet={pl:.0f}k → {score}점", used

def _sofa2_liver(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, str, Dict[str, Any]]:
    tb = _get_from_map(row, colmap, "Bilirubin")
    used = {"Bilirubin_mg/dL": tb}
    if tb is None:
        return 0, "Liver(0–2): Bilirubin 불명 → 0점", used
    score = 0
    if tb >= 1.2: score = 1
    if tb >= 2.0: score = 2
    return score, f"Liver(0–2): Bilirubin={tb:.2f} → {score}점", used

def _sofa2_cardio(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, str, Dict[str, Any]]:
    mapv = _get_from_map(row, colmap, "MAP")
    vaso_any = _row_has_vasopressor(row, colmap.get("VasoCols"))
    used = {"MAP_mmHg": mapv, "AnyVasopressor": (None if vaso_any is None else bool(vaso_any))}
    # 규칙: MAP<70 → 1점; 승압제 any → 2점(용량 미상 시 과대평가 방지를 위한 최소 필요점수로 2점 부여)
    score = 0; notes = []
    if mapv is not None and mapv < 70:
        score = max(score, 1); notes.append("MAP<70")
    if vaso_any == 1:
        score = 2; notes.append("승압제 사용(any) → 2점")
    if mapv is None and vaso_any is None:
        return 0, "Cardio(0–2): MAP/승압제 불명 → 0점", used
    return score, f"Cardio(0–2): {', '.join(notes) if notes else '정상'} → {score}점", used

def _sofa2_cns(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, str, Dict[str, Any]]:
    gcs = _get_from_map(row, colmap, "GCS")
    used = {"GCS": gcs}
    if gcs is None:
        return 0, "CNS(0–2): GCS 불명 → 0점", used
    score = 0
    if gcs <= 14: score = 1
    if gcs <= 12: score = 2
    return score, f"CNS(0–2): GCS={gcs:.0f} → {score}점", used

def _sofa2_renal(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, str, Dict[str, Any]]:
    cr  = _get_from_map(row, colmap, "Cr_now")
    uok = _uo_mlkgh(row, colmap)  
    used = {"Creatinine_mg/dL": cr, "UO_mL/kg/h": uok}
    if cr is not None:
        score = 0
        if cr >= 1.2: score = 1
        if cr >= 2.0: score = 2
        return score, f"Renal(0–2): Cr={cr:.2f} → {score}점", used
    if uok is not None and uok < 0.30:
        return 2, f"Renal(0–2): UO≈{uok:.2f} mL/kg/h (<0.30) → 2점", used
    return 0, "Renal(0–2): Cr/UO 불명 또는 경미 → 0점", used

def _sofa2_total_lower_bound(row: pd.Series, colmap: Dict[str, Any]) -> tuple[int, List[str], Dict[str, Any]]:
    comps = []
    used_all = {}
    for fn in (_sofa2_respiratory, _sofa2_coag, _sofa2_liver, _sofa2_cardio, _sofa2_cns, _sofa2_renal):
        s, expl, used = fn(row, colmap)
        comps.append((int(s), expl))
        used_all.update(used)
    total = int(sum(s for s, _ in comps))
    return total, [e for _, e in comps], used_all

# Sepsis 근거 생성 
def sepsis_guideline_evidence_for_row(row: pd.Series, colmap: Dict[str, Any]) -> tuple[List[str], Dict[str, Any]]:
    flags: List[str] = []
    vals: Dict[str, Any] = {}

    # qSOFA
    q_cnt, q_flags, q_used = _qsofa_summary(row, colmap)
    flags.append(f"[qSOFA] {q_cnt}/3 충족 → {'고위험' if q_cnt>=2 else '낮은 위험 가능'} (스크리닝)")
    for t in q_flags: flags.append(" - " + t)
    vals.update(q_used)

    # 보조: Lactate
    lact = _get_from_map(row, colmap, "Lactate")
    vals["Lactate_mmol_L"] = lact
    if lact is None:
        flags.append("[보조] Lactate: 불명 (정상이어도 배제 불가)")
    else:
        flags.append(f"[보조] Lactate={lact:.2f} mmol/L → " + (">2: 예후 불량 지표" if lact>2 else "≤2"))

    # SOFA 
    sofa2, sofa_expl, sofa_used = _sofa2_total_lower_bound(row, colmap)
    vals.update(sofa_used)
    flags.append(f"[SOFA(0–2 cap)] 합계 = {sofa2}점 (장기별 최대 2점, 기저 미상 시 0점 가정)")
    for e in sofa_expl: flags.append(" - " + e)

    # 판정 가이드
    flags.append("[판정 가이드] 확진은 '감염 + ΔSOFA≥2(기저 대비)' 필요. qSOFA는 보조.")
    if sofa2 >= 2:
        flags.append(" → (기저 0 가정 시) Δ≥2 충족 가능성 높음.")

    return flags, vals

if __name__ == '__main__':
    main()