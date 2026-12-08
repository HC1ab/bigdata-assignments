"""과제3: Titanic 특성 공학(Feature Engineering) 파이프라인 구현 및 성능 비교 실험

실행:  python fe_pipeline.py          (먼저 ../download_data.py 로 data/titanic.csv 준비)
출력:  outputs/figures/*.png, outputs/tables/*.csv, outputs/results.json

평가 방식
- 전체 891행을 학습 80% / 테스트 20%로 층화 분할 (random_state=42)
- 모든 비교 실험은 학습 데이터에서 층화 5-fold 교차검증(CV)으로 측정
- 최종 실험표(Base, Exp-1~3, Exp-Best)는 CV 점수 + 테스트 점수를 함께 기록
- 결측치 대체·인코딩·스케일링·변수 선택은 전부 sklearn Pipeline 안에서 fold마다 학습 데이터로만 fit
  (검증 데이터 정보가 전처리에 새어 들어가지 않음)
"""
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler,
                                   StandardScaler)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
TOP_N = 8  # 변수 선택에서 남길 상위 변수 수
BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "data" / "titanic.csv"
OUT = BASE_DIR / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for p in (FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

for font in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
    if any(font == f.name for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font=plt.rcParams["font.family"])

RAW_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
RAW_CAT = ["Sex", "Embarked"]
DER_NUM = ["FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
DER_CAT = ["Title", "AgeGroup"]
NUM_COLS = RAW_NUM + DER_NUM
CAT_COLS = RAW_CAT + DER_CAT
BASE_COLS = ["Pclass", "SibSp", "Parch", "Fare"]  # Base: 결측 없는 원본 수치형만

SCALERS = {"none": None, "standard": StandardScaler, "minmax": MinMaxScaler,
           "robust": RobustScaler}
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results = {}


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


# ---------------------------------------------------------------- STEP 01. 데이터 준비
def add_features(df):
    """파생 변수 6개 생성 (행 단위 계산이라 데이터 누수 없음)"""
    d = df.copy()
    title = d["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    d["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["FarePerPerson"] = d["Fare"] / d["FamilySize"]
    d["AgeGroup"] = pd.cut(d["Age"], bins=[0, 12, 18, 35, 60, 100],
                           labels=["Child", "Teen", "Adult", "Middle", "Senior"]).astype(object)
    d["HasCabin"] = d["Cabin"].notna().astype(int)
    return d


df_raw = pd.read_csv(DATA)
df = add_features(df_raw)
y = df["Survived"]
X = df.drop(columns=["Survived"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                    random_state=SEED)

columns_info = [
    ("PassengerId", "정수", "승객 번호 (식별자, 모델에서 제외)"),
    ("Survived", "0/1", "생존 여부 (타겟: 1 = 생존)"),
    ("Pclass", "1/2/3", "객실 등급 (1 = 1등석)"),
    ("Name", "문자열", "이름 (호칭 Title 추출에 사용)"),
    ("Sex", "범주형", "성별"),
    ("Age", "실수", "나이 (결측 있음)"),
    ("SibSp", "정수", "함께 탄 형제자매·배우자 수"),
    ("Parch", "정수", "함께 탄 부모·자녀 수"),
    ("Ticket", "문자열", "티켓 번호 (모델에서 제외)"),
    ("Fare", "실수", "운임"),
    ("Cabin", "문자열", "객실 번호 (결측 77% → HasCabin으로 변환)"),
    ("Embarked", "범주형", "승선 항구 (C/Q/S)"),
]
results["data"] = {
    "shape": list(df_raw.shape),
    "train_shape": list(X_train.shape),
    "test_shape": list(X_test.shape),
    "columns": columns_info,
    "dtypes": df_raw.dtypes.astype(str).to_dict(),
    "head": df_raw.head(5).astype(str).values.tolist(),
    "head_cols": list(df_raw.columns),
}
print("[STEP 01] shape:", df_raw.shape, "train:", X_train.shape, "test:", X_test.shape)

# ---------------------------------------------------------------- STEP 02. EDA
eda = {}
missing = df_raw.isna().mean().sort_values(ascending=False)
eda["missing_ratio"] = {k: round(float(v) * 100, 2) for k, v in missing.items() if v > 0}

outliers = {}
for col in ["Age", "Fare", "SibSp", "Parch"]:
    s = df_raw[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = int(((s < lo) | (s > hi)).sum())
    outliers[col] = {"q1": float(q1), "q3": float(q3), "lower": float(lo), "upper": float(hi),
                     "count": n, "ratio": round(n / len(s) * 100, 2), "max": float(s.max())}
eda["outliers"] = outliers
eda["target"] = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}
eda["target_ratio"] = round(float(y.mean()) * 100, 2)
eda["describe"] = df_raw[RAW_NUM].describe().round(2).to_dict()
for col in ["Sex", "Pclass", "Embarked", "Title", "FamilySize", "AgeGroup", "HasCabin"]:
    eda[f"survival_by_{col}"] = {str(k): round(float(v) * 100, 1)
                                 for k, v in df.groupby(col)["Survived"].mean().items()}
    eda[f"count_by_{col}"] = {str(k): int(v) for k, v in df[col].value_counts().items()}

corr_df = df[["Survived"] + RAW_NUM + DER_NUM].copy()
corr_df["Sex_male"] = (df["Sex"] == "male").astype(int)
corr = corr_df.corr()
eda["corr_with_target"] = corr["Survived"].drop("Survived").round(3).sort_values().to_dict()
results["eda"] = eda

# 시각화: 타겟 분포
fig, ax = plt.subplots(figsize=(4.5, 3.2))
sns.countplot(x=y.map({0: "사망(0)", 1: "생존(1)"}), ax=ax, palette=["#d95f5f", "#4c9a6a"])
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
ax.set_xlabel("")
ax.set_ylabel("인원")
ax.set_title("타겟(Survived) 분포")
save_fig("fig01_target.png")

# 결측치 비율
fig, ax = plt.subplots(figsize=(5, 2.6))
ms = pd.Series(eda["missing_ratio"])
sns.barplot(x=ms.values, y=ms.index, ax=ax, color="#5b7fbf")
for i, v in enumerate(ms.values):
    ax.text(v + 1, i, f"{v:.1f}%", va="center")
ax.set_xlim(0, 100)
ax.set_ylabel("")
ax.set_xlabel("결측 비율 (%)")
ax.set_title("컬럼별 결측치 비율")
save_fig("fig02_missing.png")

# Histogram
fig, axes = plt.subplots(1, 4, figsize=(13, 3))
for ax, col, bins in zip(axes, ["Age", "Fare", "SibSp", "Parch"], [30, 40, 9, 7]):
    sns.histplot(df_raw[col].dropna(), bins=bins, ax=ax, color="#5b7fbf")
    ax.set_title(f"{col} 분포")
save_fig("fig03_hist.png")

# Boxplot (생존 여부별)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, col in zip(axes, ["Age", "Fare", "FamilySize"]):
    sns.boxplot(x=df["Survived"], y=df[col], ax=ax, palette=["#d95f5f", "#4c9a6a"])
    ax.set_title(f"생존 여부별 {col}")
    ax.set_xlabel("Survived")
save_fig("fig04_box.png")

# Heatmap
fig, ax = plt.subplots(figsize=(8, 6.4))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 8})
ax.set_title("상관관계 (수치형 + 파생 + Sex_male)")
save_fig("fig05_heatmap.png")

# Countplot (범주형 × 생존)
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, col in zip(axes, ["Sex", "Pclass", "Embarked", "Title"]):
    sns.countplot(x=df[col], hue=df["Survived"], ax=ax, palette=["#d95f5f", "#4c9a6a"])
    ax.set_title(f"{col}별 생존")
    ax.legend(title="Survived", fontsize=8)
save_fig("fig06_countplots.png")

# 파생 변수별 생존율
fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
for ax, col in zip(axes, ["FamilySize", "AgeGroup", "HasCabin"]):
    order = ["Child", "Teen", "Adult", "Middle", "Senior"] if col == "AgeGroup" else None
    sns.barplot(x=df[col], y=df["Survived"], ax=ax, order=order, color="#4c9a6a", errorbar=None)
    ax.set_ylabel("생존율")
    ax.set_title(f"{col}별 생존율")
save_fig("fig07_derived.png")
print("[STEP 02] EDA done")


# ---------------------------------------------------------------- STEP 03. 파이프라인
def make_preprocessor(num_impute="median", encoding="onehot", scaler="standard",
                      num_cols=NUM_COLS, cat_cols=CAT_COLS):
    num_steps = []
    if num_impute:
        num_steps.append(("impute", SimpleImputer(strategy=num_impute)))
    if SCALERS.get(scaler):
        num_steps.append(("scale", SCALERS[scaler]()))
    transformers = [("num", Pipeline(num_steps) if num_steps else "passthrough", list(num_cols))]
    if cat_cols:
        enc = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if encoding == "onehot"
               else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("encode", enc)])
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def make_models():
    return {
        "LogReg": LogisticRegression(max_iter=3000, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                                 random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                   random_state=SEED, verbose=-1),
    }


def make_selector(n=TOP_N):
    return SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
                           max_features=n, threshold=-np.inf)


def build_pipe(model, select=False, **pre_kw):
    steps = [("pre", make_preprocessor(**pre_kw))]
    if select:
        steps.append(("select", make_selector()))
    steps.append(("model", model))
    return Pipeline(steps)


def cv_eval(pipe, Xd=None, yd=None):
    Xd = X_train if Xd is None else Xd
    yd = y_train if yd is None else yd
    r = cross_validate(pipe, Xd, yd, cv=CV, scoring=SCORING, return_train_score=True)
    out = {m: round(float(r[f"test_{m}"].mean()), 4) for m in SCORING}
    out["acc_std"] = round(float(r["test_accuracy"].std()), 4)
    out["train_acc"] = round(float(r["train_accuracy"].mean()), 4)
    out["gap"] = round(out["train_acc"] - out["accuracy"], 4)
    return out


def test_eval(pipe):
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    return {"accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, prob), 4)}, prob


def run_grid(name, configs, model_names=("LogReg", "RandomForest", "XGBoost", "LightGBM")):
    rows = []
    for label, kw in configs:
        kw = dict(kw)
        Xd, yd = kw.pop("data", (None, None))
        select = kw.pop("select", False)
        for mname in model_names:
            model = make_models()[mname]
            r = cv_eval(build_pipe(model, select=select, **kw), Xd, yd)
            rows.append({"setting": label, "model": mname, **r})
            print(f"  [{name}] {label:<22} {mname:<12} acc={r['accuracy']:.4f} "
                  f"f1={r['f1']:.4f} auc={r['roc_auc']:.4f} gap={r['gap']:.4f}")
    pd.DataFrame(rows).to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")
    results[name] = rows
    return rows


t0 = time.time()
print("[STEP 03-1] 결측치 처리 비교")
drop_mask = X_train[["Age", "Embarked"]].notna().all(axis=1)
run_grid("cmp_impute", [
    ("Mean", {"num_impute": "mean"}),
    ("Median", {"num_impute": "median"}),
    ("Most Frequent", {"num_impute": "most_frequent"}),
    ("Drop NA (행 삭제)", {"num_impute": None,
                         "data": (X_train[drop_mask], y_train[drop_mask])}),
])
results["dropna_rows"] = {"before": int(len(X_train)), "after": int(drop_mask.sum())}

print("[STEP 03-2] 인코딩 비교")
run_grid("cmp_encoding", [("One-Hot", {"encoding": "onehot"}),
                          ("Label(Ordinal)", {"encoding": "label"})])

print("[STEP 03-3] 스케일링 비교")
run_grid("cmp_scaling", [("None", {"scaler": "none"}), ("Standard", {"scaler": "standard"}),
                         ("MinMax", {"scaler": "minmax"}), ("Robust", {"scaler": "robust"})])

print("[STEP 03-4] 파생 변수 유무 비교")
run_grid("cmp_derived", [
    ("원본 변수만", {"num_cols": RAW_NUM, "cat_cols": RAW_CAT}),
    ("원본 + 파생 6개", {}),
])

# ---------------------------------------------------------------- STEP 04. 변수 선택
print("[STEP 04] 변수 선택")
pre = make_preprocessor()
Xt = pre.fit_transform(X_train, y_train)
feat_names = list(pre.get_feature_names_out())
rf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1).fit(Xt, y_train)
imp = pd.Series(rf.feature_importances_, index=feat_names).sort_values(ascending=False)
kbest = SelectKBest(mutual_info_classif, k=TOP_N).fit(Xt, y_train)
mi = pd.Series(kbest.scores_, index=feat_names).sort_values(ascending=False)
rfe = RFE(LogisticRegression(max_iter=3000, random_state=SEED), n_features_to_select=TOP_N).fit(Xt, y_train)
results["selection"] = {
    "n_features_total": len(feat_names),
    "rf_importance": imp.round(4).to_dict(),
    "rf_top": list(imp.index[:TOP_N]),
    "kbest_mi_top": list(mi.index[:TOP_N]),
    "rfe_lr_top": [f for f, keep in zip(feat_names, rfe.support_) if keep],
}

fig, ax = plt.subplots(figsize=(7, 6))
colors = ["#4c9a6a" if i < TOP_N else "#b9c4cf" for i in range(len(imp))]
sns.barplot(x=imp.values, y=imp.index, ax=ax, palette=colors)
ax.axhline(TOP_N - 0.5, color="#d95f5f", ls="--", lw=1)
ax.text(imp.values.max() * 0.55, TOP_N - 0.9, f"상위 {TOP_N}개 선택", color="#d95f5f")
ax.set_title("Random Forest 변수 중요도 (One-Hot 후 전체 변수)")
ax.set_ylabel("")
ax.set_xlabel("중요도 (평균 불순도 감소)")
save_fig("fig08_importance.png")

# 상위 N개 수에 따른 CV 성능 곡선
curve = []
for n in [3, 5, 8, 12, 16, len(feat_names)]:
    for mname in ("LogReg", "RandomForest"):
        steps = [("pre", make_preprocessor())]
        if n < len(feat_names):
            steps.append(("select", make_selector(n)))
        steps.append(("model", make_models()[mname]))
        r = cv_eval(Pipeline(steps))
        curve.append({"n": n, "model": mname, **r})
results["selection_curve"] = curve
cdf = pd.DataFrame(curve)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, metric, title in zip(axes, ["accuracy", "gap"], ["CV 정확도", "과적합 갭 (train - CV)"]):
    sns.lineplot(data=cdf, x="n", y=metric, hue="model", marker="o", ax=ax)
    ax.set_xlabel("선택한 변수 수 (RF 중요도 상위 N)")
    ax.set_title(f"변수 수에 따른 {title}")
save_fig("fig09_selection_curve.png")

run_grid("cmp_selection", [("선택 전 (전체 변수)", {"select": False}),
                           (f"선택 후 (상위 {TOP_N}개)", {"select": True})])

# ---------------------------------------------------------------- STEP 05. 실험표 + 모델
print("[STEP 05] 실험 비교표")
EXPERIMENTS = [
    ("Base", "없음", "없음", "없음", "X",
     dict(num_impute=None, scaler="none", num_cols=BASE_COLS, cat_cols=[]), False),
    ("Exp-1", "Mean", "One-Hot", "Standard", "X",
     dict(num_impute="mean", encoding="onehot", scaler="standard"), False),
    ("Exp-2", "Median", "Label", "MinMax", "O",
     dict(num_impute="median", encoding="label", scaler="minmax"), True),
    ("Exp-3", "Most Frequent", "One-Hot", "Robust", "O",
     dict(num_impute="most_frequent", encoding="onehot", scaler="robust"), True),
]
exp_rows, roc_data = [], {}
for name, imp_s, enc_s, sc_s, fs_s, kw, select in EXPERIMENTS:
    for mname in ("LogReg", "RandomForest", "XGBoost", "LightGBM"):
        pipe = build_pipe(make_models()[mname], select=select, **kw)
        cvr = cv_eval(pipe)
        ter, prob = test_eval(pipe)
        exp_rows.append({"exp": name, "impute": imp_s, "encoding": enc_s, "scaling": sc_s,
                         "selection": fs_s, "model": mname,
                         **{f"cv_{k}": v for k, v in cvr.items()},
                         **{f"test_{k}": v for k, v in ter.items()}})
        print(f"  {name:<6} {mname:<12} CV acc={cvr['accuracy']:.4f} auc={cvr['roc_auc']:.4f} | "
              f"TEST acc={ter['accuracy']:.4f} f1={ter['f1']:.4f} auc={ter['roc_auc']:.4f}")
results["experiments"] = exp_rows
pd.DataFrame(exp_rows).to_csv(TAB / "experiments.csv", index=False, encoding="utf-8-sig")

edf = pd.DataFrame(exp_rows)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, metric, title in zip(axes, ["cv_accuracy", "cv_roc_auc"], ["CV 정확도", "CV ROC-AUC"]):
    sns.barplot(data=edf, x="exp", y=metric, hue="model", ax=ax)
    ax.set_ylim(0.6, 0.95)
    ax.set_title(f"실험별 {title}")
    ax.set_xlabel("")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
save_fig("fig10_experiments.png")

# 스케일링 영향 (모델별)
sdf = pd.DataFrame(results["cmp_scaling"])
fig, ax = plt.subplots(figsize=(7, 3.4))
sns.barplot(data=sdf, x="model", y="accuracy", hue="setting", ax=ax)
ax.set_ylim(0.75, 0.86)
ax.set_title("스케일링 방식별 CV 정확도 (모델별)")
ax.set_xlabel("")
ax.legend(fontsize=8, ncol=4)
save_fig("fig11_scaling.png")

# ---------------------------------------------------------------- 가산점: GridSearchCV
print("[BONUS] GridSearchCV")
grids = {
    "RandomForest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                     {"model__n_estimators": [200, 400], "model__max_depth": [4, 6, 8, None],
                      "model__min_samples_leaf": [1, 2, 4]}),
    "XGBoost": (XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
                {"model__n_estimators": [200, 400], "model__max_depth": [2, 3, 4, 5],
                 "model__learning_rate": [0.03, 0.1], "model__subsample": [0.8, 1.0]}),
    "LogReg": (LogisticRegression(max_iter=3000, random_state=SEED),
               {"model__C": [0.01, 0.1, 0.3, 1, 3, 10]}),
}
best_rows, best_pipes = [], {}
for mname, (model, grid) in grids.items():
    pipe = build_pipe(model, select=False, num_impute="median", encoding="onehot", scaler="standard")
    gs = GridSearchCV(pipe, grid, cv=CV, scoring="roc_auc", n_jobs=-1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    cvr = cv_eval(best)
    ter, prob = test_eval(best)
    roc_data[mname] = prob
    best_pipes[mname] = best
    best_rows.append({"model": mname, "best_params": {k.replace("model__", ""): v
                                                      for k, v in gs.best_params_.items()},
                      **{f"cv_{k}": v for k, v in cvr.items()},
                      **{f"test_{k}": v for k, v in ter.items()}})
    print(f"  {mname:<12} best={gs.best_params_} CV auc={cvr['roc_auc']:.4f} "
          f"TEST acc={ter['accuracy']:.4f} auc={ter['roc_auc']:.4f}")
results["gridsearch"] = best_rows

fig, ax = plt.subplots(figsize=(5, 4.2))
for mname, prob in roc_data.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax.plot(fpr, tpr, label=f"{mname} (AUC={roc_auc_score(y_test, prob):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("FPR (1 - 특이도)")
ax.set_ylabel("TPR (재현율)")
ax.set_title("테스트 ROC 곡선 (GridSearch 최적 모델)")
ax.legend(fontsize=8)
save_fig("fig12_roc.png")

# ---------------------------------------------------------------- 가산점: SHAP
print("[BONUS] SHAP")
xgb_best = best_pipes["XGBoost"]
pre_fit = xgb_best.named_steps["pre"]
Xte = pd.DataFrame(pre_fit.transform(X_test), columns=pre_fit.get_feature_names_out())
explainer = shap.TreeExplainer(xgb_best.named_steps["model"])
sv = explainer.shap_values(Xte)
plt.figure()
shap.summary_plot(sv, Xte, show=False, max_display=14, plot_size=(8, 5.5))
plt.title("SHAP 요약 (XGBoost, 테스트 데이터)")
save_fig("fig13_shap.png")
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=Xte.columns).sort_values(ascending=False)
results["shap_top"] = mean_abs.head(10).round(4).to_dict()

results["elapsed_sec"] = round(time.time() - t0, 1)
results["versions"] = {"python": __import__("sys").version.split()[0], "pandas": pd.__version__,
                       "sklearn": __import__("sklearn").__version__,
                       "xgboost": __import__("xgboost").__version__,
                       "lightgbm": __import__("lightgbm").__version__, "shap": shap.__version__}
with open(OUT / "results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=str)
print("done in", results["elapsed_sec"], "sec")
