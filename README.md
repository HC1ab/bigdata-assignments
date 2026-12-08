# Big Data Analytics — Assignments 3 & 4

빅데이터분석 과제 3·4 소스코드. 데이터는 재배포 조건 때문에 저장소에 넣지 않았고, `download_data.py`로 내려받는다.

```bash
pip install -r requirements.txt
python download_data.py
```

## 과제3. 특성 공학(Feature Engineering) 파이프라인 구현 및 성능 비교 — `assignment3/`

- 데이터: Titanic (Kaggle "Titanic - Machine Learning from Disaster" train.csv, 891행, 생존 여부 이진 분류)
- 실행: `cd assignment3 && python fe_pipeline.py` (약 8분)
- 내용
  - EDA: 결측치 비율, IQR 이상치, Histogram / Boxplot / Heatmap / Countplot
  - 전처리 비교 (모두 `sklearn.Pipeline` + `ColumnTransformer` 안에서 fold마다 fit → 데이터 누수 없음)
    - 결측치: Mean / Median / Most Frequent / Drop NA
    - 인코딩: One-Hot / Label(Ordinal)
    - 스케일링: None / Standard / MinMax / Robust
    - 파생 변수 6개: Title, FamilySize, IsAlone, FarePerPerson, AgeGroup, HasCabin
  - 변수 선택: Random Forest 중요도 상위 N개(`SelectFromModel`), SelectKBest(상호정보량), RFE 비교
  - 모델: Logistic Regression, Random Forest, XGBoost, LightGBM
  - 평가: 층화 5-fold CV + 20% 홀드아웃 테스트, Accuracy / Precision / Recall / F1 / ROC-AUC
  - 실험표: Base, Exp-1 (Mean·One-Hot·Standard), Exp-2 (Median·Label·MinMax·FS), Exp-3 (Most Frequent·One-Hot·Robust·FS)
  - 가산점: Pipeline 객체, GridSearchCV, SHAP, 변수 중요도 시각화
- 출력: `outputs/figures/` (그림 13개), `outputs/tables/` (비교표 CSV), `outputs/results.json`

## 과제4. 스트리밍 알고리즘 구현 및 정확도·메모리 트레이드오프 분석 — `assignment4/`

- 데이터: MovieLens 1M `ratings.dat` (1,000,209건)를 한 줄씩 읽는 스트림으로 처리
- 실행: `cd assignment4 && python experiment.py` (약 10~15분)
- `sketches.py`: 표준 라이브러리만으로 직접 구현
  - **Bloom Filter**: 비트 배열 + 이중 해싱(Kirsch-Mitzenmacher), 최적 m·k 계산
  - **Count-Min Sketch**: d × w 카운터, 조회 = 최솟값, `for_error(ε, δ)` → w = ⌈e/ε⌉, d = ⌈ln(1/δ)⌉
  - **HyperLogLog**: 앞 b비트 = 레지스터 번호, ρ = 선행 0 개수 + 1, 조화 평균 추정 + 선형 카운팅 보정, 병합(merge)
- `experiment.py`: Ground Truth(set / dict)와 비교해 정확도·메모리(tracemalloc)·처리 시간 측정, 파라미터 비교 실험
  - Bloom: 비트 수(원소당 2~16비트), 해시 함수 개수 k
  - CMS: width w, depth d
  - HLL: 레지스터 수 m = 2^b (b = 4~16), 해시 시드 5개 반복
- 출력: `outputs/figures/` (그림 4개), `outputs/results.json`
