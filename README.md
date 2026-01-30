🏪 Pharmacy Closure Risk Prediction

시계열 기반 약국 폐업 위험 예측 모델

1. 프로젝트 개요
본 프로젝트는 공공 행정데이터를 활용해
약국이 특정 시점을 기준으로 향후 12개월 이내 폐업할 확률을 예측하는
시계열 기반 머신러닝 모델을 구축하는 것을 목표로 한다.

약국은 단일 시점의 상태가 아닌
시간에 따라 변화하는 지역 생태계와 개별 점포 특성의 영향을 동시에 받는 사업체이기 때문에
이를 반영한 월 단위 시계열 예측 문제로 재정의하였다.

2. 문제 정의 (Problem Statement)
“현재 시점에서, 이 약국은 12개월 안에 폐업할 가능성이 얼마나 될까?”
예측 대상: 서울시 약국
예측 단위: 약국 × 월(snapshot)
예측 기간: snapshot 기준 향후 12개월
출력: 폐업 위험 확률 (binary classification)

3. 데이터 설명
   
3.1 원천 데이터
서울시 공공 인허가 행정 데이터
약국의 인허가, 폐업, 주소, 행정 갱신 이력 포함

3.2 시계열 재구성
각 약국을 월 단위 스냅샷 시계열 데이터로 확장
각 스냅샷 시점에 대해
-영업 중 여부
-과거 이력 기반 피처 생성

4. 라벨 정의 (Target)
label_close_12m = 1  
→ snapshot_month 기준 12개월 이내 폐업 발생

label_close_12m = 0  
→ 12개월 이상 영업 유지

미래 정보 누수를 방지하기 위해
라벨 생성 시점 이후의 정보는 철저히 배제

5. 피처 설계
5.1 지역 생태계 기반 피처 (Regional Signals)
지역(자치단체) 단위로 약국 생태계 변화를 요약한 시계열 피처

분류	설명
active_cnt	해당 월 지역 내 영업 중 약국 수
active_cnt_log	약국 수 로그 변환
pct_change_12m	12개월 전 대비 변화율
net_change_12m	12개월 순증감
trend_slope_12m / 24m	단·중기 약국 수 추세
rolling_mean_3m / 6m	단기 평균
rolling_std_6m	변동성
min_12m / max_12m	최근 1년 최저·최고치

= 지역 시장의 규모·방향성·불안정성을 정량화

5.2 개별 약국 피처 (Pharmacy-level Signals)
피처	설명
tenure_months	인허가 이후 업력(개월)
addr_len	주소 문자열 길이 (등록 품질 proxy)
has_phone	전화번호 존재 여부
is_reopened	재개업 이력 여부

= 같은 지역·같은 시점에서도 약국 간 차이를 학습하기 위한 신호

6. 라벨 누수(Leakage) 탐지 및 제거

최종수정시점, 데이터갱신구분 기반 피처가
폐업 이후에 갱신되는 미래 정보일 가능성 발견
해당 피처 포함 시 PR-AUC 급상승 발생
A/B 실험을 통해 누수 확정 후 제거
모델 성능보다 신뢰 가능한 예측 구조를 우선함

7. 모델링
모델: XGBoost (Binary Classification)
데이터 분할
-Train: 2005-01 ~ 2021-12
-Validation: 2022-01 이후
클래스 불균형 대응
scale_pos_weight 적용

9. 평가 지표
지표	결과
ROC-AUC	0.742
PR-AUC	0.046
Top 1% Precision	0.064
Top 5% Precision	0.060

= 희귀 이벤트(폐업) 예측에 적합한 지표 중심 평가

9. 주요 인사이트 (Feature Importance)
상위 중요 피처
-지역 내 약국 수 (active_cnt)
-약국 업력 (tenure_months)
-약국 수 변화율 (pct_change_12m)
-장·단기 감소 추세 (trend_slope)

= “지역 시장 축소 + 짧은 업력” 조합이 폐업 위험 증가

10. 프로젝트 구조
herbshop-closure-risk/
├── src/
│   ├── ingest/        # 원천 데이터 확인
│   ├── make_dataset/  # interim / labeled 데이터 생성
│   ├── features/      # 지역·약국 피처 생성
│   └── train/         # 학습 및 평가
├── data/              # (gitignore)
└── README.md

11. 활용 가능성
소상공인 폐업 위험 모니터링
상권 분석 / 정책 지원 대상 선정
일반적인 Business Churn / Risk Scoring 문제로 구조 재사용 가능
