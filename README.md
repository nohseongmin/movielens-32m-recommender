# 사용자 평가를 활용한 맞춤형 영화 추천

별점이 높은 영화가 모든 사람의 취향에 맞는 것은 아니다. 이 프로젝트는 사용자의 과거 별점으로 아직 평가하지 않은 영화 10편을 추천하고, 이후의 실제 고평가 기록으로 추천 순서를 검증한다. MovieLens 32M의 **2020~2023년 평가 기록 4,635,230건**을 사용했다. 리뷰 본문이나 감성 분석은 사용하지 않았으며, 영화 개봉 연도가 아니라 **평가 작성 시기**를 제한했다.

이웃 정보를 추가한 모델 B는 기본 모델 A보다 추천 NDCG가 높았다. NDCG@10(Normalized Discounted Cumulative Gain, 정규화된 할인 누적 이득)은 상위 10개 추천에서 고평가 영화를 앞순위에 둘수록 높은 값을 주며, 일반적인 분류 정확도와 구분한다. **인기순보다 낫다는 근거는 얻지 못했다.**

## 결과

2023년에 4점 이상 평가가 남아 있는 동일한 사용자 586명에게 각 방법의 Top 10을 비교했다.

| 방법 | 사용하는 정보 | NDCG@10 | Recall@10 |
|---|---|---:|---:|
| 인기순 | 관측 기간의 4점 이상 평가 수 | 0.0684 | 0.0464 |
| 기본 A | 사용자·영화 통계, 영화 장르 | 0.0497 | 0.0381 |
| 이웃 B | A의 정보 + 비슷한 사용자의 평가 | 0.0662 | 0.0454 |

사용자 단위 paired bootstrap 2,000회의 NDCG 차이 95% 구간은 B−A **[0.0097, 0.0237]**, B−인기순 **[−0.0123, 0.0083]**이었다. 개별 모델의 구간 겹침이 아니라 같은 사용자의 성능 차이를 비교했다. 원 수치는 [추천 지표](results/test_ranking_metrics.csv)와 [불확실성](results/ranking_uncertainty.csv)에 있다.

![전체 후보 Top 10 추천의 NDCG와 Recall 및 사용자 부트스트랩 95% 구간](results/figures/ranking_metrics.png)

세 대표 사례의 Top 10은 [익명 추천 사례](results/recommendation_examples.csv)에 있다. Case 1~3은 과거 이력의 25%·50%·75% 위치로 사전 선택했으며 결과를 보고 바꾸지 않았다. `confirmed_positive`는 미래 4점 이상 확인, `confirmed_below4`는 미래 4점 미만 기록, `unobserved`는 미래 평가 기록 없음이다. 사례는 전체 성능을 대신하는 증거가 아니다.

## 실험 설계

| 구간, UTC | 역할 | 규모 |
|---|---|---:|
| 2020~2021년 | 통계·이웃·후보 영화·인기도 관측 | 평점 2,928,071건 |
| 2022년 상반기 | 랜덤 포레스트 학습 | 평점 124,234건 |
| 2022년 하반기 | 깊이 선택 | 분류 평점 85,973건 / 추천 평가 535명 |
| 2023년 1월 이후 마지막 기록까지 | 최종 추천 평가 | 586명 |

관측 이력이 20건 이상인 18,434명 중 시드 42로 3,000명을 먼저 추출했다. 이 추출에는 미래 평가를 사용하지 않았다. 테스트 기간에 높은 평가가 없던 2,414명은 평가 불가로 보고하며 추천 실패로 단정하지 않는다. 분류 보조 평가의 111,092행·3,516명은 추천 평가의 586명과 단위 및 대상이 다르다.

- **목표:** 4점 이상일 가능성을 추천 점수로 사용한다. 0.5~3.5점은 4점 미만으로 정의한다.
- **기본 A:** 사용자와 영화의 평가 수·평균, 영화 장르로 24개 특징을 사용한다.
- **이웃 B:** A에 이웃 가중 평점, 해당 영화의 이웃 평가 수, 이웃 근거 없음 표시를 더해 27개 특징을 사용한다. 이웃은 관측 고평가 집합의 Jaccard 유사도가 높은 최대 20명이며 자기 자신은 제외한다. 해당 영화의 이웃 평가가 없으면 관측 영화 평균으로 대체한다.
- **공정한 비교:** RF 나무 200개, 잎 최소 표본 5개, 분기 후보 특징 4개를 공통으로 적용한다. 깊이 5·10 중 검증 추천 NDCG@10으로 선택했고 두 모델 모두 5가 선택되었다. 테스트를 설정 선택에 쓰지 않았다.
- **전체 후보 순위:** 관측 시점의 54,500편 중 각 사용자가 이미 평가한 영화를 제외하고 나머지를 모두 점수화한다. 이미 평가한 영화 제외에는 2020년 이전의 전체 원본 이력도 포함한다. 음성 영화를 임의로 뽑아 후보를 줄이지 않는다.
- **평가 분모:** 후보 밖 미래 고평가도 Recall과 NDCG의 정답 분모에 포함한다. 후보 밖 영화만 높게 평가한 26명도 0점으로 남긴다. 미평가 영화는 실제 비선호로 단정하지 않는다.

상세 설정과 판단 근거는 [실험 설계](analysis/실험설계.md), 고정 값은 [experiment.json](analysis/experiment.json)에 있다. 관측 20건·고평가 4점·이웃 20명은 사전 설계값이며 최적이라고 검증한 값은 아니다.

## 결과 해석의 범위

추천 후보 중 이웃 평가 근거가 있는 비율은 사용자별 평균 **1.7470%**였다. 미래 고평가 10,070건 중 **2,385건(23.6842%)**은 고정된 후보 목록 밖에 있었다. 이 제약이 인기순과의 성능 차이를 일으켰는지는 별도 실험이 필요하다.

![검증 분류 F1의 순열 중요도](results/figures/permutation_importance.png)

위 중요도는 검증 **분류 F1**의 감소량이다. 추천 NDCG의 기여율이나 인과적 효과가 아니다. 2021년 말에 고정한 정보로 2023년 기록을 예측한 오프라인 실험이므로 신규 사용자·신규 영화, 다른 기간의 취향, 실제 추천 노출 이후 만족도를 입증하지 않는다. 부트스트랩도 고정된 분할과 모델에서 평가 사용자 구성의 변동만 나타낸다.

## 실행

Python 3.12에서 실행했다. 의존성은 당시 버전으로 고정했다. 아래 명령은 저장소 최상위 폴더에서 실행한다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s analysis -p test_contract.py -v
.\.venv\Scripts\python.exe analysis/execute_notebook.py --root .
```

macOS/Linux에서는 `.\.venv\Scripts\python.exe`를 `.venv/bin/python`으로 바꾼다. 노트북을 직접 실행할 때도 저장소 최상위 폴더를 작업 디렉터리로 사용한다. 다른 폴더에서 실행해야 한다면 `MOVIELENS32M_ROOT` 환경변수에 저장소 경로를 지정할 수 있다.

[실행 노트북](영화추천분석.ipynb)의 기본값은 `REBUILD = False`다. 이 모드에서는 공개된 집계 결과·익명 사례·그림과 합성 데이터 계약 테스트를 확인한다. **모델 바이너리를 포함하지 않으므로 기본 실행에서 실제 추천을 다시 계산하지 않는다.** 노트북의 출력은 이 실행 범위를 구분해 표시한다.

원자료부터 재현하려면 노트북을 `REBUILD = True`로 바꾸거나 아래 명령을 순서대로 실행한다.

```powershell
.\.venv\Scripts\python.exe analysis/fetch_data.py --config analysis/data_source.json --cache cache --results results
.\.venv\Scripts\python.exe analysis/profile_data.py --config analysis/data_source.json --cache cache --results results
.\.venv\Scripts\python.exe analysis/pipeline.py --root .
.\.venv\Scripts\python.exe analysis/finalize_outputs.py --root .
```

공식 ZIP은 238,950,008바이트(약 239MB), 압축을 푼 ratings.csv는 약 877MB다. 캐시·가상환경·모델 저장 공간이 추가로 필요하다. 본 분석 파이프라인은 로컬 Windows 환경에서 629.1초였으며 다운로드·설치·그림 정리 시간은 제외했다. 다른 환경의 실행 시간을 보장하는 수치는 아니다. 난수 시드를 고정했지만 라이브러리·운영체제 차이까지 동일 결과를 보장하지 않는다.

직접 재학습한 뒤에는 노트북에서 실제 추천을 다시 계산할 수 있다. `recommend(bundle, user_id)`는 관측 이력이 20건 이상인 기존 사용자에게 **2023-01-01 시점**의 추천을 반환한다. 지원 사용자 ID는 재실행으로 생성되는 `results/observation_user_stats.csv`에서 확인한다. 자신의 실행으로 만든 모델만 불러온다.

## 구성

| 경로 | 내용 |
|---|---|
| `analysis/fetch_data.py`, `profile_data.py` | 공식 자료 다운로드·체크섬 검증·최근 자료 집계 |
| `analysis/pipeline.py` | 관측 특징, 시간 분할, 학습·검증·테스트 |
| `analysis/recommender.py`, `metrics.py` | 이웃 특징, 전체 후보 추천, 평가·불확실성 |
| `analysis/test_contract.py` | 합성 데이터로 누출 방지·지표·순위 규칙 검사 |
| `analysis/finalize_outputs.py` | 재실행 결과 정리와 그림 생성 |
| `results/` | 검토한 집계 결과·익명 추천 사례·핵심 그림 |
| `영화추천분석.ipynb` | 결과 읽기와 선택적 전체 재현 |

공개 범위는 분석 코드·집계 결과·익명 추천 사례·그림·노트북이다. 사례는 과거 이력만으로 미리 선택한 세 사용자이며 공개 표에는 원본 사용자 ID·영화 ID·개별 평점·시각을 싣지 않았다. 원자료, 전체 사용자별 상세 결과, 모델 바이너리, 자격증명, 개인 식별 정보, 수업 자료와 제출 문서는 포함하지 않았다. `.gitignore`는 결과 파일도 허용 목록으로 관리하므로 재실행에서 생기는 개별 기록은 Git에 자동 포함되지 않는다.

## 자료 이용 조건과 출처

MovieLens 자료와 그 변환 결과의 사용·재배포에는 [GroupLens 공식 이용 조건](docs/MovieLens-32M-README.txt)이 적용된다. 연구 목적 이용, 출처 표시, 변환물을 포함한 동일 조건 재배포를 규정하며, 상업적·수익 목적 사용에는 GroupLens의 사전 허가가 필요하다. 이 저장소나 결과가 GroupLens 또는 미네소타 대학교의 보증을 받았다는 뜻은 아니다. 데이터 이용 조건과 이 저장소 코드의 권리는 별개이며, 코드에 별도의 오픈소스 라이선스를 부여하지 않았다.

- [MovieLens 32M 공식 README](https://files.grouplens.org/datasets/movielens/ml-32m-README.html)
- Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM TiiS, 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872)
- [scikit-learn RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

공식 README의 종료일은 2023-10-12이며 파일의 마지막 UTC 시각은 2023-10-13 02:29:07이다. 표기 차이의 원인을 추정하지 않았다. 자료 출처와 해시는 `results/provenance.json`에 기록되어 있다.

ChatGPT(Codex)를 설계 검토, 코드 작성·실행 검산, 결과 해석과 문서 작성에 활용했다. 수치와 결론은 저장된 실행 결과를 기준으로 정리했다.
