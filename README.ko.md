# PRESTO (ICRA 2025) 노트북 GPU 재현

[English](README.md)

**PRESTO**의 공개 사전학습 모델을 RTX 4060 노트북 GPU에서 평가하고, 저자가 공개한 결과와 비교하고, 논문의 아이디어가 코드 어디에 있는지 정리했습니다.

- 논문: M. Seo, Y. Cho, Y. Sung, P. Stone, Y. Zhu, B. Kim, *PRESTO: Fast Motion Planning Using Diffusion Models Based on Key-Configuration Environment Representation*, ICRA 2025 ([arXiv 2409.16012](https://arxiv.org/abs/2409.16012))
- 공식 코드: [kiwi-sherbet/PRESTO](https://github.com/kiwi-sherbet/PRESTO) · 데이터와 모델: [dmp2023/presto-data](https://huggingface.co/datasets/dmp2023/presto-data)
- 범위: 공개 체크포인트 `run-326`으로 **평가만** 했습니다. 다시 학습하지는 않았습니다.

## 결과 한눈에 보기

![레벨 2 성공률](results/level2_success.png)

| 레벨 2 (칸마다 물체 1개), 180문제 | 저자 (`ours`) | 내 결과 (RTX 4060 노트북) |
|---|---|---|
| **성공률, 확산 + 최적화 8단계** | **98.3%** | **98.3%** |
| 충돌 비율, 최적화 8단계 후 | 0.42% | 0.41% |
| 전체 시간, 최적화 8단계 후 | 1.62 s (A5000) | 1.80 s |
| 성공률, 확산만 | 51.1% | 33.9%, 34.4% (2회) |
| 충돌 비율, 확산만 | 16.3% | 16.7%, 16.9% |
| 관통 깊이, 확산만 | 0.027 m | 0.049 m, 0.052 m |

저자 숫자는 공식 데이터의 `eval/proc_presto.pkl`(`plot_benchmark.py`가 읽는 파일)에서 가져왔습니다. 두 열 모두 저자의 집계 방식(첫 문제는 GPU 예열이라 빼고 다음 180문제 평균)을 썼습니다. 원래 숫자는 [results/level2_summary.csv](results/level2_summary.csv)에 있습니다.

## 알게 된 것

1. **핵심 주장이 재현됩니다.** 확산 초안을 cuRobo 궤적 최적화의 시드로 쓰면 8단계 만에 98.3%에 도달합니다. 저자 파일에서 학습된 시드 없이 같은 8단계를 돌린 TrajOpt는 68.9%입니다.
2. **확산 모델만 쓴 성능은 보고된 값보다 낮게 나왔습니다.** 충돌하는 지점의 비율은 같지만(약 16~17%), 완전히 깨끗한 초안이 적고 관통이 더 깊습니다. 최적화 8단계가 이 차이를 흡수합니다.
3. **좋은 시드가 완벽할 필요는 없습니다.** 최적화기가 출발하기 좋은 지점이면 충분합니다.

## 확인하지 못한 점

| | 논문 | 코드·데이터 |
|---|---|---|
| 키 자세 수 | 1025 | 1038 (+ 시작·목표 자세 128차원씩 = 조건 벡터 1294차원) |
| 학습 손실 | 확산 1.0 + 충돌 0.05 + 부드러움 0.005 | 같은 계수 + 손끝 위치 손실 0.1 (`scripts/train.py:329`) |
| 키 자세 선택 (Algorithm 1) | 설명 있음 | 저장소에 없음. 데이터에 미리 계산돼 있음 |

- 공개된 `run-326`이 논문 그림의 `ours`와 같은 체크포인트인지 궁금합니다. 저자 파일에는 비슷한 변형도 있습니다(확산만 성공률: `ours_prim` 53.9%, `ours_iter` 57.8%, `ours_nocost` 41.7%).
- 추가된 손끝 위치 손실이 확산 초안의 질에 어떤 영향을 주는지 궁금합니다.

## 논문 → 코드 지도

줄 번호까지 정리한 전체 지도: [docs/code-map.ko.md](docs/code-map.ko.md)

| 아이디어 | 위치 |
|---|---|
| 키 자세 환경 표현 | `presto/src/presto/data/presto_shelf.py:425` (0/1로 변환), `:435` (시작·목표 자세 붙이기) |
| 학습에 플래닝 비용 넣기 | `presto/scripts/train.py:297` (충돌), `:323` (부드러움), `:353` (합계) |
| 확산 초안 → cuRobo TrajOpt | `presto/src/presto/diffusion/presto_pipeline.py:1087` (끝점 고정), `:1157` (`solve_batch_env(seed_traj=...)`) |
| 성공 판정 | `presto_pipeline.py:1218`: 초안 4개 중 하나라도 256개 지점 전부 충돌이 없으면 성공 |

## 설치 메모

Ubuntu 22.04, RTX 4060 Laptop 8GB, 드라이버 580, CUDA 12.8 툴킷, Python 3.9.25에서 확인했습니다. 공식 `requirements.txt`는 그대로 설치되지 않아서 아래처럼 바꿨습니다. PRESTO 코드는 수정하지 않았습니다.

| 문제 | 해결 |
|---|---|
| 다른 패키지를 설치하다 torch가 2.8로 올라감 | [constraints.txt](constraints.txt)로 고정 (`torch==2.1.2+cu121`, `numpy<2`, `setuptools<70`) |
| 최신 setuptools에 `pkg_resources`가 없어 cuRobo 빌드 실패 | `setuptools<70` |
| requirements의 `hydra`, `pickle` | `hydra-core` 설치. `pickle`은 표준 라이브러리. `tensorboard`도 필요 |
| pytorch3d 0.7.6은 미리 빌드된 파일이 없음 | `TORCH_CUDA_ARCH_LIST=8.9`로 소스 빌드 |
| Python 3.9.25에서 `importlib.resources.path`가 폴더를 못 엶 | 코드가 지원하는 `PRESTO_CFG_PATH` 환경 변수 사용 |

데이터는 `run-326/`과 `presto_cabinet_eval/`(약 0.4 GB)만 받았습니다. 전체 14.2 GB는 받지 않았습니다.

## 재현 방법

```bash
# ../PRESTO에 설치된 공식 저장소가 있다고 가정
PYTHON=/path/to/presto/venv/bin/python bash scripts/run_eval.sh obj-1-1 256 0   # 확산만
PYTHON=/path/to/presto/venv/bin/python bash scripts/run_eval.sh obj-1-1 256 8   # + 최적화 8단계
python scripts/paper_style.py runs/<tag>.pkl                                     # 저자 방식 집계
python scripts/authors_results.py proc_presto.pkl 1.0                            # 저자의 레벨 2 숫자
```

## 한계

- 레벨 2만 평가했습니다. 논문이 가장 큰 효과를 보고한 레벨 4(칸마다 물체 3~4개)는 돌리지 않았습니다.
- 확산만: 3회 실행(문제별 파일은 2회분만 남음). 최적화: 1회 실행.
- 시간은 다른 작업과 GPU를 함께 쓰는 노트북에서 측정했습니다. 확산만 쓸 때 실행마다 0.24~0.95초로 달라서 시간은 참고용입니다.
- Bi-RRT 기준선과 재학습은 하지 않았습니다.

## 왜 했나

제 연구 계획은 실제 로봇 팔에서 cuMotion(cuRobo 기반 궤적 최적화) 위에 학습한 반응 계층을 얹는 것입니다. PRESTO는 같은 최적화기 **앞**에 학습을 붙여 시드를 만듭니다. 제 계획은 **뒤**에 붙여 실행 중에 반응합니다. `presto_pipeline.py:1157`의 `seed_traj` 인자가 두 아이디어가 만나는 지점입니다.

> **LLM 사용 고지:** 설치 문제 해결, 평가 스크립트 작성, 노트북에서의 평가 실행, 코드 위치 찾기에 Claude(LLM)를 사용했습니다. 이 README의 모든 숫자는 결과 파일과 대조해 확인했습니다.
