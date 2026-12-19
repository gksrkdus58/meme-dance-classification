# AI가 밈을 이해할 수 있을까?

BlazePose의 전신 관절 좌표로 **플로스, 강남스타일, L을 가져가**를 구분하는 프로젝트입니다. 골반 중심과 몸통 길이로 좌표를 정규화한 뒤, 30프레임 시퀀스를 Dropout MLP에 입력합니다. 밈의 문화적 의미가 아닌 춤 동작의 분류를 다룹니다.

## 1. 설치

프로젝트 폴더에서 실행합니다. Python 3.10을 기준으로 구성했습니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Conda를 쓰면 `conda env create -f environment.yml` 후 `conda activate ai_ml_final`로 설치할 수도 있습니다. `environment.yml`에는 관절 추출 관련 패키지도 포함되어 있습니다. 과거 기록에는 PyTorch 2.14.1이 적혀 있지만, 전체 패키지의 정확한 당시 버전은 확인되지 않아 requirements는 완전한 환경 잠금 파일이 아닙니다.

## 2. 재실행 순서 (p1_2 → p2 → p3 → p4)

원본 영상 없이, 포함된 관절 좌표(`data/raw_keypoints`, `data/test_keypoints`)부터 다시 실행할 수 있습니다.

```bash
python scripts/p1_2_post_processing.py     # 발 높이 보정 → data/processed (npy, Unity CSV)
python scripts/p2_create_dataset_added.py  # 영상 단위 분할 → 30프레임 시퀀스 (stride 15)
python scripts/p3_train_dropout_added.py   # 재학습 → checkpoints/best_dropout_added_retrained.pth
python scripts/p4_predict_final.py         # 데모 모델로 테스트 예측 + Unity CSV
```

p1_2와 p2를 다시 실행해도 포함된 `data/processed`, `data/dataset_added`와 같은 배열이 만들어지는 것을 확인했습니다. p3는 데모 체크포인트를 덮어쓰지 않고 별도 파일로 저장하며, p4는 항상 데모 모델(`checkpoints/best_dropout_added.pth`)을 사용합니다.

## 2-1. 저장된 모델로 테스트 및 Unity CSV 생성

```bash
python scripts/p4_predict_final.py
```

원본 영상 없이 포함된 `data/processed/test` 좌표와 `checkpoints/best_dropout_added.pth`로 실행합니다. 기존 `results/demo_final`과 `data/output/demo_final`의 결과를 다시 저장합니다.

관절 시각화까지 보려면 다음 중 하나를 실행하고 터미널에 표시되는 브라우저 주소를 엽니다.

```bash
python scripts/p4_predict_final.py --view floss
python scripts/p4_predict_final.py --view gangnam
python scripts/p4_predict_final.py --view take_1
```

Unity 재생용 CSV는 `data/output/demo_final/*_motion.csv`입니다. 30fps이며 열은 `frame, landmark, x, y, z, visibility`입니다. 이 저장소에는 Unity 프로젝트를 포함하지 않습니다.

## 3. 모델 버전과 결과

두 모델을 같은 실험 결과로 해석하지 않습니다. `best_dropout_added.pth`라는 파일명만으로 현재 포함된 trimmed 학습 결과와 연결하면 안 됩니다.

| 구분 | 체크포인트 | 결과와 대응 파일 |
| --- | --- | --- |
| 복원한 데모 모델 | `checkpoints/best_dropout_added.pth` | 기존 검증 시퀀스 39/53(73.6%), 추가 검증 영상 4/5(80.0%), 테스트 영상 2/3(66.7%) |
| 클립 정리 후 학습 모델 | `checkpoints/best_dropout_added_trimmed.pth` | 기존 검증 시퀀스 40/53(75.5%), `results/dropout_added` 기록과 대응 |

`results/dropout_added/best_mlp.pth`는 **trimmed 체크포인트와 동일한 파일**입니다. 데모 체크포인트와는 다릅니다. 따라서 75.5%를 데모 모델의 기존 검증 정확도로 적지 않습니다.

### 최종 데모의 테스트 결과

| 실제 행동 | 예측 행동 | 결과 |
| --- | --- | --- |
| 플로스 | 플로스 | 정답 |
| 강남스타일 | 강남스타일 | 정답 |
| L을 가져가 | 강남스타일 | 오답 |

영상 2/3(66.7%), 시퀀스 23/31(74.2%). 테스트 영상은 이미 확인한 3개를 재평가한 것이며, 미확인 새 테스트 결과로 해석하지 않습니다. 확률·혼동행렬은 `results/demo_final`에 있습니다.

### 추가 검증 비교

```bash
python scripts/p4_compare_validation.py
```

기존 검증 3개와 추가 검증 2개를 평가합니다. 데모 모델은 총 4/5 정답, 행동별 영상 정답률 평균 83.3%, 시퀀스 46/79 정답입니다. 이는 테스트 영상 3개의 평가와 별도입니다.

## 4. 재학습

포함된 학습 데이터로 재학습하려면 다음을 실행합니다.

```bash
python scripts/p3_train_dropout_added.py
```

출력은 `results/dropout_added_retrained`와 `checkpoints/best_dropout_added_retrained.pth`에 저장합니다. 기존 데모 체크포인트 및 과거 학습 기록을 유지하도록 저장 경로를 분리했습니다. 새 학습 결과를 데모에 자동으로 적용하지는 않습니다.

구조: Flatten(30×99) → Linear(128) → ReLU → Dropout(0.3) → Linear(64) → ReLU → Dropout(0.3) → Linear(3). Adam, 학습률 0.001, batch 16, 30 epoch, seed 42입니다. 학습 시 train 모드, 평가 시 eval 모드를 사용합니다. 운영체제와 라이브러리 버전에 따라 재학습 수치가 달라질 수 있습니다.

현재 보정 좌표에서 추가 데이터셋을 다시 만들려면 다음을 실행합니다. 저장된 `dataset_added`와 동일한 배열이 생성되는 것을 확인했습니다.

```bash
python scripts/p2_create_dataset_added.py
```

`data/dataset`과 `data/dataset_60`은 **과거 실험 시점의 고정 데이터**입니다. 당시와 현재의 클립 길이·영상 수가 달라 현재 `processed/train_val`에서 다시 만들면 같은 과거 데이터가 되지 않습니다. 과거 실험 비교에는 포함된 배열을 사용합니다. `p2_create_dataset_60.py`는 과거 클래스별 4개 영상 구성을 전제로 하므로 현재 구성에서 바로 재생성하는 명령으로 사용하지 않습니다.

`p1_2_post_processing.py`는 `data/processed`를 다시 쓰지만, 포함된 `raw_keypoints`가 이미 정리된 구간이라 같은 파일이 다시 만들어집니다. 최종 데모 확인에는 p1~p3 재실행이 필요하지 않습니다.

## 5. 데이터 구성

| 용도 | 영상 수 | 30프레임 시퀀스 수 |
| --- | ---: | ---: |
| 추가 학습 데이터 | 10 | 129 |
| 기존 검증 | 3 | 53 |
| 추가 검증 | 2 | 26 |
| 테스트 | 3 | 31 |

영상 단위로 나눈 뒤 시퀀스를 만들었습니다. 검증은 클래스별 지정 파일로 고정했습니다. 저장된 `split_manifest.json`에 출처와 구간이 있습니다. 동일 인물·장소·촬영 세션에서 생기는 유사성까지 배제했다고 주장하지는 않습니다. 학습 영상 추가와 일부 L 클립 정리가 함께 반영되어, 성능 변화가 영상 추가 하나만의 효과라고 단정하지 않습니다.

원본 영상과 제출용 MP4는 저장소에서 제외했습니다. 관절 NPZ, 보정 NPY/CSV, 학습 배열, 라벨, 모델, 결과는 포함되어 있어 저장된 좌표에서 평가 및 학습을 시작할 수 있습니다. 공개 영상 출처는 아래 표에 정리했습니다.

새 원본 영상에서 관절을 추출할 경우에만 아래 추가 패키지를 설치하고, 개인 작업 환경에 원본 영상을 준비합니다.

```bash
python -m pip install -r requirements-extraction.txt
python scripts/p1_create_raw_keypoints.py
```

### 공개 영상 출처 (YouTube Shorts 화면 녹화)

| 클래스 | 파일 | 채널 | 링크 |
| --- | --- | --- | --- |
| floss | 플로스1 | Bjorne Le Roux | https://www.youtube.com/shorts/l7m4wqH0UvA |
| floss | 플로스2 | Your Boy Xander | https://www.youtube.com/shorts/v3ao0cU45C0 |
| floss | 플로스3 | Saurabh Wavers Crew | https://www.youtube.com/shorts/UCtdy7F4xvg |
| gangnam | 강남스타일1 | Lara Studio | https://www.youtube.com/shorts/hN7Fn-xnVDs |
| gangnam | 강남스타일2 | 제이민 홈트(J홈트) | https://www.youtube.com/shorts/d1gEL94Z2Rc |
| gangnam | 강남스타일3(2) | officialpsy | https://www.youtube.com/shorts/52fgfXjW2rA |
| take_1 | L을 가져가1 | TRUE DANCESTUDIO | https://www.youtube.com/shorts/FQKf-ge5eZU |
| take_1 | L을 가져가2 | 댄싱꽥꽥 Dancing Duck | https://www.youtube.com/shorts/64SLUcS4fMw |
| take_1 | L을 가져가 복사본 | 화림(producer) | https://www.youtube.com/shorts/RjA9OxfG5nI |

나머지 학습 영상(플로스3 2, 강남스타일3·4, L을 가져가3 2)과 추가 검증·테스트 영상은 직접 촬영했습니다.

## 6. 폴더 안내

- `scripts/`: 전처리, 데이터셋 생성, 학습, 예측
- `utils/viser_test.py`: 브라우저 관절 재생
- `data/`: 원본 관절, 보정 좌표, 고정 학습 배열, Unity CSV
- `checkpoints/`: 실험별 체크포인트
- `results/`: 학습 기록, 예측 확률, 혼동행렬
- `MODEL_VERSIONS.json`: 모델과 평가 기록의 대응 관계

PyTorch 2.14.1 (CPU)에서 p1_2 → p2 → p3 → p4와 `p4_compare_validation.py`를 실행해 확인했습니다: 데모 모델 테스트 2/3·23/31, 추가 검증 4/5. p3 재학습은 기존 검증 40/53(75.5%)으로 trimmed 기록과 같았습니다(가중치 파일 자체는 환경에 따라 다를 수 있음).
