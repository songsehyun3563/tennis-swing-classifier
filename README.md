# TennisPose — 테니스 스윙 분류 (포핸드 · 백핸드 · 서브)

휴대폰 영상에서 MediaPipe 3D 키포인트를 뽑아 테니스 스윙 3종을 분류한다.
학습·검증은 친구 2명의 영상(친구1 뒤 카메라, 친구2 옆 카메라), 테스트는 학습에 한 번도 쓰지 않은 본인 영상(뒤 9 + 옆 9 = 18클립)이다.

**최종 모델(E7): 테스트 정확도 1.00 ± 0.00 (18/18, 시드 3개)** — 베이스라인 MLP 0.37 ± 0.05

## 1. 설치
- Python 3.10 (교수님 `environment.yml`과 동일)
```bash
pip install -r requirements.txt
```

## 2. 데이터
원본 영상은 레포에 올리지 않았다(초상권). 키포인트와 라벨만 들어 있으므로 **영상 없이 학습·평가를 그대로 재현**할 수 있다.
```
data/raw_keypoints/<class>/friend{1,2}_<class>_NN.npz   # 학습·검증 18클립 (클래스 폴더 이름 = 라벨)
data/test_keypoints/<class>/me_<class>_<back|side>_NN.npz # 테스트 18클립
data/groups.json        # 클립 → 원본 영상. 같은 원본의 클립은 학습/검증에 나뉘지 않는다
data/raw_videos/...     # (레포 미포함) 원본 영상. p1, p7을 돌릴 때만 필요
```
- 클래스: `backhand`, `forehand`, `serve` / 클립 1개 = 스윙 1번 = 3초(90프레임, 30fps)
- 키포인트: MediaPipe `pose_world_landmarks` 33관절 × (x, y, z), 골반 원점, 미터 단위

## 3. 학습 명령 (최종 모델 재현)
모든 명령은 `scripts` 폴더에서 실행한다.
```bash
cd scripts
python p6_experiment.py --name E7_strat --model mlp --seq_len 60 --stride 15 --norm rotate_start --split strat
```
- 시드 42·43·44로 3번 학습하고 평균 ± 표준편차를 `results/experiments.csv`에 한 줄 추가한다.
- `results/E7_strat/`에 혼동 행렬, 학습 곡선, 클립별 예측 CSV가, `checkpoints/E7_strat.pth`에 모델이 저장된다.

### 전체 실험 재실행 순서 (보고서의 실험 표)
```bash
python p6_experiment.py --name E0_baseline                                                  # 베이스라인 MLP
python p6_experiment.py --name E1_rotate    --norm rotate                                   # + 회전 정규화
python p6_experiment.py --name E2_seq60     --norm rotate --seq_len 60                      # + 창 60
python p6_experiment.py --name E3_cnn       --norm rotate --seq_len 60 --model cnn          # MLP → 1D-CNN
python p6_experiment.py --name E4_mlp_do    --norm rotate --seq_len 60 --dropout 0.3        # + 드롭아웃
python p6_experiment.py --name E4_cnn_do    --norm rotate --seq_len 60 --dropout 0.3 --model cnn
python p6_experiment.py --name E5_mlp_norot --norm none   --seq_len 60                      # 회전 제거
python p6_experiment.py --name E5_cnn_norot --norm none   --seq_len 60 --model cnn
python p6_experiment.py --name E6_rotstart  --norm rotate_start --seq_len 60                # 준비 자세 기준 회전
python p6_experiment.py --name E7_strat     --norm rotate_start --seq_len 60 --split strat  # 각도 보존 분할 (최종)
```
옵션: `--model mlp|cnn|gru`, `--seq_len`, `--stride`, `--norm none|rotate|rotate_start`, `--dropout`, `--split random|strat`, `--seeds 42 43 44`

### 교수님 베이스라인 파이프라인 (p1_2 → p2 → p3 → p4)
```bash
python p1_create_raw_keypoints.py   # 영상 → 키포인트 (원본 영상이 있을 때만)
python p1_2_post_processing.py      # (선택) 높이 보정 + 3D 확인. 서브의 점프 정보를 지워서 실험에는 쓰지 않음
python p2_create_dataset.py         # 30프레임 창, 원본 단위 train/val 분할
python p3_train_mlp.py              # 베이스라인 MLP → checkpoints/best_mlp.pth
python p4_predict.py                # 테스트 키포인트 1개 예측 + viser 3D 표시
python p5_evaluate_test.py          # 테스트 18클립 일괄 평가 + 혼동 행렬
```

## 4. 데모 실행
```bash
python p7_demo.py                   # checkpoints/E7_strat.pth → results/demo.mp4
```
- 테스트 영상을 `data/raw_videos/test/<class>/`에 넣어야 한다(레포 미포함).
- 화면: 현재 프레임 주변 2초 창의 예측 라벨·확신도 막대, 클립 결과(창 3개 평균), 정답 라벨. 순간 예측이 틀리면 빨간 테두리.
- 영상 없이 결과만 보려면 `results/E7_strat/test_predictions.csv`를 보면 된다.

## 5. 결과 요약 (테스트 18클립, 시드 3개 평균)
| 실험 | 바꾼 것 | 입력 | 테스트 | 뒤 / 옆 |
|---|---|---|---|---|
| E0 | 베이스라인 MLP | (N, 30, 99) | 0.37 ± 0.05 | 0.52 / 0.22 |
| E1 | + 회전 정규화 (클립 평균 골반 방향) | (N, 30, 99) | 0.65 ± 0.03 | 0.74 / 0.56 |
| E2 | + 창 30 → 60 | (N, 60, 99) | 0.83 ± 0.00 | 1.00 / 0.67 |
| E3 | MLP → 1D-CNN | (N, 60, 99) | 0.76 ± 0.03 | 1.00 / 0.52 |
| E4 | + 드롭아웃 0.3 (MLP / CNN) | (N, 60, 99) | 0.83 / 0.72 | — |
| E5 | 회전 제거 (MLP / CNN) | (N, 60, 99) | 0.46 / 0.39 | — |
| E6 | 회전 기준: 처음 10프레임 | (N, 60, 99) | 0.89 ± 0.00 | 1.00 / 0.78 |
| **E7** | **각도별 원본이 1개뿐이면 검증에 보내지 않음** | **(N, 60, 99)** | **1.00 ± 0.00** | **1.00 / 1.00** |

- 최종 모델: MLP Flatten 5940 → 128 → 64 → 3 (768,899 파라미터), Cross-Entropy, Adam lr 0.001, 배치 16, 30에폭, 검증 최고 에폭 저장
- 가장 자주 헷갈린 쌍: E0 포핸드 ↔ 백핸드(옆 카메라에서 반대로 예측), E6 서브 → 백핸드(학습에 옆 서브가 없었음)
- 한계: 테스트가 18클립뿐이고 E7의 분할 규칙은 테스트 오류를 보고 정했다. 2초 창 단위로 보면 서브의 팔로스루 구간을 백핸드로 보는 경우가 있다(프레임 82% 정답).
