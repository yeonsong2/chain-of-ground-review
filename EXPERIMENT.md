# Reproduction Experiment Report

> Chain-of-Ground: Single-step vs Dual-step on TPanel-UI  
> Hardware: 8× NVIDIA A6000 (48 GB each)  
> Date: 2026-07-03

---

## 1. 목표

논문의 핵심 주장인 **"반복 정제(iterative refinement)가 GUI Grounding 정확도를 높인다"** 를 TPanel-UI 데이터셋에서 검증.

- **Single-step**: Qwen3-VL-32B 단독으로 좌표 예측
- **Dual-step**: UI-TARS-1.5-7B(Stage 1) → Qwen3-VL-32B(Stage 2) 파이프라인

---

## 2. 환경 구성

### 하드웨어

| 항목 | 내용 |
|------|------|
| GPU | 8× NVIDIA RTX A6000 (48 GB VRAM each, 총 384 GB) |
| CUDA 드라이버 | 575.57.08 (CUDA 12.9 지원) |
| OS | Linux 5.15 |

### 소프트웨어

| 패키지 | 버전 |
|--------|------|
| Python | 3.10 |
| PyTorch | 2.5.1+cu124 |
| transformers | 5.12.1 |
| accelerate | 최신 |
| Pillow | 최신 |

### 모델

| 역할 | 모델 | 파라미터 | 경로 |
|------|------|----------|------|
| Stage 1 (dual) | UI-TARS-1.5-7B | 7B | `/nas/home/lys0426/models/UI-TARS-1.5-7B` |
| Stage 1 (single) / Stage 2 | Qwen3-VL-32B-Instruct | 32B | `/nas/home/lys0426/models/Qwen3-VL-32B-Instruct` |

- 양자화 없이 bfloat16 로드 (`torch_dtype=torch.bfloat16`)
- `device_map="auto"` 로 8개 GPU에 자동 분산

### 데이터셋

| 항목 | 내용 |
|------|------|
| 데이터셋 | TPanel-UI |
| 총 샘플 수 | 420개 |
| 분류 | Touch Interaction 320개 + Physical Button 100개 |
| 이미지 수 | 84개 스크린샷 |
| 평가 기준 | 예측 좌표가 GT bbox 내에 있으면 정답 |

---

## 3. 실험 설계

### Single-step

```
[원본 이미지 + 자연어 명령]
        ↓
  Qwen3-VL-32B
        ↓
  예측 좌표 (x, y)
```

- Qwen3-VL의 `<tool_call>` 포맷에서 `coordinate` 파싱
- 좌표 범위: 0~1000 정규화 → 픽셀 좌표 변환

### Dual-step

```
[원본 이미지 + 자연어 명령]
        ↓
  UI-TARS-1.5-7B  (Stage 1)
        ↓
  초기 예측 좌표 (x₁, y₁)
        ↓
  [원본 이미지에 ● 마커 오버레이 + crop 생성]
        ↓
  Qwen3-VL-32B  (Stage 2)
        ↓
  정제된 좌표 (x₂, y₂)
```

- UI-TARS 출력: `Action: click(point='(x,y)')` 포맷 파싱
- Stage 2 입력: 마커 오버레이된 전체 이미지 + 초기 예측 주변 crop

---

## 4. 결과

### 전체 정확도

| 방법 | 정확도 | 정답 수 | 총 샘플 | 포맷 오류 |
|------|--------|---------|---------|-----------|
| Single-step (Qwen3-VL-32B) | **86.90%** | 365 | 420 | 0 |
| Dual-step (UI-TARS-7B → Qwen32B) | 78.57% | 330 | 420 | 0 |
| **차이** | **−8.33%p** | **−35** | — | — |

### 추론 속도

| 방법 | 샘플당 시간 | 전체 시간 |
|------|-------------|-----------|
| Single-step | ~10초 | ~70분 |
| Dual-step | ~6초* | ~47분 |

> *Dual-step이 더 빠른 이유: Stage 1(UI-TARS-7B)이 가벼워서 전체 평균이 낮아짐. 두 모델 모두 GPU에 올라와 있어 스왑 없음.

---

## 5. 분석

### 왜 Dual-step이 더 낮은가?

**1. Stage 1 모델 품질 차이**

UI-TARS-1.5-7B(7B)의 단독 ScreenSpot-Pro 성능은 42.0%인 반면, Qwen3-VL-32B는 61.4%. Stage 1의 초기 예측이 부정확하면 crop 영역에 정답 UI 요소가 포함되지 않을 수 있음.

```
[실제 사례]
Stage 1 예측: (173, 288)  ← 잘못된 영역
Stage 2 입력: 잘못된 crop + 마커
Stage 2 출력: (375, 624)  ← 역시 오답

GT bbox: [286, 241, 605, 500]  ← 정답 영역과 거리 있음
```

**2. 논문 설계와의 차이**

논문의 CoG는 **동일 모델**이 자기 수정하는 구조:
```
논문: Qwen32B → Qwen32B (ScreenSpot-Pro +4.4%p)
우리: UI-TARS-7B → Qwen32B (TPanel-UI −8.3%p)
```

약한 모델의 잘못된 시각 단서(visual cue)가 강한 모델을 혼란시킴.

**3. TPanel-UI에서의 Qwen32B 높은 기저 성능**

86.9%라는 높은 baseline은 산업용 제어 패널 이미지가 일반 소프트웨어 UI보다 단순하거나, Qwen32B의 능력이 이미 충분함을 시사. 개선의 여지가 작음.

### 논문 주장과의 관계

논문 표 (ScreenSpot-Pro Supplement) 확인:

| 조합 | Avg |
|------|-----|
| Qwen3-VL-32B (단일) | 61.4% |
| **Qwen32B → Qwen32B (Dual)** | **65.8%** (+4.4%p) |
| UI-TARS-7B (단일) | 42.0% |

논문에서도 강한 모델끼리 조합할 때 이점이 있음. 약한 7B 모델을 Stage 1으로 사용한 조합은 별도로 보고되지 않아, 우리 실험이 이 한계를 실증한 셈.

---

## 6. 재현 과정에서 발생한 이슈

| 이슈 | 원인 | 해결 |
|------|------|------|
| `vLLM` CUDA 버전 불일치 | vLLM 0.24.0이 CUDA 13.0 요구, 드라이버는 12.9 지원 | `transformers` 직접 사용 |
| `Qwen3VLForConditionalGeneration` 클래스 미탐지 | `AutoModelForVision2Seq`가 Qwen3-VL 미지원 | `AutoConfig`로 `model_type` 확인 후 수동 선택 |
| `libcudart.so.13 not found` | torchaudio가 CUDA 13 빌드로 설치됨 | `torchaudio==2.5.1+cu124` 재설치 |
| UI-TARS HuggingFace repo ID 오류 | `bytedance-research/UI-TARS-1.5-7B` 없음 | `ByteDance-Seed/UI-TARS-1.5-7B` 로 수정 |
| 이미지 RGBA 저장 오류 | JPEG는 알파 채널 미지원 | `.convert("RGB")` 후 저장 |

---

## 7. 재현 방법

```bash
# 1. 데이터셋 다운로드
python download_dataset.py

# 2. 모델 다운로드 (HuggingFace 토큰 필요)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-VL-32B-Instruct', local_dir='./models/Qwen3-VL-32B-Instruct')
snapshot_download('ByteDance-Seed/UI-TARS-1.5-7B', local_dir='./models/UI-TARS-1.5-7B')
"

# 3. 평가 실행
bash run_eval.sh
```

결과는 `results/single_step.json` 및 `results/dual_step.json` 에 저장됨.

---

## 8. 결론

- Qwen3-VL-32B 단독으로 TPanel-UI에서 **86.90%** 달성 (강력한 baseline)
- UI-TARS-7B를 Stage 1으로 쓰면 **−8.3%p** 하락
- 논문의 CoG 이점은 **동일한 강한 모델의 자기 수정** 시 발현되며, 약한 모델 조합 시 역효과
- 재현 과정에서 CUDA 호환성, 모델 클래스 선택 등 환경 설정 이슈 다수 확인
