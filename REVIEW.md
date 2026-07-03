# Paper Review: Chain-of-Ground

> **Chain-of-Ground: Improving GUI Grounding via Iterative Reasoning and Reference Feedback**  
> Aiden Yiliu Li, Bizhi Yu, Daoan Lei, Tianhe Ren, Shilong Liu  
> arXiv: 2512.01979 (2025)

---

## TL;DR

GUI Grounding(자연어 명령 → UI 요소 좌표 변환) 성능을 **추가 학습 없이** 높이는 방법을 제안. 모델이 한 번에 정답을 내는 대신, 이전 단계의 예측 결과를 이미지에 표시한 시각적 피드백(Reference Feedback)을 보고 스스로 수정하는 **반복 추론(Iterative Reasoning)** 파이프라인(CoG).

---

## 1. 문제 정의

**GUI Grounding**: 사용자의 자연어 명령("Click the Save button")을 받아 화면 이미지에서 해당 UI 요소의 정확한 좌표를 예측하는 태스크.

**기존 문제점**:
- 대형 VLM은 UI 요소를 언어로는 이해하지만, 정밀한 공간 좌표 예측에서 오류가 잦음
- 한 번의 forward pass로는 복잡한 UI(작은 버튼, 유사한 아이콘 군집)에서 실수
- Fine-tuning 없이 성능을 높이기 어려움

---

## 2. 핵심 아이디어: Chain-of-Ground (CoG)

### 파이프라인 구조

```
[Stage 1] 초기 예측
  입력: 원본 이미지 + 자연어 명령
  출력: 예측 좌표 (x₁, y₁)

[Stage 2] Reference Feedback + 정제
  입력: 원본 이미지 + (x₁, y₁) 위치에 ● 마커 오버레이
        + 해당 영역 crop 이미지
  출력: 정제된 좌표 (x₂, y₂)

[Stage 3, optional] 최종 검증 (Triple-step)
  입력: 원본 이미지 + (x₂, y₂) 마커
  출력: 최종 좌표 (x₃, y₃)
```

### Reference Feedback의 핵심

Stage 1의 예측 좌표에 **빨간 점(●)** 을 원본 이미지에 오버레이하고, 해당 영역을 crop하여 Stage 2 모델에 제공함으로써:
- "내가 지금 여기를 클릭하려 하는데, 맞나?" 라는 시각적 자기 확인이 가능
- 모델이 틀린 위치를 명시적으로 인식하고 수정

### Training-Free

별도 fine-tuning 없이 기존 VLM(Qwen3-VL, Gemini 등)을 그대로 사용. 프롬프트 엔지니어링과 다단계 이미지 처리만으로 구현.

---

## 3. 데이터셋

### TPanel-UI (논문 자체 소개)
- **대상**: 산업용 제어 패널 GUI (공장, 발전소 등 비표준 UI)
- **크기**: 84개 이미지, 420개 어노테이션
  - Touch Interaction: 320개
  - Physical Button: 100개
- **특징**: 일반 소프트웨어 UI와 달리 아이콘/텍스트 레이아웃이 비정형
- **HuggingFace**: `chico-research/tpanel-ui`

### ScreenSpot-Pro (벤치마크)
- 고해상도 실제 앱 스크린샷 기반
- 6개 카테고리: Development, Creative, CAD, Scientific, Office, OS

---

## 4. 주요 실험 결과

### ScreenSpot-Pro (논문 보고)

| 방법 | Avg |
|------|-----|
| Triple-Step CoG (UI-TARS-7B → Qwen235B → Qwen32B) | **68.4%** |
| Dual-Step CoG (Qwen235B → Qwen32B) | 66.7% |
| Qwen3-VL-32B (단일) | 61.4% |
| UI-TARS-1.5-7B (단일) | 42.0% |

### TPanel-UI (논문 보고)
- Qwen3-VL-235B 단독 대비 CoG 적용 시 +6.9%p 향상 주장

---

## 5. 강점 (Strengths)

1. **Training-Free**: 기존 VLM을 그대로 활용 → 즉시 배포 가능
2. **모델 조합 유연성**: 단계별로 다른 모델 사용 가능 (경량 모델로 초기 탐색, 대형 모델로 정제)
3. **범용성**: 일반 소프트웨어 UI뿐 아니라 산업용 비정형 UI(TPanel-UI)에도 적용
4. **직관적 설계**: 인간의 "한 번 보고 → 틀리면 다시 확인" 과정을 모방
5. **ScreenSpot-Pro SOTA**: 공개 시점 기준 최고 성능

---

## 6. 약점 (Weaknesses)

1. **추론 비용 증가**: 단계 수만큼 API/모델 호출 증가 → 단일 쿼리 대비 2-3배 비용
2. **Stage 1 품질 의존**: 초기 예측이 너무 나쁘면 crop 영역이 전혀 관련 없는 영역을 보여줌 → 후속 단계도 실패
3. **약한 모델 조합 시 역효과**: Stage 1에 약한 모델(7B) 사용 시 오히려 성능 저하 가능 (→ 재현 실험에서 확인됨)
4. **TPanel-UI 데이터 규모**: 420개 샘플은 통계적 신뢰도가 다소 낮음
5. **이미지 해상도 제약**: smart_resize 과정에서 고해상도 이미지의 세밀한 UI 요소가 손실될 수 있음

---

## 7. 재현 실험 요약

> 자세한 내용은 [EXPERIMENT.md](EXPERIMENT.md) 참고

| 방법 | 정확도 |
|------|--------|
| Single-step (Qwen3-VL-32B) | **86.90%** |
| Dual-step (UI-TARS-7B → Qwen32B) | 78.57% |

**핵심 발견**: 서로 다른 모델을 사용한 dual-step은 오히려 성능이 낮아짐. 논문의 이점은 **동일한 강력한 모델**이 자기 수정할 때 발휘되는 것으로 보임.

---

## 8. 종합 평가

| 항목 | 점수 |
|------|------|
| 아이디어 참신성 | ★★★★☆ |
| 실용성 | ★★★★☆ |
| 실험 설계 | ★★★☆☆ |
| 재현 가능성 | ★★★☆☆ |
| 전반적 기여 | ★★★★☆ |

**결론**: Training-free로 GUI Grounding 성능을 높이는 단순하면서도 효과적인 아이디어. 다만 실제 효과는 사용 모델 조합에 크게 의존하며, 추론 비용 증가라는 트레이드오프가 있음. 산업용 비정형 UI(TPanel-UI)에 대한 데이터셋 기여도 의미 있음.
