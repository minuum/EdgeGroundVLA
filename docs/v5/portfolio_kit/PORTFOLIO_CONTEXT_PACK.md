# EdgeGround-VLA (MoNaVLA) — Portfolio Sync Context Pack (2026-12-02 Conservative Verified Edition)

> 다른 서버/컴퓨터의 포트폴리오 세션과 연구 문서를 **환각 없이 보수적으로 동기화**하기 위한 표준 VLA 지표 기반 요약본입니다.

---

## 1. 세대별 검증 성과 요약 (Standardized VLA Metrics & Strict Evaluation Scope)

### ① EGVLA-1 (Modular 2-Stage VLA · KCI 등재 완료 `ART003405866`)
- **서지 정보 (2026.11 정식 등재)**:
  - **Title**: *EdgeGround-VLA: A Lightweight Model Fusing Heterogeneous Grounding Encoders for Goal-Directed Navigation in Wheeled Robots* (`EdgeGround-VLA: 바퀴형 로봇의 목표 지향 내비게이션을 위한 이종 그라운딩 인코더 융합 경량 모델`)
  - **Authors**: Min-Woo Lee (1st Author), In-Yeop Choi
  - **Journal**: *Journal of The Korea Society of Computer and Information (JKSCI)*, Vol. 31, No. 11, pp. 151–165, Nov 2026 (`ISSN 1598-849X`, `KCI ART003405866`)
  - **URL**: https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003405866
- **아키텍처 & 파라미터**: Frozen OWLv2 + Kosmos-2 (`458M`) + 6-Frame History 8-Way Discrete MLP (`H=1`, **Trainable `1.128M / 459.3M = 0.25%`**)
- **폐루프 실기 성과 (On-Board Jetson Orin NX 단독 구동, 단일 학습 객체 `gray basket`)**:
  - **In-Distribution Start (`0 cm`) SR**: **`95.0%` (`95/100`)**
  - **OOD Start Shift (`±50 cm`) SR**: **`90.5%` (`181/200`: `-50 cm` `91/100`, `+50 cm` `90/100`)**
  - **Overall Closed-Loop SR (`N = 300`)**: **`92.0%` (`276/300`)** *(도착 시 운용자 정지 기준)*
  - **On-Board VLM 지연 vs 제어 주기**: `1,956 ms` (`fp32`: OWLv2 `1,901.7 ms` [97%] + Kosmos-2 `53.7 ms`) / `~1,016 ms` (`fp16` OWLv2 `962.1 ms`), 캐시 재사용 시 실효 정책 갱신 `~1.3 Hz` + `10 Hz` ROS2 Zero-Order Hold 제어 루프

### ② EGVLA-2 (Modular 2-Stage VLA · Flow-Matching Action Chunking `H=8`)
- **아키텍처 & 파라미터**: Frozen Florence-2-base (`~232M`, Greedy `beam=1 fp16` `<loc>` BBox) + AdaLN-Zero Flow-Matching Policy (`H=8` chunk, `K=8` Euler steps, **Trainable `0.722M = 0.31%`**) + 50% Background Feature Swap + Linear Velocity Ramp (`area 0.14 → 0.25`)
- **컴퓨팅 환경 명시**: 바퀴형 로봇(`Serbot 2`) + **원격 GPU 추론 서버(Off-Board GPU over Wi-Fi)** *(EGVLA-1의 On-Board Jetson 단독 구동과 명시적 구분)*
- **폐루프 실기 성과 (`300` 단일 바구니 에피소드만 학습)**:
  - **본 실기 (`2026-11-25`, `N = 45`, `stop_area = 0.23`)**: **Overall SR `100.0%` (`45/45`)** — Seen Basket `30/30` + **Zero-Shot Unseen Chair `15/15`**, **Collision Rate `0.0%` (`0/45`, 무감속 대조군 `13.3%` [`6/45`] 해소)**
  - **후속 근접 정지 파일럿 (`2026-11-30`, `N = 30`, `stop_area = 0.28`)**: Basket `15/15` + Unseen Chair `15/15` = **`30/30` 목표 도달**(접촉 보고 `0`건; 단 면적 기준 정지 특성상 바구니 약 `8~18 cm` 대비 키 큰 의자는 약 `50~60 cm`에서 정지하여 크기 편향 확인, 세션별 실측 `cm` 매칭 진행 중)
  - **VLM 서빙 지연**: 실기 폐루프 중앙값 **`397.1 ms` (`~2.5 Hz`)**, GB10 단독 벤치마크 **`283.0 ms`** (`beam=3 fp32` `590.7 ms` 대비 `2.09×` 단축, BBox 일치율 `99.7%`)
- **오프라인 진단 (`1,458` 실기 프레임 & 별도 텍스트 조건화 헤드)**:
  - **Counterfactual Background-Swap Policy Flip Rate (↓)**: **`27.4% → 0.0%`**
  - **별도 언어 안전 게이트 헤드 (`1,536-d`, 10-Seed 오프라인 세션 재생 · 다물체 실기 미통합)**: 부정 지시어 정지율 **`99.5%`**, BBox 좌우 반전 방어율 **`94.3%`**

### ③ EGVLA-3 (End-to-End Differentiable VLA · Soft-Loc Spatial Bottleneck)
- **검증 범위 명시**: **오프라인 실기 프레임 재생 검증 완료 (`1,458` 프레임, 실기 폐루프 주행 미실시)**
- **아키텍처 & 파라미터**: Florence-2 Decoder LoRA (`r=4`, `0.295M`) + Prefix-Forced `<loc_0~999>` Softmax Expectation (`Soft-Loc`, 문자열 파싱 `0%`) + Flow-Matching Head (`0.722M`) + Teacher KL Regularization (**총 학습 `1.017M / ~232M = 0.44%`**, Action→Decoder LoRA grad norm `0.142`)
- **오프라인 핵심 지표**:
  - **Unseen-Object Arrival Stop Accuracy (`area ≥ 0.25`)**: `18.6%` (1-Pass Hidden Latent E2E) → **`97.7%`** (Joint LoRA E2E) / **`100.0%`** (Frozen-VLM Soft-Loc)
  - **Background-Swap Policy Flip Rate (↓)**: **`14.9% → 0.0%`**
  - **Open-Vocab Grounding Retention**: **`99.8%`** (`cx` MAE `0.0132`), **Action Direction MAE**: **`2.90°`**, **GB10 Latency**: **`296.6 ms`**

### ④ Ground-Contact ($y_2$) 정지 정책 & 공정 `3×3` 비교 프로토콜
- **바닥 접지선 정책 (`y2 = cy + h/2`, 오프라인 검증 완료 · 실기 예정)**: 의자 원거리 조기 정지(`y2=0.82`) `100.0% → 0.0%`, 근접(`y2≥0.95`) 정지율 `24.8% → 85.7%` 달성 *(보수적 한계: 원거리 바구니 출발률이 `97.1% → 84.9%`로 낮아지는 트레이드오프 존재)*
- **공통 `3×3` 실기 벤치마크 설계 (진행 예정)**: 출발 3곳(`0cm, ±50cm`) × 랜덤 목표 3곳 = 공통 9경로 (`EGVLA-1` 단일 객체 9조건 vs `EGVLA-2` 미학습 포함 27조건)

---

## 2. 포트폴리오 시각 에셋 및 스튜디오 URL

| 에셋 | GitHub Pages URL | 로컬/Tailscale URL (`minum:8001`) |
| :--- | :--- | :--- |
| **포트폴리오 편집 & Notion 배포 스튜디오** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/portfolio_studio.html | http://100.101.73.21:8001/v5/portfolio_kit/portfolio_studio.html |
| **Figure 1. 세대별 비교 & 아키텍처** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/01_profile_roadmap.png | http://100.101.73.21:8001/v5/portfolio_kit/01_profile_roadmap.png |
| **Figure 2. 폐루프 실기 & 지연/안전** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/02_edgeground_vla_v1_v2.png | http://100.101.73.21:8001/v5/portfolio_kit/02_edgeground_vla_v1_v2.png |
| **Figure 3. 시각 지름길 & 반사실 감사** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/03_research_question_diagnostic.png | http://100.101.73.21:8001/v5/portfolio_kit/03_research_question_diagnostic.png |
| **Figure 4. 접지선(y2) 기하 & 3×3 프로토콜** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/04_eg1_vs_eg2_protocol_y2.png | http://100.101.73.21:8001/v5/portfolio_kit/04_eg1_vs_eg2_protocol_y2.png |
| **Figure 5. KCI 출판 · 시스템 · 기술 스택** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/05_publications_awards_stack.png | http://100.101.73.21:8001/v5/portfolio_kit/05_publications_awards_stack.png |
