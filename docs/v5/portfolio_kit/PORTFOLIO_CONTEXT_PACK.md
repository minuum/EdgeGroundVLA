# EdgeGround-VLA (MoNaVLA) — Portfolio Sync Context Pack (2026-11-29)

> 다른 서버/컴퓨터의 포트폴리오 제작 Antigravity 세션에 최신 연구·실험·시각 에셋을 동기화하기 위한 단일 전달 문서입니다.

---

## 1. 한눈에 보는 최신 핵심 성과 (Verified Metrics)

### ① EGVLA-1 (`EG1-02`, Modular Discrete MLP)
- **구조**: Frozen OWLv2 + Kosmos-2 + `1.128M` (전체의 0.25%) 8-Class MLP Head
- **실기 성과**: Jetson Orin NX 단독 10Hz 구동, 학습 출발지 **95.0% (`95/100`)**, 미학습 출발지 포함 총 **300회 실기 92.0% (`276/300`)**

### ② EGVLA-2 (`MOD-DR-Safe` + `a3-ag23`, Modular Flow-Matching + S2 Safety)
- **구조**: Florence-2 (`beam=1 fp16`) + `PiZeroFM(12, 768)` (`area ≥ 0.23` 기하 정합 + 50% Feature Swap) + S2 연속 선제 감속(`0.14→0.25`) + 스파이크 필터(`2.5x`)
- **최신 실기 (`2026-11-25`, Serbot 2 + GPU)**:
  - **45 / 45 (100.0% 성공)** — 학습 바구니 `30/30` + **미학습 의자 `15/15`**
  - **접촉·충돌 0건 (`0/45`)** — 무감속 대조군(`11/24 V4` `12/30 = 40.0%` 접촉 의심) 및 `a3-s2`(`11/16` 접촉 6건) 문제 완전 해소
  - **실기 종단 지연**: **`397.1 ms`** (`beam3 fp32` `~945 ms` 대비 **2.3배+** 단축; GB10 순수 디코더 **`283.0 ms`, `2.09×`**)
  - **2중 감속 실측**: 전 세션(`45/45`)에서 컨트롤러(`0.25`) 개입 전 모델이 `area ≈ 0.238`에서 선제 `idle` 정지, S2가 `0.14~0.18` 구간 선제 제동
- **과적합 4축 정밀 감사 (`1,458` 실기 프레임)**:
  - 반사실 배경 셔플 정지 뒤집힘: **`27.4% (a3) → 0.0% (a3-ag23)`**
  - 의자 중앙 출발률: **`0% (0/5) → 100.0%`**
  - 언어 게이트(`V4 / V4R`, `MOD-V4R`): 비목표/부정 지시어 **`99.5%` 제자리 정지**, 박스 좌우반전 조향 방어 **`86.0% → 94.3%`**

### ③ EGVLA-3 (`EG3-11`, VLM-E2E-SoftLoc-Joint — 차세대 완전 미분 E2E)
- **구조**: Florence-2 Decoder `<loc_0~999>` Softmax 기댓값(Soft-Loc) + Decoder LoRA(`r=4`) 공동 역전파 + Frozen Teacher KL Distillation
- **오프라인/GPU 검증 (`1,458` 실기 프레임, 실기 파일럿 예정)**:
  - **Action Loss → Decoder LoRA 실제 역전파**: `grad norm = 0.142255`
  - **미학습 의자 근접 정지율**: `18.6% (π0형 Hidden EG3-08) → 98.0% (EG3-11)` (`+79.4%p`, `SoftLoc+` `100.0%`)
  - **Open-Vocab 검출률 보존**: **`99.8%`** (300ep 단일 물체 학습 중 Catastrophic Forgetting 0%)
  - **조향 정렬 & 속도**: 각도 오차 **`2.90°`**, GPU 서빙 **`296.6 ms`** (`2.08×`, 문자열 파싱 0%)

### ④ 후속 거리 정합 및 논문 실험 계획 (2026-11-26 ~ 11-28)
- **물체 크기별 정지 거리 차이 해법 (`A3C_AG28_s0` & 바닥 접지선 `A3C_Y2_s0`)**:
  - `A3C_AG28_s0.pt` (`stop_area=0.28`): `0.20~0.25` 조기 정지 `25.8% → 0.0%`, `≥0.30` 정지 `89.1%`, 셔플 뒤집힘 `0.0%` (`soda` 전송 완료, 실기 예정)
  - `A3C_Y2_s0.pt` (바닥 접지선 `y2 = clamp(cy + 0.5*sqrt(area), 0, 1)`): `11/25` 바구니(`y2=1.00`) `100.0%` 정지 · 의자(`y2=0.82`) `0.0%` 정지로 물체 크기 무관 실거리 접근 달성(시뮬 통과, 셔플 `0.2%`)
- **공통 실기 프로토콜 확정**: `pos1~3` 출발 × `G6~8` 랜덤 도착 (`EGVLA1` 9조건 vs `EGVLA2` 27조건)

---

## 2. 포트폴리오 사이트에서 바로 가져다 쓸 수 있는 시각 에셋

| 에셋 | GitHub Pages URL (외부/포폴 사이트 직접 링크용) | Tailscale URL (`minum`) |
| :--- | :--- | :--- |
| **포트폴리오 스튜디오 (전체 보기)** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/portfolio_studio.html | http://100.101.73.21:8001/v5/portfolio_kit/portfolio_studio.html |
| **01. 연구 프로필 & 로드맵** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/01_profile_roadmap.png | http://100.101.73.21:8001/v5/portfolio_kit/01_profile_roadmap.png |
| **02. EGVLA-1 vs EGVLA-2 아키텍처** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/02_edgeground_vla_v1_v2.png | http://100.101.73.21:8001/v5/portfolio_kit/02_edgeground_vla_v1_v2.png |
| **03. 연구 질문 & 과적합 진단** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/03_research_question_diagnostic.png | http://100.101.73.21:8001/v5/portfolio_kit/03_research_question_diagnostic.png |
| **04. EG1 vs EG2 프로토콜 & y2** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/04_eg1_vs_eg2_protocol_y2.png | http://100.101.73.21:8001/v5/portfolio_kit/04_eg1_vs_eg2_protocol_y2.png |
| **05. 출판·수상·기술 스택** | https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/05_publications_awards_stack.png | http://100.101.73.21:8001/v5/portfolio_kit/05_publications_awards_stack.png |
| **11/25 실기 도착 사진 (바구니/의자)** | https://minuum.github.io/EdgeGroundVLA/v5/figures/real_1125/20261125_152041_바구니_trackF_center.jpg | http://100.101.73.21:8001/v5/figures/real_1125/20261125_152041_바구니_trackF_center.jpg |

---

## 3. 참고용 심층 보고서 URL
- `261126 실험보고 (메인/확장)`: https://minuum.github.io/EdgeGroundVLA/v5/report_261126_egvla.html · https://minuum.github.io/EdgeGroundVLA/v5/report_261126_egvla_with_egvla3.html
- `A3 진화 계보`: https://minuum.github.io/EdgeGroundVLA/v5/a3_lineage.html
- `Research History (CH82·CH83)`: https://minuum.github.io/EdgeGroundVLA/v5/research_story_egvla2.html#ch83
