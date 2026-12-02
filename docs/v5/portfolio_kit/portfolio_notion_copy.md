# Minwoo Lee | Robotics & AI Portfolio

> 바퀴형 모바일 로봇(Serbot 2) 위에서 경량 Modular VLA(EGVLA-1·2)부터 미분 가능한 End-to-End VLA(EGVLA-3)까지, 저데이터 환경의 Spatial Bottleneck(공간 좌표 병목)과 Zero-Shot 일반화를 연구합니다.
> **Project Page**: [minuum.github.io/EdgeGroundVLA](https://minuum.github.io/EdgeGroundVLA/) · **KCI Paper (JKSCI 2026)**: [ART003405866](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003405866) · **GitHub**: [github.com/minuum](https://github.com/minuum) · **Email**: [minwool0357@gmail.com](mailto:minwool0357@gmail.com)

---

## 1. Overview · Standardized VLA Comparison & Architecture (EGVLA-1 → 3)

- **EGVLA-1 (Modular VLA · JKSCI 2026 KCI 등재 | vs. Cloud/Heavy VLM Nav)**: 클라우드·사전 인프라에 의존하는 기존 대형 VLM 내비게이션 대비, Frozen OWLv2+Kosmos-2 위에 `8-Way Discrete MLP Policy`(이산 방향 분류 헤드, `1.13M / 459.3M = 0.25%`)만 경량 학습해 Jetson Orin NX 단독(On-Board) Closed-Loop SR `92.0%` (`276/300`; 학습 출발지 `95.0%`, VLM 지연 `1.96s fp32 / 1.02s fp16` · `10Hz` ZOH 제어) 달성
- **EGVLA-2 (Modular VLA · Flow-Matching H=8 | vs. EGVLA-1)**: 단일 학습 객체·8방향 이산 제어에 그쳤던 기존 EGVLA-1 대비, Florence-2(0.23B) `<loc>` BBox와 `Continuous Flow-Matching Head`(`0.72M`, `50%` Background Feature Swap + 근접 선형 감속)로 확장해 바퀴형 로봇+원격 GPU 서버 Closed-Loop 실기에서 학습 바구니 `30/30` 및 미학습(Zero-Shot) 의자 `15/15` = **SR `100%` (`45/45`, Collision Rate `0.0%`, 실기 지연 `397ms`)** 검증
- **EGVLA-3 (End-to-End VLA · Soft-Loc | vs. EGVLA-2 Stop-Gradient & Hidden E2E)**: 문자열 파싱으로 VLM 역전파가 끊기던 EGVLA-2 및 공간 병목 없는 `1-Pass Hidden Latent E2E`(`18.6%` 정지) 대비, `Soft-Loc`(Softmax `<loc>` 토큰 기댓값)으로 Action Loss를 Decoder LoRA(`r=4`, 총 학습 `1.02M`)까지 역전파해 `Offline Replay`(`1,458` 실기 프레임) 기준 미학습 의자 근접 정지 정확도 `97.7%` 달성 *(실기 주행 검증 예정)*

![Figure 1. Qualitative Snapshot, Standardized VLA Benchmark Matrix & Tensor/Gradient Flow (EGVLA-1 vs 2 vs 3)](https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/01_profile_roadmap.png)

---

## 2. Closed-Loop Real-Robot Benchmarks · Latency & Safety Audits

- **EGVLA-1 (On-Board Jetson Orin NX, N=300)**: 단일 학습 객체(바구니) 기준 `In-Distribution Start`(학습 출발지 `0cm`) SR `95.0%` (`95/100`), `OOD Start Shift`(분포 외 `±50cm` 출발 변위) SR `90.5%` (`181/200`), Overall SR `92.0%` (`276/300`) 기록
- **EGVLA-2 (Robot + Off-Board GPU Server, N=45 본 실험 + N=30 근접 파일럿)**: `Linear Velocity Ramp`(목표 근접 시 `area 0.14→0.25` 선형 감속)로 실기 Collision Rate를 `13.3%` (`6/45`) → `0.0%` (`0/45`)로 낮추고, Greedy `fp16` 디코딩으로 Closed-Loop 지연을 `~945ms → 397.1ms` (`~2.5Hz`, GB10 단독 `283.0ms` · BBox 일치율 `99.7%`)로 단축. 후속 근접 정지 파일럿(`11/30`, `stop_area=0.28`)에서도 `30/30` 도달(접촉 `0`건) 확인
- **Auxiliary Language Safety Gate (별도 1,536-d 조건화 헤드 · 10-Seed Offline Replay)**: `Negative-Instruction Stop Rate`(비목표·부정 명령 시 제자리 정지율) `99.5%`, `Flipped-BBox Robustness`(좌우 반전된 잘못된 BBox 방어율) `94.3%` 검증 *(다물체 실기 서빙 통합 전 오프라인 검증 단계)*

![Figure 2. Closed-Loop Real-Robot SR, Collision Rate, Hardware-Separated VLM Latency & Offline Safety Audits](https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/02_edgeground_vla_v1_v2.png)

---

## 3. Shortcut Diagnosis · Counterfactual Background-Swap & Bottleneck Ablation

- **[1단계 · 원인 진단 | EGVLA-1 Offline Error Audit (630건)]**: 오프라인 불일치 `630`건 중 `81.4%`가 의미적으로 대체 가능한 행동(치명적 좌우 반전 `1.97%`)에 집중됨을 확인 → 단일 객체 모방학습이 표적 기하 대신 `Visual Shortcut`(배경 외형 편향)을 암기하는 병목을 규명 → 반사실 검증 및 공간 병목 설계 기준 정립
- **[2단계 · 인과 검증 | Modular VLA Counterfactual Background-Swap (1,458 실기 프레임)]**: 표적 BBox를 고정하고 배경 시각 특징만 무작위 교체 시, 기본 정책의 `Policy Flip Rate`(배경만 바뀌어도 정지 판정이 뒤집히는 비율)가 `27.4%` 발생(미학습 의자 출발 SR `0/5`) → `50%` Feature Swap + 면적 정지 정합 적용 → Policy Flip Rate `27.4% → 0.0%`, 미학습 의자 출발 `0.0% → 100.0%` 달성
- **[3단계 · 구조 확장 | End-to-End Spatial Bottleneck Ablation (1,458 실기 프레임)]**: 명시적 공간 병목 없는 Latent E2E(1-Pass Hidden State)는 미학습 의자 `Arrival Stop Accuracy`(근접 정지 정확도) `18.6%` · Policy Flip Rate `14.9%`에 정체 → 미분 가능한 `Soft-Loc Spatial Bottleneck` + `Decoder LoRA End-to-End Fine-Tuning` 결합 → 근접 정지 `18.6% → 97.7~100.0%`, Policy Flip Rate `14.9% → 0.0%`, `Open-Vocab Grounding` 유지율 `99.8%` 달성 *(실기 검증 예정)*

![Figure 3. Real-Camera Shortcut Failure Diagnosis & Counterfactual Background-Swap Audit (1,458 Real Frames)](https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/03_research_question_diagnostic.png)

---

## 4. Scale-Invariant Stopping · Ground-Contact (y2) & Fair 3×3 Protocol

- **실기 한계 관찰 (Scale Bias)**: 2D BBox 면적 기준 정지는 작은 바구니(`11/30` 파일럿 약 `8~18cm` 정지)와 달리 키 큰 의자(약 `50~60cm`, `y2=0.82`)에서 실제보다 멀리 멈추는 물체 크기 편향(`Scale Bias`)을 유발
- **Ground-Contact (y2 = cy + h/2) Stopping Policy (Offline Replay 검증 · 실기 검증 예정)**: 핀홀 카메라 기하에 기반해 물체 바닥 접지선(`y2`) 기준으로 감속·정지를 정합해, `Tall-Object Premature Stop`(의자 원거리 조기 정지)을 `100.0% → 0.0%`로 해소하고 근접(`y2≥0.95`) 정지율을 `24.8% → 85.7%`로 개선 *(단, `Distant Basket Initiation` `97.1% → 84.9%` 트레이드오프 존재)*
- **Standardized 3×3 Benchmark Design (진행 예정)**: 출발 3위치(`0cm, ±50cm`) × 랜덤 목표 3위치 = 공통 9경로 위에서 EGVLA-1(단일 객체 9조건)과 EGVLA-2(미학습 의자·책상 포함 27조건)의 SR·Collision Rate·정지 거리(`cm`)를 공정 비교하는 프로토콜 구축

![Figure 4. Side-View Pinhole Geometry, Ground-Line (y2) Offline Audit & Standardized 3x3 Benchmark Design](https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/04_eg1_vs_eg2_protocol_y2.png)

---

## 5. Curriculum Vitae · Publications · Projects · Honors & Skills

- **Publications (KCI 등재 2편)**: EdgeGround-VLA (한국컴퓨터정보학회논문지 JKSCI 제31권 제11호 pp.151–165, 2026.11 게재, 제1저자 · `ART003405866`) · RAG 기반 고독감 분석 대화형 AI (JCCT 제10권 제6호 pp.625–633, 2024.11 게재, 제2저자)
- **Selected Projects**: On-Board & Generalizable Navigation VLA (`EGVLA-1/2/3`) · Hybrid RAG 기반 헬스케어 루틴 추천 시스템 (`Ladi` · KiwiBM25+FAISS+CrossEncoder) · LangGraph 기반 법률 QA 멀티에이전트 시스템 (`Liberty` · PM & Lead Architect)
- **Honors & Awards**: 2026 캡스톤 디자인 경진대회 은상 · 2025 강남톤 해커톤 대상(공과대학장상) · IPACT 2024 국제학술대회 우수논문상 · 2024 SW학술제 최우수상(1위) / AI학술제 우수상

![Figure 5. Standard Academic CV Summary — Progression, Publications, Projects, Honors & Technical Skills](https://minuum.github.io/EdgeGroundVLA/v5/portfolio_kit/05_publications_awards_stack.png)

---

<details>
<summary><b>세부 논문 · 프로젝트 · 수상 · 기술 스택 보기</b></summary>

### Publications (KCI Indexed)
- EdgeGround-VLA: A Lightweight Model Fusing Heterogeneous Grounding Encoders for Goal-Directed Navigation in Wheeled Robots — Min-Woo Lee (1st Author), In-Yeop Choi. *Journal of The Korea Society of Computer and Information (JKSCI)*, Vol. 31, No. 11, pp. 151–165, Nov 2026 (KCI Indexed, `ART003405866`). https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003405866
- Designing Conversational AI Services Using RAG-Based Loneliness Analysis for Koreans — Min-Woo Lee (2nd Author) et al. *The Journal of the Convergence on Culture Technology (JCCT)*, Vol. 10, No. 6, pp. 625–633, Nov 2024 (KCI Indexed).

### Selected Projects
- On-Board & Generalizable Navigation VLA (EGVLA-1/2/3, 2026): 바퀴형 모바일 로봇 목표 지향 VLA 설계·검증 (JKSCI 2026 등재 및 Zero-Shot 일반화 연구).
- Hybrid RAG Routine Recommender (Ladi, 2024.10): KiwiBM25 + FAISS + CrossEncoder Reranking 기반 개인화 추천 시스템.
- LangGraph Legal QA Multi-Agent System (Liberty, 2024.05): LangGraph 기반 법률 질의응답 멀티에이전트 (PM & Lead Architect).

### Honors & Awards
- 2026 · Kangnam Univ. Capstone Design Competition — Silver Prize
- 2025 · Kangnengthon Hackathon — Grand Prize (Dean of College of Engineering Award)
- 2024 · IPACT International Conference — Outstanding Paper Award
- 2024 · Kangnam Univ. Software Academic Festival (1st Prize) · AI Academic Festival (Excellence Award)

### Technical Stack
- Vision-Language-Action & ML: PyTorch, HuggingFace, LoRA/PEFT, Flow Matching (Action Chunking), Florence-2, OWLv2, Kosmos-2, SigLIP, PaliGemma2
- Robotics & Systems: ROS2, NVIDIA Jetson Orin NX, Asynchronous Zero-Order Hold Control (10Hz), FastAPI, LangGraph, FAISS, Ubuntu Linux, Git

</details>
