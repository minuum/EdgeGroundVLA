#!/usr/bin/env python3
"""연구·엔지니어링 포트폴리오용 고해상도 시각 카드(SVG + PNG 5종) 생성 스크립트.

원칙:
  - 개인 진학 계획/GPA/내부 미팅 문구 제거 -> 실제 구현·검증한 성과만 직관적으로 제시
  - 처음 보는 사람도 5초 안에 이해하는 Problem -> Solution -> Result 구조
출력 디렉토리: docs/v5/portfolio_kit/
"""
from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path

import cairosvg

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs/v5/portfolio_kit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT = "NanumBarunGothic, Noto Sans CJK KR, sans-serif"
MONO = "Noto Sans Mono CJK KR, DejaVu Sans Mono, monospace"


def _b64_img(rel_path: str) -> str:
    fp = ROOT / rel_path
    ext = fp.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    data = base64.b64encode(fp.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _save_svg_and_png(name: str, svg_str: str, scale: float = 2.0) -> None:
    svg_path = OUT_DIR / f"{name}.svg"
    png_path = OUT_DIR / f"{name}.png"
    svg_path.write_text(svg_str, encoding="utf-8")
    cairosvg.svg2png(bytestring=svg_str.encode("utf-8"), write_to=str(png_path), scale=scale)
    print(f"[OK] {png_path.name} ({png_path.stat().st_size // 1024} KB)")


def _svg_shell(w: int, h: int, body: str, defs: str = "") -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#f8fafc"/>
    </linearGradient>
    <linearGradient id="blueGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#1d4ed8"/>
      <stop offset="100%" stop-color="#2563eb"/>
    </linearGradient>
    <linearGradient id="greenGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
    <linearGradient id="purpleGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#6d28d9"/>
      <stop offset="100%" stop-color="#8b5cf6"/>
    </linearGradient>
    <marker id="arrGray" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0,1 L7,4 L0,7 Z" fill="#64748b"/>
    </marker>
    <marker id="arrBlue" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
      <path d="M0,1 L7,4 L0,7 Z" fill="#2563eb"/>
    </marker>
    {defs}
  </defs>
  <rect x="1" y="1" width="{w-2}" height="{h-2}" rx="18" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>
  {body}
</svg>'''


PUB_FONT = "Liberation Sans, DejaVu Sans, Helvetica, Arial, sans-serif"
PUB_MONO = "DejaVu Sans Mono, Liberation Mono, monospace"


def _pill(
    x: float, y: float, w: float, h: float, text: str,
    fg: str, bg: str, bd: str = "", fs: float = 8.2, mono: bool = False,
) -> str:
    """학술 피겨용 깔끔한 캡슐(Pill) 배지 컴포넌트."""
    rx = h / 2.0
    stroke_attr = f' stroke="{bd}" stroke-width="0.9"' if bd else ""
    ff = PUB_MONO if mono else PUB_FONT
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{bg}"{stroke_attr}/>'
        f'<text x="{x + w/2:.1f}" y="{y + h/2 + fs*0.35:.1f}" text-anchor="middle" font-family="{ff}" font-size="{fs}" font-weight="700" fill="{fg}">{html.escape(text)}</text>'
    )


def _sec_hdr(
    x: float, y: float, x_end: float, tag: str, title: str,
    col: str = "#0072B2", bg: str = "#EFF6FF", stage_lbl: str = "",
) -> str:
    """둥근 인덱스 알약(a/b/c/d) + 선택적 Stage 배지 + 부드러운 구분선을 결합한 모던 학술 섹션 헤더."""
    stage_svg = ""
    tx = x + 31
    if stage_lbl:
        sw = max(62.0, len(stage_lbl) * 5.1 + 14.0)
        stage_svg = _pill(x + 28, y - 13, sw, 18, stage_lbl, col, bg, col, 7.8)
        tx = x + 34 + sw
    return (
        f'<rect x="{x}" y="{y - 13}" width="24" height="18" rx="9" fill="{bg}" stroke="{col}" stroke-width="0.9"/>'
        f'<text x="{x + 12}" y="{y - 1}" text-anchor="middle" font-family="{PUB_FONT}" font-size="9.5" font-weight="700" fill="{col}">{html.escape(tag)}</text>'
        f'{stage_svg}'
        f'<text x="{tx:.1f}" y="{y}" font-family="{PUB_FONT}" font-size="11.6" font-weight="700" fill="#111827">{title}</text>'
        f'<line x1="{x}" y1="{y + 10}" x2="{x_end}" y2="{y + 10}" stroke="#E2E8F0" stroke-width="1.1" stroke-linecap="round"/>'
    )


def _draw_pub_frame(
    x0: float, y0: float, w: float, h: float, img_uri: str, cid: str,
    bbox: tuple[float, float, float], col: str, dash: str,
    title_lbl: str, box_lbl: str, ang_deg: float, out_lbl: str,
    chunk_h: int = 1,
) -> str:
    """모던 학술 스타일 동일 프레임 추론 패널 (둥근 프레임 + H=1 이산 나침반 vs H=8 연속 곡선 궤적 롤아웃)."""
    cx, cy, area = bbox
    side = math.sqrt(max(0.002, area))
    bw = min(0.85, side * 1.15) * w
    bh = min(0.85, side / 1.15) * h
    bx = x0 + max(4.0, min(w - bw - 4.0, cx * w - bw / 2.0))
    by = y0 + max(4.0, min(h - bh - 4.0, cy * h - bh / 2.0))
    da = f' stroke-dasharray="{dash}"' if dash else ""

    ox, oy = x0 + w * 0.5, y0 + h - 10.0
    rad = math.radians(ang_deg)
    length = 58.0
    tx = ox + math.sin(rad) * length
    ty = oy - math.cos(rad) * length

    if chunk_h == 1:
        # 8-방향 양자화 부채꼴 가이드 + 직선 단일 스텝 벡터
        spokes = []
        for a_sp in (-60, -35, 0, 35, 60):
            r_sp = math.radians(a_sp)
            sx2 = ox + math.sin(r_sp) * 38.0
            sy2 = oy - math.cos(r_sp) * 38.0
            spokes.append(f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="1.1" stroke-dasharray="2 2"/>')
        traj_svg = (
            "".join(spokes)
            + f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{col}" stroke-width="3.4" stroke-linecap="round"/>'
            + f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'
        )
    else:
        # H=8 연속 Flow-Matching 곡선 롤아웃 + 8개 호라이즌 웨이포인트
        ctrl_x = ox + math.sin(rad) * (length * 0.22)
        ctrl_y = oy - length * 0.62
        dots = []
        for step_i in range(1, 9):
            u = step_i / 8.0
            px_u = (1 - u) ** 2 * ox + 2 * (1 - u) * u * ctrl_x + u ** 2 * tx
            py_u = (1 - u) ** 2 * oy + 2 * (1 - u) * u * ctrl_y + u ** 2 * ty
            r_u = 2.0 if step_i < 8 else 4.2
            st_u = ' stroke="#FFFFFF" stroke-width="1.2"' if step_i == 8 else ""
            dots.append(f'<circle cx="{px_u:.1f}" cy="{py_u:.1f}" r="{r_u}" fill="{col}"{st_u}/>')
        traj_svg = (
            f'<path d="M {ox:.1f},{oy:.1f} Q {ctrl_x:.1f},{ctrl_y:.1f} {tx:.1f},{ty:.1f}" fill="none" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="6.5" stroke-linecap="round"/>'
            f'<path d="M {ox:.1f},{oy:.1f} Q {ctrl_x:.1f},{ctrl_y:.1f} {tx:.1f},{ty:.1f}" fill="none" stroke="{col}" stroke-width="2.8" stroke-linecap="round"/>'
            + "".join(dots)
        )

    lbl_w = max(108.0, len(box_lbl) * 5.4 + 12.0)
    lbl_y = max(y0 + 4.0, by - 18.0)
    return f'''
    <text x="{x0 + 2}" y="{y0 - 8}" font-family="{PUB_FONT}" font-size="11.0" font-weight="700" fill="{col}">{html.escape(title_lbl)}</text>
    <clipPath id="{cid}"><rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10"/></clipPath>
    <image href="{img_uri}" x="{x0}" y="{y0}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>
    <rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>
    <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="none" stroke="{col}" stroke-width="2.2"{da}/>
    <rect x="{bx:.1f}" y="{lbl_y:.1f}" width="{lbl_w:.1f}" height="16" rx="8" fill="rgba(255,255,255,0.92)" stroke="{col}" stroke-width="0.8"/>
    <text x="{bx + lbl_w/2:.1f}" y="{lbl_y + 11.2:.1f}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.2" font-weight="700" fill="{col}">{html.escape(box_lbl)}</text>
    {traj_svg}
    <rect x="{x0 + 8}" y="{y0 + h + 6}" width="{w - 16}" height="21" rx="10.5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.0"/>
    <text x="{x0 + w/2}" y="{y0 + h + 20}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.9" font-weight="700" fill="#111827">{html.escape(out_lbl)}</text>
    '''


def _lock_icon(x: float, y: float) -> str:
    """CVPR 논문 스타일 미니 자물쇠(Frozen) 벡터 아이콘."""
    return (
        f'<g transform="translate({x:.1f},{y:.1f})">'
        f'<path d="M2,5 V3.5 A2.5,2.5 0 0 1 7,3.5 V5" fill="none" stroke="#6B7280" stroke-width="1.1"/>'
        f'<rect x="1" y="5" width="7" height="5.5" rx="1" fill="#6B7280"/>'
        f'</g>'
    )


def _train_icon(x: float, y: float, col: str) -> str:
    """CVPR 논문 스타일 미니 학습 가능(Trainable) 벡터 아이콘."""
    return (
        f'<g transform="translate({x:.1f},{y:.1f})">'
        f'<circle cx="4.5" cy="5.5" r="3.8" fill="none" stroke="{col}" stroke-width="1.2"/>'
        f'<circle cx="4.5" cy="5.5" r="1.6" fill="{col}"/>'
        f'</g>'
    )


def _mini_icon(kind: str, x: float, y: float, col: str) -> str:
    """모듈별 특성을 직관적으로 보여주는 논문용 미니 벡터 아이콘."""
    if kind == "dual_enc":
        # 이중 비전 인코더 스택 + 패치 그리드
        return (
            f'<g transform="translate({x},{y})">'
            f'<rect x="0" y="3" width="16" height="16" rx="1.5" fill="#E5E7EB" stroke="#6B7280" stroke-width="1"/>'
            f'<rect x="5" y="0" width="16" height="16" rx="1.5" fill="#FFFFFF" stroke="{col}" stroke-width="1.1"/>'
            f'<line x1="10.3" y1="0" x2="10.3" y2="16" stroke="{col}" stroke-width="0.6" opacity="0.6"/>'
            f'<line x1="15.6" y1="0" x2="15.6" y2="16" stroke="{col}" stroke-width="0.6" opacity="0.6"/>'
            f'<line x1="5" y1="8" x2="21" y2="8" stroke="{col}" stroke-width="0.6" opacity="0.6"/>'
            f'</g>'
        )
    if kind == "florence":
        # Encoder -> Decoder 블록
        return (
            f'<g transform="translate({x},{y})">'
            f'<rect x="0" y="2" width="10" height="16" rx="1.5" fill="#E5E7EB" stroke="#6B7280" stroke-width="1"/>'
            f'<rect x="13" y="2" width="10" height="16" rx="1.5" fill="#FFFFFF" stroke="{col}" stroke-width="1.1"/>'
            f'<line x1="10" y1="10" x2="13" y2="10" stroke="#6B7280" stroke-width="1.1"/>'
            f'</g>'
        )
    if kind == "florence_lora":
        # Encoder -> Decoder + LoRA 저랭크 어댑터 (A·B 다이아몬드)
        return (
            f'<g transform="translate({x},{y})">'
            f'<rect x="0" y="2" width="9" height="16" rx="1.5" fill="#E5E7EB" stroke="#6B7280" stroke-width="1"/>'
            f'<rect x="11" y="2" width="11" height="16" rx="1.5" fill="#FFF7ED" stroke="{col}" stroke-width="1.2"/>'
            f'<polygon points="16.5,5 20,10 16.5,15 13,10" fill="{col}" opacity="0.85"/>'
            f'</g>'
        )
    if kind == "bbox_win":
        # 6-프레임 BBox 스택
        return (
            f'<g transform="translate({x},{y})">'
            f'<rect x="0" y="4" width="18" height="14" rx="1" fill="#F9FAFB" stroke="#9CA3AF" stroke-width="0.9"/>'
            f'<rect x="3" y="1" width="18" height="14" rx="1" fill="#FFFFFF" stroke="{col}" stroke-width="1.1"/>'
            f'<rect x="7" y="4" width="8" height="7" fill="none" stroke="{col}" stroke-width="1.2"/>'
            f'</g>'
        )
    if kind == "text_parse":
        # 문자열 토큰 <loc> 파싱 아이콘
        return (
            f'<g transform="translate({x},{y})">'
            f'<rect x="0" y="1" width="23" height="18" rx="1.5" fill="#F3F4F6" stroke="#6B7280" stroke-width="1"/>'
            f'<text x="11.5" y="13" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.5" font-weight="700" fill="{col}">&lt;/&gt;</text>'
            f'</g>'
        )
    if kind == "softloc_dist":
        # Softmax 확률 분포 종형 곡선 (Soft-Loc Expectation)
        return (
            f'<g transform="translate({x},{y})">'
            f'<line x1="0" y1="18" x2="24" y2="18" stroke="#9CA3AF" stroke-width="0.9"/>'
            f'<path d="M1,18 C6,18 8,3 12,3 C16,3 18,18 23,18" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="1.5"/>'
            f'<line x1="12" y1="3" x2="12" y2="18" stroke="{col}" stroke-width="1.0" stroke-dasharray="2 1.5"/>'
            f'</g>'
        )
    if kind == "compass8":
        # 8방향 이산 나침반
        return (
            f'<g transform="translate({x},{y})">'
            f'<circle cx="11" cy="10" r="9" fill="#F8FAFC" stroke="#9CA3AF" stroke-width="0.9"/>'
            f'<line x1="11" y1="3" x2="11" y2="17" stroke="#CBD5E1" stroke-width="0.8"/>'
            f'<line x1="4" y1="10" x2="18" y2="10" stroke="#CBD5E1" stroke-width="0.8"/>'
            f'<line x1="6" y1="5" x2="16" y2="15" stroke="#CBD5E1" stroke-width="0.8"/>'
            f'<line x1="16" y1="5" x2="6" y2="15" stroke="#CBD5E1" stroke-width="0.8"/>'
            f'<line x1="11" y1="10" x2="11" y2="3" stroke="{col}" stroke-width="2.2" stroke-linecap="round"/>'
            f'<circle cx="11" cy="10" r="2" fill="{col}"/>'
            f'</g>'
        )
    if kind == "flow_traj":
        # 연속 Flow Matching 궤적 벡터 필드
        return (
            f'<g transform="translate({x},{y})">'
            f'<rect x="0" y="1" width="23" height="18" rx="1.5" fill="#FFFFFF" stroke="#E5E7EB" stroke-width="0.9"/>'
            f'<path d="M3,16 Q10,13 19,4" fill="none" stroke="{col}" stroke-width="1.7" stroke-linecap="round"/>'
            f'<path d="M3,12 Q11,10 18,6" fill="none" stroke="{col}" stroke-width="1.0" opacity="0.45"/>'
            f'<circle cx="3" cy="16" r="1.8" fill="#9CA3AF"/>'
            f'<circle cx="19" cy="4" r="2.2" fill="{col}"/>'
            f'</g>'
        )
    return ""


def _arch_box(x: float, y: float, w: float, h: float, title: str, data_ex: str, sub: str, frozen: bool, col: str, icon_kind: str = "") -> str:
    """둥근 모던 아키텍처 카드 (rx=11): [제목 + 상태 아이콘] -> [둥근 데이터 캡슐] -> [보조 설명]."""
    bg = "#F8FAFC" if frozen else "#FFFFFF"
    stroke = "#CBD5E1" if frozen else col
    sw = "1.1" if frozen else "1.5"
    tc = "#334155" if frozen else "#0F172A"
    sc = "#64748B" if frozen else "#475569"
    chip_bg = "#EEF2F6" if frozen else ("#EFF6FF" if col == "#0072B2" else ("#ECFDF5" if col == "#009E73" else "#FFF7ED"))
    chip_fg = "#334155" if frozen else col
    chip_bd = "#CBD5E1" if frozen else col
    status_icon = _lock_icon(x + w - 15, y + 6) if frozen else _train_icon(x + w - 15, y + 6, col)
    left_icon = _mini_icon(icon_kind, x + 8, y + (h - 20) / 2, col) if icon_kind else ""
    tx = x + (36 if icon_kind else 10)
    cw = w - (44 if icon_kind else 20)
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="{bg}" stroke="{stroke}" stroke-width="{sw}"/>'
        f'{left_icon}{status_icon}'
        f'<text x="{tx}" y="{y + 16}" font-family="{PUB_FONT}" font-size="9.3" font-weight="700" fill="{tc}">{html.escape(title)}</text>'
        f'<rect x="{tx}" y="{y + 21}" width="{cw}" height="18" rx="6" fill="{chip_bg}" stroke="{chip_bd}" stroke-opacity="0.45" stroke-width="0.8"/>'
        f'<text x="{tx + 5}" y="{y + 33}" font-family="{PUB_MONO}" font-size="7.4" font-weight="700" fill="{chip_fg}">{html.escape(data_ex)}</text>'
        f'<text x="{tx}" y="{y + 51}" font-family="{PUB_FONT}" font-size="7.9" fill="{sc}">{html.escape(sub)}</text>'
    )


def _sg_badge(cx: float, cy: float) -> str:
    """학회 표준 Stop-Gradient (SG) 둥근 캡슐 마커."""
    return (
        f'<rect x="{cx - 13}" y="{cy - 8.5}" width="26" height="17" rx="8.5" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.1"/>'
        f'<text x="{cx}" y="{cy + 3.0}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.0" font-weight="700" fill="#475569">SG</text>'
    )


def _sparkbar(x: float, y: float, w: float, pct: float, col: str) -> str:
    """테이블 핵심 지표용 둥근 캡슐 프로그레스 바."""
    fw = max(4.0, w * max(0.0, min(1.0, pct)))
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="5" rx="2.5" fill="#E2E8F0"/>'
        f'<rect x="{x}" y="{y}" width="{fw:.1f}" height="5" rx="2.5" fill="{col}"/>'
    )


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson 신뢰구간(백분율)을 계산한다."""
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h) * 100.0, min(1.0, c + h) * 100.0


def _omni_robot_icon(x: float, y: float, col: str) -> str:
    """선명한 3-DoF Kiwi-Drive 옴니휠 로봇 벡터 아이콘."""
    return (
        f'<g transform="translate({x},{y})">'
        f'<circle cx="17" cy="21" r="13.5" fill="#F8FAFC" stroke="{col}" stroke-width="1.4"/>'
        f'<rect x="13" y="5" width="8" height="3.4" rx="1.7" fill="{col}"/>'
        f'<rect x="3" y="25" width="8" height="3.4" rx="1.7" fill="{col}" transform="rotate(-60 7 26.6)"/>'
        f'<rect x="23" y="25" width="8" height="3.4" rx="1.7" fill="{col}" transform="rotate(60 27 26.6)"/>'
        f'<line x1="17" y1="21" x2="17" y2="11" stroke="#111827" stroke-width="1.6" stroke-linecap="round"/>'
        f'<polygon points="17,8.8 14.4,13 19.6,13" fill="#111827"/>'
        f'<circle cx="17" cy="21" r="2.3" fill="#111827"/>'
        f'</g>'
    )


def _output_robot_box(y: float, bh: float, col: str, l1: str, l2: str, l3: str) -> str:
    """Figure 1 (c) 우측 둥근 Output 모듈 카드."""
    tint = "#EFF6FF" if col == "#0072B2" else ("#ECFDF5" if col == "#009E73" else "#FFF7ED")
    return (
        f'<rect x="926" y="{y}" width="138" height="{bh}" rx="11" fill="{tint}" fill-opacity="0.45" stroke="{col}" stroke-width="1.4"/>'
        f'{_omni_robot_icon(932, y + 9, col)}'
        f'<text x="971" y="{y+18}" font-family="{PUB_FONT}" font-size="9.0" font-weight="700" fill="{col}">{html.escape(l1)}</text>'
        f'<text x="971" y="{y+33}" font-family="{PUB_MONO}" font-size="7.5" fill="#111827">{html.escape(l2)}</text>'
        f'<text x="971" y="{y+49}" font-family="{PUB_FONT}" font-size="7.6" fill="#475569">{html.escape(l3)}</text>'
    )


def build_01_profile_roadmap() -> None:
    """Figure 1: Modern Academic Summary — (a) Same-Frame Rollout, (b) Standardized VLA Matrix, (c) Architecture."""
    W, H = 1100, 995
    same_img_uri = _b64_img("docs/v5/figures/inline/99f9060660c1394c.jpg")

    C1, C2, C3 = "#0072B2", "#009E73", "#D55E00"
    INK, MUT, RULE = "#111827", "#4B5563", "#D1D5DB"

    # (a) 3개 동일 프레임 패널 (H=1 이산 vs H=8 연속 곡선 롤아웃)
    pw, ph = 326, 146
    px1, px2, px3 = 36, 387, 738
    py = 68

    f1 = _draw_pub_frame(
        px1, py, pw, ph, same_img_uri, "pubG1",
        (0.281, 0.645, 0.027), C1, "",
        "Stage 1 · EGVLA-1 (On-Board Discrete MLP)",
        "OWLv2 cx=0.281", 0.0,
        "Action: FORWARD [1.15, 0.00] (0.0 deg, H=1)",
        chunk_h=1,
    )
    f2 = _draw_pub_frame(
        px2, py, pw, ph, same_img_uri, "pubG2",
        (0.280, 0.645, 0.030), C2, "",
        "Stage 2 · EGVLA-2 (Zero-Shot Flow-Matching)",
        "F2 <loc> cx=0.280", -26.4,
        "Action: [0.64, -0.32] (-26.4 deg, H=8)",
        chunk_h=8,
    )
    f3 = _draw_pub_frame(
        px3, py, pw, ph, same_img_uri, "pubG3",
        (0.294, 0.646, 0.023), C3, "5 3",
        "Stage 3 · EGVLA-3 (Soft-Loc End-to-End VLA)",
        "Soft-Loc cx=0.294", -28.8,
        "Action: [0.59, -0.32] (-28.8 deg, H=8)",
        chunk_h=8,
    )

    # (b) 둥근 컨테이너 기반 표준 VLA 벤치마크 비교표 (비교군 명시)
    rows = [
        ("VLA Paradigm", "Modular 2-Stage VLA", "Modular 2-Stage VLA", "End-to-End VLA (Soft-Loc)", None),
        ("Key Progression (vs.)", "vs. Cloud / Heavy VLM Nav", "vs. EGVLA-1 (Seen Only, H=1)", "vs. EGVLA-2 (SG) & Hidden E2E", None),
        ("VLM Backbone", "OWLv2 + Kosmos-2 (Frozen)", "Florence-2-base (Frozen)", "Florence-2-base (Decoder LoRA r=4)", None),
        ("Spatial Bottleneck", "Explicit 2D BBox + Vis Proj. (SG)", "Autoregressive <loc> BBox (SG)", "Soft-Loc Token Expectation", None),
        ("Action Space & Horizon", "8-Way Discrete Base Cmd (H=1)", "Cont. 2D Velocity [vx, vy] (H=8)", "Cont. 2D Velocity [vx, vy] (H=8)", None),
        ("Trainable / Total Params", "1.13M / 459.3M (0.25%)", "0.72M / 232M (0.31%, FM Head)", "1.02M / 232M (0.44%, Head+LoRA)", None),
        ("Evaluation Regime", "Closed-Loop · On-Board Orin NX", "Closed-Loop · Robot + GPU Server", "Offline Replay · 1,458 Real Frames", None),
        ("Closed-Loop Success (SR)", "92.0% (276/300; In-Dist. 95.0%)", "100% (45/45 main; 30/30 pilot)", "Not Yet Tested (Offline Only)", (0.92, 1.0, None)),
        ("Zero-Shot Unseen SR", "N/A (Single-Object Fixed Prompt)", "100% (15/15 Chair; 0.0% Collision)", "N/A (Offline Arrival Stop: 97.7%)", (None, 1.0, None)),
        ("Bg-Swap Policy Flip (↓)", "N/A", "27.4% -> 0.0% (50% Feat. Swap)", "14.9% -> 0.0% (Soft-Loc Bottleneck)", None),
        ("VLM Latency / Ctrl Rate", "1.96s fp32 (1.02s fp16) / 10Hz ZOH", "397 ms Real (~2.5 Hz) / 283 ms GPU", "297 ms GPU (~3.4 Hz, Offline)", None),
    ]

    tx0, tx1, tx2, tx3 = 48, 242, 520, 798
    ty0 = 302
    rh = 27.5
    bot_y = ty0 + 28 + len(rows) * rh - 8
    tbl_svg = [
        _sec_hdr(36, 268, 1064, "b", "Standardized VLA Architectural &amp; Empirical Comparison Across Generations", C1, "#EFF6FF"),
        f'<rect x="36" y="{ty0-20}" width="1028" height="{bot_y - (ty0-20):.1f}" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<rect x="37" y="{ty0-19}" width="1026" height="29" rx="11" fill="#F8FAFC"/>',
        f'<line x1="37" y1="{ty0+10}" x2="1063" y2="{ty0+10}" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<text x="{tx0}" y="{ty0}" font-family="{PUB_FONT}" font-size="10.4" font-weight="700" fill="{INK}">VLA Metric / Criterion</text>',
        _pill(tx1, ty0 - 13, 148, 18, "EGVLA-1 (JKSCI 2026)", C1, "#EFF6FF", C1, 8.6),
        _pill(tx2, ty0 - 13, 124, 18, "EGVLA-2 (Gen 2)", C2, "#ECFDF5", C2, 8.6),
        _pill(tx3, ty0 - 13, 124, 18, "EGVLA-3 (Gen 3)", C3, "#FFF7ED", C3, 8.6),
    ]

    for i, (crit, v1, v2, v3, bars) in enumerate(rows):
        ry = ty0 + 29 + i * rh
        if i % 2 == 1:
            tbl_svg.append(f'<rect x="42" y="{ry-18:.1f}" width="1016" height="{rh-2:.1f}" rx="6" fill="#F8FAFC"/>')
        if i == 6:
            tbl_svg.append(f'<line x1="46" y1="{ry-19:.1f}" x2="1054" y2="{ry-19:.1f}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="4 3"/>')
        tbl_svg.append(f'<text x="{tx0}" y="{ry:.1f}" font-family="{PUB_FONT}" font-size="9.9" font-weight="700" fill="{INK}">{html.escape(crit)}</text>')
        for j, (xv, val, col) in enumerate(((tx1, v1, C1), (tx2, v2, C2), (tx3, v3, C3))):
            if i == 0:
                pbg = "#EFF6FF" if j == 0 else ("#ECFDF5" if j == 1 else "#FFF7ED")
                pw_p = 128 if j < 2 else 156
                tbl_svg.append(_pill(xv, ry - 12.5, pw_p, 17, val, col, pbg, "", 8.2))
                continue
            if i == 1:
                tbl_svg.append(f'<text x="{xv}" y="{ry:.1f}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{col}">{html.escape(val)}</text>')
                continue
            fill_c = MUT if val.startswith(("N/A", "Not Yet")) else INK
            fw = "700" if any(k in val for k in ("92.0%", "100%", "0.0%", "End-to-End")) else "400"
            tbl_svg.append(f'<text x="{xv}" y="{ry - (2.5 if bars and bars[j] is not None else 0):.1f}" font-family="{PUB_FONT}" font-size="9.6" font-weight="{fw}" fill="{fill_c}">{html.escape(val)}</text>')
            if bars and bars[j] is not None:
                tbl_svg.append(_sparkbar(xv, ry + 2.5, 124, bars[j], col))

    # (c) 3단 둥근 아키텍처 카드 & 곡선 그래디언트 흐름
    cy_hdr = bot_y + 30
    bh = 60
    r1y, r2y, r3y = cy_hdr + 26, cy_hdr + 108, cy_hdr + 190

    def _arrow(x1: float, y: float, x2: float, col: str = "#475569", lbl: str = "") -> str:
        s = f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{col}" stroke-width="1.4" stroke-linecap="round" marker-end="url(#pubArr)"/>'
        if lbl:
            s += f'<text x="{(x1+x2)/2:.1f}" y="{y - 5}" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.4" fill="{MUT}">{html.escape(lbl)}</text>'
        return s

    def _input_thumb(y: float, cid: str, prompt_txt: str) -> str:
        return (
            f'<rect x="104" y="{y}" width="122" height="{bh}" rx="11" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.2"/>'
            f'<clipPath id="{cid}"><rect x="110" y="{y+7}" width="44" height="46" rx="6"/></clipPath>'
            f'<image href="{same_img_uri}" x="110" y="{y+7}" width="44" height="46" preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>'
            f'<rect x="110" y="{y+7}" width="44" height="46" rx="6" fill="none" stroke="#CBD5E1" stroke-width="0.8"/>'
            f'<text x="159" y="{y+18}" font-family="{PUB_FONT}" font-size="9.0" font-weight="700" fill="{INK}">RGB+Text</text>'
            f'<text x="159" y="{y+33}" font-family="{PUB_FONT}" font-size="8.0" fill="{MUT}">{html.escape(prompt_txt)}</text>'
            f'<text x="159" y="{y+49}" font-family="{PUB_MONO}" font-size="7.4" fill="#64748B">1280x720</text>'
        )

    arch_svg = [
        _sec_hdr(36, cy_hdr, 1064, "c", "Architecture, Tensor Flow &amp; Gradient Path Comparison", C2, "#ECFDF5"),
        _lock_icon(646, cy_hdr - 10),
        f'<text x="659" y="{cy_hdr - 1}" font-family="{PUB_FONT}" font-size="9.2" fill="{MUT}">Frozen</text>',
        _train_icon(708, cy_hdr - 10, INK),
        f'<text x="721" y="{cy_hdr - 1}" font-family="{PUB_FONT}" font-size="9.2" fill="{MUT}">Trainable</text>',
        _sg_badge(790, cy_hdr - 4),
        f'<text x="808" y="{cy_hdr - 1}" font-family="{PUB_FONT}" font-size="9.2" fill="{MUT}">Stop-Gradient</text>',
        f'<line x1="892" y1="{cy_hdr - 4}" x2="922" y2="{cy_hdr - 4}" stroke="{C3}" stroke-width="1.6" stroke-dasharray="4 2" stroke-linecap="round" marker-end="url(#gradArr)"/>',
        f'<text x="928" y="{cy_hdr - 1}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{C3}">Action Backprop</text>',

        # Row 1: EGVLA-1
        _pill(36, r1y + 12, 60, 20, "EGVLA-1", C1, "#EFF6FF", C1, 8.6),
        f'<text x="66" y="{r1y + 45}" text-anchor="middle" font-family="{PUB_FONT}" font-size="8.0" fill="{MUT}">Modular</text>',
        _input_thumb(r1y, "inG1", "fixed noun"),
        _arrow(226, r1y + 30, 248),
        _arch_box(250, r1y, 206, bh, "OWLv2 + Kosmos-2", "box=[0.28,0.65,0.03]", "Frozen (458M · 1.96s fp32)", True, C1, "dual_enc"),
        _arrow(456, r1y + 30, 512),
        _sg_badge(484, r1y + 30),
        _arch_box(514, r1y, 180, bh, "2D BBox + Vis Proj.", "x: float[6x260]=1560d", "6-Frame History Window", False, C1, "bbox_win"),
        _arrow(694, r1y + 30, 718),
        _arch_box(720, r1y, 182, bh, "Discrete MLP Policy", "argmax(p[8]) -> cls=1", "1.13M (0.25%) · H=1", False, C1, "compass8"),
        _arrow(902, r1y + 30, 924),
        _output_robot_box(r1y, bh, C1, "FORWARD", "[1.15, 0.0, 0.0]", "10Hz ZOH ctrl"),

        # Row 2: EGVLA-2
        _pill(36, r2y + 12, 60, 20, "EGVLA-2", C2, "#ECFDF5", C2, 8.6),
        f'<text x="66" y="{r2y + 45}" text-anchor="middle" font-family="{PUB_FONT}" font-size="8.0" fill="{MUT}">Modular</text>',
        _input_thumb(r2y, "inG2", "open-vocab"),
        _arrow(226, r2y + 30, 248),
        _arch_box(250, r2y, 206, bh, "Florence-2 (0.23B)", "\"<loc_217><loc_540>..\"", "Frozen VLM (283ms fp16)", True, C2, "florence"),
        _arrow(456, r2y + 30, 512),
        _sg_badge(484, r2y + 30),
        _arch_box(514, r2y, 180, bh, "Parsed <loc> BBox", "b=[0.28,0.65,0.03,1]", "3-Frame BBox(12d)+768d", True, C2, "text_parse"),
        _arrow(694, r2y + 30, 718),
        _arch_box(720, r2y, 182, bh, "Flow-Matching Policy", "v_t: float[8x2] (H=8)", "0.72M + 50% Feat. Swap", False, C2, "flow_traj"),
        _arrow(902, r2y + 30, 924),
        _output_robot_box(r2y, bh, C2, "[0.64, -0.32]", "-26.4 deg + Ramp", "397ms · 0% Coll."),

        # Row 3: EGVLA-3
        _pill(36, r3y + 12, 60, 20, "EGVLA-3", C3, "#FFF7ED", C3, 8.6),
        f'<text x="66" y="{r3y + 45}" text-anchor="middle" font-family="{PUB_FONT}" font-size="8.0" fill="{MUT}">End-to-End</text>',
        _input_thumb(r3y, "inG3", "open-vocab"),
        _arrow(226, r3y + 30, 248),
        _arch_box(250, r3y, 206, bh, "Florence-2 (Dec. LoRA)", "z: float[4x1000] logit", "LoRA r=4 (0.30M) + KV", False, C3, "florence_lora"),
        _arrow(456, r3y + 30, 512, C3, "logits"),
        _arch_box(514, r3y, 180, bh, "Soft-Loc Bottleneck", "u=sum(softmax(z)*i/1k)", "0% Parse · Token Expect.", False, C3, "softloc_dist"),
        _arrow(694, r3y + 30, 718, C3, "feat"),
        _arch_box(720, r3y, 182, bh, "Flow-Matching Policy", "v_t: float[8x2] (H=8)", "0.72M E2E + KL Reg.", False, C3, "flow_traj"),
        _arrow(902, r3y + 30, 924, C3),
        _output_robot_box(r3y, bh, C3, "[0.59, -0.32]", "-28.8 deg E2E", "297ms Offline"),

        # Smooth Rounded-Corner Gradient Backprop Curve + Pill Label
        f'<path d="M 811,{r3y + bh} Q 811,{r3y + bh + 22} 789,{r3y + bh + 22} L 375,{r3y + bh + 22} Q 353,{r3y + bh + 22} 353,{r3y + bh + 3}" fill="none" stroke="{C3}" stroke-width="1.6" stroke-dasharray="5 3" stroke-linecap="round" marker-end="url(#gradArr)"/>',
        _pill(488, r3y + bh + 13, 224, 18, "End-to-End Gradient Flow (L_action)", C3, "#FFF7ED", "#FDBA74", 8.4),
    ]

    svg_str = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <marker id="pubArr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
      <path d="M0,0.8 L5.2,3 L0,5.2 Z" fill="#475569"/>
    </marker>
    <marker id="gradArr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
      <path d="M0,0.8 L5.2,3 L0,5.2 Z" fill="{C3}"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {_sec_hdr(36, 34, 1064, "a", "Same-Frame Policy Rollout (Single-Frame Snapshot)  —  Prompt: &quot;go to the gray basket&quot; (cx = 0.28)", C1, "#EFF6FF")}
  {f1}
  {f2}
  {f3}
  {"".join(tbl_svg)}
  {"".join(arch_svg)}
</svg>'''
    _save_svg_and_png("01_profile_roadmap", svg_str)


def build_02_edgeground_vla_v1_v2() -> None:
    """Figure 2: Closed-Loop Real-Robot Benchmarks, Latency Separation & Offline Audits."""
    W, H = 1100, 684
    eg1_uri = _b64_img("docs/v5/figures/test_track_photo.png")
    bsk_uri = _b64_img("docs/v5/figures/real_1125/20261125_152041_바구니_trackF_center.jpg")
    chr_uri = _b64_img("docs/v5/figures/real_1125/20261125_155938_의자_trackF_center.jpg")

    C1, C2, C3 = "#0072B2", "#009E73", "#D55E00"
    INK, MUT, RULE = "#111827", "#4B5563", "#D1D5DB"

    # ── Panel (a): EGVLA-1 Paper Testbed Photo + On-Board Closed-Loop SR (95% Wilson CI) ──
    ay_top, ay_bot = 108, 272
    ah = ay_bot - ay_top
    bars_a = [
        ("In-Dist.\n(0 cm)", 95, 100, C1, 1.0),
        ("OOD Left\n(-50 cm)", 91, 100, C1, 0.78),
        ("OOD Right\n(+50 cm)", 90, 100, C1, 0.78),
        ("Overall\n(N=300)", 276, 300, "#1E293B", 0.92),
    ]
    a_svg = [
        _sec_hdr(36, 34, 526, "a", "EGVLA-1: On-Board SR (Jetson Orin NX, 95% CI)", C1, "#EFF6FF", "Stage 1 · Baseline"),
        # EGVLA-1 논문 실기 트랙 사진 카드 (좌측)
        f'<text x="38" y="61" font-family="{PUB_FONT}" font-size="9.0" font-weight="700" fill="{C1}">JKSCI Paper Testbed (Serbot 2)</text>',
        f'<clipPath id="fig2Eg1"><rect x="36" y="68" width="136" height="196" rx="10"/></clipPath>',
        f'<image href="{eg1_uri}" x="36" y="68" width="136" height="196" preserveAspectRatio="xMidYMid slice" clip-path="url(#fig2Eg1)"/>',
        f'<rect x="36" y="68" width="136" height="196" rx="10" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>',
        _pill(42, 241, 124, 17, "Orin NX · 300 Trials", C1, "rgba(255,255,255,0.93)", C1, 7.6, True),
        # 우측 스펙 박스 + 4개 바 차트
        f'<rect x="196" y="50" width="330" height="38" rx="10" fill="#EFF6FF" fill-opacity="0.55" stroke="{C1}" stroke-width="1.0"/>',
        f'<text x="208" y="65" font-family="{PUB_FONT}" font-size="8.6" font-weight="700" fill="{C1}">Trainable: 1.13M / 459.3M (0.25%) · JKSCI 2026</text>',
        f'<text x="208" y="79" font-family="{PUB_FONT}" font-size="7.7" fill="{MUT}">VLM 1.96s fp32 (1.02s fp16) · ~1.3Hz update @ 10Hz ctrl</text>',
    ]
    for pct in (0, 50, 80, 100):
        yy = ay_bot - ah * (pct / 100.0)
        dash = ' stroke-dasharray="3 2"' if pct > 0 else ""
        scol = "#334155" if pct == 0 else "#E2E8F0"
        a_svg.append(f'<line x1="208" y1="{yy:.1f}" x2="522" y2="{yy:.1f}" stroke="{scol}" stroke-width="1.0"{dash}/>')
        a_svg.append(f'<text x="203" y="{yy+3:.1f}" text-anchor="end" font-family="{PUB_MONO}" font-size="8.2" fill="{MUT}">{pct}%</text>')
    a_svg.append(f'<line x1="208" y1="{ay_top}" x2="208" y2="{ay_bot}" stroke="#334155" stroke-width="1.0"/>')

    for i, (lbl, k, n, col, op) in enumerate(bars_a):
        val = 100.0 * k / n
        lo, hi = _wilson_ci(k, n)
        bx = 224 + i * 74
        bw = 44
        bh = ah * (val / 100.0)
        by = ay_bot - bh
        ylo = ay_bot - ah * (lo / 100.0)
        yhi = ay_bot - ah * (hi / 100.0)
        cx_b = bx + bw / 2
        a_svg.append(f'<clipPath id="barClip{i}"><rect x="{bx}" y="{by:.1f}" width="{bw}" height="{bh + 8:.1f}" rx="7"/></clipPath>')
        a_svg.append(f'<rect x="{bx}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" fill-opacity="{op}" clip-path="url(#barClip{i})"/>')
        a_svg.append(f'<line x1="{cx_b}" y1="{yhi:.1f}" x2="{cx_b}" y2="{ylo:.1f}" stroke="#0F172A" stroke-width="1.5"/>')
        a_svg.append(f'<line x1="{cx_b-5}" y1="{yhi:.1f}" x2="{cx_b+5}" y2="{yhi:.1f}" stroke="#0F172A" stroke-width="1.5" stroke-linecap="round"/>')
        a_svg.append(f'<line x1="{cx_b-5}" y1="{ylo:.1f}" x2="{cx_b+5}" y2="{ylo:.1f}" stroke="#0F172A" stroke-width="1.5" stroke-linecap="round"/>')
        a_svg.append(f'<text x="{cx_b}" y="{yhi-5:.1f}" text-anchor="middle" font-family="{PUB_MONO}" font-size="9.0" font-weight="700" fill="{INK}">{val:.1f}%</text>')
        a_svg.append(f'<text x="{cx_b}" y="{ylo+13:.1f}" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.4" fill="#FFFFFF">{k}/{n}</text>')
        l1, l2 = lbl.split("\n")
        a_svg.append(f'<text x="{cx_b}" y="{ay_bot+16}" text-anchor="middle" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">{l1}</text>')
        a_svg.append(f'<text x="{cx_b}" y="{ay_bot+28}" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.8" fill="{MUT}">{l2}</text>')

    # ── Panel (b): EGVLA-2 Closed-Loop Multi-Object SR & Collision Rate ──
    b_svg = [
        _sec_hdr(564, 34, 1064, "b", "EGVLA-2: Zero-Shot SR &amp; Collision Rate", C2, "#ECFDF5", "Stage 2 · Multi-Obj"),
        f'<text x="566" y="61" font-family="{PUB_FONT}" font-size="9.4" font-weight="700" fill="{C2}">Seen Object: Basket (SR 30/30 · 0% Collision)</text>',
        f'<clipPath id="fig2Bsk"><rect x="564" y="68" width="240" height="132" rx="10"/></clipPath>',
        f'<image href="{bsk_uri}" x="564" y="68" width="240" height="132" preserveAspectRatio="xMidYMid slice" clip-path="url(#fig2Bsk)"/>',
        f'<rect x="564" y="68" width="240" height="132" rx="10" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>',
        f'<rect x="572" y="177" width="156" height="18" rx="9" fill="rgba(255,255,255,0.92)" stroke="{C2}" stroke-width="0.8"/>',
        f'<text x="650" y="189" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.0" font-weight="700" fill="{C2}">stop_area=0.295 · 397 ms</text>',
        # 사진 2: 미학습 의자
        f'<text x="826" y="61" font-family="{PUB_FONT}" font-size="9.4" font-weight="700" fill="{C2}">Zero-Shot Unseen: Chair (SR 15/15 · 0% Collision)</text>',
        f'<clipPath id="fig2Chr"><rect x="824" y="68" width="240" height="132" rx="10"/></clipPath>',
        f'<image href="{chr_uri}" x="824" y="68" width="240" height="132" preserveAspectRatio="xMidYMid slice" clip-path="url(#fig2Chr)"/>',
        f'<rect x="824" y="68" width="240" height="132" rx="10" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>',
        f'<rect x="832" y="177" width="156" height="18" rx="9" fill="rgba(255,255,255,0.92)" stroke="{C2}" stroke-width="0.8"/>',
        f'<text x="910" y="189" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.0" font-weight="700" fill="{C2}">stop_area=0.287 · 411 ms</text>',
        # 하단 둥근 충돌률 카드
        f'<rect x="564" y="210" width="500" height="74" rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.0"/>',
        f'<text x="576" y="227" font-family="{PUB_FONT}" font-size="9.3" font-weight="700" fill="{INK}">Closed-Loop Collision Rate (N = 45 trials each, Wheeled Robot + GPU Server)</text>',
        f'<text x="576" y="249" font-family="{PUB_FONT}" font-size="8.8" fill="{MUT}">No Velocity Ramp (11/16)</text>',
        f'<rect x="724" y="239" width="204" height="13" rx="6.5" fill="#E2E8F0"/>',
        f'<rect x="724" y="239" width="204" height="13" rx="6.5" fill="{C3}"/>',
        _pill(936, 237, 116, 17, "13.3% (6/45)", C3, "#FFF7ED", "#FDBA74", 8.0, True),
        f'<text x="576" y="272" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Linear Decel Ramp (11/25)</text>',
        f'<rect x="724" y="262" width="204" height="13" rx="6.5" fill="#E2E8F0"/>',
        f'<rect x="724" y="262" width="10" height="13" rx="5" fill="{C2}"/>',
        _pill(936, 260, 116, 17, "0.0%  (0/45)", C2, "#ECFDF5", "#6EE7B7", 8.0, True),
        f'<text x="566" y="300" font-family="{PUB_FONT}" font-size="8.2" fill="{MUT}">* Closer-approach pilot (11/30, stop_area=0.28): 30/30 goal reached (15 basket, 15 chair; 0 contact).</text>',
    ]

    # ── Panel (c): VLM Decoding Latency Breakdown (2개의 둥근 그룹 카드) ──
    c_svg = [
        _sec_hdr(36, 352, 526, "c", "VLM Policy Latency (Compute Separated)", C1, "#EFF6FF", "Stage 2 · Speedup"),
        # Group 1 Card
        f'<rect x="36" y="374" width="490" height="102" rx="11" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.1"/>',
        f'<text x="50" y="394" font-family="{PUB_FONT}" font-size="9.4" font-weight="700" fill="{INK}">Isolated GPU Benchmark (GB10, 330 real frames)</text>',
        f'<text x="50" y="420" font-family="{PUB_FONT}" font-size="8.8" fill="{MUT}">Beam Search (beam=3, fp32)</text>',
        f'<rect x="206" y="410" width="200" height="13" rx="6.5" fill="#E2E8F0"/>',
        f'<rect x="206" y="410" width="{200.0*(590.7/960.0):.1f}" height="13" rx="6.5" fill="#94A3B8"/>',
        f'<text x="416" y="420" font-family="{PUB_MONO}" font-size="8.5" font-weight="700" fill="{MUT}">590.7 ms</text>',
        f'<text x="50" y="452" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Greedy Decode (beam=1, fp16)</text>',
        f'<rect x="206" y="442" width="200" height="13" rx="6.5" fill="#E2E8F0"/>',
        f'<rect x="206" y="442" width="{200.0*(283.0/960.0):.1f}" height="13" rx="6.5" fill="{C1}"/>',
        _pill(414, 439.5, 102, 18, "283 ms (2.09x)", C1, "#EFF6FF", C1, 7.8, True),

        # Group 2 Card
        f'<rect x="36" y="488" width="490" height="102" rx="11" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.1"/>',
        f'<text x="50" y="508" font-family="{PUB_FONT}" font-size="9.4" font-weight="700" fill="{INK}">Closed-Loop Robot Serving (Wi-Fi + GPU Server, N = 45)</text>',
        f'<text x="50" y="534" font-family="{PUB_FONT}" font-size="8.8" fill="{MUT}">Beam Search (beam=3, fp32)</text>',
        f'<rect x="206" y="524" width="200" height="13" rx="6.5" fill="#E2E8F0"/>',
        f'<rect x="206" y="524" width="{200.0*(945.0/960.0):.1f}" height="13" rx="6.5" fill="#94A3B8"/>',
        f'<text x="416" y="534" font-family="{PUB_MONO}" font-size="8.5" font-weight="700" fill="{MUT}">~945 ms (1.1Hz)</text>',
        f'<text x="50" y="566" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Greedy Decode (beam=1, fp16)</text>',
        f'<rect x="206" y="556" width="200" height="13" rx="6.5" fill="#E2E8F0"/>',
        f'<rect x="206" y="556" width="{200.0*(397.1/960.0):.1f}" height="13" rx="6.5" fill="{C2}"/>',
        _pill(414, 553.5, 102, 18, "397 ms (2.5Hz)", C2, "#ECFDF5", C2, 7.8, True),

        f'<text x="36" y="614" font-family="{PUB_FONT}" font-size="8.4" fill="{MUT}">* Greedy fp16 decoding retains 99.7% BBox agreement vs. beam=3 (cx MAE 0.0016; 285.3 ms E2E on GB10).</text>',
    ]

    # ── Panel (d): Proximity Velocity Ramp + Rounded Safety Audit Card ──
    gx0, gy0, gw, gh = 610, 384, 442, 104
    def _gx(a: float) -> float:
        return gx0 + gw * (a / 0.30)
    def _gy(v: float) -> float:
        return gy0 + gh * (1.0 - v)

    d_svg = [
        _sec_hdr(564, 352, 1064, "d", "Velocity Ramp &amp; Language Safety Audits", C2, "#ECFDF5", "Stage 3 · Safety"),
        f'<rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" rx="9" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<rect x="{_gx(0.14):.1f}" y="{gy0+1}" width="{_gx(0.25)-_gx(0.14):.1f}" height="{gh-2}" rx="4" fill="#ECFDF5" opacity="0.85"/>',
        f'<line x1="{gx0+4}" y1="{gy0+gh}" x2="{gx0+gw-4}" y2="{gy0+gh}" stroke="#334155" stroke-width="1.0"/>',
        f'<polyline points="{_gx(0.0):.1f},{_gy(1.0):.1f} {_gx(0.25):.1f},{_gy(1.0):.1f} {_gx(0.25):.1f},{_gy(0.0):.1f}" fill="none" stroke="{C3}" stroke-width="1.6" stroke-dasharray="4 3"/>',
        f'<path d="M {_gx(0.0):.1f},{_gy(1.0):.1f} L {_gx(0.132):.1f},{_gy(1.0):.1f} Q {_gx(0.142):.1f},{_gy(1.0):.1f} {_gx(0.15):.1f},{_gy(0.92):.1f} L {_gx(0.238):.1f},{_gy(0.12):.1f} L {_gx(0.238):.1f},{_gy(0.0):.1f}" fill="none" stroke="{C2}" stroke-width="2.6" stroke-linecap="round"/>',
        f'<circle cx="{_gx(0.238):.1f}" cy="{_gy(0.12):.1f}" r="4.5" fill="{C2}" stroke="#FFFFFF" stroke-width="1.3"/>',
        _pill(_gx(0.238) - 122, _gy(0.12) - 8, 114, 16, "Policy Stop (a=0.238)", C2, "#FFFFFF", C2, 7.4, True),
        f'<text x="{_gx(0.015):.1f}" y="{gy0+15}" font-family="{PUB_FONT}" font-size="8.0" fill="{C3}">--- Hard Stop Only (13.3% collision, 6/45)</text>',
        f'<text x="{_gx(0.015):.1f}" y="{gy0+28}" font-family="{PUB_FONT}" font-size="8.0" font-weight="700" fill="{C2}">— Linear Ramp (0.14-&gt;0.25, 0.0% collision)</text>',
        f'<text x="{_gx(0.0):.1f}" y="{gy0+gh+13}" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.8" fill="{MUT}">0.00</text>',
        f'<text x="{_gx(0.14):.1f}" y="{gy0+gh+13}" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.8" fill="{C2}">0.14 (Ramp)</text>',
        f'<text x="{_gx(0.25):.1f}" y="{gy0+gh+13}" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.8" fill="{INK}">0.25 (Cut-off)</text>',
        f'<text x="{_gx(0.30):.1f}" y="{gy0+gh+13}" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.8" fill="{MUT}">0.30</text>',
        f'<text x="{gx0-6}" y="{gy0+8}" text-anchor="end" font-family="{PUB_MONO}" font-size="7.8" fill="{MUT}">1.0x</text>',
        f'<text x="{gx0-6}" y="{gy0+gh}" text-anchor="end" font-family="{PUB_MONO}" font-size="7.8" fill="{MUT}">0.0x</text>',
        # 하단 둥근 오프라인 조향·안전 검증 카드
        f'<rect x="564" y="514" width="500" height="114" rx="11" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.1"/>',
        f'<rect x="565" y="515" width="498" height="24" rx="10" fill="#F8FAFC"/>',
        f'<line x1="565" y1="539" x2="1063" y2="539" stroke="#E2E8F0" stroke-width="1.0"/>',
        f'<text x="576" y="531" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Offline Diagnostic Metric</text>',
        f'<text x="794" y="531" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{MUT}">Unaligned Baseline</text>',
        f'<text x="926" y="531" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{C1}">Aligned / Gated</text>',
        f'<text x="576" y="558" font-family="{PUB_FONT}" font-size="8.7" font-weight="700" fill="{INK}">Action Direction MAE (L/R Agree.)</text>',
        f'<text x="794" y="558" font-family="{PUB_MONO}" font-size="8.3" fill="{MUT}">25.13 deg (ENC-E2E)</text>',
        _pill(922, 545, 130, 18, "0.54 deg (98.7%)", C1, "#EFF6FF", "", 8.0, True),
        f'<rect x="570" y="568" width="488" height="25" rx="6" fill="#F8FAFC"/>',
        f'<text x="576" y="584" font-family="{PUB_FONT}" font-size="8.7" font-weight="700" fill="{INK}">Negative-Instruction Stop Rate *</text>',
        f'<text x="794" y="584" font-family="{PUB_MONO}" font-size="8.3" fill="{MUT}">0.0% (Vision-Only)</text>',
        _pill(922, 571.5, 130, 18, "99.5% (10-seed)", C2, "#ECFDF5", "", 8.0, True),
        f'<text x="576" y="611" font-family="{PUB_FONT}" font-size="8.7" font-weight="700" fill="{INK}">Horizontal-Flip BBox Robustness *</text>',
        f'<text x="794" y="611" font-family="{PUB_MONO}" font-size="8.3" fill="{MUT}">86.0% (No Aug.)</text>',
        _pill(922, 598, 130, 18, "94.3% (+BBox Aug)", C1, "#EFF6FF", "", 8.0, True),
        f'<text x="566" y="644" font-family="{PUB_FONT}" font-size="8.0" fill="{MUT}">* Separate text-conditioned head variant (1,536-d) evaluated in 10-seed offline session replay.</text>',
    ]

    svg_str = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {"".join(a_svg)}
  {"".join(b_svg)}
  {"".join(c_svg)}
  {"".join(d_svg)}
</svg>'''
    _save_svg_and_png("02_edgeground_vla_v1_v2", svg_str)


def _draw_pub_diag_scene(
    x0: float, y0: float, w: float, h: float, sc: dict,
    items: list[tuple[str, str, str, float]],
) -> str:
    """둥근 카메라 프레임 + 캡슐 배지 + 곡선 롤아웃 오버레이."""
    img_uri = _b64_img(f"docs/v5/{sc['img_src']}")
    cid = f"pubdiag_{sc['id']}"
    elems = [
        f'<clipPath id="{cid}"><rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="11"/></clipPath>',
        f'<image href="{img_uri}" x="{x0}" y="{y0}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>',
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="11" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>',
    ]
    bb = sc["bbox"]
    side = math.sqrt(max(0.002, float(bb[2])))
    bw = min(0.90, side * 1.15) * w
    bh = min(0.90, side / 1.15) * h
    bx = x0 + max(5.0, min(w - bw - 5.0, float(bb[0]) * w - bw / 2.0))
    by = y0 + max(5.0, min(h - bh - 5.0, float(bb[1]) * h - bh / 2.0))
    elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="none" stroke="#0072B2" stroke-width="2.2"/>')
    elems.append(_pill(bx, max(y0 + 5.0, by - 19.0), 124, 17, f"BBox area={bb[2]:.2f}", "#0072B2", "rgba(255,255,255,0.93)", "#0072B2", 8.2, True))

    ox, oy, scale = x0 + w * 0.5, y0 + h - 16.0, 118.0
    ms = sc["models"]
    for key, label, col, yoff in items:
        m = ms[key]
        lx, ly = float(m["cmd"][0]), float(m["cmd"][1])
        if m["stop"]:
            full_lbl = f"{label}: STOP"
            pw_lbl = max(138.0, len(full_lbl) * 5.2 + 14.0)
            r = 8.5 + abs(yoff) * 0.25
            elems.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="{r:.1f}" fill="rgba(255,255,255,0.28)" stroke="{col}" stroke-width="2.8"/>')
            lx_pos = ox + r + 8 if yoff >= 0 else ox - r - pw_lbl - 8
            elems.append(_pill(lx_pos, oy - 9 + yoff * 0.4, pw_lbl, 18, full_lbl, col, "rgba(255,255,255,0.94)", col, 8.2, True))
        else:
            full_lbl = f"{label}: GO"
            pw_lbl = max(134.0, len(full_lbl) * 5.2 + 14.0)
            tx = max(x0 + 18, min(x0 + w - pw_lbl - 12, ox + ly * scale))
            ty = max(y0 + 24, min(y0 + h - 18, oy - lx * scale))
            ctrl_x = ox + (tx - ox) * 0.25
            ctrl_y = oy + (ty - oy) * 0.65
            elems.append(f'<path d="M {ox:.1f},{oy:.1f} Q {ctrl_x:.1f},{ctrl_y:.1f} {tx:.1f},{ty:.1f}" fill="none" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="6.0" stroke-linecap="round"/>')
            elems.append(f'<path d="M {ox:.1f},{oy:.1f} Q {ctrl_x:.1f},{ctrl_y:.1f} {tx:.1f},{ty:.1f}" fill="none" stroke="{col}" stroke-width="3.2" stroke-linecap="round"/>')
            elems.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
            elems.append(_pill(tx + 7, ty - 9 + yoff * 0.35, pw_lbl, 18, full_lbl, col, "rgba(255,255,255,0.94)", col, 8.2, True))
    return "\n".join(elems)


def build_03_research_question_diagnostic() -> None:
    """Figure 3: 3-Stage Causal Progression — Stage 1 Diagnosis (630 Errors) -> Stage 2 Modular Swap -> Stage 3 E2E Bottleneck."""
    W, H = 1100, 825
    fam = json.loads((ROOT / "docs/v5/egvla2_fm/family_arch_compare.json").read_text(encoding="utf-8"))
    sc_map = {s["id"]: s for s in fam["scenes"]}
    sc1 = sc_map["sc1_chair_center"]
    sc3 = sc_map["sc3_chair_close"]

    C1, C2, C3, WARN = "#0072B2", "#009E73", "#D55E00", "#D97706"
    INK, MUT, RULE = "#111827", "#4B5563", "#D1D5DB"

    # ── Top Strip (a): Stage 1 · Diagnosis (EGVLA-1 Offline Error Audit, 630 cases) ──
    bw_tot = 560.0
    w_sub = bw_tot * 0.814
    w_min = bw_tot * 0.166
    w_flp = bw_tot - w_sub - w_min
    s1_svg = [
        _sec_hdr(36, 30, 1064, "a", "EGVLA-1 Offline Error Audit (630 Disagreements) -> Visual Shortcut Diagnosis", C1, "#EFF6FF", "Stage 1 · Diagnosis"),
        f'<rect x="36" y="46" width="1028" height="72" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>',
        f'<text x="50" y="64" font-family="{PUB_FONT}" font-size="9.0" font-weight="700" fill="{INK}">Action Disagreement Breakdown (N = 630 Offline Errors)</text>',
        # 둥근 스택 비율 바
        f'<clipPath id="s1BarClip"><rect x="50" y="70" width="{bw_tot:.1f}" height="20" rx="10"/></clipPath>',
        f'<g clip-path="url(#s1BarClip)">',
        f'<rect x="50" y="70" width="{w_sub:.1f}" height="20" fill="{C1}"/>',
        f'<rect x="{50+w_sub:.1f}" y="70" width="{w_min:.1f}" height="20" fill="#CBD5E1"/>',
        f'<rect x="{50+w_sub+w_min:.1f}" y="70" width="{w_flp:.1f}" height="20" fill="{C3}"/>',
        f'</g>',
        f'<text x="{50+w_sub/2:.1f}" y="83.5" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.6" font-weight="700" fill="#FFFFFF">81.4% Semantically Substitutable (513)</text>',
        f'<text x="{50+w_sub+w_min/2:.1f}" y="83.5" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.8" font-weight="700" fill="#334155">16.6%</text>',
        # 하단 범례 알약
        _pill(50, 95, 166, 16, "81.4% Substitutable (513)", C1, "#EFF6FF", "", 7.5, True),
        _pill(224, 95, 134, 16, "16.6% Minor Diff (105)", "#475569", "#E2E8F0", "", 7.5, True),
        _pill(366, 95, 162, 16, "1.97% Critical L/R Flip (12)", C3, "#FFF7ED", "#FDBA74", 7.5, True),
        # 화살표 -> 핵심 원인 진단 박스
        f'<line x1="622" y1="82" x2="652" y2="82" stroke="#475569" stroke-width="1.6" stroke-linecap="round" marker-end="url(#pubArr)"/>',
        f'<rect x="658" y="54" width="394" height="56" rx="10" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1.1"/>',
        f'<text x="670" y="70" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{C3}">Root Cause -> Design Criterion for Stage 2 &amp; Stage 3:</text>',
        f'<text x="670" y="85" font-family="{PUB_FONT}" font-size="8.3" fill="{INK}">Single-object imitation memorizes Visual Shortcut (background appearance).</text>',
        f'<text x="670" y="99" font-family="{PUB_FONT}" font-size="8.2" font-weight="700" fill="{C1}">=> Verify via Counterfactual Swap (Stage 2) &amp; Spatial Bottleneck (Stage 3)</text>',
    ]

    # ── Middle Row (b, c): Stage 2 Modular Proof & Stage 3 E2E Ablation ──
    ym = 148
    ov1 = _draw_pub_diag_scene(
        36, ym + 34, 494, 204, sc1,
        [("MOD-A3", "Baseline (No Swap)", C3, -10), ("MOD-A3-AG", "EGVLA-2 (50% Swap)", C2, 0)],
    )
    ov2 = _draw_pub_diag_scene(
        570, ym + 34, 494, 204, sc3,
        [("VLM-E2E-Hidden", "Latent E2E (Hidden)", C3, -6), ("VLM-E2E-SoftLoc", "EGVLA-3 (Soft-Loc)", C2, 10)],
    )

    # ── Bottom Row (d, e): Quantitative Verification (Stage 2 & Stage 3) ──
    yb = 456
    c_svg = [
        _sec_hdr(36, yb, 530, "d", "Background-Swap Flip Rate (↓ Lower = Better)", C2, "#ECFDF5", "Stage 2 & 3 · Audit"),
        f'<rect x="36" y="{yb+18}" width="144" height="34" rx="12" fill="#EFF6FF" fill-opacity="0.6" stroke="{C1}" stroke-width="1.1"/>',
        f'<text x="108" y="{yb+32}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.2" font-weight="700" fill="{C1}">BBox: Fixed</text>',
        f'<text x="108" y="{yb+45}" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.8" fill="{MUT}">[cx, cy, area, valid]</text>',
        f'<circle cx="190" cy="{yb+35}" r="8" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.9"/>',
        f'<text x="190" y="{yb+38.5}" text-anchor="middle" font-family="{PUB_FONT}" font-size="10.5" font-weight="700" fill="{INK}">+</text>',
        f'<rect x="200" y="{yb+18}" width="154" height="34" rx="12" fill="#FFF7ED" stroke="{C3}" stroke-width="1.1"/>',
        f'<text x="277" y="{yb+32}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.2" font-weight="700" fill="{C3}">Vis Feat: Shuffled</text>',
        f'<text x="277" y="{yb+45}" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.8" fill="{MUT}">Random scene background</text>',
        f'<line x1="354" y1="{yb+35}" x2="374" y2="{yb+35}" stroke="#475569" stroke-width="1.3" stroke-linecap="round" marker-end="url(#pubArr)"/>',
        f'<rect x="376" y="{yb+18}" width="154" height="34" rx="12" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.1"/>',
        f'<text x="453" y="{yb+32}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.2" font-weight="700" fill="{INK}">Policy Flip Rate (%)</text>',
        f'<text x="453" y="{yb+45}" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.8" fill="{MUT}">Ideal = 0.0% (Invariant)</text>',
    ]
    swap_bars = [
        ("Modular Baseline (No Swap)", 27.4, C3),
        ("Latent E2E (1-Pass Hidden)", 14.9, C3),
        ("Modular + Seed Retry Only", 11.0, WARN),
        ("EGVLA-2 (Modular + 50% Swap)", 0.0, C2),
        ("EGVLA-3 (Soft-Loc E2E)", 0.0, C2),
    ]
    sy = yb + 82
    for tick in (0, 10, 20, 30):
        tx_t = 224.0 + 220.0 * (tick / 30.0)
        c_svg.append(f'<line x1="{tx_t:.1f}" y1="{yb+66}" x2="{tx_t:.1f}" y2="{yb+246}" stroke="{"#334155" if tick==0 else "#E2E8F0"}" stroke-width="{"1.0" if tick==0 else "0.8"}"{" stroke-dasharray=\"2 2\"" if tick>0 else ""}/>')
        c_svg.append(f'<text x="{tx_t:.1f}" y="{yb+259}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.0" fill="{MUT}">{tick}%</text>')
    for lbl, val, col in swap_bars:
        bw = max(8.0, 220.0 * (val / 30.0))
        c_svg.append(f'<text x="36" y="{sy}" font-family="{PUB_FONT}" font-size="9.1" font-weight="{"700" if val==0 else "400"}" fill="{INK}">{html.escape(lbl)}</text>')
        c_svg.append(f'<rect x="224" y="{sy-10}" width="220" height="14" rx="7" fill="#F1F5F9"/>')
        c_svg.append(f'<rect x="224" y="{sy-10}" width="{bw:.1f}" height="14" rx="7" fill="{col}"/>')
        pbg = "#ECFDF5" if val == 0 else ("#FEF3C7" if col == WARN else "#FFF7ED")
        c_svg.append(_pill(452, sy - 11.5, 58, 17, f"{val:.1f}%", col, pbg, "", 8.2, True))
        sy += 35

    # ── Panel (e): Rounded Audit Matrix Card (1,458 Real Frames) ──
    d_rows = [
        ("Modular (No Swap)", "0.0%", "46.5%", "27.4%", "+2.7%p", "Shortcut", C3, "#FFF7ED"),
        ("Modular (Seed Retry)", "100.0%", "30.2%", "11.0%", "-0.3%p", "Partial", WARN, "#FEF3C7"),
        ("EGVLA-2 (Swap+Area)", "100.0%", "93.0%", "0.0%", "+100.0%p", "Grounded", C2, "#ECFDF5"),
        ("Latent E2E (Hidden)", "100.0%", "18.6%", "14.9%", "0.0%p", "Shortcut", C3, "#FFF7ED"),
        ("Soft-Loc E2E (Frozen)", "100.0%", "100.0%", "0.0%", "+100.0%p", "Grounded", C2, "#ECFDF5"),
        ("EGVLA-3 (E2E LoRA)", "100.0%", "97.7%", "0.0%", "+100.0%p", "Grounded", C2, "#ECFDF5"),
    ]
    dy0 = yb + 40
    drh = 34
    dbot = dy0 + 26 + len(d_rows) * drh - 6
    d_svg = [
        _sec_hdr(570, yb, 1064, "e", "Generalization Matrix (1,458 Frames, Unseen Chair)", C3, "#FFF7ED", "Stage 2 & 3 · Matrix"),
        f'<rect x="570" y="{dy0-20}" width="494" height="{dbot - (dy0-20)}" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<rect x="571" y="{dy0-19}" width="492" height="27" rx="11" fill="#F8FAFC"/>',
        f'<line x1="571" y1="{dy0+8}" x2="1063" y2="{dy0+8}" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<text x="580" y="{dy0}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">Policy Variant</text>',
        f'<text x="704" y="{dy0}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">Init. GO</text>',
        f'<text x="764" y="{dy0}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">Stop Acc.</text>',
        f'<text x="832" y="{dy0}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">Bg Flip ↓</text>',
        f'<text x="900" y="{dy0}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">Scale Δ</text>',
        f'<text x="980" y="{dy0}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">Diagnosis</text>',
    ]
    for i, (m, cgo, cst, flp, sa, verd, col, vbg) in enumerate(d_rows):
        ry = dy0 + 28 + i * drh
        if i % 2 == 1:
            d_svg.append(f'<rect x="575" y="{ry-17}" width="484" height="{drh-2}" rx="6" fill="#F8FAFC"/>')
        if i == 3:
            d_svg.append(f'<line x1="578" y1="{ry-18}" x2="1056" y2="{ry-18}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="4 3"/>')
        d_svg.append(f'<text x="580" y="{ry}" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">{html.escape(m)}</text>')
        d_svg.append(f'<text x="704" y="{ry}" font-family="{PUB_MONO}" font-size="8.5" fill="{C3 if cgo=="0.0%" else INK}">{cgo}</text>')
        d_svg.append(f'<text x="764" y="{ry}" font-family="{PUB_MONO}" font-size="8.5" font-weight="{"700" if col==C2 else "400"}" fill="{col if col!=WARN else INK}">{cst}</text>')
        d_svg.append(f'<text x="832" y="{ry}" font-family="{PUB_MONO}" font-size="8.5" font-weight="{"700" if flp=="0.0%" else "400"}" fill="{C2 if flp=="0.0%" else C3}">{flp}</text>')
        d_svg.append(f'<text x="900" y="{ry}" font-family="{PUB_MONO}" font-size="8.5" fill="{C2 if "+100" in sa else MUT}">{sa}</text>')
        d_svg.append(_pill(974, ry - 12, 80, 17, verd, col, vbg, "", 8.0))
    d_svg.append(f'<text x="570" y="{dbot+18}" font-family="{PUB_FONT}" font-size="8.2" fill="{MUT}">* Scale Δ: stop-rate gain (BBox &lt;0.10 -&gt; &gt;=0.25, fixed vis). EGVLA-3 retains 99.8% Open-Vocab Grounding.</text>')

    svg_str = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <marker id="pubArr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
      <path d="M0,0.8 L5.2,3 L0,5.2 Z" fill="#475569"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {"".join(s1_svg)}

  <!-- Panel (b): Stage 2 Modular Proof -->
  {_sec_hdr(36, ym, 530, "b", "Modular Unseen Chair Initiation (Area = 0.06)", C2, "#ECFDF5", "Stage 2 · Causal Proof")}
  <text x="38" y="{ym+25}" font-family="{PUB_FONT}" font-size="8.8" fill="{MUT}">Instruction: &quot;go to the brown wooden chair&quot; (Action head trained on 300 basket episodes only)</text>
  {ov1}
  <rect x="36" y="{ym+244}" width="494" height="38" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.0"/>
  <text x="46" y="{ym+259}" font-family="{PUB_MONO}" font-size="8.1" fill="{C3}">Baseline (No Swap): [0.04,-0.02] STOP (Real SR 0/5) — 768-d appearance shortcut</text>
  <text x="46" y="{ym+274}" font-family="{PUB_MONO}" font-size="8.1" font-weight="700" fill="{C2}">EGVLA-2 (50% Swap): [0.68,-0.02] GO   (Real SR 15/15) — geometry-grounded policy</text>

  <!-- Panel (c): Stage 3 E2E Ablation -->
  {_sec_hdr(570, ym, 1064, "c", "End-to-End Arrival-Stop Ablation (Area = 0.36)", C3, "#FFF7ED", "Stage 3 · E2E Ablation")}
  <text x="572" y="{ym+25}" font-family="{PUB_FONT}" font-size="8.8" fill="{MUT}">End-to-End VLA Ablation: 1-Pass Latent Hidden State vs. Soft-Loc Spatial Bottleneck</text>
  {ov2}
  <rect x="570" y="{ym+244}" width="494" height="38" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.0"/>
  <text x="580" y="{ym+259}" font-family="{PUB_MONO}" font-size="8.1" fill="{C3}">Latent E2E (Hidden):  [0.26,+0.15] GO   (18.6% stop) — lacks spatial bottleneck</text>
  <text x="580" y="{ym+274}" font-family="{PUB_MONO}" font-size="8.1" font-weight="700" fill="{C2}">EGVLA-3 (Soft-Loc):   [0.00, 0.00] STOP (97.7% stop) — Soft-Loc &lt;loc&gt; bottleneck</text>

  {"".join(c_svg)}
  {"".join(d_svg)}
</svg>'''
    _save_svg_and_png("03_research_question_diagnostic", svg_str)


def build_04_eg1_vs_eg2_protocol_y2() -> None:
    """Figure 4: CVPR/ICRA Publication Style — Side-View Pinhole Geometry, Ground-Line (y2) Verification & 3x3 Benchmark."""
    W, H = 1100, 745
    basket_uri = _b64_img("docs/v5/figures/real_1125/20261125_152041_바구니_trackF_center.jpg")
    chair_uri = _b64_img("docs/v5/figures/real_1125/20261125_155938_의자_trackF_center.jpg")

    C1, C2, C3 = "#0072B2", "#009E73", "#D55E00"
    INK, MUT, RULE = "#111827", "#4B5563", "#D1D5DB"

    # ── Panel (a): Rounded Real Arrival Photos + Rounded Pinhole Geometry Card ──
    a_svg = [
        _sec_hdr(36, 34, 536, "a", "Scale Bias vs. Ground-Line (y2 = cy + h/2)", C1, "#EFF6FF", "Stage 1 · Problem"),
        # Basket photo
        f'<text x="38" y="61" font-family="{PUB_FONT}" font-size="9.4" font-weight="700" fill="{C2}">Small Object: Basket (area=0.28, y2=1.00)</text>',
        f'<clipPath id="pubBsk"><rect x="36" y="68" width="242" height="128" rx="10"/></clipPath>',
        f'<image href="{basket_uri}" x="36" y="68" width="242" height="128" preserveAspectRatio="xMidYMid slice" clip-path="url(#pubBsk)"/>',
        f'<rect x="36" y="68" width="242" height="128" rx="10" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>',
        f'<line x1="42" y1="190" x2="272" y2="190" stroke="{C2}" stroke-width="2.6" stroke-dasharray="6 3" stroke-linecap="round"/>',
        _pill(44, 168, 126, 17, "y2 = 1.00 (Close)", C2, "rgba(255,255,255,0.93)", C2, 8.0, True),
        # Chair photo
        f'<text x="296" y="61" font-family="{PUB_FONT}" font-size="9.4" font-weight="700" fill="{C3}">Tall Object: Chair (area=0.29, y2=0.82)</text>',
        f'<clipPath id="pubChr"><rect x="294" y="68" width="242" height="128" rx="10"/></clipPath>',
        f'<image href="{chair_uri}" x="294" y="68" width="242" height="128" preserveAspectRatio="xMidYMid slice" clip-path="url(#pubChr)"/>',
        f'<rect x="294" y="68" width="242" height="128" rx="10" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>',
        f'<line x1="300" y1="172" x2="530" y2="172" stroke="{C3}" stroke-width="2.6" stroke-dasharray="6 3" stroke-linecap="round"/>',
        _pill(302, 150, 120, 17, "y2 = 0.82 (Far)", C3, "rgba(255,255,255,0.93)", C3, 8.0, True),
        # 측면 핀홀 기하 단면도 (둥근 카드)
        f'<rect x="36" y="206" width="500" height="120" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>',
        f'<text x="48" y="222" font-family="{PUB_FONT}" font-size="9.0" font-weight="700" fill="{INK}">Side-View Pinhole Geometry: Why Ground-Line (y2) Tracks Physical Distance</text>',
        f'<line x1="56" y1="306" x2="516" y2="306" stroke="#334155" stroke-width="1.3" stroke-linecap="round"/>',
        f'<rect x="64" y="266" width="32" height="40" rx="6" fill="#E2E8F0" stroke="#475569" stroke-width="1.1"/>',
        f'<circle cx="96" cy="276" r="4.2" fill="{C1}" stroke="#FFFFFF" stroke-width="1.0"/>',
        f'<text x="80" y="260" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.8" font-weight="700" fill="{INK}">Robot Cam</text>',
        f'<line x1="146" y1="234" x2="146" y2="304" stroke="{C1}" stroke-width="1.2" stroke-dasharray="3 2"/>',
        f'<text x="146" y="230" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.4" fill="{C1}">Image Plane</text>',
        f'<rect x="242" y="274" width="38" height="32" rx="4" fill="#ECFDF5" stroke="{C2}" stroke-width="1.4"/>',
        f'<text x="261" y="269" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.8" font-weight="700" fill="{C2}">Basket</text>',
        f'<line x1="96" y1="276" x2="242" y2="306" stroke="{C2}" stroke-width="1.4" stroke-dasharray="4 2"/>',
        f'<circle cx="146" cy="286" r="3.0" fill="{C2}"/>',
        f'<rect x="150" y="290" width="72" height="12" rx="6" fill="#F8FAFC" opacity="0.95"/>',
        f'<text x="153" y="299" font-family="{PUB_MONO}" font-size="7.3" font-weight="700" fill="{C2}">y2=1.00 (near)</text>',
        f'<rect x="424" y="236" width="40" height="70" rx="4" fill="#FFF7ED" stroke="{C3}" stroke-width="1.4"/>',
        f'<text x="444" y="275" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.8" font-weight="700" fill="{C3}">Chair</text>',
        f'<line x1="96" y1="276" x2="424" y2="306" stroke="{C3}" stroke-width="1.4" stroke-dasharray="4 2"/>',
        f'<circle cx="146" cy="280" r="3.0" fill="{C3}"/>',
        f'<text x="152" y="274" font-family="{PUB_MONO}" font-size="7.3" font-weight="700" fill="{C3}">y2=0.82 (far)</text>',
        f'<text x="286" y="320" text-anchor="middle" font-family="{PUB_MONO}" font-size="7.4" fill="{MUT}">Equal BBox area (~0.29), but ground contact y2 maps monotonically to floor distance d</text>',
    ]

    # ── Panel (b): Rounded Stopping Audit Card + Trade-Off Card ──
    b_rows = [
        ("Small-Object Terminal Stop (Basket, y2=1.00)", "100.0%", "100.0%", C2, "#ECFDF5"),
        ("Tall-Object Premature Stop (Chair, y2=0.82) ↓", "100.0% (Early)", "0.0% (Continues)", C1, "#EFF6FF"),
        ("Mid-Range Premature Stop (y2 0.78-0.86) ↓", "26.3%", "3.0%", C2, "#ECFDF5"),
        ("Near-Target Terminal Stop (y2 >= 0.95) ↑", "24.8%", "85.7%", C2, "#ECFDF5"),
        ("Background-Swap Policy Flip Rate ↓", "0.0%", "0.2%", C2, "#ECFDF5"),
    ]
    by0 = 86
    brh = 33
    bbot = by0 + 26 + len(b_rows) * brh - 6
    b_svg = [
        _sec_hdr(568, 34, 1064, "b", "Ground-Contact Stopping Audit (Offline)", C2, "#ECFDF5", "Stage 2 · Solution"),
        f'<rect x="568" y="{by0-20}" width="496" height="{bbot - (by0-20)}" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<rect x="569" y="{by0-19}" width="494" height="27" rx="11" fill="#F8FAFC"/>',
        f'<line x1="569" y1="{by0+8}" x2="1063" y2="{by0+8}" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<text x="580" y="{by0}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{INK}">Offline Stopping Metric</text>',
        f'<text x="822" y="{by0}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{MUT}">Area Policy</text>',
        f'<text x="936" y="{by0}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{C1}">Ground-Line (y2)</text>',
    ]
    for i, (m, v_ag, v_y2, col, pbg) in enumerate(b_rows):
        ry = by0 + 28 + i * brh
        if i % 2 == 1:
            b_svg.append(f'<rect x="574" y="{ry-18}" width="484" height="{brh-2}" rx="6" fill="#F8FAFC"/>')
        b_svg.append(f'<text x="580" y="{ry}" font-family="{PUB_FONT}" font-size="8.7" font-weight="700" fill="{INK}">{html.escape(m)}</text>')
        b_svg.append(f'<text x="822" y="{ry}" font-family="{PUB_MONO}" font-size="8.4" fill="{MUT}">{html.escape(v_ag)}</text>')
        pw_b = 114 if "Continues" in v_y2 else 68
        b_svg.append(_pill(934, ry - 12, pw_b, 17, v_y2, col, pbg, "", 8.0, True))
    b_svg.append(f'<rect x="568" y="{bbot+10}" width="496" height="48" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.0"/>')
    b_svg.append(f'<text x="580" y="{bbot+25}" font-family="{PUB_FONT}" font-size="8.3" font-weight="700" fill="{INK}">Conservative Status &amp; Trade-Off:</text>')
    b_svg.append(f'<text x="580" y="{bbot+39}" font-family="{PUB_FONT}" font-size="8.0" fill="{MUT}">Offline replay only (closed-loop robot test pending). Distant basket initiation: 84.9% (vs. 97.1% Area);</text>')
    b_svg.append(f'<text x="580" y="{bbot+51}" font-family="{PUB_FONT}" font-size="8.0" fill="{MUT}">11/30 real pilot (area&gt;=0.28, 30/30) confirmed basket ~8-18cm vs. chair ~50-60cm under area stopping.</text>')

    # ── Panel (c): Smooth S-Curve 3x3 Trajectory Grid + Rounded Protocol Card ──
    cy_hdr = 368
    c_svg = [
        _sec_hdr(36, cy_hdr, 1064, "c", "Standardized Closed-Loop Benchmark — 3x3 Start-Goal Grid (Planned)", C1, "#EFF6FF", "Stage 3 · Protocol"),
        f'<rect x="36" y="{cy_hdr+22}" width="494" height="270" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<text x="54" y="{cy_hdr+44}" font-family="{PUB_FONT}" font-size="9.6" font-weight="700" fill="{INK}">Shared 9 Navigation Routes (3 Start Locations x 3 Randomized Goals)</text>',
    ]
    gxs = [110, 283, 456]
    gy, sy_pos = cy_hdr + 70, cy_hdr + 226
    mid_y = (gy + 32 + sy_pos) / 2.0
    for sx in gxs:
        for gx in gxs:
            c_svg.append(
                f'<path d="M {sx},{sy_pos} C {sx},{mid_y:.1f} {gx},{mid_y:.1f} {gx},{gy+32}" '
                f'fill="none" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="4 3" stroke-linecap="round"/>'
            )
    for gx, gl in zip(gxs, ("Goal A (Left)", "Goal B (Center)", "Goal C (Right)")):
        c_svg.append(_pill(gx - 60, gy, 120, 32, gl, C2, "#FFFFFF", C2, 9.2))
    c_svg.append(_pill(177, cy_hdr + 148, 212, 26, "3 x 3 = 9 Shared Nav Routes", INK, "#FFFFFF", "#94A3B8", 8.8, True))
    for sx, sl in zip(gxs, ("Start 1 (-50cm)", "Start 2 (0cm)", "Start 3 (+50cm)")):
        c_svg.append(_pill(sx - 60, sy_pos, 120, 32, sl, C1, "#FFFFFF", C1, 9.2))

    p_rows = [
        ("Start x Goal Grid", "3 Starts x 3 Goals (9 routes)", "3 Starts x 3 Goals (9 routes)"),
        ("Object Generalization", "1 Seen Object (Basket)", "1 Seen + 2 Unseen (Chair, Desk)"),
        ("Total Trial Conditions", "9 Conditions (Single-Object)", "27 Conditions (Zero-Shot Multi-Obj)"),
        ("Language Instruction", "Fixed Noun (\"gray basket\")", "Open-Vocab (\"go to the <obj>\")"),
        ("Compute & Control", "On-Board Orin NX (10Hz ZOH)", "Robot + GPU Server (Linear Ramp)"),
        ("Primary VLA Metrics", "SR (%), Collision (%), Dist (cm)", "Same + Automated .h5 Episode Log"),
    ]
    py0 = cy_hdr + 44
    prh = 37
    pbot = py0 + 27 + len(p_rows) * prh - 6
    c_svg += [
        f'<rect x="564" y="{py0-22}" width="500" height="{pbot - (py0-22)}" rx="14" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<rect x="565" y="{py0-21}" width="498" height="29" rx="13" fill="#F8FAFC"/>',
        f'<line x1="565" y1="{py0+8}" x2="1063" y2="{py0+8}" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<text x="578" y="{py0}" font-family="{PUB_FONT}" font-size="9.4" font-weight="700" fill="{INK}">Protocol Item</text>',
        _pill(696, py0 - 13, 134, 18, "EGVLA-1 (Baseline)", C1, "#EFF6FF", "", 8.4),
        _pill(874, py0 - 13, 140, 18, "EGVLA-2 (Proposed)", C2, "#ECFDF5", "", 8.4),
    ]
    for i, (item, v1, v2) in enumerate(p_rows):
        ry = py0 + 29 + i * prh
        if i % 2 == 1:
            c_svg.append(f'<rect x="570" y="{ry-18}" width="488" height="{prh-2}" rx="6" fill="#F8FAFC"/>')
        c_svg.append(f'<text x="578" y="{ry}" font-family="{PUB_FONT}" font-size="9.0" font-weight="700" fill="{INK}">{html.escape(item)}</text>')
        c_svg.append(f'<text x="698" y="{ry}" font-family="{PUB_FONT}" font-size="8.6" fill="{MUT}">{html.escape(v1)}</text>')
        c_svg.append(f'<text x="876" y="{ry}" font-family="{PUB_FONT}" font-size="8.6" font-weight="700" fill="{INK}">{html.escape(v2)}</text>')

    svg_str = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {"".join(a_svg)}
  {"".join(b_svg)}
  {"".join(c_svg)}
</svg>'''
    _save_svg_and_png("04_eg1_vs_eg2_protocol_y2", svg_str)


def build_05_publications_awards_stack() -> None:
    """Figure 5: Standard Academic CV Summary — Timeline, Publications, Projects, Honors & Technical Skills."""
    W, H = 1100, 646
    C1, C2, C3 = "#0072B2", "#009E73", "#D55E00"
    INK, MUT, RULE = "#111827", "#4B5563", "#D1D5DB"

    # (a) Research & Engineering Progression Timeline (2024 - 2026)
    milestones = [
        ("2024.05", "LangGraph Legal Agent (Liberty)", "Multi-Agent QA · PM & Lead", "AI System", C3, "#FFF7ED"),
        ("2024.10", "Hybrid RAG & Paper (Ladi)", "BM25+FAISS · JCCT 10(6)", "System & KCI Paper", C2, "#ECFDF5"),
        ("2026.11", "On-Board VLA (EGVLA-1)", "1.13M/459.3M · SR 92.0%", "Published · JKSCI 31(11)", C1, "#EFF6FF"),
        ("2026.11-12", "Zero-Shot & E2E (EGVLA-2/3)", "SR 100% (45/45) · Soft-Loc", "Closed-Loop & E2E Study", C2, "#ECFDF5"),
    ]
    tl_svg = [
        _sec_hdr(36, 34, 1064, "a", "Research &amp; Engineering Progression (2024 – 2026)", C1, "#EFF6FF"),
        f'<line x1="120" y1="73" x2="980" y2="73" stroke="#CBD5E1" stroke-width="3.0" stroke-linecap="round"/>',
    ]
    for i, (dt, nm, sub, tag, col, tbg) in enumerate(milestones):
        mx = 154 + i * 264
        tl_svg.append(f'<circle cx="{mx}" cy="73" r="9.0" fill="{tbg}" stroke="{col}" stroke-width="1.2"/>')
        tl_svg.append(f'<circle cx="{mx}" cy="73" r="4.5" fill="{col}"/>')
        tl_svg.append(f'<text x="{mx}" y="58" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.2" font-weight="700" fill="{col}">{dt}</text>')
        tl_svg.append(f'<rect x="{mx-118}" y="86" width="236" height="52" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.1"/>')
        tl_svg.append(f'<text x="{mx}" y="102" text-anchor="middle" font-family="{PUB_FONT}" font-size="9.0" font-weight="700" fill="{INK}">{html.escape(nm)}</text>')
        tl_svg.append(f'<text x="{mx}" y="115" text-anchor="middle" font-family="{PUB_FONT}" font-size="7.9" fill="{MUT}">{html.escape(sub)}</text>')
        tl_svg.append(_pill(mx - 88, 120, 176, 15, tag, col, tbg, "", 7.2, True))

    # (b) Publications (KCI Indexed)
    oy = 136
    p_svg = [
        _sec_hdr(36, 34 + oy, 1064, "b", "Publications (Peer-Reviewed KCI Journals)", C2, "#ECFDF5"),
        f'<rect x="36" y="{50+oy}" width="1028" height="110" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<rect x="37" y="{51+oy}" width="1026" height="24" rx="11" fill="#F8FAFC"/>',
        f'<line x1="37" y1="{75+oy}" x2="1063" y2="{75+oy}" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<text x="48" y="{67+oy}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{INK}">Venue</text>',
        f'<text x="150" y="{67+oy}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{INK}">Role</text>',
        f'<text x="234" y="{67+oy}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{INK}">Title &amp; Bibliographic Details</text>',
        f'<text x="926" y="{67+oy}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{INK}">Status</text>',

        _pill(46, 81 + oy, 92, 18, "JKSCI 31(11)", C1, "#EFF6FF", "", 8.0, True),
        f'<text x="150" y="{94+oy}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">1st Author</text>',
        f'<text x="234" y="{93+oy}" font-family="{PUB_FONT}" font-size="8.5" font-weight="700" fill="{INK}">EdgeGround-VLA: A Lightweight Model Fusing Heterogeneous Grounding Encoders for Goal-Directed Navigation in Wheeled Robots</text>',
        f'<text x="234" y="{107+oy}" font-family="{PUB_FONT}" font-size="8.1" fill="{MUT}">Min-Woo Lee, In-Yeop Choi · JKSCI Vol.31 No.11, pp.151-165 (KCI ART003405866) · 1.13M/459.3M (0.25%), Orin NX SR 92.0%</text>',
        _pill(920, 81 + oy, 132, 19, "Published (2026.11)", C2, "#ECFDF5", "#6EE7B7", 8.0, True),

        f'<rect x="42" y="{116+oy}" width="1016" height="39" rx="8" fill="#F8FAFC"/>',
        _pill(46, 124 + oy, 92, 18, "JCCT 10(6)", C2, "#ECFDF5", "", 8.0, True),
        f'<text x="150" y="{137+oy}" font-family="{PUB_FONT}" font-size="8.9" font-weight="700" fill="{INK}">2nd Author</text>',
        f'<text x="234" y="{136+oy}" font-family="{PUB_FONT}" font-size="8.6" font-weight="700" fill="{INK}">Designing Conversational AI Services Using RAG-Based Loneliness Analysis for Koreans</text>',
        f'<text x="234" y="{150+oy}" font-family="{PUB_FONT}" font-size="8.1" fill="{MUT}">JCCT Vol.10 No.6, pp.625-633 · KCI Indexed</text>',
        _pill(920, 124 + oy, 132, 19, "Published (2024.11)", C2, "#ECFDF5", "#6EE7B7", 8.0, True),
    ]

    # (c) Selected Projects (Left-Top)
    proj_rows = [
        ("On-Board & Generalizable VLA (EGVLA)", "Wheeled Robot Navigation · JKSCI & E2E Study", "2026", C1, "#EFF6FF"),
        ("Hybrid RAG Routine Recommender (Ladi)", "KiwiBM25 + FAISS + CrossEncoder Reranking", "2024.10", C2, "#ECFDF5"),
        ("LangGraph Legal QA Agent (Liberty)", "Multi-Agent Workflow · PM & Lead Architect", "2024.05", C3, "#FFF7ED"),
    ]
    py0 = 216 + oy
    prh = 31
    pbot = py0 + 20 + len(proj_rows) * prh - 2
    b_svg = [
        _sec_hdr(36, 186 + oy, 574, "c", "Selected Projects", C1, "#EFF6FF"),
        f'<rect x="36" y="{py0-16}" width="538" height="{pbot - (py0-16)}" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<rect x="37" y="{py0-15}" width="536" height="22" rx="11" fill="#F8FAFC"/>',
        f'<line x1="37" y1="{py0+7}" x2="573" y2="{py0+7}" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<text x="48" y="{py0}" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Project</text>',
        f'<text x="262" y="{py0}" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Architecture / Role</text>',
        f'<text x="502" y="{py0}" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Period</text>',
    ]
    for i, (nm, sc, dt, col, bg) in enumerate(proj_rows):
        ry = py0 + 25 + i * prh
        if i % 2 == 1:
            b_svg.append(f'<rect x="42" y="{ry-15}" width="526" height="{prh-2}" rx="6" fill="#F8FAFC"/>')
        b_svg.append(f'<text x="48" y="{ry}" font-family="{PUB_FONT}" font-size="8.5" font-weight="700" fill="{INK}">{html.escape(nm)}</text>')
        b_svg.append(f'<text x="262" y="{ry}" font-family="{PUB_FONT}" font-size="7.9" fill="{MUT}">{html.escape(sc)}</text>')
        b_svg.append(_pill(496, ry - 11, 66, 16, dt, col, bg, "", 7.4, True))

    # (d) Honors & Awards (Left-Bottom, cleanly separated from Projects)
    aw_rows = [
        ("2026", "Kangnam Univ. Capstone Design Competition", "Silver Prize", C1, "#EFF6FF"),
        ("2025", "Kangnengthon Hackathon (Dean of Eng.)", "Grand Prize", C2, "#ECFDF5"),
        ("2024", "IPACT International Conference", "Outstanding Paper", C2, "#ECFDF5"),
        ("2024", "SW & AI Academic Festivals", "1st (SW) · Exc. (AI)", C3, "#FFF7ED"),
    ]
    ay_hdr = pbot + 26
    ay0 = ay_hdr + 30
    arh = 29
    abot = ay0 + 20 + len(aw_rows) * arh - 2
    b_svg += [
        _sec_hdr(36, ay_hdr, 574, "d", "Honors &amp; Awards", C3, "#FFF7ED"),
        f'<rect x="36" y="{ay0-16}" width="538" height="{abot - (ay0-16)}" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<rect x="37" y="{ay0-15}" width="536" height="22" rx="11" fill="#F8FAFC"/>',
        f'<line x1="37" y1="{ay0+7}" x2="573" y2="{ay0+7}" stroke="#CBD5E1" stroke-width="1.0"/>',
        f'<text x="48" y="{ay0}" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Year</text>',
        f'<text x="98" y="{ay0}" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Competition / Venue</text>',
        f'<text x="444" y="{ay0}" font-family="{PUB_FONT}" font-size="8.8" font-weight="700" fill="{INK}">Distinction</text>',
    ]
    for i, (yr, comp, dist, col, bg) in enumerate(aw_rows):
        ry = ay0 + 24 + i * arh
        if i % 2 == 1:
            b_svg.append(f'<rect x="42" y="{ry-15}" width="526" height="{arh-2}" rx="6" fill="#F8FAFC"/>')
        b_svg.append(f'<text x="48" y="{ry}" font-family="{PUB_MONO}" font-size="8.2" font-weight="700" fill="{MUT}">{yr}</text>')
        b_svg.append(f'<text x="98" y="{ry}" font-family="{PUB_FONT}" font-size="8.5" font-weight="700" fill="{INK}">{html.escape(comp)}</text>')
        b_svg.append(_pill(434, ry - 11, 130, 16, dist, col, bg, "", 7.4, True))

    def _tag_row(x_start: float, y_top: float, tags: list[str], col: str, bg: str) -> str:
        cx_t = x_start
        elems_t = []
        for tg in tags:
            tw = max(44.0, len(tg) * 5.2 + 16.0)
            elems_t.append(_pill(cx_t, y_top, tw, 17, tg, col, bg, "", 7.6, True))
            cx_t += tw + 6.0
        return "".join(elems_t)

    # (e) Technical Skills & Contact (Right Column)
    c_svg = [
        _sec_hdr(604, 186 + oy, 1064, "e", "Technical Skills &amp; Links", C2, "#ECFDF5"),

        f'<rect x="604" y="{204+oy}" width="460" height="72" rx="12" fill="#F8FAFC" stroke="#BFDBFE" stroke-width="1.2"/>',
        f'<text x="618" y="{222+oy}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{C1}">AI &amp; Vision-Language-Action (VLA)</text>',
        _tag_row(618, 229 + oy, ["PyTorch", "HuggingFace", "LoRA/PEFT", "Flow Matching", "Florence-2"], C1, "#EFF6FF"),
        _tag_row(618, 251 + oy, ["OWLv2", "Kosmos-2", "SigLIP", "PaliGemma2"], "#334155", "#FFFFFF"),

        f'<rect x="604" y="{286+oy}" width="460" height="54" rx="12" fill="#F8FAFC" stroke="#A7F3D0" stroke-width="1.2"/>',
        f'<text x="618" y="{304+oy}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{C2}">Robotics &amp; On-Device Deployment</text>',
        _tag_row(618, 312 + oy, ["ROS2", "Jetson Orin NX", "10Hz ZOH Ctrl", "Ubuntu Linux"], C2, "#ECFDF5"),

        f'<rect x="604" y="{350+oy}" width="460" height="54" rx="12" fill="#F8FAFC" stroke="#FED7AA" stroke-width="1.2"/>',
        f'<text x="618" y="{368+oy}" font-family="{PUB_FONT}" font-size="9.2" font-weight="700" fill="{C3}">Agent Orchestration &amp; Retrieval</text>',
        _tag_row(618, 376 + oy, ["LangGraph", "FAISS", "KiwiBM25", "CrossEncoder", "FastAPI", "Git"], C3, "#FFF7ED"),

        f'<rect x="604" y="{418+oy}" width="460" height="32" rx="16" fill="#0F172A"/>',
        f'<text x="834" y="{438+oy}" text-anchor="middle" font-family="{PUB_MONO}" font-size="8.6" font-weight="700" fill="#FFFFFF">minuum.github.io/EdgeGroundVLA  |  github.com/minuum  |  minwool0357@gmail.com</text>',
    ]

    svg_str = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {"".join(tl_svg)}
  {"".join(p_svg)}
  {"".join(b_svg)}
  {"".join(c_svg)}
</svg>'''
    _save_svg_and_png("05_publications_awards_stack", svg_str)


def main() -> None:
    build_01_profile_roadmap()
    build_02_edgeground_vla_v1_v2()
    build_03_research_question_diagnostic()
    build_04_eg1_vs_eg2_protocol_y2()
    build_05_publications_awards_stack()


if __name__ == "__main__":
    main()
