"""100% Local Semantic Stage-Command, Per-Digit Finger & Movement-Speed Grounder (Zero External API Calls).

Supports:
1. Full-range 3D arm/body stage directions (`overhead_reach`, `high_wave`, `forward_point`, `side_t_spread`,
   `arms_crossed`, `chest_clasp`, `hip_akimbo`, `peace_cheek`, `head_salute`, `polite_bow`, `nod_agree`,
   `shake_disagree`, `idle_stretch_relax`, `dance`).
2. Exact 5-Finger Anatomical Control:
   - Named hand signs (`peace_v` V-sign, `index_point`, `closed_fist`, `thumb_up`, `rock_horn`, `shaka_call`,
     `spread_expressive`, `ok_sign`)
   - Arbitrary Vietnamese/English per-finger descriptions (e.g. `"nắm bàn tay lại và mở hai ngón trỏ và giữa,
     coác ngón còn lại không được mở"` -> `digits_10011` / `peace_v`; `"chỉ mở ngón cái và ngón út"` -> `digits_01110`),
   - Cross-checks `reply_text` when the conversational reply explicitly names `"chữ V"` / `"nắm đấm"` / `"ngón cái"`.
3. Natural-Language Movement Execution Speed Control:
   - `"thật chậm"` / `"cực chậm"` (`0.30x`), `"từ từ"` / `"chậm rãi"` (`0.48x`), `"nhẹ nhàng"` (`0.68x`),
     `"nhanh"` / `"dứt khoát"` (`1.85x`), `"thật nhanh"` / `"ngay lập tức"` (`2.55x`),
   - Explicit transition duration `"trong X giây"` (`transition_sec_override = X`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

EXTENDED_STAGE_ZONES = (
    "overhead_reach",
    "high_wave",
    "forward_point",
    "side_t_spread",
    "arms_crossed",
    "cover_mouth_laugh",
    "head_salute",
)

EXTENDED_FINGER_SHAPES = (
    "closed_fist",
    "thumb_up",
    "rock_horn",
    "shaka_call",
    "three_fingers",
    "ok_sign",
)


@dataclass
class ArmActionSpec:
    zone: str
    elbow: str
    palm: str
    finger: str
    pulse: float


@dataclass
class ClauseStageSpec:
    left_arm: ArmActionSpec | None = None
    right_arm: ArmActionSpec | None = None
    intent: str | None = None
    face_expr: str | None = None
    valence: float | None = None
    arousal: float | None = None
    brow_raise: float | None = None
    lid_mode: str | None = None
    gaze_yaw_deg: float | None = None
    gaze_pitch_deg: float | None = None
    gaze_tilt_deg: float | None = None
    nod_beat: float | None = None
    shift_cm: float | None = None
    hold_end_pose: bool = False
    is_dance: bool = False


@dataclass
class LocalStageGroundingResult:
    has_explicit_command: bool = False
    hold_end_pose: bool = False
    is_dance: bool = False
    motion_speed: float = 1.0
    transition_sec_override: float | None = None
    summary_tag: str = ""
    clauses: list[ClauseStageSpec] = field(default_factory=list)


_SEQ_SPLIT_RE = re.compile(
    r"\b(?:rồi\s+sau\s+đó|sau\s+đó|tiếp\s+theo|xong\s+rồi|rồi\s+chuyển\s+sang|rồi\s+đổi\s+sang|then\s+switch\s+to|and\s+then)\b",
    flags=re.IGNORECASE,
)


def parse_motion_speed_directive(user_text: str) -> tuple[float, float | None, str]:
    """Extracts natural-language movement speed multiplier (`0.25..2.8`) and optional explicit transition seconds."""
    s = (user_text or "").lower()
    dur_ov: float | None = None
    m_dur = re.search(r"\b(?:trong|mất|kéo\s+dài|khoảng)\s+(\d+(?:[.,]\d+)?)\s*(?:giây|s)\b", s)
    if m_dur:
        try:
            val_s = float(m_dur.group(1).replace(",", "."))
            if 0.15 <= val_s <= 10.0:
                dur_ov = val_s
        except ValueError:
            pass

    if any(k in s for k in ("cực chậm", "thật chậm", "rất chậm", "siêu chậm", "chậm hết mức", "very slowly", "super slow")):
        return 0.30, dur_ov, "SPEED=0.30x(rất_chậm)"
    if any(k in s for k in ("từ từ", "chậm rãi", "chậm thôi", "chầm chậm", "thong thả", "slowly", "gradually")):
        return 0.48, dur_ov, "SPEED=0.48x(từ_từ)"
    if re.search(r"\bchậm\b", s):
        return 0.52, dur_ov, "SPEED=0.52x(chậm)"
    if any(k in s for k in ("nhẹ nhàng", "êm ái", "mềm mại", "gently", "softly")):
        return 0.70, dur_ov, "SPEED=0.70x(nhẹ_nhàng)"
    if any(
        k in s
        for k in ("thật nhanh", "cực nhanh", "rất nhanh", "siêu nhanh", "tức tốc", "ngay lập tức", "chớp nhoáng", "instantly", "super fast")
    ):
        return 2.55, dur_ov, "SPEED=2.55x(rất_nhanh)"
    if any(k in s for k in ("nhanh lên", "dứt khoát", "nhanh gọn", "mau lẹ", "quickly", "fast", "snappy")) or re.search(r"\bnhanh\b", s):
        return 1.85, dur_ov, "SPEED=1.85x(nhanh)"
    if dur_ov is not None:
        spd_est = round(max(0.25, min(2.8, 0.65 / max(0.15, dur_ov))), 2)
        return spd_est, dur_ov, f"SPEED={dur_ov:.1f}s"
    return 1.0, None, ""


def _mentioned_digit_indices(fragment: str) -> list[int]:
    """Detects which of the 5 digits `[0=thumb, 1=index, 2=middle, 3=ring, 4=little]` are named in `fragment`."""
    f = fragment.lower()
    found: list[int] = []
    # Check `áp út` BEFORE `út` so `áp út` never triggers `út`!
    has_ring = bool(re.search(r"\b(áp\s+út|đeo\s+nhẫn|ngón\s+nhẫn|ring)\b", f))
    f_no_ring = re.sub(r"\báp\s+út\b", " ", f)
    if re.search(r"\b(ngón\s+cái|cái|thumb)\b", f_no_ring) and ("ngón" in f or "thumb" in f):
        found.append(0)
    if re.search(r"\b(ngón\s+trỏ|trỏ|index)\b", f_no_ring):
        found.append(1)
    if re.search(r"\b(ngón\s+giữa|giữa|middle)\b", f_no_ring) and ("ngón" in f or "middle" in f):
        found.append(2)
    if has_ring:
        found.append(3)
    if re.search(r"\b(ngón\s+út|út|pinky|little)\b", f_no_ring) and ("ngón" in f or "pinky" in f or "little" in f):
        found.append(4)
    return sorted(set(found))


def _digits_bits_to_shape_token(bits: list[int]) -> str:
    b_str = "".join("1" if x else "0" for x in bits)
    preset_map = {
        "10011": "peace_v",
        "10111": "index_point",
        "11111": "closed_fist",
        "00000": "spread_expressive",
        "01111": "thumb_up",
        "10110": "rock_horn",
        "01110": "shaka_call",
        "10001": "three_fingers",
    }
    return preset_map.get(b_str, f"digits_{b_str}")


def parse_explicit_finger_shape(user_seg: str, reply_text: str = "") -> str | None:
    """Parses both named hand signs AND arbitrary anatomical 5-finger open/close instructions!"""
    s = (user_seg or "").lower()
    r = (reply_text or "").lower()

    # 1. Explicit anatomical per-finger open/close description in user text:
    #    e.g. "nắm bàn tay lại và mở hai ngón trỏ và giữa, coác ngón còn lại không được mở"
    all_named = _mentioned_digit_indices(s)
    has_fist_kw = any(
        k in s
        for k in (
            "nắm bàn tay",
            "nắm tay",
            "nắm chặt",
            "nắm đấm",
            "nắm lại",
            "co các ngón",
            "coác ngón",
            "cụp các ngón",
            "gập các ngón",
            "ngón còn lại không",
            "không được mở",
            "chỉ mở",
            "chỉ duỗi",
            "chỉ giơ",
            "clench",
            "fist",
        )
    )
    has_spread_kw = any(
        k in s for k in ("xòe bàn tay", "xoè bàn tay", "xòe rộng", "xòe 5 ngón", "mở cả 5 ngón", "mở hết ngón", "spread fingers")
    )

    if all_named:
        # Determine baseline (closed fist `[1,1,1,1,1]` vs open palm `[0,0,0,0,0]`)
        open_verbs = r"(?:mở|duỗi|giơ|đưa|xòe|xoè|chừa|extend|open|raise)"
        close_verbs = r"(?:nắm|gập|cụp|co|khép|đóng|không\s+mở|không\s+được\s+mở|curl|close|fold)"

        # Split into sub-clauses so "nắm bàn tay lại" + "và mở hai ngón trỏ và giữa" + "các ngón còn lại không mở" parse cleanly
        sub_clauses = re.split(r"(?:,|;|nhưng|đồng\s+thời|\bvà\b(?=\s+(?:mở|duỗi|gập|cụp|co|nắm|khép|các|coác)))", s)
        bits = [1, 1, 1, 1, 1] if (has_fist_kw or not has_spread_kw) else [0, 0, 0, 0, 0]

        # If user ONLY said "gập ngón giữa lại" without fist keywords, start open `[0,0,0,0,0]`
        if not has_fist_kw and re.search(close_verbs, s) and not re.search(open_verbs + r".{0,25}ngón", s):
            bits = [0, 0, 0, 0, 0]

        matched_any_clause = False
        for cl in sub_clauses:
            digs = _mentioned_digit_indices(cl)
            if not digs:
                continue
            is_neg_open = bool(re.search(r"không\s+(?:được\s+)?(?:mở|duỗi)", cl))
            if is_neg_open or re.search(close_verbs, cl):
                for d in digs:
                    bits[d] = 1
                matched_any_clause = True
            elif re.search(open_verbs, cl):
                for d in digs:
                    bits[d] = 0
                matched_any_clause = True

        if not matched_any_clause:
            # Default: named fingers in "giơ ngón cái" / "hai ngón trỏ và giữa" are the open ones!
            bits = [1, 1, 1, 1, 1]
            for d in all_named:
                bits[d] = 0

        return _digits_bits_to_shape_token(bits)

    # 2. Named hand signs in `user_seg`
    if any(k in s for k in ("chữ v", "dấu v", "hình chữ v", "hai ngón tay", "2 ngón tay", "peace", "v-sign")):
        return "peace_v"
    if any(k in s for k in ("like", "thumbs up", "thumb up", "ngón tay cái")):
        return "thumb_up"
    if any(k in s for k in ("rock", "sừng", "metal")):
        return "rock_horn"
    if any(k in s for k in ("ok sign", "dấu ok", "hình chữ ok")):
        return "ok_sign"
    if has_fist_kw:
        return "closed_fist"
    if has_spread_kw:
        return "spread_expressive"
    if any(k in s for k in ("chỉ 1 ngón", "một ngón", "1 ngón", "chỉ tay", "trỏ tay")):
        return "index_point"

    # 3. Cross-check `reply_text` so if the conversational reply understood "hình chữ V" / "nắm đấm", local execution matches 100%!
    if any(k in r for k in ("hình chữ v", "dấu chữ v", "chữ v đôi", "giơ chữ v", "biểu tượng chữ v")):
        return "peace_v"
    if any(k in r for k in ("nắm chặt bàn tay", "nắm đấm")):
        return "closed_fist"
    return None


def _detect_hand_side(text_low: str, default_bilateral: bool = False) -> str:
    has_both = any(
        kw in text_low
        for kw in (
            "hai tay",
            "2 tay",
            "cả hai tay",
            "cả 2 tay",
            "cả hai bên",
            "đôi tay",
            "both hands",
            "both arms",
            "two hands",
        )
    )
    if has_both:
        return "BOTH"
    has_r = any(kw in text_low for kw in ("tay phải", "cánh tay phải", "bên phải", "right hand", "right arm"))
    has_l = any(kw in text_low for kw in ("tay trái", "cánh tay trái", "bên trái", "left hand", "left arm"))
    if has_r and has_l:
        return "BOTH"
    if has_r:
        return "R"
    if has_l:
        return "L"
    return "BOTH" if default_bilateral else "R"


def _match_single_arm_gesture(seg: str, reply_text: str = "") -> tuple[ArmActionSpec, str | None, bool, bool] | None:
    s = seg.lower()
    explicit_fshape = parse_explicit_finger_shape(seg, reply_text)

    # 1. Dance
    if re.search(r"\b(nhảy\s+một|nhảy\s+điệu|múa|quẩy|vũ\s+điệu|nhảy\s+vui|nhảy\s+đi|dance)\b", s):
        return (
            ArmActionSpec("high_wave", "raised_side", "forward_open", explicit_fshape or "spread_expressive", 0.75),
            "speech_excited_energetic",
            True,
            False,
        )

    # 2. Full stretch
    if any(k in s for k in ("vươn vai", "duỗi người", "duỗi tay lên", "kéo giãn", "stretch")):
        return (
            ArmActionSpec("overhead_reach", "raised_side", "forward_open", explicit_fshape or "spread_expressive", 0.25),
            "idle_stretch_relax",
            True,
            False,
        )

    has_wave = any(k in s for k in ("vẫy tay", "vẫy chào", "giơ tay vẫy", "vẫy cao", "vẫy hai tay", "vẫy 2 tay", "wave"))
    has_high = any(
        k in s
        for k in (
            "lên cao",
            "qua đầu",
            "trên đầu",
            "khỏi đầu",
            "lên trời",
            "thật cao",
            "cao hết cỡ",
            "above head",
            "over head",
            "overhead",
            "high up",
        )
    )
    if has_wave and has_high:
        return (
            ArmActionSpec("high_wave", "raised_side", "forward_open", explicit_fshape or "spread_expressive", 0.74),
            "gesture_wave_hello",
            False,
            False,
        )

    # 4. Overhead High Raise (MUST check `has_high` BEFORE `peace_cheek` so "giơ hai tay qua đầu + chữ V" raises ABOVE HEAD with `peace_v`!)
    has_raise_verb = bool(
        re.search(
            r"\b(giơ|đưa|nâng|vươn|nhấc)\b.{0,28}\b(tay|cánh\s+tay|ngón)\b|\b(raise|lift|put\s+your\s+hands?\s+up)\b",
            s,
        )
    )
    is_forward = any(k in s for k in ("ra trước", "về phía trước", "phía trước", "ra phía trước", "forward", "in front"))
    is_side_t = any(k in s for k in ("sang ngang", "dang ngang", "ngang vai", "dang rộng", "mở rộng hai tay", "t-pose"))
    is_down = any(k in s for k in ("hạ tay", "bỏ tay xuống", "buông tay", "thu tay", "để tay xuống", "hands down", "lower your"))

    if is_down:
        return (
            ArmActionSpec("relaxed_side", "natural_drape", "inward_body", explicit_fshape or "soft_open", 0.0),
            "speech_natural_explain",
            True,
            True,
        )

    if is_side_t:
        return (
            ArmActionSpec("side_t_spread", "raised_side", "forward_open", explicit_fshape or "spread_expressive", 0.24),
            "speech_present_guide",
            True,
            True,
        )

    if any(k in s for k in ("chỉ tay", "trỏ tay", "chỉ về", "point at", "point forward")) or (has_raise_verb and is_forward):
        is_ptr = any(k in s for k in ("chỉ tay", "trỏ tay", "chỉ về", "point"))
        return (
            ArmActionSpec(
                "forward_point",
                "natural_drape",
                "down_pronated" if is_ptr else "up_supinated",
                explicit_fshape or ("index_point" if is_ptr else "soft_open"),
                0.22,
            ),
            "speech_present_guide",
            False,
            True,
        )

    if (has_raise_verb and has_high) or (
        has_high and any(k in s for k in ("tay phải", "tay trái", "hai tay", "2 tay", "cánh tay"))
    ) or (
        re.search(r"\bgiơ\s+(tay\s+phải|tay\s+trái|hai\s+tay|2\s+tay|cả\s+hai\s+tay|cả\s+2\s+tay|cao\s+tay|tay\s+lên)\b", s)
        and not has_wave
        and explicit_fshape != "peace_v"
    ):
        f_use = explicit_fshape or "spread_expressive"
        int_use = "gesture_peace_sign" if f_use == "peace_v" else "gesture_raise_arm"
        return (
            ArmActionSpec("overhead_reach", "raised_side", "forward_open", f_use, 0.18),
            int_use,
            False,
            True,
        )

    # 5. Peace / V-sign (at cheek/shoulder height when NOT overhead)
    if explicit_fshape == "peace_v" or any(k in s for k in ("chữ v", "dấu v", "peace", "v-sign", "tạo dáng cute")):
        z = "overhead_reach" if has_high else "peace_cheek"
        return (
            ArmActionSpec(z, "raised_side", "forward_open", "peace_v", 0.22),
            "gesture_peace_sign",
            False,
            True,
        )

    # 6. Salute
    if any(k in s for k in ("quân đội", "chào nghiêm", "tay lên trán chào", "salute")):
        return (
            ArmActionSpec("head_salute", "raised_side", "down_pronated", explicit_fshape or "soft_open", 0.15),
            "speech_confident_proud",
            False,
            True,
        )

    # 7. Wave
    if has_wave or "bye bye" in s:
        return (
            ArmActionSpec("shoulder_wave", "raised_side", "forward_open", explicit_fshape or "spread_expressive", 0.68),
            "gesture_wave_hello",
            False,
            False,
        )

    # 8. Crossed arms
    if any(k in s for k in ("khoanh tay", "khoanh hai tay", "cross arms", "crossed arms", "fold arms")):
        return (
            ArmActionSpec("arms_crossed", "tucked_rib", "inward_body", explicit_fshape or "gentle_curl", 0.14),
            "speech_confident_proud",
            True,
            True,
        )

    # 9. Clasped hands
    if any(k in s for k in ("đan tay", "đan hai tay", "chắp tay", "nắm hai tay trước ngực", "clasp hands")):
        return (
            ArmActionSpec("chest_clasp", "tucked_rib", "each_other", explicit_fshape or "gentle_curl", 0.20),
            "gesture_clasp_chest",
            True,
            True,
        )

    # 10. Hands on hips
    if any(k in s for k in ("chống hông", "chống nạnh", "tay lên hông", "đặt tay ở hông", "hands on hips", "akimbo")):
        return (
            ArmActionSpec("hip_akimbo", "flared_out", "inward_body", explicit_fshape or "gentle_curl", 0.16),
            "speech_confident_proud",
            True,
            True,
        )

    # 11. Hand on heart
    if any(
        k in s
        for k in (
            "lên ngực",
            "trước ngực",
            "lên tim",
            "chạm ngực",
            "chạm tim",
            "ôm ngực",
            "ôm tim",
            "bắn tim",
            "tạo hình trái tim",
            "hand on heart",
            "touch chest",
        )
    ):
        return (
            ArmActionSpec("chest_heart", "tucked_rib", "inward_body", explicit_fshape or "lightly_grazing", 0.22),
            "gesture_heart_pose",
            False,
            True,
        )

    # 12. Chin think
    if any(k in s for k in ("chống cằm", "xoa cằm", "tay lên cằm", "sờ cằm", "touch chin", "hand on chin")):
        return (
            ArmActionSpec("chin_think", "tucked_rib", "inward_body", explicit_fshape or "lightly_grazing", 0.18),
            "speech_pensive_thinking",
            False,
            True,
        )

    # 13. Cheek touch
    if any(k in s for k in ("chạm má", "ôm má", "áp má", "tay lên má", "sờ má", "touch cheek")):
        return (
            ArmActionSpec("cheek_touch", "tucked_rib", "inward_body", explicit_fshape or "lightly_grazing", 0.20),
            "speech_shy_bashful",
            False,
            True,
        )

    # 14. Cover mouth
    if any(k in s for k in ("che miệng", "bịt miệng", "tay lên miệng", "cover mouth")):
        return (
            ArmActionSpec("cover_mouth_laugh", "tucked_rib", "inward_body", explicit_fshape or "lightly_grazing", 0.24),
            "gesture_cover_laugh",
            False,
            True,
        )

    # 15. Hair tuck
    if any(k in s for k in ("vén tóc", "vuốt tóc", "gãi đầu", "xoa đầu", "sờ đầu", "đặt tay lên đầu", "chạm thái dương", "tuck hair")):
        return (
            ArmActionSpec("temple_hair_tuck", "raised_side", "inward_body", explicit_fshape or "lightly_grazing", 0.22),
            "gesture_tuck_hair",
            False,
            True,
        )

    # 16. Standalone finger/hand-shape command without an explicit arm zone (e.g. "nắm chặt hai bàn tay lại", "giơ ngón cái like")
    if explicit_fshape is not None and any(k in s for k in ("bàn tay", "ngón", "nắm đấm", "like", "rock", "chữ v", "xòe")):
        z_f = "peace_cheek" if explicit_fshape in ("peace_v", "thumb_up", "rock_horn", "shaka_call", "ok_sign") else "forward_point"
        return (
            ArmActionSpec(z_f, "raised_side", "forward_open", explicit_fshape, 0.20),
            "speech_present_guide",
            False,
            True,
        )

    return None


def _parse_clause_stage_spec(clause_text: str, reply_text: str = "") -> tuple[ClauseStageSpec, list[str]]:
    low = clause_text.lower().strip()
    spec = ClauseStageSpec()
    tags: list[str] = []

    has_l_tok = any(k in low for k in ("tay trái", "bên trái", "left hand", "left arm"))
    has_r_tok = any(k in low for k in ("tay phải", "bên phải", "right hand", "right arm"))
    split_lr_handled = False
    if has_l_tok and has_r_tok:
        sub_parts = re.split(r"\b(?:còn|và|trong\s+khi|,|;)\b", low)
        l_parts = [p for p in sub_parts if any(k in p for k in ("tay trái", "bên trái", "left"))]
        r_parts = [p for p in sub_parts if any(k in p for k in ("tay phải", "bên phải", "right"))]
        if l_parts and r_parts:
            m_l = _match_single_arm_gesture(" ".join(l_parts), reply_text)
            m_r = _match_single_arm_gesture(" ".join(r_parts), reply_text)
            if m_l or m_r:
                split_lr_handled = True
                if m_l:
                    spec.left_arm = m_l[0]
                    spec.intent = spec.intent or m_l[1]
                    spec.hold_end_pose = spec.hold_end_pose or m_l[3]
                    tags.append(f"L={m_l[0].zone}:{m_l[0].finger}")
                if m_r:
                    spec.right_arm = m_r[0]
                    spec.intent = m_r[1] or spec.intent
                    spec.hold_end_pose = spec.hold_end_pose or m_r[3]
                    tags.append(f"R={m_r[0].zone}:{m_r[0].finger}")

    if not split_lr_handled:
        m_arm = _match_single_arm_gesture(low, reply_text)
        if m_arm is not None:
            arm_act, int_ov, def_bi, hold_p = m_arm
            if int_ov == "speech_excited_energetic" and arm_act.zone == "high_wave" and re.search(
                r"\b(nhảy|múa|quẩy|vũ\s+điệu|dance)\b", low
            ):
                spec.is_dance = True
                tags.append("DANCE_120BPM")
            else:
                side = _detect_hand_side(low, default_bilateral=def_bi)
                spec.intent = int_ov
                spec.hold_end_pose = hold_p
                relaxed = ArmActionSpec("relaxed_side", "natural_drape", "inward_body", "soft_open", 0.0)
                if arm_act.zone == "arms_crossed":
                    spec.left_arm = arm_act
                    spec.right_arm = arm_act
                    tags.append(f"BOTH=arms_crossed:{arm_act.finger}")
                elif arm_act.zone == "chest_clasp":
                    spec.left_arm = ArmActionSpec("chest_heart", "tucked_rib", "inward_body", arm_act.finger, 0.18)
                    spec.right_arm = arm_act
                    tags.append(f"BOTH=chest_clasp:{arm_act.finger}")
                elif side == "BOTH":
                    if arm_act.zone in ("chest_heart", "chin_think", "cover_mouth_laugh"):
                        spec.left_arm = ArmActionSpec("chest_heart", "tucked_rib", "inward_body", arm_act.finger, arm_act.pulse)
                        spec.right_arm = ArmActionSpec("chest_clasp", "tucked_rib", "each_other", arm_act.finger, arm_act.pulse)
                    else:
                        spec.left_arm = arm_act
                        spec.right_arm = arm_act
                        if arm_act.zone == "shoulder_wave":
                            spec.intent = "gesture_double_wave_bye"
                    tags.append(f"BOTH={arm_act.zone}:{arm_act.finger}")
                elif side == "L":
                    spec.left_arm = arm_act
                    spec.right_arm = relaxed
                    spec.shift_cm = -1.2
                    tags.append(f"L={arm_act.zone}:{arm_act.finger}")
                else:
                    spec.right_arm = arm_act
                    spec.left_arm = relaxed
                    spec.shift_cm = 1.2
                    tags.append(f"R={arm_act.zone}:{arm_act.finger}")

    if any(k in low for k in ("cúi chào", "cúi đầu chào", "cúi người", "gập người chào", "polite bow", "bow")):
        spec.intent = "gesture_polite_bow"
        spec.gaze_pitch_deg = 14.0
        tags.append("BODY=polite_bow")
    elif any(k in low for k in ("lắc đầu", "từ chối lắc", "shake head")):
        spec.intent = "gesture_shake_disagree"
        tags.append("HEAD=shake_disagree")
    elif any(k in low for k in ("gật đầu", "gật gật", "nod")):
        if spec.intent is None or spec.intent.startswith("speech_"):
            spec.intent = "gesture_nod_agree"
        spec.nod_beat = 0.95
        tags.append("HEAD=nod_agree")

    if "nghiêng đầu" in low or "tilt head" in low:
        spec.gaze_tilt_deg = -11.0 if "phải" in low else 11.0
        tags.append(f"TILT={spec.gaze_tilt_deg}")
    if any(k in low for k in ("nhìn sang trái", "quay mặt sang trái", "quay đầu sang trái", "look left")):
        spec.gaze_yaw_deg = 19.0
        spec.hold_end_pose = True
        tags.append("GAZE=left")
    elif any(k in low for k in ("nhìn sang phải", "quay mặt sang phải", "quay đầu sang phải", "look right")):
        spec.gaze_yaw_deg = -19.0
        spec.hold_end_pose = True
        tags.append("GAZE=right")
    if any(k in low for k in ("ngước lên", "nhìn lên trời", "nhìn lên cao", "ngẩng đầu", "look up")):
        spec.gaze_pitch_deg = -15.0
        spec.hold_end_pose = True
        tags.append("GAZE=up")
    elif any(k in low for k in ("cúi mặt", "nhìn xuống", "look down")) and spec.intent != "gesture_polite_bow":
        spec.gaze_pitch_deg = 14.0
        spec.hold_end_pose = True
        tags.append("GAZE=down")

    if any(k in low for k in ("nháy mắt", "đá lông nheo", "wink")):
        spec.lid_mode = "wink_r"
        spec.face_expr = "confident_smile"
        spec.valence = 0.72
        tags.append("FACE=wink_r")
    elif any(k in low for k in ("cười tít mắt", "cười ha ha", "cười thật tươi", "cười lớn")):
        spec.lid_mode = "closed_laugh"
        spec.face_expr = "joy_bright"
        spec.valence = 0.88
        spec.arousal = 0.78
        tags.append("FACE=closed_laugh")
    elif any(k in low for k in ("biểu cảm buồn", "mặt buồn", "tỏ vẻ buồn")):
        spec.face_expr = "empathetic_sad"
        spec.valence = -0.35
        spec.arousal = 0.35
        spec.brow_raise = 0.48
        tags.append("FACE=sad")
    elif any(k in low for k in ("ngạc nhiên", "mở to mắt", "bất ngờ")):
        spec.face_expr = "curious_wide"
        spec.brow_raise = 0.75
        spec.arousal = 0.68
        tags.append("FACE=surprised")

    return spec, tags


def _clause_has_any_directive(spec: ClauseStageSpec) -> bool:
    return any(
        x is not None
        for x in (
            spec.left_arm,
            spec.right_arm,
            spec.intent,
            spec.face_expr,
            spec.lid_mode,
            spec.gaze_yaw_deg,
            spec.gaze_pitch_deg,
            spec.gaze_tilt_deg,
            spec.nod_beat,
        )
    ) or spec.is_dance


def parse_local_stage_commands(user_text: str, reply_text: str = "") -> LocalStageGroundingResult:
    """100% Local Deterministic Stage-Command, Per-Digit Finger & Speed Extractor (<0.4 ms on CPU)."""
    spd_mul, dur_ov, spd_tag = parse_motion_speed_directive(user_text)
    raw_clauses = [c.strip() for c in _SEQ_SPLIT_RE.split(user_text or "") if c.strip()]
    clauses_out: list[ClauseStageSpec] = []
    all_tags: list[str] = []

    for idx_c, cl in enumerate(raw_clauses):
        rep_ctx = reply_text if idx_c == len(raw_clauses) - 1 else ""
        sp, tgs = _parse_clause_stage_spec(cl, rep_ctx)
        if _clause_has_any_directive(sp):
            clauses_out.append(sp)
            all_tags.extend(tgs)

    if not clauses_out and reply_text:
        u_low = (user_text or "").lower()
        if any(
            trig in u_low
            for trig in ("động tác", "tạo dáng", "cử chỉ", "biểu diễn", "làm thử", "pose", "gesture", "action")
        ):
            sp_r, tgs_r = _parse_clause_stage_spec(reply_text, "")
            if _clause_has_any_directive(sp_r):
                clauses_out.append(sp_r)
                all_tags.extend(tgs_r)

    if spd_tag:
        all_tags.append(spd_tag)

    if not clauses_out:
        return LocalStageGroundingResult(
            has_explicit_command=False,
            motion_speed=spd_mul,
            transition_sec_override=dur_ov,
            summary_tag=spd_tag,
        )

    is_dance = any(c.is_dance for c in clauses_out)
    hold_end = clauses_out[-1].hold_end_pose and not is_dance
    return LocalStageGroundingResult(
        has_explicit_command=True,
        hold_end_pose=hold_end,
        is_dance=is_dance,
        motion_speed=spd_mul,
        transition_sec_override=dur_ov,
        summary_tag=" -> ".join(all_tags),
        clauses=clauses_out,
    )


def resolve_finger_shape_5digits(shape_name: str, default_curl: float) -> tuple[tuple[float, float, float, float, float], str]:
    """Maps any named or `digits_ABCDE` finger shape to exact 5-digit curl `[0.0=straight .. 1.0=tight_fist]`
    for `(Thumb, Index, Middle, Ring, Little)` plus splay mode (`'v_sign' | 'fan' | 'none'`)."""
    s = (shape_name or "soft_open").strip().lower()
    if s == "peace_v":
        return (1.0, 0.0, 0.0, 1.0, 1.0), "v_sign"
    if s == "index_point":
        return (1.0, 0.0, 1.0, 1.0, 1.0), "none"
    if s == "closed_fist":
        return (1.0, 1.0, 1.0, 1.0, 1.0), "none"
    if s == "thumb_up":
        return (0.0, 1.0, 1.0, 1.0, 1.0), "none"
    if s == "rock_horn":
        return (1.0, 0.0, 1.0, 1.0, 0.0), "fan"
    if s == "shaka_call":
        return (0.0, 1.0, 1.0, 1.0, 0.0), "fan"
    if s == "three_fingers":
        return (1.0, 0.0, 0.0, 0.0, 1.0), "fan"
    if s == "ok_sign":
        return (0.72, 0.78, 0.0, 0.0, 0.0), "fan"
    if s == "spread_expressive":
        return (0.05, 0.04, 0.04, 0.05, 0.06), "fan"
    if s.startswith("digits_") and len(s) == 12:
        vals = tuple(1.0 if ch == "1" else 0.0 for ch in s[7:12])
        splay = "v_sign" if vals[1] < 0.2 and vals[2] < 0.2 and vals[3] > 0.7 else ("fan" if sum(vals) <= 1.5 else "none")
        return vals, splay  # type: ignore[return-value]
    c = max(0.0, min(0.85, float(default_curl) * 0.55))
    return (c * 0.6, c * 0.85, c * 0.95, c * 1.05, c * 1.12), "none"


def apply_stage_grounding_to_hef_plan(
    ai_plan: Any,
    grounding: LocalStageGroundingResult,
    HefBeatDirectiveCls: Any,
    HefTurnPlanCls: Any,
    tts_dur: float,
) -> Any:
    if not grounding.has_explicit_command or not grounding.clauses:
        return ai_plan

    if grounding.is_dance:
        d_each = round(max(1.1, tts_dur / 4.0), 2)
        dance_beats = [
            HefBeatDirectiveCls(
                speaker="ai",
                dur_sec=d_each,
                intent="speech_excited_energetic",
                l_zone="relaxed_side",
                l_elbow="natural_drape",
                l_palm="inward_body",
                l_finger="soft_open",
                l_pulse=0.20,
                r_zone="high_wave",
                r_elbow="raised_side",
                r_palm="forward_open",
                r_finger="spread_expressive",
                r_pulse=0.82,
                shift_cm=3.2,
                face_expr="joy_bright",
                valence=0.85,
                arousal=0.78,
                brow_raise=0.38,
                lid_mode="open_sparkle",
                gaze_yaw_deg=5.0,
                gaze_pitch_deg=-3.0,
                gaze_tilt_deg=6.0,
                nod_beat=0.65,
            ),
            HefBeatDirectiveCls(
                speaker="ai",
                dur_sec=d_each,
                intent="gesture_peace_sign",
                l_zone="peace_cheek",
                l_elbow="raised_side",
                l_palm="forward_open",
                l_finger="peace_v",
                l_pulse=0.65,
                r_zone="hip_akimbo",
                r_elbow="flared_out",
                r_palm="inward_body",
                r_finger="gentle_curl",
                r_pulse=0.30,
                shift_cm=-3.2,
                face_expr="confident_smile",
                valence=0.82,
                arousal=0.74,
                brow_raise=0.34,
                lid_mode="wink_r",
                gaze_yaw_deg=-5.0,
                gaze_pitch_deg=-1.5,
                gaze_tilt_deg=-7.0,
                nod_beat=0.60,
            ),
            HefBeatDirectiveCls(
                speaker="ai",
                dur_sec=d_each,
                intent="gesture_heart_pose",
                l_zone="chest_heart",
                l_elbow="tucked_rib",
                l_palm="inward_body",
                l_finger="lightly_grazing",
                l_pulse=0.48,
                r_zone="chest_clasp",
                r_elbow="tucked_rib",
                r_palm="each_other",
                r_finger="gentle_curl",
                r_pulse=0.48,
                shift_cm=2.8,
                face_expr="joy_bright",
                valence=0.88,
                arousal=0.76,
                brow_raise=0.36,
                lid_mode="closed_laugh",
                gaze_yaw_deg=3.0,
                gaze_pitch_deg=-2.0,
                gaze_tilt_deg=5.0,
                nod_beat=0.62,
            ),
            HefBeatDirectiveCls(
                speaker="ai",
                dur_sec=d_each,
                intent="gesture_double_wave_bye",
                l_zone="high_wave",
                l_elbow="raised_side",
                r_zone="high_wave",
                r_elbow="raised_side",
                l_palm="forward_open",
                r_palm="forward_open",
                l_finger="peace_v",
                r_finger="peace_v",
                l_pulse=0.78,
                r_pulse=0.78,
                shift_cm=-2.5,
                face_expr="joy_bright",
                valence=0.86,
                arousal=0.75,
                brow_raise=0.40,
                lid_mode="open_sparkle",
                gaze_yaw_deg=0.0,
                gaze_pitch_deg=-3.5,
                gaze_tilt_deg=4.0,
                nod_beat=0.65,
            ),
        ]
        return HefTurnPlanCls(mood="cheerful_joy", energy=0.86, beats=dance_beats)

    src_beats = list(ai_plan.beats) if ai_plan.beats else []
    n_clauses = len(grounding.clauses)
    target_n = max(len(src_beats), max(2, n_clauses))
    while len(src_beats) < target_n:
        base_b = src_beats[-1]
        src_beats.append(HefBeatDirectiveCls(**dict(base_b.__dict__)))

    new_beats = []
    for i, b in enumerate(src_beats):
        c_idx = min(n_clauses - 1, int(i * n_clauses / max(1, len(src_beats))))
        cs = grounding.clauses[c_idx]
        d = dict(b.__dict__)

        if cs.left_arm is not None:
            d["l_zone"] = cs.left_arm.zone
            d["l_elbow"] = cs.left_arm.elbow
            d["l_palm"] = cs.left_arm.palm
            d["l_finger"] = cs.left_arm.finger
            d["l_pulse"] = round(cs.left_arm.pulse * (1.0 if i % 2 == 0 else 0.70), 2)
        if cs.right_arm is not None:
            d["r_zone"] = cs.right_arm.zone
            d["r_elbow"] = cs.right_arm.elbow
            d["r_palm"] = cs.right_arm.palm
            d["r_finger"] = cs.right_arm.finger
            d["r_pulse"] = round(cs.right_arm.pulse * (1.0 if i % 2 == 0 else 0.70), 2)

        if cs.intent is not None:
            d["intent"] = cs.intent
        if cs.face_expr is not None:
            d["face_expr"] = cs.face_expr
        if cs.valence is not None:
            d["valence"] = cs.valence
        if cs.arousal is not None:
            d["arousal"] = cs.arousal
        if cs.brow_raise is not None:
            d["brow_raise"] = cs.brow_raise
        if cs.lid_mode is not None:
            d["lid_mode"] = cs.lid_mode if (i == 0 or n_clauses > 1) else "open_sparkle"
        if cs.gaze_yaw_deg is not None:
            d["gaze_yaw_deg"] = cs.gaze_yaw_deg
        if cs.gaze_pitch_deg is not None:
            d["gaze_pitch_deg"] = cs.gaze_pitch_deg
        if cs.gaze_tilt_deg is not None:
            d["gaze_tilt_deg"] = cs.gaze_tilt_deg
        if cs.nod_beat is not None:
            d["nod_beat"] = cs.nod_beat
        if cs.shift_cm is not None:
            d["shift_cm"] = cs.shift_cm if i % 2 == 0 else round(cs.shift_cm * 0.55, 1)
        if grounding.transition_sec_override and i == 0:
            d["dur_sec"] = max(float(d.get("dur_sec", 2.0)), float(grounding.transition_sec_override) + 0.6)

        new_beats.append(HefBeatDirectiveCls(**d))

    return HefTurnPlanCls(mood=ai_plan.mood, energy=max(ai_plan.energy, 0.66), beats=new_beats)
