import base64
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import re
import os
from datetime import datetime
from openai import OpenAI
import time
import cv2
import json
import schedule
import threading
import concurrent.futures

# ============================================================
# CONFIG — CAMERAS
# ============================================================
POLYGON_JSON_PATH = "/Users/singhharshvardhan580/Developer/Codes/Floor_analysis/floor_analysis_camera_tamper/polygons.json"

CAMERAS = [
    {"channel": "1001", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch1001.jpg"},
    {"channel": "101",  "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch101.jpg"},
    {"channel": "1501", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch1501.jpg"},
    {"channel": "3101", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch3101.jpg"},
    {"channel": "901",  "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch901.jpg"},
     {"channel": "301",  "reference_image_path": "/path/to/channel_301/reference.jpg"},
    {"channel": "1401", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch1401.jpg"},
    {"channel": "2501", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch2501.jpg"},
    {"channel": "2901", "reference_image_path": "/path/to/channel_2901/reference.jpg"},
    {"channel": "3201", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_imgz/sharda_reference_ch3201.jpg"},
]

RTSP_BASE = "rtsp://admin:infinity%4012@115.245.255.125:554/Streaming/channels/{channel}"

# NOTE: Prefer exporting OPENROUTER_API_KEY in shell env instead of hardcoding.
os.environ["OPENROUTER_API_KEY"] = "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"
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]

MODEL_NAME       = "google/gemini-2.5-flash"
JUDGE_MODEL_NAME = "google/gemini-2.5-flash"

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
judge_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

NUM_VLM_RUNS           = 1
TOTAL_DURATION_MINUTES = 30
INTERVAL_MINUTES       = 5
MAX_FRAME_RETRIES      = 3
FRAME_RETRY_DELAY      = 5   # seconds

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
PARENT_OUTPUT_FOLDER = (
    f"/Users/singhharshvardhan580/Developer/Codes/Floor_analysis/"
    f"floor_analysis_camera_tamper/output/LIVE_RUN_{RUN_TIMESTAMP}"
)
os.makedirs(PARENT_OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# UPDATED JUDGE SYSTEM PROMPT (ONLY CLEANLINESS + CAMERA)
# ============================================================
JUDGE_SYSTEM_PROMPT = r"""
You are a strict industrial safety classifier.

You will receive a structured JUDGE PACKET containing:
- INPUT_IMAGE_INDEX (image ordering description)
- FLOOR SUMMARY_FLAGS (ROI-grounded)
- FLOOR EVIDENCE (ROI-grounded, non-human only)
- HUMAN_PRESENCE
- CAMERA_TAMPERING_FLAGS (FULL RAW frame only)
- CAMERA_TAMPERING_EVIDENCE (FULL RAW frame only)
- DERIVED_LABELS (may be wrong)

Return ONLY these six lines (no extra text, no blank lines between):

FLOOR_CLEAN: [0|1]
FLOOR_REASON: <one sentence explaining the decision>
CAMERA_TAMPERED: [0|1]
CAMERA_REASON: <one sentence explaining the decision>

------------------------------------------------------------
DOMAIN SEPARATION (critical)
------------------------------------------------------------
- Floor logic must not use camera flags/evidence.
- Camera logic must not use floor flags/evidence.
- Humans do NOT affect FLOOR.
- Humans CAN affect CAMERA_TAMPERED only if HUMAN_BLOCKING_CAMERA_VIEW=yes.

------------------------------------------------------------
FACTORY CONTEXT (very important)
------------------------------------------------------------
Factories often have ORDERLY/STAGED items (e.g., buckets, boxes, bins, stacked bags) placed in storage edges or under desks.
These are NOT automatically hazards.

Use these principles:
- Do NOT mark TRASH/DEBRIS unless the report indicates LITTER/LOOSE/WASTE, scattered mess, spills, contamination, or clearly improper disposal.
- If the report says an item is PRESENT_IN_REFERENCE=yes (or NET_CHANGE=none), it should not be treated as a NEW hazard.
  (However: a spill, wetness, powder, or stain is still a hazard even if persistent.)

------------------------------------------------------------
FLOOR_CLEAN
------------------------------------------------------------
Set FLOOR_CLEAN = 0 if ANY (non-human, visually confirmed):
- WET_OR_LIQUID_CONFIRMED = yes
- POWDER_OR_DUST_CONFIRMED = yes
- CONTAMINATION_STAIN_CONFIRMED = yes
- TRASH_OR_DEBRIS_PRESENT = multiple_or_scattered
  BUT: treat TRASH_OR_DEBRIS as valid only if evidence indicates TRASH_LITTER_INDICATOR=yes
       and not merely ORDERLY_STAGED_STORAGE=yes.

Set FLOOR_CLEAN = 1 if ALL are true:
- WET=no AND POWDER=no AND STAIN=no
- TRASH in {none, single_tiny} OR TRASH flag appears due to staged storage (ignore it)

If any are unknown:
- Use EVIDENCE only if explicit (trash litter/spill etc.).
- Otherwise FLOOR_CLEAN = 1 (fail-safe for staged environments unless explicit hazard).

------------------------------------------------------------
CAMERA_TAMPERED
------------------------------------------------------------
Camera tampering MUST be judged ONLY from FULL RAW frames (not ROI masks, not blacked-out ROI composites).

Set CAMERA_TAMPERED = 1 if ANY:
- DEFOCUS_OR_BLUR = yes
- CAMERA_DISPLACED_OR_REPOSITIONED = yes
- CAMERA_MOTION_OR_SHAKE = yes
- LENS_COVERED_OR_OBSCURED = yes
- SEVERE_OVEREXPOSURE_OR_GLARE = yes
- SEVERE_UNDEREXPOSURE_OR_BLACKOUT = yes
- FROZEN_FRAME_SUSPECTED = yes
- HUMAN_BLOCKING_CAMERA_VIEW = yes

Set CAMERA_TAMPERED = 0 if ALL above are explicitly "no".

If any are unknown:
- Use CAMERA_TAMPERING_EVIDENCE if explicit.
- Otherwise CAMERA_TAMPERED = 0.

Output only the six lines.
""".strip()

# ============================================================
# UPDATED VLM PROMPT (ONLY CLEANLINESS + CAMERA)
# ============================================================
PROMPT_TEMPLATE = r"""
You are generating a structured JUDGE PACKET for a downstream safety classifier.

You will be given multiple images (reference + current). You MUST use them as follows:

- CAMERA_TAMPERING: use ONLY FULL RAW frames (Reference FULL RAW vs Current FULL RAW).
  Do NOT use any ROI-masked images for camera tampering.

- FLOOR_CLEANLINESS: primary evidence is ROI crops.
  Use ROI BBOX crops for context (staged storage zones, under-desk areas).
  Use ROI MASKED crops for precise floor visibility inside polygon.

FACTORY CONTEXT:
- Many items (buckets/boxes/bins/stacked bags) may be ORDERLY/STAGED storage and are NOT trash.
- Do NOT call orderly storage "trash" unless clear litter/waste is present.

------------------------------------------------------------
INPUT_IMAGE_INDEX (fixed)
------------------------------------------------------------
Image 1: REFERENCE_FULL_RAW                (can be used for reference context understanding)
Image 2: CURRENT_FULL_RAW
Image 3: REFERENCE_FULL_WITH_ROI_OVERLAY   (visual locator only; NOT for camera tampering)
Image 4: CURRENT_FULL_WITH_ROI_OVERLAY     (visual locator only; NOT for camera tampering)
Image 5: REFERENCE_ROI_BBOX_CROP_UNMASKED  (context)
Image 6: CURRENT_ROI_BBOX_CROP_UNMASKED    (context)
Image 7: REFERENCE_ROI_CROP_MASKED         (primary ROI evidence)
Image 8: CURRENT_ROI_CROP_MASKED           (primary ROI evidence)

------------------------------------------------------------
GLOBAL RULES
------------------------------------------------------------
1) PEOPLE:
   - Humans are NEVER floor hazards.
   - Humans MAY count as CAMERA_TAMPERING ONLY if they block the camera view.
   - Human mentions must be isolated in HUMAN_PRESENCE only.

2) Conservative + difference-based:
   - Only say an object is NEW if clearly present in CURRENT and absent in REFERENCE.
   - If unsure, set UNKNOWN.
   - Do NOT invent changes.

3) Staged vs Trash:
   - ORDERLY/STAGED items (neatly stacked, placed by wall/under desk/in corner) are NOT trash.
   - Trash/debris implies litter/waste/scattered loose items not in an orderly storage zone.

4) Lighting:
   - Shadows/gradients are NOT spills.
   - Normal lighting variation is NOT tampering.

------------------------------------------------------------
SECTION 1: FLOOR SUMMARY_FLAGS (ROI-grounded)
------------------------------------------------------------
WET_OR_LIQUID_CONFIRMED: [yes|no|unknown]
POWDER_OR_DUST_CONFIRMED: [yes|no|unknown]
CONTAMINATION_STAIN_CONFIRMED: [yes|no|unknown]

# TRASH must reflect LITTER/WASTE, not staged storage
TRASH_LITTER_INDICATOR: [yes|no|unknown]
ORDERLY_STAGED_STORAGE_PRESENT: [yes|no|unknown]
TRASH_OR_DEBRIS_PRESENT: [none|single_tiny|multiple_or_scattered|unknown]

------------------------------------------------------------
SECTION 2: FLOOR EVIDENCE (ROI-grounded, non-human only)
------------------------------------------------------------
Provide 3–7 bullets. Each bullet MUST include these fields exactly:
- ITEM: <short name>
- NET_CHANGE: [added|removed|none|unknown]
- PRESENT_IN_REFERENCE: [yes|no|unknown]
- WHERE_IN_ROI: <bottom-left/center/top-right etc.>
- STAGED_OR_ORDERLY: [yes|no|unknown]
- WHY_RELEVANT: [cleanliness|none]
- CONFIDENCE: [High|Med|Low]

Rules:
- If STAGED_OR_ORDERLY=yes and WHY_RELEVANT=cleanliness, it should NOT contribute to TRASH unless TRASH_LITTER_INDICATOR=yes.

------------------------------------------------------------
SECTION 3: HUMAN_PRESENCE (isolated)
------------------------------------------------------------
HUMAN_VISIBLE_IN_ROI: [yes|no]
HUMAN_BLOCKING_FLOOR_REGION: [yes|no]
HUMAN_BLOCKING_CAMERA_VIEW: [yes|no]
# HUMAN_BLOCKING_CAMERA_VIEW=yes only if a person dominates/blocks a major portion of FULL RAW frame.

------------------------------------------------------------
SECTION 4: CAMERA_TAMPERING_FLAGS (FULL RAW frames only)
------------------------------------------------------------
Compare Image 1 vs Image 2 ONLY.

DEFOCUS_OR_BLUR: [yes|no|unknown]
CAMERA_DISPLACED_OR_REPOSITIONED: [yes|no|unknown]
CAMERA_MOTION_OR_SHAKE: [yes|no|unknown]
LENS_COVERED_OR_OBSCURED: [yes|no|unknown]
SEVERE_OVEREXPOSURE_OR_GLARE: [yes|no|unknown]
SEVERE_UNDEREXPOSURE_OR_BLACKOUT: [yes|no|unknown]
FROZEN_FRAME_SUSPECTED: [yes|no|unknown]

------------------------------------------------------------
SECTION 5: CAMERA_TAMPERING_EVIDENCE (FULL RAW frames only)
------------------------------------------------------------
Provide 3–6 bullets. Each must include:
- WHAT changed vs reference (Image 1 vs 2)
- WHY it indicates tampering or stability
- CONFIDENCE: [High|Med|Low]

------------------------------------------------------------
SECTION 6: DERIVED_LABELS (strict logic)
------------------------------------------------------------
FLOOR_CLEANLINESS: [clean|unclean|unknown]
CAMERA_TAMPERED: [yes|no|unknown]

Derivation rules:

FLOOR_CLEANLINESS:
- unclean if WET=yes OR POWDER=yes OR STAIN=yes OR TRASH=multiple_or_scattered
  BUT only if TRASH_LITTER_INDICATOR=yes (not staged storage).
- clean if WET=no AND POWDER=no AND STAIN=no AND TRASH in {none, single_tiny}
  OR trash is only staged storage (ORDERLY_STAGED_STORAGE_PRESENT=yes and TRASH_LITTER_INDICATOR=no).
- else unknown

CAMERA_TAMPERED:
- yes if any camera flag=yes OR HUMAN_BLOCKING_CAMERA_VIEW=yes
- no if all camera flags=no and HUMAN_BLOCKING_CAMERA_VIEW=no
- else unknown

CRITICAL:
- No human mentions outside HUMAN_PRESENCE.
- Do not use ROI-masked images for camera tampering.
- Output must contain ONLY the sections above, in order, with EXACT keys.
"""

# ============================================================
# POLYGON NORMALIZATION HELPERS
# ============================================================
def normalize_polygon(polygon, img_width, img_height):
    return [(x / img_width, y / img_height) for (x, y) in polygon]

def denormalize_polygon(norm_polygon, img_width, img_height):
    return [(int(round(nx * img_width)), int(round(ny * img_height))) for (nx, ny) in norm_polygon]

# ============================================================
# IMAGE ENCODING HELPERS
# ============================================================
def pil_to_base64(pil_image):
    import io
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ============================================================
# ROI / DRAW HELPERS
# ============================================================
def draw_polygon_overlay(img, polygon, fill_rgba=(0, 255, 0, 40), outline_rgb=(0, 255, 0)):
    base = img.convert("RGBA").copy()
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay, "RGBA")
    d.polygon(polygon, fill=fill_rgba, outline=outline_rgb + (255,))
    return Image.alpha_composite(base, overlay).convert("RGB")

def polygon_bbox(polygon, w, h):
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    minx, maxx = max(min(xs), 0), min(max(xs), w - 1)
    miny, maxy = max(min(ys), 0), min(max(ys), h - 1)
    return (minx, miny, maxx, maxy)

def crop_polygon_bbox_unmasked(pil_img, polygon):
    """
    Returns bbox crop WITHOUT masking (keeps scene context within bbox).
    """
    img = pil_img.convert("RGB")
    w, h = img.size
    (minx, miny, maxx, maxy) = polygon_bbox(polygon, w, h)
    return img.crop((minx, miny, maxx, maxy)), (minx, miny, maxx, maxy)

def mask_and_crop_polygon(pil_img, polygon):
    """
    Returns masked ROI crop (outside polygon black) + bbox.
    This is for precise floor evidence inside polygon.
    """
    img = pil_img.convert("RGB")
    w, h = img.size
    (minx, miny, maxx, maxy) = polygon_bbox(polygon, w, h)

    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)

    black = Image.new("RGB", (w, h), (0, 0, 0))
    masked = Image.composite(img, black, mask)
    cropped = masked.crop((minx, miny, maxx, maxy))
    return cropped, (minx, miny, maxx, maxy)

def select_polygon_points(pil_img, title):
    plt.figure(figsize=(14, 9))
    plt.imshow(pil_img)
    plt.title(title, fontsize=13)
    plt.axis("off")
    pts = plt.ginput(n=-1, timeout=0)
    plt.close()

    polygon = [(int(x), int(y)) for (x, y) in pts]
    if len(polygon) < 3:
        raise ValueError("Need at least 3 points to form a polygon.")
    return polygon

# ============================================================
# COMPARISON IMAGE
# ============================================================
def create_comparison_image(img_left, img_right, label_left, label_right, output_path):
    lw, lh = img_left.size
    rw, rh = img_right.size
    target_h = min(lh, rh, 900)

    def resize_to_h(img, th):
        w, h = img.size
        return img.resize((int(w * (th / h)), th))

    L = resize_to_h(img_left, target_h)
    R = resize_to_h(img_right, target_h)

    gap = 30
    top = 60
    out = Image.new("RGB", (L.width + R.width + gap + 20, target_h + top + 10), "white")
    out.paste(L, (10, top))
    out.paste(R, (10 + L.width + gap, top))

    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except:
        font = ImageFont.load_default()

    d.text((10, 15), label_left, fill="green", font=font)
    d.text((10 + L.width + gap, 15), label_right, fill="blue", font=font)

    out.save(output_path)
    return out

# ============================================================
# ANNOTATED IMAGE WITH REPORT TEXT
# ============================================================
def extract_score(text):
    m = re.search(r"Cleanliness Score:\s*\[?\s*(\d{1,3})\s*\]?\s*%", text, re.IGNORECASE)
    if m:
        return f"{m.group(1)}%"
    perc = re.findall(r"(\d{1,3})\s*%", text)
    return (perc[-1] + "%") if perc else "N/A"

def extract_clean_flag(text):
    m = re.search(r"CLEAN:\s*([01])", text)
    if m:
        return int(m.group(1))
    return None

def extract_risk(text):
    m = re.search(r"RISK:\s*(CRITICAL|HIGH|MODERATE|LOW|NONE)", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return "N/A"

def create_annotated_image(img, score, description, output_path, polygon=None):
    img_w, img_h = img.size
    annotated_img = img.copy()

    if polygon:
        annotated_img = draw_polygon_overlay(
            annotated_img, polygon,
            fill_rgba=(255, 0, 0, 35),
            outline_rgb=(255, 0, 0)
        )

    text_h = 280
    canvas = Image.new("RGB", (img_w, img_h + text_h), "white")
    canvas.paste(annotated_img, (0, 0))
    d = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_text  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font_title = ImageFont.load_default()
        font_text  = ImageFont.load_default()

    d.text((12, img_h + 12), f"Score: {score}", fill="black", font=font_title)

    max_chars = 100
    words = description.split()
    lines, line = [], []
    for w in words:
        line.append(w)
        if len(" ".join(line)) > max_chars:
            line.pop()
            lines.append(" ".join(line))
            line = [w]
    if line:
        lines.append(" ".join(line))

    y = img_h + 55
    for ln in lines[:9]:
        d.text((12, y), ln, fill="black", font=font_text)
        y += 24

    canvas.save(output_path)
    return canvas

# ============================================================
# RTSP FRAME FETCH
# ============================================================
def fetch_frame_from_rtsp(rtsp_url, retries=MAX_FRAME_RETRIES, delay=FRAME_RETRY_DELAY,
                          initial_wait=0, drain_seconds=5):
    for attempt in range(1, retries + 1):
        print(f"  [RTSP] Fetch attempt {attempt}/{retries} ...")
        cap = None
        try:
            cap = cv2.VideoCapture(rtsp_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise RuntimeError("Could not open RTSP stream.")

            if initial_wait > 0:
                print(f"  [RTSP] Waiting {initial_wait}s after hitting stream...")
                time.sleep(initial_wait)

            print(f"  [RTSP] Draining stream for {drain_seconds}s to sync HEVC decoder...")
            drain_end = time.time() + drain_seconds
            while time.time() < drain_end:
                cap.grab()

            ret, frame = cap.read()
            cap.release()
            cap = None

            if not ret or frame is None:
                raise RuntimeError("cap.read() returned no frame after drain.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            std_dev = gray.std()
            if std_dev < 2.0:
                raise RuntimeError(
                    f"Frame appears blank/corrupted (std_dev={std_dev:.2f}). Will retry."
                )

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)
            print(f"  [RTSP] Frame fetched successfully (std_dev={std_dev:.2f}).")
            return pil_frame

        except Exception as e:
            if cap is not None:
                cap.release()
            print(f"  [RTSP] Attempt {attempt} failed: {e}")
            if attempt < retries:
                print(f"  [RTSP] Retrying in {delay}s...")
                time.sleep(delay)

    print("  [RTSP] All fetch attempts failed. Skipping this interval.")
    return None

# ============================================================
# VLM INFERENCE (UPDATED IMAGE SET)
# ============================================================
def run_inference_openrouter(
    ref_full_raw,
    curr_full_raw,
    ref_full_overlay,
    curr_full_overlay,
    ref_roi_bbox_unmasked,
    curr_roi_bbox_unmasked,
    ref_roi_masked,
    curr_roi_masked,
):
    """
    Sends 8 images in fixed order per PROMPT_TEMPLATE.
    - Camera tampering uses ONLY raw full frames (images 1-2).
    - ROI masked images are never to be used for camera tampering.
    """
    prompt = PROMPT_TEMPLATE

    b64_1 = pil_to_base64(ref_full_raw)
    b64_2 = pil_to_base64(curr_full_raw)
    b64_3 = pil_to_base64(ref_full_overlay)
    b64_4 = pil_to_base64(curr_full_overlay)
    b64_5 = pil_to_base64(ref_roi_bbox_unmasked)
    b64_6 = pil_to_base64(curr_roi_bbox_unmasked)
    b64_7 = pil_to_base64(ref_roi_masked)
    b64_8 = pil_to_base64(curr_roi_masked)

    t0 = time.perf_counter()
    raw = client.chat.completions.with_raw_response.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_1}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_2}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_3}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_4}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_5}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_6}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_7}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_8}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        max_tokens=1400,
        temperature=0.1,
    )
    t1 = time.perf_counter()

    completion = raw.parse()
    output_text = completion.choices[0].message.content or ""
    elapsed_s = t1 - t0

    headers = raw.headers or {}
    cost = (
        headers.get("x-openrouter-cost")
        or headers.get("X-OpenRouter-Cost")
        or headers.get("x-openrouter-billable-cost")
        or headers.get("X-OpenRouter-Billable-Cost")
    )

    usage = completion.usage
    prompt_tokens     = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens      = getattr(usage, "total_tokens", None)

    return output_text, elapsed_s, cost, headers, prompt_tokens, completion_tokens, total_tokens

# ============================================================
# JUDGE INFERENCE (ONLY FLOOR + CAMERA)
# ============================================================
def parse_judge_output(text: str) -> dict:
    def _int(pattern, t):
        m = re.search(pattern, t, re.IGNORECASE)
        return int(m.group(1)) if m else None

    def _str(pattern, t):
        m = re.search(pattern, t, re.IGNORECASE)
        return m.group(1).strip() if m else "N/A"

    floor_clean     = _int(r"FLOOR_CLEAN:\s*([01])\b", text)
    floor_reason    = _str(r"FLOOR_REASON:\s*(.+)", text)
    camera_tampered = _int(r"CAMERA_TAMPERED:\s*([01])\b", text)
    camera_reason   = _str(r"CAMERA_REASON:\s*(.+)", text)

    if floor_clean is None or camera_tampered is None:
        raise ValueError(f"Judge output malformed — missing required fields:\n{text}")

    return {
        "floor_clean": floor_clean,          # 1 = clean, 0 = unclean
        "floor_reason": floor_reason,
        "camera_tampered": camera_tampered,  # 1 = tampered, 0 = not tampered
        "camera_reason": camera_reason,
    }

def run_judge_openrouter(audit_text: str, temperature: float = 0.0, max_tokens: int = 220):
    t0 = time.perf_counter()
    raw = judge_client.chat.completions.with_raw_response.create(
        model=JUDGE_MODEL_NAME,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user",   "content": audit_text},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    t1 = time.perf_counter()

    completion = raw.parse()
    out_text = completion.choices[0].message.content or ""

    headers = raw.headers or {}
    cost = (
        headers.get("x-openrouter-cost")
        or headers.get("X-OpenRouter-Cost")
        or headers.get("x-openrouter-billable-cost")
        or headers.get("X-OpenRouter-Billable-Cost")
    )

    parsed = parse_judge_output(out_text)
    return out_text, parsed, (t1 - t0), cost

# ============================================================
# SAVE OUTPUTS (ONLY CLEANLINESS + CAMERA)
# ============================================================
def _floor_reason_for_outputs(floor_clean: int, judge_floor_reason: str) -> str:
    return "All clean" if floor_clean == 1 else (judge_floor_reason or "N/A")

def save_binary_result_txt(subfolder: str, parsed: dict, judge_raw: str, elapsed_s: float, cost):
    out_path = os.path.join(subfolder, "binary_result.txt")

    floor_reason_out = _floor_reason_for_outputs(parsed["floor_clean"], parsed.get("floor_reason", ""))

    content = [
        "BINARY CLASSIFICATION (LLM JUDGE)",
        "=" * 60,
        f"Judge model: {JUDGE_MODEL_NAME}",
        f"Judge time (sec): {elapsed_s:.3f}",
        f"Judge cost: {cost}",
        "",
        f"FLOOR_CLEAN:     {parsed['floor_clean']}",
        f"FLOOR_REASON:    {floor_reason_out}",
        "",
        f"CAMERA_TAMPERED: {parsed['camera_tampered']}",
        f"CAMERA_REASON:   {parsed['camera_reason']}",
        "",
        "RAW JUDGE OUTPUT",
        "-" * 60,
        judge_raw.strip(),
        "",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(content))
    return out_path

def save_result_json(
    subfolder: str,
    channel: str,
    interval_num: int,
    interval_timestamp: str,
    parsed: dict,
    judge_elapsed: float,
    judge_cost,
    api_elapsed: float,
    cost,
    prompt_tokens,
    completion_tokens,
    total_tokens,
    score: str,
    risk: str
):
    floor_reason_out = _floor_reason_for_outputs(parsed["floor_clean"], parsed.get("floor_reason", ""))

    result = {
        "camera_channel": channel,
        "interval": interval_num,
        "timestamp": interval_timestamp,

        # --- Floor (binary clean/unclean already represented by 1/0) ---
        "floor_clean": parsed["floor_clean"],
        "floor_reason": floor_reason_out,

        # --- Camera ---
        "camera_tampered": parsed["camera_tampered"],
        "camera_reason": parsed["camera_reason"],

        # --- Meta (unchanged) ---
        "cleanliness_score": score,
        "risk": risk,

        "vlm_model": MODEL_NAME,
        "judge_model": JUDGE_MODEL_NAME,
        "vlm_latency_s": round(api_elapsed, 3) if api_elapsed is not None else None,
        "judge_latency_s": round(judge_elapsed, 3) if judge_elapsed is not None else None,
        "vlm_cost": cost,
        "judge_cost": judge_cost,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    out_path = os.path.join(subfolder, "result.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    return out_path

# ============================================================
# RUN ONE COMPARISON INTERVAL (single camera)
# ============================================================
def run_comparison_for_camera(cam_cfg, interval_num, run_start_time, all_run_metrics, metrics_lock):
    channel      = cam_cfg["channel"]
    full_ref     = cam_cfg["full_ref"]
    norm_polygon = cam_cfg["norm_polygon"]
    rtsp_url     = cam_cfg["rtsp_url"]

    interval_label     = f"interval_{interval_num:02d}"
    interval_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    cam_parent = os.path.join(PARENT_OUTPUT_FOLDER, f"camera_{channel}")
    os.makedirs(cam_parent, exist_ok=True)
    subfolder = os.path.join(cam_parent, f"{interval_label}_{interval_timestamp}")
    os.makedirs(subfolder, exist_ok=True)

    tag = f"[CAM {channel} | INT {interval_num:02d}]"
    print(f"\n{tag} {'='*55}")
    print(f"{tag} Starting at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    script_t0 = time.perf_counter()

    # --- Fetch current RAW frame ---
    print(f"{tag} Fetching frame from RTSP...")
    full_curr = fetch_frame_from_rtsp(rtsp_url)
    if full_curr is None:
        print(f"{tag} ⚠️  Skipping — could not fetch frame.")
        with metrics_lock:
            all_run_metrics.setdefault(channel, []).append({
                "interval": interval_num,
                "timestamp": interval_timestamp,
                "subfolder": subfolder,
                "channel": channel,
                "skipped": True,
                "reason": "Frame fetch failed after all retries",
            })
        with open(os.path.join(subfolder, "SKIPPED.txt"), "w") as f:
            f.write(f"Interval {interval_num} skipped: could not fetch frame after {MAX_FRAME_RETRIES} retries.\n")
        return

    # --- Scale polygon to current resolution ---
    curr_w, curr_h = full_curr.size
    curr_polygon = denormalize_polygon(norm_polygon, curr_w, curr_h)

    ref_w, ref_h = full_ref.size
    ref_polygon_px = denormalize_polygon(norm_polygon, ref_w, ref_h)

    # --- Build overlays (locator only) ---
    ref_overlay  = draw_polygon_overlay(full_ref,  ref_polygon_px, fill_rgba=(0,255,0,40), outline_rgb=(0,255,0))
    curr_overlay = draw_polygon_overlay(full_curr, curr_polygon,   fill_rgba=(0,255,0,40), outline_rgb=(0,255,0))

    # --- ROI crops ---
    ref_roi_bbox_unmasked, ref_bbox = crop_polygon_bbox_unmasked(full_ref,  ref_polygon_px)
    curr_roi_bbox_unmasked, curr_bbox = crop_polygon_bbox_unmasked(full_curr, curr_polygon)

    ref_roi_masked, _  = mask_and_crop_polygon(full_ref,  ref_polygon_px)
    curr_roi_masked, _ = mask_and_crop_polygon(full_curr, curr_polygon)

    # --- Save images ---
    # Raw full frames (used for camera tampering)
    full_ref.save(os.path.join(subfolder, "reference_full_RAW.jpg"))
    full_curr.save(os.path.join(subfolder, "current_full_RAW.jpg"))

    # Overlays (locator only)
    ref_overlay.save(os.path.join(subfolder, "reference_full_with_roi.jpg"))
    curr_overlay.save(os.path.join(subfolder, "current_full_with_roi.jpg"))

    # ROI bbox unmasked (context)
    ref_roi_bbox_unmasked.save(os.path.join(subfolder, "reference_roi_bbox_unmasked.jpg"))
    curr_roi_bbox_unmasked.save(os.path.join(subfolder, "current_roi_bbox_unmasked.jpg"))

    # ROI masked (primary ROI evidence)
    ref_roi_masked.save(os.path.join(subfolder, "reference_roi_crop_masked.jpg"))
    curr_roi_masked.save(os.path.join(subfolder, "current_roi_crop_masked.jpg"))

    # Comparisons
    create_comparison_image(ref_overlay, curr_overlay, "REF (Overlay)", "CURR (Overlay)",
                            os.path.join(subfolder, "comparison_full_with_roi.jpg"))
    create_comparison_image(ref_roi_bbox_unmasked, curr_roi_bbox_unmasked, "REF (ROI bbox)", "CURR (ROI bbox)",
                            os.path.join(subfolder, "comparison_roi_bbox_unmasked.jpg"))
    create_comparison_image(ref_roi_masked, curr_roi_masked, "REF (ROI masked)", "CURR (ROI masked)",
                            os.path.join(subfolder, "comparison_roi_crop_masked.jpg"))

    # --- VLM ---
    print(f"{tag} Running VLM analysis...")
    result_text = None
    api_elapsed = None
    cost = None
    prompt_tokens = completion_tokens = total_tokens = None

    for run_idx in range(1, NUM_VLM_RUNS + 1):
        print(f"{tag}   VLM run {run_idx}/{NUM_VLM_RUNS}...")
        result_text, api_elapsed, cost, headers, pt, ct, tt = run_inference_openrouter(
            ref_full_raw=full_ref,
            curr_full_raw=full_curr,
            ref_full_overlay=ref_overlay,
            curr_full_overlay=curr_overlay,
            ref_roi_bbox_unmasked=ref_roi_bbox_unmasked,
            curr_roi_bbox_unmasked=curr_roi_bbox_unmasked,
            ref_roi_masked=ref_roi_masked,
            curr_roi_masked=curr_roi_masked,
        )
        prompt_tokens, completion_tokens, total_tokens = pt, ct, tt

    script_t1 = time.perf_counter()
    total_script_time = script_t1 - script_t0

    score = extract_score(result_text)
    clean_flag = extract_clean_flag(result_text)
    risk = extract_risk(result_text)

    print(f"{tag} Score={score} CLEAN={clean_flag} RISK={risk} API={api_elapsed:.2f}s Total={total_script_time:.2f}s")

    # --- Save VLM report ---
    text_path = os.path.join(subfolder, "analysis_result.txt")
    with open(text_path, "w") as f:
        f.write(f"INDUSTRIAL FLOOR CLEANLINESS ANALYSIS — CAMERA {channel} — LIVE RUN\n")
        f.write(f"Interval    : {interval_num:02d}\n")
        f.write(f"Timestamp   : {interval_timestamp}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"RTSP URL    : {rtsp_url}\n")
        f.write(f"Ref polygon (px): {ref_polygon_px}\n")
        f.write(f"Curr polygon (px): {curr_polygon}\n")
        f.write(f"Norm polygon: {norm_polygon}\n")
        f.write(f"Ref ROI bbox: {ref_bbox}\n")
        f.write(f"Curr ROI bbox: {curr_bbox}\n\n")
        f.write("--- PERFORMANCE METRICS ---\n")
        f.write(f"  API latency      : {api_elapsed:.2f}s\n")
        f.write(f"  Total script time: {total_script_time:.2f}s\n")
        if prompt_tokens is not None:
            f.write(f"  Prompt tokens    : {prompt_tokens}\n")
            f.write(f"  Output tokens    : {completion_tokens}\n")
            f.write(f"  Total tokens     : {total_tokens}\n")
        if cost is not None:
            f.write(f"  Cost             : {cost}\n")
        f.write("\n--- RESULTS ---\n")
        f.write(f"  Cleanliness Score: {score}\n")
        f.write(f"  CLEAN flag       : {clean_flag}\n")
        f.write(f"  RISK             : {risk}\n")
        f.write("\n" + "=" * 70 + "\n\n")
        f.write(result_text)

    # --- Judge ---
    print(f"{tag} Running LLM judge...")
    parsed = None
    judge_elapsed = None
    judge_cost = None
    judge_raw = None

    try:
        judge_raw, parsed, judge_elapsed, judge_cost = run_judge_openrouter(
            audit_text=result_text,
            temperature=0.0,
            max_tokens=220,
        )

        save_binary_result_txt(subfolder, parsed, judge_raw, judge_elapsed, judge_cost)

        json_path = save_result_json(
            subfolder=subfolder,
            channel=channel,
            interval_num=interval_num,
            interval_timestamp=interval_timestamp,
            parsed=parsed,
            judge_elapsed=judge_elapsed,
            judge_cost=judge_cost,
            api_elapsed=api_elapsed,
            cost=cost,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            score=score,
            risk=risk,
        )

        floor_reason_out = _floor_reason_for_outputs(parsed["floor_clean"], parsed.get("floor_reason", ""))
        print(
            f"{tag} FLOOR_CLEAN={parsed['floor_clean']} (Reason: {floor_reason_out}) "
            f"CAMERA_TAMPERED={parsed['camera_tampered']} Judge={judge_elapsed:.2f}s"
        )
        print(f"{tag} result.json → {json_path}")

    except Exception as e:
        print(f"{tag} ⚠️  Judge failed: {e}")
        with open(os.path.join(subfolder, "binary_result_ERROR.txt"), "w") as f:
            f.write(f"Judge failed for camera {channel} interval {interval_num}:\n{e}\n")
            if judge_raw:
                f.write(f"\nRaw judge output:\n{judge_raw}\n")

    # --- Annotated current image ---
    create_annotated_image(
        full_curr, score, result_text,
        os.path.join(subfolder, "annotated_current_full.jpg"),
        polygon=curr_polygon
    )

    # --- Collect metrics ---
    metrics = {
        "interval": interval_num,
        "timestamp": interval_timestamp,
        "subfolder": subfolder,
        "channel": channel,
        "skipped": False,
        "score": score,
        "clean_flag": clean_flag,
        "risk": risk,
        "api_latency_s": round(api_elapsed, 3) if api_elapsed else None,
        "total_script_time_s": round(total_script_time, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost": cost,

        "floor_clean": parsed["floor_clean"] if parsed else None,
        "floor_reason": _floor_reason_for_outputs(parsed["floor_clean"], parsed.get("floor_reason", "")) if parsed else None,

        "camera_tampered": parsed["camera_tampered"] if parsed else None,
        "camera_reason": parsed["camera_reason"] if parsed else None,

        "judge_latency_s": round(judge_elapsed, 3) if judge_elapsed else None,
        "judge_cost": judge_cost,
    }

    with metrics_lock:
        all_run_metrics.setdefault(channel, []).append(metrics)

# ============================================================
# RUN ONE INTERVAL — ALL CAMERAS IN PARALLEL
# ============================================================
def run_interval_all_cameras(camera_configs, interval_num, run_start_time, all_run_metrics, metrics_lock):
    print(f"\n{'#'*70}")
    print(f"  INTERVAL {interval_num:02d}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Running {len(camera_configs)} cameras in parallel...")
    print(f"{'#'*70}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(camera_configs)) as executor:
        futures = {
            executor.submit(
                run_comparison_for_camera, cam_cfg, interval_num, run_start_time, all_run_metrics, metrics_lock
            ): cam_cfg["channel"]
            for cam_cfg in camera_configs
        }
        for future in concurrent.futures.as_completed(futures):
            ch = futures[future]
            try:
                future.result()
            except Exception as exc:
                print(f"  ⚠️  Camera {ch} raised an exception in interval {interval_num}: {exc}")

# ============================================================
# AGGREGATED REPORT (PATH REMOVED)
# ============================================================
def write_aggregated_report(all_run_metrics: dict, run_start_time, run_end_time):
    from collections import Counter

    total_elapsed = (run_end_time - run_start_time).total_seconds()

    def avg(lst): return round(sum(lst) / len(lst), 3) if lst else "N/A"
    def mn(lst):  return round(min(lst), 3) if lst else "N/A"
    def mx(lst):  return round(max(lst), 3) if lst else "N/A"

    txt_path = os.path.join(PARENT_OUTPUT_FOLDER, "aggregated_report.txt")
    with open(txt_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("  INDUSTRIAL FLOOR CLEANLINESS — MULTI-CAMERA LIVE RUN AGGREGATED REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Run started   : {run_start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Run ended     : {run_end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total elapsed : {total_elapsed/60:.1f} minutes\n")
        f.write(f"VLM Model     : {MODEL_NAME}\n")
        f.write(f"Judge Model   : {JUDGE_MODEL_NAME}\n")
        f.write(f"Interval      : every {INTERVAL_MINUTES} min\n")
        f.write(f"Planned runs  : {TOTAL_DURATION_MINUTES // INTERVAL_MINUTES} per camera\n\n")

        all_channels_json = {}

        for channel, metrics_list in sorted(all_run_metrics.items()):
            completed = [m for m in metrics_list if not m.get("skipped")]
            skipped   = [m for m in metrics_list if m.get("skipped")]

            api_times    = [m["api_latency_s"] for m in completed if m.get("api_latency_s")]
            script_times = [m["total_script_time_s"] for m in completed if m.get("total_script_time_s")]
            judge_times  = [m["judge_latency_s"] for m in completed if m.get("judge_latency_s")]

            fc_list  = [m["floor_clean"] for m in completed if m.get("floor_clean") is not None]
            ct_list  = [m["camera_tampered"] for m in completed if m.get("camera_tampered") is not None]
            risks    = [m["risk"] for m in completed if m.get("risk") and m["risk"] != "N/A"]

            f.write(f"\n{'─'*70}\n")
            f.write(f"  CAMERA {channel}\n")
            f.write(f"{'─'*70}\n")
            f.write(f"  Completed: {len(completed)}   Skipped: {len(skipped)}\n\n")

            f.write("  Performance:\n")
            f.write(f"    API latency    avg={avg(api_times)}s  min={mn(api_times)}s  max={mx(api_times)}s\n")
            f.write(f"    Script time    avg={avg(script_times)}s  min={mn(script_times)}s  max={mx(script_times)}s\n")
            f.write(f"    Judge latency  avg={avg(judge_times)}s  min={mn(judge_times)}s  max={mx(judge_times)}s\n\n")

            f.write("  Binary Judge Summary:\n")
            if fc_list:
                f.write(f"    FLOOR_CLEAN=1    : {sum(1 for v in fc_list if v==1)}/{len(fc_list)}\n")
                f.write(f"    FLOOR_CLEAN=0    : {sum(1 for v in fc_list if v==0)}/{len(fc_list)}\n")
            if ct_list:
                f.write(f"    CAMERA_TAMPERED=1: {sum(1 for v in ct_list if v==1)}/{len(ct_list)}\n")
                f.write(f"    CAMERA_TAMPERED=0: {sum(1 for v in ct_list if v==0)}/{len(ct_list)}\n")
            if risks:
                f.write(f"    Risk breakdown   : {dict(Counter(risks))}\n")
            f.write("\n")

            all_channels_json[channel] = {
                "completed_runs": len(completed),
                "skipped_runs": len(skipped),
                "aggregate_performance": {
                    "api_latency_s": {"avg": avg(api_times), "min": mn(api_times), "max": mx(api_times)},
                    "total_script_time_s": {"avg": avg(script_times), "min": mn(script_times), "max": mx(script_times)},
                    "judge_latency_s": {"avg": avg(judge_times), "min": mn(judge_times), "max": mx(judge_times)},
                },
                "binary_judge_summary": {
                    "floor_clean_1": sum(1 for v in fc_list if v == 1) if fc_list else "N/A",
                    "floor_clean_0": sum(1 for v in fc_list if v == 0) if fc_list else "N/A",
                    "camera_tampered_1": sum(1 for v in ct_list if v == 1) if ct_list else "N/A",
                    "camera_tampered_0": sum(1 for v in ct_list if v == 0) if ct_list else "N/A",
                    "risk_breakdown": dict(Counter(risks)) if risks else {},
                },
                "intervals": metrics_list,
            }

    print(f"\nAggregated TXT report saved: {txt_path}")

    json_path = os.path.join(PARENT_OUTPUT_FOLDER, "aggregated_report.json")
    json_data = {
        "run_start": run_start_time.isoformat(),
        "run_end": run_end_time.isoformat(),
        "total_elapsed_minutes": round(total_elapsed / 60, 2),
        "vlm_model": MODEL_NAME,
        "judge_model": JUDGE_MODEL_NAME,
        "interval_minutes": INTERVAL_MINUTES,
        "planned_runs_per_cam": TOTAL_DURATION_MINUTES // INTERVAL_MINUTES,
        "cameras": all_channels_json,
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=str)

    print(f"Aggregated JSON report saved: {json_path}")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("INDUSTRIAL FLOOR CLEANLINESS — MULTI-CAMERA LIVE RUN (UPDATED PROMPTS)")
    print(f"Cameras: {[c['channel'] for c in CAMERAS]}")
    print("=" * 70)

    # Load predefined polygons from JSON
    try:
        with open(POLYGON_JSON_PATH, "r") as f:
            PREDEFINED_POLYGONS = json.load(f)
    except FileNotFoundError:
        print(f"Error: '{POLYGON_JSON_PATH}' not found. Please check the path.")
        raise

    camera_configs = []
    for cam in CAMERAS:
        channel  = cam["channel"]
        ref_path = cam["reference_image_path"]
        rtsp_url = RTSP_BASE.format(channel=channel)

        print(f"\n{'─'*60}")
        print(f"  Camera {channel}")
        print(f"  Reference: {ref_path}")
        print(f"  RTSP     : {rtsp_url}")

        full_ref = Image.open(ref_path).convert("RGB")
        ref_w, ref_h = full_ref.size
        print(f"  Reference image size: {full_ref.size}")

        if channel not in PREDEFINED_POLYGONS:
            raise KeyError(f"No polygon found for camera {channel} in polygons.json")

        ref_polygon_px = [tuple(pt) for pt in PREDEFINED_POLYGONS[channel]]
        print(f"  Loaded Polygon ({len(ref_polygon_px)} points).")

        norm_polygon = normalize_polygon(ref_polygon_px, ref_w, ref_h)
        print("  Normalized polygon stored (scales to live frames).")

        camera_configs.append({
            "channel": channel,
            "rtsp_url": rtsp_url,
            "full_ref": full_ref,
            "norm_polygon": norm_polygon,
        })

    print(f"\n✅  All {len(camera_configs)} cameras configured with reference polygons.")

    all_run_metrics  = {}
    metrics_lock     = threading.Lock()
    interval_counter = [0]
    run_start_time   = datetime.now()
    total_intervals  = TOTAL_DURATION_MINUTES // INTERVAL_MINUTES

    print(f"\n🚀 Starting live run at {run_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   {total_intervals} intervals × {INTERVAL_MINUTES} min ({len(camera_configs)} cameras each, parallel)\n")

    def scheduled_job():
        interval_counter[0] += 1
        run_interval_all_cameras(
            camera_configs=camera_configs,
            interval_num=interval_counter[0],
            run_start_time=run_start_time,
            all_run_metrics=all_run_metrics,
            metrics_lock=metrics_lock,
        )

    scheduled_job()
    schedule.every(INTERVAL_MINUTES).minutes.do(scheduled_job)

    run_end_deadline = time.time() + TOTAL_DURATION_MINUTES * 60
    while time.time() < run_end_deadline:
        schedule.run_pending()

        with metrics_lock:
            all_done = all(
                len(all_run_metrics.get(cam["channel"], [])) >= total_intervals
                for cam in camera_configs
            )
        if all_done:
            break
        time.sleep(10)

    run_end_time = datetime.now()
    print(f"\n✅ Live run complete at {run_end_time.strftime('%Y-%m-%d %H:%M:%S')}")

    with metrics_lock:
        for cam in camera_configs:
            ch = cam["channel"]
            done_cnt = sum(1 for m in all_run_metrics.get(ch, []) if not m.get("skipped"))
            skip_cnt = sum(1 for m in all_run_metrics.get(ch, []) if m.get("skipped"))
            print(f"   Camera {ch}: {done_cnt} completed, {skip_cnt} skipped / {total_intervals} planned")

    write_aggregated_report(all_run_metrics, run_start_time, run_end_time)
    print(f"\n✅ All outputs saved to: {PARENT_OUTPUT_FOLDER}")