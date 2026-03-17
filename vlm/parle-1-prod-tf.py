import base64
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import re
import os
from datetime import datetime
import pytz
from google import genai
from google.genai import types
import time
import cv2
import json
import threading
import concurrent.futures
import io

# ============================================================
# CONFIG — CAMERAS
# ============================================================
POLYGON_JSON_PATH = "/Users/singhharshvardhan580/Developer/Codes/Floor_analysis/floor_analysis_camera_tamper/new_polygons.json"

CAMERAS = [
    {"channel": "601",  "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch601.jpg"},
    {"channel": "701",  "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch701.jpg"},
    {"channel": "1101", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch1101.jpg"},
    {"channel": "1601", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch1601.jpg"},
    {"channel": "1801", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch1801.jpg"},
    {"channel": "2501", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch2501.jpg"},
    {"channel": "2601", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch2601.jpg"},
    {"channel": "2801", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch2801.jpg"},
    {"channel": "2901", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch2901.jpg"},
    {"channel": "3001", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch3001.jpg"},
    {"channel": "3101", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch3101.jpg"},
    {"channel": "3201", "reference_image_path": "/Users/singhharshvardhan580/Downloads/reference_img_parle/parle_reference_ch3201.jpg"},
]

RTSP_BASE = "rtsp://admin:admin12345@103.210.28.202:554/Streaming/Channels/{channel}"

# NOTE: Prefer exporting GEMINI_API_KEY in shell env instead of hardcoding.
GEMINI_API_KEY   = ""
MODEL_NAME       = "gemini-2.5-flash"
JUDGE_MODEL_NAME = "gemini-2.5-flash"

# Initialise the modern unified Gemini client (google-genai)
client = genai.Client(api_key=GEMINI_API_KEY)

NUM_VLM_RUNS           = 1
TOTAL_DURATION_MINUTES = 60
INTERVAL_CLEAN_MINUTES = 5    # next call delay when result is CLEAN (1)
INTERVAL_UNCLEAN_MINUTES = 2  # next call delay when result is UNCLEAN (0)
MAX_FRAME_RETRIES      = 5
FRAME_RETRY_DELAY      = 3

IST = pytz.timezone("Asia/Kolkata")

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
PARENT_OUTPUT_FOLDER = (
    f"/Users/singhharshvardhan580/Developer/Codes/Floor_analysis/26thFeb-Testing /Test-1/60min-Prod_Direct_Call_Temp=0.1_1Panel-Gemini2.5Flash-OnlyLIVE_RUN_{RUN_TIMESTAMP}"
)
os.makedirs(PARENT_OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# JUDGE SYSTEM PROMPT
# ============================================================
JUDGE_SYSTEM_PROMPT = r"""
You are a strict but precise industrial safety classifier. You will receive a structured JUDGE PACKET containing:
- INPUT_IMAGE_INDEX
- FLOOR SUMMARY_FLAGS
- FLOOR EVIDENCE
- HUMAN_PRESENCE
- CAMERA_TAMPERING_FLAGS
- CAMERA_TAMPERING_EVIDENCE
- DERIVED_LABELS

Return ONLY these four lines (no extra text):
FLOOR_CLEAN: [0|1]
FLOOR_REASON:
CAMERA_TAMPERED: [0|1]
CAMERA_REASON:

------------------------------------------------------------
DOMAIN SEPARATION (critical)
------------------------------------------------------------
- Floor logic must not use camera flags/evidence.
- Camera logic must not use floor flags/evidence.
- Humans do NOT affect FLOOR.
- Humans affect CAMERA only if HUMAN_BLOCKING_CAMERA_VIEW=yes.

------------------------------------------------------------
FACTORY CONTEXT (VERY IMPORTANT)
------------------------------------------------------------
Industrial environments normally contain:
  - sacks, drums, bins, pallets, boxes, trays, trolleys, tools,
    machinery parts, WIP items, buckets.
These are operational items and are NOT trash, even if:
  - newly added vs reference
  - moved vs reference
  - scattered but clearly functional
These must NOT trigger FLOOR_CLEAN=0.

Only clearly visible waste counts as litter:
  - wrappers, torn plastic/paper, loose scraps,
  - broken packaging fragments,
  - messy uncontained garbage,
  - irregular small debris clearly not functional.

If unsure whether something is waste → treat as NOT litter.

------------------------------------------------------------
ENVIRONMENT-SPECIFIC CONTEXT
------------------------------------------------------------
Different monitored areas have different baseline conditions.
The VLM packet may identify the area type (e.g., bathroom,
production floor, warehouse, kitchen, corridor).

BATHROOM / WASHROOM AREAS:
  - Tiled floors are inherently reflective and shiny.
  - Minor water presence near sinks and drains is EXPECTED
    and operationally normal — this is NOT a hazard.
  - Wet floor = hazard ONLY if there is:
    (a) Large pooling with visible liquid boundaries/edges, OR
    (b) Water trails or splash patterns away from sinks/drains, OR
    (c) Clearly visible standing water covering a significant area.
  - Damp patches immediately adjacent to sinks, drains, or
    urinals are NORMAL BATHROOM USE, not hazards.

PRODUCTION / FACTORY FLOOR:
  - Any visible liquid pooling IS a hazard.
  - Standard industrial wear, forklift marks, embedded stains
    are permanent conditions unless visibly changed.

------------------------------------------------------------
PRIORITY RULE (explicit hazard overrides everything)
------------------------------------------------------------
If ANY visible portion of the floor clearly shows:
  - wet/liquid (visible pooling, reflections, damp spread),
  - loose powder or dust accumulation,
  - fresh contamination stain,
  - clearly scattered litter/waste,
then FLOOR_CLEAN MUST be 0.

NOTE: For wet/liquid, the evidence must describe ACTUAL LIQUID
(pooling, puddles, water trails) — not merely shinier/brighter
tile surface. See LIGHTING vs WETNESS rule below.

------------------------------------------------------------
PERMANENT / BASELINE CONDITION RULE
------------------------------------------------------------
If a stain or floor discoloration:
  - is visible in BOTH reference and current,
  - shows no visible spread or change,
  - appears embedded/old rather than fresh,
treat it as a permanent floor condition, NOT an active
contamination hazard. Permanent unchanged stains must NOT
trigger FLOOR_CLEAN=0.
Only NEW or visibly changed stains count as contamination.

------------------------------------------------------------
LIGHTING vs WETNESS DISCRIMINATION
------------------------------------------------------------
This is a critical distinction. The VLM must have confirmed
that wet/liquid evidence is ACTUAL LIQUID, not a lighting
artifact. Before accepting WET_OR_LIQUID_CONFIRMED=yes,
verify the VLM packet includes:

ACCEPT as wet (FLOOR_CLEAN=0):
  - Described liquid with irregular edges or boundaries
  - Visible puddle shape or pooling
  - Water trail or splash pattern
  - Visible flow marks or drip lines
  - Reflections showing liquid surface tension

REJECT as wet (lighting artifact, FLOOR_CLEAN=1):
  - "Brighter tile" or "shinier surface" vs reference
  - Uniform brightness change across the floor
  - Specular highlights that match overhead light positions
  - Brightness differences consistent with time-of-day
    lighting changes (e.g., lights on vs off)
  - No described liquid boundaries or pooling shape

If WET_OR_LIQUID_CONFIRMED=yes but the FLOOR EVIDENCE only
describes brightness/shininess changes without liquid
boundaries → override to FLOOR_CLEAN=1 and note
"lighting artifact, not confirmed liquid."

------------------------------------------------------------
DUST / POWDER STRICT RULE
------------------------------------------------------------
Only confirm POWDER_OR_DUST_CONFIRMED = yes if:
  - Loose, surface-level accumulation is visible,
  - Powder is clearly sitting on top of the floor,
  - Visible piles, sweep marks, footprints, or spreading
    dust exist.
Do NOT classify:
  - Normal concrete texture,
  - Embedded discoloration,
  - Mild industrial wear,
  - Slight surface dullness
as powder/dust. Powder must clearly appear loose and
accumulative.

------------------------------------------------------------
VISIBILITY / OCCLUSION GATING
------------------------------------------------------------
If FLOOR_VISIBILITY=low OR NON_HUMAN_OCCLUSION_OF_FLOOR=yes:
  - Do NOT assume hidden floor is dirty.
  - Only mark unclean if explicit hazard evidence exists.
  - If hazards are unknown due to occlusion and no visible
    hazard is confirmed, treat as CLEAN (FLOOR_CLEAN=1)
    and mention occlusion in reason.

------------------------------------------------------------
FLOOR_CLEAN decision
------------------------------------------------------------
Set FLOOR_CLEAN = 0 if ANY:
  - WET_OR_LIQUID_CONFIRMED = yes (AND evidence describes
    actual liquid, not lighting — see LIGHTING vs WETNESS rule)
  - POWDER_OR_DUST_CONFIRMED = yes
  - CONTAMINATION_STAIN_CONFIRMED = yes (NEW or changed only)
  - TRASH_OR_DEBRIS_PRESENT = multiple_or_scattered AND
    TRASH_LITTER_INDICATOR = yes

Explicitly DO NOT treat these as trash:
  - PRODUCTION_OR_TOOL_ITEMS_PRESENT = yes
  - TRASH_OR_DEBRIS_PRESENT = few_nonwaste_items
  - ORDERLY_STAGED_STORAGE_PRESENT = yes and
    TRASH_LITTER_INDICATOR = no

Otherwise: FLOOR_CLEAN = 1

------------------------------------------------------------
CAMERA_TAMPERED decision
------------------------------------------------------------
Camera tampering must be decided using ONLY the raw-frame
comparison (TL vs TR) described in the packet.

LIGHTING CLARIFICATION (critical):
  - A room becoming dark because lights are turned off is NOT
    camera tampering.
  - Lighting changes (lights on → off or off → on) must NOT
    trigger tampering.
  - Darkness alone is insufficient.

Set CAMERA_TAMPERED = 1 ONLY if there is evidence of:
  - DEFOCUS_OR_BLUR = yes
  - CAMERA_DISPLACED_OR_REPOSITIONED = yes
  - CAMERA_MOTION_OR_SHAKE = yes
  - LENS_COVERED_OR_OBSCURED = yes
  - FROZEN_FRAME_SUSPECTED = yes
  - HUMAN_BLOCKING_CAMERA_VIEW = yes
  - Severe blackout clearly caused by obstruction/sensor
    failure (NOT lights off)

Otherwise: CAMERA_TAMPERED = 0
""".strip()


# ============================================================
# VLM PROMPT TEMPLATE
# ============================================================
PROMPT_TEMPLATE = r"""
You will receive ONE composite PANEL image with 4 quadrants.

QUADRANTS (fixed):
  TOP-LEFT  (TL): REFERENCE_FULL_RAW      (camera only)
  TOP-RIGHT (TR): CURRENT_FULL_RAW        (camera only)
  BOTTOM-LEFT (BL): REFERENCE_FLOOR_FOCUS  (polygon-highlight; floor only)
  BOTTOM-RIGHT (BR): CURRENT_FLOOR_FOCUS   (polygon-highlight; floor only)

CRITICAL QUADRANT RULES:
- CAMERA_TAMPERING_FLAGS + CAMERA_TAMPERING_EVIDENCE must use ONLY TL vs TR.
  Do NOT use BL/BR for camera tampering.
- FLOOR SUMMARY_FLAGS + FLOOR EVIDENCE must use ONLY BL vs BR.
  You can use TL/TR to only understand scene but anything outside the
  polygon-highlight is not our concern and should not be used for floor
  cleanliness.
- In every CAMERA evidence bullet, you MUST mention "TL/TR".
- In every FLOOR evidence bullet, you MUST mention "BL/BR".

------------------------------------------------------------
SCENE IDENTIFICATION (do this FIRST)
------------------------------------------------------------
Before analyzing floor or camera, identify the scene:

STEP 0 — SCENE CONTEXT:
Look at TL and TR to determine:
  1. AREA_TYPE: [bathroom | production_floor | warehouse |
     kitchen | corridor | outdoor | unknown]
  2. FLOOR_MATERIAL: [ceramic_tile | concrete | epoxy |
     vinyl | metal_grating | unknown]
  3. LIGHTING_CHANGE: [none | minor | major]
     Compare overall brightness between TL and TR.
     If the scene is noticeably brighter or darker, note
     "major." If similar, note "none" or "minor."

This context is CRITICAL for interpreting floor evidence.

------------------------------------------------------------
LIGHTING vs WETNESS DISCRIMINATION
------------------------------------------------------------
THIS IS THE MOST IMPORTANT RULE FOR TILED/SHINY FLOORS.

When comparing BL (reference) to BR (current), you MUST
distinguish between:

ACTUAL WET FLOOR (set WET_OR_LIQUID_CONFIRMED = yes):
  - Visible liquid with irregular, organic edges
  - Clear puddle shapes or water pooling
  - Water trails, drip lines, or splash patterns
  - Liquid that follows floor contours (collects in
    grout lines, slopes toward drains)
  - Reflective surface showing distorted reflections
    (liquid surface tension effect)
  - Dark wet patches with clear wet-dry boundary lines

LIGHTING ARTIFACT (set WET_OR_LIQUID_CONFIRMED = no):
  - Floor appears uniformly brighter/shinier in BR vs BL
  - Bright patches align with overhead light fixture positions
  - Specular highlights are geometric and consistent with
    tile shape (rectangular bright spots on rectangular tiles)
  - The brightness change correlates with LIGHTING_CHANGE
    identified in Step 0
  - No visible wet-dry boundary or liquid edge
  - Tile grout lines are equally visible in bright and
    non-bright areas (liquid would pool in grout)

DECISION RULE: If you cannot identify a clear liquid
boundary or puddle edge, and the brightness change is
consistent with a lighting change between TL/TR, then
it is a LIGHTING ARTIFACT, not wetness.
Set WET_OR_LIQUID_CONFIRMED = no.

If you set WET_OR_LIQUID_CONFIRMED = yes, you MUST provide
in FLOOR EVIDENCE:
  - LIQUID_BOUNDARY_VISIBLE: [yes|no]
  - LIQUID_SHAPE: [puddle|trail|splash|spread|none]
  - COULD_BE_LIGHTING_ARTIFACT: [yes|no]
  - LIQUID_CONFIDENCE_REASONING: (one sentence)
If LIQUID_BOUNDARY_VISIBLE=no AND COULD_BE_LIGHTING_ARTIFACT=yes,
you MUST change WET_OR_LIQUID_CONFIRMED to "no".

------------------------------------------------------------
BATHROOM-SPECIFIC RULES
------------------------------------------------------------
If AREA_TYPE = bathroom:
  - Minor dampness near sinks, urinals, and drains is
    EXPECTED and NORMAL. Do not flag as WET unless there
    is significant pooling or flooding.
  - "Significant" means: liquid covering more than ~1 square
    meter, OR liquid far from any water fixture, OR visible
    flowing/spreading water.
  - Old water stains near drains that appear in both BL and
    BR are permanent conditions, not active hazards.
  - Tiled bathroom floors are especially prone to lighting
    false positives — apply extra scrutiny before confirming
    wetness.

------------------------------------------------------------
FACTORY CONTEXT (CRITICAL)
------------------------------------------------------------
DUST / POWDER STRICT RULE (floor):
Only set POWDER_OR_DUST_CONFIRMED = yes if:
  - Loose powder accumulation is clearly visible on the
    surface,
  - Visible piles, footprints, sweep marks, or spreading
    dust exist.
Do NOT classify:
  - Concrete texture,
  - Embedded discoloration,
  - Normal industrial wear,
  - Slight dull or matte surface
as powder/dust. Powder must clearly appear loose and
surface-level.

Industrial environments have operational movement:
  - sacks, drums, pallets, bins, trolleys, tools, WIP items.
These are NOT trash even if NEW vs reference. Only classify
TRASH/LITTER when clearly visible waste:
  - wrappers, scraps, torn plastic/paper, loose fragments,
    messy scattered debris, improper disposal
If unsure whether item is waste → set TRASH_LITTER_INDICATOR=no
or unknown.

------------------------------------------------------------
OCCLUSION / VISIBILITY RULE (floor)
------------------------------------------------------------
If floor is partially blocked by sacks/trolleys/etc:
  - Do NOT infer hidden floor condition.
  - Only mark hazards as "yes" if clearly visible.
  - If no hazard visible and floor is occluded, set hazard
    flags to unknown (NOT no).
IMPORTANT: If any visible area clearly shows wet/powder/
stain/litter, you MUST set the corresponding flag to "yes"
(even if most of floor is occluded).

------------------------------------------------------------
LIGHTING RULE (camera)
------------------------------------------------------------
- Dark room / lights off ≠ camera tampering.
- Normal lighting change must not be treated as tampering.
- Only mark blackout as tampering if caused by obstruction
  or sensor failure (not lights off).

------------------------------------------------------------
COMPARISON METHODOLOGY
------------------------------------------------------------
When comparing BL to BR, follow this sequence:
1. First, note what is IDENTICAL between BL and BR
   (same objects, same stains, same marks).
2. Then, note what is DIFFERENT.
3. For each difference, classify as:
   - LIGHTING_CHANGE (brightness/shadow shift)
   - NEW_OBJECT (something added)
   - REMOVED_OBJECT (something gone)
   - NEW_HAZARD (spill, litter, dust)
   - SURFACE_CHANGE (new stain, new mark)
4. Only items classified as NEW_HAZARD or SURFACE_CHANGE
   (that are clearly fresh) should affect cleanliness flags.

This prevents misclassifying lighting differences as hazards.

------------------------------------------------------------
OUTPUT FORMAT — You are generating a structured JUDGE PACKET.
Return ONLY the sections below, in order, with EXACT keys.
------------------------------------------------------------

SECTION 0: INPUT_IMAGE_INDEX
PANEL_QUADRANTS:
  TL: REFERENCE_FULL_RAW
  TR: CURRENT_FULL_RAW
  BL: REFERENCE_FLOOR_FOCUS (polygon-highlight)
  BR: CURRENT_FLOOR_FOCUS (polygon-highlight)

SECTION 0.5: SCENE_CONTEXT
AREA_TYPE: [bathroom|production_floor|warehouse|kitchen|corridor|outdoor|unknown]
FLOOR_MATERIAL: [ceramic_tile|concrete|epoxy|vinyl|metal_grating|unknown]
LIGHTING_CHANGE_TL_TO_TR: [none|minor|major]
LIGHTING_CHANGE_DESCRIPTION: (one sentence describing any brightness/shadow differences)

SECTION 1: FLOOR SUMMARY_FLAGS (BL/BR only)
FLOOR_VISIBILITY: [high|medium|low|unknown]
NON_HUMAN_OCCLUSION_OF_FLOOR: [yes|no|unknown]
WET_OR_LIQUID_CONFIRMED: [yes|no|unknown]
POWDER_OR_DUST_CONFIRMED: [yes|no|unknown]
CONTAMINATION_STAIN_CONFIRMED: [yes|no|unknown]
PRODUCTION_OR_TOOL_ITEMS_PRESENT: [yes|no|unknown]
TRASH_LITTER_INDICATOR: [yes|no|unknown]
ORDERLY_STAGED_STORAGE_PRESENT: [yes|no|unknown]
TRASH_OR_DEBRIS_PRESENT: [none|single_tiny|few_nonwaste_items|multiple_or_scattered|unknown]

WET_DETAIL (required if WET_OR_LIQUID_CONFIRMED != no):
  LIQUID_BOUNDARY_VISIBLE: [yes|no]
  LIQUID_SHAPE: [puddle|trail|splash|spread|none]
  COULD_BE_LIGHTING_ARTIFACT: [yes|no]
  DISTANCE_FROM_WATER_FIXTURE: [near|far|unknown]
  LIQUID_CONFIDENCE_REASONING: (one sentence)

SECTION 2: FLOOR EVIDENCE (BL/BR only)
Provide 3–7 bullets:
- ITEM:
- ITEM_TYPE: [waste_litter|production_material|tool_equipment|
  wet_liquid|lighting_artifact|permanent_condition|unknown]
- NET_CHANGE: [added|removed|none|unknown]
- PRESENT_IN_REFERENCE: [yes|no|unknown]
- WHERE_IN_ROI:
- STAGED_OR_ORDERLY: [yes|no|unknown]
- WHY_RELEVANT: [cleanliness|none]
- CONFIDENCE: [High|Med|Low]

Rules:
- Production_material or tool_equipment must NOT trigger
  TRASH_LITTER_INDICATOR.
- Only spills/powder/stains/litter count toward cleanliness.
- Items classified as lighting_artifact or permanent_condition
  do NOT count toward cleanliness flags.

SECTION 3: HUMAN_PRESENCE
HUMAN_VISIBLE_IN_ROI: [yes|no]
HUMAN_BLOCKING_FLOOR_REGION: [yes|no]
HUMAN_BLOCKING_CAMERA_VIEW: [yes|no]

SECTION 4: CAMERA_TAMPERING_FLAGS (TL/TR only)
DEFOCUS_OR_BLUR: [yes|no|unknown]
CAMERA_DISPLACED_OR_REPOSITIONED: [yes|no|unknown]
CAMERA_MOTION_OR_SHAKE: [yes|no|unknown]
LENS_COVERED_OR_OBSCURED: [yes|no|unknown]
SEVERE_UNDEREXPOSURE_OR_BLACKOUT: [yes|no|unknown]
  # yes only if abnormal obstruction/failure, not lights off
FROZEN_FRAME_SUSPECTED: [yes|no|unknown]

SECTION 5: CAMERA_TAMPERING_EVIDENCE (TL/TR only)
Provide 3–6 bullets describing:
- What changed vs reference (TL/TR)
- Why it indicates tampering or stability
- CONFIDENCE: [High|Med|Low]

SECTION 6: DERIVED_LABELS
FLOOR_CLEANLINESS:
  - unclean if WET=yes (with confirmed liquid boundary,
    not lighting artifact) OR POWDER=yes OR STAIN=yes
  - unclean if TRASH_OR_DEBRIS_PRESENT=multiple_or_scattered
    AND TRASH_LITTER_INDICATOR=yes
  - clean if no hazard flags are yes
  - clean if WET was initially flagged but determined to be
    lighting artifact after applying discrimination rules
  - unknown if visibility low AND hazards unknown
CAMERA_TAMPERED:
  - yes if blur, displacement, obstruction, freeze, blocking
  - no if only lighting changed
  - unknown otherwise
""".strip()


# ============================================================
# POLYGON NORMALIZATION HELPERS
# ============================================================
def normalize_polygon(polygon, img_width, img_height):
    return [(x / img_width, y / img_height) for (x, y) in polygon]

def denormalize_polygon(norm_polygon, img_width, img_height):
    return [(int(round(nx * img_width)), int(round(ny * img_height))) for (nx, ny) in norm_polygon]

# ============================================================
# IMAGE HELPERS
# ============================================================
def pil_to_bytes(pil_image, quality=95):
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()

def pil_to_part(pil_image, quality=95):
    return types.Part.from_bytes(
        data=pil_to_bytes(pil_image, quality=quality),
        mime_type="image/jpeg",
    )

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
    img = pil_img.convert("RGB")
    w, h = img.size
    (minx, miny, maxx, maxy) = polygon_bbox(polygon, w, h)
    return img.crop((minx, miny, maxx, maxy)), (minx, miny, maxx, maxy)

def mask_and_crop_polygon(pil_img, polygon):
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
# FLOOR PANEL HELPERS
# ============================================================
def draw_polygon_highlight_on_crop(crop_img, polygon_fullres, bbox, fill_rgba=(0, 255, 0, 60), outline_rgb=(0, 255, 0)):
    minx, miny, maxx, maxy = bbox
    shifted = [(x - minx, y - miny) for (x, y) in polygon_fullres]
    base = crop_img.convert("RGBA").copy()
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay, "RGBA")
    d.polygon(shifted, fill=fill_rgba, outline=outline_rgb + (255,))
    out = Image.alpha_composite(base, overlay).convert("RGB")
    return out

def make_floor_focus_from_bbox(roi_bbox_unmasked, polygon_fullres, bbox):
    base = roi_bbox_unmasked.convert("RGB")
    focus = draw_polygon_highlight_on_crop(base, polygon_fullres, bbox)
    return focus

# ============================================================
# COMPOSITE PANEL
# ============================================================
def create_quadrant_panel(
    tl_img, tr_img, bl_img, br_img,
    labels=("TL REF RAW", "TR CURR RAW", "BL REF FLOOR", "BR CURR FLOOR"),
    max_quad_width=960,
    gap=18,
    outer_pad=22,
    label_band_h=34
):
    def resize_to_max_w(img, mw):
        img = img.convert("RGB")
        if img.width <= mw:
            return img
        scale = mw / float(img.width)
        return img.resize((int(img.width * scale), int(img.height * scale)))

    TL = resize_to_max_w(tl_img, max_quad_width)
    TR = resize_to_max_w(tr_img, max_quad_width)
    BL = resize_to_max_w(bl_img, max_quad_width)
    BR = resize_to_max_w(br_img, max_quad_width)

    top_h = max(TL.height, TR.height)
    bot_h = max(BL.height, BR.height)
    col_w = max(TL.width, TR.width, BL.width, BR.width)

    def pad_to(img, w, h):
        canvas = Image.new("RGB", (w, h), "white")
        x = (w - img.width) // 2
        y = (h - img.height) // 2
        canvas.paste(img, (x, y))
        return canvas

    TLp = pad_to(TL, col_w, top_h)
    TRp = pad_to(TR, col_w, top_h)
    BLp = pad_to(BL, col_w, bot_h)
    BRp = pad_to(BR, col_w, bot_h)

    panel_w = outer_pad * 2 + col_w * 2 + gap
    panel_h = outer_pad * 2 + (label_band_h + top_h) + gap + (label_band_h + bot_h)

    panel = Image.new("RGB", (panel_w, panel_h), "white")
    d = ImageDraw.Draw(panel)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except:
        font = ImageFont.load_default()

    xL = outer_pad
    xR = outer_pad + col_w + gap
    yTopBand = outer_pad
    yTopImg  = yTopBand + label_band_h
    yBotBand = yTopImg + top_h + gap
    yBotImg  = yBotBand + label_band_h

    d.text((xL + 6, yTopBand + 7), labels[0], fill="black", font=font)
    d.text((xR + 6, yTopBand + 7), labels[1], fill="black", font=font)
    d.text((xL + 6, yBotBand + 7), labels[2], fill="black", font=font)
    d.text((xR + 6, yBotBand + 7), labels[3], fill="black", font=font)

    panel.paste(TLp, (xL, yTopImg))
    panel.paste(TRp, (xR, yTopImg))
    panel.paste(BLp, (xL, yBotImg))
    panel.paste(BRp, (xR, yBotImg))

    return panel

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
            rtsp_tcp_url = rtsp_url + "?tcp" if "?" not in rtsp_url else rtsp_url
            cap = cv2.VideoCapture(rtsp_tcp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC,  10_000)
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
# VLM INFERENCE
# ============================================================
def run_inference_gemini(panel_image):
    contents = [
        pil_to_part(panel_image),
        PROMPT_TEMPLATE,
    ]

    config = types.GenerateContentConfig(
        temperature=0.1,
        max_output_tokens=900,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    t0       = time.perf_counter()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=config,
    )
    t1 = time.perf_counter()

    output_text = response.text
    elapsed_s   = t1 - t0

    usage             = response.usage_metadata
    prompt_tokens     = getattr(usage, "prompt_token_count",     None)
    completion_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens      = getattr(usage, "total_token_count",      None)

    cost = None

    return output_text, elapsed_s, cost, {}, prompt_tokens, completion_tokens, total_tokens

# ============================================================
# JUDGE INFERENCE
# ============================================================
def parse_judge_output(text: str) -> dict:
    def _int(pattern, t):
        m = re.search(pattern, t, re.IGNORECASE)
        return int(m.group(1)) if m else None

    def _str(pattern, t):
        m = re.search(pattern, t, re.IGNORECASE)
        return m.group(1).strip() if m else "N/A"

    floor_clean_int     = _int(r"FLOOR_CLEAN:\s*([01])\b", text)
    floor_reason        = _str(r"FLOOR_REASON:\s*(.+)", text)
    camera_tampered_int = _int(r"CAMERA_TAMPERED:\s*([01])\b", text)
    camera_reason       = _str(r"CAMERA_REASON:\s*(.+)", text)

    if floor_clean_int is None or camera_tampered_int is None:
        raise ValueError(f"Judge output malformed — missing required fields:\n{text}")

    return {
        "floor_clean":     bool(floor_clean_int),      # True = clean, False = unclean
        "floor_reason":    floor_reason,
        "camera_tampered": bool(camera_tampered_int),  # True = tampered, False = not tampered
        "camera_reason":   camera_reason,
    }

def run_judge_gemini(audit_text: str, temperature: float = 0.0, max_tokens: int = 220):
    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
        system_instruction=JUDGE_SYSTEM_PROMPT,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    t0       = time.perf_counter()
    response = client.models.generate_content(
        model=JUDGE_MODEL_NAME,
        contents=audit_text,
        config=config,
    )
    t1 = time.perf_counter()

    out_text = response.text
    cost     = None

    parsed = parse_judge_output(out_text)
    return out_text, parsed, (t1 - t0), cost

# ============================================================
# LIVE LOG HELPERS
# ============================================================
def get_live_log_path(channel: str) -> str:
    cam_parent = os.path.join(PARENT_OUTPUT_FOLDER, f"camera_{channel}")
    os.makedirs(cam_parent, exist_ok=True)
    return os.path.join(cam_parent, "live_log.json")

def load_live_log(channel: str) -> dict:
    path = get_live_log_path(channel)
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"results_array": [], "results_dict": {}}

def save_live_log(channel: str, log: dict):
    path = get_live_log_path(channel)
    tmp  = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(log, f, indent=2, default=str)
    os.replace(tmp, path)  # atomic write

def update_live_log(channel: str, floor_clean: int, reason: str, frame_size: tuple):
    """
    Append a new entry to the live log for a camera.
    floor_clean: 1 = clean, 0 = unclean
    reason: one-liner reason string
    frame_size: (width, height) tuple of the current frame
    Returns the updated log dict.
    """
    log = load_live_log(channel)

    # Append to array
    log["results_array"].append(floor_clean)

    # Build dict key = 1-based index matching array position
    entry_index = str(len(log["results_array"]))  # "1", "2", ...

    # Compute health score: clean_count / total * 100
    total_calls  = len(log["results_array"])
    clean_count  = sum(1 for v in log["results_array"] if v is True)
    cleanliness_score = round((clean_count / total_calls) * 100, 2)

    # IST timestamp
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    log["results_dict"][entry_index] = {
        "timestamp":    now_ist,
        "frame_size":   f"{frame_size[0]}x{frame_size[1]}",
        "output":       floor_clean,                              # True / False
        "reason":       "All Clean" if floor_clean is True else reason,
        "cleanliness_score": cleanliness_score,
    }

    save_live_log(channel, log)
    return log

# ============================================================
# SAVE OUTPUTS
# ============================================================
def _floor_reason_for_outputs(floor_clean: int, judge_floor_reason: str) -> str:
    return "All Clean" if floor_clean is True else (judge_floor_reason or "N/A")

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
        f"FLOOR_CLEAN:     {parsed['floor_clean']}",   # True / False
        f"FLOOR_REASON:    {floor_reason_out}",
        "",
        f"CAMERA_TAMPERED: {parsed['camera_tampered']}",  # True / False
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
    subfolder, channel, interval_num, interval_timestamp,
    parsed, judge_elapsed, judge_cost,
    api_elapsed, cost,
    prompt_tokens, completion_tokens, total_tokens,
    score, risk
):
    floor_reason_out = _floor_reason_for_outputs(parsed["floor_clean"], parsed.get("floor_reason", ""))
    result = {
        "camera_channel": channel,
        "interval": interval_num,
        "timestamp": interval_timestamp,
        "floor_clean": parsed["floor_clean"],
        "floor_reason": floor_reason_out,
        "camera_tampered": parsed["camera_tampered"],
        "camera_reason": parsed["camera_reason"],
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
# Returns parsed judge dict (or None on failure/skip)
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

    # Stagger RTSP connections slightly
    cam_index = next((i for i, c in enumerate(CAMERAS) if c["channel"] == channel), 0)
    stagger_s = cam_index * 0.5
    if stagger_s > 0:
        time.sleep(stagger_s)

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
        return None  # signals caller: no valid result

    # Scale polygon to current resolution
    curr_w, curr_h = full_curr.size
    curr_polygon   = denormalize_polygon(norm_polygon, curr_w, curr_h)

    ref_w, ref_h   = full_ref.size
    ref_polygon_px = denormalize_polygon(norm_polygon, ref_w, ref_h)

    # Build overlays
    ref_overlay  = draw_polygon_overlay(full_ref,  ref_polygon_px, fill_rgba=(0,255,0,40), outline_rgb=(0,255,0))
    curr_overlay = draw_polygon_overlay(full_curr, curr_polygon,   fill_rgba=(0,255,0,40), outline_rgb=(0,255,0))

    # ROI bbox crops
    ref_roi_bbox_unmasked,  ref_bbox  = crop_polygon_bbox_unmasked(full_ref,  ref_polygon_px)
    curr_roi_bbox_unmasked, curr_bbox = crop_polygon_bbox_unmasked(full_curr, curr_polygon)

    # ROI masked (debug only)
    ref_roi_masked,  _ = mask_and_crop_polygon(full_ref,  ref_polygon_px)
    curr_roi_masked, _ = mask_and_crop_polygon(full_curr, curr_polygon)

    # Floor focus images
    ref_floor_focus  = make_floor_focus_from_bbox(ref_roi_bbox_unmasked,  ref_polygon_px,  ref_bbox)
    curr_floor_focus = make_floor_focus_from_bbox(curr_roi_bbox_unmasked, curr_polygon, curr_bbox)

    # Composite panel
    panel = create_quadrant_panel(
        tl_img=full_ref,
        tr_img=full_curr,
        bl_img=ref_roi_bbox_unmasked,
        br_img=curr_roi_bbox_unmasked,
        labels=("TL REF RAW", "TR CURR RAW", "BL REF FLOOR", "BR CURR FLOOR"),
        max_quad_width=960,
        gap=18,
        outer_pad=22,
        label_band_h=34,
    )

    # Save images
    full_ref.save(os.path.join(subfolder, "reference_full_RAW.jpg"))
    full_curr.save(os.path.join(subfolder, "current_full_RAW.jpg"))
    ref_overlay.save(os.path.join(subfolder, "reference_full_with_roi.jpg"))
    curr_overlay.save(os.path.join(subfolder, "current_full_with_roi.jpg"))
    ref_roi_bbox_unmasked.save(os.path.join(subfolder, "reference_roi_bbox_unmasked.jpg"))
    curr_roi_bbox_unmasked.save(os.path.join(subfolder, "current_roi_bbox_unmasked.jpg"))
    ref_roi_masked.save(os.path.join(subfolder, "reference_roi_crop_masked.jpg"))
    curr_roi_masked.save(os.path.join(subfolder, "current_roi_crop_masked.jpg"))
    ref_floor_focus.save(os.path.join(subfolder, "reference_floor_focus.jpg"))
    curr_floor_focus.save(os.path.join(subfolder, "current_floor_focus.jpg"))
    panel.save(os.path.join(subfolder, "panel_single_image_for_vlm.jpg"))

    create_comparison_image(ref_overlay, curr_overlay, "REF (Overlay)", "CURR (Overlay)",
                            os.path.join(subfolder, "comparison_full_with_roi.jpg"))
    create_comparison_image(ref_roi_bbox_unmasked, curr_roi_bbox_unmasked, "REF (ROI bbox)", "CURR (ROI bbox)",
                            os.path.join(subfolder, "comparison_roi_bbox_unmasked.jpg"))
    create_comparison_image(ref_roi_masked, curr_roi_masked, "REF (ROI masked)", "CURR (ROI masked)",
                            os.path.join(subfolder, "comparison_roi_crop_masked.jpg"))
    create_comparison_image(ref_floor_focus, curr_floor_focus, "REF (Floor Focus)", "CURR (Floor Focus)",
                            os.path.join(subfolder, "comparison_floor_focus.jpg"))

    # VLM
    print(f"{tag} Running VLM analysis...")
    result_text = None
    api_elapsed = None
    cost = None
    prompt_tokens = completion_tokens = total_tokens = None

    for run_idx in range(1, NUM_VLM_RUNS + 1):
        print(f"{tag}   VLM run {run_idx}/{NUM_VLM_RUNS}...")
        result_text, api_elapsed, cost, headers, pt, ct, tt = run_inference_gemini(panel_image=panel)
        prompt_tokens, completion_tokens, total_tokens = pt, ct, tt

    script_t1 = time.perf_counter()
    total_script_time = script_t1 - script_t0

    score      = extract_score(result_text)
    clean_flag = extract_clean_flag(result_text)
    risk       = extract_risk(result_text)

    print(f"{tag} Score={score} CLEAN={clean_flag} RISK={risk} API={api_elapsed:.2f}s Total={total_script_time:.2f}s")

    # Save VLM report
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
        f.write("\n--- RESULTS ---\n")
        f.write(f"  Cleanliness Score: {score}\n")
        f.write(f"  CLEAN flag       : {clean_flag}\n")
        f.write(f"  RISK             : {risk}\n")
        f.write("\n" + "=" * 70 + "\n\n")
        f.write(result_text)

    # Judge
    print(f"{tag} Running LLM judge...")
    parsed        = None
    judge_elapsed = None
    judge_cost    = None
    judge_raw     = None

    try:
        judge_raw, parsed, judge_elapsed, judge_cost = run_judge_gemini(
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

        # ── UPDATE LIVE LOG ──────────────────────────────────────────────────
        updated_log = update_live_log(
            channel=channel,
            floor_clean=parsed["floor_clean"],
            reason=parsed.get("floor_reason", "N/A"),
            frame_size=(curr_w, curr_h),
        )
        entry_index  = str(len(updated_log["results_array"]))
        cleanliness_score = updated_log["results_dict"][entry_index]["cleanliness_score"]
        print(
            f"{tag} Live log updated → entry #{entry_index} | "
            f"output={parsed['floor_clean']} | cleanliness_score={cleanliness_score}%"
        )
        print(f"{tag} Live log path: {get_live_log_path(channel)}")

    except Exception as e:
        print(f"{tag} ⚠️  Judge failed: {e}")
        with open(os.path.join(subfolder, "binary_result_ERROR.txt"), "w") as f:
            f.write(f"Judge failed for camera {channel} interval {interval_num}:\n{e}\n")
            if judge_raw:
                f.write(f"\nRaw judge output:\n{judge_raw}\n")

    # Annotated current image
    create_annotated_image(
        full_curr, score, result_text,
        os.path.join(subfolder, "annotated_current_full.jpg"),
        polygon=curr_polygon
    )

    # Collect metrics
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
        "floor_clean": parsed["floor_clean"] if parsed else None,           # True / False
        "floor_reason": _floor_reason_for_outputs(parsed["floor_clean"], parsed.get("floor_reason", "")) if parsed else None,
        "camera_tampered": parsed["camera_tampered"] if parsed else None,  # True / False
        "camera_reason": parsed["camera_reason"] if parsed else None,
        "judge_latency_s": round(judge_elapsed, 3) if judge_elapsed else None,
        "judge_cost": judge_cost,
    }

    with metrics_lock:
        all_run_metrics.setdefault(channel, []).append(metrics)

    return parsed  # return for adaptive interval logic

# ============================================================
# PER-CAMERA ADAPTIVE LOOP
# Each camera runs in its own thread.
# After a CLEAN (1) result  → sleep INTERVAL_CLEAN_MINUTES
# After an UNCLEAN (0) result → sleep INTERVAL_UNCLEAN_MINUTES
# Skipped frames (None) → use INTERVAL_CLEAN_MINUTES (safe default)
# ============================================================
def camera_loop(cam_cfg, run_end_time_ts, all_run_metrics, metrics_lock):
    channel       = cam_cfg["channel"]
    interval_num  = 0
    last_result   = None   # None = no result yet

    tag_base = f"[CAM {channel}]"

    while time.time() < run_end_time_ts:
        interval_num += 1

        # Determine sleep BEFORE this call based on previous result
        if interval_num == 1:
            sleep_before = 0  # first call: run immediately
        elif last_result is False:
            sleep_before = INTERVAL_UNCLEAN_MINUTES * 60
            print(
                f"\n{tag_base} Previous result was UNCLEAN (False). "
                f"Next check in {INTERVAL_UNCLEAN_MINUTES} min."
            )
            time.sleep(sleep_before)
        else:
            # clean (True) or skipped (None) → standard interval
            sleep_before = INTERVAL_CLEAN_MINUTES * 60
            status_str = "CLEAN (True)" if last_result is True else "skipped/unknown"
            print(
                f"\n{tag_base} Previous result was {status_str}. "
                f"Next check in {INTERVAL_CLEAN_MINUTES} min."
            )
            time.sleep(sleep_before)

        # Check again after sleep — run might have ended
        if time.time() >= run_end_time_ts:
            print(f"{tag_base} Run duration elapsed. Stopping camera loop.")
            break

        run_start_time = datetime.now()  # passed for compat; not used by function for timing
        parsed = run_comparison_for_camera(
            cam_cfg=cam_cfg,
            interval_num=interval_num,
            run_start_time=run_start_time,
            all_run_metrics=all_run_metrics,
            metrics_lock=metrics_lock,
        )

        if parsed is not None:
            last_result = parsed["floor_clean"]
            status_str  = "CLEAN" if last_result is True else "UNCLEAN"
            next_mins   = INTERVAL_CLEAN_MINUTES if last_result is True else INTERVAL_UNCLEAN_MINUTES
            print(
                f"{tag_base} Interval {interval_num:02d} result: {status_str} ({last_result}). "
                f"Scheduling next check in {next_mins} min."
            )
        else:
            last_result = None
            print(
                f"{tag_base} Interval {interval_num:02d} was skipped (no frame). "
                f"Defaulting to standard {INTERVAL_CLEAN_MINUTES} min interval."
            )

    print(f"{tag_base} Camera loop finished after {interval_num} interval(s).")

# ============================================================
# AGGREGATED REPORT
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
        f.write(f"Clean interval  : every {INTERVAL_CLEAN_MINUTES} min\n")
        f.write(f"Unclean interval: every {INTERVAL_UNCLEAN_MINUTES} min\n\n")

        all_channels_json = {}

        for channel, metrics_list in sorted(all_run_metrics.items()):
            completed = [m for m in metrics_list if not m.get("skipped")]
            skipped   = [m for m in metrics_list if m.get("skipped")]

            api_times    = [m["api_latency_s"]       for m in completed if m.get("api_latency_s")]
            script_times = [m["total_script_time_s"]  for m in completed if m.get("total_script_time_s")]
            judge_times  = [m["judge_latency_s"]      for m in completed if m.get("judge_latency_s")]

            fc_list = [m["floor_clean"]     for m in completed if m.get("floor_clean")     is not None]
            ct_list = [m["camera_tampered"] for m in completed if m.get("camera_tampered") is not None]
            risks   = [m["risk"]            for m in completed if m.get("risk") and m["risk"] != "N/A"]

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
                f.write(f"    FLOOR_CLEAN=True : {sum(1 for v in fc_list if v is True)}/{len(fc_list)}\n")
                f.write(f"    FLOOR_CLEAN=False: {sum(1 for v in fc_list if v is False)}/{len(fc_list)}\n")
            if ct_list:
                f.write(f"    CAMERA_TAMPERED=True : {sum(1 for v in ct_list if v is True)}/{len(ct_list)}\n")
                f.write(f"    CAMERA_TAMPERED=False: {sum(1 for v in ct_list if v is False)}/{len(ct_list)}\n")
            if risks:
                f.write(f"    Risk breakdown   : {dict(Counter(risks))}\n")
            f.write("\n")

            all_channels_json[channel] = {
                "completed_runs": len(completed),
                "skipped_runs": len(skipped),
                "aggregate_performance": {
                    "api_latency_s":       {"avg": avg(api_times),    "min": mn(api_times),    "max": mx(api_times)},
                    "total_script_time_s": {"avg": avg(script_times), "min": mn(script_times), "max": mx(script_times)},
                    "judge_latency_s":     {"avg": avg(judge_times),  "min": mn(judge_times),  "max": mx(judge_times)},
                },
                "binary_judge_summary": {
                    "floor_clean_True":      sum(1 for v in fc_list if v is True)  if fc_list else "N/A",
                    "floor_clean_False":     sum(1 for v in fc_list if v is False) if fc_list else "N/A",
                    "camera_tampered_True":  sum(1 for v in ct_list if v is True)  if ct_list else "N/A",
                    "camera_tampered_False": sum(1 for v in ct_list if v is False) if ct_list else "N/A",
                    "risk_breakdown":    dict(Counter(risks)) if risks else {},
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
        "clean_interval_minutes": INTERVAL_CLEAN_MINUTES,
        "unclean_interval_minutes": INTERVAL_UNCLEAN_MINUTES,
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
    print("INDUSTRIAL FLOOR CLEANLINESS — MULTI-CAMERA LIVE RUN (ADAPTIVE INTERVALS)")
    print(f"Cameras       : {[c['channel'] for c in CAMERAS]}")
    print(f"Clean interval  : {INTERVAL_CLEAN_MINUTES} min")
    print(f"Unclean interval: {INTERVAL_UNCLEAN_MINUTES} min")
    print(f"Total duration  : {TOTAL_DURATION_MINUTES} min")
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

    all_run_metrics = {}
    metrics_lock    = threading.Lock()
    run_start_time  = datetime.now()

    # Deadline: wall-clock time when all threads should stop
    run_end_time_ts = time.time() + TOTAL_DURATION_MINUTES * 60

    print(f"\n🚀 Starting adaptive live run at {run_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Each camera runs independently with adaptive intervals.")
    print(f"   CLEAN → next call in {INTERVAL_CLEAN_MINUTES} min | UNCLEAN → next call in {INTERVAL_UNCLEAN_MINUTES} min\n")

    # Launch one thread per camera
    threads = []
    for cam_cfg in camera_configs:
        t = threading.Thread(
            target=camera_loop,
            args=(cam_cfg, run_end_time_ts, all_run_metrics, metrics_lock),
            name=f"cam-{cam_cfg['channel']}",
            daemon=True,
        )
        threads.append(t)
        t.start()
        print(f"  → Thread started for camera {cam_cfg['channel']}")

    # Wait for all threads to finish
    for t in threads:
        t.join()

    run_end_time = datetime.now()
    print(f"\n✅ Live run complete at {run_end_time.strftime('%Y-%m-%d %H:%M:%S')}")

    with metrics_lock:
        for cam in camera_configs:
            ch        = cam["channel"]
            done_cnt  = sum(1 for m in all_run_metrics.get(ch, []) if not m.get("skipped"))
            skip_cnt  = sum(1 for m in all_run_metrics.get(ch, []) if m.get("skipped"))
            total_cnt = done_cnt + skip_cnt
            print(f"   Camera {ch}: {done_cnt} completed, {skip_cnt} skipped / {total_cnt} total intervals")

    write_aggregated_report(all_run_metrics, run_start_time, run_end_time)
    print(f"\n✅ All outputs saved to: {PARENT_OUTPUT_FOLDER}")
