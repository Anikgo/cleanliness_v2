#!/usr/bin/env python3
"""
Cleanliness pipeline — test: 1 audit for cam_06 only.
Run from cleanliness_v2 root: GEMINI_API_KEY=<key> python scripts/cleanliness_test_cam6.py
Uses config/parle.json, vlm/, db_cleanliness; optional GCS.
"""
import os
import sys
import json
import io
from datetime import datetime, timezone, timedelta

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_VLM_DIR = os.path.join(_REPO_ROOT, "vlm")
if _VLM_DIR not in sys.path:
    sys.path.insert(0, _VLM_DIR)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    print("⚠️  Set GEMINI_API_KEY. Exiting.")
    sys.exit(1)

import tempfile
import importlib.util
from google import genai
from PIL import Image

_clean_path = os.path.join(_VLM_DIR, "parle-1-prod-tf.py")
with open(_clean_path, "r") as f:
    _clean_src = f.read()
_safe_output = tempfile.mkdtemp(prefix="cleanliness_test_")
_start = _clean_src.find("RUN_TIMESTAMP = datetime.now()")
_end = _clean_src.find("\nos.makedirs(PARENT_OUTPUT_FOLDER", _start)
_clean_src = _clean_src[:_start] + f'RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")\nPARENT_OUTPUT_FOLDER = {repr(_safe_output)}\n' + _clean_src[_end:]
_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
try:
    _tmp.write(_clean_src)
    _tmp.close()
    _spec = importlib.util.spec_from_file_location("parle_cleanliness", _tmp.name)
    _clean_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_clean_mod)
finally:
    os.unlink(_tmp.name)
_clean_mod.client = genai.Client(api_key=GEMINI_API_KEY)

run_inference_gemini = _clean_mod.run_inference_gemini
run_judge_gemini = _clean_mod.run_judge_gemini
create_quadrant_panel = _clean_mod.create_quadrant_panel
fetch_frame_from_rtsp = _clean_mod.fetch_frame_from_rtsp
normalize_polygon = _clean_mod.normalize_polygon
denormalize_polygon = _clean_mod.denormalize_polygon
crop_polygon_bbox_unmasked = _clean_mod.crop_polygon_bbox_unmasked
make_floor_focus_from_bbox = _clean_mod.make_floor_focus_from_bbox

from config_loader import get_tenant_config, get_camera_rtsp_url
from db_cleanliness import get_cleanliness_db
from gcs_storage import get_gcs_storage

IST = timezone(timedelta(hours=5, minutes=30))
TENANT_ID = "parle"
CAMERA_ID = "cam_06"
CHANNEL = "601"
POLYGON_JSON = os.path.join(_VLM_DIR, "parle_polygons.json")
REFERENCE_IMAGE_PATH = os.path.join(_VLM_DIR, "reference_images", "parle_reference_ch601.jpg")
OUTPUT_JSON_DIR = os.path.join(_REPO_ROOT, "cleanliness_output")
os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)


def load_polygon():
    with open(POLYGON_JSON, "r") as f:
        data = json.load(f)
    return [tuple(p) for p in data[CHANNEL]]


def build_panel(full_ref, full_curr, ref_polygon_px, curr_polygon_px):
    ref_roi, ref_bbox = crop_polygon_bbox_unmasked(full_ref, ref_polygon_px)
    curr_roi, curr_bbox = crop_polygon_bbox_unmasked(full_curr, curr_polygon_px)
    return create_quadrant_panel(
        full_ref, full_curr, ref_roi, curr_roi,
        labels=("TL REF RAW", "TR CURR RAW", "BL REF FLOOR", "BR CURR FLOOR"),
        max_quad_width=960, gap=18, outer_pad=22, label_band_h=34,
    )


def pil_to_jpeg_bytes(pil_image, quality=95):
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def main():
    print("=" * 60)
    print("Cleanliness test: 1 audit for cam_06 → Mongo + optional GCS")
    print("=" * 60)

    config = get_tenant_config(TENANT_ID)
    if not config:
        print(f"❌ Config not found. Add config/parle.json (see config/parle.example.json).")
        sys.exit(1)
    project_id = config.get("project_id")
    if not project_id:
        print("❌ project_id not in config")
        sys.exit(1)
    rtsp_url = get_camera_rtsp_url(TENANT_ID, CAMERA_ID)
    if not rtsp_url:
        print(f"❌ RTSP URL not found for {CAMERA_ID} in config")
        sys.exit(1)

    db = get_cleanliness_db()
    polygon_px = load_polygon()
    full_ref = Image.open(REFERENCE_IMAGE_PATH).convert("RGB") if os.path.isfile(REFERENCE_IMAGE_PATH) else None
    full_curr = fetch_frame_from_rtsp(rtsp_url, retries=3, delay=2, initial_wait=0, drain_seconds=3)
    if full_curr is None:
        print("❌ Failed to fetch frame")
        sys.exit(1)
    if full_ref is None:
        full_ref = full_curr.copy()

    ref_w, ref_h = full_ref.size
    curr_w, curr_h = full_curr.size
    curr_polygon_px = denormalize_polygon(normalize_polygon(polygon_px, ref_w, ref_h), curr_w, curr_h)
    panel = build_panel(full_ref, full_curr, polygon_px, curr_polygon_px)

    print("  Running VLM...")
    result_text, api_elapsed, _, _, _, _, _ = run_inference_gemini(panel)
    print("  Running Judge...")
    judge_raw, parsed, judge_elapsed, _ = run_judge_gemini(result_text, temperature=0.0, max_tokens=220)

    floor_clean = parsed["floor_clean"]
    reason = "All Clean" if floor_clean else (parsed.get("floor_reason") or "Unclean")
    audit_time = datetime.now(IST)
    results_array = list(db.get_cleanliness_audit_results_array(project_id=project_id, camera_id=CAMERA_ID))
    results_array.append(floor_clean)
    if len(results_array) > 100:
        results_array = results_array[-100:]
    cleanliness_score = round((sum(results_array) / len(results_array)) * 100, 2)

    image_bytes = pil_to_jpeg_bytes(full_curr)
    image_url = None
    gcs = get_gcs_storage()
    if gcs:
        image_url = gcs.upload_image(
            image_data=image_bytes,
            tenant_id=TENANT_ID,
            camera_id=CAMERA_ID,
            alert_id=f"cleanliness_{int(audit_time.timestamp())}",
            timestamp=audit_time,
        )
    if not image_url:
        print("  GCS not available; updating Mongo without current_view URL")

    audit = {"clean": floor_clean, "time": audit_time, "reason": reason, "cleanliness_score": cleanliness_score}
    ok = db.update_cleanliness_audit(
        project_id=project_id,
        camera_id=CAMERA_ID,
        audit=audit,
        current_view=image_url,
        audit_results_array=results_array,
    )
    if not ok:
        print("❌ Mongo update failed")
        sys.exit(1)
    print("  Mongo: cleanliness.cameras.cam_06 updated.")

    out_path = os.path.join(OUTPUT_JSON_DIR, f"cam06_audit_{audit_time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, "w") as f:
        json.dump({
            "camera_id": CAMERA_ID,
            "project_id": project_id,
            "timestamp": audit_time.isoformat(),
            "floor_clean": floor_clean,
            "floor_reason": reason,
            "cleanliness_score": cleanliness_score,
            "current_view": image_url,
        }, f, indent=2, default=str)
    print(f"  JSON: {out_path}")
    print("✅ Done.")


if __name__ == "__main__":
    main()
