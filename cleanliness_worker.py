#!/usr/bin/env python3
from __future__ import annotations

"""
Standalone cleanliness worker (cleanliness_v2 repo).
Uses vlm/ for Gemini inference, config_loader for tenant/cameras, db_cleanliness for Mongo.
Output: cleanliness_output/ (one JSON per camera per day). Optional GCS and alert API.
"""
import os
import sys
import json
import io
import time
import random
import logging
import uuid
from datetime import datetime, timezone, timedelta

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_VLM_DIR = os.path.join(_REPO_ROOT, "vlm")
if os.path.isdir(_VLM_DIR) and _VLM_DIR not in sys.path:
    sys.path.insert(0, _VLM_DIR)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    print("⚠️  Set GEMINI_API_KEY in the environment. Exiting.")
    sys.exit(1)

import tempfile
import importlib.util
from google import genai
from PIL import Image

# Load VLM module from vlm/parle-1-prod-tf.py
_clean_path = os.path.join(_VLM_DIR, "parle-1-prod-tf.py")
with open(_clean_path, "r") as f:
    _clean_src = f.read()
_safe_output = tempfile.mkdtemp(prefix="cleanliness_worker_")
_start = _clean_src.find("RUN_TIMESTAMP = datetime.now()")
_end = _clean_src.find("\nos.makedirs(PARENT_OUTPUT_FOLDER", _start)
_clean_src = _clean_src[:_start] + f'RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")\nPARENT_OUTPUT_FOLDER = {repr(_safe_output)}\n' + _clean_src[_end:]
_tmp_script = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
try:
    _tmp_script.write(_clean_src)
    _tmp_script.close()
    _spec = importlib.util.spec_from_file_location("parle_cleanliness", _tmp_script.name)
    _clean_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_clean_mod)
finally:
    os.unlink(_tmp_script.name)
_clean_mod.client = genai.Client(api_key=GEMINI_API_KEY)

run_inference_gemini = _clean_mod.run_inference_gemini
run_judge_gemini = _clean_mod.run_judge_gemini
create_quadrant_panel = _clean_mod.create_quadrant_panel
fetch_frame_from_rtsp = _clean_mod.fetch_frame_from_rtsp
normalize_polygon = _clean_mod.normalize_polygon
denormalize_polygon = _clean_mod.denormalize_polygon
crop_polygon_bbox_unmasked = _clean_mod.crop_polygon_bbox_unmasked

from config_loader import get_tenant_config, get_camera_rtsp_url
from db_cleanliness import get_cleanliness_db
from gcs_storage import get_gcs_storage

IST = timezone(timedelta(hours=5, minutes=30))
TENANT_ID = "parle"
POLYGON_JSON = os.path.join(_VLM_DIR, "parle_polygons.json")
REFERENCE_IMAGES_DIR = os.path.join(_VLM_DIR, "reference_images")
OUTPUT_JSON_DIR = os.path.join(_REPO_ROOT, "cleanliness_output")
os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)

DAY_START_HOUR_IST = 9
DAY_START_MINUTE_IST = 0

CLEANLINESS_CAMERAS = ["cam_06", "cam_07", "cam_11", "cam_16", "cam_18", "cam_25", "cam_26", "cam_28", "cam_29", "cam_30", "cam_31", "cam_32"]
CAM_TO_CHANNEL = {
    "cam_06": "601", "cam_07": "701", "cam_11": "1101", "cam_16": "1601", "cam_18": "1801",
    "cam_25": "2501", "cam_26": "2601", "cam_28": "2801", "cam_29": "2901", "cam_30": "3001", "cam_31": "3101", "cam_32": "3201",
}

INTERVAL_CLEAN_SEC = 5 * 60
INTERVAL_UNCLEAN_SEC = 2 * 60
POLL_SLEEP_SEC = 30
AUDIT_RESULTS_ARRAY_MAX_LEN = 100
RTSP_RETRIES = 5
RTSP_RETRY_DELAY_SEC = 3
AUDIT_RETRIES = 3
AUDIT_RETRY_BASE_SEC = 10
MAIN_LOOP_RESTART_BASE_SEC = 5
MAIN_LOOP_RESTART_MAX_SEC = 300
MAIN_LOOP_RESTART_JITTER_FRAC = 0.2
CLEANLINESS_ALERT_THRESHOLD = 3

logger = logging.getLogger(__name__)


def get_day_key_ist() -> str:
    now_ist = datetime.now(IST)
    if now_ist.hour > DAY_START_HOUR_IST or (now_ist.hour == DAY_START_HOUR_IST and now_ist.minute >= DAY_START_MINUTE_IST):
        day_date = now_ist.date()
    else:
        day_date = (now_ist - timedelta(days=1)).date()
    return day_date.strftime("%Y%m%d")


def get_camera_day_json_path(camera_id: str, day_key: str) -> str:
    return os.path.join(OUTPUT_JSON_DIR, f"{camera_id}_{day_key}.json")


def load_camera_day_json(camera_id: str, day_key: str) -> tuple[list, list, float]:
    path = get_camera_day_json_path(camera_id, day_key)
    if not os.path.isfile(path):
        return [], [], 0.0
    try:
        with open(path, "r") as f:
            data = json.load(f)
        audits = data.get("audits", [])
        if not isinstance(audits, list):
            audits = []
        arr = data.get("audit_results_array", [])
        if not isinstance(arr, list):
            arr = []
        score = float(data.get("cleanliness_score", 0) or 0)
        return audits, arr, score
    except (json.JSONDecodeError, IOError, TypeError) as e:
        logger.warning("[%s] Could not load day file %s: %s. Starting fresh.", camera_id, path, e)
        return [], [], 0.0


def save_camera_day_json(
    camera_id: str,
    day_key: str,
    day_start_ist: str,
    audits: list,
    audit_results_array: list,
    cleanliness_score: float,
) -> None:
    path = get_camera_day_json_path(camera_id, day_key)
    payload = {
        "camera_id": camera_id,
        "day_ist": day_key,
        "day_start_ist": day_start_ist,
        "audit_results_array": audit_results_array,
        "cleanliness_score": round(cleanliness_score, 2),
        "audits": audits,
    }
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        os.replace(tmp, path)
    except IOError as e:
        logger.warning("[%s] Could not write day file %s: %s", camera_id, path, e)
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def load_polygon_for_channel(channel: str):
    with open(POLYGON_JSON, "r") as f:
        data = json.load(f)
    if channel not in data:
        raise KeyError(f"Polygon not found for channel {channel} in {POLYGON_JSON}")
    return [tuple(p) for p in data[channel]]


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


def _send_alert_stub(tenant_id: str, camera_id: str, violations: list, image_bytes: bytes) -> bool:
    """Try master_NG TenantProcessor if on path; else log and return False."""
    try:
        from load_data.tenant_processor import TenantProcessor
        tp = TenantProcessor()
        return tp.send_alert_to_api(tenant_id, camera_id, violations, image_bytes)
    except ImportError:
        logger.debug("[%s] Alert API not available (no TenantProcessor)", camera_id)
        return False


def run_one_audit(
    camera_id: str,
    rtsp_url: str,
    project_id: str,
    channel: str,
    alert_sender,
    camera_state: dict,
):
    """Returns (success, floor_clean or None if failed)."""
    db = get_cleanliness_db()
    polygon_px = load_polygon_for_channel(channel)
    ref_path = os.path.join(REFERENCE_IMAGES_DIR, f"parle_reference_ch{channel}.jpg")

    if os.path.isfile(ref_path):
        full_ref = Image.open(ref_path).convert("RGB")
    else:
        full_ref = None

    full_curr = fetch_frame_from_rtsp(
        rtsp_url,
        retries=RTSP_RETRIES,
        delay=RTSP_RETRY_DELAY_SEC,
        initial_wait=0,
        drain_seconds=3,
    )
    if full_curr is None:
        logger.warning("[%s] Failed to fetch frame from RTSP", camera_id)
        return False, None
    if full_ref is None:
        full_ref = full_curr.copy()

    ref_w, ref_h = full_ref.size
    curr_w, curr_h = full_curr.size
    norm_polygon = normalize_polygon(polygon_px, ref_w, ref_h)
    ref_polygon_px = polygon_px
    curr_polygon_px = denormalize_polygon(norm_polygon, curr_w, curr_h)

    panel = build_panel(full_ref, full_curr, ref_polygon_px, curr_polygon_px)
    try:
        result_text, api_elapsed, _, _, _, _, _ = run_inference_gemini(panel)
    except Exception as e:
        logger.warning("[%s] VLM failed: %s", camera_id, e)
        return False, None

    try:
        judge_raw, parsed, judge_elapsed, _ = run_judge_gemini(result_text, temperature=0.0, max_tokens=220)
    except Exception as e:
        logger.warning("[%s] Judge failed: %s", camera_id, e)
        return False, None

    floor_clean = parsed["floor_clean"]
    reason = "All Clean" if floor_clean else (parsed.get("floor_reason") or "Unclean")
    audit_time = datetime.now(IST)

    day_key = get_day_key_ist()
    day_start_ist = f"{day_key[:4]}-{day_key[4:6]}-{day_key[6:8]}T09:00:00+05:30"
    audits_list, results_array, _ = load_camera_day_json(camera_id, day_key)
    if not results_array and audits_list:
        results_array = list(db.get_cleanliness_audit_results_array(project_id=project_id, camera_id=camera_id))
    elif not results_array:
        results_array = []
    results_array.append(floor_clean)
    if len(results_array) > AUDIT_RESULTS_ARRAY_MAX_LEN:
        results_array = results_array[-AUDIT_RESULTS_ARRAY_MAX_LEN:]
    clean_count = sum(1 for v in results_array if v)
    cleanliness_score = round((clean_count / len(results_array)) * 100, 2)

    image_bytes = pil_to_jpeg_bytes(full_curr)
    image_url = None
    gcs = get_gcs_storage()
    if gcs:
        image_url = gcs.upload_image(
            image_data=image_bytes,
            tenant_id=TENANT_ID,
            camera_id=camera_id,
            alert_id=f"cleanliness_{int(audit_time.timestamp())}",
            timestamp=audit_time,
        )
    else:
        logger.debug("[%s] GCS not available; storing audit without current_view URL", camera_id)

    audit = {
        "clean": floor_clean,
        "time": audit_time,
        "reason": reason,
        "cleanliness_score": cleanliness_score,
    }
    ok = db.update_cleanliness_audit(
        project_id=project_id,
        camera_id=camera_id,
        audit=audit,
        current_view=image_url,
        audit_results_array=results_array,
    )
    if not ok:
        logger.warning("[%s] Mongo update failed", camera_id)
        return False, None

    out = {
        "camera_id": camera_id,
        "tenant_id": TENANT_ID,
        "project_id": project_id,
        "timestamp": audit_time.isoformat(),
        "floor_clean": floor_clean,
        "floor_reason": reason,
        "cleanliness_score": cleanliness_score,
        "current_view": image_url,
    }
    audits_list.append(out)
    save_camera_day_json(
        camera_id=camera_id,
        day_key=day_key,
        day_start_ist=day_start_ist,
        audits=audits_list,
        audit_results_array=results_array,
        cleanliness_score=cleanliness_score,
    )

    consec = camera_state.get("consecutive_unclean", 0)
    if floor_clean:
        new_consec = 0
    else:
        new_consec = consec + 1
    camera_state["consecutive_unclean"] = new_consec
    if new_consec >= CLEANLINESS_ALERT_THRESHOLD and new_consec % CLEANLINESS_ALERT_THRESHOLD == 0:
        violations = [
            {"alert_id": str(uuid.uuid4()), "alert_type": "cleanliness_violation", "violation_type": "cleanliness"}
        ]
        send_alert = alert_sender if alert_sender is not None else _send_alert_stub
        ok_alert = send_alert(TENANT_ID, camera_id, violations, image_bytes)
        if ok_alert:
            logger.info("[%s] cleanliness alert sent (consecutive_unclean=%d)", camera_id, new_consec)
        else:
            logger.warning("[%s] failed to send cleanliness alert", camera_id)

    logger.info("[%s] audit done clean=%s reason=%s score=%s", camera_id, floor_clean, reason, cleanliness_score)
    return True, floor_clean


def _run_main_loop(project_id: str) -> None:
    state = {
        cam: {"next_ts": 0.0, "last_clean": None, "consecutive_unclean": 0}
        for cam in CLEANLINESS_CAMERAS
    }
    while True:
        now = time.time()
        due = [(cam, state[cam]["next_ts"]) for cam in CLEANLINESS_CAMERAS if state[cam]["next_ts"] <= now]
        if not due:
            next_ts = min(s["next_ts"] for s in state.values() if s["next_ts"] > now)
            sleep = max(1, min(POLL_SLEEP_SEC, next_ts - now))
            time.sleep(sleep)
            continue

        due.sort(key=lambda x: x[1])
        camera_id = due[0][0]
        rtsp_url = get_camera_rtsp_url(TENANT_ID, camera_id)
        if not rtsp_url:
            logger.warning("[%s] No RTSP URL, skipping", camera_id)
            state[camera_id]["next_ts"] = now + POLL_SLEEP_SEC
            continue

        channel = CAM_TO_CHANNEL.get(camera_id)
        if not channel:
            logger.warning("[%s] No channel mapping, skipping", camera_id)
            state[camera_id]["next_ts"] = now + POLL_SLEEP_SEC
            continue

        success, floor_clean = None, None
        for attempt in range(1, AUDIT_RETRIES + 1):
            try:
                success, floor_clean = run_one_audit(
                    camera_id=camera_id,
                    rtsp_url=rtsp_url,
                    project_id=project_id,
                    channel=channel,
                    alert_sender=None,
                    camera_state=state[camera_id],
                )
                break
            except Exception as e:
                logger.warning(
                    "[%s] Audit attempt %d/%d failed: %s",
                    camera_id, attempt, AUDIT_RETRIES, e,
                    exc_info=attempt == AUDIT_RETRIES,
                )
                if attempt < AUDIT_RETRIES:
                    delay = AUDIT_RETRY_BASE_SEC * (2 ** (attempt - 1)) * (1 + random.uniform(-0.2, 0.2))
                    time.sleep(delay)
                else:
                    success, floor_clean = False, None

        if success and floor_clean is not None:
            state[camera_id]["last_clean"] = floor_clean
            state[camera_id]["next_ts"] = now + (INTERVAL_CLEAN_SEC if floor_clean else INTERVAL_UNCLEAN_SEC)
        else:
            state[camera_id]["next_ts"] = now + POLL_SLEEP_SEC


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    config = get_tenant_config(TENANT_ID)
    if not config:
        logger.error("Tenant config not found for %s. Add config/parle.json (see config/parle.example.json).", TENANT_ID)
        sys.exit(1)
    project_id = config.get("project_id")
    if not project_id:
        logger.error("project_id not found in config")
        sys.exit(1)

    logger.info(
        "Cleanliness worker started for %s (project_id=%s). Cameras: %s [ENDLESS_RESTART]",
        TENANT_ID, project_id, CLEANLINESS_CAMERAS,
    )

    restart_count = 0
    while True:
        try:
            _run_main_loop(project_id)
        except KeyboardInterrupt:
            logger.info("Cleanliness worker stopped by user")
            raise
        except Exception as e:
            restart_count += 1
            base = min(MAIN_LOOP_RESTART_BASE_SEC * (2 ** min(restart_count - 1, 8)), MAIN_LOOP_RESTART_MAX_SEC)
            jitter = base * MAIN_LOOP_RESTART_JITTER_FRAC * (2 * random.random() - 1)
            delay = max(1, base + jitter)
            logger.error("Cleanliness worker loop failed (restart #%d): %s. Restarting in %.1fs.", restart_count, e, delay, exc_info=True)
            time.sleep(delay)


if __name__ == "__main__":
    main()
