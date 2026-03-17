# cleanliness_v2

Cleanliness pipeline: VLM (Gemini) audit, local/Mongo state, and optional alerts.

## Components

| Component        | Location              | Description                                      |
|-----------------|-----------------------|--------------------------------------------------|
| **VLM / prompts** | `vlm/`                | Gemini inference, judge, parsing (`parle-1-prod-tf.py`, `live-test-master.py`) |
| **Worker**      | `cleanliness_worker.py` | Per-camera audit loop, file output, Mongo update |
| **DB**          | `db_cleanliness.py`   | MongoDB: `get_cleanliness_audit_results_array`, `update_cleanliness_audit` |
| **Config**      | `config/`             | Tenant/project and camera RTSP URLs              |
| **Scripts**     | `scripts/`            | Test scripts (single-cam test, test alerts)      |

## Setup

1. **Environment**
   - `GEMINI_API_KEY` – required for VLM.
   - `MONGODB_URI` – optional; defaults in `db_cleanliness.py` if you use Mongo.

2. **Config**
   - Copy `config/parle.example.json` to `config/parle.json` and set `project_id` and `cameras` (camera_id → `rtsp_url`).

3. **Run worker** (from repo root)
   ```bash
   python cleanliness_worker.py
   ```
   Uses `config/parle.json` and `vlm/` for inference; writes per-camera JSON under `cleanliness_output/` and updates Mongo when configured.

## Repo layout

- `vlm/` – Cleanliness-Tamper code (parle-1-prod-tf, live-test-master, polygons).
- `cleanliness_worker.py` – Standalone worker (config + db_cleanliness + vlm).
- `db_cleanliness.py` – Mongo helpers for cleanliness collection.
- `config_loader.py` – Reads `config/<tenant>.json` for project_id and RTSP URLs.
- `config/` – Tenant config (parle.example.json); add `parle.json` locally.
- `scripts/` – `cleanliness_test_cam6.py`, `send_test_alerts.py`.

GCS upload and alert API are optional; worker can run with Mongo + local JSON only if GCS/alert stubs return `None`.
