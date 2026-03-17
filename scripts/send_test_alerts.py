#!/usr/bin/env python3
"""
Send a test cleanliness alert (image + violation) to the dashboard API.
Run from cleanliness_v2 root. If master_NG is on PYTHONPATH, uses TenantProcessor; else no-op.

  TYPE=cleanliness python scripts/send_test_alerts.py
  IMAGE_PATH=/path/to/image.jpg TENANT=parle CAM=cam_06 python scripts/send_test_alerts.py
"""
from __future__ import annotations

import os
import sys
import uuid

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

def main() -> int:
    tenant_id = os.getenv("TENANT", "parle").strip()
    camera_id = os.getenv("CAM", "cam_06")
    image_path = os.getenv("IMAGE_PATH", "")
    send_type = (os.getenv("TYPE", "cleanliness").strip().lower() or "cleanliness")

    if not image_path or not os.path.isfile(image_path):
        try:
            import cv2
            import numpy as np
            img = np.zeros((120, 160, 3), dtype=np.uint8)
            img[:] = (40, 40, 40)
            cv2.putText(img, "TEST CLEANLINESS", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            ok, buf = cv2.imencode(".jpg", img)
            frame_bytes = buf.tobytes() if ok else None
        except ImportError:
            print("❌ No IMAGE_PATH and cv2 not available")
            return 1
        print("⚠️ No IMAGE_PATH; using placeholder image")
    else:
        with open(image_path, "rb") as f:
            frame_bytes = f.read()

    if not frame_bytes:
        return 1

    try:
        from load_data.tenant_processor import TenantProcessor
        tp = TenantProcessor()
    except ImportError:
        print("TenantProcessor not found (add master_NG to PYTHONPATH for real alerts). Skipping send.")
        return 0

    if send_type != "cleanliness":
        print("Only TYPE=cleanliness is supported in this repo.")
        return 0

    violations = [
        {"alert_id": str(uuid.uuid4()), "alert_type": "cleanliness_violation", "violation_type": "cleanliness"}
    ]
    print(f"Sending test CLEANLINESS alert for {tenant_id}/{camera_id} ...")
    ok = tp.send_alert_to_api(tenant_id, camera_id, violations, frame_bytes)
    print("✅ OK" if ok else "❌ Failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
