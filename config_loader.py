"""
Load tenant/project and camera RTSP URLs from config/<tenant_id>.json.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_CONFIG_DIR = os.path.join(_REPO_ROOT, "config")


def _load_tenant_config(tenant_id: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(_CONFIG_DIR, f"{tenant_id}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None


def get_tenant_config(tenant_id: str) -> Optional[Dict[str, Any]]:
    """Return full config dict for tenant (project_id, cameras, etc.)."""
    return _load_tenant_config(tenant_id)


def get_camera_rtsp_url(tenant_id: str, camera_id: str) -> Optional[str]:
    """Return RTSP URL for camera, or None if not configured."""
    config = _load_tenant_config(tenant_id)
    if not config or "cameras" not in config:
        return None
    cam = config["cameras"].get(camera_id)
    if not cam or not isinstance(cam, dict):
        return None
    return cam.get("rtsp_url")
