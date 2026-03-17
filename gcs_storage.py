"""
Optional GCS upload. If master_NG is on PYTHONPATH, use utils.gcs_storage; else no-op.
"""
from __future__ import annotations

from typing import Optional, Any

def get_gcs_storage() -> Optional[Any]:
    try:
        from utils.gcs_storage import get_gcs_storage as _get
        return _get()
    except ImportError:
        return None
