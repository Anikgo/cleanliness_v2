"""
MongoDB helpers for cleanliness audit: get/update audit results and current view.
"""
from __future__ import annotations

import os
import logging
from typing import Dict, List, Optional

from pymongo import MongoClient
from bson import ObjectId

logger = logging.getLogger(__name__)


class CleanlinessDB:
    def __init__(self, mongodb_uri: str | None = None, database_name: str = "guardex_prod"):
        uri = mongodb_uri or os.getenv(
            "MONGODB_URI",
            "mongodb+srv://anikgo:CtNjTIxe12acTT0p@guardex-prod.8miai3g.mongodb.net/guardex_prod?retryWrites=true&w=majority&appName=guardex-prod",
        )
        self.client = MongoClient(uri)
        self.db = self.client[database_name]

    def get_cleanliness_audit_results_array(
        self,
        project_id: str,
        camera_id: str,
    ) -> List[bool]:
        """
        Get the audit results array for a camera (list of clean=True/False per audit).
        Returns [] if not present.
        """
        try:
            project_oid = ObjectId(project_id) if isinstance(project_id, str) else project_id
            coll = self.db["cleanliness"]
            doc = coll.find_one(
                {"projectId": project_oid},
                projection={f"cameras.{camera_id}.audit_results_array": 1},
            )
            if not doc or "cameras" not in doc or camera_id not in doc["cameras"]:
                return []
            arr = doc["cameras"][camera_id].get("audit_results_array")
            return list(arr) if isinstance(arr, list) else []
        except Exception as e:
            logger.warning("get_cleanliness_audit_results_array failed: %s", e)
            return []

    def update_cleanliness_audit(
        self,
        project_id: str,
        camera_id: str,
        audit: Dict,
        current_view: Optional[str] = None,
        audit_results_array: Optional[List[bool]] = None,
    ) -> bool:
        """
        Update a single camera's audit, current_view, and optional audit_results_array.
        """
        try:
            project_oid = ObjectId(project_id) if isinstance(project_id, str) else project_id
            set_payload = {f"cameras.{camera_id}.audit": audit}
            if current_view is not None:
                set_payload[f"cameras.{camera_id}.current_view"] = current_view
            if audit_results_array is not None:
                set_payload[f"cameras.{camera_id}.audit_results_array"] = audit_results_array

            coll = self.db["cleanliness"]
            result = coll.update_one(
                {"projectId": project_oid},
                {"$set": set_payload},
            )
            if result.matched_count == 0:
                logger.warning(
                    "No cleanliness document found for projectId=%s. Cannot update %s.",
                    project_id,
                    camera_id,
                )
                return False
            logger.info("Updated cleanliness audit for %s in project %s", camera_id, project_id)
            return True
        except Exception as e:
            logger.error("Error updating cleanliness audit for %s: %s", camera_id, e)
            return False


# Singleton for backward compatibility
_cleanliness_db: Optional[CleanlinessDB] = None


def get_cleanliness_db() -> CleanlinessDB:
    global _cleanliness_db
    if _cleanliness_db is None:
        _cleanliness_db = CleanlinessDB()
    return _cleanliness_db
