"""Deletes face data the service no longer needs: old error videos and a departed worker's files."""
import hmac
import logging
import os
import shutil
import threading
import time
from pathlib import Path

ERROR_VIDEO_DAYS = 30
BUCKET_NAME = "face_recognition_v3"


def token_is_valid(token: str) -> bool:
    expected = os.getenv("FACE_SERVICE_TOKEN", "")
    return bool(expected) and hmac.compare_digest(token or "", expected)


def delete_old_error_videos(days: int = ERROR_VIDEO_DAYS) -> int:
    cutoff = time.time() - days * 86400
    deleted = 0
    for path in Path("error_cases").glob("*/*"):
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink()
            deleted += 1
    return deleted


def delete_user_face_data(username: str) -> None:
    """Removes the worker's enrolment and check-in frames, error videos, local encodings and bucket encodings."""
    if not username or Path(username).name != username or username in (".", ".."):
        raise ValueError("Invalid username")
    for folder in ("enroll/images", "verify/images", "error_cases"):
        shutil.rmtree(Path(folder) / username, ignore_errors=True)
    for folder in ("enroll/encoding", "verify/encoding"):
        (Path(folder) / f"{username}.pkl").unlink(missing_ok=True)
    delete_bucket_encodings(username)


def delete_bucket_encodings(username: str) -> None:
    from google.cloud import storage

    os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", "cred.json")
    for blob in storage.Client().bucket(BUCKET_NAME).list_blobs():
        if blob.name.endswith(f"/{username}.pkl"):
            blob.delete()


def start_daily_cleanup() -> None:
    def run():
        while True:
            try:
                logging.info(f"Deleted {delete_old_error_videos()} error videos older than {ERROR_VIDEO_DAYS} days")
            except Exception:
                logging.exception("Error video cleanup failed")
            time.sleep(86400)

    threading.Thread(target=run, daemon=True).start()
