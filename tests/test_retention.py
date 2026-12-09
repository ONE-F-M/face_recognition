"""Run from the repo root: python -m unittest discover tests"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

HEAVY_MODULES = ["cv2", "deepface", "joblib", "imutils", "PIL", "numpy", "google", "google.cloud", "google.cloud.storage", "werkzeug", "werkzeug.utils", "dlib", "scipy", "scipy.spatial"]


class InTempDir(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def touch(self, path, days_old=0):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        stamp = time.time() - days_old * 86400
        os.utime(path, (stamp, stamp))
        return path


class TestRetention(InTempDir):
    def test_old_error_videos_are_deleted_and_new_ones_kept(self):
        import retention

        old = self.touch("error_cases/a@one-fm.com/old.mp4", days_old=31)
        new = self.touch("error_cases/a@one-fm.com/new.mp4", days_old=1)
        self.assertEqual(retention.delete_old_error_videos(), 1)
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())

    def test_user_face_data_is_deleted_and_other_users_kept(self):
        import retention

        user, other = "a@one-fm.com", "b@one-fm.com"
        theirs = [
            self.touch(f"enroll/images/{user}/1.jpg"),
            self.touch(f"verify/images/{user}/5.jpg"),
            self.touch(f"error_cases/{user}/x.mp4"),
            self.touch(f"enroll/encoding/{user}.pkl"),
            self.touch(f"verify/encoding/{user}.pkl"),
        ]
        kept = self.touch(f"enroll/images/{other}/1.jpg")
        with mock.patch.object(retention, "delete_bucket_encodings") as bucket:
            retention.delete_user_face_data(user)
        bucket.assert_called_once_with(user)
        self.assertFalse(any(p.exists() for p in theirs))
        self.assertTrue(kept.exists())

    def test_path_in_username_is_refused(self):
        import retention

        for bad in ("", "..", "../enroll", "a/b"):
            with self.assertRaises(ValueError):
                retention.delete_user_face_data(bad)

    def test_bucket_deletes_only_that_users_encodings(self):
        import retention

        blobs = [mock.Mock(name=n) for n in ("x/encoding/a@one-fm.com.pkl", "x/encoding/b@one-fm.com.pkl")]
        for blob, name in zip(blobs, ("x/encoding/a@one-fm.com.pkl", "x/encoding/b@one-fm.com.pkl")):
            blob.name = name
        storage = mock.MagicMock()
        storage.Client.return_value.bucket.return_value.list_blobs.return_value = blobs
        with mock.patch.dict(sys.modules, {"google": mock.MagicMock(), "google.cloud": mock.MagicMock(storage=storage), "google.cloud.storage": storage}):
            retention.delete_bucket_encodings("a@one-fm.com")
        blobs[0].delete.assert_called_once()
        blobs[1].delete.assert_not_called()

    def test_token(self):
        import retention

        with mock.patch.dict(os.environ, {"FACE_SERVICE_TOKEN": "secret"}):
            self.assertTrue(retention.token_is_valid("secret"))
            self.assertFalse(retention.token_is_valid("wrong"))
            self.assertFalse(retention.token_is_valid(""))
        with mock.patch.dict(os.environ, {"FACE_SERVICE_TOKEN": ""}):
            self.assertFalse(retention.token_is_valid(""))


class TestVerifyRemovesVideo(InTempDir):
    def make(self):
        with mock.patch.dict(sys.modules, {m: mock.MagicMock() for m in HEAVY_MODULES}):
            sys.modules.pop("face_engine", None)
            import face_engine
        recognition = face_engine.FaceRecognition("a@one-fm.com", "verify", "v.mp4", None, 0)
        video = self.touch("verify/video/v.mp4")
        recognition.save_video = lambda: str(video)
        return recognition, video

    def test_failed_liveness_removes_video(self):
        recognition, video = self.make()
        recognition.anti_spoof_liveliness = lambda **kw: (False, "spoof", "")
        self.assertEqual(recognition.verify()[0], True)
        self.assertFalse(video.exists())

    def test_missing_enrolment_removes_video(self):
        recognition, video = self.make()
        recognition.anti_spoof_liveliness = lambda **kw: (True, "", "")
        self.assertEqual(recognition.verify()[1], "Enrollment Images not found")
        self.assertFalse(video.exists())

    def test_exception_removes_video(self):
        recognition, video = self.make()

        def boom(**kw):
            raise RuntimeError("boom")

        recognition.anti_spoof_liveliness = boom
        self.assertEqual(recognition.verify()[1], "boom")
        self.assertFalse(video.exists())


if __name__ == "__main__":
    unittest.main()
