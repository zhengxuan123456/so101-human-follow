import io
import logging
import tempfile
import unittest
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import patch

from so101_human_follow.gaze_storage import gaze_state_path
from so101_human_follow.web_app import configure_backend_logging


@contextmanager
def isolated_logging(root):
    """Never attach test handlers to the user's existing logging session."""
    logger = logging.getLogger("so101_human_follow")
    prior_handlers = logger.handlers[:]
    prior_level, prior_propagate, prior_disabled = logger.level, logger.propagate, logger.disabled
    logger.handlers = []
    logger.disabled = False
    console = io.StringIO()
    try:
        with patch(
            "so101_human_follow.web_app.gaze_state_path",
            side_effect=lambda project: gaze_state_path(project, data_root=root / "data"),
        ), patch("so101_human_follow.web_app.sys.stderr", console):
            yield logger, console
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        logger.handlers = prior_handlers
        logger.setLevel(prior_level)
        logger.propagate, logger.disabled = prior_propagate, prior_disabled


class BackendLoggingTest(unittest.TestCase):
    def test_logs_use_project_namespace_without_touching_legacy_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project-a"
            legacy = project / "logs" / "control.log"
            legacy.parent.mkdir(parents=True)
            legacy.write_text("legacy diagnostics\n", encoding="utf-8")
            with isolated_logging(root) as (logger, console):
                location = configure_backend_logging(project)
                expected = gaze_state_path(project, data_root=root / "data").parent / "logs" / "control.log"
                self.assertEqual(location, expected)
                logger.info("isolated diagnostic")
                self.assertIn("isolated diagnostic", location.read_text(encoding="utf-8"))
                self.assertIn("isolated diagnostic", console.getvalue())
                self.assertEqual(legacy.read_text(encoding="utf-8"), "legacy diagnostics\n")
                self.assertEqual(list(legacy.parent.iterdir()), [legacy])

    def test_repeated_configuration_keeps_one_file_and_console_handler(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with isolated_logging(root) as (logger, console):
                first = configure_backend_logging(root / "project")
                original_handlers = logger.handlers[:]
                self.assertEqual(configure_backend_logging(root / "project"), first)
                self.assertEqual(logger.handlers, original_handlers)
                self.assertEqual([handler.name for handler in logger.handlers], ["so101_file", "so101_console"])
                logger.info("one copy only")
                self.assertEqual(first.read_text(encoding="utf-8").count("one copy only"), 1)
                self.assertEqual(console.getvalue().count("one copy only"), 1)

    def test_different_project_replaces_owned_file_handler_with_new_namespace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with isolated_logging(root) as (logger, _):
                first = configure_backend_logging(root / "project-a")
                logger.info("project a")
                second = configure_backend_logging(root / "project-b")
                logger.info("project b")
                self.assertNotEqual(first, second)
                self.assertEqual(len(logger.handlers), 2)
                self.assertIn("project b", second.read_text(encoding="utf-8"))
                self.assertNotIn("project b", first.read_text(encoding="utf-8"))

    def test_log_rollover_preserves_diagnostics_and_backup_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with isolated_logging(root) as (logger, _):
                location = configure_backend_logging(root / "project")
                handler = next(handler for handler in logger.handlers if isinstance(handler, RotatingFileHandler))
                self.assertEqual(handler.maxBytes, 5 * 1024 * 1024)
                self.assertEqual(handler.backupCount, 5)
                # Only this isolated test's handler uses a small threshold.
                handler.maxBytes = 240
                logger.info("before rollover %s", "x" * 150)
                logger.info("after rollover %s", "y" * 150)
                backup = location.with_name(location.name + ".1")
                self.assertTrue(backup.exists())
                self.assertIn("before rollover", backup.read_text(encoding="utf-8"))
                self.assertIn("after rollover", location.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
