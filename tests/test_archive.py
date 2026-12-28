"""Offline regression tests for the DB and the weekly link update."""
import dataclasses
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import paper_radar as radar


ROOT = Path(__file__).resolve().parents[1]


def paper(aid, **kwargs):
    return radar.Paper(
        aid, "Tactile robot", "Touch", "Author", "2026-06-01", "",
        paper_id=f"arxiv:{aid}", **kwargs,
    )


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "docs" / "papers_db.json"
        self.db.parent.mkdir()
        self.readme = self.root / "README.md"
        self.pages = self.db.parent / "index.md"
        self.args = [
            "--config", str(ROOT / "config.yaml"), "--db", str(self.db),
            "--output", str(self.readme), "--gitpage", str(self.pages),
        ]
        self.readme.write_text("unchanged")
        self.pages.write_text("unchanged")
        for target in ("time.sleep", "urllib.request.urlopen"):
            mock = patch(target, side_effect=AssertionError(target))
            mock.start()
            self.addCleanup(mock.stop)

    def run_cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            radar.main(self.args + list(args))

    def test_invalid_db_blocks_collection_and_all_writes(self):
        one = dataclasses.asdict(paper("1"))
        records = [
            '{"a":', "[]", '{"a": {}, "a": {}}',
            json.dumps({"1": one, "arxiv:1": one}),
            json.dumps({"arxiv:1": one, "arxiv:2": {**one, "paper_id": "arxiv:2", "bad": 2}}),
            json.dumps({"arxiv:1": {**one, "matched_categories": "HF-Hot"}}),
            json.dumps({"arxiv:2": one}),
            json.dumps({"2": one}),
            json.dumps({"arxiv:1": {**one, "arxiv_id": "2"}}),
            json.dumps({"arxiv:1": {**one, "paper_id": False}}),
        ]
        for raw in records:
            for opts in ([], ["--update-paper-links"]):
                with self.subTest(raw=raw, opts=opts), patch.object(radar, "collect_papers") as collect:
                    self.db.write_text(raw)
                    with self.assertRaisesRegex(ValueError, "Invalid DB"):
                        self.run_cli(*opts)
                    collect.assert_not_called()
                    self.assertEqual(self.db.read_text(), raw)
                    self.assertEqual(self.readme.read_text(), "unchanged")
                    self.assertEqual(self.pages.read_text(), "unchanged")

    def test_first_run_and_explicit_reset(self):
        self.assertEqual(radar.load_db(self.db), {})
        with patch.object(radar, "collect_papers", return_value=({"arxiv:1": paper("1")}, {})):
            self.run_cli()
            self.assertEqual(list(radar.load_db(self.db)), ["arxiv:1"])
            self.db.write_text("not JSON")
            self.run_cli("--reset-db")
            self.assertEqual(list(radar.load_db(self.db)), ["arxiv:1"])

    def test_legacy_records_migrate_and_round_trip(self):
        legacy = dataclasses.asdict(paper("42"))
        for key in ("paper_id", "venue", "source"):
            del legacy[key]
        self.db.write_text(json.dumps({"42": dict(legacy, pwc_url="old", framework="old")}))
        db = radar.load_db(self.db)
        self.assertEqual(db["arxiv:42"], paper("42"))
        radar.save_db(db, self.db)
        self.assertEqual(radar.load_db(self.db), db)

    def test_atomic_replace_failure_leaves_original_and_cleans_up(self):
        self.db.write_bytes(b'{"untouched": true}')
        with patch.object(Path, "replace", side_effect=OSError("I/O error")), self.assertRaises(OSError):
            radar.save_db({"arxiv:1": paper("1")}, self.db)
        self.assertEqual(self.db.read_bytes(), b'{"untouched": true}')
        self.assertEqual(set(self.db.parent.iterdir()), {self.db, self.pages})

    def test_invalid_new_metadata_cannot_replace_db(self):
        original = paper("1")
        radar.save_db({"arxiv:1": original}, self.db)
        snapshot = self.db.read_bytes()
        bad = dataclasses.replace(original, code_url={"url": "https://example.org"})
        for entry in ({"arxiv:1": bad}, {"arxiv:2": original}):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                radar.save_db(entry, self.db)
            self.assertEqual(self.db.read_bytes(), snapshot)

    def test_hf_only_retention_does_not_prune_or_count_venue_papers(self):
        venue = paper("1", matched_categories=["HF-Hot"])
        venue.venue = "CoRL 2026"
        stale = paper("2", matched_categories=["HF-Hot"])
        fresh = paper("3", matched_categories=["HF-Hot"])
        fresh.publish_date = "2026-10-01"
        db = {p.paper_id: p for p in (venue, stale, fresh)}
        kept = radar.merge_into_db(db, {}, max_hf_hot_only=1)
        self.assertEqual(set(kept), {"arxiv:1", "arxiv:3"})

    def test_weekly_refreshes_only_missing_links_and_preserves_all_ids(self):
        known = paper("2", code_url="https://example.org/old", matched_categories=["Tactile"])
        unknown = paper("1", project_url="https://example.org/project", matched_categories=["Tactile"])
        venue = paper("", venue="CoRL 2026")
        venue.paper_id = "openreview:venue"
        db = {p.paper_id: p for p in (known, unknown, venue)}
        radar.save_db(db, self.db)
        with (
            patch.object(radar, "collect_papers") as collect,
            patch.object(radar, "merge_into_db") as merge,
            patch.object(radar, "fetch_hf_daily", return_value={"1": 3}),
            patch.object(radar.time, "sleep"),
            patch.object(radar, "fetch_hf_paper_by_id", return_value={
                "githubRepo": "https://example.org/new", "projectPage": "https://example.org/ignore",
            }) as fetch,
        ):
            self.run_cli("--update-paper-links", "--max-per-cat", "1")
            fetch.assert_called_once_with("1", strict=True)
            collect.assert_not_called()
            merge.assert_not_called()
        saved = radar.load_db(self.db)
        self.assertEqual(set(saved), set(db))
        self.assertEqual(saved[known.paper_id], known)
        self.assertEqual(saved[venue.paper_id], venue)
        self.assertEqual(saved[unknown.paper_id].project_url, unknown.project_url)
        self.assertEqual(saved[unknown.paper_id].code_url, "https://example.org/new")
        for output in (self.readme, self.pages):
            self.assertIn("https://example.org/new", output.read_text())

    def test_empty_weekly_db_and_conflicting_flags_are_rejected(self):
        for extra in ([], ["--reset-db"], ["--days", "2"], ["--conferences"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as error:
                self.run_cli("--update-paper-links", *extra)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(self.db.exists())

    def test_weekly_no_matches_does_not_rewrite_outputs(self):
        radar.save_db({"arxiv:1": paper("1")}, self.db)
        original = self.db.read_bytes()
        missing = HTTPError("https://example.org", 404, "No entry", None, None)
        with patch("urllib.request.urlopen", side_effect=missing) as request, patch("time.sleep"):
            self.run_cli("--update_paper_links")
            request.assert_called_once()
        self.assertEqual(self.db.read_bytes(), original)
        self.assertEqual(self.readme.read_text(), "unchanged")

    def test_incomplete_hf_response_is_optional_daily_and_retried_weekly(self):
        entry = paper("1")
        with patch("urllib.request.urlopen", side_effect=IncompleteRead(b"{")) as request, patch("time.sleep"):
            self.assertEqual(radar.fetch_hf_paper_by_id("1"), {})
            request.reset_mock()
            with redirect_stdout(io.StringIO()), self.assertRaises(IncompleteRead):
                radar.refresh_missing_links({entry.paper_id: entry})
            self.assertEqual(request.call_count, 3)

    def test_malformed_link_metadata_is_rejected_in_strict_mode(self):
        with patch("urllib.request.urlopen") as request:
            request.return_value.__enter__.return_value.read.return_value = b'{"githubRepo": []}'
            with self.assertRaisesRegex(ValueError, "Invalid HF metadata"):
                radar.fetch_hf_paper_by_id("1", strict=True)

    def test_incomplete_ranking_entries_do_not_renumber_valid_papers(self):
        with patch("urllib.request.urlopen") as request:
            request.return_value.__enter__.return_value.read.return_value = (
                b'[{"paper": null}, {"paper": {"id": "42"}}]'
            )
            self.assertEqual(radar.fetch_hf_daily(), {"42": 2})

    def test_malformed_ranking_saves_weekly_links_without_replacing_pages(self):
        radar.save_db({"arxiv:1": paper("1")}, self.db)
        with (
            patch.object(radar, "fetch_hf_paper_by_id", return_value={"githubRepo": "https://example.org/new"}),
            patch("urllib.request.urlopen") as request,
            patch("time.sleep"),
        ):
            request.return_value.__enter__.return_value.read.return_value = b'{"error": "unavailable"}'
            self.run_cli("--update-paper-links")
        self.assertEqual(radar.load_db(self.db)["arxiv:1"].code_url, "https://example.org/new")
        self.assertEqual(self.readme.read_text(), "unchanged")
        self.assertEqual(self.pages.read_text(), "unchanged")

    def test_failed_sweep_preserves_db_including_earlier_records(self):
        radar.save_db({"arxiv:1": paper("1"), "arxiv:2": paper("2")}, self.db)
        original = self.db.read_bytes()
        responses = [{"githubRepo": "https://example.org/new"}] + [TimeoutError()] * 3
        with patch.object(radar, "fetch_hf_paper_by_id", side_effect=responses) as fetch, patch("time.sleep"):
            with self.assertRaises(TimeoutError):
                self.run_cli("--update-paper-links")
            self.assertEqual(fetch.call_count, 4)
        self.assertEqual(self.db.read_bytes(), original)
        self.assertEqual(self.readme.read_text(), "unchanged")

    def test_weekly_retries_and_defers_render_if_daily_ranking_missing(self):
        radar.save_db({"arxiv:1": paper("1")}, self.db)
        responses = [TimeoutError(), {"githubRepo": "https://example.org/new"}]
        with (
            patch.object(radar, "fetch_hf_paper_by_id", side_effect=responses),
            patch.object(radar, "fetch_hf_daily", return_value={}),
            patch("time.sleep"),
        ):
            self.run_cli("--update-paper-links")
        self.assertEqual(radar.load_db(self.db)["arxiv:1"].code_url, "https://example.org/new")
        self.assertEqual(self.readme.read_text(), "unchanged")
        self.assertEqual(self.pages.read_text(), "unchanged")

    def test_old_weekly_command_forwards_current_config_without_git(self):
        config = str(ROOT / "config.yaml")
        with (
            patch.object(sys, "argv", ["daily_arxiv.py", "--config_path", config, "--update_paper_links"]),
            patch.object(radar, "main") as forward,
            patch("subprocess.run") as shell,
        ):
            runpy.run_path(str(ROOT / "daily_arxiv.py"), run_name="__main__")
            forward.assert_called_once()
            self.assertIn("--update-paper-links", forward.call_args.args[0])
            self.assertIn(config, forward.call_args.args[0])
            shell.assert_not_called()
