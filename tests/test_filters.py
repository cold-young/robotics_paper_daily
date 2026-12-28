"""Offline coverage for arXiv query bounds and HF Hot display filters."""
import datetime
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import paper_radar as radar


class ArxivDateTests(unittest.TestCase):
    def test_latest_papers_by_default(self):
        self.assertEqual(
            radar._build_query_string(["robot hand", "tactile"]),
            '("robot hand" OR tactile) AND cat:cs.RO',
        )

    def test_window_reaches_each_search_before_limit(self):
        now = datetime.datetime(2026, 1, 2, 10, 15, tzinfo=datetime.timezone.utc)
        config = {
            "categories": {"A": {"keywords": ["hand"]}, "B": {"keywords": ["touch"]}},
            "settings": {"max_results_per_category": 5},
        }
        with (
            patch.object(radar.datetime, "datetime") as clock,
            patch.object(radar, "arxiv") as api,
            patch.object(radar, "fetch_hf_daily", return_value={}),
            patch.object(radar, "_sleep_with_jitter"),
            redirect_stdout(io.StringIO()),
        ):
            clock.now.return_value = now
            api.Client.return_value.results.return_value = []
            radar.collect_papers(config, days_back=3)
            clock.now.assert_called_with(datetime.timezone.utc)
            self.assertEqual(api.Search.call_count, 2)
            for call in api.Search.call_args_list:
                self.assertIn("submittedDate:[202512301015 TO 202601021015]", call.kwargs["query"])
                self.assertEqual(call.kwargs["max_results"], 5)

    def test_cli_rejects_nonpositive_days_before_collection(self):
        for value in ("0", "-1"):
            with (
                self.subTest(days=value),
                patch.object(sys, "argv", ["paper_radar.py", "--days", value]),
                patch.object(radar, "load_config") as load,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as raised,
            ):
                radar.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--days", err.getvalue())
            load.assert_not_called()


class HotPaperTests(unittest.TestCase):
    def setUp(self):
        def paper(title, abstract, rank):
            return radar.Paper("", title, abstract, "Author", "2026-01-01", "", hf_rank=rank)

        self.papers = {
            "third": paper("Robot hand", "", 3),
            "first": paper("Machine translation", "", 1),
            "second": paper("Skin sensors", "TACTILE sensing", 2),
            "unranked": paper("Unranked robot", "", None),
        }

    def test_both_outputs_filter_before_limit_and_keep_ranks(self):
        config = {
            "hf_filter_keywords": [" robot ", "tactile"],
            "display": {"readme_max_hf_hot": 1, "gitpage_max_hf_hot": 2},
        }
        readme = radar.generate_markdown(self.papers, {}, config)
        pages = radar.generate_gitpage_markdown(self.papers, {}, config)
        for output in (readme, pages):
            self.assertIn("Skin sensors", output)
            self.assertNotIn("Machine translation", output)
            self.assertNotIn("Unranked robot", output)
        self.assertIn("🔥2", readme)
        self.assertNotIn("Robot hand", readme)
        self.assertLess(pages.index("Skin sensors"), pages.index("Robot hand"))

    def test_empty_or_missing_filter_keeps_all_ranked_papers(self):
        for config in ({}, {"hf_filter_keywords": []}, {"hf_filter_keywords": None}):
            with self.subTest(config=config):
                matches = radar._hf_hot_papers(self.papers, config, limit=0)
                self.assertEqual([p.hf_rank for p in matches], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
