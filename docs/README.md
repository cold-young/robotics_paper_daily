# Robotics Paper Daily

PaperRadar collects arXiv, Hugging Face and conference papers in `docs/papers_db.json`. The repository README and GitHub Pages are generated from this archive.

## Usage

The daily and weekly jobs use Python 3.11. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python paper_radar.py --max-per-cat 200
```

- Add `--days 3` to limit the arXiv category queries to the last 72 hours in UTC. Omit it for the latest N results without a date filter. The existing archive is retained subject to the category caps.
- Set `hf_filter_keywords` in [config.yaml](../config.yaml) to filter the HF Hot sections by title or abstract before applying display limits. Empty lists show all ranked papers. This filter does not remove stored papers.
- Use `python paper_radar.py --update-paper-links` to refresh missing code links on archived arXiv records. No papers are collected or pruned. When the daily ranking is unavailable, links are saved and the next daily run refreshes the pages.
- Run `python paper_radar.py --conferences --max-per-cat 200` to include conference papers. Both retention limits exclude papers with a venue.
- A malformed archive stops processing before publication. Restore a known good DB from Git before retrying. Only use `--reset-db` when intentionally rebuilding the entire archive.
- Running these scripts locally does not commit or push. The daily, weekly and conference workflows share a per-branch queue for archive updates.

## Repository setup

1. Fork the repository.
2. Update `user_name` and `repo_name` in [config.yaml](../config.yaml).
3. Enable the `PaperRadar Daily Update` and `Run Update Paper Links Weekly` workflows in Actions. Both jobs declare `contents: write` for their generated updates. Run the daily job first if the archive does not exist yet.
4. To publish GitHub Pages, select the `main` branch and its `/docs` folder under Settings → Pages.
5. Edit `categories.<name>.keywords` in [config.yaml](../config.yaml) to customize category searches.

## Release plan

 We are still in the process of fully releasing. Here is the release plan:

- [x] Configuration file
- [x] Update code link
- [ ] Subscribe & Update alerting
- [ ] Support more `arxiv` filters
- [ ] Archive old papers
- [ ] Language translation ([`ChatGPT`](https://chat.openai.com/chat))
- [ ] Usefull comments
- [ ] ...
