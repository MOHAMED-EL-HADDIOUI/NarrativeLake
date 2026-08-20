"""Real-world sources, each with graceful failure.

Every source here is optional: if credentials are missing or the network
is unavailable, `fetch()` returns no batches and the orchestrator tops the
pipeline up from the synthetic firehose instead. Offline mode never touches
these at all.

Sources:
  * JobsApiSource   — Adzuna job search API (job postings)
  * LabourSource    — ONS public time-series API (UK labour market stats)
  * RssNewsSource   — any RSS/Atom feed (business/tech news)
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

from nlake.ingest.base import IngestBatch, record_id

log = logging.getLogger(__name__)

USER_AGENT = "NarrativeLake/0.1 (pipeline research project)"


class JobsApiSource:
    """Adzuna job postings → raw_postings."""

    name = "jobs_api"

    def __init__(self, endpoint: str, app_id: str, app_key: str,
                 max_pages: int = 3, timeout_s: int = 20, query: str = ""):
        self.endpoint = endpoint
        self.app_id = app_id or ""
        self.app_key = app_key or ""
        self.max_pages = max_pages
        self.timeout = timeout_s
        self.query = query

    def fetch(self) -> list[IngestBatch]:
        if not (self.app_id and self.app_key):
            log.info("jobs_api: no credentials configured, skipping")
            return []
        rows = []
        for page in range(1, self.max_pages + 1):
            params = {
                "app_id": self.app_id,
                "app_key": self.app_key,
                "results_per_page": 50,
                "page": page,
                "what": self.query,
                "content-type": "application/json",
            }
            try:
                resp = requests.get(self.endpoint, params=params,
                                    timeout=self.timeout,
                                    headers={"User-Agent": USER_AGENT})
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                log.warning("jobs_api page %s failed: %s", page, exc)
                break
            results = data.get("results", [])
            if not results:
                break
            for r in results:
                sal = r.get("salary_min") or 0.0, r.get("salary_max") or 0.0
                rows.append({
                    "posting_id": record_id("adzuna", r.get("id", ""), r.get("title", "")),
                    "title": r.get("title", ""),
                    "company": (r.get("company") or {}).get("display_name", "unknown"),
                    "location": (r.get("location") or {}).get("display_name", "unknown"),
                    "category": (r.get("category") or {}).get("label", ""),
                    "description": re.sub(r"<[^>]+>", " ", r.get("description", "")),
                    "salary_min": float(sal[0] or 0.0) or None,
                    "salary_max": float(sal[1] or 0.0) or None,
                    "salary_currency": r.get("salary_currency", ""),
                    "contract_type": r.get("contract_type", ""),
                    "posted_at": r.get("created", ""),
                    "url": r.get("redirect_url", ""),
                    "tags": [t.get("label", "") for t in r.get("taggings", {}).values()
                             if isinstance(t, dict)] if isinstance(r.get("taggings"), dict) else [],
                })
            if page >= data.get("count_pages", 1):
                break
        if not rows:
            return []
        import pandas as pd
        return [IngestBatch(table="raw_postings", source="jobs_api", df=pd.DataFrame(rows))]


class LabourSource:
    """ONS time-series → raw_labour. Works for any ONS timeseries dataset."""

    name = "labour_stats"

    def __init__(self, endpoint: str, timeout_s: int = 20, max_points: int = 24):
        self.endpoint = endpoint
        self.timeout = timeout_s
        self.max_points = max_points

    def fetch(self) -> list[IngestBatch]:
        if "${" in self.endpoint or not self.endpoint.startswith("http"):
            log.info("labour_stats: endpoint unresolved, skipping")
            return []
        try:
            resp = requests.get(self.endpoint, timeout=self.timeout,
                                headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            log.warning("labour_stats failed: %s", exc)
            return []
        rows = []
        for series in data.get("months", [])[-self.max_points:]:
            period = series.get("date", "")
            for item in data.get("series", []):
                title = item.get("title", "")
                for v in item.get("data", []):
                    if v.get("date") == period and v.get("value") not in (None, ""):
                        try:
                            val = float(v["value"])
                        except (TypeError, ValueError):
                            continue
                        rows.append({
                            "series_id": item.get("cdid", title),
                            "period": period,
                            "measure": title.lower().replace(" ", "_")[:64],
                            "value": val,
                            "unit": item.get("unit", ""),
                        })
        if not rows:
            return []
        import pandas as pd
        return [IngestBatch(table="raw_labour", source="labour_stats",
                            df=pd.DataFrame(rows))]


class RssNewsSource:
    """RSS/Atom feeds → raw_news (minimal parser, no feedparser dependency)."""

    name = "news_rss"

    def __init__(self, feeds: list[str], max_items_per_feed: int = 25,
                 timeout_s: int = 20):
        self.feeds = feeds or []
        self.max_items = max_items_per_feed
        self.timeout = timeout_s

    def fetch(self) -> list[IngestBatch]:
        rows = []
        for feed in self.feeds:
            rows.extend(self._fetch_feed(feed))
        if not rows:
            return []
        import pandas as pd
        return [IngestBatch(table="raw_news", source="news_rss", df=pd.DataFrame(rows))]

    def _fetch_feed(self, feed: str) -> list[dict]:
        try:
            resp = requests.get(feed, timeout=self.timeout,
                                headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception as exc:
            log.warning("rss %s failed: %s", feed, exc)
            return []
        items = []
        # RSS 2.0
        for item in root.iter("item"):
            if len(items) >= self.max_items:
                break
            items.append(self._parse_item(item, feed, rss=True))
        # Atom
        if not items:
            ns = {"a": "http://www.w3.org/2005/Atom"}
            for entry in root.findall(".//a:entry", ns)[: self.max_items]:
                items.append(self._parse_item(entry, feed, rss=False, ns=ns))
        return [i for i in items if i]

    def _parse_item(self, node, feed: str, rss: bool, ns: dict | None = None) -> dict | None:
        def text(tag: str) -> str:
            el = node.find(f"a:{tag}", ns) if ns else node.find(tag)
            return (el.text or "").strip() if el is not None and el.text else ""

        if rss:
            title, link, pub, desc = text("title"), text("link"), text("pubDate"), text("description")
        else:
            title, pub = text("title"), text("published") or text("updated")
            link_el = node.find("a:link", ns) if ns else node.find("link")
            link = (link_el.get("href", "") if link_el is not None else "")
            desc = text("summary") or text("content")
        if not title:
            return None
        try:
            published = parsedate_to_datetime(pub).isoformat() if pub else \
                datetime.now(timezone.utc).isoformat()
        except (TypeError, ValueError):
            published = datetime.now(timezone.utc).isoformat()
        return {
            "article_id": record_id("rss", feed, link or title),
            "title": re.sub(r"\s+", " ", title),
            "body": re.sub(r"<[^>]+>", " ", re.sub(r"\s+", " ", desc)),
            "published_at": published,
            "url": link,
            "feed": feed,
        }
