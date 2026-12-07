"""Data collection for TechPulse AI.

Two independent collectors are defined here:

* ``collect_hn_comments`` pages through the public Hacker News Algolia search
  API by moving date windows backwards in time, so the 1,000-result pagination
  ceiling of the API does not cap the dataset;
* ``collect_reddit_comments`` reads public Reddit comments from the open
  Arctic Shift archive, which keeps the second source independent of the first
  one and needs no credentials.

Both return the same columns, so the two sources can be stacked into one table
with a ``source`` column.
"""

import html
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

CACHE_PATH = Path("techpulse_raw_cache.pkl")

MIN_WORDS = 10
MAX_WORDS = 250

HN_TOPICS = ["iPhone", "MacBook", "Android", "Windows 11", "ChatGPT", "Linux",
             "battery life", "customer support"]

REDDIT_SOURCES = {
    "iphone": "iPhone",
    "macbook": "MacBook",
    "android": "Android",
    "Windows11": "Windows 11",
    "ChatGPT": "ChatGPT",
    "linux": "Linux",
    "hardware": "Hardware",
    "CustomerService": "customer support",
}


def clean_html_tags(raw_html):
    """Remove HTML markup and decode the entities both APIs return."""
    if not isinstance(raw_html, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _is_usable(text):
    """Keep comments that are long enough to carry an opinion and short enough
    to stay on topic."""
    return MIN_WORDS <= len(text.split()) <= MAX_WORDS


def collect_hn_comments(queries, target_total=28000, per_query_target=3500,
                        request_pause=0.1, max_windows=25, verbose=True):
    """Collect Hacker News comments for every query, oldest window last.

    The Algolia API only exposes the first 1,000 hits of a query, so instead of
    paging forever the collector walks backwards through time: it reads pages
    0-9 of the current window, moves the window end to the oldest comment it
    saw, and repeats. Every comment is stored once, keyed by its objectID.
    """
    base_url = "https://hn.algolia.com/api/v1/search_by_date"
    session = requests.Session()
    collected = []
    seen_ids = set()

    for query in queries:
        per_query = 0
        window_end = int(time.time())

        for window in range(max_windows):
            page_hits = 0
            oldest_in_window = None

            for page in range(10):
                params = {
                    "query": query,
                    "tags": "comment",
                    "hitsPerPage": 100,
                    "page": page,
                    "numericFilters": f"created_at_i<{window_end}",
                }
                payload = None
                for attempt in range(3):
                    try:
                        response = session.get(base_url, params=params, timeout=20)
                        if response.status_code == 200:
                            payload = response.json()
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(1.5 * (attempt + 1))
                if payload is None:
                    break

                hits = payload.get("hits", [])
                if not hits:
                    break

                for hit in hits:
                    object_id = hit.get("objectID")
                    created_at_i = hit.get("created_at_i")
                    if created_at_i and (oldest_in_window is None or created_at_i < oldest_in_window):
                        oldest_in_window = created_at_i
                    page_hits += 1
                    if not object_id or object_id in seen_ids:
                        continue
                    text = clean_html_tags(hit.get("comment_text") or "")
                    if not _is_usable(text):
                        continue
                    seen_ids.add(object_id)
                    collected.append({
                        "comment_id": object_id,
                        "source": "Hacker News",
                        "product_topic": query,
                        "text": text,
                        "word_count": len(text.split()),
                        "created_at": hit.get("created_at", ""),
                    })
                    per_query += 1

                time.sleep(request_pause)
                if page_hits < 100:
                    break

            if verbose:
                print(f"  [{query}] window {window + 1}: {per_query} comments kept so far")
            if oldest_in_window is None or per_query >= per_query_target:
                break
            window_end = oldest_in_window

        if verbose:
            print(f"[{time.strftime('%H:%M:%S')}] {query}: {per_query} comments")
        if len(collected) >= target_total:
            break

    return pd.DataFrame(collected)


def collect_reddit_comments(source_map, target_total=8000, per_source_target=1200,
                            request_pause=2.0, verbose=True, time_budget=None):
    """Collect public Reddit comments from the open Arctic Shift archive.

    The archive returns at most 100 comments per request, newest first. The
    collector pages backwards with the ``before`` cursor, keeps one row per
    comment id, drops deleted or removed bodies and the known automated
    accounts, and stores the subreddit as the product topic.
    """
    base_url = "https://arctic-shift.photon-reddit.com/api/comments/search"
    session = requests.Session()
    collected = []
    seen_ids = set()

    started = time.time()
    for subreddit, topic in source_map.items():
        per_source = 0
        failures = 0
        cursor = None
        if time_budget is not None and time.time() - started > time_budget:
            print("Time budget for the Reddit collector reached, stopping.")
            break

        while per_source < per_source_target:
            params = {"subreddit": subreddit, "limit": 100, "sort": "desc"}
            if cursor is not None:
                params["before"] = cursor

            payload = None
            for attempt in range(3):
                try:
                    response = session.get(base_url, params=params, timeout=30)
                    if response.status_code == 200:
                        payload = response.json()
                        break
                except requests.RequestException:
                    pass
                time.sleep(3.0 * (attempt + 1))
            if payload is None:
                failures += 1
                if failures >= 3:
                    print(f"  [r/{subreddit}] archive stopped answering, moving on")
                    break
                continue
            failures = 0

            rows = payload.get("data") or []
            if not rows:
                break

            oldest = min(row.get("created_utc", 0) for row in rows)
            for row in rows:
                comment_id = row.get("id")
                body = row.get("body") or ""
                author = (row.get("author") or "").lower()
                if not comment_id or comment_id in seen_ids:
                    continue
                if body in ("[deleted]", "[removed]"):
                    continue
                if author in ("automoderator", "[deleted]") or author.endswith("bot"):
                    continue
                text = clean_html_tags(body)
                if not _is_usable(text):
                    continue
                seen_ids.add(comment_id)
                created = row.get("created_utc")
                collected.append({
                    "comment_id": comment_id,
                    "source": "Reddit",
                    "product_topic": topic,
                    "text": text,
                    "word_count": len(text.split()),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(created))
                    if created else "",
                })
                per_source += 1

            if verbose:
                print(f"  [r/{subreddit}] {per_source} comments kept so far")
            cursor = oldest
            time.sleep(request_pause)

        if verbose:
            print(f"[{time.strftime('%H:%M:%S')}] r/{subreddit}: {per_source} comments")
        if len(collected) >= target_total:
            break

    return pd.DataFrame(collected)


def build_raw_dataset(hn_target=26000, reddit_target=8000, verbose=True, use_cache=None):
    """Run both collectors and stack the results into one dataframe.

    The collected frame is cached in a pickle file so that a development rerun
    does not hit the public APIs again. Set TECHPULSE_USE_CACHE=0 to force a
    fresh collection.
    """
    if use_cache is None:
        use_cache = os.environ.get("TECHPULSE_USE_CACHE", "1") == "1"
    if use_cache and CACHE_PATH.exists():
        cached = pd.read_pickle(CACHE_PATH)
        if verbose:
            print(f"Loaded the cached raw dataset: {len(cached):,} comments")
        return cached

    if verbose:
        print("Collecting Hacker News comments (8 queries, date-window pagination)")
    hn = collect_hn_comments(HN_TOPICS, target_total=hn_target, verbose=verbose)
    if verbose:
        print(f"Hacker News rows: {len(hn)}")

    if verbose:
        print("Collecting Reddit comments (8 subreddits, cursor pagination)")
    reddit = collect_reddit_comments(REDDIT_SOURCES, target_total=reddit_target,
                                     verbose=verbose)
    if verbose:
        print(f"Reddit rows: {len(reddit)}")

    frames = [frame for frame in (hn, reddit) if len(frame)]
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(raw):
        raw = raw.drop_duplicates(subset=["text"]).reset_index(drop=True)
        raw["created_at"] = raw["created_at"].fillna("")
        raw.to_pickle(CACHE_PATH)
    return raw


if __name__ == "__main__":
    import sys

    started = time.time()
    frame = build_raw_dataset()
    frame.to_csv("techpulse_raw_data.csv", index=False, encoding="utf-8-sig")
    print(f"Collected {len(frame)} comments in {time.time() - started:.0f}s")
    print(frame.groupby(["source", "product_topic"]).size())
    sys.exit(0)
