"""Collect primary-source candidates into a review queue. No automatic publication."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import requests

SOURCES = {
    "PIB": "https://www.pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=3",
    "RBI": "https://rbi.org.in/pressreleases_rss.xml",
    "ISRO": "https://www.isro.gov.in/",
    "Bihar": "https://betastate.bihar.gov.in/DyPageView.aspx?PageTitleID=8675",
}


def extract(data):
    from xml.etree import ElementTree as ET
    if isinstance(data, bytes):
        data = data.decode("utf-8-sig", "replace")
    if "<rss" in data[:500].lower():
        if "<!DOCTYPE" in data.upper():
            raise ValueError("Unexpected RSS doctype")
        try:
            root = ET.fromstring(data)
        except ET.ParseError as error:
            raise ValueError(str(error)) from error
        for item in root.iter("item"):
            yield item.findtext("title"), item.findtext("link") or item.findtext("guid"), item.findtext("pubDate", "")
    else:
        for node in BeautifulSoup(data, "html.parser").select("a[href]"):
            if re.search(r"news|release|cabinet|update|202\d|mission|launch|\.pdf", str(node), re.I):
                yield " ".join(node.stripped_strings), node["href"], ""


def parse(name, data):
    base = SOURCES[name]
    for title, href, published in extract(data):
        if name == "Bihar":
            stamp = re.search(r"/(\d{1,2}-[A-Za-z]{3}-\d{4})/", href or "")
            if not stamp or not href.lower().endswith(".pdf"):
                continue
            published = stamp.group(1)
            title = f"Bihar Cabinet decisions · {published}"
        if not title or not href or len(title.strip()) < 18 or re.search(r"\?{2}|�", title):
            continue
        url = urljoin(base, href.strip()).split("#")[0]
        host = urlsplit(url)
        if host.scheme not in {"http", "https"} or (host.hostname or "").removeprefix("www.") != urlsplit(base).hostname.removeprefix("www."):
            continue
        url = host._replace(scheme="https").geturl()
        yield dict(id=sha256(url.encode()).hexdigest(), publisher=name, source=url,
                   title=title.strip(), published=published,
                   discovered=date.today().isoformat(), status="needs_review")


def fetch(name):
    try:
        response = requests.get(SOURCES[name], timeout=(20, 30))
        response.raise_for_status()
        rows = list(parse(name, response.content))
        return rows, "" if rows else f"{name}: no usable items"
    except (ValueError, requests.RequestException) as exc:
        return [], f"{name}: {exc}"


def main():
    path = Path("outputs/ca_review_queue.jsonl")
    path.parent.mkdir(exist_ok=True)
    seen = {json.loads(s)["id"] for s in path.read_text("utf8").splitlines()} if path.exists() else set()
    failures = []
    with ThreadPoolExecutor(5) as workers, path.open("a", encoding="utf8") as out:
        for rows, error in workers.map(fetch, SOURCES):
            if error:
                failures.append(error)
            for row in rows:
                if row["id"] not in seen:
                    print(json.dumps(row, ensure_ascii=False), file=out)
                    seen.add(row["id"])
    print(len(seen), "unique sources in queue")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
