"""
Company discovery: describe the kind of company you want, get a verified list back.

Example criteria:
  "mid-sized auto component manufacturers in Gujarat"
  "B2B SaaS companies in India that raised funding recently"
  "private hospital groups in South India"

Safeguards against invented companies:
  - a company named in a page the agent fetched needs an official website matching its name;
  - a company suggested from the model's own knowledge needs a stricter check (matching address AND
    the company mentioned by a search result or its homepage) and is labelled as model-suggested.
Every skipped company is reported with the reason.
"""
import re
from datetime import datetime
from urllib.parse import quote, urlparse

import feedparser

import agent
from agent import Sources, fetch_page, llm_json, log, norm, web_search

SKIP_DOMAINS = ["wikipedia", "linkedin", "facebook", "twitter", "x.com", "instagram", "youtube", "quora",
                "reddit", "glassdoor", "indeed", "naukri", "justdial", "indiamart", "tradeindia", "zaubacorp",
                "tofler", "crunchbase", "pinterest", "economictimes", "business-standard", "moneycontrol",
                "livemint", "screener.in", "bseindia", "nseindia", "tradingview", "ambitionbox", "exportersindia"]
LEGAL = {"ltd", "limited", "pvt", "private", "inc", "llp", "the", "co", "company", "corp", "corporation", "plc", "pte"}

EXTRACT_SYS = ("You list real companies that match the criteria. Prefer companies named in the numbered sources "
               "and give their source_id. If the sources name too few, you may add other real, well-known "
               "companies that match the criteria from your own knowledge, with source_id null. Never invent a "
               "company. Exclude directories, media outlets, government bodies, individuals, universities, and "
               "companies only mentioned as someone else's customer or competitor. Prefer companies of real scale "
               "with a visible market presence and an identifiable CEO, MD or founder. Use null if unsure of a website.")


def _queries(criteria):
    y = datetime.now().year
    return [f"{criteria} companies", f"top {criteria}", f"list of {criteria} {y}",
            f"{criteria} expansion OR launch OR funding OR partnership {y}",
            f"{criteria} CEO OR founder OR \"managing director\""]


def _news(criteria, days=60):
    url = f"https://news.google.com/rss/search?q={quote(criteria)}+when:{days}d&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url)
        return [(e.get("title", ""), e.get("link", ""), e.get("published", ""), re.sub(r"<[^>]+>", " ", e.get("summary", "")))
                for e in feed.entries[:12]]
    except Exception:
        return []


def _core(name):
    return " ".join(w for w in re.findall(r"[a-z0-9&]+", norm(name)) if w not in LEGAL)


def _mentioned(name, S):
    core = _core(name)
    return bool(core) and any(core in norm(s["text"]) for s in S.items)


def _host_matches(name, site):
    words = _core(name).split()
    host = re.sub(r"[^a-z0-9]", "", urlparse(site).netloc.lower())
    return bool(words) and words[0] in host


def _site_ok(name, site, evidence="", strict=False):
    """strict (used for companies not found in the pages read): the address must match the name AND the
    company must be mentioned by the search result or the homepage."""
    if not site:
        return False
    core = _core(name)
    if _host_matches(name, site) and (not strict or core in evidence):
        return True            # a blocked or JavaScript-only site is not a reason to reject
    text, _ = fetch_page(site)
    return len(text) >= 120 and core in norm(text)


def _resolve_site(name):
    hits = web_search(f"{name} official website", 8) or web_search(name, 8)
    first, hosts = None, []
    for h in hits:
        u = urlparse(h["url"])
        if any(b in u.netloc.lower() for b in SKIP_DOMAINS):
            continue
        hosts.append(u.netloc.lower())
        root, ev = f"{u.scheme}://{u.netloc}", norm(h.get("title", "") + " " + h.get("snippet", ""))
        if _host_matches(name, root):
            return root, ev, hosts
        first = first or (root, ev)
    return (first[0], first[1], hosts) if first else (None, "", hosts)


def _guess_sites(name):
    words = _core(name).split()
    stems = ([words[0]] if words else []) + (["".join(words[:2])] if len(words) > 1 else [])
    out = []
    for st in stems:
        st = re.sub(r"[^a-z0-9]", "", st)
        out += [f"https://www.{st}.com", f"https://www.{st}.in", f"https://www.{st}.co.in"]
    return out


def discover(criteria, count=4):
    log(f"Discovering companies for: {criteria}")
    S, seen = Sources(), set()
    for q in _queries(criteria):
        for h in web_search(q, 8):
            host = urlparse(h["url"]).netloc.lower()
            if h["url"] in seen or any(b in host for b in SKIP_DOMAINS) or len(S.items) >= 12:
                continue
            seen.add(h["url"])
            text, date = fetch_page(h["url"])
            S.add(h["url"], text if len(text) >= 200 else f"{h['title']}. {h['snippet']}", date, "web")
    for title, link, date, summ in _news(criteria):
        S.add(link, f"{title}. {summ}", date, "news")
    if not S.items:
        log("  no pages could be read for those criteria (check your internet connection)")
        return []
    log(f"  read {len(S.items)} sources from: " + ", ".join(sorted({urlparse(x['url']).netloc for x in S.items})[:8]))

    want = max(count * 3, 10)
    shape = '[{"name": "company name as written in the source", "website": "official site if shown, else null", ' \
            '"why_fit": "one sentence on why it matches the criteria", "source_id": "S# or null"}]'
    ctx = S.render(agent.CFG["context_chars"] + 4000)
    raw = llm_json(EXTRACT_SYS, f"Criteria: {criteria}\n\nSOURCES:\n{ctx}\n\nReturn up to {want} companies as JSON:\n{shape}", max_tokens=3000)
    if isinstance(raw, dict):
        raw = raw.get("companies", [])
    if not isinstance(raw, list) or not raw:
        log("  the model returned no companies (try again, or use broader criteria)")
        return []
    log(f"  model proposed {len(raw)} candidate(s); verifying")

    contacted = agent.load_contacted()
    existing = {norm(c["name"]) for c in agent.load_companies("companies.txt")} if agent.Path("companies.txt").exists() else set()
    out, names = [], set()
    for r in raw:
        if len(out) >= count:
            break
        if not isinstance(r, dict) or not r.get("name"):
            continue
        name, key = r["name"].strip(), norm(r["name"])
        if key in names:
            continue
        if key in contacted or key in existing:
            log(f"  skipped {name}: already contacted or already in companies.txt")
            continue
        found_in_pages = _mentioned(name, S)
        cands = [(r.get("website"), "")]
        rs, ev, hosts = _resolve_site(name)
        cands.append((rs, ev))
        cands += [(g, "") for g in _guess_sites(name)]
        site = None
        for cand, evid in cands:
            if cand and not cand.startswith("http"):
                cand = "https://" + cand
            if _site_ok(name, cand, evid, strict=not found_in_pages):
                site = f"{urlparse(cand).scheme}://{urlparse(cand).netloc}"
                break
        if not site:
            log(f"  skipped {name}: could not confirm an official website (search returned: {', '.join(hosts[:3]) or 'nothing'})")
            continue
        names.add(key)
        src = S.get(r.get("source_id")) or S.items[0]
        out.append({"name": name, "website": site, "recipient": "", "formal": False,
                    "why": (f"{r.get('why_fit', '')} (source: {src['url']})" if found_in_pages
                                else f"{r.get('why_fit', '')} (suggested by the model, not found in the pages read; check it fits)")})
        log(f"  + {name}  {site}")
    if len(out) < count:
        log(f"  found {len(out)} of {count}; try broader or different criteria for more")
    return out