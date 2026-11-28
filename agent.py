#!/usr/bin/env python3
"""
Cold-email research agent.

Per company:  gather sources -> verify recipient + trigger -> find competitors
              -> propose evidence-backed opportunities -> select 5 -> write
              -> fact-check (second model) -> format-check -> rewrite -> review sheet.

Every factual item must carry a quote that is found word-for-word in a page the
code actually fetched. Unverifiable items are dropped, not trusted.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

import feedparser
import requests
import trafilatura
from dateutil import parser as dparser
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PROFILE = (ROOT / "profile.md").read_text(encoding="utf-8")
CACHE, OUT = ROOT / "cache", ROOT / "output"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (compatible; ResearchAgent/1.0)"}
TODAY = datetime.now(timezone.utc)

# --------------------------------------------------------------------------- #
# LLM layer: Groq + OpenRouter, retries, fallback, robust JSON
# --------------------------------------------------------------------------- #
PROVIDERS = {}
for _n, _k, _m, _b in [
    ("groq", "GROQ_API_KEY", "GROQ_MODEL", "https://api.groq.com/openai/v1"),
    ("openrouter", "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "https://openrouter.ai/api/v1"),
]:
    if os.getenv(_k) and os.getenv(_m):
        PROVIDERS[_n] = (OpenAI(base_url=_b, api_key=os.getenv(_k), timeout=90), os.getenv(_m))


def log(msg):
    print(msg, flush=True)


def llm(system, user, prefer="groq", max_tokens=2000, temperature=0.2, fast=False):
    if not PROVIDERS:
        sys.exit("No API keys found. Copy .env.example to .env and fill it in.")
    order = ([prefer] if prefer in PROVIDERS else []) + [p for p in PROVIDERS if p != prefer]
    for p in order:
        client, model = PROVIDERS[p]
        if p == "groq" and fast and os.getenv("GROQ_FAST_MODEL"):
            model = os.getenv("GROQ_FAST_MODEL")  # separate model = separate free-tier token bucket
        extra = {}
        if p == "groq" and "gpt-oss" in model:
            extra = {"extra_body": {"reasoning_effort": "low"}}  # fewer hidden reasoning tokens
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model=model, max_tokens=max_tokens + (1500 if extra else 0), temperature=temperature,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    **extra,
                )
                out = r.choices[0].message.content or ""
                return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
            except Exception as e:  # rate limits, timeouts, 5xx
                wait = 10 * (attempt + 1)
                hdr = getattr(getattr(e, "response", None), "headers", None)
                if hdr and hdr.get("retry-after"):
                    try:
                        wait = min(float(hdr["retry-after"]) + 1, 90)
                    except ValueError:
                        pass
                log(f"  [{p}] {type(e).__name__}; retrying in {wait:.0f}s")
                time.sleep(wait)
        log(f"  [{p}] unavailable, trying next provider")
    raise RuntimeError("All LLM providers failed")


def parse_json(s):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip(), flags=re.M)
    m = re.search(r"[\[{].*[\]}]", s, re.S)
    if not m:
        raise ValueError("no JSON found")
    return json.loads(m.group(0))


def llm_json(system, user, prefer="groq", max_tokens=2500, fast=False):
    for i in range(2):
        extra = "" if i == 0 else "\n\nYour previous reply was not valid JSON. Return ONLY valid JSON."
        out = llm(system + "\nReturn ONLY valid JSON. No markdown, no commentary.", user + extra, prefer, max_tokens, fast=fast)
        try:
            return parse_json(out)
        except Exception:
            continue
    return None


# --------------------------------------------------------------------------- #
# Source store with exact-quote verification
# --------------------------------------------------------------------------- #
def norm(s):
    s = (s or "").lower()
    s = re.sub(r"[‘’´`]", "'", s)
    s = re.sub(r"[“”]", '"', s)
    s = re.sub(r"[–—]", "-", s)
    return re.sub(r"\s+", " ", s).strip()


class Sources:
    def __init__(self):
        self.items, self._norm = [], {}

    def add(self, url, text, date=None, kind="web"):
        text = (text or "").strip()
        if len(text) < 40 or any(s["url"] == url for s in self.items):
            return None
        sid = f"S{len(self.items) + 1}"
        self.items.append({"id": sid, "url": url, "text": text, "date": iso_date(date), "kind": kind})
        self._norm[sid] = norm(text)
        return sid

    def get(self, sid):
        return next((s for s in self.items if s["id"] == sid), None)

    def urls(self):
        return {s["url"] for s in self.items}

    def quote_ok(self, sid, quote_text):
        q = norm(quote_text)
        return len(q) >= 15 and sid in self._norm and q in self._norm[sid]

    def render(self, budget, kinds=None, prefer=None):
        items = [s for s in self.items if not kinds or s["kind"] in kinds]
        if prefer:
            rx = re.compile(prefer, re.I)
            items.sort(key=lambda s: 0 if rx.search(s["url"]) else 1)
        out, used = [], 0
        for s in items:
            chunk = f"[{s['id']}] {s['kind']} | {s['date'] or 'date unknown'} | {s['url']}\n{s['text'][:CFG['per_source_chars']]}"
            if used + len(chunk) > budget:
                continue
            out.append(chunk)
            used += len(chunk)
        return "\n\n---\n\n".join(out)


def iso_date(d):
    try:
        return dparser.parse(str(d)).strftime("%Y-%m-%d") if d else None
    except Exception:
        return None


def within_days(date_str, days):
    try:
        d = dparser.parse(str(date_str))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return -2 <= (TODAY - d).days <= days
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Collection: official site, sitemap dates, news, search, competitors
# --------------------------------------------------------------------------- #
PAGE_KEYS = ["about", "leadership", "team", "management", "board", "people", "news", "press", "media", "blog",
             "insight", "resource", "case-stud", "customer", "success", "partner", "product", "solution",
             "service", "investor", "event", "webinar"]
COMMON_PATHS = ["/about", "/about-us", "/leadership", "/management", "/team", "/board-of-directors", "/our-people",
                "/newsroom", "/news", "/press", "/media", "/blog", "/insights", "/resources", "/investors"]
BLOCKED_DOMAINS = ["wikipedia", "linkedin", "facebook", "twitter", "x.com", "instagram", "youtube", "crunchbase",
                   "glassdoor", "indeed", "naukri", "zaubacorp", "tofler", "justdial", "bloomberg", "reuters"]


def fetch_page(url):
    f = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".json")
    if f.exists() and time.time() - f.stat().st_mtime < CFG["cache_hours"] * 3600:
        d = json.loads(f.read_text(encoding="utf-8"))
        return d["text"], d["date"]
    text, date = "", None
    try:
        r = requests.get(url, headers=UA, timeout=20)
        if r.ok and "html" in r.headers.get("content-type", "html"):
            text = trafilatura.extract(r.text, include_comments=False) or ""
            md = trafilatura.extract_metadata(r.text)
            date = str(md.date) if md and md.date else None
    except Exception:
        pass
    if len(text) < 300:  # JS-heavy or blocked page: try a reader proxy
        try:
            r = requests.get("https://r.jina.ai/" + url, headers=UA, timeout=30)
            if r.ok:
                text = r.text
        except Exception:
            pass
    text = text[: CFG["stored_page_chars"]]
    f.write_text(json.dumps({"text": text, "date": date}), encoding="utf-8")
    return text, date


_WARNED = set()


def web_search(q, n=6):
    if os.getenv("TAVILY_API_KEY"):
        try:
            resp = requests.post("https://api.tavily.com/search", timeout=30,
                                 headers={"Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}"},
                                 json={"query": q, "max_results": n})
            if resp.status_code == 200:
                res = [{"url": x["url"], "title": x.get("title", ""), "snippet": x.get("content", "")} for x in resp.json().get("results", [])]
                if res:
                    return res
            elif "tavily" not in _WARNED:
                _WARNED.add("tavily")
                log(f"  [search] Tavily returned HTTP {resp.status_code}; check TAVILY_API_KEY. Using DuckDuckGo instead.")
        except Exception as e:
            if "tavily" not in _WARNED:
                _WARNED.add("tavily")
                log(f"  [search] Tavily failed ({type(e).__name__}); using DuckDuckGo instead.")
    try:
        from ddgs import DDGS
        with DDGS() as d:
            return [{"url": x["href"], "title": x.get("title", ""), "snippet": x.get("body", "")} for x in d.text(q, max_results=n)]
    except Exception:
        return []


def google_news(name):
    url = f"https://news.google.com/rss/search?q={quote(chr(34) + name + chr(34))}+when:{CFG['trigger_days']}d&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url)
        return [(e.get("title", ""), e.get("link", ""), e.get("published", ""), re.sub(r"<[^>]+>", " ", e.get("summary", "")))
                for e in feed.entries[:10]]
    except Exception:
        return []


def find_website(name):
    for h in web_search(f"{name} official website", 8):
        host = urlparse(h["url"]).netloc.lower()
        if not any(b in host for b in BLOCKED_DOMAINS):
            return f"{urlparse(h['url']).scheme}://{urlparse(h['url']).netloc}"
    return ""


def discover_pages(site):
    base = site.rstrip("/") + "/"
    found = []
    try:
        html = requests.get(base, headers=UA, timeout=20).text
        host = urlparse(base).netloc.replace("www.", "")
        for h in re.findall(r'href=["\']([^"\'#]+)', html):
            u = urljoin(base, h.split("?")[0])
            if host in urlparse(u).netloc and any(k in u.lower() for k in PAGE_KEYS) \
                    and not re.search(r"\.(pdf|jpe?g|png|zip|webp|svg)$", u, re.I):
                found.append(u)
    except Exception:
        pass
    ordered, seen = [], set()
    for u in [base] + found + [urljoin(base, p) for p in COMMON_PATHS]:
        k = u.rstrip("/")
        if k not in seen:
            seen.add(k)
            ordered.append(u)
    return ordered[: CFG["max_site_pages"] + 6]


def sitemap_rows(site):
    rows = []
    for sm in ["/sitemap.xml", "/sitemap_index.xml"]:
        try:
            x = requests.get(urljoin(site, sm), headers=UA, timeout=15).text
            for loc, mod in re.findall(r"<loc>(.*?)</loc>\s*(?:<lastmod>(.*?)</lastmod>)?", x, re.S):
                if re.search(r"blog|news|insight|press|article|resource|case|webinar|event", loc, re.I):
                    rows.append((mod or "", loc))
        except Exception:
            pass
    rows.sort(reverse=True)
    return [f"{loc} | last modified: {mod or 'n/a'}" for mod, loc in rows[:40]]


def gather(c):
    S, site = Sources(), c["website"]
    pages = discover_pages(site)
    with ThreadPoolExecutor(6) as ex:
        results = list(ex.map(fetch_page, pages))
    count = 0
    for u, (t, d) in zip(pages, results):
        if len(t) >= 120 and count < CFG["max_site_pages"]:
            S.add(u, t, d, "official")
            count += 1
    sm = sitemap_rows(site)
    if sm:
        S.add(site.rstrip("/") + "/sitemap.xml", "Sitemap entries (url | last modified):\n" + "\n".join(sm), None, "official")
    for title, link, date, summ in google_news(c["name"]):
        S.add(link, f"{title}. {summ}", date, "news")
    domain = urlparse(site).netloc
    urls = []
    for q in [f'"{c["name"]}" CEO OR founder OR "managing director" OR chairman',
              f'"{c["name"]}" interview OR launch OR partnership OR expansion {TODAY.year}',
              f"site:{domain} news OR press OR announcement"]:
        urls += [h["url"] for h in web_search(q, 5)[:4]]
    urls = [u for u in dict.fromkeys(urls) if u not in S.urls()][:10]
    with ThreadPoolExecutor(5) as ex:
        for u, (t, d) in zip(urls, ex.map(fetch_page, urls)):
            S.add(u, t, d, "web")
    log(f"  gathered {len(S.items)} sources")
    return S


# --------------------------------------------------------------------------- #
# Stage prompts
# --------------------------------------------------------------------------- #
RULES = ("You are a meticulous research analyst. Use ONLY the numbered sources provided. "
         "Every item needs a source_id and a quote copied EXACTLY, word for word, from that source "
         "(15-200 characters, no ellipses, no paraphrase). If something is unknown, use null. "
         "Never guess names, titles, dates, products, results or competitor capabilities.")

FACTS_SHAPE = """{
 "company_type": "technology|services|manufacturer|financial_services|property|group|healthcare|other",
 "what_they_do": "one sentence",
 "customer_segments": ["..."], "markets": ["..."], "routes_to_market": ["..."],
 "recipient": {"name": "...", "role": "...", "source_id": "S#", "quote": "exact text naming this person in this role"} or null,
 "trigger": {"description": "...", "date": "YYYY-MM-DD", "source_id": "S#", "quote": "exact text"} or null,
 "observations": [{"text": "verified company-specific observation", "source_id": "S#", "quote": "exact text"}]
}"""

OPP_SHAPE = """[{
 "title": "specific heading stating the opportunity",
 "basis": "existing_strength|verified_absence|competitor_comparison|market_observation",
 "evidence": [{"source_id": "S#", "quote": "exact text"}],
 "checked_urls": ["only for verified_absence: the source URLs you inspected"],
 "action": "concrete initiative I would lead",
 "example": "a named campaign or asset if it clarifies the idea, else null",
 "purpose": "intended commercial purpose",
 "extends_existing": "if the company already does something similar, the meaningful extension; else null"
}]"""

OPP_SYS = RULES + """
Identify up to 15 distinct, evidence-backed marketing opportunities for this company, fitted to its type
and buyers. Prefer ideas a CEO would care about: category or brand development, buying-moment campaigns,
partner or distributor programmes, original research, communities, pilots and first engagements, financial
buying cases, customer evidence. Website fixes are fine only when commercially significant.
Rules: no vague advice ('create more content', 'improve digital marketing'); do not repeat one idea in
different words; do not recommend what the company already does without a meaningful extension.
Use basis 'verified_absence' ONLY if the relevant pages are in the sources and you list them in checked_urls;
never infer inactivity from one old article or from an inaccessible page. Do not invent weak points."""

SELECT_SYS = ("You select marketing ideas for a CEO-level outreach email. Choose the strongest distinct ideas, "
              "with different underlying propositions and a mix of scopes. Not all SEO, blogs or website fixes. "
              "Prefer ideas with strong evidence and clear commercial purpose.")

WRITE_SYS_TAIL = """
Use ONLY the facts in the VERIFIED FACT LEDGER. Do not add any other claim about the company, its competitors
or its market. Proposed initiatives are mine, not the company's; say so plainly. Output exactly:
SUBJECT: <subject line>
BODY:
<greeting, opening, transition, bullets, closing, sign-off>"""

CLAIM_SYS = ("You are a strict fact-checker. List every factual statement in the email about the company, its "
             "competitors, its market or the recipient. Exclude proposed initiatives, intended outcomes and "
             "the sender's credentials. For each give the single ledger entry whose quote directly supports it. "
             "supported is true ONLY if that quote directly supports the whole claim.")


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def extract_facts(c, S, warnings):
    since = (TODAY - timedelta(days=CFG["trigger_days"])).strftime("%Y-%m-%d")
    ctx = S.render(CFG["context_chars"], prefer=r"leader|about|team|manage|board|people|news|press|media|ceo|founder")
    user = (f"Company: {c['name']}\nWebsite: {c['website']}\n"
            f"Recipient supplied by user (may be wrong or outdated): {c['recipient'] or 'none'}\n"
            f"Today: {TODAY:%Y-%m-%d}. A trigger must be dated on or after {since}; it should be an official or "
            f"reputable source about a launch, partnership, expansion, results, interview, event or leadership post.\n"
            f"Recipient: CEO, Managing Director, Founder or Chairman as shown in the sources.\n\n"
            f"SOURCES:\n{ctx}\n\nReturn JSON of this shape:\n{FACTS_SHAPE}")
    d = llm_json(RULES, user)
    if not isinstance(d, dict):
        d = {}
    d["observations"] = [o for o in (d.get("observations") or [])
                         if isinstance(o, dict) and S.quote_ok(o.get("source_id"), o.get("quote"))]
    # recipient
    r, ok = d.get("recipient"), False
    if isinstance(r, dict) and r.get("name") and S.quote_ok(r.get("source_id"), r.get("quote")):
        ok = norm(r["name"]).split()[-1] in norm(r["quote"])
    if ok:
        d["recipient_status"] = "verified in sources"
        if c["recipient"] and norm(c["recipient"]).split()[-1] not in norm(r["name"]):
            warnings.append(f"Sources show {r['name']} ({r.get('role')}) but you supplied '{c['recipient']}'. Check who is current.")
    elif c["recipient"]:
        d["recipient"] = {"name": c["recipient"], "role": "role not confirmed"}
        d["recipient_status"] = "UNVERIFIED (supplied by you)"
    else:
        d["recipient"] = None
        d["recipient_status"] = "NOT FOUND - confirm before sending"
    # trigger: quote must verify AND the source date must fall in the window
    t, d["trigger"] = d.get("trigger"), None
    if isinstance(t, dict) and S.quote_ok(t.get("source_id"), t.get("quote")):
        src = S.get(t["source_id"])
        when = src["date"] or t.get("date")
        if within_days(when, CFG["trigger_days"]):
            t["date"] = str(when)[:10]
            t["date_source"] = "page/feed date" if src["date"] else "stated by model - confirm"
            d["trigger"] = t
        else:
            warnings.append(f"A possible trigger was found but its date ({when}) is outside {CFG['trigger_days']} days or unverifiable; not used.")
    if not d["trigger"]:
        warnings.append("No verified trigger in the last 60 days; the email opens with a verified observation instead.")
    return d


def find_competitors(c, facts, S):
    hits = web_search(f"{c['name']} competitors alternatives", 8) + web_search(f"{(facts.get('what_they_do') or '')[:90]} top companies", 6)
    snip = "\n".join(f"- {h['title']} | {h['url']} | {h['snippet'][:200]}" for h in hits)
    d = llm_json("Name up to four genuine direct competitors of the company, using the search results. "
                 "Each needs its official website. Do not include the company itself, directories or media sites.",
                 f"Company: {c['name']} ({c['website']})\nWhat it does: {facts.get('what_they_do')}\n"
                 f"Segments: {facts.get('customer_segments')}\nMarkets: {facts.get('markets')}\n\nSEARCH RESULTS:\n{snip}\n\n"
                 'Return JSON: [{"name": "...", "website": "https://..."}]', max_tokens=600, fast=True)
    if isinstance(d, dict):
        d = d.get("competitors", [])
    names = []
    for comp in (d or [])[:4]:
        try:
            site = comp["website"]
            if not site.startswith("http"):
                site = "https://" + site
            t, dt = fetch_page(site)
            if not S.add(site, t, dt, "competitor"):
                continue
            names.append(comp["name"])
            dom = urlparse(site).netloc
            for h in web_search(f"site:{dom} blog OR resources OR webinar OR case study", 3):
                if h["url"].rstrip("/") != site.rstrip("/"):
                    t2, d2 = fetch_page(h["url"])
                    S.add(h["url"], t2, d2, "competitor")
                    break
        except Exception:
            continue
    log(f"  competitors inspected: {', '.join(names) or 'none'}")
    return names


def propose_opportunities(c, facts, S):
    budget = CFG["context_chars"]
    ctx = (S.render(int(budget * 0.65), kinds={"official", "news", "web"}, prefer=r"product|solution|service|blog|resource|case|customer|partner|news") +
           "\n\n=== COMPETITOR PAGES ===\n" + S.render(int(budget * 0.35), kinds={"competitor"}))
    summary = {k: facts.get(k) for k in ["company_type", "what_they_do", "customer_segments", "markets", "routes_to_market"]}
    d = llm_json(OPP_SYS, f"Company: {c['name']}\nProfile: {json.dumps(summary)}\n\nSOURCES:\n{ctx}\n\nReturn JSON:\n{OPP_SHAPE}", max_tokens=3500)
    good, dropped = [], 0
    for o in (d if isinstance(d, list) else [])[:15]:
        if not isinstance(o, dict):
            continue
        ev = [e for e in (o.get("evidence") or []) if isinstance(e, dict) and S.quote_ok(e.get("source_id"), e.get("quote"))]
        if not ev:
            dropped += 1
            continue
        if o.get("basis") == "verified_absence":
            chk = o.get("checked_urls") or []
            if len(chk) < 2 or not all(u in S.urls() for u in chk):
                dropped += 1
                continue
        o["evidence"] = ev
        o["id"] = f"O{len(good) + 1}"
        good.append(o)
    log(f"  {len(good)} verified opportunities ({dropped} dropped for weak evidence)")
    return good


def select_ideas(c, facts, opps, warnings):
    want = 5
    if len(opps) < want:
        warnings.append(f"Only {len(opps)} opportunities passed verification; the email has fewer than five bullets. Consider adding a website or recipient hint and re-running.")
    if len(opps) <= want:
        return opps
    brief = [{"id": o["id"], "title": o["title"], "basis": o["basis"], "action": o["action"], "purpose": o["purpose"]} for o in opps]
    d = llm_json(SELECT_SYS, f"Company type: {facts.get('company_type')}\nWhat it does: {facts.get('what_they_do')}\n"
                 f"Candidates:\n{json.dumps(brief)}\n\nReturn JSON: {{\"selected\": [\"O#\", ...exactly {want} ids]}}", max_tokens=400, fast=True)
    ids = [i for i in (d.get("selected") if isinstance(d, dict) else []) if any(o["id"] == i for o in opps)]
    ids = list(dict.fromkeys(ids))
    for o in opps:  # pad if the model returned too few
        if len(ids) >= want:
            break
        if o["id"] not in ids:
            ids.append(o["id"])
    return [o for i in ids[:want] for o in opps if o["id"] == i]


def build_ledger(facts, chosen, S):
    ledger = []

    def add(kind, text, sid, q):
        src = S.get(sid)
        ledger.append({"id": f"L{len(ledger) + 1}", "kind": kind, "text": text, "quote": q, "url": src["url"], "date": src["date"]})
        return ledger[-1]["id"]

    r = facts.get("recipient")
    if r and facts["recipient_status"].startswith("verified"):
        add("recipient", f"{r['name']}, {r.get('role')}", r["source_id"], r["quote"])
    t = facts.get("trigger")
    if t:
        add("recent development", t["description"], t["source_id"], t["quote"])
    for o in facts["observations"]:
        add("company observation", o["text"], o["source_id"], o["quote"])
    for o in chosen:
        o["ledger_ids"] = [add(f"evidence for {o['id']}", o["title"], e["source_id"], e["quote"]) for e in o["evidence"]]
    return ledger


def first_name(full):
    toks = [t for t in (full or "").split() if t.lower().strip(".") not in {"mr", "ms", "mrs", "dr", "shri", "smt", "prof", "sir"}]
    return toks[0] if toks else "there"


def parse_email(out):
    m = re.search(r"SUBJECT:\s*(.+?)\s*\n+\s*BODY:\s*\n?(.*)", out, re.S)
    if not m:
        raise ValueError("Output not in SUBJECT/BODY format")
    return m.group(1).strip(), m.group(2).strip()


def enforce(body, greeting):
    lines = body.splitlines()
    if lines and re.match(r"\s*(hi|dear|hello)\b", lines[0], re.I):
        lines = lines[1:]
    body = greeting + "\n\n" + "\n".join(lines).strip()
    body = re.split(r"\n\s*best regards", body, flags=re.I)[0].rstrip()
    return body + "\n\n" + CFG["sign_off"]


def format_issues(subject, body, n_bullets):
    issues = []
    core = body.replace(CFG["sign_off"], "")
    words = len(core.split())
    if not CFG["min_words"] <= words <= CFG["max_words"]:
        issues.append(f"Word count is {words}; target {CFG['min_words']}-{CFG['max_words']}.")
    if len(re.findall(r"^\s*[-•*]\s+\*\*", body, re.M)) != n_bullets:
        issues.append(f"Needs exactly {n_bullets} bullets, each starting '- **Heading.**'.")
    if not re.match(CFG["subject_regex"], subject):
        issues.append("Subject does not match the required format exactly.")
    for b in CFG["banned_phrases"]:
        if b in body.lower():
            issues.append(f"Contains banned phrase: '{b}'.")
    if not any(m in body.lower() for m in CFG["closing_markers"]):
        issues.append("Closing invitation is missing or not in the required form.")
    stray = [x for x in re.findall(r"\[[^\]]{2,}\]", body) if "CONFIRM" not in x]
    if stray:
        issues.append(f"Unresolved placeholder: {stray[0]}")
    return issues


ABSENCE_RX = re.compile(r"\b(doesn't|does not|don't|do not|no |lacks?|missing|without|hasn't|has not|not yet)\b.{0,50}"
                        r"\b(blog|resource|webinar|case stud|campaign|content|page|programme|program)", re.I)


def check_claims(body, ledger):
    led = "\n".join(f"{l['id']} | {l['quote']}" for l in ledger)
    d = llm_json(CLAIM_SYS, f"EMAIL:\n{body}\n\nLEDGER (id | verified quote):\n{led}\n\n"
                 'Return JSON: [{"claim": "...", "ledger_id": "L#" or null, "supported": true|false, "reason": "short"}]',
                 prefer="openrouter", max_tokens=1800)
    claims = [x for x in (d if isinstance(d, list) else []) if isinstance(x, dict)]
    ids = {l["id"] for l in ledger}
    for x in claims:
        x["ok"] = x.get("supported") is True and x.get("ledger_id") in ids
    return claims


def write_and_check(c, facts, chosen, ledger, warnings):
    r = facts.get("recipient")
    rname = r["name"] if r else "[CONFIRM RECIPIENT NAME]"
    greeting = CFG["greeting_formal"] if c["formal"] else CFG["greeting_casual"].format(first=first_name(r["name"]) if r else "[CONFIRM NAME]")
    led_txt = "\n".join(f"{l['id']} | {l['kind']} | {l['text']} | source quote: \"{l['quote']}\"" for l in ledger)
    ideas = "\n\n".join(f"IDEA {i}: {o['title']}\n basis: {o['basis']}\n action: {o['action']}\n example: {o.get('example')}\n"
                        f" purpose: {o['purpose']}\n extends existing: {o.get('extends_existing')}\n ledger entries: {', '.join(o['ledger_ids'])}"
                        for i, o in enumerate(chosen, 1))
    trig = "A verified recent development is in the ledger; use it in the opening." if facts.get("trigger") else \
        "No verified recent trigger. Open with a verified company observation from the ledger."
    user = (f"Company: {c['name']} (type: {facts.get('company_type')})\nRecipient: {rname}, {r.get('role') if r else ''}\n"
            f"Greeting (use exactly): {greeting}\nSubject template (fill {{recipient}} and choose {{positioning}} from "
            f"{CFG['positioning_options']}): {CFG['subject_template']}\n{trig}\n"
            f"Formal tone: {'yes, use the formal closing' if c['formal'] else 'no, use the default closing'}\n"
            f"Sign-off (use exactly):\n{CFG['sign_off']}\n\nVERIFIED FACT LEDGER:\n{led_txt}\n\n"
            f"IDEAS (write exactly {len(chosen)} bullets, one per idea, in this order):\n{ideas}\n\n"
            f"Target 260-310 words from greeting to just before the sign-off.")
    system = PROFILE + WRITE_SYS_TAIL
    out, subject, body, claims, issues, flagged = llm(system, user, max_tokens=1600, temperature=0.4), "", "", [], [], []
    for attempt in range(CFG["max_rewrites"] + 1):
        try:
            subject, body = parse_email(out)
            body = enforce(body, greeting)
            issues = format_issues(subject, body, len(chosen))
            claims = check_claims(body, ledger)
            flagged = [x for x in claims if not x["ok"]]
        except ValueError as e:
            issues, flagged = [str(e)], []
        if not issues and not flagged:
            break
        if attempt == CFG["max_rewrites"]:
            break
        log(f"  rewrite {attempt + 1}: {len(issues)} format issue(s), {len(flagged)} unsupported claim(s)")
        fix = "\n".join(["- " + i for i in issues] + [f"- Remove or rewrite this unsupported claim: \"{x.get('claim')}\"" for x in flagged])
        out = llm(system, f"{user}\n\nCURRENT DRAFT:\nSUBJECT: {subject}\nBODY:\n{body}\n\nFix ONLY these issues and keep everything else:\n{fix}",
                  max_tokens=1600, temperature=0.3)
    for m in ABSENCE_RX.finditer(body):
        warnings.append(f"Absence-style wording to double-check by hand: \"{m.group(0)}...\"")
    return subject, body, claims, issues, flagged


# --------------------------------------------------------------------------- #
# Orchestration and output
# --------------------------------------------------------------------------- #
def render_company(c, facts, subject, body, claims, issues, flagged, warnings, S):
    r = facts.get("recipient")
    status = "READY FOR YOUR REVIEW" if not issues and not flagged else "NEEDS EDITING (see below)"
    lines = [f"## {c['name']}", "",
             f"**Recipient:** {r['name'] + ' - ' + str(r.get('role')) if r else 'not found'}  ",
             f"**Recipient status:** {facts['recipient_status']}  ", f"**Pipeline status:** {status}  ",
             (f"**Why selected:** {c['why']}  " if c.get("why") else ""), "",
             f"**Subject:** {subject}", "", body, "", "---", "", "### Research notes - not part of the email", ""]
    used = [x for x in claims if x["ok"]]
    if used:
        led = {x.get("ledger_id") for x in used}
        for l in facts["_ledger"]:
            if l["id"] in led:
                lines.append(f"- {l['kind']}: {l['text']} - [{l['date'] or 'date unknown'}] {l['url']}")
    else:
        lines.append("- No claims could be mapped to the evidence ledger; review every statement by hand.")
    lines += ["", "### Review checklist (internal)", ""]
    for i in issues:
        lines.append(f"- FIX: {i}")
    for x in flagged:
        lines.append(f"- UNSUPPORTED: \"{x.get('claim')}\" ({x.get('reason')})")
    for w in warnings:
        lines.append(f"- CHECK: {w}")
    lines += ["- Confirm the recipient's name and role on the company's official site.",
              "- Open the trigger link and confirm its date.",
              "- Read each bullet and ask: does the company genuinely not do this already?", "",
              "<details><summary>All sources read</summary>", ""]
    lines += [f"- {s['id']} ({s['kind']}, {s['date'] or 'no date'}): {s['url']}" for s in S.items]
    lines += ["", "</details>", "", "=" * 70, ""]
    return "\n".join(lines)


def process(c):
    slug = re.sub(r"[^a-z0-9]+", "-", c["name"].lower()).strip("-")[:50] or "company"
    log(f"\n=== {c['name']} ===")
    warnings = []
    try:
        if not c["website"]:
            c["website"] = find_website(c["name"])
            if not c["website"]:
                raise RuntimeError("Could not identify the official website. Add it to companies.txt.")
            warnings.append(f"Website was auto-detected ({c['website']}). Confirm it is the right company.")
        S = gather(c)
        if not S.items:
            raise RuntimeError("No readable pages were fetched. Check your connection or add a website.")
        facts = extract_facts(c, S, warnings)
        log(f"  recipient: {facts['recipient_status']}; trigger: {'yes' if facts['trigger'] else 'none'}; type: {facts.get('company_type')}")
        find_competitors(c, facts, S)
        opps = propose_opportunities(c, facts, S)
        chosen = select_ideas(c, facts, opps, warnings)
        if not chosen:
            raise RuntimeError("No evidence-backed opportunities were found. Try adding a website and recipient.")
        facts["_ledger"] = ledger = build_ledger(facts, chosen, S)
        subject, body, claims, issues, flagged = write_and_check(c, facts, chosen, ledger, warnings)
        text = render_company(c, facts, subject, body, claims, issues, flagged, warnings, S)
        d = OUT / slug
        d.mkdir(exist_ok=True)
        (d / "email.md").write_text(text, encoding="utf-8")
        (d / "debug.json").write_text(json.dumps({"facts": facts, "opportunities": opps, "chosen": [o["id"] for o in chosen], "claims": claims}, indent=2, default=str), encoding="utf-8")
        log(f"  done: {'ready' if not issues and not flagged else 'needs editing'}")
        log_contacted(c)
        return text
    except Exception as e:
        log(f"  FAILED: {e}")
        return f"## {c['name']}\n\nFAILED: {e}\n\n{'=' * 70}\n"


def load_contacted():
    f = ROOT / "contacted.txt"
    if not f.exists():
        return set()
    return {norm(l.split("|")[1]) for l in f.read_text(encoding="utf-8").splitlines() if l.count("|") >= 1}


def log_contacted(c):
    with open(ROOT / "contacted.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d} | {c['name']} | {c['website']}\n")


def load_companies(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = [x.strip() for x in line.split("|")] + ["", "", ""]
        site = p[1] if not p[1] or p[1].startswith("http") else "https://" + p[1]
        rows.append({"name": p[0], "website": site, "recipient": p[2], "formal": p[3].lower().startswith("formal")})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("companies", nargs="?", default="companies.txt")
    ap.add_argument("--workers", type=int, default=CFG["workers"])
    ap.add_argument("--fresh", action="store_true", help="clear the page cache first")
    ap.add_argument("--discover", metavar="CRITERIA", help='find companies instead of reading a list, e.g. "private hospital groups in South India"')
    ap.add_argument("--count", type=int, default=4, help="how many companies to discover (default 4)")
    ap.add_argument("--discover-only", action="store_true", help="only list the discovered companies, do not write emails")
    a = ap.parse_args()
    if a.fresh:
        for f in CACHE.glob("*.json"):
            f.unlink()
    if a.discover:
        import discover
        companies = discover.discover(a.discover, a.count)
        if not companies:
            sys.exit("No companies discovered. Try different or broader criteria.")
        Path("discovered.txt").write_text("\n".join(f"{c['name']} | {c['website']}" for c in companies), encoding="utf-8")
        log("Saved the list to discovered.txt")
        if a.discover_only:
            return
    else:
        companies = load_companies(a.companies)
        if not companies:
            sys.exit("No companies found in " + a.companies)
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(process, companies))
    out = OUT / f"emails_{datetime.now():%Y%m%d_%H%M}.md"
    out.write_text("\n".join(results), encoding="utf-8")
    log(f"\nDone. Open {out}")


if __name__ == "__main__":
    main()