# Outreach Agent

Researches any list of companies and drafts one cold email per company in your voice.
Free to run: Groq + OpenRouter for the models, free tools for search and page reading.

## Setup (10 minutes)
1. Install Python 3.10+ and run: `pip install -r requirements.txt`
2. Copy `.env.example` to `.env`. Add your Groq key (console.groq.com) and OpenRouter key (openrouter.ai).
   Check the model names in `.env` against each provider's current model list (names change often).
3. Optional: add a free Tavily key for more reliable search.
4. Edit `companies.txt`, one company per line: `Company | website | recipient | formal`.
   Only the name is required. Add `formal` as the fourth field for a "Dear Sir," email.
5. Run: `python agent.py` (or `python agent.py other_list.txt --workers 1`).
   Output: `output/emails_<date>.md` (all companies) and `output/<company>/` (one folder each, with a debug file).

## What the pipeline does for each company
1. **Collect**: official site pages (found from the homepage's own links), sitemap dates, Google News (last 60 days), targeted web search.
2. **Verify the recipient**: must have an exact quote in a fetched page. Otherwise the email shows `[CONFIRM NAME]`.
3. **Verify the trigger**: exact quote plus a page/feed date inside 60 days. Otherwise the email opens with a verified observation.
4. **Competitors**: finds four, reads their homepages and one resource page each.
5. **Opportunities**: up to 15 candidates. Any without a verifiable evidence quote are dropped. "Missing content" ideas survive only if the pages checked were really fetched.
6. **Select five** distinct ideas, then **write** in your voice from a verified fact ledger only.
7. **Fact-check** with the other model: every claim must map to a ledger quote.
8. **Format-check in code** (word count, bullets, subject, banned phrases, closing) and rewrite up to twice.
9. **Review sheet**: research notes with dated links, flags and a checklist.

## Your 2-minute review per email
- Pipeline status says READY or NEEDS EDITING; fix every FIX / UNSUPPORTED line.
- Confirm the recipient on the company's official site (the most common failure).
- Open the trigger link and check its date.
- Ask of each bullet: does the company really not do this already?
- Read it aloud once. If it sounds generic, trim or drop that bullet.

## Customising
- **Voice and rules**: edit `profile.md`.
- **Subject format, sign-off, word range, banned phrases**: edit `config.json` (change the subject template and regex together).
- **For another sender or purpose**: change those two files only. The engine is generic.

## Known limits (be aware)
- Some sites block automated fetching or load content with JavaScript. A blocked page is never treated as a marketing gap.
- Free-model quality varies. Wrong or thin output is caught by the checks above, but human review is essential.
- Free tiers rate-limit. The agent retries and switches provider automatically; keep `--workers` at 1 or 2.
- Respect each website's terms and send emails responsibly (honest sender details, easy opt-out for repeat outreach, local rules such as India's DPDP Act).
