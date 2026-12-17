"""
STEP 1a - Collect the data from Wikipedia.

Creates:
  data/pdfs/<year>_FIFA_World_Cup.pdf      -> unstructured text (one PDF per tournament)
  data/sheet/world_cup_results.csv          -> structured table (upload it to Google Sheets)

Run:  python scrape.py
"""
import io
import re
import time

import pandas as pd
import requests
from fontTools.ttLib import TTFont
from fpdf import FPDF

import config

HEADERS = {"User-Agent": config.USER_AGENT}
WIKI_API = "https://en.wikipedia.org/w/api.php"
FONT_REGULAR = r"C:\Windows\Fonts\arial.ttf"
FONT_BOLD = r"C:\Windows\Fonts\arialbd.ttf"

# Sections at the end of an article that only contain links / references.
END_SECTIONS = ("See also", "Notes", "References", "Footnotes", "Citations",
                "Bibliography", "Further reading", "External links")


# ---------------------------------------------------------------- articles
def get_article_text(title: str) -> str:
    """Download the plain text of a Wikipedia article."""
    params = {"action": "query", "prop": "extracts", "explaintext": 1,
              "titles": title, "format": "json", "redirects": 1}
    for attempt in range(5):   # Wikipedia sometimes rate-limits: wait and try again
        response = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=30)
        if response.ok and response.text.startswith("{"):
            break
        wait = 5 * (attempt + 1)
        print(f"    Wikipedia answered {response.status_code}, retrying in {wait}s ...")
        time.sleep(wait)
    data = response.json()
    page = next(iter(data["query"]["pages"].values()))
    text = page.get("extract", "")

    # Cut the article at the first "== References ==" style section.
    for name in END_SECTIONS:
        match = re.search(rf"\n==+\s*{re.escape(name)}\s*==+", text)
        if match:
            text = text[: match.start()]
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class ArticlePDF(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("Arial", "", FONT_REGULAR)
        self.add_font("Arial", "B", FONT_BOLD)
        self.set_auto_page_break(auto=True, margin=15)
        # Characters the font can draw (others, e.g. Chinese/Korean, are dropped).
        self.supported = set(TTFont(FONT_REGULAR).getBestCmap())

    def clean(self, text: str) -> str:
        return "".join(ch for ch in text if ch == "\n" or ord(ch) in self.supported)


def save_pdf(title: str, text: str, path) -> None:
    """Write an article to a PDF. Wikipedia '== Heading ==' lines become bold headings."""
    pdf = ArticlePDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 18)
    pdf.multi_cell(0, 10, pdf.clean(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 9)
    url = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
    pdf.multi_cell(0, 5, f"Source: {url}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        heading = re.fullmatch(r"(=+)\s*(.*?)\s*=+", block)
        if heading:
            level = len(heading.group(1))
            pdf.ln(2)
            pdf.set_font("Arial", "B", 14 if level <= 2 else 12)
            pdf.multi_cell(0, 7, pdf.clean(heading.group(2)), new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Arial", "", 11)
            pdf.multi_cell(0, 6, pdf.clean(block), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
    pdf.output(str(path))


# ---------------------------------------------------------------- table
def read_wiki_tables(page: str) -> list[pd.DataFrame]:
    html = requests.get(f"https://en.wikipedia.org/wiki/{page}", headers=HEADERS, timeout=30).text
    return pd.read_html(io.StringIO(html))


def strip_notes(value) -> str:
    """Remove footnote marks like [12] or [a] and tidy spaces."""
    text = re.sub(r"\[[^\]]*\]", "", str(value))
    return text.replace("\xa0", " ").strip()


def build_results_table() -> pd.DataFrame:
    # 1) Finals: year, winner, score, runner-up, venue, city, attendance
    finals = next(t for t in read_wiki_tables("List_of_FIFA_World_Cup_finals")
                  if {"Year", "Winners", "Score", "Runners-up"} <= set(t.columns))
    finals = finals.drop(columns=[c for c in finals.columns if c.startswith("Ref")])
    finals = finals.map(strip_notes)

    def final_note(score: str) -> str:
        if "*" in score:
            return "won on a penalty shoot-out"
        if "†" in score:
            return "after extra time"
        return "normal time"

    finals["Final result"] = finals["Score"].map(final_note)
    finals["Score"] = finals["Score"].str.replace(r"[*†]", "", regex=True).str.strip()

    # 2) Top scorers (Golden Boot table has one row per tournament)
    tables = read_wiki_tables("FIFA_World_Cup_Golden_Boot")
    boot = next(t for t in tables if isinstance(t.columns, pd.MultiIndex) and len(t.columns) == 7)
    boot.columns = ["World Cup", "Top scorer", "Goals", "c3", "c4", "c5", "c6"]
    boot = boot[boot["World Cup"].astype(str).str.match(r"^\d{4}\s")]   # drop sub-header rows
    boot = boot.map(strip_notes)
    boot["Year"] = boot["World Cup"].str[:4]
    boot["Host"] = boot["World Cup"].str[5:].str.strip()
    boot["Top scorer"] = boot["Top scorer"].str.replace(r"\s{2,}", ", ", regex=True)
    boot = boot[["Year", "Host", "Top scorer", "Goals"]].rename(columns={"Goals": "Top scorer goals"})

    table = finals.merge(boot, on="Year", how="left")
    return table[["Year", "Host", "Winners", "Score", "Runners-up", "Final result",
                  "Venue", "Location", "Attendance", "Top scorer", "Top scorer goals"]]


# ---------------------------------------------------------------- main
def main():
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    config.SHEET_CSV.parent.mkdir(parents=True, exist_ok=True)

    print("Scraping the results table ...")
    table = build_results_table()
    table.to_csv(config.SHEET_CSV, index=False, encoding="utf-8-sig")
    print(f"  saved {len(table)} rows -> {config.SHEET_CSV}")

    print("Scraping tournament articles ...")
    for year in config.WORLD_CUP_YEARS:
        title = f"{year} FIFA World Cup"
        path = config.PDF_DIR / f"{year}_FIFA_World_Cup.pdf"
        if path.exists():
            print(f"  {title}: already saved, skipped")
            continue
        text = get_article_text(title)
        save_pdf(title, text, path)
        print(f"  {title}: {len(text):,} characters -> {path.name}")
        time.sleep(0.5)   # be polite to Wikipedia

    print("Done.")


if __name__ == "__main__":
    main()
