"""Optional SEC filing helper. Requires a descriptive SEC-compliant User-Agent."""
from pathlib import Path
import requests

def download_company_facts(cik: str, output_dir="data/sec"):
    cik = str(cik).zfill(10)
    user_agent = "Student Financial Analysis Project contact: student@example.com"
    response = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                            headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    path = Path(output_dir); path.mkdir(parents=True, exist_ok=True)
    target = path / f"CIK{cik}_companyfacts.json"
    target.write_text(response.text, encoding="utf-8")
    return target
