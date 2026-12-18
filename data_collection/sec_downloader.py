"""
Optional SEC EDGAR 10-K Filings Metadata Downloader.

Fetches recent 10-K filing metadata from the official SEC EDGAR submissions API
for the configured tickers and saves a JSON summary in data/sec_filings/.
"""

import json
import os
import sys
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import SEC_DATA_DIR, DEFAULT_TICKERS

# Standard SEC EDGAR CIK lookup for default tickers
TICKER_CIK_MAP = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "TSLA": "0001318605",
}


class SECDownloader:
    """Downloads recent 10-K filing metadata from SEC EDGAR."""

    BASE_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

    def __init__(self, user_agent="AIFinancialPlatform/1.0 (student@university.edu)", output_dir=None):
        self.headers = {"User-Agent": user_agent}
        self.output_dir = output_dir or SEC_DATA_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def fetch_10k_metadata(self, ticker, limit=3):
        """Fetch recent 10-K filing entries for a ticker."""
        ticker = ticker.upper()
        cik = TICKER_CIK_MAP.get(ticker)
        if not cik:
            raise ValueError(f"CIK not mapped for ticker: {ticker}")

        url = self.BASE_URL.format(cik=cik)
        resp = requests.get(url, headers=self.headers, timeout=15)
        resp.raise_for_status()
        payload = resp.json()

        recent = payload.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        filings = []
        for form, fdate, acc, doc in zip(forms, dates, accessions, primary_docs):
            if form == "10-K":
                acc_clean = acc.replace("-", "")
                filings.append(
                    {
                        "ticker": ticker,
                        "cik": cik,
                        "form": form,
                        "filing_date": fdate,
                        "accession_number": acc,
                        "document_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_clean}/{doc}",
                    }
                )
                if len(filings) >= limit:
                    break
        return filings

    def download_all(self, tickers=None, limit=3):
        """Download 10-K metadata for all requested tickers and persist to JSON."""
        tickers = tickers or DEFAULT_TICKERS
        results = {}
        for ticker in tickers:
            try:
                filings = self.fetch_10k_metadata(ticker, limit=limit)
                results[ticker] = filings
                out_path = os.path.join(self.output_dir, f"{ticker}_10k_filings.json")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(filings, f, indent=2)
                print(f"  ✅ Saved {len(filings)} 10-K metadata entries for {ticker}")
            except Exception as exc:
                print(f"  ⚠️  Could not fetch SEC filings for {ticker}: {exc}")
        return results


if __name__ == "__main__":
    downloader = SECDownloader()
    downloader.download_all()
