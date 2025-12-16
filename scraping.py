import glob
import os
from typing import Optional

import pandas as pd
import requests

API_URL = "https://rag.midory.id/api/v1/nlp/conversations"


def _get_question(item: dict) -> Optional[str]:
    """
    Ambil ORIGINAL question kalau ada.
    Kalau field itu kosong/missing -> return None (biar di CSV memang kosong).
    """
    q = item.get("result_log_original_question", None)

    # jangan ubah None jadi "nan"
    if q is None:
        return None

    if isinstance(q, str):
        q = q.strip()
        return q if q else None

    # tipe aneh -> stringify
    q = str(q).strip()
    return q if q else None


def fetch_and_save_conversations_pages(
    output_dir: str = "conversations",
    page_size: int = 100,
    api_token: Optional[str] = None,
) -> int:
    """
    Scrape paginated conversations.
    - Hanya simpan ORIGINAL question (result_log_original_question)
    - Kalau null di API -> tetap kosong di CSV
    """
    print("=== RUNNING SCRAPER (original_question only) ===")
    os.makedirs(output_dir, exist_ok=True)

    headers = {}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"

    page_num = 1
    total_saved = 0
    total_null_questions = 0

    while True:
        params = {"page_size": page_size, "page_num": page_num}
        resp = requests.get(API_URL, params=params, headers=headers, timeout=60)

        print(f"Fetching page {page_num} → status {resp.status_code}")
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to fetch page {page_num}: {resp.status_code} - {resp.text}")

        data = resp.json()
        conversations = data.get("data") or []

        if not conversations:
            print(f"No more data at page {page_num}. Stopping.")
            break

        first = conversations[0]
        print(
            "Sample first item:",
            "id =", first.get("id"),
            "| original_question =", repr(first.get("result_log_original_question")),
        )

        rows = []
        null_in_page = 0

        for item in conversations:
            q = _get_question(item)
            if q is None:
                null_in_page += 1

            rows.append({
                "id": item.get("id"),
                "result_log_id": item.get("result_log_id"),
                "question": q,  # None -> akan jadi kosong di CSV
                "complaint_type": item.get("complaint_type"),
            })

        df = pd.DataFrame(rows)

        csv_path = os.path.join(output_dir, f"conversations_page_{page_num:03d}.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        print(f"Saved page {page_num} → {csv_path} ({len(df)} rows, null question={null_in_page})")

        total_saved += len(df)
        total_null_questions += null_in_page

        if len(conversations) < page_size:
            break

        page_num += 1

    print(f"Finished scraping. Total rows saved: {total_saved}, total null question: {total_null_questions}")
    return total_saved


def merge_pages_drop_null_question(
    input_dir: str = "conversations",
    output_csv: str = "conversations_merged_nonnull.csv",
) -> str:
    """
    Merge semua conversations_page_*.csv jadi 1 file.
    Drop baris dengan question null/kosong/"nan".
    """
    pattern = os.path.join(input_dir, "conversations_page_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Tidak ada file yang cocok: {pattern}")

    dfs = []
    for f in files:
        df = pd.read_csv(f, dtype=str)  # dtype=str biar aman
        if "question" not in df.columns:
            continue
        dfs.append(df)

    if not dfs:
        raise ValueError("Tidak ada data valid untuk digabung.")

    merged = pd.concat(dfs, ignore_index=True)

    # normalize question: NaN->"", strip, drop empty/"nan"
    q = merged["question"]
    q = q.where(pd.notna(q), "")
    q = q.astype(str).str.strip()

    mask = (q != "") & (q.str.lower() != "nan")
    merged = merged.loc[mask].copy()
    merged["question"] = q[mask]

    # optional: drop duplicate id
    if "id" in merged.columns:
        merged = merged.drop_duplicates(subset=["id"], keep="first")

    merged.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"[MERGE] Output: {output_csv} | rows={len(merged)} | pages={len(files)}")
    return output_csv


if __name__ == "__main__":
    fetch_and_save_conversations_pages(
        output_dir="conversations",
        page_size=100,
        api_token=None,
    )

    merge_pages_drop_null_question(
        input_dir="conversations",
        output_csv="conversations_merged_nonnull.csv",
    )
