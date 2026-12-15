"""Unica Scraper 1 (Windows Local) - Cao danh sach khoa hoc du 14 danh muc Unica (DOM moi 2026).

Chay:
    python -u src/data/scrape_listing.py
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    StaleElementReferenceException,
    TimeoutException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PATH_CSV = OUT_DIR / "unica_courses.csv"
PATH_JSON = OUT_DIR / "unica_courses.json"

BASE = "https://unica.vn/"
CATEGORIES = [
    "marketing-ban-hang",
    "ngoai-ngu",
    "tin-hoc-van-phong",
    "thiet-ke-sang-tao",
    "kinh-doanh-khoi-nghiep",
    "ky-nang-mem",
    "lap-trinh-cntt",
    "ai-cong-nghe",
    "tai-chinh-dau-tu",
    "suc-khoe-lam-dep",
    "phong-cach-song",
    "am-nhac",
    "nuoi-day-con",
    "sales-ban-hang",
]

NEXT_BTN = "button[aria-label='Trang sau']"
FIELDS = [
    "category", "page", "title", "teacher", "rating", "rating_count",
    "info", "price", "old_price", "url", "url_source", "image",
]


def text_of(el):
    return el.get_text(" ", strip=True) if el else ""


def norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


def make_driver(headless=True):
    opts = webdriver.ChromeOptions()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument("--window-size=1366,900")
    opts.add_argument("--lang=vi-VN")
    opts.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    opts.add_experimental_option("prefs", {"profile.managed_default_content_settings.images": 2})
    return webdriver.Chrome(options=opts)


def get_article_titles(driver):
    return driver.execute_script(
        "return Array.from(document.querySelectorAll('article h3')).map(e => (e.textContent || '').trim()).filter(Boolean);"
    ) or []


def parse_articles(html, category, page_no):
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for art in soup.select("article"):
        h3 = art.select_one("h3")
        if not h3:
            continue
        title = text_of(h3)
        if not title:
            continue

        a = h3.find_parent("a") or art.select_one("a[href]")
        href = a.get("href", "").strip() if a else ""
        if not href:
            continue
        url = urljoin(BASE, href)

        teacher = text_of(art.select_one("p.line-clamp-1"))
        img = art.select_one("img")
        img_src = (img.get("src") or img.get("data-src") or "") if img else ""

        full_text = art.get_text(" ", strip=True)
        m_lec = re.search(r"(\d+)\s*bài giảng", full_text, flags=re.I)
        m_dur = re.search(r"([\d.,]+)\s*giờ", full_text, flags=re.I)
        parts = []
        if m_dur:
            parts.append(f"Thời lượng: {m_dur.group(1).replace(',', '.')} giờ")
        if m_lec:
            parts.append(f"Giáo trình: {m_lec.group(1)} bài giảng")
        info = ", ".join(parts)

        m_rc = re.search(r"\(\s*([\d.,]+)\s*\)", full_text)
        rating_count = m_rc.group(1).replace(".", "") if m_rc else ""

        m_rat = re.search(r"\b([0-5](?:\.[0-9]))\s*\(", full_text)
        rating = m_rat.group(1) if m_rat else ""

        # Xoa phan title/teacher truoc khi bat gia de tranh bat nham so trong ten
        price_text = full_text.replace(title, " ").replace(teacher, " ")
        prices = re.findall(r"\b\d[\d.,]*\s*(?:đ|₫|vnđ)(?!\w)", price_text, flags=re.I)

        rows.append({
            "category": category,
            "page": page_no,
            "title": title,
            "teacher": teacher,
            "rating": rating,
            "rating_count": rating_count,
            "info": info,
            "price": prices[0] if prices else "",
            "old_price": prices[1] if len(prices) > 1 else "",
            "url": url,
            "url_source": "href",
            "image": img_src,
        })
    return rows


def merge_row(old, new):
    cats = [c for c in old.get("category", "").split("|") if c]
    if new.get("category") and new["category"] not in cats:
        cats.append(new["category"])
    old["category"] = "|".join(cats)
    for k, v in new.items():
        if k not in ("category", "page", "url", "url_source") and not old.get(k) and v:
            old[k] = v


def click_next(driver, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        try:
            btns = driver.find_elements(By.CSS_SELECTOR, NEXT_BTN)
            if not btns or not btns[0].is_enabled():
                return False
            btn = btns[0]
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", btn)
            try:
                btn.click()
            except ElementClickInterceptedException:
                driver.execute_script("arguments[0].click()", btn)
            return True
        except StaleElementReferenceException:
            time.sleep(0.3)
    return False


def save_courses(by_url):
    courses = list(by_url.values())
    with open(PATH_JSON, "w", encoding="utf-8") as f:
        json.dump(courses, f, ensure_ascii=False, indent=2)
    with open(PATH_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(courses)
    return courses


def scrape_all(headless=True, max_pages=100, only_cats=None):
    print(f"[Start] Khoi tao Chrome (headless={headless})...")
    driver = make_driver(headless=headless)
    by_url = {}
    cats = only_cats if only_cats else CATEGORIES
    try:
        for cat in cats:
            cat_url = f"{BASE}course/{cat}"
            print(f"\n=== Danh muc: {cat} ({cat_url}) ===")
            driver.get(cat_url)
            try:
                WebDriverWait(driver, 20).until(lambda d: len(get_article_titles(d)) > 0)
            except TimeoutException:
                print(f"  [!] Khong thay khoa hoc o {cat} -> bo qua")
                continue

            page_no, cat_seen = 1, set()
            while page_no <= max_pages:
                time.sleep(0.7)
                rows = parse_articles(driver.page_source, cat, page_no)
                new_in_cat = 0
                for r in rows:
                    k = r["url"].lower().rstrip("/")
                    if k not in cat_seen:
                        cat_seen.add(k)
                        new_in_cat += 1
                    if k in by_url:
                        merge_row(by_url[k], r)
                    else:
                        by_url[k] = r

                print(f"  Trang {page_no}: {len(rows)} the, +{new_in_cat} moi (tong unique: {len(by_url)})")
                if new_in_cat == 0:
                    break

                old_titles = get_article_titles(driver)
                if not click_next(driver):
                    break
                try:
                    WebDriverWait(driver, 12, ignored_exceptions=(StaleElementReferenceException,)).until(
                        lambda d: (t := get_article_titles(d)) and t != old_titles
                    )
                except TimeoutException:
                    break
                page_no += 1

            save_courses(by_url)
    finally:
        driver.quit()

    courses = save_courses(by_url)
    df = pd.DataFrame(courses)
    print(f"\nHOAN TAT: {len(df)} khoa hoc unique -> {PATH_CSV}")
    if not df.empty:
        print("\nPhan bo url_source:\n", df["url_source"].value_counts())
        print("\nPhan bo danh muc:\n", df["category"].str.split("|").explode().value_counts())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-pages", type=int, default=100)
    ap.add_argument("--only", nargs="+", default=None)
    args = ap.parse_args()
    scrape_all(headless=not args.show, max_pages=args.max_pages, only_cats=args.only)
