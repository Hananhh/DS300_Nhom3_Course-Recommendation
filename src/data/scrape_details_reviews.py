"""Unica Scraper 2 (Windows Local) - Cao chi tiet khoa hoc + reviews (da luong + auto-resume).

Chay test 5 khoa truoc:
    python -u src/data/scrape_details_reviews.py --test 5
Chay full (3 luong Chrome, tu resume neu ngat):
    python -u src/data/scrape_details_reviews.py --workers 3
"""
import argparse
import queue
import re
import sys
import threading
import time
from pathlib import Path

import pandas as pd
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IN_LISTING = OUT_DIR / "unica_courses.csv"
OUT_COURSES = OUT_DIR / "unica_courses_detail.csv"
OUT_REVIEWS = OUT_DIR / "unica_reviews.csv"
OUT_FULL = OUT_DIR / "unica_courses_full.csv"

PAGE_TIMEOUT = 12
SCROLL_ROUNDS = 2
SCROLL_PAUSE = 0.5
SLEEP_BETWEEN = 0.3
RESTART_EVERY = 150
SAVE_EVERY = 30
SEP = " | "


def xp(tag, classes):
    cond = " and ".join(
        f"contains(concat(' ', normalize-space(@class), ' '), ' {c} ')" for c in classes.split()
    )
    return f"//{tag}[{cond}]"


SHORT_DESC = xp("p", "text-sm sm:text-base md:text-lg text-gray-300 mb-5 md:mb-6 leading-relaxed break-words")
LONG_DESC_BOX = xp("div", "prose prose-sm max-w-none text-gray-600 leading-relaxed")
BREAK_WORDS = xp("span", "break-words")
TEACHER_STATS = xp("span", "font-bold text-base text-gray-800")
CHAPTER = xp("span", "font-bold text-gray-800 md:pr-4")

REV_NAME_CSS = "span.min-w-0.pr-3.font-bold.text-gray-800.text-sm"
REV_TEXT_CSS = "p.line-clamp-2.max-w-full.break-words.text-sm.leading-relaxed.text-gray-600"
REV_TIME_CSS = "p.text-xs.text-gray-400.mt-1"

JS_EXTRACT_REVIEWS = r"""
const [nameSel, textSel, timeSel] = arguments;
const results = [];
document.querySelectorAll(nameSel).forEach(nameEl => {
    let card = nameEl;
    for (let i = 0; i < 6 && card.parentElement; i++) {
        if (card.parentElement.querySelectorAll(nameSel).length > 1) break;
        card = card.parentElement;
    }
    const reviewer = (nameEl.textContent || '').replace(/\s+/g, ' ').trim();
    const textEl = card.querySelector(textSel);
    const timeEl = card.querySelector(timeSel);
    const content = textEl ? (textEl.textContent || '').replace(/\s+/g, ' ').trim() : '';
    const rtime = timeEl ? (timeEl.textContent || '').replace(/\s+/g, ' ').trim() : '';

    const yellowSvgs = Array.from(card.querySelectorAll('svg')).filter(s =>
        /yellow|amber|orange/.test(s.getAttribute('class') || '')
    );
    let rating = null;
    if (yellowSvgs.length > 0) {
        const score = yellowSvgs.reduce((acc, s) => {
            const st = s.parentElement?.getAttribute('style') || '';
            const m = st.match(/width\s*:\s*([\d.]+)%/i);
            if (m) return acc + parseFloat(m[1]) / 100.0;
            const pw = s.parentElement?.getBoundingClientRect().width || 0;
            const sw = s.getBoundingClientRect().width || 1;
            return acc + (pw / sw > 0.3 ? 1 : 0);
        }, 0);
        const rounded = Math.round(score * 10) / 10;
        if (rounded >= 0.5 && rounded <= 5.0) rating = rounded;
    }
    results.push({
        reviewer,
        review_rating: rating,
        review_content: content,
        has_text_review: content ? 1 : 0,
        review_time: rtime,
    });
});
return results;
"""


def txt(el):
    return " ".join((el.get_attribute("textContent") or "").split())


def texts(driver, xpath):
    return [txt(e) for e in driver.find_elements(By.XPATH, xpath)]


def nth(lst, i, default=None):
    return lst[i] if len(lst) > i else default


def make_driver(headless=True):
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1366,900")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument("--lang=vi-VN")
    opts.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    opts.add_experimental_option("prefs", {"profile.managed_default_content_settings.images": 2})
    return webdriver.Chrome(options=opts)


def scroll_page(driver, rounds=SCROLL_ROUNDS):
    for _ in range(rounds):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(SCROLL_PAUSE)


def scrape_course(driver, link, has_reviews_hint=True):
    driver.get(link)
    try:
        WebDriverWait(driver, PAGE_TIMEOUT).until(
            lambda d: d.find_elements(By.XPATH, SHORT_DESC) or d.find_elements(By.XPATH, LONG_DESC_BOX)
        )
    except TimeoutException:
        pass
    scroll_page(driver, rounds=SCROLL_ROUNDS if has_reviews_hint else 1)

    short_desc = nth(texts(driver, SHORT_DESC), 0)

    long_desc = None
    boxes = driver.find_elements(By.XPATH, LONG_DESC_BOX)
    if boxes:
        ps = [txt(p) for p in boxes[0].find_elements(By.TAG_NAME, "p")]
        long_desc = "\n".join(p for p in ps if p) or txt(boxes[0])

    bw_texts = [x for x in texts(driver, BREAK_WORDS) if x]
    learning_outcomes = SEP.join([x for x in bw_texts if len(x) >= 12]) or None

    body_top = driver.execute_script('return (document.body.innerText || "").slice(0, 2000);') or ""
    m_stu = re.search(r"([\d.,]+\+?)\s*học viên", body_top, flags=re.I)
    course_students = m_stu.group(1) if m_stu else None

    t = texts(driver, TEACHER_STATS)
    teacher_rating, teacher_students, teacher_courses = nth(t, 0), nth(t, 1), nth(t, 2)

    chapters = [c for c in texts(driver, CHAPTER) if c]
    chapter_toc = SEP.join(chapters) if chapters else None

    raw_revs = driver.execute_script(JS_EXTRACT_REVIEWS, REV_NAME_CSS, REV_TEXT_CSS, REV_TIME_CSS) or []
    reviews = [{"link": link, **r} for r in raw_revs if r.get("reviewer")]

    is_empty = not short_desc and not long_desc and not chapter_toc
    status = "blocked_error" if "UNEXPECTED_ERROR" in body_top else ("empty_or_404" if is_empty else "ok")
    course_row = {
        "link": link,
        "short_description": short_desc,
        "long_description": long_desc,
        "learning_outcomes": learning_outcomes,
        "course_students": course_students,
        "teacher_rating": teacher_rating,
        "teacher_students": teacher_students,
        "teacher_courses": teacher_courses,
        "chapter_toc": chapter_toc,
        "n_reviews_scraped": len(reviews),
        "status": status,
    }
    return course_row, reviews


def run_test(n=5, headless=True):
    df_list = pd.read_csv(IN_LISTING)
    test_links = df_list["url"].dropna().head(max(1, n - 2)).tolist()
    r_num = pd.to_numeric(df_list["rating"], errors="coerce")
    low_rated = df_list[(r_num > 0) & (r_num < 4.5)]["url"].head(2).tolist()
    test_links = list(dict.fromkeys(test_links + low_rated))[:n]

    driver = make_driver(headless=headless)
    try:
        for u in test_links:
            c, r = scrape_course(driver, u)
            ratings = [x["review_rating"] for x in r]
            no_text = sum(1 for x in r if x["has_text_review"] == 0)
            print(f"{c['status']} | stu={c['course_students']} | rev={len(r)} (no_text={no_text}) | ratings={ratings} | {u}")
    finally:
        driver.quit()


def scrape_all(headless=True, resume=True, workers=3):
    df_list = pd.read_csv(IN_LISTING)
    rc_map = {}
    for _, row in df_list.iterrows():
        u = str(row["url"])
        rc = pd.to_numeric(row.get("rating_count", 0), errors="coerce")
        rc_map[u] = (0 if pd.isna(rc) else int(rc)) > 0

    links = df_list["url"].dropna().drop_duplicates().tolist()
    course_rows, review_rows, done_links = [], [], set()

    if resume and OUT_COURSES.exists():
        prev_c = pd.read_csv(OUT_COURSES)
        ok_c = prev_c[prev_c["status"] == "ok"]
        course_rows = ok_c.to_dict("records")
        done_links = set(ok_c["link"].dropna().tolist())
        if OUT_REVIEWS.exists():
            prev_r = pd.read_csv(OUT_REVIEWS)
            review_rows = prev_r[prev_r["link"].isin(done_links)].to_dict("records")
        print(f"[Resume] Da co {len(done_links)} khoa ok, {len(review_rows)} review.")

    todo = [u for u in links if u not in done_links]
    total_todo = len(todo)
    print(f"[Start] Can cao {total_todo} khoa voi {workers} luong Chrome (headless={headless})...")

    q = queue.Queue()
    for u in todo:
        q.put(u)

    lock = threading.Lock()
    done_cnt = [0]
    t0 = time.time()

    def save_checkpoint():
        pd.DataFrame(course_rows).drop_duplicates(subset=["link"], keep="last").to_csv(
            OUT_COURSES, index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(review_rows).to_csv(OUT_REVIEWS, index=False, encoding="utf-8-sig")

    def worker_fn(wid):
        driver = make_driver(headless=headless)
        handled = 0
        try:
            while True:
                try:
                    link = q.get_nowait()
                except queue.Empty:
                    break

                if handled > 0 and handled % RESTART_EVERY == 0:
                    try:
                        driver.quit()
                    except Exception:
                        pass
                    driver = make_driver(headless=headless)

                try:
                    c, r = scrape_course(driver, link, has_reviews_hint=rc_map.get(link, True))
                except Exception as e:
                    c = {"link": link, "n_reviews_scraped": 0, "status": f"error:{type(e).__name__}"}
                    r = []
                    # Neu driver chet thi khoi tao lai
                    try:
                        driver.quit()
                    except Exception:
                        pass
                    driver = make_driver(headless=headless)

                handled += 1
                with lock:
                    course_rows.append(c)
                    review_rows.extend(r)
                    done_cnt[0] += 1
                    n = done_cnt[0]
                    if n <= 5 or n % 25 == 0 or c["status"] != "ok":
                        elapsed = time.time() - t0
                        rate = n / max(elapsed, 1e-6)
                        eta_min = (total_todo - n) / max(rate, 1e-6) / 60.0
                        print(
                            f"[{n}/{total_todo}] W{wid} {c['status']} | rev={len(r)} | "
                            f"tot_rev={len(review_rows)} | ETA={eta_min:.1f}m | {link}"
                        )
                    if n % SAVE_EVERY == 0:
                        save_checkpoint()

                q.task_done()
                time.sleep(SLEEP_BETWEEN)
        finally:
            try:
                driver.quit()
            except Exception:
                pass

    threads = [threading.Thread(target=worker_fn, args=(i + 1,), daemon=True) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    df_detail = pd.DataFrame(course_rows).drop_duplicates(subset=["link"], keep="last")
    df_reviews = pd.DataFrame(review_rows)
    df_detail.to_csv(OUT_COURSES, index=False, encoding="utf-8-sig")
    df_reviews.to_csv(OUT_REVIEWS, index=False, encoding="utf-8-sig")

    df_full = df_list.merge(df_detail, how="left", left_on="url", right_on="link")
    df_full.to_csv(OUT_FULL, index=False, encoding="utf-8-sig")

    elapsed_min = (time.time() - t0) / 60.0
    print(f"\nHOAN TAT trong {elapsed_min:.1f} phut: {len(df_detail)} khoa ({(df_detail['status']=='ok').sum()} ok), {len(df_reviews)} review")
    print(f"Da merge -> {OUT_FULL} ({df_full.shape})")
    if not df_reviews.empty:
        print("\nStatus:\n", df_detail["status"].value_counts())
        print("\nRating distribution:\n", df_reviews["review_rating"].value_counts(dropna=False).sort_index())
        print("\nHas text review:\n", df_reviews["has_text_review"].value_counts(dropna=False))
        u = df_reviews["reviewer"].astype(str).str.strip().str.lower()
        vc = u.value_counts()
        print(f"\nUnique courses in reviews: {df_reviews['link'].nunique()}")
        print(f"Unique users: {u.nunique()} | >=2: {(vc>=2).sum()} | >=3: {(vc>=3).sum()} | >=5: {(vc>=5).sum()}")
        print("Top 15 users:", vc.head(15).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if args.test > 0:
        run_test(n=args.test, headless=not args.show)
    else:
        scrape_all(headless=not args.show, resume=not args.no_resume, workers=args.workers)
