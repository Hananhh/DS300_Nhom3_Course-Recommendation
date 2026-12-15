"""Deep EDA & Data Quality Audit for Unica DS300 Dataset."""
import sys
from pathlib import Path
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
courses = pd.read_csv(DATA_DIR / "unica_courses_full.csv")
reviews = pd.read_csv(DATA_DIR / "unica_reviews.csv")

print("=== 1. COURSES FULL ===")
print("Shape:", courses.shape)
print("Status:\n", courses["status"].value_counts(dropna=False))
print("\nMissing rate (%):\n", (courses.isna().mean() * 100).round(1))
print("\nCategories:\n", courses["category"].str.split("|").explode().value_counts())

print("\n=== 2. REVIEWS RAW ===")
print("Shape:", reviews.shape)
print("Unique links:", reviews["link"].nunique())
print("Duplicate (link, reviewer):", reviews.duplicated(subset=["link", "reviewer"]).sum())
print("Ratings:\n", reviews["review_rating"].value_counts(dropna=False).sort_index())
print("Has text review:\n", reviews["has_text_review"].value_counts(dropna=False))

dt = pd.to_datetime(reviews["review_time"], format="%d/%m/%Y", errors="coerce")
print(f"Valid dates: {dt.notna().sum()}/{len(reviews)} ({dt.notna().mean()*100:.1f}%)")
print("Year range:", dt.dt.year.min(), "->", dt.dt.year.max())
print("Reviews by year:\n", dt.dt.year.value_counts().sort_index())

print("\n=== 3. USER IDENTITY & SEEDING AUDIT ===")
reviews["u_norm"] = reviews["reviewer"].astype(str).str.strip().str.lower()
reviews["dt"] = dt
reviews_merged = reviews.merge(courses[["url", "category", "title"]], left_on="link", right_on="url", how="left")

vc = reviews_merged["u_norm"].value_counts()
print(f"Raw unique users: {len(vc)}")
for k in [2, 3, 5, 10, 20, 50]:
    print(f"  >= {k:2d} reviews: {(vc >= k).sum()}")

print("\nTop 25 reviewers inspection:")
for u, cnt in vc.head(25).items():
    sub = reviews_merged[reviews_merged["u_norm"] == u]
    n_cats = sub["category"].dropna().str.split("|").explode().nunique()
    n_dates = sub["review_time"].nunique()
    pct_text = sub["has_text_review"].mean() * 100
    avg_r = sub["review_rating"].mean()
    samples = sub["review_content"].dropna().astype(str).str.strip()
    samples = samples[samples != ""].head(2).tolist()
    sample_str = " // ".join(s[:45] for s in samples)
    print(f"  {u:26s} | n={cnt:4d} | cats={n_cats:2d} | dates={n_dates:3d} | text={pct_text:4.0f}% | avgR={avg_r:.2f} | {sample_str}")

print("\n=== 4. SIMULATED CLEANING IMPACT ===")
# Filter rules check:
# - remove 1-word names or dummy names
# - remove suspected bot/seeding (e.g., thanh bình or > max_reviews)
word_cnt = reviews_merged["u_norm"].str.split().str.len()
print("1-word usernames rows:", (word_cnt == 1).sum(), "unique:", reviews_merged.loc[word_cnt == 1, "u_norm"].nunique())
clean = reviews_merged[
    (word_cnt >= 2)
    & (~reviews_merged["u_norm"].isin(["thanh bình", "phạm a", "học viên", "admin", "unica"]))
].drop_duplicates(subset=["u_norm", "link"])
cvc = clean["u_norm"].value_counts()
print(f"After basic clean (word>=2 & drop 'thanh bình'/'phạm a'):")
print(f"  Rows: {len(clean)} | Courses: {clean['link'].nunique()} | Users: {len(cvc)}")
for k in [2, 3, 4, 5]:
    print(f"  Users >= {k} courses: {(cvc >= k).sum()} (covering {clean[clean['u_norm'].isin(cvc[cvc>=k].index)].shape[0]} interactions)")
