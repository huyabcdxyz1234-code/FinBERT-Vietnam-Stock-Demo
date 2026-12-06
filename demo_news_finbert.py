
import csv
import re
import os
import unicodedata
import calendar
import time
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from urllib.parse import quote_plus
from getpass import getpass
from email.utils import parsedate_to_datetime

import requests
import feedparser

from transformers import pipeline
from huggingface_hub import InferenceClient


# =====================================================
# 1. CONFIGURATION
# =====================================================

MAX_NEWS = 15
DAYS_LIMIT = 7
SEARCH_START_DATE = None
SEARCH_END_DATE = None
PROGRESS_CALLBACK = None
_PROGRESS_REQUESTS_DONE = 0
_PROGRESS_REQUESTS_TOTAL = 0
STOCK_TICKER = "FPT"
STOCK_COMPANY = ""
STOCK_SECTOR = ""
STOCK_ALIASES = []
NEWS_TYPE_FILTER = None

# Group weights are applied to group-level average scores, not article counts.
NEWS_GROUP_WEIGHTS = {
    "Company": 0.40,
    "Stock": 0.30,
    "Industry": 0.20,
    "Macro": 0.10,
}

# Initial profiles for commonly used Vietnamese listed companies.
STOCK_PROFILES = {
    "FPT": {"company": "FPT Corporation", "sector": "công nghệ", "aliases": ["FPT Corporation", "FPT Telecom", "FPT Software"]},
    "CMG": {"company": "Công ty Cổ phần Tập đoàn Công nghệ CMC", "sector": "công nghệ", "aliases": ["CMC Corporation", "CMC Global"]},
    "VCB": {"company": "Ngân hàng TMCP Ngoại thương Việt Nam", "sector": "ngân hàng", "aliases": ["Vietcombank"]},
    "CTG": {"company": "Ngân hàng TMCP Công thương Việt Nam", "sector": "ngân hàng", "aliases": ["VietinBank"]},
    "MBB": {"company": "Ngân hàng TMCP Quân đội", "sector": "ngân hàng", "aliases": ["MB Bank", "MBBank"]},
    "TCB": {"company": "Ngân hàng TMCP Kỹ thương Việt Nam", "sector": "ngân hàng", "aliases": ["Techcombank"]},
    "VPB": {"company": "Ngân hàng TMCP Việt Nam Thịnh Vượng", "sector": "ngân hàng", "aliases": ["VPBank"]},
    "HPG": {"company": "Công ty Cổ phần Tập đoàn Hòa Phát", "sector": "thép", "aliases": ["Hoa Phat Group", "Hòa Phát"]},
    "LPB": {"company": "Ngân hàng TMCP Lộc Phát Việt Nam", "sector": "ngân hàng", "aliases": ["LPBank"]},
    "FRT": {"company": "Công ty Cổ phần Bán lẻ Kỹ thuật số FPT", "sector": "bán lẻ", "aliases": ["FPT Retail", "Long Châu"]},
    "NCT": {"company": "Công ty Cổ phần Dịch vụ Hàng hóa Nội Bài", "sector": "logistics", "aliases": ["Noi Bai Cargo"]},
}

def apply_stock_profile(ticker):
    """Set company and sector defaults while allowing callers to override them."""
    global STOCK_TICKER, STOCK_COMPANY, STOCK_SECTOR, STOCK_ALIASES
    STOCK_TICKER = (ticker or "").strip().upper()
    profile = STOCK_PROFILES.get(STOCK_TICKER, {})
    STOCK_COMPANY = profile.get("company", "")
    STOCK_SECTOR = profile.get("sector", "")
    STOCK_ALIASES = list(profile.get("aliases", []))
    return profile

MODEL_NAME = "ProsusAI/finbert"
VI_MODEL_NAME = "FiinGroup/phobert-finetuned"
HF_PROVIDER = "hf-inference"

OUTPUT_DIR = "output"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "news_sentiment_results.csv"
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 NewsAggregationDemo/1.0"
}


# =====================================================
# =====================================================
# 2. KEYWORDS - VIETNAM STOCK MARKET
# =====================================================

MICRO_KEYWORDS = [
    "lợi nhuận", "doanh thu", "kết quả kinh doanh", "báo cáo tài chính",
    "cổ tức", "phát hành", "tăng vốn", "thoái vốn", "cổ đông",
    "đại hội cổ đông", "hợp đồng", "dự án", "đơn hàng", "kiểm toán",
    "profit", "revenue", "earnings", "financial results", "dividend",
    "acquisition", "merger", "business outlook", "guidance"
]
INDUSTRY_KEYWORDS = [
    "ngành", "thị trường", "xuất khẩu", "nhập khẩu", "giá thép",
    "bất động sản", "ngân hàng", "công nghệ", "bán lẻ", "chứng khoán",
    "điện", "dầu khí", "xây dựng", "vật liệu", "logistics",
    "industry", "sector", "steel", "banking", "real estate", "technology"
]
MACRO_KEYWORDS = [
    "lãi suất", "tỷ giá", "lạm phát", "ngân hàng nhà nước", "chính sách tiền tệ",
    "tăng trưởng kinh tế", "gdp", "đầu tư công", "đầu tư nước ngoài",
    "xuất nhập khẩu", "thặng dư thương mại", "thâm hụt ngân sách",
    "fed", "cục dự trữ liên bang", "giá dầu", "giá vàng",
    "interest rate", "inflation", "central bank", "monetary policy",
    "economic growth", "exchange rate", "gdp", "fiscal policy"
]
EXCLUDE_KEYWORDS = [
    "lịch sử giá", "bảng giá trực tuyến", "giá cổ phiếu hôm nay",
    "dữ liệu lịch sử", "cách đầu tư", "hướng dẫn đầu tư",
    "stock quote", "price history", "how to invest", "investment guide"
]

def _stock_terms():
    terms = [STOCK_TICKER] if STOCK_TICKER.strip() else []
    if STOCK_COMPANY.strip():
        terms.append(STOCK_COMPANY.strip())
    terms.extend(STOCK_ALIASES or [])
    return list(dict.fromkeys(x for x in terms if x))

def _google_news_url(query, language="vi"):
    if language == "vi":
        return "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=vi&gl=VN&ceid=VN:vi"
    return "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-US&gl=VN&ceid=VN:en"


# 3. FETCH RSS
# =====================================================

def fetch_rss(url, source_name):

    news = []

    try:

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=20
        )

        response.raise_for_status()

        feed = feedparser.parse(response.content)

        for entry in feed.entries:

            title = entry.get("title", "").strip()

            if not title:
                continue

            published = None

            if entry.get("published_parsed"):

                timestamp = calendar.timegm(
                    entry.published_parsed
                )

                published = datetime.fromtimestamp(
                    timestamp,
                    timezone.utc
                )

            elif entry.get("published"):

                try:

                    published = parsedate_to_datetime(
                        entry.published
                    )

                    if published.tzinfo is None:

                        published = published.replace(
                            tzinfo=timezone.utc
                        )

                    published = published.astimezone(
                        timezone.utc
                    )

                except Exception:

                    published = None

            if published is None:
                continue

            raw_summary = entry.get("summary", "") or entry.get("description", "") or ""
            summary = re.sub(r"<[^>]+>", " ", str(raw_summary))
            summary = re.sub(r"\s+", " ", summary).strip()
            news.append({
                "title": title,
                "summary": summary[:1200],
                "source": source_name,
                "published": published,
                "link": entry.get("link", "")
            })

        print(
            f"[OK] {source_name}: "
            f"{len(news)} articles collected"
        )

    except Exception as error:

        print(
            f"[ERROR] Cannot fetch {source_name}: "
            f"{error}"
        )

    return news


# =====================================================
# 4. FILTER NEWS BY DATE
# =====================================================

def is_recent(item):
    published = item.get("published")
    if published is None:
        return False
    if SEARCH_START_DATE is not None and SEARCH_END_DATE is not None:
        start_dt = datetime.combine(SEARCH_START_DATE, datetime.min.time()).replace(tzinfo=timezone.utc)
        end_dt = datetime.combine(SEARCH_END_DATE + timedelta(days=1), datetime.min.time()).replace(tzinfo=timezone.utc)
        return start_dt <= published < end_dt
    return published >= datetime.now(timezone.utc) - timedelta(days=DAYS_LIMIT)


def contains_keyword(title, keywords):

    title = title.lower()

    return any(
        keyword in title
        for keyword in keywords
    )


def is_not_excluded(title):

    title = title.lower()

    return not any(
        keyword in title
        for keyword in EXCLUDE_KEYWORDS
    )


# =====================================================
# =====================================================
# 5. MICRO / INDUSTRY / MACRO NEWS - VIETNAM
# =====================================================

def detect_language(text):
    vi_chars = set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
    return "vi" if any(ch in vi_chars for ch in (text or "").lower()) else "en"


def _matches_stock_title(title):
    text = (title or "").lower()
    ticker = STOCK_TICKER.strip().lower()
    ticker_match = bool(ticker) and bool(re.search(
        rf"(?<![a-z0-9]){re.escape(ticker)}(?![a-z0-9])", text
    ))
    terms = [STOCK_COMPANY] + list(STOCK_ALIASES or [])
    company_match = any(term and term.lower() in text for term in terms)
    return ticker_match or company_match

def _append_date_range(query, start_date=None, end_date=None):
    start_date = start_date or SEARCH_START_DATE
    end_date = end_date or SEARCH_END_DATE
    if start_date is not None and end_date is not None:
        query += (
            f" after:{start_date.isoformat()}"
            f" before:{(end_date + timedelta(days=1)).isoformat()}"
        )
    return query


def _month_ranges(start_date, end_date):
    """Yield non-overlapping calendar-month ranges within the selected dates."""
    cursor = start_date
    while cursor <= end_date:
        if cursor.month == 12:
            next_month = date(cursor.year + 1, 1, 1)
        else:
            next_month = date(cursor.year, cursor.month + 1, 1)
        chunk_end = min(end_date, next_month - timedelta(days=1))
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


def _fetch_google_query(query, source_name, language="vi"):
    global _PROGRESS_REQUESTS_DONE
    # A single RSS query over multiple years can omit older results.
    # Search month by month, then merge the returned entries.
    if SEARCH_START_DATE is not None and SEARCH_END_DATE is not None:
        all_items = []
        chunks = list(_month_ranges(SEARCH_START_DATE, SEARCH_END_DATE))
        for chunk_index, (chunk_start, chunk_end) in enumerate(chunks, start=1):
            dated_query = _append_date_range(query, chunk_start, chunk_end)
            url = _google_news_url(dated_query, language)
            request_label = f"{source_name} ({chunk_start:%Y-%m})"
            if PROGRESS_CALLBACK:
                PROGRESS_CALLBACK(
                    "collection", _PROGRESS_REQUESTS_DONE,
                    _PROGRESS_REQUESTS_TOTAL,
                    f"Đang tìm: {request_label} · tháng {chunk_index}/{len(chunks)}"
                )
            fetched = fetch_rss(url, request_label)
            all_items.extend(fetched)
            _PROGRESS_REQUESTS_DONE += 1
            if PROGRESS_CALLBACK:
                PROGRESS_CALLBACK(
                    "collection", _PROGRESS_REQUESTS_DONE,
                    _PROGRESS_REQUESTS_TOTAL,
                    f"Đã tìm {_PROGRESS_REQUESTS_DONE}/{_PROGRESS_REQUESTS_TOTAL} lượt · {request_label} · nhận {len(fetched)} bài"
                )
        items = all_items
    else:
        url = _google_news_url(_append_date_range(query), language)
        items = fetch_rss(url, source_name)

    for item in items:
        item["language"] = language
    return items


def _collect_and_tag(raw, news_type, predicate=None):
    filtered = []
    for item in raw:
        title = item.get("title", "")
        if not is_recent(item) or not is_not_excluded(title):
            continue
        if predicate and not predicate(item):
            continue
        item["news_type"] = news_type
        item["language"] = detect_language(title)
        filtered.append(item)
    print(f"[FILTER] {news_type} after filtering: {len(filtered)}")
    return filtered


def get_micro_news():
    """Direct company-operation news (financial results, contracts, projects, etc.)."""
    terms = _stock_terms()
    if not terms:
        print("[WARNING] Please enter a stock ticker.")
        return []
    stock_query = " OR ".join(f'"{term}"' for term in terms)
    vi_query = f"({stock_query}) AND (doanh nghiệp OR lợi nhuận OR doanh thu OR cổ tức OR dự án OR hợp đồng OR đơn hàng OR báo cáo tài chính)"
    en_query = f"({stock_query}) AND (earnings OR revenue OR dividend OR project OR contract OR financial results)"
    raw = (
        _fetch_google_query(vi_query, f"Google News Vietnam - {STOCK_TICKER} Company", "vi")
        + _fetch_google_query(en_query, f"Google News English - {STOCK_TICKER} Company", "en")
    )
    return _collect_and_tag(raw, "Company", lambda x: _matches_stock_title(x["title"]))


def get_stock_news():
    """News explicitly about the listed share, trading, valuation and investors."""
    ticker = STOCK_TICKER.strip().upper()
    vi_query = f'("{ticker}") AND (cổ phiếu OR mã {ticker} OR giao dịch OR thanh khoản OR định giá OR khuyến nghị OR "giá mục tiêu" OR "khối ngoại" OR ETF OR cổ đông OR "tự doanh")'
    en_query = f'("{ticker}") AND (shares OR stock OR valuation OR trading OR liquidity OR recommendation OR target price OR investors OR ETF)'
    raw = (
        _fetch_google_query(vi_query, f"Google News Vietnam - {ticker} Stock", "vi")
        + _fetch_google_query(en_query, f"Google News English - {ticker} Stock", "en")
    )
    stock_terms = ["cổ phiếu", "mã ", "giao dịch", "thanh khoản", "định giá", "khuyến nghị", "giá mục tiêu", "khối ngoại", "etf", "shares", "stock", "valuation", "trading", "target price", "investors"]
    return _collect_and_tag(
        raw, "Stock",
        lambda x: _matches_stock_title(x["title"]) and any(k in x["title"].lower() for k in stock_terms)
    )


def get_industry_news():
    if not STOCK_SECTOR.strip():
        print("[INFO] No sector profile for this ticker; Industry group skipped.")
        return []
    sector_terms = {
        "công nghệ": '(công nghệ OR công nghệ thông tin OR chuyển đổi số OR phần mềm OR AI OR "trung tâm dữ liệu" OR viễn thông OR technology OR software OR cloud)',
        "ngân hàng": '(ngân hàng OR tín dụng OR nợ xấu OR NIM OR huy động OR banking OR credit)',
        "thép": '(thép OR quặng sắt OR HRC OR xây dựng OR steel OR iron ore)',
        "bán lẻ": '(bán lẻ OR tiêu dùng OR thương mại điện tử OR retail OR consumer)',
        "logistics": '(logistics OR vận tải OR hàng hóa OR cảng biển OR cargo OR freight)',
    }
    sector_query = sector_terms.get(STOCK_SECTOR.lower(), f'"{STOCK_SECTOR.strip()}"')
    query = f"{sector_query} AND (Việt Nam OR Vietnam) AND (doanh nghiệp OR thị trường OR đầu tư OR tăng trưởng)"
    raw = _fetch_google_query(query, f"Google News Vietnam - {STOCK_TICKER} Industry", "vi")
    return _collect_and_tag(raw, "Industry")


def get_macro_news():
    vi_query = '(Việt Nam OR Vietnam) AND ("lãi suất" OR tỷ giá OR lạm phát OR "Ngân hàng Nhà nước" OR "đầu tư công" OR GDP OR "tăng trưởng kinh tế" OR "chính sách tiền tệ")'
    en_query = 'Vietnam AND (interest rates OR inflation OR exchange rate OR central bank OR GDP OR economic growth OR monetary policy)'
    raw = (
        _fetch_google_query(vi_query, "Google News Vietnam - Macro", "vi")
        + _fetch_google_query(en_query, "Google News English - Vietnam Macro", "en")
    )
    return _collect_and_tag(
        raw, "Macro",
        lambda x: contains_keyword(x["title"], MACRO_KEYWORDS)
    )


# 7. MERGE AND DEDUPLICATION
# =====================================================

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in",
    "on", "for", "by", "as", "at", "with", "after",
    "before", "from", "its", "their", "this", "that",
    "is", "are", "was", "were", "be", "has", "have",
    "had", "will", "could", "would", "should", "over",
    "under", "into", "how", "what", "why", "which",
    "more", "than", "says", "said", "new"
}

EVENT_PATTERNS = {
    "earnings": [
        "earnings", "quarterly results", "q1", "q2", "q3",
        "q4", "revenue", "eps", "profit", "sales results",
        "financial results", "results beat", "results miss"
    ],
    "acquisition": [
        "acquisition", "acquire", "acquires", "merger",
        "merges", "takeover", "buyout"
    ],
    "guidance": [
        "guidance", "outlook", "forecast", "raises forecast",
        "lowers forecast", "sales outlook"
    ],
    "stock_movement": [
        "shares fall", "shares rise", "stock falls",
        "stock rises", "stock jumps", "stock plunges",
        "stock drops", "share price"
    ],
    "investment": [
        "investment", "investors", "investing",
        "investment opportunities"
    ],
    "employment": [
        "jobs", "employment", "unemployment",
        "job creation", "workforce"
    ],
    "monetary_policy": [
        "interest rate", "central bank", "monetary policy",
        "rate cut", "rate hike", "inflation"
    ],
    "economic_policy": [
        "economic programme", "economic program",
        "economic reform", "privatization",
        "private sector", "government policy"
    ],
    "imf_debt": [
        "imf", "debt", "loan", "debt risks",
        "financial assistance"
    ]
}


def normalize_title(title):
    """Normalize a headline once so matching can reuse the same representation."""
    title = unicodedata.normalize("NFKD", str(title or "").lower())
    title = "".join(ch for ch in title if not unicodedata.combining(ch))
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    return re.sub(r"\s+", " ", title).strip()


def get_title_tokens(title):
    return {
        token for token in normalize_title(title).split()
        if len(token) > 2 and token not in STOPWORDS
    }


def get_event_type(title):
    normalized = normalize_title(title)
    for event_type, keywords in EVENT_PATTERNS.items():
        if any(keyword in normalized for keyword in keywords):
            return event_type
    return "general"


def get_entity_tokens(title):
    words = re.findall(r"\b[A-Z][A-Za-z0-9&.-]{1,}\b", str(title or ""))
    return {
        token for word in words
        if (token := normalize_title(word)) and token not in STOPWORDS
    }


def _progress(phase, completed, total, message):
    if PROGRESS_CALLBACK:
        PROGRESS_CALLBACK(phase, completed, max(1, total), message)


def remove_duplicates(news):
    """Two-stage deduplication with cached title features and an inverted index.

    Exact duplicates are handled in O(n). Fuzzy checks are limited to articles
    sharing meaningful title tokens and published within three days, avoiding
    the old all-pairs scan and reducing false matches between separate events.
    """
    started = time.perf_counter()
    if not news:
        _progress("dedup_exact", 1, 1, "Không có bài viết cần kiểm tra trùng lặp.")
        _progress("dedup_fuzzy", 1, 1, "Bỏ qua bước so khớp gần đúng.")
        return []

    metadata = []
    exact_seen = {}
    exact_unique = []
    exact_duplicates = 0
    total = len(news)

    for index, item in enumerate(news, 1):
        title = item.get("title", "")
        normalized = normalize_title(title)
        if not normalized:
            continue
        if normalized in exact_seen:
            exact_duplicates += 1
            continue
        exact_seen[normalized] = len(exact_unique)
        published = item.get("published")
        meta = {
            "item": item,
            "normalized": normalized,
            "tokens": {t for t in normalized.split() if len(t) > 2 and t not in STOPWORDS},
            "published": published,
        }
        exact_unique.append(meta)
        if index % 25 == 0 or index == total:
            _progress("dedup_exact", index, total,
                      f"Kiểm tra trùng chính xác: {index:,}/{total:,} bài · phát hiện {exact_duplicates:,} bài trùng.")

    _progress("dedup_exact", total, total,
              f"Hoàn tất trùng chính xác: {exact_duplicates:,} bài bị loại; còn {len(exact_unique):,} bài.")

    # Build token -> article index once. Very common tokens are not useful
    # candidate keys and are omitted to prevent broad comparisons.
    postings = {}
    for idx, meta in enumerate(exact_unique):
        for token in meta["tokens"]:
            postings.setdefault(token, []).append(idx)
    common_limit = max(40, min(120, len(exact_unique) // 3 or 40))
    for token in list(postings):
        if len(postings[token]) > common_limit:
            del postings[token]

    kept = []
    kept_indexes = set()
    fuzzy_duplicates = 0
    comparisons = 0
    for idx, meta in enumerate(exact_unique):
        candidates = set()
        for token in meta["tokens"]:
            candidates.update(postings.get(token, ()))
        candidates.discard(idx)
        duplicate = False
        for other_idx in candidates:
            if other_idx not in kept_indexes:
                continue
            other = exact_unique[other_idx]
            # Headlines far apart in time may describe recurring but distinct events.
            dt_a, dt_b = meta["published"], other["published"]
            if dt_a is not None and dt_b is not None:
                try:
                    if abs((dt_a - dt_b).total_seconds()) > 3 * 86400:
                        continue
                except (TypeError, AttributeError):
                    pass
            comparisons += 1
            similarity = SequenceMatcher(None, meta["normalized"], other["normalized"]).ratio()
            if similarity >= 0.90:
                duplicate = True
                break
            union = meta["tokens"] | other["tokens"]
            if union and len(meta["tokens"] & other["tokens"]) / len(union) >= 0.75:
                duplicate = True
                break
        if duplicate:
            fuzzy_duplicates += 1
        else:
            kept.append(meta["item"])
            kept_indexes.add(idx)
        if (idx + 1) % 25 == 0 or idx + 1 == len(exact_unique):
            _progress("dedup_fuzzy", idx + 1, len(exact_unique),
                      f"So khớp tiêu đề gần đúng: {idx + 1:,}/{len(exact_unique):,} bài · {comparisons:,} lượt so sánh · loại {fuzzy_duplicates:,} bài trùng.")

    elapsed = time.perf_counter() - started
    print(f"[PERFORMANCE] Dedup: {total} raw -> {len(kept)} unique; "
          f"exact duplicates={exact_duplicates}, fuzzy duplicates={fuzzy_duplicates}, "
          f"fuzzy comparisons={comparisons}, elapsed={elapsed:.2f}s")
    return kept


# =====================================================
# 8. RELEVANCE RANKING AND TOP NEWS
# =====================================================

def classify_news_type(item):
    return item.get("news_type", "Micro")


_RELEVANCE_KEYWORDS = tuple(dict.fromkeys(
    keyword.lower() for keyword in (MICRO_KEYWORDS + INDUSTRY_KEYWORDS + MACRO_KEYWORDS)
))


def calculate_relevance(item):
    title = str(item.get("title", "")).lower()
    score = 0
    if _matches_stock_title(item.get("title", "")):
        score += 12
    kind = item.get("news_type")
    if kind in ("Company", "Stock"):
        score += 8
    elif kind == "Industry":
        score += 4
    elif kind == "Macro":
        score += 1
    # Preserve the previous scoring rule, but use pre-lowercased keywords.
    score += sum(1 for keyword in _RELEVANCE_KEYWORDS if keyword in title)
    return score


def select_top_news(news):
    if NEWS_TYPE_FILTER:
        eligible = [x for x in news if x.get("news_type") == NEWS_TYPE_FILTER]
        eligible.sort(key=lambda item: (item.get("relevance", 0), item["published"]), reverse=True)
        return eligible[:MAX_NEWS]

    buckets = {
        kind: [x for x in news if x.get("news_type") == kind]
        for kind in NEWS_GROUP_WEIGHTS
    }
    for bucket in buckets.values():
        bucket.sort(key=lambda item: (item.get("relevance", 0), item["published"]), reverse=True)

    quotas = {kind: int(MAX_NEWS * weight) for kind, weight in NEWS_GROUP_WEIGHTS.items()}
    # Give rounding remainder to the most relevant group(s), without exceeding MAX_NEWS.
    while sum(quotas.values()) < MAX_NEWS:
        available = [kind for kind in buckets if quotas[kind] < len(buckets[kind])]
        if not available:
            break
        best = max(available, key=lambda kind: buckets[kind][quotas[kind]].get("relevance", 0))
        quotas[best] += 1

    selected = []
    for kind in NEWS_GROUP_WEIGHTS:
        selected.extend(buckets[kind][:quotas[kind]])

    selected_ids = {id(x) for x in selected}
    remaining = [x for x in news if id(x) not in selected_ids]
    remaining.sort(key=lambda item: (item.get("relevance", 0), item["published"]), reverse=True)
    selected.extend(remaining[:max(0, MAX_NEWS - len(selected))])
    selected.sort(key=lambda item: (item.get("relevance", 0), item["published"]), reverse=True)
    return selected[:MAX_NEWS]


def calculate_weighted_sentiment(results):
    """Average within each group, then weight group means; missing groups are renormalized."""
    group_scores = {}
    for kind in NEWS_GROUP_WEIGHTS:
        rows = [x for x in results
                if x.get("news_type") == kind and x.get("sentiment_score") is not None]
        if rows:
            weights = [max(0.01, float(x.get("relevance_weight", 1.0))) for x in rows]
            scores = [float(x["sentiment_score"]) for x in rows]
            group_scores[kind] = sum(score * weight for score, weight in zip(scores, weights)) / sum(weights)
    available_weight = sum(NEWS_GROUP_WEIGHTS[kind] for kind in group_scores)
    if not available_weight:
        return None, group_scores
    weighted_score = sum(
        group_scores[kind] * NEWS_GROUP_WEIGHTS[kind] / available_weight
        for kind in group_scores
    )
    return weighted_score, group_scores


def aggregate_news():
    global _PROGRESS_REQUESTS_DONE, _PROGRESS_REQUESTS_TOTAL

    print("\n========== NEWS AGGREGATION ==========\n")
    started = time.perf_counter()
    month_count = len(list(_month_ranges(SEARCH_START_DATE, SEARCH_END_DATE))) if SEARCH_START_DATE and SEARCH_END_DATE else 1
    query_count = 6 + (1 if STOCK_SECTOR.strip() else 0)
    _PROGRESS_REQUESTS_DONE = 0
    _PROGRESS_REQUESTS_TOTAL = month_count * query_count
    _progress("collection", 0, _PROGRESS_REQUESTS_TOTAL, "Bắt đầu thu thập tin tức...")

    company_news = get_micro_news()
    stock_news = get_stock_news()
    industry_news = get_industry_news()
    macro_news = get_macro_news()
    merged_news = company_news + stock_news + industry_news + macro_news
    print(f"\nTotal collected: {len(merged_news)}")

    dedup_started = time.perf_counter()
    unique_news = remove_duplicates(merged_news)
    dedup_elapsed = time.perf_counter() - dedup_started
    print(f"After deduplication: {len(unique_news)} (took {dedup_elapsed:.2f}s)")

    relevance_started = time.perf_counter()
    total = len(unique_news)
    for index, item in enumerate(unique_news, 1):
        item["relevance"] = calculate_relevance(item)
        item["relevance_weight"] = 1.0 + min(max(item["relevance"], 0), 20) / 20.0
        item["news_type"] = classify_news_type(item)
        if index % 25 == 0 or index == total:
            _progress("relevance", index, total,
                      f"Chấm mức độ liên quan: {index:,}/{total:,} bài.")
    if total == 0:
        _progress("relevance", 1, 1, "Không có bài viết để chấm mức độ liên quan.")
    relevance_elapsed = time.perf_counter() - relevance_started

    top_started = time.perf_counter()
    _progress("top_selection", 0, 1, "Đang xếp hạng và chọn Top News...")
    selected_news = select_top_news(unique_news)
    _progress("top_selection", 1, 1, f"Đã chọn {len(selected_news)} bài phù hợp nhất.")
    print(f"Selected Top {len(selected_news)} News")
    print(f"[PERFORMANCE] relevance={relevance_elapsed:.2f}s; "
          f"top_selection={time.perf_counter() - top_started:.2f}s; "
          f"total_aggregation={time.perf_counter() - started:.2f}s")
    _progress("collection_done", 1, 1,
              f"Hoàn tất: {len(merged_news):,} bài thô → {len(unique_news):,} bài sau loại trùng → {len(selected_news):,} bài được chọn.")

    print(f"Company selected: {sum(1 for x in selected_news if x['news_type'] == 'Company')}")
    print(f"Stock selected: {sum(1 for x in selected_news if x['news_type'] == 'Stock')}")
    print(f"Industry selected: {sum(1 for x in selected_news if x['news_type'] == 'Industry')}")
    print(f"Macro selected: {sum(1 for x in selected_news if x['news_type'] == 'Macro')}")
    print("\n========== SELECTED HEADLINES ==========\n")
    for index, item in enumerate(selected_news, start=1):
        print(f"{index}. [{item['source']}] {item['title']}")
    return selected_news


# =====================================================
# 9. LOAD LOCAL FINBERT
# =====================================================

def load_finbert():

    print(
        "\n========== LOADING LOCAL FINBERT ==========\n"
    )

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1
    )

    print(
        "[OK] Local FinBERT loaded successfully."
    )

    return classifier


# =====================================================
# 10. HUGGING FACE API
# =====================================================

def create_api_client():

    print(
        "\n========== HUGGING FACE API ==========\n"
    )

    token = getpass(
        "Enter Hugging Face token "
        "(Press Enter to use Local): "
    ).strip()

    if not token:

        print(
            "[INFO] No token provided. "
            "Using Local FinBERT."
        )

        return None

    try:

        client = InferenceClient(
            provider=HF_PROVIDER,
            model=MODEL_NAME,
            api_key=token,
            timeout=30
        )

        print(
            "[OK] Hugging Face API client initialized."
        )

        return client

    except Exception as error:

        print(
            "[WARNING] Cannot initialize API:",
            error
        )

        return None


# =====================================================
# 11. NORMALIZE FINBERT PREDICTIONS
# =====================================================

def normalize_predictions(predictions, label_map=None):
    label_map = label_map or {}
    probabilities = {}
    for result in predictions:
        label = result["label"] if isinstance(result, dict) else result.label
        score = result["score"] if isinstance(result, dict) else result.score
        raw_label = str(label).lower()
        normalized_label = label_map.get(raw_label, raw_label)
        if normalized_label.startswith("label_"):
            # PhoBERT FiinGroup: 0=negative, 1=neutral, 2=positive.
            # ProsusAI FinBERT: 0=positive, 1=negative, 2=neutral.
            normalized_label = {
                "label_0": "negative", "label_1": "neutral", "label_2": "positive"
            }.get(normalized_label, normalized_label)
        if normalized_label in {"pos", "positive"}:
            normalized_label = "positive"
        elif normalized_label in {"neg", "negative"}:
            normalized_label = "negative"
        elif normalized_label in {"neu", "neutral"}:
            normalized_label = "neutral"
        probabilities[normalized_label] = float(score)
    required = ["positive", "negative", "neutral"]
    if not all(label in probabilities for label in required):
        raise ValueError(f"Model did not return all three sentiment labels: {probabilities}")
    total = sum(probabilities.values())
    if abs(total - 1.0) > 0.03:
        raise ValueError(f"Invalid probability total: {total:.4f}")
    return probabilities


# 12. SENTIMENT ANALYSIS WITH AUTOMATIC FALLBACK
# =====================================================

def analyze_sentiment(api_client, news, progress_callback=None):
    results = []
    local_en_classifier = None
    local_vi_classifier = None
    api_enabled = api_client is not None

    print("\n========== SENTIMENT ANALYSIS ==========")
    print("[INFO] Vietnamese financial headlines use FiinGroup PhoBERT; English headlines use FinBERT.")

    for index, item in enumerate(news, start=1):
        title = item["title"]
        summary = item.get("summary", "") or ""
        analysis_text = (title + (". " + summary if summary else ""))[:1800]
        language = item.get("language") or detect_language(title)
        probabilities = None
        analysis_method = None

        if language == "vi":
            if local_vi_classifier is None:
                print("[INFO] Loading Vietnamese financial PhoBERT...")
                if progress_callback:
                    progress_callback(index - 1, len(news), "Đang tải mô hình PhoBERT tài chính lần đầu; bước này có thể mất thêm thời gian...")
                local_vi_classifier = pipeline(
                    "text-classification",
                    model=VI_MODEL_NAME,
                    tokenizer=VI_MODEL_NAME,
                    device=-1
                )
            # Giới hạn độ dài đầu vào để tránh lỗi PhoBERT position embeddings
            predictions = local_vi_classifier(
                analysis_text,
                top_k=3,
                truncation=True,
                max_length=256
            )
            probabilities = normalize_predictions(
                predictions,
                label_map={"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
            )
            analysis_method = "Local PhoBERT (Vietnamese financial)"
        else:
            if api_enabled:
                try:
                    predictions = api_client.text_classification(
                        analysis_text, top_k=3, function_to_apply="softmax"
                    )
                    probabilities = normalize_predictions(
                        predictions,
                        label_map={"label_0": "positive", "label_1": "negative", "label_2": "neutral"}
                    )
                    analysis_method = "Hugging Face FinBERT API"
                except Exception as error:
                    print(f"[API ERROR] {type(error).__name__}: {error}")
                    print("[FALLBACK] Switching to Local FinBERT.")
                    api_enabled = False

            if probabilities is None:
                if local_en_classifier is None:
                    if progress_callback:
                        progress_callback(index - 1, len(news), "Đang tải mô hình FinBERT lần đầu; bước này có thể mất thêm thời gian...")
                    local_en_classifier = load_finbert()
                predictions = local_en_classifier(
                    analysis_text, top_k=3, function_to_apply="softmax", truncation=True
                )
                probabilities = normalize_predictions(
                    predictions,
                    label_map={"label_0": "positive", "label_1": "negative", "label_2": "neutral"}
                )
                analysis_method = "Local FinBERT"

        sentiment = max(probabilities, key=probabilities.get)
        sentiment_score = probabilities["positive"] - probabilities["negative"]
        result = {
            "title": title,
            "source": item["source"],
            "published": item["published"].isoformat(),
            "news_type": item.get("news_type", ""),
            "summary": summary,
            "relevance": item.get("relevance", 0),
            "relevance_weight": item.get("relevance_weight", 1.0),
            "language": language,
            "sentiment": sentiment,
            "positive": probabilities["positive"],
            "negative": probabilities["negative"],
            "neutral": probabilities["neutral"],
            "sentiment_score": sentiment_score,
            "analysis_method": analysis_method,
            "link": item["link"],
        }
        results.append(result)
        print(f"\n{index}. [{language}] {title}")
        print(f"Sentiment: {sentiment.upper()} | Score: {sentiment_score:+.4f} | Method: {analysis_method}")
        if progress_callback:
            progress_callback(index, len(news), f"Đã phân tích {index}/{len(news)} bài · {sentiment.upper()} · {analysis_method}")

    return results


# 13. EXPORT CSV AND SUMMARY
# =====================================================

def export_results(results):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    if not results:

        print(
            "[WARNING] No news to export."
        )

        return

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "title",
                "source",
                "published",
                "news_type",
                "summary",
                "relevance",
                "relevance_weight",
                "language",
                "sentiment",
                "positive",
                "negative",
                "neutral",
                "sentiment_score",
                "analysis_method",
                "link"
            ]
        )

        writer.writeheader()

        writer.writerows(results)

    print(
        f"\n[OK] CSV exported: {OUTPUT_FILE}"
    )

    # Sentiment summary

    summary = {
        "positive": 0,
        "negative": 0,
        "neutral": 0
    }

    for item in results:

        summary[item["sentiment"]] += 1

    print(
        "\n========== SENTIMENT SUMMARY =========="
    )

    print(
        f"Total articles: {len(results)}"
    )

    print(
        f"Positive: {summary['positive']}"
    )

    print(
        f"Negative: {summary['negative']}"
    )

    print(
        f"Neutral: {summary['neutral']}"
    )

    # Average sentiment score

    average_score = sum(
        item["sentiment_score"]
        for item in results
    ) / len(results)

    print(
        f"Average Sentiment Score: {average_score:+.4f}"
    )

    # Analysis method summary

    method_summary = {}

    for item in results:

        method = item["analysis_method"]

        method_summary[method] = (
            method_summary.get(method, 0) + 1
        )

    print(
        "\n========== ANALYSIS METHOD SUMMARY =========="
    )

    for method, count in method_summary.items():

        print(
            f"{method}: {count}"
        )

    print(
        "\n========== DEMO COMPLETED =========="
    )


# =====================================================
# 14. MAIN PROGRAM
# =====================================================

def main():

    # Step 1: Aggregate news

    news = aggregate_news()

    if not news:

        print(
            "\n[ERROR] No relevant news found. "
            "Please check your internet connection "
            "or RSS sources."
        )

        return

    # Step 2: Initialize API

    api_client = create_api_client()

    # Step 3: Analyze sentiment

    results = analyze_sentiment(
        api_client,
        news
    )

    # Step 4: Export results

    export_results(results)


if __name__ == "__main__":

    main()
