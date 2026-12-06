import contextlib
import io
import time as time_module
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt
import demo_news_finbert as backend


st.set_page_config(
    page_title="Vietnam Stock News Analyzer",
    page_icon="📰",
    layout="wide",
)

st.title("🇻🇳 Vietnam Stock News Analyzer")
# Sidebar controls
st.sidebar.header("Cổ phiếu cần phân tích")
ticker = st.sidebar.text_input("Mã cổ phiếu", value="FPT", max_chars=12).strip().upper()
st.sidebar.header("Thiết lập tìm kiếm")
today = date.today()
default_start = today - timedelta(days=7)

start_date = st.sidebar.date_input(
    "Ngày bắt đầu",
    value=default_start,
    help="Chỉ giữ các bài có thời gian xuất bản từ ngày này.",
)
end_date = st.sidebar.date_input(
    "Ngày kết thúc",
    value=today,
    help="Ngày kết thúc được tính hết 23:59:59 theo UTC.",
)

news_type_choice = st.sidebar.selectbox(
    "Phạm vi tin cần thu thập",
    ["Cả 4 nhóm tin", "Chỉ tin doanh nghiệp", "Chỉ tin cổ phiếu", "Chỉ tin ngành", "Chỉ tin vĩ mô"],
)
max_articles = st.sidebar.slider(
    "Số bài báo tối đa đưa vào phân tích",
    min_value=1,
    max_value=500,
    value=100,
    step=10,
    help="Thu thập theo 4 nhóm: doanh nghiệp, cổ phiếu, ngành và vĩ mô; giới hạn số bài được phân tích.",
)
analysis_mode = st.sidebar.radio(
    "Phương thức phân tích",
    ["FinBERT Local", "Hugging Face API (có Local fallback)"],
)
api_token = ""
if analysis_mode.startswith("Hugging Face"):
    api_token = st.sidebar.text_input(
        "Hugging Face token",
        type="password",
        help="Token chỉ dùng trong phiên chạy hiện tại; không ghi vào file CSV.",
    )

if not ticker:
    st.error("Bạn cần nhập mã cổ phiếu, ví dụ FPT, VCB, CTG hoặc HPG.")
    st.stop()

if start_date > end_date:
    st.error("Ngày bắt đầu không được sau ngày kết thúc.")
    st.stop()

run = st.button("🔎 Thu thập tin và phân tích", type="primary")

if run:
    start_dt = datetime.combine(start_date, time.min).replace(tzinfo=timezone.utc)
    end_dt = datetime.combine(end_date, time.max).replace(tzinfo=timezone.utc)

    # Adapt the user's existing backend settings for this run.
    original_is_recent = backend.is_recent
    original_max_news = backend.MAX_NEWS
    original_ticker = backend.STOCK_TICKER
    original_company = backend.STOCK_COMPANY
    original_sector = backend.STOCK_SECTOR
    original_aliases = backend.STOCK_ALIASES
    original_filter = backend.NEWS_TYPE_FILTER

    def in_selected_period(item):
        published = item.get("published")
        return published is not None and start_dt <= published <= end_dt

    backend.is_recent = in_selected_period
    backend.SEARCH_START_DATE = start_date
    backend.SEARCH_END_DATE = end_date
    backend.MAX_NEWS = int(max_articles)
    backend.apply_stock_profile(ticker)
    backend.NEWS_TYPE_FILTER = {
        "Chỉ tin doanh nghiệp": "Company",
        "Chỉ tin cổ phiếu": "Stock",
        "Chỉ tin ngành": "Industry",
        "Chỉ tin vĩ mô": "Macro",
    }.get(news_type_choice)

    # Live progress: show each RSS request/month and each AI inference result.
    log_buffer = io.StringIO()
    progress_area = st.container()
    with progress_area:
        st.markdown("### Tiến trình xử lý")
        phase_label = st.empty()
        progress_bar = st.progress(0)
        detail_label = st.empty()
        elapsed_label = st.empty()
    started_at = time_module.monotonic()

    def update_progress(phase, completed, total, message):
        total = max(int(total or 0), 1)
        completed = max(0, min(int(completed or 0), total))
        progress_bar.progress(completed / total)
        phase_names = {
            "collection": "1/3 · Thu thập tin tức",
            "dedup_exact": "2/3 · Loại tin trùng chính xác",
            "dedup_fuzzy": "2/3 · So khớp tin gần trùng",
            "relevance": "2/3 · Chấm mức độ liên quan",
            "top_selection": "2/3 · Xếp hạng và chọn Top News",
            "filter": "2/3 · Lọc và loại bỏ tin trùng",
            "collection_done": "Hoàn tất thu thập và lọc",
            "analysis": "3/3 · Phân tích cảm xúc bằng AI",
        }
        phase_label.markdown(f"**{phase_names.get(phase, phase)}**")
        detail_label.write(message)
        elapsed_label.caption(f"Thời gian đã chạy: {time_module.monotonic() - started_at:.0f} giây")

    backend.PROGRESS_CALLBACK = update_progress
    try:
        with contextlib.redirect_stdout(log_buffer):
            selected = backend.aggregate_news()

        if not selected:
            st.session_state["demo_results"] = []
            st.session_state["demo_articles"] = []
            st.session_state["demo_logs"] = log_buffer.getvalue()
            st.warning("Không tìm thấy bài báo phù hợp với bộ lọc đã chọn.")
        else:
            api_client = None
            if analysis_mode.startswith("Hugging Face") and api_token.strip():
                api_client = backend.InferenceClient(
                    provider=backend.HF_PROVIDER,
                    model=backend.MODEL_NAME,
                    api_key=api_token.strip(),
                    timeout=30,
                )

            phase_label.markdown("**3/3 · Phân tích cảm xúc bằng AI**")
            detail_label.write(f"Chuẩn bị phân tích {len(selected)} bài báo...")
            analysis_bar = st.progress(0)
            analysis_status = st.empty()
            analysis_elapsed = st.empty()

            def update_analysis_progress(completed, total, message):
                analysis_bar.progress(completed / max(total, 1))
                analysis_status.write(message)
                analysis_elapsed.caption(f"Thời gian đã chạy: {time_module.monotonic() - started_at:.0f} giây")

            with contextlib.redirect_stdout(log_buffer):
                analyzed = backend.analyze_sentiment(
                    api_client, selected,
                    progress_callback=update_analysis_progress
                )
            phase_label.markdown("**Hoàn tất · Phân tích cảm xúc**")
            detail_label.write(f"Đã phân tích thành công {len(analyzed)}/{len(selected)} bài.")
            progress_bar.progress(1.0)

            st.session_state["selected_ticker"] = ticker
            st.session_state["demo_results"] = analyzed
            st.session_state["demo_articles"] = selected
            st.session_state["demo_logs"] = log_buffer.getvalue()
            st.session_state["demo_period"] = (
                str(start_date), str(end_date)
            )
            st.session_state["demo_max_articles"] = int(max_articles)
    except Exception as exc:
        st.error(f"Pipeline gặp lỗi: {type(exc).__name__}: {exc}")
        st.code(log_buffer.getvalue()[-8000:])
    finally:
        backend.PROGRESS_CALLBACK = None
        backend.is_recent = original_is_recent
        backend.SEARCH_START_DATE = None
        backend.SEARCH_END_DATE = None
        backend.MAX_NEWS = original_max_news
        backend.STOCK_TICKER = original_ticker
        backend.STOCK_COMPANY = original_company
        backend.STOCK_SECTOR = original_sector
        backend.STOCK_ALIASES = original_aliases
        backend.NEWS_TYPE_FILTER = original_filter


results = st.session_state.get("demo_results", [])
if results:
    df = pd.DataFrame(results)
    df["published"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    df["published_display"] = df["published"].dt.strftime("%Y-%m-%d %H:%M UTC")

    st.divider()
    st.subheader(f"Tổng quan kết quả: {st.session_state.get('selected_ticker', '')}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bài báo được phân tích", len(df))
    c2.metric("Positive", int((df["sentiment"] == "positive").sum()))
    c3.metric("Negative", int((df["sentiment"] == "negative").sum()))
    c4.metric("Neutral", int((df["sentiment"] == "neutral").sum()))

    weighted_score, group_scores = backend.calculate_weighted_sentiment(results)
    if weighted_score is not None:
        st.metric("Sentiment Score tổng hợp (có trọng số)", f"{weighted_score:+.4f}")
    st.caption(
        "Điểm phản ánh sắc thái tích cực/tiêu cực của nội dung tin, không phải dự báo chắc chắn "
        "chiều biến động giá cổ phiếu. Trong từng nhóm, bài có mức liên quan cao hơn được "
        "tăng trọng số vừa phải; sau đó áp dụng trọng số 40/30/20/10 cho bốn nhóm."
    )
    period = st.session_state.get("demo_period")
    if period:
        st.caption(
            f"Mã cổ phiếu: {st.session_state.get('selected_ticker', '')} · "
            f"Khoảng ngày: {period[0]} đến {period[1]} · "
            f"Giới hạn phân tích: {st.session_state.get('demo_max_articles', len(df))} bài"
        )

    tab_articles, tab_analysis, tab_stats, tab_logs = st.tabs(
        ["🗞️ News Explorer", "🧠 Phân tích cảm xúc", "📊 Thống kê", "⚙️ Pipeline"]
    )

    with tab_articles:
        st.write(
            "Danh sách bài báo đã thực sự được đưa vào mô hình phân tích. "
            "Bạn có thể lọc theo nguồn, nhóm tin, nhãn sentiment hoặc tìm theo tiêu đề."
        )

        source_options = sorted(df["source"].dropna().astype(str).unique().tolist())
        type_options = sorted(df["news_type"].dropna().astype(str).unique().tolist())
        sentiment_options = sorted(df["sentiment"].dropna().astype(str).str.lower().unique().tolist())

        f1, f2, f3 = st.columns(3)
        with f1:
            source_filter = st.multiselect(
                "Nguồn tin", source_options, default=source_options
            )
        with f2:
            type_filter = st.multiselect(
                "Nhóm tin", type_options, default=type_options
            )
        with f3:
            sentiment_filter = st.multiselect(
                "Sentiment", sentiment_options, default=sentiment_options,
                format_func=lambda x: x.capitalize()
            )

        search_text = st.text_input("Tìm kiếm tiêu đề", placeholder="Nhập từ khóa...")
        filtered = df[
            df["source"].astype(str).isin(source_filter)
            & df["news_type"].astype(str).isin(type_filter)
            & df["sentiment"].astype(str).str.lower().isin(sentiment_filter)
            & df["title"].astype(str).str.contains(search_text, case=False, na=False)
        ].copy()

        st.caption(f"Hiển thị {len(filtered)} / {len(df)} bài báo")
        if filtered.empty:
            st.info("Không có bài báo phù hợp với bộ lọc.")
        else:
            table = filtered[
                ["title", "source", "published_display", "news_type", "sentiment", "link"]
            ].copy()
            table.columns = [
                "Tiêu đề", "Nguồn", "Ngày đăng", "Nhóm tin", "Sentiment", "Bài gốc"
            ]
            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Bài gốc": st.column_config.LinkColumn(
                        "Bài báo gốc", display_text="Mở bài báo ↗"
                    )
                },
            )

            st.divider()
            st.markdown("#### Chi tiết bài báo")
            choices = filtered.index.tolist()
            selected_idx = st.selectbox(
                "Chọn bài báo để xem phân tích",
                choices,
                format_func=lambda idx: (
                    f"{filtered.loc[idx, 'published_display']} · "
                    f"{str(filtered.loc[idx, 'sentiment']).capitalize()} · "
                    f"{filtered.loc[idx, 'title']}"
                ),
                key="article_detail_choice",
            )
            item = df.loc[selected_idx]
            st.markdown(f"**{item.get('title', 'Không có tiêu đề')}**")
            if item.get("summary"):
                st.caption("Tóm tắt được cung cấp kèm theo RSS (nếu có)")
                st.write(str(item.get("summary")))
            d1, d2, d3 = st.columns(3)
            d1.metric("Nguồn", str(item.get("source", "N/A")))
            d2.metric("Ngày đăng", str(item.get("published_display", "N/A")))
            d3.metric("Sentiment", str(item.get("sentiment", "N/A")).capitalize())

            score = item.get("sentiment_score")
            if pd.notna(score):
                st.metric("Sentiment Score", f"{float(score):+.4f}")

            p1, p2, p3 = st.columns(3)
            for col, label in zip(
                [p1, p2, p3], ["positive", "negative", "neutral"]
            ):
                value = item.get(label)
                col.metric(
                    label.capitalize(),
                    f"{float(value):.2%}" if pd.notna(value) else "N/A"
                )

            if item.get("analysis_method"):
                st.caption(f"Phương thức phân tích: {item.get('analysis_method')}")
            if item.get("link"):
                st.link_button("Đọc bài báo gốc ↗", str(item.get("link")))

    with tab_analysis:
        st.write("Xác suất của cả ba nhãn do FinBERT trả về.")
        result_view = df[
            [
                "title", "sentiment", "positive", "negative", "neutral",
                "sentiment_score", "analysis_method"
            ]
        ].copy()
        result_view.columns = [
            "Tiêu đề", "Nhãn", "Positive", "Negative", "Neutral",
            "Sentiment Score", "Phương thức"
        ]
        for col in ["Positive", "Negative", "Neutral"]:
            result_view[col] = result_view[col].map(
                lambda x: f"{x:.2%}" if pd.notna(x) else ""
            )
        result_view["Sentiment Score"] = result_view[
            "Sentiment Score"
        ].map(lambda x: f"{x:+.4f}" if pd.notna(x) else "")
        st.dataframe(result_view, use_container_width=True, hide_index=True)

    with tab_stats:
        st.markdown("### Điểm sentiment theo nhóm và trọng số")
        weight_rows = []
        present_weight = sum(backend.NEWS_GROUP_WEIGHTS[k] for k in group_scores)
        group_labels = {"Company": "Doanh nghiệp", "Stock": "Cổ phiếu", "Industry": "Ngành", "Macro": "Vĩ mô"}
        for kind, base_weight in backend.NEWS_GROUP_WEIGHTS.items():
            score = group_scores.get(kind)
            normalized_weight = (base_weight / present_weight) if present_weight and score is not None else 0
            weight_rows.append({
                "Nhóm tin": group_labels[kind],
                "Trọng số gốc": f"{base_weight:.0%}",
                "Trọng số thực tế": f"{normalized_weight:.1%}" if score is not None else "—",
                "Số bài": int((df["news_type"] == kind).sum()),
                "Sentiment Score": f"{score:+.4f}" if score is not None else "Không có dữ liệu",
            })
        st.dataframe(pd.DataFrame(weight_rows), use_container_width=True, hide_index=True)
        left, right = st.columns(2)
        with left:
            st.markdown("**Phân bố nhãn cảm xúc**")
            counts = df["sentiment"].value_counts()
            st.bar_chart(counts)
        with right:
            st.markdown("**Số bài theo nhóm tin**")
            type_counts = df["news_type"].value_counts()
            st.bar_chart(type_counts)

        st.markdown("### Sentiment Score – Moving Average")
        st.caption(
            "Chỉ báo được tính từ điểm sentiment có trọng số theo mức liên quan của bài "
            "trong từng nhóm, sau đó kết hợp trọng số nhóm và lấy trung bình trượt theo ngày lịch. "
            "Ngày không có bài báo không được gán "
            "điểm 0 và không tham gia mẫu số; trục thời gian vẫn hiển thị đầy đủ từng ngày."
        )

        controls_left, controls_right = st.columns(2)
        with controls_left:
            ma_window = st.selectbox(
                "Cửa sổ trung bình trượt (ngày lịch)",
                options=[3, 5, 7, 14, 30],
                index=2,
                help="Mỗi ngày tính trung bình từ các ngày có dữ liệu trong N ngày lịch gần nhất.",
            )
        with controls_right:
            alert_threshold = st.slider(
                "Ngưỡng đánh dấu sentiment cực đoan",
                min_value=0.50,
                max_value=0.95,
                value=0.70,
                step=0.05,
                help="Đánh dấu khi đường trung bình trượt vượt +ngưỡng hoặc thấp hơn -ngưỡng.",
            )

        dated = df.dropna(subset=["published"]).copy()
        dated["sentiment_score"] = pd.to_numeric(
            dated["sentiment_score"], errors="coerce"
        )
        dated = dated.dropna(subset=["sentiment_score"])

        if not dated.empty:
            period = st.session_state.get("demo_period")
            if period:
                calendar = pd.date_range(
                    start=pd.Timestamp(period[0]),
                    end=pd.Timestamp(period[1]),
                    freq="D",
                    tz="UTC",
                )
            else:
                calendar = pd.date_range(
                    start=dated["published"].min().normalize(),
                    end=dated["published"].max().normalize(),
                    freq="D",
                )

            dated["calendar_day"] = dated["published"].dt.floor("D")
            if "relevance_weight" in dated.columns:
                dated["relevance_weight"] = pd.to_numeric(
                    dated["relevance_weight"], errors="coerce"
                ).fillna(1.0)
            else:
                dated["relevance_weight"] = 1.0
            dated["weighted_score_part"] = dated["sentiment_score"] * dated["relevance_weight"]
            grouped_daily = dated.groupby(["calendar_day", "news_type"]).agg(
                weighted_score_part=("weighted_score_part", "sum"),
                relevance_weight_sum=("relevance_weight", "sum"),
            )
            group_daily = (
                grouped_daily["weighted_score_part"] / grouped_daily["relevance_weight_sum"]
            ).unstack()
            daily_rows = []
            for day, row in group_daily.iterrows():
                available = {kind: float(row[kind]) for kind in backend.NEWS_GROUP_WEIGHTS
                             if kind in row.index and pd.notna(row[kind])}
                total_weight = sum(backend.NEWS_GROUP_WEIGHTS[k] for k in available)
                day_score = (sum(available[k] * backend.NEWS_GROUP_WEIGHTS[k] / total_weight
                                 for k in available) if total_weight else float("nan"))
                daily_rows.append({"calendar_day": day, "Daily_Sentiment": day_score})
            daily = pd.DataFrame(daily_rows).set_index("calendar_day")
            daily["Article_Count"] = dated.groupby("calendar_day")["sentiment_score"].count()
            daily = daily.reindex(calendar)
            daily["Article_Count"] = daily["Article_Count"].fillna(0).astype(int)

            # Rolling average on calendar days. Missing-news days are excluded
            # from the mean (not treated as zero); the rolling value is carried
            # forward only after a window has no observations, keeping the line continuous.
            daily["MA_Sentiment"] = daily["Daily_Sentiment"].rolling(
                window=int(ma_window), min_periods=1
            ).mean()
            daily["MA_Sentiment"] = daily["MA_Sentiment"].ffill()
            daily["Rolling_Article_Count"] = daily["Article_Count"].rolling(
                window=int(ma_window), min_periods=1
            ).sum().astype(int)
            daily = daily.reset_index(names="Date")
            daily["Alert"] = ""
            daily.loc[daily["MA_Sentiment"] >= alert_threshold, "Alert"] = "Sentiment cao"
            daily.loc[daily["MA_Sentiment"] <= -alert_threshold, "Alert"] = "Sentiment thấp"
            daily["Alert_Point"] = daily["MA_Sentiment"].where(daily["Alert"] != "")

            line = alt.Chart(daily).mark_line(
                color="#3B82F6", strokeWidth=2.5, point=False
            ).encode(
                x=alt.X("Date:T", title="Ngày", axis=alt.Axis(format="%d/%m", labelAngle=0)),
                y=alt.Y(
                    "MA_Sentiment:Q",
                    title=f"Sentiment MA ({ma_window} ngày)",
                    scale=alt.Scale(domain=[-1, 1]),
                ),
                tooltip=[
                    alt.Tooltip("Date:T", title="Ngày", format="%d/%m/%Y"),
                    alt.Tooltip("MA_Sentiment:Q", title="MA Sentiment", format="+.4f"),
                    alt.Tooltip("Daily_Sentiment:Q", title="Sentiment ngày", format="+.4f"),
                    alt.Tooltip("Article_Count:Q", title="Số bài trong ngày", format="d"),
                    alt.Tooltip("Rolling_Article_Count:Q", title=f"Số bài trong cửa sổ {ma_window} ngày", format="d"),
                    alt.Tooltip("Alert:N", title="Cảnh báo"),
                ],
            )
            high_rule = alt.Chart(pd.DataFrame({"level": [alert_threshold]})).mark_rule(
                color="#16A34A", strokeDash=[5, 4], opacity=0.8
            ).encode(y="level:Q")
            low_rule = alt.Chart(pd.DataFrame({"level": [-alert_threshold]})).mark_rule(
                color="#DC6B55", strokeDash=[5, 4], opacity=0.8
            ).encode(y="level:Q")
            zero_rule = alt.Chart(pd.DataFrame({"level": [0]})).mark_rule(
                color="gray", strokeDash=[2, 3], opacity=0.6
            ).encode(y="level:Q")
            alerts = alt.Chart(daily[daily["Alert"] != ""]).mark_point(
                filled=True, size=90, stroke="white", strokeWidth=1
            ).encode(
                x="Date:T",
                y="Alert_Point:Q",
                color=alt.Color(
                    "Alert:N",
                    scale=alt.Scale(
                        domain=["Sentiment cao", "Sentiment thấp"],
                        range=["#16A34A", "#DC6B55"],
                    ),
                    legend=alt.Legend(title="Điểm cực đoan"),
                ),
                tooltip=[
                    alt.Tooltip("Date:T", title="Ngày", format="%d/%m/%Y"),
                    alt.Tooltip("MA_Sentiment:Q", title="MA Sentiment", format="+.4f"),
                    alt.Tooltip("Alert:N", title="Cảnh báo"),
                ],
            )
            chart = (high_rule + low_rule + zero_rule + line + alerts).properties(
                height=320
            ).interactive()
            st.altair_chart(chart, use_container_width=True)
            st.caption(
                f"Đường xanh: MA {ma_window} ngày lịch · "
                f"Đường chấm: ngưỡng ±{alert_threshold:.2f} · "
                "Chấm xanh/đỏ: sentiment vượt ngưỡng cao/thấp. "
                "Nếu cửa sổ không có tin, đường giữ giá trị MA gần nhất để tránh đứt đoạn; "
                "tooltip cho biết số bài trong cửa sổ."
            )

            daily_table = daily[[
                "Date", "Article_Count", "Daily_Sentiment",
                "Rolling_Article_Count", "MA_Sentiment", "Alert"
            ]].copy()
            daily_table.columns = [
                "Ngày", "Số bài trong ngày", "Sentiment trung bình ngày",
                f"Số bài trong cửa sổ {ma_window} ngày",
                f"MA Sentiment {ma_window} ngày", "Cảnh báo"
            ]
            for col in ["Sentiment trung bình ngày", f"MA Sentiment {ma_window} ngày"]:
                daily_table[col] = daily_table[col].map(
                    lambda value: f"{value:+.4f}" if pd.notna(value) else ""
                )
            daily_table["Ngày"] = pd.to_datetime(daily_table["Ngày"]).dt.strftime("%Y-%m-%d")
            st.dataframe(daily_table, use_container_width=True, hide_index=True)
        else:
            st.info("Không có dữ liệu ngày đăng hoặc Sentiment Score hợp lệ để thống kê.")

    with tab_logs:
        st.text_area(
            "Log thu thập và phân tích",
            value=st.session_state.get("demo_logs", ""),
            height=350,
        )

    csv_bytes = df.drop(columns=["published_display"], errors="ignore").to_csv(
        index=False, encoding="utf-8-sig"
    ).encode("utf-8-sig")
    st.download_button(
        "⬇️ Tải kết quả CSV",
        data=csv_bytes,
        file_name="news_sentiment_results.csv",
        mime="text/csv",
    )
else:
    st.divider()
    st.subheader("Cách sử dụng")
    st.markdown(
        """
        1. Nhập mã cổ phiếu cần phân tích.
        2. Chọn ngày bắt đầu, ngày kết thúc và nhóm tin cần phân tích.
        3. Backend tìm kiếm theo từng tháng trong khoảng ngày đã chọn; chọn số bài tối đa muốn đưa vào phân tích.
        4. Chọn phương thức Hugging Face API cho tin tiếng Anh (nếu có quyền).
           Tin tiếng Việt sẽ chạy PhoBERT tài chính trên máy.
        5. Nhấn **Thu thập tin và phân tích**.
        6. Mở tab **News Explorer** để xem tiêu đề, nguồn, ngày đăng
           và liên kết bài báo gốc.
        """
    )
    st.caption(
        "Lưu ý: lần chạy đầu tiên có thể tải cả ProsusAI/finbert và "
        "FiinGroup/phobert-finetuned; dung lượng và thời gian tải có thể đáng kể."
    )
