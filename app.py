from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


DATA_FILE = Path("ncr_ride_bookings.csv")


st.set_page_config(
    page_title="Uber NCR Ride Analytics",
    page_icon="Uber",
    layout="wide",
    initial_sidebar_state="expanded",
)


def image_url(query: str) -> str:
    """Stable Unsplash source URLs keep the app visual without local assets."""
    return f"https://source.unsplash.com/1600x900/?{query.replace(' ', ',')}"


def apply_theme() -> None:
    hero_url = image_url("uber city night traffic")
    st.markdown(
        f"""
        <style>
            :root {{
                --uber-black: #080808;
                --ink: #111827;
                --muted: #6b7280;
                --line: rgba(17, 24, 39, 0.12);
                --green: #2fbf71;
            }}

            .stApp {{
                background:
                    linear-gradient(180deg, rgba(255,255,255,0.90), rgba(246,248,251,0.96)),
                    url("{hero_url}");
                background-size: cover;
                background-position: center top;
                background-attachment: fixed;
                color: var(--ink);
            }}

            [data-testid="stSidebar"] {{
                background: rgba(255, 255, 255, 0.94);
                border-right: 1px solid var(--line);
            }}

            .hero {{
                min-height: 250px;
                display: flex;
                align-items: end;
                padding: 34px;
                border-radius: 8px;
                overflow: hidden;
                background:
                    linear-gradient(90deg, rgba(0,0,0,0.78), rgba(0,0,0,0.30)),
                    url("{image_url("delhi ncr city road ride share")}");
                background-size: cover;
                background-position: center;
                margin-bottom: 22px;
            }}

            .hero h1 {{
                color: white;
                font-size: clamp(2.1rem, 4vw, 4rem);
                line-height: 1;
                margin: 0 0 10px 0;
                letter-spacing: 0;
            }}

            .hero p {{
                color: rgba(255,255,255,0.86);
                font-size: 1.05rem;
                max-width: 760px;
                margin: 0;
            }}

            .metric-card {{
                background: rgba(255,255,255,0.92);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 18px 18px 14px 18px;
                box-shadow: 0 12px 30px rgba(17, 24, 39, 0.08);
                min-height: 112px;
            }}

            .metric-label {{
                color: var(--muted);
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin-bottom: 8px;
            }}

            .metric-value {{
                color: var(--ink);
                font-size: 1.8rem;
                font-weight: 800;
                line-height: 1.1;
            }}

            .metric-note {{
                color: var(--muted);
                font-size: 0.85rem;
                margin-top: 8px;
            }}

            .section-note {{
                color: #4b5563;
                margin-top: -8px;
                margin-bottom: 10px;
            }}

            div[data-testid="stMetric"] {{
                background: rgba(255,255,255,0.9);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 14px;
            }}

            .stPlotlyChart {{
                background: rgba(255,255,255,0.92);
                border: 1px solid var(--line);
                border-radius: 8px;
                padding: 8px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading Uber NCR ride data...")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, low_memory=False)
    df.columns = df.columns.str.strip()

    for col in ["Booking ID", "Customer ID"]:
        if col in df:
            df[col] = df[col].astype(str).str.replace('"', "", regex=False).str.strip()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce").dt.time
    df["DateTime"] = pd.to_datetime(
        df["Date"].dt.strftime("%Y-%m-%d") + " " + df["Time"].astype(str),
        errors="coerce",
    )

    numeric_cols = [
        "Avg VTAT",
        "Avg CTAT",
        "Booking Value",
        "Ride Distance",
        "Driver Ratings",
        "Customer Rating",
        "Incomplete Rides",
    ]
    for col in numeric_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Hour"] = df["DateTime"].dt.hour
    df["Day"] = df["Date"].dt.day_name()
    df["Month"] = df["Date"].dt.to_period("M").astype(str)
    df["Week"] = df["Date"].dt.to_period("W").astype(str)
    df["Is Completed"] = df["Booking Status"].eq("Completed")
    df["Revenue"] = df["Booking Value"].where(df["Is Completed"], 0)
    df["Route"] = df["Pickup Location"].fillna("Unknown") + " to " + df["Drop Location"].fillna("Unknown")
    df["Hour Band"] = pd.cut(
        df["Hour"],
        bins=[-1, 5, 11, 16, 20, 23],
        labels=["Late night", "Morning", "Afternoon", "Evening", "Night"],
    )
    return df


def format_currency(value: float) -> str:
    if pd.isna(value):
        return "Rs. 0"
    if abs(value) >= 1_00_00_000:
        return f"Rs. {value / 1_00_00_000:.2f} Cr"
    if abs(value) >= 1_00_000:
        return f"Rs. {value / 1_00_000:.2f} L"
    return f"Rs. {value:,.0f}"


def format_number(value: float) -> str:
    if pd.isna(value):
        return "0"
    if abs(value) >= 1_00_000:
        return f"{value / 1_00_000:.2f} L"
    return f"{value:,.0f}"


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(color="#111827", family="Inter, Arial, sans-serif"),
        margin=dict(l=28, r=28, t=68, b=92),
        title=dict(y=0.97, x=0.02, xanchor="left", yanchor="top"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            traceorder="normal",
            font=dict(size=11),
            itemwidth=30,
        ),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(17,24,39,0.10)", zeroline=False)
    return fig


def empty_state(message: str) -> None:
    st.info(message)


apply_theme()

if not DATA_FILE.exists():
    st.error(f"Could not find {DATA_FILE}. Keep it in the same folder as app.py.")
    st.stop()

df = load_data()

with st.sidebar:
    st.image("img.webp", use_container_width=True)
    st.title("Dashboard Filters")
    st.caption("Use the controls to explore bookings by date, vehicle, status, city points, and payment mode.")

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    selected_dates = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date, end_date = min_date, max_date

    vehicle_filter = st.multiselect(
        "Vehicle type",
        sorted(df["Vehicle Type"].dropna().unique()),
        default=sorted(df["Vehicle Type"].dropna().unique()),
    )
    status_filter = st.multiselect(
        "Booking status",
        sorted(df["Booking Status"].dropna().unique()),
        default=sorted(df["Booking Status"].dropna().unique()),
    )
    payment_options = sorted(df["Payment Method"].fillna("Missing").unique())
    payment_filter = st.multiselect(
        "Payment method",
        payment_options,
        default=payment_options,
    )
    pickup_filter = st.multiselect(
        "Pickup location",
        sorted(df["Pickup Location"].dropna().unique()),
        default=[],
        placeholder="All pickup locations",
    )
    min_rating = st.slider("Minimum customer rating", 0.0, 5.0, 0.0, 0.1)

mask = (
    (df["Date"].dt.date >= start_date)
    & (df["Date"].dt.date <= end_date)
    & (df["Vehicle Type"].isin(vehicle_filter))
    & (df["Booking Status"].isin(status_filter))
    & (df["Payment Method"].fillna("Missing").isin(payment_filter))
    & (df["Customer Rating"].fillna(0) >= min_rating)
)

if pickup_filter:
    mask &= df["Pickup Location"].isin(pickup_filter)

filtered = df.loc[mask].copy()

st.markdown(
    """
    <div class="hero">
        <div>
            <h1>Uber NCR Ride Analytics</h1>
            <p>Interactive operating dashboard for booking trends, demand hotspots, revenue, cancellations, ride experience, and vehicle performance across NCR.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    empty_state("No rides match the current filters. Adjust the sidebar filters to see analytics.")
    st.stop()

total_bookings = len(filtered)
completed_bookings = int(filtered["Is Completed"].sum())
completion_rate = completed_bookings / total_bookings * 100 if total_bookings else 0
total_revenue = filtered["Revenue"].sum()
avg_distance = filtered["Ride Distance"].mean()
avg_customer_rating = filtered["Customer Rating"].mean()

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    metric_card("Total Bookings", format_number(total_bookings), "All selected ride requests")
with col2:
    metric_card("Completed", format_number(completed_bookings), f"{completion_rate:.1f}% completion rate")
with col3:
    metric_card("Revenue", format_currency(total_revenue), "Completed rides only")
with col4:
    metric_card("Avg Distance", f"{avg_distance:.1f} km" if not pd.isna(avg_distance) else "0 km", "Mean ride distance")
with col5:
    metric_card("Customer Rating", f"{avg_customer_rating:.2f}" if not pd.isna(avg_customer_rating) else "N/A", "Average feedback score")

st.divider()

tab_overview, tab_demand, tab_revenue, tab_experience, tab_data = st.tabs(
    ["Overview", "Demand Hotspots", "Revenue", "Experience", "Data Explorer"]
)

with tab_overview:
    left, right = st.columns((1.4, 1))

    with left:
        daily = (
            filtered.groupby("Date", as_index=False)
            .agg(Bookings=("Booking ID", "count"), Completed=("Is Completed", "sum"), Revenue=("Revenue", "sum"))
            .sort_values("Date")
        )
        fig = px.area(
            daily,
            x="Date",
            y="Bookings",
            title="Daily Booking Demand",
            color_discrete_sequence=["#111827"],
        )
        fig.add_trace(
            go.Scatter(
                x=daily["Date"],
                y=daily["Completed"],
                mode="lines",
                name="Completed",
                line=dict(color="#2fbf71", width=3),
            )
        )
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with right:
        status_counts = filtered["Booking Status"].value_counts().reset_index()
        status_counts.columns = ["Booking Status", "Bookings"]
        fig = px.pie(
            status_counts,
            values="Bookings",
            names="Booking Status",
            hole=0.55,
            title="Booking Status Mix",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(style_fig(fig), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        vehicle_status = (
            filtered.groupby(["Vehicle Type", "Booking Status"])
            .size()
            .reset_index(name="Bookings")
            .sort_values("Bookings", ascending=False)
        )
        fig = px.bar(
            vehicle_status,
            x="Vehicle Type",
            y="Bookings",
            color="Booking Status",
            title="Vehicle Performance by Status",
            barmode="stack",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with c2:
        heat = (
            filtered.pivot_table(
                index="Day",
                columns="Hour",
                values="Booking ID",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
            .fillna(0)
        )
        fig = px.imshow(
            heat,
            title="Demand Heatmap by Day and Hour",
            labels=dict(x="Hour of day", y="Day", color="Bookings"),
            color_continuous_scale="Viridis",
            aspect="auto",
        )
        st.plotly_chart(style_fig(fig), use_container_width=True)

with tab_demand:
    c1, c2 = st.columns(2)

    with c1:
        top_pickups = filtered["Pickup Location"].value_counts().head(15).reset_index()
        top_pickups.columns = ["Pickup Location", "Bookings"]
        fig = px.bar(
            top_pickups,
            x="Bookings",
            y="Pickup Location",
            orientation="h",
            title="Top Pickup Locations",
            color="Bookings",
            color_continuous_scale="Tealgrn",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with c2:
        top_drops = filtered["Drop Location"].value_counts().head(15).reset_index()
        top_drops.columns = ["Drop Location", "Bookings"]
        fig = px.bar(
            top_drops,
            x="Bookings",
            y="Drop Location",
            orientation="h",
            title="Top Drop Locations",
            color="Bookings",
            color_continuous_scale="Blues",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_fig(fig), use_container_width=True)

    route_counts = filtered["Route"].value_counts().head(12).reset_index()
    route_counts.columns = ["Route", "Bookings"]
    fig = px.treemap(
        route_counts,
        path=["Route"],
        values="Bookings",
        title="Most Popular Routes",
        color="Bookings",
        color_continuous_scale="Greens",
    )
    st.plotly_chart(style_fig(fig, height=430), use_container_width=True)

    hour_band = filtered.groupby(["Hour Band", "Vehicle Type"], observed=True).size().reset_index(name="Bookings")
    fig = px.bar(
        hour_band,
        x="Hour Band",
        y="Bookings",
        color="Vehicle Type",
        title="Vehicle Demand Across the Day",
        barmode="group",
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    st.plotly_chart(style_fig(fig), use_container_width=True)

with tab_revenue:
    completed = filtered[filtered["Is Completed"]].copy()
    if completed.empty:
        empty_state("Revenue charts need completed bookings in the current filter selection.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            vehicle_revenue = (
                completed.groupby("Vehicle Type", as_index=False)
                .agg(Revenue=("Revenue", "sum"), AvgFare=("Booking Value", "mean"), Rides=("Booking ID", "count"))
                .sort_values("Revenue", ascending=False)
            )
            fig = px.bar(
                vehicle_revenue,
                x="Vehicle Type",
                y="Revenue",
                color="AvgFare",
                title="Revenue by Vehicle Type",
                text="Rides",
                color_continuous_scale="Mint",
            )
            st.plotly_chart(style_fig(fig), use_container_width=True)

        with c2:
            payment_revenue = (
                completed.groupby("Payment Method", as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False)
            )
            fig = px.pie(
                payment_revenue,
                values="Revenue",
                names="Payment Method",
                title="Revenue by Payment Method",
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            st.plotly_chart(style_fig(fig), use_container_width=True)

        sampled = completed.sample(min(5000, len(completed)), random_state=7)
        fig = px.scatter(
            sampled,
            x="Ride Distance",
            y="Booking Value",
            color="Vehicle Type",
            size="Booking Value",
            hover_data=["Pickup Location", "Drop Location", "Payment Method"],
            title="Fare vs Ride Distance",
            color_discrete_sequence=px.colors.qualitative.Dark24,
        )
        st.plotly_chart(style_fig(fig, height=440), use_container_width=True)

        monthly = completed.groupby(["Month", "Vehicle Type"], as_index=False)["Revenue"].sum()
        fig = px.line(
            monthly,
            x="Month",
            y="Revenue",
            color="Vehicle Type",
            markers=True,
            title="Monthly Revenue Trend by Vehicle",
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

with tab_experience:
    c1, c2 = st.columns(2)

    with c1:
        rating_df = filtered.dropna(subset=["Driver Ratings", "Customer Rating"])
        if rating_df.empty:
            empty_state("No rating records are available in this filter selection.")
        else:
            fig = px.box(
                rating_df,
                x="Vehicle Type",
                y="Customer Rating",
                color="Vehicle Type",
                title="Customer Rating Distribution by Vehicle",
                color_discrete_sequence=px.colors.qualitative.Set3,
            )
            st.plotly_chart(style_fig(fig), use_container_width=True)

    with c2:
        wait_df = filtered.dropna(subset=["Avg VTAT", "Avg CTAT"])
        if wait_df.empty:
            empty_state("No VTAT or CTAT records are available in this filter selection.")
        else:
            wait_summary = (
                wait_df.groupby("Vehicle Type", as_index=False)
                .agg(VTAT=("Avg VTAT", "mean"), CTAT=("Avg CTAT", "mean"))
                .melt(id_vars="Vehicle Type", var_name="Metric", value_name="Minutes")
            )
            fig = px.bar(
                wait_summary,
                x="Vehicle Type",
                y="Minutes",
                color="Metric",
                barmode="group",
                title="Average Vehicle and Customer Turnaround Time",
                color_discrete_map={"VTAT": "#111827", "CTAT": "#2fbf71"},
            )
            st.plotly_chart(style_fig(fig), use_container_width=True)

    cancel_driver = (
        filtered[filtered["Booking Status"].eq("Cancelled by Driver")]["Driver Cancellation Reason"]
        .dropna()
        .astype(str)
        .value_counts()
        .head(10)
        .reset_index()
    )
    cancel_driver.columns = ["Reason", "Bookings"] if not cancel_driver.empty else ["Reason", "Bookings"]

    incomplete = (
        filtered[filtered["Booking Status"].eq("Incomplete")]["Incomplete Rides Reason"]
        .dropna()
        .astype(str)
        .value_counts()
        .head(10)
        .reset_index()
    )
    incomplete.columns = ["Reason", "Bookings"] if not incomplete.empty else ["Reason", "Bookings"]

    c3, c4 = st.columns(2)
    with c3:
        if cancel_driver.empty:
            empty_state("No driver cancellation reasons in the current selection.")
        else:
            fig = px.bar(
                cancel_driver,
                x="Bookings",
                y="Reason",
                orientation="h",
                title="Top Driver Cancellation Reasons",
                color="Bookings",
                color_continuous_scale="Reds",
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_fig(fig), use_container_width=True)

    with c4:
        if incomplete.empty:
            empty_state("No incomplete ride reasons in the current selection.")
        else:
            fig = px.bar(
                incomplete,
                x="Bookings",
                y="Reason",
                orientation="h",
                title="Top Incomplete Ride Reasons",
                color="Bookings",
                color_continuous_scale="Oranges",
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_fig(fig), use_container_width=True)

with tab_data:
    st.subheader("Filtered Data")
    st.markdown(
        '<p class="section-note">Search, sort, and export the filtered booking records for deeper analysis.</p>',
        unsafe_allow_html=True,
    )

    search_text = st.text_input("Search booking, customer, pickup, drop, vehicle, or payment")
    display = filtered.copy()
    if search_text:
        text_cols = ["Booking ID", "Customer ID", "Pickup Location", "Drop Location", "Vehicle Type", "Payment Method"]
        search_mask = np.zeros(len(display), dtype=bool)
        for col in text_cols:
            search_mask |= display[col].fillna("").astype(str).str.contains(search_text, case=False, regex=False)
        display = display.loc[search_mask]

    st.dataframe(
        display[
            [
                "Date",
                "Time",
                "Booking ID",
                "Booking Status",
                "Customer ID",
                "Vehicle Type",
                "Pickup Location",
                "Drop Location",
                "Booking Value",
                "Ride Distance",
                "Driver Ratings",
                "Customer Rating",
                "Payment Method",
            ]
        ].sort_values("Date", ascending=False),
        use_container_width=True,
        height=520,
    )

    csv = display.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered data",
        data=csv,
        file_name="uber_ncr_filtered_bookings.csv",
        mime="text/csv",
    )

st.caption("Built with Streamlit, pandas, and Plotly. Visuals update instantly from the sidebar filters.")
