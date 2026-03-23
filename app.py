import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc
)
from mlxtend.frequent_patterns import apriori, association_rules

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Cricket AI Dashboard",
    page_icon="🏏",
    layout="wide",
)

st.title("🏏 Smart Cricket Pods: Data-Driven Founder's Dashboard")
st.markdown("---")

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        return pd.read_csv("dataset.csv")
    except FileNotFoundError:
        st.error("❌ dataset.csv not found. Run the generator script first, then re-upload both files.")
        return None

df = load_data()

if df is None:
    st.stop()

# ── Sidebar navigation ────────────────────────────────────────────────────────
menu = st.sidebar.selectbox(
    "Navigate Analysis",
    [
        "📊 Market Overview",
        "🎯 Customer Segmentation",
        "🔗 Buying Patterns",
        "🔮 Predictive Analytics",
        "🚀 Lead Scorer",
    ],
)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. MARKET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if menu == "📊 Market Overview":
    st.header("📊 Market Descriptive Analysis")

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Respondents", f"{len(df):,}")
    k2.metric("Overall Conversion", f"{df['Conversion'].mean():.1%}")
    k3.metric("Avg Max Price (₹)", f"₹{df['Max_Price_30min'].mean():.0f}")
    k4.metric("High Income (>5L)", f"{(df['Income_Bracket']=='Above 5L').mean():.1%}")

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        fig = px.pie(
            df, names="City_Tier",
            title="Respondents by City Tier",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df, x="Age", color="Gender",
            title="Age & Gender Distribution",
            barmode="overlay", opacity=0.75,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig.update_layout(margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        income_order = ["Below 50k", "50k-1L", "1L-2.5L", "2.5L-5L", "Above 5L"]
        fig = px.box(
            df, x="Income_Bracket", y="Max_Price_30min",
            title="Income vs. Spending Power",
            category_orders={"Income_Bracket": income_order},
            color="Income_Bracket",
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig.update_layout(showlegend=False, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    col4, col5 = st.columns(2)
    with col4:
        occ_counts = df["Occupation"].value_counts().reset_index()
        occ_counts.columns = ["Occupation", "Count"]
        fig = px.bar(
            occ_counts, x="Count", y="Occupation", orientation="h",
            title="Respondents by Occupation",
            color="Occupation",
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        fig.update_layout(showlegend=False, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    with col5:
        pf_counts = df["Practice_Frequency"].value_counts().reset_index()
        pf_counts.columns = ["Frequency", "Count"]
        fig = px.bar(
            pf_counts, x="Frequency", y="Count",
            title="Practice Frequency",
            color="Frequency",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.update_layout(showlegend=False, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 2. CUSTOMER SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════
elif menu == "🎯 Customer Segmentation":
    st.header("🎯 Prescriptive: Customer Persona Clustering")
    st.write("Grouping customers by Tech Comfort × Spending Power using K-Means (k=4).")

    n_clusters = st.slider("Number of clusters", 2, 6, 4)

    X_cluster = df[["Tech_Comfort", "Max_Price_30min"]].copy()
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_seg = df.copy()
    df_seg["Cluster"] = kmeans.fit_predict(X_cluster).astype(str)

    fig = px.scatter(
        df_seg,
        x="Tech_Comfort", y="Max_Price_30min",
        color="Cluster",
        hover_data=["Occupation", "City_Tier", "Income_Bracket"],
        title=f"{n_clusters} Customer Personas Identified",
        opacity=0.7,
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig.update_layout(margin=dict(t=50, b=0, l=0, r=0))
    st.plotly_chart(fig, use_container_width=True)

    # Cluster summary table
    st.subheader("Cluster Profiles")
    summary = (
        df_seg.groupby("Cluster")
        .agg(
            Count=("Conversion", "count"),
            Avg_Tech_Comfort=("Tech_Comfort", "mean"),
            Avg_Max_Price=("Max_Price_30min", "mean"),
            Conversion_Rate=("Conversion", "mean"),
        )
        .round(2)
        .reset_index()
    )
    summary["Avg_Max_Price"] = summary["Avg_Max_Price"].map("₹{:.0f}".format)
    summary["Conversion_Rate"] = summary["Conversion_Rate"].map("{:.1%}".format)
    st.dataframe(summary, use_container_width=True)

    st.info(
        "**Founder's Tip:** The cluster with highest Tech Comfort AND highest Conversion Rate "
        "are your 'Whales'. Prioritise your sales effort there!"
    )

# ═══════════════════════════════════════════════════════════════════════════════
# 3. BUYING PATTERNS — Association Rule Mining
# ═══════════════════════════════════════════════════════════════════════════════
elif menu == "🔗 Buying Patterns":
    st.header("🔗 Diagnostic: Association Rule Mining")
    st.write("Finding hidden links between lifestyle purchases and cricket pod intent.")

    min_support = st.slider("Min Support", 0.01, 0.3, 0.05, 0.01)
    min_lift = st.slider("Min Lift", 1.0, 3.0, 1.0, 0.1)

    basket_cols = ["Bought_Saree", "Bought_Cookware", "Bought_AirFryer", "Bought_GamingGear", "Conversion"]
    basket = df[basket_cols].astype(bool)

    try:
        frequent_itemsets = apriori(basket, min_support=min_support, use_colnames=True)
        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)

        if rules.empty:
            st.warning("No rules found with current thresholds. Lower Min Support or Min Lift.")
        else:
            rules_display = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
            rules_display["antecedents"] = rules_display["antecedents"].apply(lambda x: ", ".join(list(x)))
            rules_display["consequents"] = rules_display["consequents"].apply(lambda x: ", ".join(list(x)))
            rules_display = rules_display.sort_values("lift", ascending=False).reset_index(drop=True)
            rules_display[["support", "confidence", "lift"]] = rules_display[["support", "confidence", "lift"]].round(3)

            st.dataframe(rules_display, use_container_width=True)

            fig = px.scatter(
                rules_display, x="support", y="confidence",
                size="lift", color="lift",
                hover_data=["antecedents", "consequents"],
                title="Rules: Support vs Confidence (bubble size = Lift)",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Association mining error: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. PREDICTIVE ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif menu == "🔮 Predictive Analytics":
    st.header("🔮 Predictive: Conversion & Budget Models")

    # ── Classification ────────────────────────────────────────────────────────
    st.subheader("1. Conversion Prediction (Classification)")

    drop_cols = ["Conversion", "Max_Price_30min"]
    X = pd.get_dummies(df.drop(columns=drop_cols))
    y = df["Conversion"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",  f"{accuracy_score(y_test, y_pred):.2f}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred):.2f}")
    m3.metric("Recall",    f"{recall_score(y_test, y_pred):.2f}")
    m4.metric("F1 Score",  f"{f1_score(y_test, y_pred):.2f}")

    col_a, col_b = st.columns(2)

    with col_a:
        feat_imp = (
            pd.Series(clf.feature_importances_, index=X.columns)
            .nlargest(10)
            .reset_index()
        )
        feat_imp.columns = ["Feature", "Importance"]
        fig = px.bar(
            feat_imp, x="Importance", y="Feature", orientation="h",
            title="Top 10 Drivers of Customer Conversion",
            color="Importance", color_continuous_scale="Blues",
        )
        fig.update_layout(showlegend=False, coloraxis_showscale=False,
                          margin=dict(t=50, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"ROC (AUC={roc_auc:.2f})",
                                 line=dict(color="#1f77b4", width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 name="Random", line=dict(dash="dash", color="gray")))
        fig.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(t=50, b=0, l=0, r=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Regression ────────────────────────────────────────────────────────────
    st.subheader("2. Max Price Budget Prediction (Regression)")

    X_reg = pd.get_dummies(df.drop(columns=["Max_Price_30min"]))
    y_reg = df["Max_Price_30min"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_tr, y_tr)
    y_reg_pred = reg.predict(X_te)

    r2 = reg.score(X_te, y_te)
    rmse = np.sqrt(np.mean((y_te - y_reg_pred) ** 2))
    st.markdown(f"**R² = {r2:.2f}** &nbsp;|&nbsp; **RMSE = ₹{rmse:.0f}**")

    fig = px.scatter(
        x=y_te, y=y_reg_pred,
        labels={"x": "Actual Max Price (₹)", "y": "Predicted Max Price (₹)"},
        title="Actual vs Predicted Max Price",
        opacity=0.5,
        trendline="ols",
        color_discrete_sequence=["#1f77b4"],
    )
    fig.update_layout(margin=dict(t=50, b=0, l=0, r=0))
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 5. LEAD SCORER
# ═══════════════════════════════════════════════════════════════════════════════
elif menu == "🚀 Lead Scorer":
    st.header("🚀 Automated Lead Scorer")
    st.write("Score a new lead instantly, or upload a CSV of leads for batch scoring.")

    # Train model
    @st.cache_resource
    def train_model(dataframe):
        X = pd.get_dummies(dataframe.drop(columns=["Conversion", "Max_Price_30min"]))
        y = dataframe["Conversion"]
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        return model, X.columns.tolist()

    model, train_cols = train_model(df)

    tab1, tab2 = st.tabs(["Single Lead", "Batch Upload"])

    # ── Single Lead ───────────────────────────────────────────────────────────
    with tab1:
        st.subheader("Enter Lead Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            age        = st.slider("Age", 15, 60, 28)
            gender     = st.selectbox("Gender", ["Male", "Female", "Other"])
            city_tier  = st.selectbox("City Tier", ["Tier 1", "Tier 2", "Tier 3"])
            occupation = st.selectbox("Occupation", ["IT Professional", "Student", "Business Owner", "Homemaker"])
        with c2:
            income      = st.selectbox("Income Bracket", ["Below 50k", "50k-1L", "1L-2.5L", "2.5L-5L", "Above 5L"])
            tech        = st.slider("Tech Comfort (1–5)", 1, 5, 3)
            skill       = st.slider("Cricket Skill (1–5)", 1, 5, 3)
            practice    = st.selectbox("Practice Frequency", ["Daily", "Weekly", "Monthly"])
        with c3:
            saree   = st.checkbox("Bought Saree?")
            cookware= st.checkbox("Bought Cookware?")
            airfryer= st.checkbox("Bought AirFryer?")
            gaming  = st.checkbox("Bought Gaming Gear?")

        if st.button("Score Lead", type="primary"):
            lead = pd.DataFrame([{
                "Age": age, "Gender": gender, "City_Tier": city_tier,
                "Occupation": occupation, "Income_Bracket": income,
                "Tech_Comfort": tech, "Cricket_Skill": skill,
                "Practice_Frequency": practice,
                "Bought_Saree": int(saree), "Bought_Cookware": int(cookware),
                "Bought_AirFryer": int(airfryer), "Bought_GamingGear": int(gaming),
            }])
            lead_enc = pd.get_dummies(lead).reindex(columns=train_cols, fill_value=0)
            prob = model.predict_proba(lead_enc)[0][1]

            st.markdown("---")
            col_score, col_gauge = st.columns([1, 2])
            with col_score:
                st.metric("Conversion Probability", f"{prob:.1%}")
                if prob >= 0.70:
                    st.success("🟢 HIGH VALUE LEAD — Book demo immediately.")
                elif prob >= 0.45:
                    st.warning("🟡 WARM LEAD — Nurture with trial offer.")
                else:
                    st.error("🔴 COLD LEAD — Add to drip campaign.")

            with col_gauge:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#1f77b4"},
                        "steps": [
                            {"range": [0, 45], "color": "#ffcccc"},
                            {"range": [45, 70], "color": "#fff3cc"},
                            {"range": [70, 100], "color": "#ccffcc"},
                        ],
                        "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": 70},
                    },
                    title={"text": "Lead Score"},
                ))
                fig.update_layout(height=250, margin=dict(t=20, b=0, l=20, r=20))
                st.plotly_chart(fig, use_container_width=True)

    # ── Batch Upload ──────────────────────────────────────────────────────────
    with tab2:
        st.subheader("Batch Score — Upload CSV")
        st.caption("The CSV must have the same columns as dataset.csv (excluding Conversion & Max_Price_30min).")

        uploaded = st.file_uploader("Upload leads CSV", type="csv")
        if uploaded:
            new_df = pd.read_csv(uploaded)
            try:
                new_enc = pd.get_dummies(
                    new_df.drop(columns=["Conversion", "Max_Price_30min"], errors="ignore")
                ).reindex(columns=train_cols, fill_value=0)
                new_df["Conversion_Probability"] = model.predict_proba(new_enc)[:, 1].round(3)
                new_df["Lead_Grade"] = pd.cut(
                    new_df["Conversion_Probability"],
                    bins=[0, 0.45, 0.70, 1.0],
                    labels=["Cold", "Warm", "Hot"],
                )
                st.success(f"Scored {len(new_df):,} leads successfully!")
                st.dataframe(new_df[["Conversion_Probability", "Lead_Grade"] + list(new_df.columns[:-2])],
                             use_container_width=True)

                csv_out = new_df.to_csv(index=False).encode("utf-8")
                st.download_button("⬇ Download Scored Leads CSV", csv_out,
                                   "scored_leads.csv", "text/csv")
            except Exception as e:
                st.error(f"Scoring failed: {e}")
