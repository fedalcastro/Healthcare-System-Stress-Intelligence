"""
================================================================================
Healthcare System Stress Intelligence — Full Pipeline with Required Outputs
--------------------------------------------------------------------------------
Adds to the base pipeline:
  1. Healthcare System Stress Score (0-100, per country)
  2. Healthcare Stress Classification (Low/Medium/High) — already built
  3. Healthcare Region Clusters (KMeans on event-pattern features)
  4. Feature Importance (already built, reported per theme too)
  5. Healthcare Trend Analysis (direction, recovery, seasonality)
  6. Business & Policy Insights (auto-generated narrative answers)
================================================================================
"""

import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, silhouette_score
)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

INPUT_FILE = "healthcare_events_10000.csv"

EMERGENCY_KEYWORDS = [
    "outbreak", "epidemic", "pandemic", "overcrowd", "shortage",
    "collapse", "emergency", "crisis", "overwhelmed", "surge",
    "disaster", "displacement", "famine"
]

COUNTRY_STANDARDIZATION = {
    "USA": "United States", "US": "United States", "U.S.": "United States",
    "UK": "United Kingdom", "Britain": "United Kingdom",
    "Ivory Coast": "Cote d'Ivoire", "Congo, Dem. Rep.": "DR Congo",
    "Democratic Republic of Congo": "DR Congo",
}


# ==============================================================================
# 1. LOAD
# ==============================================================================

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[load] Loaded {len(df)} rows, {df.shape[1]} columns from {path}")
    return df


# ==============================================================================
# 2. PREPROCESSING
# ==============================================================================

class Preprocessor:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def run(self) -> pd.DataFrame:
        self._standardize_column_names()
        self._parse_dates()
        self._standardize_country_names()
        self._clean_event_theme()
        self._handle_missing_values()
        self._remove_duplicates()
        self._filter_noisy_records()
        self._encode_categoricals()
        return self.df

    def _standardize_column_names(self):
        self.df.rename(columns={
            "Date": "date_raw", "Country": "country", "Event_Theme": "event_theme",
            "Average_Tone": "avg_tone", "Number_of_Mentions": "num_mentions",
            "Number_of_Sources": "num_sources",
        }, inplace=True)

    def _parse_dates(self):
        self.df["date"] = pd.to_datetime(self.df["date_raw"], errors="coerce")
        before = len(self.df)
        self.df = self.df.dropna(subset=["date"])
        print(f"[preprocess] Dropped {before - len(self.df)} rows with unparsable dates.")
        self.df["year"] = self.df["date"].dt.year
        self.df["month"] = self.df["date"].dt.month
        self.df["quarter"] = self.df["date"].dt.quarter

    def _standardize_country_names(self):
        self.df["country"] = (
            self.df["country"].astype(str).str.strip().replace(COUNTRY_STANDARDIZATION)
        )
        before = len(self.df)
        self.df = self.df[self.df["country"].notna() & (self.df["country"].str.lower() != "nan")]
        print(f"[preprocess] Dropped {before - len(self.df)} rows with missing/unresolvable country.")

    def _clean_event_theme(self):
        self.df["event_theme"] = self.df["event_theme"].astype(str).str.strip().str.lower()

    def _handle_missing_values(self):
        for col in ["avg_tone", "num_mentions", "num_sources"]:
            self.df[col] = self.df.groupby("event_theme")[col].transform(lambda s: s.fillna(s.median()))
            self.df[col] = self.df[col].fillna(self.df[col].median())
        before = len(self.df)
        self.df = self.df.dropna(subset=["event_theme"])
        print(f"[preprocess] Dropped {before - len(self.df)} rows with missing theme.")

    def _remove_duplicates(self):
        before = len(self.df)
        self.df = self.df.drop_duplicates(subset=["country", "event_theme", "date", "num_mentions"])
        print(f"[preprocess] Removed {before - len(self.df)} duplicate records.")

    def _filter_noisy_records(self):
        before = len(self.df)
        self.df = self.df[
            (self.df["num_mentions"] >= 0) & (self.df["num_sources"] >= 0) &
            ~((self.df["num_mentions"] == 0) & (self.df["num_sources"] == 0))
        ]
        print(f"[preprocess] Removed {before - len(self.df)} noisy/zero-signal records.")

    def _encode_categoricals(self):
        le = LabelEncoder()
        self.df["event_theme_encoded"] = le.fit_transform(self.df["event_theme"])
        self._theme_encoder = le


# ==============================================================================
# 3. FEATURE ENGINEERING
# ==============================================================================

class FeatureEngineer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def build(self) -> pd.DataFrame:
        self.df["is_emergency"] = self._flag_emergency_events()
        panel = self._aggregate_to_country_month()
        panel = self._add_derived_features(panel)
        return panel

    def _flag_emergency_events(self):
        pattern = "|".join(EMERGENCY_KEYWORDS)
        return self.df["event_theme"].str.contains(pattern, na=False)

    def _aggregate_to_country_month(self):
        grouped = self.df.groupby(["country", "year", "month", "quarter"]).agg(
            event_frequency=("event_theme", "count"),
            avg_tone=("avg_tone", "mean"),
            avg_mentions=("num_mentions", "mean"),
            avg_sources=("num_sources", "mean"),
            total_mentions=("num_mentions", "sum"),
            n_emergency_events=("is_emergency", "sum"),
            n_unique_themes=("event_theme", pd.Series.nunique),
        ).reset_index()
        return grouped.sort_values(["country", "year", "month"])

    def _add_derived_features(self, panel: pd.DataFrame) -> pd.DataFrame:
        panel = panel.copy()
        panel["event_density"] = panel["event_frequency"] / panel["avg_sources"].replace(0, 1)
        panel["emergency_ratio"] = panel["n_emergency_events"] / panel["event_frequency"].replace(0, 1)
        panel["reporting_intensity"] = panel["avg_mentions"] / panel["avg_sources"].replace(0, 1)

        panel = panel.sort_values(["country", "year", "month"])
        panel["rolling_event_freq_3m"] = (
            panel.groupby("country")["event_frequency"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        )
        panel["event_growth_rate"] = (
            panel.groupby("country")["event_frequency"].transform(lambda s: s.pct_change().fillna(0))
        )
        panel["event_growth_rate"] = panel["event_growth_rate"].replace([np.inf, -np.inf], 0)
        panel["negative_tone_intensity"] = -panel["avg_tone"]
        return panel


# ==============================================================================
# 4. STRESS SCORE (0-100) + CLASSIFICATION
# ==============================================================================

class StressLabeler:
    """
    Produces two outputs required by the spec:
      (a) a continuous 0-100 Healthcare System Stress Score per country
      (b) a Low/Medium/High classification derived from that same score

    Score construction:
      1. Build a weighted composite of z-scored stress indicators
         (same indicators as before: sustained frequency, emergency ratio,
         negative tone, growth rate).
      2. Min-max rescale the composite to 0-100 so it matches the expected
         output format (e.g. "Country A: 91").
      3. Classify into Low/Medium/High using tertiles of the SAME score,
         so the score and the label are always consistent with each other.
    """

    DEFAULT_WEIGHTS = {
        "rolling_event_freq_3m": 0.35,
        "emergency_ratio": 0.30,
        "negative_tone_intensity": 0.20,
        "event_growth_rate": 0.15,
    }

    def __init__(self, weights=None):
        self.weights = weights or self.DEFAULT_WEIGHTS

    def label(self, panel: pd.DataFrame) -> pd.DataFrame:
        panel = panel.copy()
        z = pd.DataFrame(index=panel.index)
        for col in self.weights:
            mean, std = panel[col].mean(), panel[col].std()
            std = std if std > 0 else 1
            z[col] = (panel[col] - mean) / std

        raw_score = sum(z[col] * w for col, w in self.weights.items())
        panel["stress_score_raw"] = raw_score

        # Rescale to 0-100 at the country-month level so every row has a
        # comparable, human-readable score.
        scaler = MinMaxScaler(feature_range=(0, 100))
        panel["healthcare_stress_score"] = scaler.fit_transform(raw_score.values.reshape(-1, 1)).round(1)

        q1, q2 = panel["healthcare_stress_score"].quantile([1 / 3, 2 / 3])
        panel["stress_label"] = pd.cut(
            panel["healthcare_stress_score"],
            bins=[-np.inf, q1, q2, np.inf],
            labels=["Low", "Medium", "High"]
        )
        print(f"[label] Cut points -> Low < {q1:.1f} <= Medium < {q2:.1f} <= High")
        print(panel["stress_label"].value_counts())
        return panel

    @staticmethod
    def country_level_score(panel: pd.DataFrame) -> pd.DataFrame:
        """
        OUTPUT 1: Healthcare System Stress Score per country.
        Averages the country-month score across all observed months, then
        re-expresses on a clean 0-100 scale for direct reporting, matching
        the exact example format in the spec (Country / Score).
        """
        country_avg = (
            panel.groupby("country")["healthcare_stress_score"]
            .mean()
            .reset_index()
            .rename(columns={"healthcare_stress_score": "avg_score_raw"})
        )
        scaler = MinMaxScaler(feature_range=(0, 100))
        country_avg["Healthcare_Stress_Score"] = scaler.fit_transform(
            country_avg[["avg_score_raw"]]
        ).round(0).astype(int)

        country_avg = country_avg.sort_values("Healthcare_Stress_Score", ascending=False)
        result = country_avg[["country", "Healthcare_Stress_Score"]].rename(columns={"country": "Country"})
        result = result.reset_index(drop=True)

        print("\n=== OUTPUT 1: Healthcare System Stress Score ===")
        print(result.to_string(index=False))
        return result


# ==============================================================================
# 5. CLASSIFICATION MODEL
# ==============================================================================

class StressModel:
    FEATURE_COLS = [
        "event_frequency", "avg_tone", "avg_mentions", "avg_sources",
        "n_unique_themes", "event_density", "emergency_ratio",
        "reporting_intensity", "rolling_event_freq_3m",
        "event_growth_rate", "negative_tone_intensity", "month", "quarter",
    ]

    def __init__(self, panel: pd.DataFrame):
        self.panel = panel.dropna(subset=self.FEATURE_COLS + ["stress_label"])

    def train(self):
        X = self.panel[self.FEATURE_COLS]
        y = self.panel["stress_label"]

        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )

        clf = RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE
        )
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

        print("\n=== OUTPUT 2: Healthcare Stress Classification — Model Evaluation ===")
        print(f"Accuracy: {accuracy_score(y_test, preds):.3f}")
        print(f"Macro F1: {f1_score(y_test, preds, average='macro'):.3f}")
        print(classification_report(y_test, preds))
        print("Confusion matrix:\n", confusion_matrix(y_test, preds))

        importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
        self.model, self.scaler, self.feature_importances_ = clf, scaler, importances
        return clf, importances

    def predict_current_classification(self):
        """
        OUTPUT 2 (final table): latest available classification per country,
        i.e. the most recent country-month's predicted Low/Medium/High.
        """
        latest = (
            self.panel.sort_values(["country", "year", "month"])
            .groupby("country").tail(1)
            .loc[:, ["country", "year", "month", "stress_label"]]
            .rename(columns={"country": "Country", "stress_label": "Stress_Classification"})
            .sort_values("Country")
            .reset_index(drop=True)
        )
        print("\n=== OUTPUT 2: Healthcare Stress Classification (most recent period) ===")
        print(latest.to_string(index=False))
        return latest

    def print_feature_importance(self):
        """
        OUTPUT 4: Feature Importance — which variables drive stress most.
        Maps engineered feature names to spec's example categories for
        readability in the report.
        """
        label_map = {
            "emergency_ratio": "Disease outbreak / emergency-event frequency",
            "event_frequency": "Overall healthcare event volume (hospital/system activity)",
            "rolling_event_freq_3m": "Sustained (3-month) event volume",
            "negative_tone_intensity": "Negative sentiment / severity of reporting",
            "reporting_intensity": "Media amplification per event (urgency proxy)",
            "event_density": "Event concentration relative to sources",
            "n_unique_themes": "Diversity of healthcare topics reported",
            "event_growth_rate": "Acceleration of healthcare event reporting",
            "avg_mentions": "Average mentions per event",
            "avg_sources": "Average distinct sources per event",
            "avg_tone": "Raw average sentiment tone",
            "month": "Seasonal position (month)",
            "quarter": "Seasonal position (quarter)",
        }
        table = self.feature_importances_.rename(index=label_map).reset_index()
        table.columns = ["Factor", "Importance"]
        print("\n=== OUTPUT 4: Feature Importance ===")
        print(table.to_string(index=False))
        return table


# ==============================================================================
# 6. CLUSTERING — Healthcare Region Clusters
# ==============================================================================

class RegionClusterer:
    """
    OUTPUT 3: groups countries with similar healthcare event PATTERNS
    (not just similar stress level) using KMeans on country-level
    aggregated behavioral features. This answers a different question than
    the stress score: two countries can have the same stress score for very
    different underlying reasons (e.g. one driven by outbreak frequency,
    another by chronic low-tone reporting) — clustering surfaces that.
    """

    CLUSTER_FEATURES = [
        "event_frequency", "emergency_ratio", "reporting_intensity",
        "negative_tone_intensity", "event_growth_rate", "n_unique_themes",
    ]

    def __init__(self, panel: pd.DataFrame, n_clusters=4):
        self.panel = panel
        self.n_clusters = n_clusters

    def cluster(self):
        country_features = self.panel.groupby("country")[self.CLUSTER_FEATURES].mean().reset_index()

        X = country_features[self.CLUSTER_FEATURES]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        km = KMeans(n_clusters=self.n_clusters, random_state=RANDOM_STATE, n_init=10)
        country_features["Cluster"] = km.fit_predict(X_scaled)

        try:
            sil = silhouette_score(X_scaled, country_features["Cluster"])
            print(f"[cluster] Silhouette score: {sil:.3f}")
        except Exception:
            pass

        # Describe each cluster in terms of its dominant characteristic so
        # the output is interpretable, not just a numeric cluster ID.
        profile = country_features.groupby("Cluster")[self.CLUSTER_FEATURES].mean()
        descriptions = {}
        for c in profile.index:
            row = profile.loc[c]
            dominant = row.idxmax()
            descriptions[c] = f"Cluster {c}: dominant pattern = high {dominant}"

        country_features["Cluster_Description"] = country_features["Cluster"].map(descriptions)

        result = country_features[["country", "Cluster", "Cluster_Description"]].rename(
            columns={"country": "Country"}
        ).sort_values(["Cluster", "Country"]).reset_index(drop=True)

        print("\n=== OUTPUT 3: Healthcare Region Clusters ===")
        print(result.to_string(index=False))
        return result, profile


# ==============================================================================
# 7. TREND ANALYSIS
# ==============================================================================

class TrendAnalyzer:
    """
    OUTPUT 5: how stress changes over time, per country.
    - Trend direction: linear slope of stress score vs. time (increasing /
      decreasing / stable).
      converted from the (Year, Month) fields already produced in
      preprocessing rather than re-parsing dates.
    - Recovery flag: stress score fell for at least the last 2 consecutive
      periods after previously rising — a simple, explainable rule rather
      than a hidden threshold.
    - Seasonality: average event frequency by calendar month across all
      countries, to surface recurring seasonal healthcare patterns
      (e.g. respiratory-season spikes).
    """

    def __init__(self, panel: pd.DataFrame):
        self.panel = panel.copy()
        self.panel["period_index"] = self.panel["year"] * 12 + self.panel["month"]

    def country_trends(self):
        rows = []
        for country, g in self.panel.sort_values("period_index").groupby("country"):
            if len(g) < 2:
                trend, recovering = "Insufficient data", False
            else:
                slope = np.polyfit(g["period_index"], g["healthcare_stress_score"], 1)[0]
                if slope > 0.5:
                    trend = "Increasing (worsening)"
                elif slope < -0.5:
                    trend = "Decreasing (improving)"
                else:
                    trend = "Stable"

                last3 = g["healthcare_stress_score"].tail(3).values
                recovering = len(last3) == 3 and last3[0] > last3[1] > last3[2]

            rows.append({
                "Country": country,
                "Trend": trend,
                "Recovering": recovering,
                "Latest_Score": g["healthcare_stress_score"].iloc[-1],
                "Periods_Observed": len(g),
            })

        result = pd.DataFrame(rows).sort_values("Latest_Score", ascending=False).reset_index(drop=True)
        print("\n=== OUTPUT 5a: Healthcare Trend Direction by Country ===")
        print(result.to_string(index=False))
        return result

    def seasonality(self):
        seasonal = (
            self.panel.groupby("month")["event_frequency"]
            .mean()
            .round(1)
            .reset_index()
            .rename(columns={"month": "Month", "event_frequency": "Avg_Event_Frequency"})
        )
        print("\n=== OUTPUT 5b: Seasonal Healthcare Event Pattern (all countries) ===")
        print(seasonal.to_string(index=False))
        return seasonal


# ==============================================================================
# 8. BUSINESS & POLICY INSIGHTS
# ==============================================================================

class InsightsGenerator:
    """
    OUTPUT 6: auto-generates narrative answers to the specified business
    questions, grounded directly in the numeric outputs above (no answer
    here is asserted without a corresponding table backing it).
    """

    def __init__(self, country_scores, classification, feature_importance,
                 trends, clean_df):
        self.country_scores = country_scores
        self.classification = classification
        self.feature_importance = feature_importance
        self.trends = trends
        self.clean_df = clean_df

    def generate(self):
        print("\n" + "=" * 80)
        print("OUTPUT 6: BUSINESS & POLICY INSIGHTS")
        print("=" * 80)

        # Q1: consistently high-stress regions
        high = self.classification[self.classification["Stress_Classification"] == "High"]["Country"].tolist()
        print(f"\nQ1. Regions consistently exhibiting HIGH healthcare system stress:\n  {high if high else 'None flagged in current window'}")

        # Q2: most frequent event types
        top_themes = self.clean_df["event_theme"].value_counts().head(5)
        print(f"\nQ2. Most frequent healthcare event types:\n{top_themes.to_string()}")

        # Q3: improving vs worsening
        worsening = self.trends[self.trends["Trend"] == "Increasing (worsening)"]["Country"].tolist()
        improving = self.trends[self.trends["Trend"] == "Decreasing (improving)"]["Country"].tolist()
        print(f"\nQ3. Countries with WORSENING healthcare trend:\n  {worsening}")
        print(f"    Countries with IMPROVING healthcare trend:\n  {improving}")

        # Q4: strongest factors
        top_factors = self.feature_importance.head(3)["Factor"].tolist()
        print(f"\nQ4. Factors most strongly associated with sustained healthcare pressure:\n  {top_factors}")

        # Q5: regions warranting deeper investigation
        priority = self.country_scores.head(5)
        print(f"\nQ5. Regions warranting deeper investigation / resource allocation (top 5 by score):")
        print(priority.to_string(index=False))

        return {
            "high_stress_regions": high,
            "top_event_types": top_themes,
            "worsening": worsening,
            "improving": improving,
            "top_factors": top_factors,
            "priority_regions": priority,
        }


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def run_pipeline(input_file: str = INPUT_FILE):
    print("=" * 80); print("STEP 1: LOAD"); print("=" * 80)
    raw_df = load_data(input_file)

    print("\n" + "=" * 80); print("STEP 2: PREPROCESSING"); print("=" * 80)
    clean_df = Preprocessor(raw_df).run()
    clean_df.to_csv("clean_healthcare_events.csv", index=False)

    print("\n" + "=" * 80); print("STEP 3: FEATURE ENGINEERING"); print("=" * 80)
    panel = FeatureEngineer(clean_df).build()

    print("\n" + "=" * 80); print("STEP 4: STRESS SCORE + LABELING"); print("=" * 80)
    labeler = StressLabeler()
    labeled_panel = labeler.label(panel)
    labeled_panel.to_csv("country_month_stress.csv", index=False)
    country_scores = labeler.country_level_score(labeled_panel)         # OUTPUT 1

    print("\n" + "=" * 80); print("STEP 5: CLASSIFICATION MODEL"); print("=" * 80)
    model = StressModel(labeled_panel)
    model.train()
    classification = model.predict_current_classification()             # OUTPUT 2
    feature_importance = model.print_feature_importance()               # OUTPUT 4

    print("\n" + "=" * 80); print("STEP 6: REGION CLUSTERING"); print("=" * 80)
    clusterer = RegionClusterer(labeled_panel, n_clusters=4)
    clusters, cluster_profile = clusterer.cluster()                     # OUTPUT 3

    print("\n" + "=" * 80); print("STEP 7: TREND ANALYSIS"); print("=" * 80)
    trend_analyzer = TrendAnalyzer(labeled_panel)
    trends = trend_analyzer.country_trends()                            # OUTPUT 5a
    seasonality = trend_analyzer.seasonality()                          # OUTPUT 5b

    insights = InsightsGenerator(
        country_scores, classification, feature_importance, trends, clean_df
    ).generate()                                                        # OUTPUT 6

    return {
        "clean_df": clean_df,
        "panel": labeled_panel,
        "country_scores": country_scores,
        "classification": classification,
        "feature_importance": feature_importance,
        "clusters": clusters,
        "trends": trends,
        "seasonality": seasonality,
        "insights": insights,
    }


if __name__ == "__main__":
    results = run_pipeline(INPUT_FILE)