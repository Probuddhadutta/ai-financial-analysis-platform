"""
Investment Potential Classifier using Random Forest.

Task 5 (20 points):
Engineers 17 aggregate financial & technical features per stock snapshot,
computes a weighted 0-10 composite investment score, trains a scikit-learn
RandomForestClassifier to classify stocks into High / Medium / Low potential,
and saves the trained model, metrics, and latest ticker classifications.
"""

import json
import os
import pickle
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    CLASSIFIER_MODEL_PATH,
    CLASSIFICATION_RESULTS_PATH,
    DB_PATH,
    METRICS_PATH,
    PROCESSED_DATA_DIR,
    RF_MAX_DEPTH,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
)
from sql_interface.database_manager import DatabaseManager

FEATURE_COLUMNS = [
    "total_return",
    "return_7d",
    "return_30d",
    "return_90d",
    "avg_rsi",
    "current_rsi",
    "rsi_std",
    "avg_volatility",
    "current_volatility",
    "volatility_ratio",
    "avg_sharpe",
    "current_sharpe",
    "ma7_vs_ma30",
    "ma30_vs_ma90",
    "price_vs_ma30",
    "price_vs_ma90",
    "avg_daily_return",
]


class InvestmentClassifier:
    """Random Forest classifier for High / Medium / Low stock investment potential."""

    def __init__(
        self,
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE,
    ):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight="balanced",
        )
        self.feature_columns = list(FEATURE_COLUMNS)
        self.is_trained = False
        self.metrics = {}
        self.feature_importances_ = {}

    @staticmethod
    def _normalize_df(df):
        """Standardize column names to lowercase and sort by ticker and date."""
        data = df.copy()
        data.columns = [c.lower() for c in data.columns]
        data["date"] = pd.to_datetime(data["date"])
        return data.sort_values(["ticker", "date"]).reset_index(drop=True)

    @staticmethod
    def _compute_snapshot_features(sub_df):
        """Compute the 17 aggregate features for a single ticker's historical window."""
        closes = sub_df["close"].values
        first_close = float(closes[0])
        last_close = float(closes[-1])

        total_return = (last_close - first_close) / first_close if first_close > 0 else 0.0
        return_7d = (
            (last_close - float(closes[-8])) / float(closes[-8])
            if len(closes) >= 8 and closes[-8] > 0
            else total_return
        )
        return_30d = (
            (last_close - float(closes[-31])) / float(closes[-31])
            if len(closes) >= 31 and closes[-31] > 0
            else total_return
        )
        return_90d = (
            (last_close - float(closes[-91])) / float(closes[-91])
            if len(closes) >= 91 and closes[-91] > 0
            else total_return
        )

        avg_rsi = float(sub_df["rsi"].mean())
        current_rsi = float(sub_df["rsi"].iloc[-1])
        rsi_std = float(sub_df["rsi"].std()) if len(sub_df) > 1 else 0.0

        avg_vol = float(sub_df["volatility"].mean())
        curr_vol = float(sub_df["volatility"].iloc[-1])
        vol_ratio = curr_vol / avg_vol if avg_vol > 0 else 1.0

        avg_sharpe = float(sub_df["sharpe_ratio"].mean())
        curr_sharpe = float(sub_df["sharpe_ratio"].iloc[-1])

        ma7 = float(sub_df["ma_7"].iloc[-1])
        ma30 = float(sub_df["ma_30"].iloc[-1])
        ma90 = float(sub_df["ma_90"].iloc[-1])

        ma7_vs_ma30 = (ma7 - ma30) / ma30 if ma30 > 0 else 0.0
        ma30_vs_ma90 = (ma30 - ma90) / ma90 if ma90 > 0 else 0.0
        price_vs_ma30 = (last_close - ma30) / ma30 if ma30 > 0 else 0.0
        price_vs_ma90 = (last_close - ma90) / ma90 if ma90 > 0 else 0.0

        avg_daily_return = float(sub_df["daily_return"].mean())

        return {
            "ticker": str(sub_df["ticker"].iloc[-1]).upper(),
            "as_of_date": sub_df["date"].iloc[-1].strftime("%Y-%m-%d"),
            "latest_close": round(last_close, 2),
            "total_return": total_return,
            "return_7d": return_7d,
            "return_30d": return_30d,
            "return_90d": return_90d,
            "avg_rsi": avg_rsi,
            "current_rsi": current_rsi,
            "rsi_std": rsi_std,
            "avg_volatility": avg_vol,
            "current_volatility": curr_vol,
            "volatility_ratio": vol_ratio,
            "avg_sharpe": avg_sharpe,
            "current_sharpe": curr_sharpe,
            "ma7_vs_ma30": ma7_vs_ma30,
            "ma30_vs_ma90": ma30_vs_ma90,
            "price_vs_ma30": price_vs_ma30,
            "price_vs_ma90": price_vs_ma90,
            "avg_daily_return": avg_daily_return,
        }

    def engineer_features(self, df, rolling_snapshots=False, step=10, min_window=90):
        """
        Engineer the 17 aggregate features for each ticker.

        Args:
            df: Historical processed stock DataFrame.
            rolling_snapshots: If True, creates multiple historical window snapshots
                               per ticker for supervised classifier training.
            step: Trading-day stride between rolling training snapshots.
            min_window: Minimum lookback days required per snapshot.

        Returns:
            pd.DataFrame with metadata + 17 feature columns.
        """
        data = self._normalize_df(df)
        rows = []

        for ticker, group in data.groupby("ticker"):
            group = group.reset_index(drop=True)
            if not rolling_snapshots:
                rows.append(self._compute_snapshot_features(group))
            else:
                n = len(group)
                if n <= min_window:
                    rows.append(self._compute_snapshot_features(group))
                else:
                    for end_idx in range(min_window, n + 1, step):
                        start_idx = max(0, end_idx - 252)  # 1-year rolling window
                        window_slice = group.iloc[start_idx:end_idx]
                        rows.append(self._compute_snapshot_features(window_slice))

        feat_df = pd.DataFrame(rows)
        feat_df[self.feature_columns] = (
            feat_df[self.feature_columns].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        )
        return feat_df

    @staticmethod
    def calculate_composite_score(features_df):
        """
        Compute the 0-10 weighted composite investment score and label:
            Score = (Total_Return_Score * 0.30) +
                    (Trend_Score        * 0.20) +
                    (RSI_Score          * 0.15) +
                    (Volatility_Score   * 0.15) +
                    (Sharpe_Score       * 0.20)

        Labels:
            High:   Score >= 7.0
            Medium: 4.0 <= Score < 7.0
            Low:    Score < 4.0
        """
        df = features_df.copy()

        # 1. Total Return Score (0-10): maps [-30%, +120%] -> [0, 10]
        return_score = np.clip(((df["total_return"] + 0.30) / 1.50) * 10.0, 0.0, 10.0)

        # 2. Trend Score (0-10): bullish MA crossovers & price above MAs
        trend_raw = (
            df["ma7_vs_ma30"] * 15.0
            + df["ma30_vs_ma90"] * 10.0
            + df["price_vs_ma30"] * 10.0
        )
        trend_score = np.clip(5.0 + trend_raw * 2.5, 0.0, 10.0)

        # 3. RSI Score (0-10): optimal zone around 45-65; extremes penalized
        rsi_dist = np.abs(df["current_rsi"] - 55.0)
        rsi_score = np.clip(10.0 - (rsi_dist / 4.5), 0.0, 10.0)

        # 4. Volatility Score (0-10): lower relative volatility -> higher stability score
        vol_score = np.clip(10.0 - (df["volatility_ratio"] - 0.5) * 4.5, 0.0, 10.0)

        # 5. Sharpe Score (0-10): maps [-0.15, +0.25] daily Sharpe -> [0, 10]
        sharpe_score = np.clip(((df["avg_sharpe"] + 0.15) / 0.40) * 10.0, 0.0, 10.0)

        composite = (
            return_score * 0.30
            + trend_score * 0.20
            + rsi_score * 0.15
            + vol_score * 0.15
            + sharpe_score * 0.20
        )

        df["return_score"] = np.round(return_score, 2)
        df["trend_score"] = np.round(trend_score, 2)
        df["rsi_score"] = np.round(rsi_score, 2)
        df["volatility_score"] = np.round(vol_score, 2)
        df["sharpe_score"] = np.round(sharpe_score, 2)
        df["composite_score"] = np.round(composite, 2)

        df["label"] = np.where(
            df["composite_score"] >= 7.0,
            "High",
            np.where(df["composite_score"] >= 4.0, "Medium", "Low"),
        )
        return df

    def train(self, df):
        """
        Train the Random Forest Classifier on rolling historical stock snapshots
        and evaluate Accuracy, Precision, Recall, and F1-Score.

        Args:
            df: Historical processed stock DataFrame.

        Returns:
            dict: Evaluation metrics and feature importances.
        """
        print("Engineering 17 aggregate features across historical snapshots...")
        snapshot_df = self.engineer_features(df, rolling_snapshots=True, step=5)
        scored_df = self.calculate_composite_score(snapshot_df)

        X = scored_df[self.feature_columns]
        y = scored_df["label"]

        class_counts = y.value_counts().to_dict()
        print(f"  Training samples: {len(scored_df)} | Class distribution: {class_counts}")

        stratify_arg = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RF_RANDOM_STATE, stratify=stratify_arg
        )

        self.model.fit(X_train, y_train)
        self.is_trained = True

        y_pred = self.model.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        self.feature_importances_ = {
            col: round(float(imp), 4)
            for col, imp in sorted(
                zip(self.feature_columns, self.model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )
        }

        self.metrics = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "num_samples": int(len(scored_df)),
            "num_features": len(self.feature_columns),
            "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
            "feature_importances": self.feature_importances_,
        }

        print(
            f"  ✅ Random Forest Test Metrics -> Accuracy: {acc:.4f} | "
            f"Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}"
        )
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        return self.metrics

    def predict(self, df):
        """
        Classify the latest investment potential for each ticker in df.

        Returns:
            pd.DataFrame with ticker, predicted_class, composite_score,
            confidence, score breakdowns, and human-readable explanation.
        """
        if not self.is_trained:
            raise RuntimeError("Classifier is not trained. Call train() or load_model() first.")

        latest_features = self.engineer_features(df, rolling_snapshots=False)
        scored = self.calculate_composite_score(latest_features)

        X = scored[self.feature_columns]
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)
        max_probs = probs.max(axis=1)

        scored["predicted_class"] = preds
        scored["confidence"] = np.round(max_probs * 100.0, 1)

        explanations = []
        for _, row in scored.iterrows():
            trend_txt = "bullish" if row["ma7_vs_ma30"] >= 0 else "bearish"
            rsi_txt = (
                "overbought"
                if row["current_rsi"] > 70
                else ("oversold" if row["current_rsi"] < 30 else "healthy/neutral")
            )
            explanations.append(
                f"Total return {row['total_return']*100:+.1f}%, {trend_txt} MA trend "
                f"(MA7 vs MA30: {row['ma7_vs_ma30']*100:+.2f}%), "
                f"RSI {row['current_rsi']:.1f} ({rsi_txt}), "
                f"Sharpe {row['avg_sharpe']:.3f}."
            )
        scored["explanation"] = explanations
        return scored.sort_values("composite_score", ascending=False).reset_index(drop=True)

    def save_model(self, filepath=None):
        """Persist trained classifier to disk via pickle."""
        path = filepath or CLASSIFIER_MODEL_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "metrics": self.metrics,
            "feature_importances": self.feature_importances_,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"  💾 Investment classifier saved to {path}")

    def load_model(self, filepath=None):
        """Load trained classifier from disk."""
        path = filepath or CLASSIFIER_MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Saved classifier not found at {path}")
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.model = payload["model"]
        self.feature_columns = payload["feature_columns"]
        self.metrics = payload.get("metrics", {})
        self.feature_importances_ = payload.get("feature_importances", {})
        self.is_trained = True
        print(f"  ✅ Investment classifier loaded from {path}")
        return self.model


def save_classifier_artifacts(metrics, results_df):
    """Save classification metrics and per-ticker results to JSON for the dashboard."""
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    existing = {}
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except json.JSONDecodeError:
            existing = {}
    existing["investment_classifier"] = metrics
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    results_df.to_json(CLASSIFICATION_RESULTS_PATH, orient="records", indent=2)
    print(f"  💾 Saved classification results to {CLASSIFICATION_RESULTS_PATH}")


def run_investment_classification(db_path=None):
    """Orchestrate loading processed data, training classifier, and saving results."""
    print("=" * 60)
    print("INVESTMENT POTENTIAL CLASSIFICATION (RANDOM FOREST)")
    print("=" * 60)

    target_db = db_path or DB_PATH
    if os.path.exists(target_db):
        db = DatabaseManager(db_path=target_db)
        df = db.get_all_data()
    elif os.path.exists(PROCESSED_DATA_DIR):
        df = pd.read_parquet(PROCESSED_DATA_DIR)
    else:
        raise FileNotFoundError(
            "No processed data found in SQLite or Parquet. Run preprocessing first."
        )

    classifier = InvestmentClassifier()
    metrics = classifier.train(df)
    results_df = classifier.predict(df)
    classifier.save_model()
    save_classifier_artifacts(metrics, results_df)

    print("\nClassification Results:")
    for _, row in results_df.iterrows():
        print(
            f"  {row['ticker']:<5}: {row['predicted_class']:<6} "
            f"(Score: {row['composite_score']:.2f}/10, Confidence: {row['confidence']:.1f}%) "
            f"- {row['explanation']}"
        )
    print("=" * 60)
    return classifier, results_df, metrics


if __name__ == "__main__":
    run_investment_classification()
