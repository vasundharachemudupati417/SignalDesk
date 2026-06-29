"""
Evaluation engine for candidate scoring and shortlist generation.

- ProblemSolvingClassifier: Logistic Regression for capability classification
- CandidateSkillScorer: XGBoost for skill score prediction
- CandidateSegmenter: K-Means for candidate segmentation
- RuleBasedScoreCalculator: Rule-based fallback scoring
- CandidateEvaluationPipeline: Complete ATS evaluation pipeline
"""

import json
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_APP_DIR = Path(__file__).resolve().parent

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_engine import AIJDAnalyzer, EnhancedLeetCodeFeatureEngineer

try:
    import xgboost as xgb
except Exception:
    xgb = None


class ProblemSolvingClassifier:
    """
    Logistic Regression model to classify problem-solving capability
    """

    def __init__(self, class_weight=None):
        self.model = LogisticRegression(random_state=42, max_iter=1000, class_weight=class_weight)
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Train the classifier

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (0: Weak, 1: Average, 2: Strong)
        """
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict capability class

        Returns:
            Array of predictions (0: Weak, 1: Average, 2: Strong)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get probability distribution over classes

        Returns:
            Array of shape (n_samples, 3) with probabilities for each class
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def get_capability_label(self, prediction: int) -> str:
        """
        Convert numeric prediction to text label
        """
        labels = {0: 'Weak', 1: 'Average', 2: 'Strong'}
        return labels.get(prediction, 'Unknown')

    def save(self, filepath: str):
        """Save model to disk"""
        with open(filepath, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler}, f)

    def load(self, filepath: str):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.is_trained = True


class CandidateSkillScorer:
    """
    XGBoost model to predict LeetCode skill score (0-100)
    """

    def __init__(self):
        if xgb is not None:
            self.model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                objective='reg:squarederror'
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=120,
                max_depth=8,
                random_state=42
            )
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Train the XGBoost model

        Args:
            X: Feature matrix
            y: Target scores (0-100)
        """
        # Store raw training data statistics for percentile computation
        X_arr = np.array(X)
        self._training_percentiles = {
            'p25': np.percentile(X_arr, 25, axis=0),
            'p50': np.percentile(X_arr, 50, axis=0),
            'p75': np.percentile(X_arr, 75, axis=0),
            'min': np.min(X_arr, axis=0),
            'max': np.max(X_arr, axis=0),
            'mean': np.mean(X_arr, axis=0),
        }

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict skill score

        Returns:
            Array of predicted scores (0-100)
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        # Clip to 0-100 range
        return np.clip(predictions, 0, 100)

    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """
        Get feature importance from trained model

        Returns:
            DataFrame with features and their importance scores
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        importance = self.model.feature_importances_
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        return df

    def explain_prediction(self, X: np.ndarray, feature_names: List[str]) -> Dict:
        """
        Use SHAP to explain a single prediction.
        Returns per-feature contribution to the score.

        Args:
            X: Single sample feature array (1, n_features)
            feature_names: List of feature names

        Returns:
            Dict with base_value, shap_values per feature, and top contributors
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        try:
            import shap
        except ImportError:
            return {'error': 'shap not installed — run: pip install shap'}

        X_scaled = self.scaler.transform(X)
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_scaled)

        contributions = {}
        for i, name in enumerate(feature_names):
            contributions[name] = round(float(shap_values[0][i]), 2)

        # Sort by absolute impact
        sorted_contrib = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)

        return {
            'base_value': round(float(explainer.expected_value), 2),
            'contributions': dict(sorted_contrib),
            'top_positive': [(k, v) for k, v in sorted_contrib if v > 0][:3],
            'top_negative': [(k, v) for k, v in sorted_contrib if v < 0][:3]
        }

    def get_percentile_context(self, X: np.ndarray, feature_names: List[str]) -> Dict:
        """
        For a single sample, compute where each feature falls relative to the
        training data distribution. Returns percentile bucket per feature.

        Args:
            X: Single sample (1, n_features)
            feature_names: List of feature names

        Returns:
            Dict mapping feature_name → {value, percentile_label, percentile_approx}
        """
        if not hasattr(self, '_training_percentiles') or self._training_percentiles is None:
            return {}

        result = {}
        x = np.array(X).flatten()
        p = self._training_percentiles

        for i, name in enumerate(feature_names):
            val = float(x[i])
            if val <= p['p25'][i]:
                label = "Bottom 25%"
                approx = 12
            elif val <= p['p50'][i]:
                label = "25th-50th percentile"
                approx = 37
            elif val <= p['p75'][i]:
                label = "50th-75th percentile"
                approx = 62
            else:
                label = "Top 25%"
                approx = 87

            result[name] = {
                'value': round(val, 2),
                'percentile_label': label,
                'percentile_approx': approx
            }

        return result

    def save(self, filepath: str):
        """Save model to disk"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'training_percentiles': getattr(self, '_training_percentiles', None)
            }, f)

    def load(self, filepath: str):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self._training_percentiles = data.get('training_percentiles', None)
            self.is_trained = True


class CandidateSegmenter:
    """
    K-Means clustering for fair candidate comparison
    """

    def __init__(self, n_clusters: int = 4):
        """
        Args:
            n_clusters: Number of clusters (default 4: Beginner, Learner, Interview-Ready, Competitive)
        """
        self.model = KMeans(n_clusters=n_clusters, random_state=42)
        self.scaler = StandardScaler()
        self.n_clusters = n_clusters
        self.is_trained = False
        self.cluster_labels = None

    def train(self, X: np.ndarray):
        """
        Train clustering model

        Args:
            X: Feature matrix
        """
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_trained = True
        self._assign_cluster_labels(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster assignment

        Returns:
            Array of cluster IDs
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def _assign_cluster_labels(self, X_scaled: np.ndarray):
        """
        Assign meaningful labels to clusters based on a composite score
        that considers both volume (total problems) and quality (depth + difficulty progression).
        This avoids the old bug where only total_problems was used, causing
        high-quality low-volume candidates to be labeled "Beginner".
        """
        labels = self.model.labels_

        cluster_stats = []
        for i in range(self.n_clusters):
            cluster_points = X_scaled[labels == i]
            if len(cluster_points) == 0:
                cluster_stats.append({'cluster_id': i, 'composite': -1})
                continue

            avg_total = np.mean(cluster_points[:, 0] + cluster_points[:, 1] + cluster_points[:, 2])
            avg_depth = np.mean(cluster_points[:, 3])  # normalized_depth
            # Index 10 = difficulty_progression (if available)
            avg_progression = np.mean(cluster_points[:, min(10, cluster_points.shape[1] - 1)])

            # Composite: 40% volume + 40% depth + 20% progression
            composite = avg_total * 0.4 + avg_depth * 0.4 + avg_progression * 0.2
            cluster_stats.append({
                'cluster_id': i,
                'composite': composite
            })

        # Sort by composite score
        cluster_stats.sort(key=lambda x: x['composite'])

        self.cluster_labels = {}
        labels_list = ['Beginner', 'Learner', 'Interview-Ready', 'Competitive Programmer']

        for idx, stats in enumerate(cluster_stats):
            label = labels_list[min(idx, len(labels_list) - 1)]
            self.cluster_labels[stats['cluster_id']] = label

    def get_cluster_label(self, cluster_id: int) -> str:
        """
        Get meaningful label for cluster
        """
        if not self.cluster_labels:
            return f"Cluster {cluster_id}"
        return self.cluster_labels.get(cluster_id, f"Cluster {cluster_id}")

    def save(self, filepath: str):
        """Save model to disk"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'cluster_labels': self.cluster_labels
            }, f)

    def load(self, filepath: str):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.cluster_labels = data.get('cluster_labels')
            self.is_trained = True


class RuleBasedScoreCalculator:
    """
    Rule-based scoring system for when ML models aren't trained yet
    """

    @staticmethod
    def calculate_score(features: Dict) -> float:
        """
        Calculate LeetCode skill score using rule-based approach

        Args:
            features: Dictionary of extracted features

        Returns:
            Score between 0-100
        """
        score = 0.0

        # 1. Difficulty depth (30 points)
        depth = features.get('difficulty_metrics', {}).get('normalized_depth', 0)
        score += depth * 0.3

        # 2. Topic diversity (20 points)
        diversity = features.get('topic_alignment', {}).get('topic_diversity_score', 0)
        score += diversity * 0.2

        # 3. Consistency (20 points)
        consistency = features.get('consistency_score', {}).get('consistency_score', 0)
        score += consistency * 0.2

        # 4. Attempt quality (15 points)
        quality = features.get('attempt_quality', {}).get('overall_quality_score', 0)
        score += quality * 0.15

        # 5. Recency (10 points)
        recency = features.get('recency_score', {}).get('recency_score', 0)
        score += recency * 0.1

        # 6. Learning curve (5 points)
        growth_rate = features.get('learning_curve', {}).get('growth_rate', 0)
        if growth_rate > 5:
            score += 5
        elif growth_rate > 0:
            score += 2.5

        return min(score, 100)

    @staticmethod
    def classify_capability(score: float, total_solved: int) -> str:
        """
        Classify problem-solving capability

        Args:
            score: Calculated score (0-100)
            total_solved: Total problems solved

        Returns:
            Classification label
        """
        if score >= 75 and total_solved >= 200:
            return "Strong"
        elif score >= 60 and total_solved >= 100:
            return "Average"
        elif score >= 45:
            return "Weak but Trainable"
        else:
            return "Weak"


class CandidateEvaluationPipeline:
    """
    Complete pipeline for candidate evaluation
    """

    def __init__(self, use_ml_models: bool = False):
        """
        Initialize the pipeline

        Args:
            use_ml_models: Whether to use ML models (requires training) or rule-based scoring
        """
        self.use_ml_models = use_ml_models
        self.models_loaded = False
        self.mode = "Rule-Based Fallback"

        # Try to load trained models
        self.classifier = None
        self.scorer = None
        self.segmenter = None

        if use_ml_models:
            self._load_trained_models()

    def _load_trained_models(self):
        """
        Load trained ML models from pickle files
        """
        try:
            # Check if model files exist
            clf_path = str(_APP_DIR / 'classifier.pkl')
            scr_path = str(_APP_DIR / 'scorer.pkl')
            seg_path = str(_APP_DIR / 'segmenter.pkl')
            if os.path.exists(clf_path) and os.path.exists(scr_path) and os.path.exists(seg_path):
                print("Loading trained ML models...")

                # Load models using wrapper classes
                self.classifier = ProblemSolvingClassifier()
                self.classifier.load(clf_path)
                print("  [+] Loaded classifier.pkl (ProblemSolvingClassifier)")

                self.scorer = CandidateSkillScorer()
                self.scorer.load(scr_path)
                print("  [+] Loaded scorer.pkl (CandidateSkillScorer)")

                self.segmenter = CandidateSegmenter()
                self.segmenter.load(seg_path)
                print("  [+] Loaded segmenter.pkl (CandidateSegmenter)")

                self.models_loaded = True
                self.mode = "ML-Powered (XGBoost + Logistic Regression + K-Means)"
                print(f"All models loaded successfully! Running in {self.mode} mode\n")
            else:
                print("Model files not found. Falling back to rule-based scoring.")
                self.mode = "Rule-Based Fallback"
        except Exception as e:
            print(f"Error loading models: {e}")
            print("Falling back to rule-based scoring.")
            self.mode = "Rule-Based Fallback"

    def evaluate_candidate(
        self,
        leetcode_profile: Dict,
        job_description: str,
        candidate_name: str = "Candidate"
    ) -> Dict:
        """
        Complete evaluation of a candidate

        Args:
            leetcode_profile: Raw LeetCode profile data
            job_description: Job description text
            candidate_name: Name of the candidate

        Returns:
            Complete evaluation report
        """
        # Step 1: Analyze Job Description
        print("[1/6] Analyzing job description...")
        jd_analyzer = AIJDAnalyzer(job_description)
        jd_analysis = jd_analyzer.analyze()

        # Step 2: Extract Features from LeetCode Profile
        print("[2/6] Extracting LeetCode features...")
        feature_engineer = EnhancedLeetCodeFeatureEngineer(leetcode_profile)
        features = feature_engineer.extract_all_features(jd_topics=jd_analysis.get('required_topics', []))
        feature_vector = feature_engineer.get_feature_vector()

        # FIX 2: Convert feature vector to DataFrame with proper column names
        FEATURE_NAMES = [
            'easy_count', 'medium_count', 'hard_count',
            'depth_score', 'topic_diversity', 'consistency',
            'attempt_quality', 'recency', 'growth_rate',
            'r_squared', 'progression_score'
        ]
        # Sanitize: replace NaN/Inf with 0
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
        feature_df = pd.DataFrame([feature_vector], columns=FEATURE_NAMES)

        # Step 3: Calculate LeetCode Skill Score
        print("[3/6] Calculating LeetCode skill score...")
        raw_leetcode_score = None
        if self.models_loaded and self.scorer is not None and self.scorer.is_trained:
            raw_leetcode_score = float(self.scorer.predict(feature_df.values)[0])
            score_source = "XGBoost Model"
        else:
            raw_leetcode_score = RuleBasedScoreCalculator.calculate_score(features)
            score_source = "Rule-Based Calculator"

        # Role-aware scoring: use thresholds only (no multiplier).
        # Previously, a multiplier was applied here AND role-aware thresholds
        # were applied in _determine_suitability, causing double-penalization.
        # A senior with raw score 80 would get 80*0.7=56, then fail the
        # senior threshold of 60. Now the raw score passes through, and only
        # the role-aware thresholds in _determine_suitability gate the decision.
        role_level = jd_analysis.get('role_level', 'mid')
        leetcode_score = raw_leetcode_score

        # Step 4: Classify Problem-Solving Capability
        print("[4/6] Classifying problem-solving capability...")
        capability_proba = None
        if self.models_loaded and self.classifier is not None and self.classifier.is_trained:
            capability_class = self.classifier.predict(feature_df.values)[0]
            capability_proba = self.classifier.predict_proba(feature_df.values)[0]
            capability_label = self.classifier.get_capability_label(capability_class)
            classification_source = "Logistic Regression Model"
        else:
            total_solved = features['difficulty_metrics']['total_solved']
            capability_label = RuleBasedScoreCalculator.classify_capability(leetcode_score, total_solved)
            capability_proba = None
            classification_source = "Rule-Based Classifier"

        # Step 5: Determine Candidate Segment (if using ML)
        if self.models_loaded and self.segmenter is not None and self.segmenter.is_trained:
            segment_id = self.segmenter.predict(feature_df.values)[0]
            segment_label = self.segmenter.get_cluster_label(segment_id)
            segmentation_source = "K-Means Clustering"
        else:
            segment_label = self._rule_based_segmentation(features)
            segmentation_source = "Rule-Based Segmentation"

        # Step 5b: Calculate confidence level from classifier probabilities
        confidence_level = "N/A"
        confidence_score = 0.0
        if capability_proba is not None:
            max_proba = float(np.max(capability_proba))
            confidence_score = max_proba
            if max_proba >= 0.75:
                confidence_level = "High"
            elif max_proba >= 0.55:
                confidence_level = "Medium"
            else:
                confidence_level = "Low"

        # Step 5c: SHAP explainability + percentile context
        shap_explanation = None
        percentile_context = None
        if self.models_loaded and self.scorer is not None and self.scorer.is_trained:
            try:
                shap_explanation = self.scorer.explain_prediction(
                    feature_df.values, list(FEATURE_NAMES)
                )
            except Exception as e:
                shap_explanation = {'error': str(e)}

            try:
                percentile_context = self.scorer.get_percentile_context(
                    feature_df.values, list(FEATURE_NAMES)
                )
            except Exception:
                percentile_context = None

        # Step 6: Calculate Final Suitability
        print("[5/6] Determining final suitability...")
        suitability = self._determine_suitability(
            leetcode_score,
            jd_analysis,
            features
        )

        # Step 7: Generate Explanation
        explanation = self._generate_explanation(
            features,
            jd_analysis,
            leetcode_score,
            capability_label
        )

        # Compile complete evaluation report
        report = {
            'candidate_name': candidate_name,
            'evaluation_timestamp': pd.Timestamp.now().isoformat(),
            'evaluation_mode': self.mode,
            'models_available': {
                'xgboost_scorer': self.models_loaded,
                'logistic_classifier': self.models_loaded,
                'kmeans_segmenter': self.models_loaded
            },

            'jd_analysis': {
                'required_topics': jd_analysis.get('required_topics', []),
                'intensity_level': jd_analysis.get('intensity_level', 'unknown'),
                'expected_difficulty': jd_analysis.get('expected_difficulty', 'unknown'),
                'leetcode_weight': jd_analysis.get('leetcode_weight', 0),
                'role_level': jd_analysis.get('role_level', 'unknown')
            },

            'leetcode_analysis': {
                'skill_score': round(leetcode_score, 2),
                'skill_score_source': score_source,
                'capability_classification': capability_label,
                'classification_source': classification_source,
                'capability_probabilities': capability_proba.tolist() if capability_proba is not None else None,
                'confidence_level': confidence_level,
                'confidence_score': round(confidence_score, 3),
                'candidate_segment': segment_label,
                'segmentation_source': segmentation_source,

                'difficulty_metrics': features.get('difficulty_metrics', {}),
                'topic_alignment': {
                    'jd_topic_coverage': features.get('topic_alignment', {}).get('jd_topic_coverage', 0),
                    'jd_alignment_score': features.get('topic_alignment', {}).get('jd_alignment_score', 0),
                    'topic_diversity_score': features.get('topic_alignment', {}).get('topic_diversity_score', 0),
                    'matched_topics': features.get('topic_alignment', {}).get('matched_topics', [])
                },
                'consistency': features.get('consistency_score', {}),
                'attempt_quality': features.get('attempt_quality', {}),
                'recency': features.get('recency_score', {}),
                'learning_curve': features.get('learning_curve', {})
            },

            'final_decision': {
                'suitability_rating': suitability['rating'],
                'recommendation': suitability['recommendation'],
                'interpretation': suitability['interpretation'],
                'strengths': suitability['strengths'],
                'weaknesses': suitability['weaknesses'],
                'interview_focus_areas': suitability['interview_focus']
            },

            'explanation': explanation,
            'shap_explanation': shap_explanation,
            'percentile_context': percentile_context
        }

        return report

    def _determine_suitability(
        self,
        leetcode_score: float,
        jd_analysis: Dict,
        features: Dict
    ) -> Dict:
        """
        Determine final suitability for the role.

        Decision logic:
        1. Score must pass role-aware threshold
        2. For senior/staff: capability must be Strong AND hard% must meet minimum
        3. Capability classification can downgrade a passing score
        """
        # Role-aware score thresholds (tightened for senior/staff)
        role_thresholds = {
            'intern':  {'recommend': 40, 'conditional': 30},
            'junior':  {'recommend': 50, 'conditional': 38},
            'mid':     {'recommend': 58, 'conditional': 45},
            'senior':  {'recommend': 70, 'conditional': 55},
            'staff':   {'recommend': 78, 'conditional': 62}
        }

        # Minimum hard% expected per role (gate check)
        role_hard_min = {
            'intern':  0,
            'junior':  3,
            'mid':     8,
            'senior':  15,
            'staff':   25
        }

        role_level = jd_analysis.get('role_level', 'mid')
        threshold = role_thresholds.get(role_level, role_thresholds['mid'])
        hard_min = role_hard_min.get(role_level, 8)

        diff_metrics = features['difficulty_metrics']
        hard_pct = diff_metrics.get('hard_percentage', 0)
        consistency_val = features.get('consistency_score', {}).get('consistency_score', 0)
        quality_val = features.get('attempt_quality', {}).get('overall_quality_score', 0)
        topic_coverage = min(features.get('topic_alignment', {}).get('jd_topic_coverage', 0), 100)
        recency_val = features.get('recency_score', {}).get('recency_score', 0)
        days_since = features.get('recency_score', {}).get('days_since_last_submission', 999)

        # --- Dormancy detection ---
        is_dormant = (consistency_val == 0 and recency_val == 0)
        is_stale = (not is_dormant and days_since > 180)  # >6 months inactive

        # --- Primary decision: score vs threshold ---
        passes_recommend = leetcode_score >= threshold['recommend']
        passes_conditional = leetcode_score >= threshold['conditional']

        # --- Hard% gate for senior/staff ---
        hard_gate_pass = hard_pct >= hard_min

        # --- Final decision with gates ---
        if passes_recommend and hard_gate_pass:
            rating = "Strong Algorithmic Fit"
            recommendation = "Recommend - Proceed to Next Round"
            interpretation = (
                f"Candidate demonstrates strong algorithmic capabilities "
                f"suitable for {role_level} role (score: {leetcode_score:.1f}, hard: {hard_pct:.1f}%)"
            )
        elif passes_recommend and not hard_gate_pass:
            rating = "Acceptable - Hard Problem Depth Insufficient"
            recommendation = "Conditional Recommend - Test Hard Problem Ability"
            interpretation = (
                f"Score of {leetcode_score:.1f} passes {role_level} threshold, but "
                f"hard problem percentage ({hard_pct:.1f}%) is below the {hard_min}% "
                f"expected for {role_level}. Verify with hard-level interview questions."
            )
        elif passes_conditional and hard_gate_pass:
            rating = "Acceptable - Verify in Interview"
            recommendation = "Conditional Recommend - Assess Further"
            interpretation = (
                f"Candidate shows acceptable problem-solving skills for {role_level} role. "
                f"Score ({leetcode_score:.1f}) is in the conditional range — verify depth in interview."
            )
        elif passes_conditional and not hard_gate_pass:
            rating = "Below Expectations for Role Level"
            recommendation = "Do Not Recommend for This Role"
            interpretation = (
                f"Score ({leetcode_score:.1f}) is borderline and hard problem depth "
                f"({hard_pct:.1f}%) is below {hard_min}% required for {role_level}. "
                f"Consider for a lower-level role instead."
            )
        else:
            rating = "Does Not Meet Expectations"
            recommendation = "Do Not Recommend"
            interpretation = (
                f"Candidate's score ({leetcode_score:.1f}) does not meet the minimum "
                f"threshold ({threshold['conditional']}) for {role_level} role."
            )

        # --- Dormancy / Staleness override ---
        # Downgrades the recommendation when the account shows no recent activity.
        # Historical skill is acknowledged but current ability is unverifiable.
        if is_dormant:
            original_rating = rating
            if "Recommend" in recommendation and "Do Not" not in recommendation:
                rating = f"⚠ DORMANT ACCOUNT — {rating}"
                recommendation = "Conditional Recommend - Verify Current Skill Level"
                interpretation = (
                    f"Account appears dormant (0 activity, no recent submissions). "
                    f"Historical data suggests: {original_rating.lower()}. However, "
                    f"current problem-solving ability is unverifiable. "
                    f"Conduct a live coding assessment before proceeding."
                )
        elif is_stale:
            if "Strong" in rating:
                rating = f"⚠ STALE ({days_since}d inactive) — {rating}"
                interpretation += (
                    f" Note: last submission was {days_since} days ago — "
                    f"verify skills are still current."
                )

        # --- Strengths & Weaknesses ---
        strengths = []
        weaknesses = []

        if hard_pct > 25:
            strengths.append(f"Strong hard problem ratio ({hard_pct:.1f}%)")
        elif hard_pct < hard_min:
            weaknesses.append(
                f"Hard problems ({hard_pct:.1f}%) below {role_level} expectation ({hard_min}%)"
            )

        if diff_metrics.get('easy_percentage', 0) > 60:
            weaknesses.append("Heavy focus on easy problems — limited depth signal")

        if is_dormant:
            weaknesses.append(
                "⚠ DORMANT ACCOUNT — zero recent activity, zero streak. "
                "Skill level based on historical data only; current ability unverifiable."
            )
        elif is_stale:
            weaknesses.append(
                f"⚠ STALE — last submission {days_since} days ago. "
                f"Skills may have degraded since last active period."
            )
        elif consistency_val > 70:
            strengths.append("Consistent practice and dedication")
        elif consistency_val < 40:
            weaknesses.append(f"Inconsistent practice (consistency: {consistency_val:.0f}/100)")

        if topic_coverage > 70:
            strengths.append(f"Good alignment with required topics ({topic_coverage:.0f}%)")
        elif topic_coverage < 40:
            weaknesses.append(f"Limited coverage of required topics ({topic_coverage:.0f}%)")

        if quality_val > 75:
            strengths.append(f"High problem-solving quality ({quality_val:.1f}%)")
        elif quality_val < 50:
            weaknesses.append("Low acceptance rate — possible brute-force approach")

        total_solved = diff_metrics.get('total_solved', 0)
        if total_solved >= 500:
            strengths.append(f"High volume of problems solved ({total_solved})")
        elif total_solved < 100:
            weaknesses.append(f"Low problem count ({total_solved}) — limited signal")

        # --- Interview Focus Areas ---
        interview_focus = []
        matched_topics = features.get('topic_alignment', {}).get('matched_topics', [])
        required_topics = jd_analysis.get('required_topics', [])

        missing_topics = [
            t for t in required_topics
            if t.lower() not in [m.lower() for m in matched_topics]
        ]
        if missing_topics:
            interview_focus.append(f"Assess knowledge in: {', '.join(missing_topics[:3])}")

        if hard_pct < hard_min:
            interview_focus.append(
                f"Test with hard-level questions (candidate has {hard_pct:.1f}%, "
                f"role expects ≥{hard_min}%)"
            )
        elif diff_metrics.get('hard_count', 0) < 30:
            interview_focus.append("Test with medium-hard algorithmic questions")

        if features.get('learning_curve', {}).get('trend') == 'declining':
            interview_focus.append("Assess current problem-solving sharpness (declining trend)")

        if is_dormant:
            interview_focus.insert(0,
                "⚠ CRITICAL: Conduct live coding assessment — account is dormant, "
                "historical data cannot confirm current ability"
            )
        elif is_stale:
            interview_focus.append(
                f"Verify current skill level — last active {days_since} days ago"
            )
        elif consistency_val < 40:
            interview_focus.append("Verify active coding ability (low recent consistency)")

        return {
            'rating': rating,
            'recommendation': recommendation,
            'interpretation': interpretation,
            'strengths': strengths,
            'weaknesses': weaknesses,
            'interview_focus': interview_focus
        }

    def _rule_based_segmentation(self, features: Dict) -> str:
        """
        Rule-based candidate segmentation when ML clustering is not available
        """
        total_solved = features['difficulty_metrics']['total_solved']
        hard_pct = features['difficulty_metrics']['hard_percentage']

        if total_solved >= 500 and hard_pct > 30:
            return "Competitive Programmer"
        elif total_solved >= 200 and hard_pct > 15:
            return "Interview-Ready"
        elif total_solved >= 50:
            return "Learner"
        else:
            return "Beginner"

    def _generate_explanation(
        self,
        features: Dict,
        jd_analysis: Dict,
        leetcode_score: float,
        capability: str
    ) -> str:
        """
        Generate human-readable explanation of the evaluation
        """
        diff = features['difficulty_metrics']
        topic = features['topic_alignment']
        consistency = features['consistency_score']

        explanation = f"""
LeetCode Skill Score: {leetcode_score:.1f}/100
Classification: {capability}

The score is calculated based on:

1. Difficulty Depth ({diff['normalized_depth']:.1f}/100):
   - Easy: {diff['easy_count']} problems ({diff['easy_percentage']:.1f}%)
   - Medium: {diff['medium_count']} problems ({diff['medium_percentage']:.1f}%)
   - Hard: {diff['hard_count']} problems ({diff['hard_percentage']:.1f}%)
   - Profile Type: {diff['profile_type']}

2. Topic Alignment ({topic['jd_alignment_score']:.1f}/100):
   - JD Topic Coverage: {topic['jd_topic_coverage']:.1f}%
   - Matched Topics: {', '.join(topic['matched_topics'][:5]) if topic['matched_topics'] else 'None'}
   - Required Topics: {', '.join(jd_analysis['required_topics'][:5])}

3. Consistency ({consistency['consistency_score']:.1f}/100):
   - Current Streak: {consistency['current_streak']} days
   - Active Days (last 90): {consistency['recent_active_days_90']} days
   - Consistency Pattern: {"Regular" if consistency['consistency_score'] > 60 else "Irregular"}

4. Attempt Quality ({features['attempt_quality']['overall_quality_score']:.1f}/100):
   - Overall Acceptance Rate: {features['attempt_quality']['quality_metrics_by_difficulty'].get('all', {}).get('acceptance_rate', 0):.1f}%
   - Avg Attempts per Problem: {features['attempt_quality']['avg_attempts_per_problem']:.1f}

5. Learning Curve:
   - Trend: {features['learning_curve']['trend'].replace('_', ' ').title()}
   - Growth Rate: {features['learning_curve']['growth_rate']:.1f}

This evaluation is weighted at {jd_analysis['leetcode_weight']*100:.0f}% in the overall ATS assessment.
        """

        return explanation.strip()

    def batch_evaluate(
        self,
        candidates: List[Dict],
        job_description: str
    ) -> List[Dict]:
        """
        Evaluate multiple candidates

        Args:
            candidates: List of dicts with 'name' and 'profile' keys
            job_description: Job description text

        Returns:
            List of evaluation reports
        """
        reports = []

        for candidate in candidates:
            print(f"\n{'='*80}")
            print(f"Evaluating: {candidate['name']}")
            print(f"{'='*80}")

            report = self.evaluate_candidate(
                candidate['profile'],
                job_description,
                candidate['name']
            )
            reports.append(report)

        return reports

    def export_report(self, report: Dict, filepath: str, format: str = 'json'):
        """
        Export evaluation report to file

        Args:
            report: Evaluation report dictionary
            filepath: Path to save file
            format: 'json' or 'txt'
        """
        if format == 'json':
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        elif format == 'txt':
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"CANDIDATE SIGNAL REPORT\n")
                f.write(f"{'='*80}\n\n")
                f.write(f"Candidate: {report['candidate_name']}\n")
                f.write(f"Timestamp: {report['evaluation_timestamp']}\n\n")

                f.write(f"FINAL DECISION\n")
                f.write(f"{'-'*80}\n")
                f.write(f"Rating: {report['final_decision']['suitability_rating']}\n")
                f.write(f"Recommendation: {report['final_decision']['recommendation']}\n")
                f.write(f"Interpretation: {report['final_decision']['interpretation']}\n\n")

                f.write(f"EXPLANATION\n")
                f.write(f"{'-'*80}\n")
                f.write(report['explanation'])
                f.write("\n\n")

                f.write(f"STRENGTHS\n")
                f.write(f"{'-'*80}\n")
                for strength in report['final_decision']['strengths']:
                    f.write(f"[+] {strength}\n")

                f.write(f"\nWEAKNESSES\n")
                f.write(f"{'-'*80}\n")
                for weakness in report['final_decision']['weaknesses']:
                    f.write(f"[-] {weakness}\n")

                f.write(f"\nINTERVIEW FOCUS AREAS\n")
                f.write(f"{'-'*80}\n")
                for area in report['final_decision']['interview_focus_areas']:
                    f.write(f" *  {area}\n")
