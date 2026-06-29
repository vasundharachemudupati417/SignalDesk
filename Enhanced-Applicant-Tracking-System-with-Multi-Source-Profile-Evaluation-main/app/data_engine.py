"""
Unified data engine for candidate evidence collection and feature engineering.

The module combines profile collection, JD matching, feature extraction,
and dataset preparation helpers used by the ATS workflow.
"""

import os
import re
import json
import time
import random
import requests
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

from scipy import stats
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    class SentenceTransformer:
        """Small local fallback with the same encode surface used below."""

        def __init__(self, model_name: str = "hashing-fallback"):
            self.model_name = model_name
            self.vectorizer = HashingVectorizer(
                n_features=384,
                alternate_sign=False,
                norm="l2",
                lowercase=True,
                ngram_range=(1, 2),
            )

        def encode(self, texts, show_progress_bar: bool = False):
            single_input = isinstance(texts, str)
            values = [texts] if single_input else list(texts)
            vectors = self.vectorizer.transform(values).toarray()
            return vectors[0] if single_input else vectors


def _fit_linear_trend(y_values: np.ndarray) -> Tuple[float, float, np.ndarray, float]:
    """Fit a simple month-index trend with numpy and return slope, intercept, predictions, r2."""
    x_values = np.arange(len(y_values), dtype=float)
    slope, intercept = np.polyfit(x_values, y_values.astype(float), deg=1)
    predictions = slope * x_values + intercept
    residual_sum = np.sum((y_values - predictions) ** 2)
    total_sum = np.sum((y_values - np.mean(y_values)) ** 2)
    r_squared = 1 - (residual_sum / total_sum) if total_sum > 0 else 0
    return float(slope), float(intercept), predictions, float(r_squared)


# ---------------------------------------------------------------------------
# 1. CandidateDataCollector
# ---------------------------------------------------------------------------

class CandidateDataCollector:
    """
    Unified candidate profile collector via GraphQL API
    Single source of truth for all profile collection logic
    """

    def __init__(self, username: str):
        """
        Initialize collector for a specific username

        Args:
            username: LeetCode username to collect data for
        """
        self.username = username
        self.url = "https://leetcode.com/graphql"
        self.headers = {
            "Content-Type": "application/json",
            "Referer": f"https://leetcode.com/{username}/"
        }

    def collect_profile_data(self) -> Optional[Dict]:
        """
        Collect complete LeetCode profile data

        Returns:
            Dictionary containing all profile data or None if failed
        """
        print(f"[*] Collecting data for user: {self.username}")

        main_query = """
        query getUserProfile($username: String!) {
          matchedUser(username: $username) {
            username
            githubUrl
            linkedinUrl
            profile {
              ranking
              reputation
              starRating
              countryName
              company
              school
              skillTags
            }
            submitStatsGlobal {
              acSubmissionNum {
                difficulty
                count
                submissions
              }
            }
            submitStats {
              totalSubmissionNum {
                difficulty
                count
                submissions
              }
            }
            userCalendar {
              streak
              submissionCalendar
            }
            tagProblemCounts {
              advanced {
                tagName
                problemsSolved
              }
              intermediate {
                tagName
                problemsSolved
              }
              fundamental {
                tagName
                problemsSolved
              }
            }
          }
        }
        """

        try:
            variables = {"username": self.username}
            response = requests.post(
                self.url,
                json={"query": main_query, "variables": variables},
                headers=self.headers,
                timeout=15
            )

            if response.status_code == 200:
                data = response.json()
                if "data" in data and data["data"].get("matchedUser"):
                    profile = data["data"]["matchedUser"]
                    print(f"[OK] Successfully collected profile for {self.username}")
                    return profile
                else:
                    print(f"[ERROR] User {self.username} not found")
                    return None
            else:
                print(f"[ERROR] API request failed with status {response.status_code}")
                return None

        except requests.exceptions.Timeout:
            print(f"[ERROR] Request timeout for user {self.username}")
            return None
        except Exception as e:
            print(f"[ERROR] Error collecting profile data: {e}")
            return None

    @staticmethod
    def batch_collect(usernames: List[str], delay: float = 0) -> Dict[str, Optional[Dict]]:
        """
        Collect profiles for multiple usernames

        Args:
            usernames: List of LeetCode usernames
            delay: Delay between requests in seconds (to avoid rate limiting)

        Returns:
            Dictionary mapping username to profile data
        """
        results = {}
        for i, username in enumerate(usernames, 1):
            print(f"\n[{i}/{len(usernames)}] Collecting: {username}")
            collector = CandidateDataCollector(username)
            profile = collector.collect_profile_data()
            results[username] = profile

            if delay > 0 and i < len(usernames):
                time.sleep(delay)

        return results


# ---------------------------------------------------------------------------
# 2. AIJDAnalyzer
# ---------------------------------------------------------------------------

class AIJDAnalyzer:
    """
    AI-powered JD analyzer using Sentence-BERT for semantic matching
    """

    # LeetCode topic corpus with descriptions
    LEETCODE_TOPICS = {
        'arrays': 'Array data structures, list manipulation, sequence operations, indexing',
        'strings': 'String processing, text parsing, pattern matching, character manipulation',
        'linked_list': 'Linked list structures, pointer manipulation, node traversal',
        'stack': 'Stack data structure, LIFO operations, backtracking algorithms',
        'queue': 'Queue data structure, FIFO operations, breadth-first search',
        'hash_table': 'Hash maps, dictionaries, hash sets, O(1) lookup operations',
        'tree': 'Tree structures, binary trees, tree traversal, hierarchical data',
        'graph': 'Graph algorithms, network analysis, connectivity, path finding, cycles',
        'heap': 'Heap data structure, priority queues, efficient min/max operations',
        'dynamic_programming': 'Dynamic programming, optimization problems, memoization, overlapping subproblems',
        'greedy': 'Greedy algorithms, locally optimal choices, optimization',
        'binary_search': 'Binary search algorithm, divide and conquer on sorted data',
        'sorting': 'Sorting algorithms, ordering data, ranking elements',
        'recursion': 'Recursive algorithms, divide and conquer, recursive thinking',
        'backtracking': 'Backtracking algorithms, permutations, combinations, constraint satisfaction',
        'bit_manipulation': 'Bitwise operations, binary arithmetic, bit tricks',
        'math': 'Mathematical algorithms, number theory, geometry, combinatorics',
        'trie': 'Trie data structure, prefix trees, string search',
        'sliding_window': 'Sliding window technique, subarray problems, substring problems',
        'two_pointers': 'Two pointer technique, fast-slow pointers, array traversal'
    }

    ROLE_DIFFICULTY_MAP = {
        'intern': {'easy': 70, 'medium': 25, 'hard': 5},
        'junior': {'easy': 50, 'medium': 40, 'hard': 10},
        'mid': {'easy': 30, 'medium': 55, 'hard': 15},
        'senior': {'easy': 20, 'medium': 50, 'hard': 30},
        'staff': {'easy': 10, 'medium': 45, 'hard': 45}
    }

    def __init__(self, job_description: str, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize with job description and SBERT model

        Args:
            job_description: Raw job description text
            model_name: Sentence-BERT model (default: all-MiniLM-L6-v2)
        """
        self.jd_text = job_description.lower()
        self.jd_original = job_description

        # Initialize Sentence-BERT model
        print(f"Loading semantic model: {model_name}...")
        self.sbert_model = SentenceTransformer(model_name)

        # Pre-compute embeddings for LeetCode topics
        self.topic_embeddings = self._compute_topic_embeddings()

        # Compute JD embedding
        self.jd_embedding = self._compute_jd_embedding()

        self.analysis = {}

    def _compute_topic_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Pre-compute embeddings for all LeetCode topics
        """
        topic_embeddings = {}

        topic_names = list(self.LEETCODE_TOPICS.keys())
        topic_descriptions = list(self.LEETCODE_TOPICS.values())

        # Batch encode for efficiency
        embeddings = self.sbert_model.encode(topic_descriptions, show_progress_bar=False)

        for topic, embedding in zip(topic_names, embeddings):
            topic_embeddings[topic] = embedding

        return topic_embeddings

    def _compute_jd_embedding(self) -> np.ndarray:
        """
        Compute embedding for job description
        """
        # Extract algorithmic/technical sentences
        sentences = [s.strip() for s in self.jd_original.split('.') if s.strip()]

        # Filter for technical sentences
        technical_keywords = [
            'algorithm', 'data structure', 'problem', 'coding', 'optimization',
            'dynamic', 'graph', 'tree', 'array', 'search', 'sort', 'hash',
            'complexity', 'efficient', 'scale'
        ]

        technical_sentences = [
            s for s in sentences
            if any(kw in s.lower() for kw in technical_keywords)
        ]

        # If no technical sentences, use entire JD
        if not technical_sentences:
            technical_sentences = sentences[:3]  # First 3 sentences

        # Combine and embed
        jd_technical_text = '. '.join(technical_sentences)
        return self.sbert_model.encode(jd_technical_text, show_progress_bar=False)

    def analyze(self) -> Dict:
        """
        Perform AI-powered analysis of job description

        Returns:
            Dictionary containing JD algorithmic profile
        """
        self.analysis['required_topics'] = self._extract_required_topics_ai()
        self.analysis['intensity_level'] = self._determine_intensity()
        self.analysis['expected_difficulty'] = self._determine_expected_difficulty()
        self.analysis['leetcode_weight'] = self._calculate_leetcode_weight()
        self.analysis['role_level'] = self._extract_role_level()
        self.analysis['topic_similarities'] = self._get_topic_similarity_scores()

        return self.analysis

    def _extract_required_topics_ai(self, similarity_threshold: float = 0.45, max_topics: int = 8) -> List[str]:
        """
        Extract algorithmic topics using Sentence-BERT semantic similarity

        Args:
            similarity_threshold: Minimum cosine similarity to consider a topic relevant
                (0.45 reduces false positives vs the old 0.3 threshold)
            max_topics: Maximum number of topics to return (prevents over-matching)

        Returns:
            List of required topics based on semantic similarity
        """
        similarity_scores = {}

        # Calculate cosine similarity between JD and each topic
        for topic, topic_embedding in self.topic_embeddings.items():
            similarity = cosine_similarity(
                self.jd_embedding.reshape(1, -1),
                topic_embedding.reshape(1, -1)
            )[0][0]
            similarity_scores[topic] = similarity

        # Filter by threshold AND sort by score
        required_topics = [
            t for t, s in sorted(similarity_scores.items(), key=lambda x: x[1], reverse=True)
            if s >= similarity_threshold
        ]

        # Cap at max_topics to avoid over-matching
        required_topics = required_topics[:max_topics]

        # If no topics found above threshold, take top 3 (not 5 — fewer is more precise)
        if not required_topics:
            required_topics = sorted(
                similarity_scores.keys(),
                key=lambda x: similarity_scores[x],
                reverse=True
            )[:3]

        return required_topics

    def _get_topic_similarity_scores(self) -> Dict[str, float]:
        """
        Get similarity scores for all topics (for explainability)
        """
        similarity_scores = {}

        for topic, topic_embedding in self.topic_embeddings.items():
            similarity = cosine_similarity(
                self.jd_embedding.reshape(1, -1),
                topic_embedding.reshape(1, -1)
            )[0][0]
            similarity_scores[topic] = float(similarity)

        return similarity_scores

    def _determine_intensity(self) -> str:
        """
        Determine problem-solving intensity using keyword analysis
        """
        intensity_keywords = {
            'basic': ['basic', 'fundamental', 'simple', 'entry', 'junior'],
            'strong': ['strong', 'solid', 'good', 'proficient', 'intermediate'],
            'advanced': ['advanced', 'expert', 'senior', 'exceptional', 'deep', 'complex']
        }

        scores = {'basic': 0, 'strong': 0, 'advanced': 0}

        for level, keywords in intensity_keywords.items():
            for keyword in keywords:
                if keyword in self.jd_text:
                    scores[level] += 1

        if scores['advanced'] > 0:
            return 'advanced'
        elif scores['strong'] > 0:
            return 'strong'
        else:
            return 'basic'

    def _determine_expected_difficulty(self) -> Dict:
        """
        Determine expected LeetCode difficulty distribution
        """
        role_level = self._extract_role_level()
        base_profile = self.ROLE_DIFFICULTY_MAP.get(role_level, self.ROLE_DIFFICULTY_MAP['mid'])

        intensity = self._determine_intensity()

        if intensity == 'advanced':
            return {
                'easy': max(base_profile['easy'] - 10, 5),
                'medium': base_profile['medium'],
                'hard': min(base_profile['hard'] + 10, 60)
            }
        elif intensity == 'basic':
            return {
                'easy': min(base_profile['easy'] + 10, 70),
                'medium': base_profile['medium'],
                'hard': max(base_profile['hard'] - 10, 5)
            }

        return base_profile

    def _extract_role_level(self) -> str:
        """
        Extract role level from JD
        """
        if any(r in self.jd_text for r in ['sde 1', 'junior', 'entry']):
            return 'junior'
        elif any(r in self.jd_text for r in ['sde 2', 'mid-level', 'mid level']):
            return 'mid'
        elif any(r in self.jd_text for r in ['sde 3', 'senior']):
            return 'senior'
        elif any(r in self.jd_text for r in ['staff', 'principal', 'lead']):
            return 'staff'
        elif 'intern' in self.jd_text:
            return 'intern'

        return 'mid'

    def _calculate_leetcode_weight(self) -> float:
        """
        Calculate LeetCode weight in final ATS score
        """
        algo_indicators = ['algorithm', 'data structure', 'problem solving', 'coding', 'leetcode']
        other_indicators = ['system design', 'architecture', 'leadership', 'management']

        algo_count = sum(1 for ind in algo_indicators if ind in self.jd_text)
        other_count = sum(1 for ind in other_indicators if ind in self.jd_text)

        role_weights = {
            'intern': 0.5,
            'junior': 0.4,
            'mid': 0.3,
            'senior': 0.2,
            'staff': 0.15
        }

        base_weight = role_weights.get(self._extract_role_level(), 0.3)

        if algo_count > other_count:
            return min(base_weight + 0.2, 0.6)
        elif algo_count == 0 and other_count > 0:
            return max(base_weight - 0.1, 0.1)

        return base_weight

    def get_scoring_thresholds(self) -> Dict:
        """
        Get recommended scoring thresholds for this role
        """
        role_level = self._extract_role_level()

        thresholds = {
            'intern': {'strong': 60, 'acceptable': 45, 'weak': 30},
            'junior': {'strong': 65, 'acceptable': 50, 'weak': 35},
            'mid': {'strong': 70, 'acceptable': 55, 'weak': 40},
            'senior': {'strong': 75, 'acceptable': 60, 'weak': 45},
            'staff': {'strong': 80, 'acceptable': 65, 'weak': 50}
        }

        return thresholds.get(role_level, thresholds['mid'])


# ---------------------------------------------------------------------------
# 3. EnhancedLeetCodeFeatureEngineer
# ---------------------------------------------------------------------------

class EnhancedLeetCodeFeatureEngineer:
    """
    Enhanced feature engineering with advanced learning curve modeling
    """

    def __init__(self, profile_data: Dict):
        """
        Initialize with raw LeetCode profile data

        Args:
            profile_data: Dictionary containing LeetCode profile information
        """
        self.profile_data = profile_data
        self.features = {}

    def extract_all_features(self, jd_topics: List[str] = None) -> Dict:
        """
        Extract all features from the profile

        Args:
            jd_topics: List of topics required by job description

        Returns:
            Dictionary of all engineered features
        """
        self.features['difficulty_metrics'] = self._calculate_difficulty_metrics()
        self.features['topic_alignment'] = self._calculate_topic_alignment(jd_topics)
        self.features['consistency_score'] = self._calculate_consistency_score()
        self.features['attempt_quality'] = self._calculate_attempt_quality()
        self.features['contest_metrics'] = self._extract_contest_metrics()
        self.features['recency_score'] = self._calculate_recency_score()
        self.features['learning_curve'] = self._analyze_learning_curve_advanced()  # ENHANCED
        self.features['difficulty_progression'] = self._analyze_difficulty_progression()  # NEW

        return self.features

    def _calculate_difficulty_metrics(self) -> Dict:
        """
        A. Difficulty Depth Score
        """
        try:
            accepted = self.profile_data.get('submitStatsGlobal', {}).get('acSubmissionNum', [])

            easy_count = next((item['count'] for item in accepted if item['difficulty'] == 'Easy'), 0)
            medium_count = next((item['count'] for item in accepted if item['difficulty'] == 'Medium'), 0)
            hard_count = next((item['count'] for item in accepted if item['difficulty'] == 'Hard'), 0)
            total_solved = easy_count + medium_count + hard_count

            if total_solved > 0:
                depth_score = (1 * easy_count + 2.5 * medium_count + 4 * hard_count) / total_solved
                normalized_depth = (depth_score / 4) * 100
            else:
                depth_score = 0
                normalized_depth = 0

            easy_pct = (easy_count / total_solved * 100) if total_solved > 0 else 0
            medium_pct = (medium_count / total_solved * 100) if total_solved > 0 else 0
            hard_pct = (hard_count / total_solved * 100) if total_solved > 0 else 0

            if easy_pct > 50:
                profile_type = "Easy-Heavy"
            elif medium_pct > 50:
                profile_type = "Medium-Heavy"
            elif hard_pct > 30:
                profile_type = "Hard-Heavy"
            else:
                profile_type = "Balanced"

            return {
                'easy_count': easy_count,
                'medium_count': medium_count,
                'hard_count': hard_count,
                'total_solved': total_solved,
                'depth_score': depth_score,
                'normalized_depth': normalized_depth,
                'easy_percentage': easy_pct,
                'medium_percentage': medium_pct,
                'hard_percentage': hard_pct,
                'profile_type': profile_type
            }
        except Exception as e:
            print(f"Error calculating difficulty metrics: {e}")
            return {}

    def _calculate_topic_alignment(self, jd_topics: List[str] = None) -> Dict:
        """
        B. Topic Alignment Score
        """
        try:
            tag_counts = self.profile_data.get('tagProblemCounts', {})

            all_topics = {}
            for level in ['fundamental', 'intermediate', 'advanced']:
                for tag in tag_counts.get(level, []):
                    topic_name = tag['tagName'].lower()
                    all_topics[topic_name] = {
                        'count': tag['problemsSolved'],
                        'level': level
                    }

            total_topics_covered = len([t for t in all_topics.values() if t['count'] > 0])
            total_problems = self._calculate_difficulty_metrics()['total_solved']

            # Synonym map: JD topic name -> possible LeetCode tag names
            TOPIC_SYNONYMS = {
                'arrays': ['array', 'arrays'],
                'strings': ['string', 'strings'],
                'linked_list': ['linked list', 'linked-list', 'linkedlist'],
                'stack': ['stack', 'monotonic stack'],
                'queue': ['queue', 'monotonic queue'],
                'hash_table': ['hash table', 'hash map', 'hash set', 'hashtable', 'hashmap'],
                'tree': ['tree', 'binary tree', 'binary search tree', 'bst', 'segment tree'],
                'graph': ['graph', 'bfs', 'dfs', 'shortest path', 'topological sort'],
                'heap': ['heap', 'priority queue'],
                'dynamic_programming': ['dynamic programming', 'dp', 'memoization'],
                'greedy': ['greedy'],
                'binary_search': ['binary search'],
                'sorting': ['sorting', 'sort'],
                'recursion': ['recursion', 'divide and conquer'],
                'backtracking': ['backtracking'],
                'bit_manipulation': ['bit manipulation', 'bitmask'],
                'math': ['math', 'number theory', 'geometry', 'combinatorics'],
                'trie': ['trie', 'prefix tree'],
                'sliding_window': ['sliding window'],
                'two_pointers': ['two pointers', 'two pointer'],
            }

            if jd_topics and len(jd_topics) > 0:
                jd_topics_lower = [t.lower().replace('_', ' ') for t in jd_topics]
                matched_topics = []          # all candidate tags that matched
                matched_problems = 0
                jd_topics_satisfied = set()  # which JD topics found at least one match

                for jd_topic in jd_topics_lower:
                    # Get synonyms for this JD topic
                    synonyms = TOPIC_SYNONYMS.get(jd_topic.replace(' ', '_'), [jd_topic])
                    synonyms.append(jd_topic)  # also match the raw name

                    for candidate_topic, data in all_topics.items():
                        candidate_lower = candidate_topic.lower()
                        # Match if any synonym matches the candidate topic
                        if any(syn == candidate_lower or syn in candidate_lower for syn in synonyms):
                            if candidate_topic not in matched_topics:
                                matched_topics.append(candidate_topic)
                                matched_problems += data['count']
                            jd_topics_satisfied.add(jd_topic)

                # Coverage = what % of JD topics the candidate has ANY experience in
                # Capped at 100 — having 8 tags for 3 JD topics means 100%, not 266%
                topic_coverage = min(
                    (len(jd_topics_satisfied) / len(jd_topics_lower)) * 100,
                    100.0
                ) if jd_topics_lower else 0
                alignment_score = (matched_problems / total_problems * 100) if total_problems > 0 else 0
            else:
                topic_coverage = 0
                alignment_score = 0
                matched_topics = []
                matched_problems = 0

            # Shannon entropy: measures how evenly problems are distributed across topics.
            # Old metric (topics_covered / total_topics * 100) was always ~100% because
            # LeetCode auto-tags problems across many topics — it provided zero signal.
            # Entropy ranges from 0 (all problems in one topic) to log2(N) (perfectly even).
            # We normalize to 0-100 scale.
            topic_counts = [t['count'] for t in all_topics.values() if t['count'] > 0]
            if topic_counts and sum(topic_counts) > 0:
                total_count = sum(topic_counts)
                probabilities = [c / total_count for c in topic_counts]
                # Shannon entropy
                entropy = -sum(p * np.log2(p) for p in probabilities if p > 0)
                # Normalize: max entropy = log2(num_topics_with_problems)
                max_entropy = np.log2(len(topic_counts)) if len(topic_counts) > 1 else 1
                topic_diversity = (entropy / max_entropy) * 100 if max_entropy > 0 else 0
            else:
                topic_diversity = 0

            return {
                'total_topics_covered': total_topics_covered,
                'topic_diversity_score': topic_diversity,
                'jd_topic_coverage': topic_coverage,
                'jd_alignment_score': alignment_score,
                'matched_topics': matched_topics,
                'matched_problems': matched_problems,
                'all_topics': all_topics
            }
        except Exception as e:
            print(f"Error calculating topic alignment: {e}")
            return {}

    def _calculate_consistency_score(self) -> Dict:
        """
        C. Consistency Analysis
        """
        try:
            calendar_data = self.profile_data.get('userCalendar', {})
            submission_calendar = json.loads(calendar_data.get('submissionCalendar', '{}'))

            submissions_by_date = {}
            for timestamp, count in submission_calendar.items():
                date = datetime.fromtimestamp(int(timestamp))
                submissions_by_date[date.date()] = count

            total_days = len(submissions_by_date)
            active_days = sum(1 for count in submissions_by_date.values() if count > 0)
            current_streak = calendar_data.get('streak', 0)

            ninety_days_ago = datetime.now() - timedelta(days=90)
            recent_activity = [count for date, count in submissions_by_date.items()
                             if datetime.combine(date, datetime.min.time()) >= ninety_days_ago]

            recent_active_days = sum(1 for count in recent_activity if count > 0)
            recent_consistency = (recent_active_days / 90) * 100 if recent_activity else 0

            # 70% weight on recent active days ratio, 30% on streak (capped at 60 days)
            streak_component = min(current_streak / 60, 1.0) * 100
            consistency_score = min((recent_consistency * 0.7) + (streak_component * 0.3), 100.0)

            return {
                'total_active_days': active_days,
                'current_streak': current_streak,
                'recent_active_days_90': recent_active_days,
                'consistency_score': consistency_score
            }
        except Exception as e:
            print(f"Error calculating consistency: {e}")
            return {}

    def _calculate_attempt_quality(self) -> Dict:
        """
        D. Attempt Quality Evaluation
        """
        try:
            total_stats = self.profile_data.get('submitStats', {}).get('totalSubmissionNum', [])
            accepted_stats = self.profile_data.get('submitStatsGlobal', {}).get('acSubmissionNum', [])

            quality_metrics = {}

            for difficulty in ['Easy', 'Medium', 'Hard', 'All']:
                total_item = next((item for item in total_stats if item['difficulty'] == difficulty), None)
                accepted_item = next((item for item in accepted_stats if item['difficulty'] == difficulty), None)

                if total_item and accepted_item:
                    total_attempts = total_item['count']
                    total_submissions = total_item['submissions']
                    accepted_count = accepted_item['count']

                    if total_attempts > 0:
                        acceptance_rate = (accepted_count / total_attempts) * 100
                        avg_attempts_per_problem = total_submissions / total_attempts if total_attempts > 0 else 0
                    else:
                        acceptance_rate = 0
                        avg_attempts_per_problem = 0

                    quality_metrics[difficulty.lower()] = {
                        'acceptance_rate': acceptance_rate,
                        'avg_attempts': avg_attempts_per_problem,
                        'total_attempts': total_attempts,
                        'accepted': accepted_count
                    }

            all_metrics = quality_metrics.get('all', {})
            quality_score = all_metrics.get('acceptance_rate', 0)

            avg_attempts = all_metrics.get('avg_attempts', 0)
            if avg_attempts > 10:
                quality_score *= 0.6
            elif avg_attempts > 5:
                quality_score *= 0.8

            return {
                'quality_metrics_by_difficulty': quality_metrics,
                'overall_quality_score': min(quality_score, 100),
                'avg_attempts_per_problem': avg_attempts
            }
        except Exception as e:
            print(f"Error calculating attempt quality: {e}")
            return {}

    def _extract_contest_metrics(self) -> Dict:
        """
        Extract contest performance metrics.
        STUB: contest data is not available via the current GraphQL query;
        returns zeroed-out defaults.
        """
        try:
            return {
                'attended_count': 0,
                'rating': 0,
                'global_ranking': 0,
                'top_percentage': 0,
                'category': 'Not Participated'
            }
        except Exception as e:
            print(f"Error extracting contest metrics: {e}")
            return {}

    def _calculate_recency_score(self) -> Dict:
        """
        Calculate recency score
        """
        try:
            calendar_data = self.profile_data.get('userCalendar', {})
            submission_calendar = json.loads(calendar_data.get('submissionCalendar', '{}'))

            if not submission_calendar:
                return {'recency_score': 0, 'days_since_last_submission': 999}

            timestamps = [int(ts) for ts in submission_calendar.keys()]
            most_recent = max(timestamps)
            most_recent_date = datetime.fromtimestamp(most_recent)

            days_since = (datetime.now() - most_recent_date).days

            # Half-life of 60 days (was 30 — too aggressive, punished 2-month gaps harshly)
            # 60 days: 50%, 120 days: 25%, 180 days: 12.5%
            recency_score = 100 * (0.5 ** (days_since / 60))

            return {
                'days_since_last_submission': days_since,
                'recency_score': recency_score,
                'last_submission_date': most_recent_date.strftime('%Y-%m-%d')
            }
        except Exception as e:
            print(f"Error calculating recency: {e}")
            return {}

    def _analyze_learning_curve_advanced(self) -> Dict:
        """
        ADVANCED Learning Curve Modeling with Linear Regression
        Analyzes growth and improvement over time
        """
        try:
            calendar_data = self.profile_data.get('userCalendar', {})
            submission_calendar = json.loads(calendar_data.get('submissionCalendar', '{}'))

            # Group by month
            monthly_activity = {}
            for timestamp, count in submission_calendar.items():
                date = datetime.fromtimestamp(int(timestamp))
                month_key = date.strftime('%Y-%m')
                monthly_activity[month_key] = monthly_activity.get(month_key, 0) + count

            if len(monthly_activity) < 3:
                return {
                    'trend': 'insufficient_data',
                    'growth_rate': 0,
                    'months_active': len(monthly_activity),
                    'r_squared': 0,
                    'prediction_next_month': 0
                }

            # Prepare data for trend analysis
            sorted_months = sorted(monthly_activity.items())
            y = np.array([count for _, count in sorted_months])

            slope, intercept, _, r_squared = _fit_linear_trend(y)

            # Classify trend
            if slope > 10 and r_squared > 0.5:
                trend = 'strong_growth'
            elif slope > 5 and r_squared > 0.3:
                trend = 'moderate_growth'
            elif slope > -5:
                trend = 'stable'
            else:
                trend = 'declining'

            # Predict next month
            next_month_pred = slope * len(sorted_months) + intercept

            # Recent 6 months focus
            recent_6 = y[-6:] if len(y) >= 6 else y

            return {
                'trend': trend,
                'growth_rate': float(slope),
                'months_active': len(monthly_activity),
                'r_squared': float(r_squared),
                'prediction_next_month': float(max(next_month_pred, 0)),
                'recent_6_month_avg': float(np.mean(recent_6)),
                'model_intercept': float(intercept),
                'model_slope': float(slope)
            }
        except Exception as e:
            print(f"Error analyzing learning curve: {e}")
            return {}

    def _analyze_difficulty_progression(self) -> Dict:
        """
        Analyze difficulty progression based on current Easy/Medium/Hard distribution.
        Does NOT depend on calendar/submission history — uses aggregate stats only.

        Previously this method gated on submission_calendar being non-empty,
        which caused candidates with private/empty calendars (but valid solve
        counts) to get progression_score=0 even with 100+ hard problems.
        """
        try:
            diff_metrics = self._calculate_difficulty_metrics()

            if not diff_metrics or diff_metrics.get('total_solved', 0) == 0:
                return {
                    'progression_detected': False,
                    'progression_score': 0,
                    'current_difficulty_focus': 'Unknown'
                }

            easy_pct = diff_metrics.get('easy_percentage', 0)
            medium_pct = diff_metrics.get('medium_percentage', 0)
            hard_pct = diff_metrics.get('hard_percentage', 0)

            # Evidence of progression: has a solid medium base AND meaningful hard count
            progression_detected = False
            progression_score = 0

            if hard_pct > 10 and medium_pct > 30:
                # Strong progression: solving hards on top of a medium foundation
                progression_detected = True
                progression_score = min(hard_pct * 2 + medium_pct, 100)
            elif hard_pct > 5 and medium_pct > 40:
                # Moderate progression: mostly medium with some hard
                progression_detected = True
                progression_score = min(hard_pct * 1.5 + medium_pct * 0.5, 70)

            return {
                'progression_detected': progression_detected,
                'progression_score': progression_score,
                'current_difficulty_focus': diff_metrics.get('profile_type', 'Unknown')
            }
        except Exception as e:
            print(f"Error analyzing difficulty progression: {e}")
            return {
                'progression_detected': False,
                'progression_score': 0,
                'current_difficulty_focus': 'Unknown'
            }

    def get_feature_vector(self) -> np.ndarray:
        """
        Convert features to numerical vector for ML models
        NOTE: Excludes jd_alignment (always 0.0, dropped in Phase 5)
        """
        if not self.features:
            self.extract_all_features()

        # 11 features: removed jd_alignment_score at index 5
        feature_vector = [
            self.features['difficulty_metrics'].get('easy_count', 0),
            self.features['difficulty_metrics'].get('medium_count', 0),
            self.features['difficulty_metrics'].get('hard_count', 0),
            self.features['difficulty_metrics'].get('normalized_depth', 0),
            self.features['topic_alignment'].get('topic_diversity_score', 0),
            # DROPPED: self.features['topic_alignment'].get('jd_alignment_score', 0),
            self.features['consistency_score'].get('consistency_score', 0),
            self.features['attempt_quality'].get('overall_quality_score', 0),
            self.features['recency_score'].get('recency_score', 0),
            self.features['learning_curve'].get('growth_rate', 0),
            self.features['learning_curve'].get('r_squared', 0),
            self.features['difficulty_progression'].get('progression_score', 0)
        ]

        return np.array(feature_vector)

    def get_feature_names(self) -> List[str]:
        """
        Get names of features in the feature vector (11 features)
        NOTE: jd_alignment was dropped in Phase 5 (always 0.0)
        """
        return [
            'easy_count',
            'medium_count',
            'hard_count',
            'depth_score',
            'topic_diversity',
            # DROPPED: 'jd_alignment',
            'consistency',
            'attempt_quality',
            'recency',
            'growth_rate',
            'learning_fit_quality',
            'difficulty_progression'
        ]


# ---------------------------------------------------------------------------
# 4. DatasetProcessor
# ---------------------------------------------------------------------------

class DatasetProcessor:
    """
    Unified dataset processing: extraction, cleanup, preparation
    """

    @staticmethod
    def extract_features_from_profiles(
        profiles_path: str,
        sample_csv: str,
        output_csv: str,
        use_new_labels: bool = True
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Extract features from LeetCode profiles

        Args:
            profiles_path: Path to collected_profiles.json
            sample_csv: Path to sampled_usernames.csv
            output_csv: Path to save training dataset
            use_new_labels: Use composite labels (True) or contest rating (False)

        Returns:
            Tuple of (DataFrame, statistics dictionary)
        """
        if not os.path.exists(profiles_path):
            raise FileNotFoundError(f"Profiles file not found: {profiles_path}")

        if not os.path.exists(sample_csv):
            raise FileNotFoundError(f"Sample CSV not found: {sample_csv}")

        print("Loading profiles...")
        with open(profiles_path, 'r', encoding='utf-8') as f:
            profiles = json.load(f)

        print("Loading sample usernames...")
        sample_df = pd.read_csv(sample_csv)
        usernames = set(sample_df['username'].unique())

        rows = []
        stats = {'success': 0, 'failed': 0, 'failed_users': []}

        print(f"Extracting features for {len(usernames)} profiles...")
        for i, username in enumerate(usernames, 1):
            if i % 50 == 0:
                print(f"  [{i}/{len(usernames)}] Processed...")

            if username not in profiles:
                stats['failed'] += 1
                stats['failed_users'].append(username)
                continue

            try:
                profile = profiles[username]
                feature_engineer = EnhancedLeetCodeFeatureEngineer(profile)
                features = feature_engineer.extract_all_features()
                rating = sample_df[sample_df['username'] == username]['rating'].values
                group = sample_df[sample_df['username'] == username]['group'].values

                if len(rating) > 0:
                    row_data = {'username': username, 'rating': rating[0], 'group': group[0]}
                    row_data.update(features)

                    if use_new_labels:
                        row_data['label_score'] = DatasetProcessor._calculate_composite_label_score(features)
                        row_data['label_class'] = DatasetProcessor._assign_label_class(row_data['label_score'])
                    else:
                        row_data['label_score'] = DatasetProcessor._legacy_label_score(rating[0])
                        row_data['label_class'] = DatasetProcessor._legacy_label_class(rating[0])

                    rows.append(row_data)
                    stats['success'] += 1
            except Exception as e:
                stats['failed'] += 1
                stats['failed_users'].append(username)
                continue

        df = pd.DataFrame(rows)
        df.to_csv(output_csv, index=False)

        print(f"\n[OK] Feature extraction complete!")
        print(f"  Successfully extracted: {stats['success']}")
        print(f"  Failed: {stats['failed']}")
        print(f"  Dataset saved to: {output_csv}")

        return df, stats

    @staticmethod
    def cleanup_dataset(
        dataset_csv: str,
        output_csv: str = None,
        auto_remove: bool = True
    ) -> pd.DataFrame:
        """
        Clean dataset by removing rows with all zero features

        Args:
            dataset_csv: Path to training dataset
            output_csv: Path to save cleaned dataset (None = overwrite)
            auto_remove: Automatically remove zero-feature rows

        Returns:
            Cleaned DataFrame
        """
        df = pd.read_csv(dataset_csv)

        feature_columns = [
            'easy_count', 'medium_count', 'hard_count', 'depth_score',
            'topic_diversity', 'consistency', 'attempt_quality',
            'recency', 'growth_rate', 'learning_fit_quality', 'difficulty_progression'
        ]

        zero_rows_mask = (df[feature_columns] == 0).all(axis=1)
        zero_count = zero_rows_mask.sum()

        print(f"\n{'='*80}")
        print(f"DATASET CLEANUP ANALYSIS")
        print(f"{'='*80}")
        print(f"Total rows: {len(df)}")
        print(f"Rows with all features = 0: {zero_count}")

        if zero_count > 0 and auto_remove:
            print(f"\nRemoving {zero_count} rows with all zero features...")
            df_cleaned = df[~zero_rows_mask].reset_index(drop=True)

            save_path = output_csv if output_csv else dataset_csv
            df_cleaned.to_csv(save_path, index=False)
            print(f"[OK] Cleaned dataset saved ({len(df_cleaned)} rows)")
            return df_cleaned

        return df

    @staticmethod
    def sample_usernames(
        input_csv: str,
        output_csv: str = None,
        samples_per_group: int = 500
    ) -> pd.DataFrame:
        """
        Sample usernames stratified by rating groups

        Args:
            input_csv: Path to leetcode_indian_userrating.csv
            output_csv: Path to save sampled usernames
            samples_per_group: Number of samples per group

        Returns:
            Sampled DataFrame
        """
        if not os.path.exists(input_csv):
            raise FileNotFoundError(f"Input file not found: {input_csv}")

        df = pd.read_csv(input_csv)
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

        top = df[df["rating"] > 2400]
        middle = df[(df["rating"] >= 1800) & (df["rating"] <= 2400)]
        bottom = df[df["rating"] < 1800]

        sampled_parts = []
        for name, group_df in [("top", top), ("middle", middle), ("bottom", bottom)]:
            if len(group_df) == 0:
                continue

            sample_size = min(samples_per_group, len(group_df))
            if len(group_df) > sample_size:
                sampled = group_df.sample(n=sample_size, random_state=42).copy()
            else:
                sampled = group_df.copy()

            sampled["group"] = name
            sampled_parts.append(sampled)

        result = pd.concat(sampled_parts, ignore_index=True)

        if output_csv:
            result.to_csv(output_csv, index=False)
            print(f"[OK] Sampled usernames saved to: {output_csv}")

        return result

    @staticmethod
    def _calculate_composite_label_score(features: dict) -> float:
        """Calculate new composite label score from features"""
        def get_problems_factor(total):
            if total >= 500: return 1.0
            elif total >= 300: return 0.8
            elif total >= 150: return 0.6
            elif total >= 50: return 0.4
            else: return 0.2

        def get_hard_pct_factor(total_hard, total_solved):
            if total_solved == 0: return 0.0
            pct = (total_hard / total_solved) * 100
            if pct >= 20: return 1.0
            elif pct >= 10: return 0.75
            elif pct >= 5: return 0.5
            elif pct > 0: return 0.25
            else: return 0.0

        total_problems = features.get('easy_count', 0) + features.get('medium_count', 0) + features.get('hard_count', 0)
        hard_count = features.get('hard_count', 0)

        problems_factor = get_problems_factor(total_problems)
        hard_pct_factor = get_hard_pct_factor(hard_count, total_problems)
        consistency_factor = features.get('consistency', 0) / 100
        attempt_quality_factor = features.get('attempt_quality', 0) / 100

        label_score = (problems_factor * 30) + (hard_pct_factor * 30) + (consistency_factor * 20) + (attempt_quality_factor * 20)
        return round(label_score, 2)

    @staticmethod
    def _assign_label_class(label_score: float) -> int:
        """Assign class based on composite score"""
        if label_score >= 70:
            return 2  # Strong
        elif label_score >= 45:
            return 1  # Average
        else:
            return 0  # Weak

    @staticmethod
    def _legacy_label_score(rating: float) -> float:
        """Legacy scoring based on contest rating only"""
        if rating >= 2800: return 95
        if rating >= 2600: return 88
        if rating >= 2400: return 80
        if rating >= 2200: return 70
        if rating >= 2000: return 60
        if rating >= 1800: return 50
        return 35

    @staticmethod
    def _legacy_label_class(rating: float) -> int:
        """Legacy classification based on contest rating"""
        if rating >= 2200: return 2
        if rating >= 1800: return 1
        return 0


# ---------------------------------------------------------------------------
# 5. collect_and_process_batch (top-level convenience function)
# ---------------------------------------------------------------------------

def collect_and_process_batch(
    usernames: List[str],
    output_json: str,
    output_csv: str,
    delay: float = 0.5
) -> Tuple[dict, pd.DataFrame]:
    """
    End-to-end pipeline: collect profiles and extract features

    Args:
        usernames: List of usernames to process
        output_json: Path to save collected profiles
        output_csv: Path to save processed dataset
        delay: Delay between requests

    Returns:
        Tuple of (profiles dict, features dataframe)
    """
    # Step 1: Collect profiles
    print("=" * 80)
    print("STEP 1: Collecting LeetCode Profiles")
    print("=" * 80)
    profiles = CandidateDataCollector.batch_collect(usernames, delay=delay)

    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(profiles, f, indent=2)
    print(f"[OK] Profiles saved to: {output_json}")

    # Step 2: Extract features
    print("\n" + "=" * 80)
    print("STEP 2: Extracting Features")
    print("=" * 80)
    processor = DatasetProcessor()
    features_df, stats = processor.extract_features_from_profiles(
        profiles_path=output_json,
        sample_csv=str(_APP_DIR / "csv_files" / "sampled_usernames.csv"),
        output_csv=output_csv,
        use_new_labels=True
    )

    return profiles, features_df
