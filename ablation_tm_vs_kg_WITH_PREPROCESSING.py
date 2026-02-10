"""
FIXED ABLATION STUDY: Knowledge Graph vs Topic Modeling
WITH PROPER TEXT PREPROCESSING

This version includes:
1. Proper English preprocessing (stopwords, lemmatization, cleaning)
2. Proper Arabic preprocessing (normalization, diacritics removal, Arabic stopwords)
3. Clean topics before training BERTopic
4. Supervised topic-to-aspect mapping
5. Statistical significance testing

Author: Fixed version based on Lujain's preprocessing pipeline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import List, Set, Dict, Tuple
import re
import ast
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Preprocessing imports
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import string

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Topic modeling imports
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

# ============================================================================
# SECTION 1: TEXT PREPROCESSING
# ============================================================================

class EnglishPreprocessor:
    """
    English text preprocessing for topic modeling
    Based on Lujain's preprocessing pipeline
    """
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Compile regex patterns
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\S+@\S+')
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#\w+')
        self.number_pattern = re.compile(r'\b\d+\b')
        self.whitespace_pattern = re.compile(r'\s+')
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not isinstance(text, str):
            return ""
        
        # Remove URLs, emails, mentions, hashtags
        text = self.url_pattern.sub('', text)
        text = self.email_pattern.sub('', text)
        text = self.mention_pattern.sub('', text)
        text = self.hashtag_pattern.sub('', text)
        
        # Remove numbers
        text = self.number_pattern.sub('', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = self.whitespace_pattern.sub(' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text"""
        if not text:
            return []
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords"""
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def filter_tokens(self, tokens: List[str], min_length: int = 2, max_length: int = 20) -> List[str]:
        """Filter tokens by length and alphabetic check"""
        filtered = []
        for token in tokens:
            if len(token) < min_length or len(token) > max_length:
                continue
            if not token.isalpha():
                continue
            filtered.append(token)
        return filtered
    
    def preprocess_text(self, text: str) -> str:
        """Complete preprocessing pipeline"""
        # Step 1: Clean
        text = self.clean_text(text)
        
        # Step 2: Tokenize
        tokens = self.tokenize(text)
        
        # Step 3: Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Step 4: Lemmatize
        tokens = self.lemmatize_tokens(tokens)
        
        # Step 5: Filter
        tokens = self.filter_tokens(tokens)
        
        return ' '.join(tokens)
    
    def preprocess_documents(self, documents: List[str]) -> List[str]:
        """Preprocess multiple documents"""
        return [self.preprocess_text(doc) for doc in documents]


class ArabicPreprocessor:
    """
    Arabic text preprocessing for topic modeling
    Based on Lujain's Arabic preprocessing pipeline
    """
    
    def __init__(self):
        # Arabic stopwords from NLTK + custom additions
        self.stop_words = set(stopwords.words("arabic"))
        self.stop_words.update((
            'من', 'علي', 'إلي', 'في', 'هو', 'متي', 'ان', 'كان', 'كانت', 'الا', 'مع',
            'حتي', 'انا', 'اي', 'لكل', 'تكن', 'يكن', 'يكون', 'تكون', 'عنها', 'عنه', 'عن',
            'كان', 'كانت', 'كنت', 'كنتم', 'الي', 'عليها', 'عليه', 'اليها', 'يمكن'
        ))
        
        # Compile regex patterns
        self.diacritics_pattern = re.compile(r'[\u0617-\u061A\u064B-\u0652]')
        self.arabic_chars_pattern = re.compile(r'[^\u0600-\u06FF\s]')
        self.numbers_pattern = re.compile(r'\d+')
        self.punctuation_pattern = re.compile(r'[^\w\s]')
        self.tatweel_pattern = re.compile(r'[ـ]+')
    
    def normalize_arabic(self, text: str) -> str:
        """Normalize Arabic characters"""
        text = re.sub("[إأآا]", "ا", text)
        text = re.sub("ى", "ي", text)
        text = re.sub("ؤ", "و", text)
        text = re.sub("ة", "ه", text)
        text = re.sub("گ", "ك", text)
        return text
    
    def remove_diacritics(self, text: str) -> str:
        """Remove Arabic diacritics"""
        return self.diacritics_pattern.sub('', text)
    
    def clean_text(self, text: str) -> str:
        """Clean Arabic text"""
        # Remove tatweel
        text = self.tatweel_pattern.sub('', text)
        
        # Keep Arabic characters only
        text = self.arabic_chars_pattern.sub('', text)
        
        # Remove numbers
        text = self.numbers_pattern.sub('', text)
        
        # Remove punctuation
        text = self.punctuation_pattern.sub('', text)
        
        return text
    
    def tokenize_and_remove_stopwords(self, text: str) -> List[str]:
        """Tokenize and remove stopwords"""
        tokens = word_tokenize(text)
        return [word for word in tokens if word not in self.stop_words and len(word) > 1]
    
    def preprocess_text(self, text: str) -> str:
        """Complete Arabic preprocessing pipeline"""
        if not isinstance(text, str):
            return ""
        
        # Step 1: Normalize
        text = self.normalize_arabic(text)
        
        # Step 2: Remove diacritics
        text = self.remove_diacritics(text)
        
        # Step 3: Clean
        text = self.clean_text(text)
        
        # Step 4: Tokenize and remove stopwords
        tokens = self.tokenize_and_remove_stopwords(text)
        
        return ' '.join(tokens)
    
    def preprocess_documents(self, documents: List[str]) -> List[str]:
        """Preprocess multiple documents"""
        return [self.preprocess_text(doc) for doc in documents]


# ============================================================================
# SECTION 2: EVALUATION METRICS
# ============================================================================

def extract_aspect_only(entity_aspect_pairs: Set[str]) -> Set[str]:
    """
    Extract just the aspect part from ENTITY#ASPECT pairs
    Used for SE14 which only has aspect labels (no entities)
    """
    aspects = set()
    for pair in entity_aspect_pairs:
        if '#' in pair:
            aspect = pair.split('#', 1)[1]
            aspects.add(aspect)
        else:
            aspects.add(pair)
    return aspects


def parse_aspect_category(category_str: str) -> Set[str]:
    """
    Parse aspect categories from string format
    Handles multiple formats including space-separated (ACOS)
    """
    if pd.isna(category_str) or category_str == 'none' or category_str == '':
        return set()
    
    category_str = str(category_str).strip()
    
    # Try to evaluate as Python literal (for string lists)
    try:
        if category_str.startswith('[') and category_str.endswith(']'):
            category_list = ast.literal_eval(category_str)
            
            if isinstance(category_list, list):
                aspects = set()
                for item in category_list:
                    item = str(item).lower().strip()
                    
                    # Extract ENTITY#ASPECT pattern
                    pattern = r'([a-z_]+)#([a-z_\s]+)'
                    matches = re.findall(pattern, item)
                    
                    for entity, aspect in matches:
                        aspect = aspect.strip().replace(' ', '_')
                        aspects.add(f"{entity}#{aspect}")
                
                if aspects:
                    return aspects
    except (ValueError, SyntaxError, TypeError):
        pass
    
    # Fallback: regex on raw string
    category_str = category_str.lower()
    category_str = category_str.replace('[', '').replace(']', '').replace("'", '').replace('"', '')
    
    # Handle space-separated format (ACOS): "food quality" → "food#quality"
    if ' ' in category_str and '#' not in category_str and ',' not in category_str:
        parts = category_str.strip().split()
        if len(parts) == 2:
            return {f"{parts[0]}#{parts[1].replace(' ', '_')}"}
        elif len(parts) > 2:
            entity = parts[0]
            aspect = '_'.join(parts[1:])
            return {f"{entity}#{aspect}"}
    
    # Extract ENTITY#ASPECT pattern
    pattern = r'([a-z_]+)#([a-z_\s]+)'
    matches = re.findall(pattern, category_str)
    
    aspects = set()
    for entity, aspect in matches:
        aspect = aspect.strip().replace(' ', '_')
        aspects.add(f"{entity}#{aspect}")
    
    return aspects


def calculate_metrics(gold_aspects: List[Set[str]], 
                     predictions: List[Set[str]],
                     entity_or_aspect_match: bool = True) -> Dict[str, float]:
    """
    Calculate precision, recall, and F1 scores
    
    Args:
        gold_aspects: List of gold standard aspect sets
        predictions: List of predicted aspect sets
        entity_or_aspect_match: If True, match if EITHER entity OR aspect matches
    """
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for gold, pred in zip(gold_aspects, predictions):
        if not gold:
            false_positives += len(pred)
            continue
        
        if not pred:
            false_negatives += len(gold)
            continue
        
        # Calculate matches
        if entity_or_aspect_match:
            # Flexible matching: entity OR aspect must match
            for p in pred:
                matched = False
                for g in gold:
                    if '#' in p and '#' in g:
                        p_entity, p_aspect = p.split('#', 1)
                        g_entity, g_aspect = g.split('#', 1)
                        if p_entity == g_entity or p_aspect == g_aspect:
                            matched = True
                            break
                    elif p == g:
                        matched = True
                        break
                
                if matched:
                    true_positives += 1
                else:
                    false_positives += 1
            
            for g in gold:
                matched = False
                for p in pred:
                    if '#' in p and '#' in g:
                        p_entity, p_aspect = p.split('#', 1)
                        g_entity, g_aspect = g.split('#', 1)
                        if p_entity == g_entity or p_aspect == g_aspect:
                            matched = True
                            break
                    elif p == g:
                        matched = True
                        break
                
                if not matched:
                    false_negatives += 1
        else:
            # Exact matching
            matched_pred = pred & gold
            true_positives += len(matched_pred)
            false_positives += len(pred - gold)
            false_negatives += len(gold - pred)
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def calculate_instance_f1(gold_aspects: List[Set[str]], 
                         predictions: List[Set[str]],
                         entity_or_aspect_match: bool = True) -> List[float]:
    """Calculate F1 score for each instance"""
    f1_scores = []
    
    for gold, pred in zip(gold_aspects, predictions):
        if not gold and not pred:
            f1_scores.append(1.0)
            continue
        
        if not gold or not pred:
            f1_scores.append(0.0)
            continue
        
        # Calculate per-instance metrics
        if entity_or_aspect_match:
            tp = 0
            for p in pred:
                for g in gold:
                    if '#' in p and '#' in g:
                        p_entity, p_aspect = p.split('#', 1)
                        g_entity, g_aspect = g.split('#', 1)
                        if p_entity == g_entity or p_aspect == g_aspect:
                            tp += 1
                            break
                    elif p == g:
                        tp += 1
                        break
        else:
            tp = len(pred & gold)
        
        fp = len(pred) - tp
        fn = len(gold) - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        f1_scores.append(f1)
    
    return f1_scores


# ============================================================================
# SECTION 3: TOPIC MODELING WITH PREPROCESSING
# ============================================================================

def train_bertopic_with_preprocessing(sentences: List[str], 
                                     language: str = 'english',
                                     n_topics: int = 10) -> Tuple[BERTopic, List[str]]:
    """
    Train BERTopic with proper preprocessing
    
    Args:
        sentences: Raw training sentences
        language: 'english' or 'arabic'
        n_topics: Number of topics
        
    Returns:
        Tuple of (trained BERTopic model, preprocessed sentences)
    """
    print(f"Training BERTopic on {len(sentences)} sentences (language: {language})...")
    
    # CRITICAL: Preprocess text BEFORE training
    if language == 'english':
        preprocessor = EnglishPreprocessor()
        print("  Using English BERT embeddings")
        embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    else:  # Arabic
        preprocessor = ArabicPreprocessor()
        print("  Using Arabic BERT embeddings (araBERT)")
        embedding_model = "aubmindlab/bert-base-arabertv2"
    
    # Preprocess all sentences
    preprocessed_sentences = preprocessor.preprocess_documents(sentences)
    
    # Train BERTopic on PREPROCESSED text
    topic_model = BERTopic(
        embedding_model=embedding_model,
        nr_topics=n_topics,
        language=language if language == 'english' else None,
        verbose=False
    )
    
    topics, probs = topic_model.fit_transform(preprocessed_sentences)
    
    # Count topics (excluding outliers)
    unique_topics = len(set(topics)) - (1 if -1 in topics else 0)
    print(f"✓ Discovered {unique_topics} topics (excluding outliers)")
    
    return topic_model, preprocessed_sentences


def map_topics_to_aspects_supervised(topic_model: BERTopic,
                                     preprocessed_sentences: List[str],
                                     gold_labels: List[Set[str]]) -> Dict[int, str]:
    """
    Map topics to aspect categories using supervised gold labels
    
    Args:
        topic_model: Trained BERTopic model
        preprocessed_sentences: Preprocessed sentences
        gold_labels: Gold aspect labels for each sentence
        
    Returns:
        Dictionary mapping topic_id -> aspect_category
    """
    print("\nMapping topics to aspect categories using gold labels...")
    
    # Get topic assignments for each sentence
    topics, _ = topic_model.transform(preprocessed_sentences)
    
    # For each topic, collect gold labels of sentences assigned to it
    topic_to_labels = {}
    for topic_id, gold_set in zip(topics, gold_labels):
        if topic_id == -1:  # Skip outliers
            continue
        
        if topic_id not in topic_to_labels:
            topic_to_labels[topic_id] = []
        
        # Extract first aspect from gold set (if multiple)
        if gold_set:
            first_aspect = list(gold_set)[0]
            topic_to_labels[topic_id].append(first_aspect)
    
    # Map each topic to most common aspect
    topic_to_aspect = {}
    for topic_id, label_list in topic_to_labels.items():
        if label_list:
            # Count frequencies
            label_counts = Counter(label_list)
            most_common_aspect = label_counts.most_common(1)[0][0]
            topic_to_aspect[topic_id] = most_common_aspect
        else:
            topic_to_aspect[topic_id] = "unknown"
    
    # Print topic mappings
    print("\n" + "="*80)
    print("DISCOVERED TOPICS AND ASPECT MAPPINGS")
    print("="*80 + "\n")
    
    for topic_id in sorted(topic_to_aspect.keys()):
        topic_words = topic_model.get_topic(topic_id)
        if topic_words:
            words = ', '.join([word for word, _ in topic_words[:8]])
            aspect = topic_to_aspect[topic_id]
            n_sentences = len([t for t in topics if t == topic_id])
            print(f"Topic {topic_id} ({n_sentences} sentences):")
            print(f"  Words: {words}")
            print(f"  Mapped to: {aspect}\n")
    
    return topic_to_aspect


def predict_aspects_with_topic_model(topic_model: BERTopic,
                                    topic_to_aspect: Dict[int, str],
                                    test_sentences: List[str],
                                    language: str = 'english') -> List[Set[str]]:
    """
    Predict aspects using trained topic model
    
    Args:
        topic_model: Trained BERTopic model
        topic_to_aspect: Topic-to-aspect mapping
        test_sentences: Test sentences to predict
        language: 'english' or 'arabic'
        
    Returns:
        List of predicted aspect sets
    """
    # Preprocess test sentences
    if language == 'english':
        preprocessor = EnglishPreprocessor()
    else:
        preprocessor = ArabicPreprocessor()
    
    preprocessed_test = preprocessor.preprocess_documents(test_sentences)
    
    # Get topic assignments
    topics, _ = topic_model.transform(preprocessed_test)
    
    # Map topics to aspects
    predictions = []
    for topic_id in topics:
        if topic_id in topic_to_aspect:
            aspect = topic_to_aspect[topic_id]
            if aspect != "unknown":
                predictions.append({aspect})
            else:
                predictions.append(set())
        else:
            predictions.append(set())
    
    return predictions


# ============================================================================
# SECTION 4: MAIN ABLATION STUDY FUNCTION
# ============================================================================

def run_dataset_ablation(dataset_name: str,
                        predictions_file: str,
                        train_file: str,
                        test_file: str,
                        dataset_filter: str,
                        language: str = 'english',
                        output_dir: str = '/content/drive/MyDrive/colab_files') -> Dict:
    """
    Run ablation study for one dataset with PROPER PREPROCESSING
    
    Args:
        dataset_name: Name of dataset
        predictions_file: Path to predictions CSV
        train_file: Path to training CSV
        test_file: Path to test CSV (for SE14 gold labels)
        dataset_filter: Filter string for training data
        language: 'english' or 'arabic'
        output_dir: Directory to save plots
    
    Returns:
        Dictionary with results
    """
    print("\n" + "="*100)
    print(f"PROCESSING: {dataset_name}")
    print("="*100 + "\n")
    
    print("="*80)
    print(f"ABLATION STUDY: {dataset_name.upper()}")
    print("="*80 + "\n")
    
    # Load data
    print(f"[1/5] Loading data...")
    preds_df = pd.read_csv(predictions_file)
    train_df = pd.read_csv(train_file)
    
    # Filter training data
    print(f"  Filtering training data for dataset: {dataset_filter}")
    print(f"  Using ALL aspects (implicit + explicit) for topic training")
    
    if 'dataset' in train_df.columns:
        train_filtered = train_df[train_df['dataset'] == dataset_filter].copy()
    else:
        train_filtered = train_df.copy()
    
    print(f"✓ Loaded {len(preds_df)} test predictions")
    print(f"✓ Loaded {len(train_filtered)} total training examples (implicit + explicit)")
    print(f"  (Filtered from {len(train_df)} total training examples)")
    
    # Prepare training data
    train_sentences = train_filtered['sentence'].tolist()
    train_categories = [parse_aspect_category(cat) for cat in train_filtered['category']]
    
    # Train BERTopic WITH PREPROCESSING
    print(f"\n[2/5] Training BERTopic on training data with supervised aspect mapping...")
    topic_model, preprocessed_train = train_bertopic_with_preprocessing(
        train_sentences,
        language=language,
        n_topics=10
    )
    
    # Supervised topic mapping
    topic_to_aspect = map_topics_to_aspects_supervised(
        topic_model,
        preprocessed_train,
        train_categories
    )
    
    # Generate predictions
    print(f"\n[3/5] Generating Topic Modeling predictions on test data...")
    test_sentences = preds_df['sentence'].tolist()
    tm_predictions = predict_aspects_with_topic_model(
        topic_model,
        topic_to_aspect,
        test_sentences,
        language=language
    )
    
    print(f"  Processed {len(tm_predictions)} examples...")
    
    # Parse predictions and gold labels
    print(f"\n[4/5] Parsing predictions and gold labels...")
    
    kg_predictions = [parse_aspect_category(row['preds_asPairs']) for _, row in preds_df.iterrows()]
    
    # Handle SE14 special case
    if dataset_name == 'SemEval2014':
        print(f"  Special handling for SE14: Gold labels are category terms (not ENTITY#ASPECT pairs)")
        print(f"  Extracting aspect-only from predictions for comparison...")
        
        # Parse gold labels as category terms
        gold_aspects_raw = []
        for _, row in preds_df.iterrows():
            category = row.get('Gold_category', row.get('category', ''))
            
            if pd.isna(category) or category == '':
                gold_aspects_raw.append(set())
            else:
                try:
                    cat_str = str(category).strip()
                    if cat_str.startswith('[') and cat_str.endswith(']'):
                        cat_list = ast.literal_eval(cat_str)
                        if isinstance(cat_list, list):
                            cat_list = [str(c).lower().strip() for c in cat_list]
                        else:
                            cat_list = [str(cat_list).lower().strip()]
                    else:
                        cat_list = [cat_str.lower().strip()]
                    
                    # Split by / to get individual terms
                    categories = set()
                    for cat in cat_list:
                        terms = cat.split('/')
                        for term in terms:
                            term = term.strip().replace(' ', '_')
                            if term and term != 'none':
                                categories.add(term)
                    
                    gold_aspects_raw.append(categories)
                except:
                    gold_aspects_raw.append(set())
        
        # Extract aspect-only from predictions
        kg_predictions_eval = [extract_aspect_only(pred) for pred in kg_predictions]
        tm_predictions_eval = [extract_aspect_only(pred) for pred in tm_predictions]
        gold_aspects = gold_aspects_raw
        
    else:
        # Normal case
        if 'category' in preds_df.columns:
            gold_aspects = [parse_aspect_category(row['category']) for _, row in preds_df.iterrows()]
        elif 'Gold_category' in preds_df.columns:
            gold_aspects = [parse_aspect_category(row['Gold_category']) for _, row in preds_df.iterrows()]
        else:
            print("  WARNING: Neither 'category' nor 'Gold_category' column found!")
            gold_aspects = [set() for _ in range(len(preds_df))]
        
        kg_predictions_eval = kg_predictions
        tm_predictions_eval = tm_predictions
    
    print(f"  Sample KG prediction: {list(kg_predictions_eval[0]) if kg_predictions_eval[0] else 'empty'}")
    print(f"  Sample TM prediction: {list(tm_predictions_eval[0]) if tm_predictions_eval[0] else 'empty'}")
    print(f"  Sample gold aspect: {list(gold_aspects[0]) if gold_aspects[0] else 'empty'}")
    
    # Evaluate
    print(f"\n[5/5] Evaluating and comparing...")
    
    if dataset_name == 'SemEval2014':
        print(f"  Using aspect-only matching for SE14 (no entity information available)")
        kg_metrics = calculate_metrics(gold_aspects, kg_predictions_eval, entity_or_aspect_match=False)
        kg_f1s = calculate_instance_f1(gold_aspects, kg_predictions_eval, entity_or_aspect_match=False)
        
        tm_metrics = calculate_metrics(gold_aspects, tm_predictions_eval, entity_or_aspect_match=False)
        tm_f1s = calculate_instance_f1(gold_aspects, tm_predictions_eval, entity_or_aspect_match=False)
    else:
        print(f"  Using flexible matching: EITHER entity OR aspect must match (like your KG eval)")
        kg_metrics = calculate_metrics(gold_aspects, kg_predictions_eval, entity_or_aspect_match=True)
        kg_f1s = calculate_instance_f1(gold_aspects, kg_predictions_eval, entity_or_aspect_match=True)
        
        tm_metrics = calculate_metrics(gold_aspects, tm_predictions_eval, entity_or_aspect_match=True)
        tm_f1s = calculate_instance_f1(gold_aspects, tm_predictions_eval, entity_or_aspect_match=True)
    
    print(f"\n✓ Knowledge Graph Results:")
    print(f"  Precision: {kg_metrics['precision']:.4f}")
    print(f"  Recall:    {kg_metrics['recall']:.4f}")
    print(f"  F1 Score:  {kg_metrics['f1']:.4f}")
    
    print(f"\n✓ Topic Modeling Results:")
    print(f"  Precision: {tm_metrics['precision']:.4f}")
    print(f"  Recall:    {tm_metrics['recall']:.4f}")
    print(f"  F1 Score:  {tm_metrics['f1']:.4f}")
    
    # Statistical testing
    print("\n" + "="*80)
    print("STATISTICAL SIGNIFICANCE TESTING")
    print("="*80 + "\n")
    
    # Paired t-test
    t_stat, p_value = stats.ttest_rel(kg_f1s, tm_f1s)
    print(f"Paired t-test:")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_value:.4f}")
    print(f"  Significant (p < 0.05): {p_value < 0.05}")
    
    # Wilcoxon signed-rank test
    try:
        w_stat, w_p_value = stats.wilcoxon(kg_f1s, tm_f1s)
        print(f"\nWilcoxon signed-rank test:")
        print(f"  W-statistic: {w_stat:.4f}")
        print(f"  p-value: {w_p_value:.4f}")
        print(f"  Significant (p < 0.05): {w_p_value < 0.05}")
    except:
        w_p_value = np.nan
        print(f"\nWilcoxon signed-rank test:")
        print(f"  Could not compute (insufficient variation)")
    
    # Effect size (Cohen's d)
    mean_diff = np.mean(kg_f1s) - np.mean(tm_f1s)
    pooled_std = np.sqrt((np.var(kg_f1s) + np.var(tm_f1s)) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0.0
    
    if abs(cohens_d) < 0.2:
        interpretation = "negligible"
    elif abs(cohens_d) < 0.5:
        interpretation = "small"
    elif abs(cohens_d) < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"
    
    print(f"\nEffect Size (Cohen's d):")
    print(f"  d = {cohens_d:.4f}")
    print(f"  Interpretation: {interpretation}")
    print(f"  (Positive d favors KG, negative favors TM)")
    
    print(f"\nMean F1 Comparison:")
    print(f"  Knowledge Graph: {np.mean(kg_f1s):.4f} (±{np.std(kg_f1s):.4f})")
    print(f"  Topic Modeling:  {np.mean(tm_f1s):.4f} (±{np.std(tm_f1s):.4f})")
    print(f"  Difference (TM - KG): {np.mean(tm_f1s) - np.mean(kg_f1s):.4f}")
    
    # Create visualization
    create_ablation_visualization(
        dataset_name,
        kg_f1s,
        tm_f1s,
        kg_metrics,
        tm_metrics,
        output_dir
    )
    
    print(f"✓ Completed analysis for {dataset_name}\n")
    
    return {
        'dataset': dataset_name,
        'kg_metrics': kg_metrics,
        'tm_metrics': tm_metrics,
        'kg_f1s': kg_f1s,
        'tm_f1s': tm_f1s,
        'p_value': p_value,
        'cohens_d': cohens_d
    }


def create_ablation_visualization(dataset_name: str,
                                 kg_f1s: List[float],
                                 tm_f1s: List[float],
                                 kg_metrics: Dict,
                                 tm_metrics: Dict,
                                 output_dir: str):
    """Create visualization plots"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Ablation Study: {dataset_name}', fontsize=16, fontweight='bold')
    
    # Plot 1: F1 Distribution
    ax1 = axes[0, 0]
    bins = np.linspace(0, 1, 30)
    ax1.hist(kg_f1s, bins=bins, alpha=0.6, label='Knowledge Graph', color='blue', edgecolor='black')
    ax1.hist(tm_f1s, bins=bins, alpha=0.6, label='Topic Modeling', color='orange', edgecolor='black')
    ax1.axvline(np.mean(kg_f1s), color='blue', linestyle='--', linewidth=2, label=f'KG Mean: {np.mean(kg_f1s):.3f}')
    ax1.axvline(np.mean(tm_f1s), color='orange', linestyle='--', linewidth=2, label=f'TM Mean: {np.mean(tm_f1s):.3f}')
    ax1.set_xlabel('F1 Score')
    ax1.set_ylabel('Frequency')
    ax1.set_title('F1 Score Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: F1 Comparison Boxplot
    ax2 = axes[0, 1]
    data = [kg_f1s, tm_f1s]
    bp = ax2.boxplot(data, labels=['Knowledge Graph', 'Topic Modeling'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][1].set_facecolor('lightyellow')
    ax2.set_ylabel('F1 Score')
    ax2.set_title('F1 Score Comparison')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Paired Differences
    ax3 = axes[1, 0]
    differences = np.array(tm_f1s) - np.array(kg_f1s)
    ax3.hist(differences, bins=30, color='green', alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--', linewidth=2, label='No difference')
    ax3.axvline(np.mean(differences), color='green', linestyle='--', linewidth=2, 
                label=f'Mean diff: {np.mean(differences):.3f}')
    ax3.set_xlabel('F1 Difference (TM - KG)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Paired Differences')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Metrics Comparison
    ax4 = axes[1, 1]
    metrics = ['Precision', 'Recall', 'F1']
    kg_values = [kg_metrics['precision'], kg_metrics['recall'], kg_metrics['f1']]
    tm_values = [tm_metrics['precision'], tm_metrics['recall'], tm_metrics['f1']]
    
    x = np.arange(len(metrics))
    width = 0.35
    ax4.bar(x - width/2, kg_values, width, label='Knowledge Graph', color='blue', alpha=0.7)
    ax4.bar(x + width/2, tm_values, width, label='Topic Modeling', color='orange', alpha=0.7)
    ax4.set_ylabel('Score')
    ax4.set_title('Metrics Comparison')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim([0, 1.0])
    
    plt.tight_layout()
    
    # Save plot
    output_path = f"{output_dir}/ablation_{dataset_name}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved to {output_path}")
    plt.close()


# ============================================================================
# SECTION 5: MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Configuration
    DATASETS = [
        {
            'name': 'ACOS',
            'predictions_file': '/content/drive/MyDrive/colab_files/predictions_acos.csv',
            'train_file': '/content/drive/MyDrive/colab_files/Unaugmented_train_English.csv',
            'test_file': '/content/drive/MyDrive/colab_files/test_acos.csv',
            'dataset_filter': 'acos',
            'language': 'english'
        },
        {
            'name': 'SemEval2014',
            'predictions_file': '/content/drive/MyDrive/colab_files/predictions_se14.csv',
            'train_file': '/content/drive/MyDrive/colab_files/Unaugmented_train_English.csv',
            'test_file': '/content/drive/MyDrive/colab_files/test_se14.csv',
            'dataset_filter': 'SemEval2014',
            'language': 'english'
        },
        {
            'name': 'SemEval2015',
            'predictions_file': '/content/drive/MyDrive/colab_files/predictions_se15.csv',
            'train_file': '/content/drive/MyDrive/colab_files/Unaugmented_train_English.csv',
            'test_file': '/content/drive/MyDrive/colab_files/test_se15.csv',
            'dataset_filter': 'SemEval2015',
            'language': 'english'
        },
        {
            'name': 'SemEval2016',
            'predictions_file': '/content/drive/MyDrive/colab_files/predictions_se16.csv',
            'train_file': '/content/drive/MyDrive/colab_files/Unaugmented_train_English.csv',
            'test_file': '/content/drive/MyDrive/colab_files/test_se16.csv',
            'dataset_filter': 'SemEval2016',
            'language': 'english'
        },
        {
            'name': 'Arabic_SemEval2016',
            'predictions_file': '/content/drive/MyDrive/colab_files/predictions_arabic.csv',
            'train_file': '/content/drive/MyDrive/colab_files/Arabic_train.csv',
            'test_file': '/content/drive/MyDrive/colab_files/Arabic_test.csv',
            'dataset_filter': 'SemEval2016',
            'language': 'arabic'
        }
    ]
    
    # Run ablation study for all datasets
    all_results = []
    
    for dataset_config in DATASETS:
        result = run_dataset_ablation(**dataset_config)
        all_results.append(result)
    
    print("\n" + "="*100)
    print("✓ Completed all 5 datasets")
    print("="*100 + "\n")
