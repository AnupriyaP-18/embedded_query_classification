from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from dataclasses import dataclass, asdict
import yaml, os, random, pickle, logging, json
import numpy as np
from itertools import combinations
from datetime import datetime

# ------------------------------
# CONFIGURATION
# ------------------------------
@dataclass
class TrainingConfig:
    data_path: str = "prompts.yaml"
    output_dir: str = "./fine_tuned_sbert"
    batch_size: int = 8
    epochs: int = 3
    test_size: float = 0.2
    augmentation_factor: int = 2      # Negative:Positive ratio
    max_pairs_per_class: int = 100    # Limit to avoid O(n^2) blowup
    min_eval_pairs: int = 50          # Reliable eval size
    random_seed: int = 42

config = TrainingConfig()

# ------------------------------
# LOGGING
# ------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

set_seed(config.random_seed)

# ------------------------------
# INPUT VALIDATION & LOADING
# ------------------------------
logger.info("Loading YAML data...")
with open(config.data_path, "r", encoding="utf-8") as f:
    prompt_data = yaml.safe_load(f)

examples = prompt_data.get("classification", {}).get("examples", {})
assert examples, "YAML missing classification examples"

prompts = []
categories = []
for cat, items in examples.items():
    assert isinstance(items, list), f"Category {cat} is not a list"
    prompts.extend(items)
    categories.extend([cat.replace("_", " ").title()] * len(items))

assert len(prompts) == len(categories), "Mismatched data lengths"
assert len(set(categories)) >= 2, "Need at least 2 classes"
assert all(len(p.strip()) > 0 for p in prompts), "Empty prompts detected"

logger.info(f"Total examples: {len(prompts)}")
logger.info(f"Label distribution: {dict(zip(*np.unique(categories, return_counts=True)))}")

# Encode labels
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(categories)

# ------------------------------
# CREATE CONTRASTIVE EXAMPLES
# ------------------------------
def create_contrastive_examples(prompts, labels, augmentation_factor=2, max_pairs_per_class=100):
    """Create positive and negative pairs for contrastive learning"""
    train_examples = []
    unique_labels = np.unique(labels)

    # Positive pairs
    for class_label in unique_labels:
        same_class_indices = np.where(labels == class_label)[0]
        if len(same_class_indices) >= 2:
            all_pairs = list(combinations(same_class_indices, 2))
            if len(all_pairs) > max_pairs_per_class:
                all_pairs = random.sample(all_pairs, max_pairs_per_class)
            for idx1, idx2 in all_pairs:
                train_examples.append(InputExample(texts=[prompts[idx1], prompts[idx2]], label=1.0))

    # Negative pairs
    num_positive = len(train_examples)
    negative_needed = num_positive * augmentation_factor
    negative_count = 0
    while negative_count < negative_needed:
        class1, class2 = np.random.choice(unique_labels, size=2, replace=False)
        i = np.random.choice(np.where(labels == class1)[0])
        j = np.random.choice(np.where(labels == class2)[0])
        train_examples.append(InputExample(texts=[prompts[i], prompts[j]], label=0.0))
        negative_count += 1

    return train_examples

def create_similarity_examples_for_eval(prompts, labels, num_pairs=50):
    """Create sentence pairs specifically for evaluation"""
    similarity_examples = []
    unique_labels = np.unique(labels)

    # Positive
    pos_needed = num_pairs // 2
    while len([ex for ex in similarity_examples if ex.label == 1.0]) < pos_needed:
        class_label = np.random.choice(unique_labels)
        same_class_indices = np.where(labels == class_label)[0]
        if len(same_class_indices) >= 2:
            i, j = np.random.choice(same_class_indices, size=2, replace=False)
            similarity_examples.append(InputExample(texts=[prompts[i], prompts[j]], label=1.0))

    # Negative
    neg_needed = num_pairs // 2
    while len([ex for ex in similarity_examples if ex.label == 0.0]) < neg_needed:
        class1, class2 = np.random.choice(unique_labels, size=2, replace=False)
        i = np.random.choice(np.where(labels == class1)[0])
        j = np.random.choice(np.where(labels == class2)[0])
        similarity_examples.append(InputExample(texts=[prompts[i], prompts[j]], label=0.0))

    return similarity_examples

# ------------------------------
# FIX: DATA LEAKAGE PREVENTION
# ------------------------------
logger.info("Splitting dataset to prevent leakage...")
prompt_train, prompt_val, label_train, label_val = train_test_split(
    prompts, labels,
    test_size=config.test_size,
    stratify=labels,
    random_state=config.random_seed
)

train_examples = create_contrastive_examples(
    prompt_train, label_train,
    augmentation_factor=config.augmentation_factor,
    max_pairs_per_class=config.max_pairs_per_class
)

val_examples = create_contrastive_examples(
    prompt_val, label_val,
    augmentation_factor=config.augmentation_factor,
    max_pairs_per_class=config.max_pairs_per_class
)

sim_val = create_similarity_examples_for_eval(
    prompt_val, label_val,
    num_pairs=config.min_eval_pairs
)

assert len(sim_val) >= 10, "Insufficient evaluation data - need at least 10 examples"

logger.info(f"Training pairs: {len(train_examples)} | Validation pairs: {len(val_examples)}")

# ------------------------------
# MODEL & TRAINING
# ------------------------------
logger.info("Loading base model...")
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=config.batch_size)
train_loss = losses.CosineSimilarityLoss(model=model)
evaluator = EmbeddingSimilarityEvaluator.from_input_examples(sim_val, name="validation")

warmup_steps = max(1, len(train_dataloader) // 4)
logger.info(f"Training for {config.epochs} epochs with batch size {config.batch_size}")

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    evaluator=evaluator,
    epochs=config.epochs,
    evaluation_steps=max(1, len(train_dataloader) // 2),
    warmup_steps=warmup_steps,
    output_path=config.output_dir,
    save_best_model=True,
    show_progress_bar=True,
    use_amp=False
)

# ------------------------------
# SAVE LABEL ENCODER & METADATA
# ------------------------------
os.makedirs(config.output_dir, exist_ok=True)
with open(os.path.join(config.output_dir, "label_encoder.pkl"), "wb") as f:
    pickle.dump(label_encoder, f)

metadata = {
    "model_version": "1.0",
    "training_date": datetime.now().isoformat(),
    "config": asdict(config),
    "classes": label_encoder.classes_.tolist()
}
with open(os.path.join(config.output_dir, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

logger.info(f"Model and metadata saved to {config.output_dir}")
