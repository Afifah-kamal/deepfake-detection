"""
DEEPFAKE DETECTION - BULLETPROOF++ TRAINING SCRIPT
==================================================
Safer preprocessing, prior-bias init, class weights, PR-AUC, robust labels,
Native Keras saving, and validation-optimized thresholding.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping,
                                        ReduceLROnPlateau, CSVLogger)
from tensorflow.keras.optimizers import Adam
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

print("="*60)
print("DEEPFAKE DETECTOR - BULLETPROOF++ VERSION")
print("="*60)
print(f"\nTensorFlow Version: {tf.__version__}")
print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
if tf.config.list_physical_devices('GPU'):
    print(f"GPU Device: {tf.config.list_physical_devices('GPU')[0].name}")
print("="*60)

# =========================================================
# CONFIGURATION
# =========================================================

class Config:
    # Paths
    BASE_PATH = 'dataset'
    CSV_PATH = os.path.join(BASE_PATH, 'dataset.csv')
    FAKE_FOLDER = os.path.join(BASE_PATH, 'fake')
    REAL_FOLDER = os.path.join(BASE_PATH, 'real')

    # Output folder
    OUTPUT_PATH = 'models'
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Image parameters
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 16

    # Training parameters
    EPOCHS = 40
    LEARNING_RATE = 3e-4
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.1

    # Model parameters
    DROPOUT_RATE = 0.5
    L2_REGULARIZATION = 1e-3

    # Save paths (native Keras format)
    MODEL_SAVE_PATH = os.path.join(OUTPUT_PATH, 'deepfake_detector.keras')
    HISTORY_PATH = os.path.join(OUTPUT_PATH, 'training_history.csv')
    PLOTS_PATH = OUTPUT_PATH

    # Diagnostics
    RUN_TINY_OVERFIT = False   # set True to sanity-check pipeline
    RUN_FLIP_TEST = True       # quick check if labels are inverted

config = Config()

# =========================================================
# VERIFY DATASET
# =========================================================

def verify_dataset():
    print("\n📁 Verifying Dataset...")
    print("-" * 60)
    issues = []
    if not os.path.exists(config.CSV_PATH):
        issues.append(f"❌ CSV not found: {config.CSV_PATH}")
    else:
        print(f"✅ CSV found: {config.CSV_PATH}")

    for folder, name in [(config.FAKE_FOLDER, 'Fake'), (config.REAL_FOLDER, 'Real')]:
        if not os.path.exists(folder):
            issues.append(f"❌ {name} folder not found: {folder}")
        else:
            count = len([f for f in os.listdir(folder)
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"✅ {name} folder: {count} images")

    if issues:
        print("\n⚠️ ISSUES FOUND:")
        for issue in issues:
            print(issue)
        return False

    print("\n✅ Dataset verified successfully!")
    return True

if not verify_dataset():
    print("\n❌ Please fix dataset structure and run again.")
    raise SystemExit(1)

# =========================================================
# LOAD DATA (Robust label creation)
# =========================================================

def get_label_from_path(full_path: str):
    """
    Robustly infer label from folder name using exact path parts,
    avoiding substring collisions like 'realistic' or 'not_fake'.
    """
    parts = [p.lower() for p in Path(full_path).parts]
    if 'fake' in parts:
        return 1
    if 'real' in parts:
        return 0
    # fallback: check immediate parent folder if present
    try:
        parent = Path(full_path).parent.name.lower()
        if parent == 'fake': return 1
        if parent == 'real': return 0
    except Exception:
        pass
    return None

def load_data():
    print("\n📊 Loading Dataset...")
    print("-" * 60)
    df = pd.read_csv(config.CSV_PATH)
    if 'path' not in df.columns:
        raise ValueError("CSV must contain a 'path' column pointing to image files relative to BASE_PATH.")

    # Build absolute paths
    df['full_path'] = df['path'].apply(lambda x: os.path.join(config.BASE_PATH, x))
    df['exists'] = df['full_path'].apply(os.path.exists)
    missing = (~df['exists']).sum()

    if missing > 0:
        print(f"\n⚠️ {missing} images not found by CSV path. Attempting recovery by filename...")
        df['filename'] = df['path'].apply(lambda x: os.path.basename(x))
        def recover(row):
            fn = row['filename']
            fp_fake = os.path.join(config.FAKE_FOLDER, fn)
            if os.path.exists(fp_fake):
                return fp_fake
            fp_real = os.path.join(config.REAL_FOLDER, fn)
            if os.path.exists(fp_real):
                return fp_real
            return row['full_path']
        df['full_path'] = df.apply(recover, axis=1)
        df['exists'] = df['full_path'].apply(os.path.exists)
        missing_after = (~df['exists']).sum()
        print(f"✅ Recovery done. Missing now: {missing_after}")

    # Keep only existing files
    df = df[df['exists']].copy()
    df.drop(columns=['exists'], inplace=True, errors='ignore')

    # Labels from folder structure (robust)
    df['label_binary'] = df['full_path'].apply(get_label_from_path)

    before = len(df)
    df = df[df['label_binary'].notna()].copy()
    after = len(df)
    if before != after:
        print(f"⚠️ Removed {before - after} rows with unclear labels")

    df['label_binary'] = df['label_binary'].astype(int)

    print(f"\n✅ Final dataset: {len(df)} images")
    print(f"   Real (0): {(df['label_binary']==0).sum()}")
    print(f"   Fake (1): {(df['label_binary']==1).sum()}")

    print("\n📋 Sample rows:")
    print(df[['full_path','label_binary']].head(5).to_string(index=False))
    return df

df = load_data()

# Class balance check
real_count = (df['label_binary'] == 0).sum()
fake_count = (df['label_binary'] == 1).sum()
imbalance_ratio = max(real_count, fake_count) / max(1, min(real_count, fake_count))
if imbalance_ratio > 3:
    print(f"\n⚠️ WARNING: Dataset imbalanced (ratio ~ {imbalance_ratio:.2f}:1). Will use class_weight.")

# =========================================================
# SPLIT DATA
# =========================================================

def split_data(df):
    print("\n🔀 Splitting Dataset...")
    print("-" * 60)
    train_val, test = train_test_split(
        df, test_size=config.TEST_SPLIT,
        stratify=df['label_binary'], random_state=42
    )
    train, val = train_test_split(
        train_val,
        test_size=config.VALIDATION_SPLIT / (1 - config.TEST_SPLIT),
        stratify=train_val['label_binary'], random_state=42
    )
    for name, part in [('Training',train),('Validation',val),('Test',test)]:
        print(f"{name}: {len(part)} | Real: {(part['label_binary']==0).sum()} | Fake: {(part['label_binary']==1).sum()}")
    return train, val, test

train_df, val_df, test_df = split_data(df)

# =========================================================
# DATA GENERATORS (EfficientNet preprocessing)
# =========================================================

print("\n🎨 Creating Data Generators...")
print("-" * 60)
try:
    # TF >=2.9 efficientnet preprocessing
    from tensorflow.keras.applications.efficientnet import preprocess_input, EfficientNetB4
except Exception:
    # fallback (older TF may have it in applications)
    from tensorflow.keras.applications import EfficientNetB4
    # simple identity preprocess if module missing
    def preprocess_input(x): return x  # noqa

# IMPORTANT: use preprocessing_function instead of rescale to avoid double-scaling
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    # keep early aug light to help the head learn
    horizontal_flip=True,
    zoom_range=0.10,
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    fill_mode='nearest'
)
val_test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

common_kwargs = dict(
    target_size=config.IMG_SIZE,
    batch_size=config.BATCH_SIZE,
    class_mode='raw',
    color_mode='rgb'
)

train_gen = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='full_path',
    y_col='label_binary',
    shuffle=True, seed=42,
    **common_kwargs
)
val_gen = val_test_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col='full_path',
    y_col='label_binary',
    shuffle=False,
    **common_kwargs
)
test_gen = val_test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='full_path',
    y_col='label_binary',
    shuffle=False,
    **common_kwargs
)
print("✅ Data generators created!")

# =========================================================
# BUILD MODEL (with prior-bias init)
# =========================================================

print("\n🏗️ Building Model...")
print("-" * 60)
tf.keras.backend.clear_session()

# Compute class prior on TRAIN to initialize last-layer bias
pos_prior = float((train_df['label_binary'] == 1).mean())
prior_bias = np.log((pos_prior + 1e-8) / (1 - pos_prior + 1e-8))
print(f"ℹ️ Class prior (train): p1={pos_prior:.4f} → bias={prior_bias:.3f}")

def build_base_model_safe():
    try:
        base = EfficientNetB4(
            include_top=False,
            weights='imagenet',
            input_shape=(*config.IMG_SIZE, 3),
            pooling='avg'
        )
        print("✅ EfficientNetB4 loaded with ImageNet weights.")
        return base
    except Exception as e:
        print(f"❌ EfficientNetB4 load failed: {e}\n→ Fallback to MobileNetV2.")
        from tensorflow.keras.applications import MobileNetV2
        return MobileNetV2(
            include_top=False,
            weights='imagenet',
            input_shape=(*config.IMG_SIZE, 3),
            pooling='avg'
        )

base_model = build_base_model_safe()
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.Dropout(config.DROPOUT_RATE),
    layers.Dense(256, activation='relu',
                 kernel_regularizer=keras.regularizers.l2(config.L2_REGULARIZATION)),
    layers.BatchNormalization(),
    layers.Dropout(config.DROPOUT_RATE),
    layers.Dense(128, activation='relu',
                 kernel_regularizer=keras.regularizers.l2(config.L2_REGULARIZATION)),
    layers.BatchNormalization(),
    layers.Dropout(config.DROPOUT_RATE/2.0),
    layers.Dense(1, activation='sigmoid',
                 bias_initializer=keras.initializers.Constant(prior_bias))
], name='DeepfakeDetector')

def compile_with_metrics(current_lr):
    model.compile(
        optimizer=Adam(learning_rate=current_lr),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc'),
            keras.metrics.AUC(name='prauc', curve='PR')
        ]
    )

compile_with_metrics(config.LEARNING_RATE)

print("\n✅ Model built successfully!")
print(f"Total parameters: {model.count_params():,}")
trainable_params = np.sum([np.prod(v.shape) for v in model.trainable_weights])
print(f"Trainable parameters: {trainable_params:,}")

# =========================================================
# CLASS WEIGHTS (optional)
# =========================================================

class_weight = None
if imbalance_ratio > 1.2:
    from collections import Counter
    counts = Counter(train_df['label_binary'])
    w0 = (counts[0] + counts[1]) / (2 * counts[0])
    w1 = (counts[0] + counts[1]) / (2 * counts[1])
    class_weight = {0: w0, 1: w1}
    print(f"\n⚖️ Using class_weight: {class_weight}")

# =========================================================
# CUSTOM CALLBACK (pretty epoch summary)
# =========================================================

class TrainingMonitor(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"\n📊 Epoch {epoch+1} Summary:")
        print(f"   Train Acc: {logs['accuracy']:.4f} | Val Acc: {logs['val_accuracy']:.4f}")
        print(f"   Train Loss: {logs['loss']:.4f} | Val Loss: {logs['val_loss']:.4f}")
        print(f"   Val AUC: {logs['val_auc']:.4f} | Val PR-AUC: {logs['val_prauc']:.4f}")
        gap = logs['accuracy'] - logs['val_accuracy']
        if gap > 0.15:
            print("   ⚠️ WARNING: Large train-val gap!")
        elif logs['val_auc'] > 0.85:
            print("   ✨ Excellent performance!")
        elif logs['val_auc'] > 0.75:
            print("   ✅ Good progress!")

# =========================================================
# CALLBACKS
# =========================================================

callbacks = [
    TrainingMonitor(),
    ModelCheckpoint(
        config.MODEL_SAVE_PATH,
        monitor='val_auc',
        mode='max',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_auc',      # early stop by AUC (more stable than loss here)
        patience=7,
        restore_best_weights=True,
        mode='max',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    CSVLogger(config.HISTORY_PATH)
]

# =========================================================
# (Optional) Tiny overfit sanity test
# =========================================================

if config.RUN_TINY_OVERFIT:
    print("\n🧪 Running tiny overfit sanity check...")
    tiny = train_df.groupby('label_binary', group_keys=False).apply(
        lambda x: x.sample(min(50, len(x)), random_state=42)
    )
    tiny_gen = val_test_datagen.flow_from_dataframe(
        tiny, x_col='full_path', y_col='label_binary',
        target_size=config.IMG_SIZE, batch_size=16, class_mode='raw', shuffle=True
    )
    for l in base_model.layers: l.trainable = False
    compile_with_metrics(1e-3)
    model.fit(tiny_gen, epochs=6, verbose=1)
    print("🧪 Tiny overfit test complete. Continuing with full training...")
    compile_with_metrics(config.LEARNING_RATE)

# =========================================================
# TRAINING - PHASE 1 (frozen backbone)
# =========================================================

print("\n" + "="*60)
print("🚀 TRAINING PHASE 1: Frozen Base Model")
print("="*60)

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=config.EPOCHS // 2,
    callbacks=callbacks,
    verbose=1,
    class_weight=class_weight
)

# =========================================================
# TRAINING - PHASE 2 (fine-tuning last ~30 layers)
# =========================================================

print("\n" + "="*60)
print("🚀 TRAINING PHASE 2: Fine-tuning")
print("="*60)

base_model.trainable = True
num_layers = len(base_model.layers)
freeze_until = max(0, num_layers - 30)
for layer in base_model.layers[:freeze_until]:
    layer.trainable = False

trainable_params_after = np.sum([np.prod(v.shape) for v in model.trainable_weights])
print(f"Trainable parameters after unfreezing: {trainable_params_after:,}")

compile_with_metrics(config.LEARNING_RATE / 10.0)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=config.EPOCHS // 2,
    callbacks=callbacks,
    verbose=1,
    class_weight=class_weight
)

print(f"\n✅ Training complete!")
print(f"Model saved: {config.MODEL_SAVE_PATH}")

# =========================================================
# VALIDATION THRESHOLD SELECTION (optimize F1 on val)
# =========================================================

print("\n" + "="*60)
print("📐 Choosing decision threshold on validation set")
print("="*60)

best_model = keras.models.load_model(config.MODEL_SAVE_PATH)

val_gen.reset()
val_probs = best_model.predict(val_gen, verbose=0).ravel()
y_val = val_df['label_binary'].to_numpy()

# Optional flip-test (detect inverted labels)
if config.RUN_FLIP_TEST:
    auc = roc_auc_score(y_val, val_probs)
    auc_flip = roc_auc_score(y_val, 1 - val_probs)
    print(f"VAL AUC = {auc:.4f} | VAL AUC if flipped = {auc_flip:.4f}")
    if auc_flip - auc > 0.05:
        print("⚠️ Flip-test suggests label inversion. Check label mapping and folder structure.")

# Pick threshold that maximizes F1 on validation
prec, rec, thr = precision_recall_curve(y_val, val_probs)
f1 = (2*prec*rec) / (prec + rec + 1e-8)
best_idx = int(np.nanargmax(f1))
best_thr = thr[max(0, min(best_idx, len(thr)-1))] if len(thr) > 0 else 0.5
print(f"Chosen threshold on VAL: {best_thr:.4f} (F1={np.nanmax(f1):.4f})")

# =========================================================
# EVALUATION (using chosen threshold)
# =========================================================

print("\n" + "="*60)
print("📊 EVALUATING MODEL")
print("="*60)

test_gen.reset()
test_probs = best_model.predict(test_gen, verbose=1).ravel()
y_true = test_df['label_binary'].to_numpy()
y_pred = (test_probs >= best_thr).astype(int)

# Reports
print("\n📈 Classification Report (Test):")
print(classification_report(y_true, y_pred, target_names=['Real', 'Fake'], digits=4))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Real', 'Fake'],
            yticklabels=['Real', 'Fake'])
plt.title('Confusion Matrix (Test)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig(os.path.join(config.PLOTS_PATH, 'confusion_matrix.png'),
            dpi=150, bbox_inches='tight')
plt.close()

# ROC Curve
fpr, tpr, _ = roc_curve(y_true, test_probs)
auc_score = roc_auc_score(y_true, test_probs)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=2)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Test)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(config.PLOTS_PATH, 'roc_curve.png'),
            dpi=150, bbox_inches='tight')
plt.close()

print(f"\n🎯 Test AUC: {auc_score:.4f}")
print(f"🎯 Test Accuracy: {(y_pred == y_true).mean():.4f}")
print(f"🔧 Threshold used: {best_thr:.4f}")

# Sample predictions
print("\n🔍 Sample Predictions (first 10):")
print("-" * 60)
for i in range(min(10, len(test_df))):
    true_label = "REAL" if y_true[i] == 0 else "FAKE"
    pred_label = "REAL" if y_pred[i] == 0 else "FAKE"
    confidence = float(test_probs[i])
    status = "✅" if y_true[i] == y_pred[i] else "❌"
    print(f"{status} True: {true_label:4s} | Pred: {pred_label:4s} | Score: {confidence:.3f}")

print("\n" + "="*60)
print("🎉 ALL DONE!")
print("="*60)
print(f"\nFiles saved in '{config.OUTPUT_PATH}' folder:")
print(f"  • deepfake_detector.keras (model)")
print(f"  • training_history.csv")
print(f"  • confusion_matrix.png")
print(f"  • roc_curve.png")
print("\n💡 Next step: Run 'streamlit run app.py' to test your model!")
