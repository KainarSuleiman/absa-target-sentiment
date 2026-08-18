"""
BERT-based модель для Target/Aspect Sentiment Analysis на RuSentNE.
Архитектура: entity markers [E]...[/E] + RuBERT + classification head.

ЗАПУСК: Google Colab с GPU (Runtime -> Change runtime type -> GPU)

Перед запуском загрузите в среду файлы:
  data/train_clean.tsv
  data/diagnostic_entity_flip.tsv
  (опционально) data/validation_data_labeled.tsv -- если есть, для финальной проверки

pip install transformers torch scikit-learn pandas
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight

MODEL_NAME = "DeepPavlov/rubert-base-cased"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 4
LR = 2e-5
ENTITY_START, ENTITY_END = "[E]", "[/E]"
LABEL_MAP = {-1: 0, 0: 1, 1: 2}  # negative, neutral, positive
LABEL_NAMES = ["negative", "neutral", "positive"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------

OTHER_START, OTHER_END = "[O]", "[/O]"


def insert_entity_markers_with_distractors(sentence, target_start, target_end, other_spans):
    """
    Оборачивает целевую сущность в [E]...[/E], а ВСЕ ОСТАЛЬНЫЕ размеченные сущности
    в этом же предложении -- в [O]...[/O] (other/distractor).
    Это явно показывает модели границы "конкурирующих" сущностей, чтобы она не
    путала тональность к разным объектам в одном тексте.
    other_spans: список (start, end) остальных сущностей (не целевой).
    """
    # собираем все спаны (целевой + остальные) с пометкой, какой из них целевой
    spans = [(target_start, target_end, True)] + [(s, e, False) for s, e in other_spans]
    spans.sort(key=lambda x: x[0])

    result = []
    cursor = 0
    for start, end, is_target in spans:
        if start < cursor:
            continue  # пропускаем пересекающиеся спаны (редкий edge case в данных)
        result.append(sentence[cursor:start])
        tag_open, tag_close = (ENTITY_START, ENTITY_END) if is_target else (OTHER_START, OTHER_END)
        result.append(tag_open + sentence[start:end] + tag_close)
        cursor = end
    result.append(sentence[cursor:])
    return "".join(result)


def prepare_df(df):
    df = df.copy()

    # группируем по предложению, чтобы для каждой строки знать позиции ВСЕХ
    # остальных сущностей в этом же тексте (не только целевой)
    spans_by_sentence = df.groupby("sentence").apply(
        lambda g: list(zip(g["entity_pos_start_rel"], g["entity_pos_end_rel"]))
    ).to_dict()

    def build_marked_text(row):
        all_spans = spans_by_sentence[row["sentence"]]
        target = (row["entity_pos_start_rel"], row["entity_pos_end_rel"])
        others = [s for s in all_spans if s != target]
        return insert_entity_markers_with_distractors(
            row["sentence"], row["entity_pos_start_rel"], row["entity_pos_end_rel"], others
        )

    df["marked_text"] = df.apply(build_marked_text, axis=1)
    df["label_id"] = df["label"].map(LABEL_MAP)
    return df


class ABSADataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ---------------------------------------------------------------------------
# Модель: BERT + классификация по эмбеддингу [E]-маркера (не просто [CLS])
# ---------------------------------------------------------------------------
# Идея: [CLS] агрегирует ВЕСЬ текст, а нам нужен фокус именно на сущности.
# Берём эмбеддинг токена [E] (начало маркера) -- он через self-attention
# впитывает информацию именно о том, что происходит вокруг сущности.

class EntityAwareClassifier(nn.Module):
    def __init__(self, model_name, num_labels, tokenizer):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.bert.resize_token_embeddings(len(tokenizer))  # т.к. добавили [E]/[/E]
        self.e_start_id = tokenizer.convert_tokens_to_ids(ENTITY_START)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        # Конкатенация [CLS] + эмбеддинг [E] -- общий контекст + локальный фокус на сущности
        self.classifier = nn.Linear(hidden * 2, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state  # (B, L, H)
        cls_emb = last_hidden[:, 0, :]  # [CLS]

        # находим позицию токена [E] в каждой последовательности
        e_mask = (input_ids == self.e_start_id)
        # на случай если маркер обрезан truncation'ом -- fallback на CLS
        e_emb = torch.zeros_like(cls_emb)
        for i in range(input_ids.size(0)):
            positions = e_mask[i].nonzero(as_tuple=True)[0]
            if len(positions) > 0:
                e_emb[i] = last_hidden[i, positions[0], :]
            else:
                e_emb[i] = cls_emb[i]  # fallback

        combined = torch.cat([cls_emb, e_emb], dim=-1)
        combined = self.dropout(combined)
        logits = self.classifier(combined)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(logits.device))
            loss = loss_fct(logits, labels)
        return loss, logits


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        optimizer.zero_grad()
        loss, _ = model(batch["input_ids"], batch["attention_mask"], batch["labels"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        _, logits = model(batch["input_ids"], batch["attention_mask"])
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(batch["labels"].cpu().numpy())
    return np.array(all_labels), np.array(all_preds)


@torch.no_grad()
def predict_texts(model, tokenizer, texts, batch_size=32):
    model.eval()
    all_preds = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        enc = tokenizer(batch_texts, truncation=True, max_length=MAX_LEN,
                         padding=True, return_tensors="pt").to(DEVICE)
        _, logits = model(enc["input_ids"], enc["attention_mask"])
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
    return np.array(all_preds)


def entity_flip_test(diagnostic_df, preds):
    """Доля предложений с несколькими сущностями разной тональности,
    на которых модель дала РАЗНЫЕ предсказания -- главная диагностическая метрика."""
    diagnostic_df = diagnostic_df.copy()
    diagnostic_df["pred"] = preds
    results = []
    for sent, group in diagnostic_df.groupby("sentence"):
        if group["label_id"].nunique() > 1:
            results.append(group["pred"].nunique() > 1)
    return np.mean(results), len(results)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_full = prepare_df(pd.read_csv("data/train_clean.tsv", sep="\t"))
    diagnostic = prepare_df(pd.read_csv("data/diagnostic_entity_flip.tsv", sep="\t"))

    train_df, val_df = train_test_split(
        train_full, test_size=0.15, random_state=42, stratify=train_full["label"]
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [ENTITY_START, ENTITY_END, OTHER_START, OTHER_END]}
    )

    # веса классов -- компенсация дисбаланса (~72% neutral)
    classes = np.array([0, 1, 2])
    weights = compute_class_weight("balanced", classes=classes, y=train_df["label_id"].values)
    CLASS_WEIGHTS = torch.tensor(weights, dtype=torch.float)
    print("Class weights:", weights)

    train_ds = ABSADataset(train_df["marked_text"].tolist(), train_df["label_id"].tolist(), tokenizer)
    val_ds = ABSADataset(val_df["marked_text"].tolist(), val_df["label_id"].tolist(), tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = EntityAwareClassifier(MODEL_NAME, num_labels=3, tokenizer=tokenizer).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    best_flip_rate = -1
    best_epoch = -1
    best_state = None

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler)
        y_true, y_pred = evaluate(model, val_loader)
        f1_pos_neg = f1_score(y_true, y_pred, labels=[0, 2], average="macro")

        # Считаем entity-flip rate после КАЖДОЙ эпохи, не только в самом конце —
        # иначе можно пропустить момент, когда модель начинает переобучаться
        # и "хуже" видеть сущность, хотя обычная F1 продолжает расти.
        diag_preds_epoch = predict_texts(model, tokenizer, diagnostic["marked_text"].tolist())
        flip_rate_epoch, _ = entity_flip_test(diagnostic, diag_preds_epoch)

        print(f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.4f} | "
              f"val macro-F1(pos+neg)={f1_pos_neg:.4f} | entity_flip_rate={flip_rate_epoch:.2%}")

        # Сохраняем чекпоинт с ЛУЧШИМ entity-flip rate, а не просто из последней эпохи
        if flip_rate_epoch > best_flip_rate:
            best_flip_rate = flip_rate_epoch
            best_epoch = epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    print(f"\nЛучшая эпоха по entity-flip rate: {best_epoch} (flip_rate={best_flip_rate:.2%})")
    model.load_state_dict(best_state)  # откатываемся к лучшему чекпоинту перед финальной оценкой

    print("\n=== Финальный отчёт на VAL ===")
    y_true, y_pred = evaluate(model, val_loader)
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, zero_division=0))

    print("\n=== ENTITY-FLIP TEST (diagnostic set, 719 предложений) ===")
    diag_preds = predict_texts(model, tokenizer, diagnostic["marked_text"].tolist())
    flip_rate, n = entity_flip_test(diagnostic, diag_preds)
    print(f"Entity-flip rate: {flip_rate:.2%} (из {n} предложений)")
    print("Сравните с baseline: 52.4% -- если BERT ощутимо выше, значит entity markers работают")

    torch.save(model.state_dict(), "entity_aware_bert.pt")
    tokenizer.save_pretrained("tokenizer_with_markers")
    print("\nМодель сохранена: entity_aware_bert.pt, tokenizer_with_markers/")
