"""
Инференс обученной ABSA-модели: текст + сущность -> тональность.

Использует уже обученную модель (entity_aware_bert.pt) и токенизатор
(tokenizer_with_markers/), сохранённые скриптом train_bert.py.

Запуск:
    python inference.py

Как FastAPI-сервис (опционально, см. блок в самом низу файла):
    uvicorn inference:app --reload
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "DeepPavlov/rubert-base-cased"
MAX_LEN = 128
ENTITY_START, ENTITY_END = "[E]", "[/E]"
OTHER_START, OTHER_END = "[O]", "[/O]"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Пороги дискретизации непрерывного скора в классы.
# Скор = P(positive) - P(negative), диапазон [-1, 1].
# Пороги можно и нужно подбирать по валидационной выборке (например, через
# перебор на сетке значений и максимизацию macro-F1), а не брать "с потолка".
NEG_THRESHOLD = -0.2
POS_THRESHOLD = 0.2


class EntityAwareClassifier(nn.Module):
    """Архитектура должна ТОЧНО совпадать с той, на которой обучалась модель."""

    def __init__(self, model_name, num_labels, tokenizer):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.bert.resize_token_embeddings(len(tokenizer))
        self.e_start_id = tokenizer.convert_tokens_to_ids(ENTITY_START)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden * 2, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state
        cls_emb = last_hidden[:, 0, :]

        e_mask = (input_ids == self.e_start_id)
        e_emb = torch.zeros_like(cls_emb)
        for i in range(input_ids.size(0)):
            positions = e_mask[i].nonzero(as_tuple=True)[0]
            e_emb[i] = last_hidden[i, positions[0], :] if len(positions) > 0 else cls_emb[i]

        combined = torch.cat([cls_emb, e_emb], dim=-1)
        combined = self.dropout(combined)
        return self.classifier(combined)


def insert_entity_markers_with_distractors(sentence, target_start, target_end, other_spans):
    spans = [(target_start, target_end, True)] + [(s, e, False) for s, e in other_spans]
    spans.sort(key=lambda x: x[0])
    result, cursor = [], 0
    for start, end, is_target in spans:
        if start < cursor:
            continue
        result.append(sentence[cursor:start])
        tag_open, tag_close = (ENTITY_START, ENTITY_END) if is_target else (OTHER_START, OTHER_END)
        result.append(tag_open + sentence[start:end] + tag_close)
        cursor = end
    result.append(sentence[cursor:])
    return "".join(result)


def find_entity_span(sentence: str, entity: str) -> tuple[int, int]:
    """
    Находит позицию сущности в тексте по подстроке.
    ВАЖНО: если сущность встречается несколько раз, берёт первое вхождение --
    для продакшена лучше, чтобы вызывающий код передавал точный offset (например,
    из NER-модуля), а не полагался на текстовый поиск.
    """
    idx = sentence.find(entity)
    if idx == -1:
        raise ValueError(f"Сущность {entity!r} не найдена в тексте")
    return idx, idx + len(entity)


class ABSAPredictor:
    def __init__(self, model_path="entity_aware_bert.pt", tokenizer_path="tokenizer_with_markers"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.model = EntityAwareClassifier(MODEL_NAME, num_labels=3, tokenizer=self.tokenizer)
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()

    @torch.no_grad()
    def predict(self, text: str, entity: str, other_entities: list[str] = None) -> dict:
        """
        text: полный текст новости/предложения
        entity: целевая сущность (строка, как она встречается в тексте)
        other_entities: опционально -- другие сущности в этом же тексте,
                         которые НЕ являются целью (помогает модели их игнорировать)
        """
        target_start, target_end = find_entity_span(text, entity)

        other_spans = []
        if other_entities:
            for other in other_entities:
                try:
                    other_spans.append(find_entity_span(text, other))
                except ValueError:
                    continue

        marked_text = insert_entity_markers_with_distractors(
            text, target_start, target_end, other_spans
        )

        enc = self.tokenizer(
            marked_text, truncation=True, max_length=MAX_LEN,
            padding=True, return_tensors="pt"
        ).to(DEVICE)

        logits = self.model(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        p_neg, p_neutral, p_pos = probs[0], probs[1], probs[2]

        # Непрерывный скор в [-1, 1] -- требование задания про дискретизацию
        continuous_score = float(p_pos - p_neg)

        if continuous_score <= NEG_THRESHOLD:
            discrete_label = "negative"
        elif continuous_score >= POS_THRESHOLD:
            discrete_label = "positive"
        else:
            discrete_label = "neutral"

        return {
            "entity": entity,
            "continuous_score": round(continuous_score, 4),
            "discrete_label": discrete_label,
            "probabilities": {
                "negative": round(float(p_neg), 4),
                "neutral": round(float(p_neutral), 4),
                "positive": round(float(p_pos), 4),
            },
        }


if __name__ == "__main__":
    predictor = ABSAPredictor()

    # Пример: одно предложение, разные сущности -> ожидаем разные скоры
    text = "Иск против TechCorp усилил позиции конкурента RivalTech на рынке"
    print(predictor.predict(text, "TechCorp", other_entities=["RivalTech"]))
    print(predictor.predict(text, "RivalTech", other_entities=["TechCorp"]))


# --- Опционально: обёртка в FastAPI-сервис ---
#
# from fastapi import FastAPI
# from pydantic import BaseModel
#
# app = FastAPI()
# predictor = ABSAPredictor()
#
# class PredictRequest(BaseModel):
#     text: str
#     entity: str
#     other_entities: list[str] = []
#
# @app.post("/predict")
# def predict(req: PredictRequest):
#     return predictor.predict(req.text, req.entity, req.other_entities)
