# Target/Aspect-Based Sentiment Analysis (RuSentNE)

Тестовое задание: модель, предсказывающая тональность текста **относительно конкретной сущности**:

```
Sentiment(предложение | сущность) = score
```

Полный разбор методов, архитектуры и результатов — в [`final_report.md`](./final_report.md).

## Структура репозитория

```
.
├── final_report.md      # Обзор методов, архитектура, результаты, выводы
├── train_bert.py         # Обучение модели (RuBERT + entity markers)
├── inference.py           # Инференс: текст + сущность -> скор + класс
└── README.md
```

Веса обученной модели (`entity_aware_bert.pt`) и токенизатор (`tokenizer_with_markers/`) не включены в репозиторий — модель воспроизводима запуском `train_bert.py` на датасете [RuSentNE](https://github.com/dialogue-evaluation/RuSentNE-evaluation).

## Как запустить

### Обучение

```bash
pip install transformers torch scikit-learn pandas
python train_bert.py
```

Требует GPU (тестировалось в Google Colab, T4). Ожидает файлы `train_clean.tsv` и `diagnostic_entity_flip.tsv` — препроцессинг из исходного `train_data.csv`/`validation_data.csv` датасета RuSentNE описан в `final_report.md`, раздел 3.

### Инференс

```bash
python inference.py
```

Загружает обученную модель, прогоняет два примера на свежих новостях (не из датасета), выводит непрерывный скор `P(positive) - P(negative) ∈ [-1, 1]` и дискретный класс.

## Кратко о подходе

- **Архитектура**: RuBERT + entity markers (`[E]...[/E]` вокруг целевой сущности, `[O]...[/O]` вокруг остальных сущностей того же предложения)
- **Датасет**: RuSentNE — русскоязычные новости, сущности PERSON/ORGANIZATION/PROFESSION/COUNTRY/NATIONALITY, метки negative/neutral/positive
- **Диагностика**: отдельная метрика **entity-flip rate** — доля предложений с несколькими сущностями разной тональности, где модель дала разные предсказания. Обычный accuracy/F1 не ловит главную проблему ABSA — модель может классифицировать хорошо в среднем, но игнорировать сущность и предсказывать общий тон текста

## Результаты

| Подход | Macro F1 (pos+neg) | Entity-flip rate |
|---|---|---|
| TF-IDF + LogReg baseline | 0.36 | 52.4% |
| BERT-pair, entity markers | 0.64 | 36.6% |
| BERT-pair + distractor markers | 0.51-0.69 | 15.7-37.7% |

Подробный разбор, почему BERT не превзошёл baseline по entity-flip rate, и что это означает — в `final_report.md`, раздел 7.
