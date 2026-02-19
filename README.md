## Human Activity Recognition (ML)

Проект для классификации текстовых описаний активности пользователя на три класса: **WORK**, **LEISURE**, **REST**.  
Архитектура состоит из двух частей:

---

## Структура репозитория

Репозиторий содержит два проетка:
- Python-проект предназначен для обучения ML-модели и содержит датасет и обученную модель
- Java-проект демонстрирует интеграцию обученной ML-модели классификации деятельности человека в java код

```
.
├── pythonModel/
│   │
│   ├── model_training.ipynb
│   │
│   ├── multilingualE5base/
│   │   ├── model_O4.onnx
│   │   └── tokenizer.json
│   │
│   ├── activityClassifier/
│   │   └── activity_classifier.onnx
│   │
│   └── activitiesDataset/
│       ├── activities_dataset.csv
│       ├── test_dataset.csv
│       └── class_mapping.csv
│
├── javaIntegrationExample/
│   │
│   ├── multilingualE5base/
│   │   ├── model_O4.onnx
│   │   └── tokenizer.json
│   │
│   ├── activityClassifier/
│   │   └── activity_classifier.onnx
│   │
│   └── src/main/java/org/example/
│       ├── Main.java
│       │
│       ├── core/
│       │   └── OnnxSessionFactory.java
│       │
│       ├── embedding/
│       │   ├── TextEmbedder.java
│       │   ├── MeanPooling.java
│       │   └── VectorUtils.java
│       │
│       └── classifier/
│           ├── ActivityClassifier.java
│           └── ActivityClass.java
│
└── README.md
```

---

## Технологии

- **Языки**: Python, Java 22
- **ML / NLP**:
  - `Multilingual-E5-base` в формате ONNX для построения эмбеддингов фраз.
  - `LogisticRegression` (scikit‑learn) как классификатор поверх эмбеддингов (768‑мерный вектор).
  - Метрики: accuracy, macro‑F1, confusion matrix.
- **Инференс**:
  - `onnxruntime` (Python) и `com.microsoft.onnxruntime:onnxruntime` (Java).
  - `tokenizers` / DJL `ai.djl.huggingface:tokenizers` для токенизации текста.
- **Сборка/запуск Java**: Maven, `maven-shade-plugin` для сборки fat‑jar.

---

## Как работает модель

1. Текст описания активности превращается в запрос вида `query: <текст>` (формат Multilingual‑E5).
2. Токенизатор переводит текст в `input_ids` и `attention_mask`.
3. ONNX‑модель `Multilingual-E5-base` возвращает матрицу эмбеддингов токенов.
4. Применяется **mean pooling** по токенам с учётом маски внимания, далее – **L2-нормализация** вектора.
5. Полученный 768‑мерный вектор подаётся в логистическую регрессию (ONNX‑классификатор).
6. На выходе получаем ID класса (`0`, `1`, `2`), который маппится на **WORK / LEISURE / REST**.

В ноутбуке `model_training.ipynb` достигнута точность около **0.91** по accuracy и **0.91** по macro‑F1 на тестовом наборе.

---

## Запуск Java‑приложения

### Требования

- Java 22 (или совместимая версия JDK).
- Maven.

### Сборка

```bash
cd javaIntegrationExample
mvn clean package
```

Будет собран fat‑jar в `target/javaIntegrationExample-1.0-SNAPSHOT.jar`, куда упакованы все зависимости (ONNX Runtime, токенизатор и т.д.).

Убедитесь, что рядом с jar‑файлом в корне проекта `javaIntegrationExample` находятся папки:

- `multilingualE5base/` с файлами `tokenizer.json` и `model_O4.onnx`
- `activityClassifier/` с `activity_classifier.onnx`

Именно на эти относительные пути ссылается `Main.java`:

- `multilingualE5base/tokenizer.json`
- `multilingualE5base/model_O4.onnx`
- `activityClassifier/activity_classifier.onnx`

### Запуск

```bash
cd javaIntegrationExample
java -jar target/javaIntegrationExample-1.0-SNAPSHOT.jar
```

В консоли вы увидите:

```text
Activity classifier ready.
Type text and press Enter (Ctrl+C to exit)
------------------------------------------
> 
```

Далее можно вводить фразы на естественном языке, например:

- `делаю отчёт по работе`
- `лежу на кровати`
- `катаюсь на велосипеде`

Приложение выведет:

- ID предсказанного класса.
- Название класса (**WORK / LEISURE / REST**).

---

## Подключение к другим системам

Основная идея Java‑модуля – показать, как:

- использовать уже обученный Python‑ML‑пайплайн в виде ONNX‑моделей;
- запускать инференс в JVM‑среде (backend‑сервисы, десктопные/мобильные приложения, etc.).
