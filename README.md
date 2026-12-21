# Лабораторная работа №4. Обезличивание медицинских данных: распознавание сущностей

Учебная цепочка классификации токенов для поиска персональных сведений в русском медицинском тексте: синтетический корпус, согласование BIO-меток с подтокенами, сравнение SciBERT и RuBERT, метрики на уровне сущностей, разбор ошибок и безопасное маскирование.

- **Дисциплина:** «Введение в искусственный интеллект», ПетрГУ, 2026
- **Ветка:** `lab/04-ner`
- **Отчёт:** `reports/lab04-report.md`
- Паспорта: данных — `data/README.md`, модели — `docs/model_card.md`, угроз — `docs/threat_model.md`

Все тексты синтетические. Реальные медицинские записи и идентификаторы не использовались. Система учебная и не применяется к реальным данным.

## Оборудование и окружение

| Компонент | Значение |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 (12 ГБ) |
| CPU / ОЗУ | Intel Core i5-12600KF / 32 ГБ |
| ОС | Windows 11, Python 3.12.0 |
| Библиотеки | torch 2.6.0+cu124, transformers 5.27.1; полный список — `requirements.txt` |
| Модели | `DeepPavlov/rubert-base-cased`, `allenai/scibert_scivocab_uncased` (Hugging Face) |

## Структура

```
configs/                      конфигурации обучения: rubert.yaml, scibert_head.yaml, scibert_full.yaml
src/corpus.py                 генератор синтетического корпуса, BIO-разметка, проверки диапазонов
src/probes.py                 генератор проб (незнакомые форматы, клинические термины)
src/align.py                  align_labels, оконное предсказание, восстановление символьных позиций
src/rules.py                  регулярные выражения: почта, телефон, полис
src/metrics.py                метрики уровня сущностей, матрица путаницы, ошибки границ, бутстреп
src/train.py                  обучение и выбор лучшей эпохи
src/evaluate.py               итоговая оценка на тесте
src/analyze.py                сравнение с правилами, пробы, длинный текст, галерея ошибок
src/masking.py                безопасная замена сущностей маркерами справа налево
tests/test_minimal.py         минимальные тесты
data/                         корпус, пробы, паспорт данных, примеры маскирования
runs/<тег>/history.json       конфигурация, журнал эпох, лучшая эпоха каждого запуска
reports/                      метрики, сравнение, предсказания, отчёт
galleries/                    галерея ошибок (errors.md, errors.png, errors.json)
docs/                         паспорт модели и паспорт угроз
```

## Воспроизведение

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
# torch с CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu124
# после первого скачивания моделей можно работать офлайн: export HF_HUB_OFFLINE=1

python src/corpus.py                      # 570 записей, seed 42
python src/probes.py                      # 23 пробы

python src/train.py --config configs/rubert.yaml --tag rubert_s42 --seed 42
python src/train.py --config configs/rubert.yaml --tag rubert_s7 --seed 7
python src/train.py --config configs/rubert.yaml --tag rubert_s123 --seed 123
python src/train.py --config configs/scibert_head.yaml --tag scibert_head_s42 --seed 42
python src/train.py --config configs/scibert_head.yaml --tag scibert_head_s7 --seed 7
python src/train.py --config configs/scibert_head.yaml --tag scibert_head_s123 --seed 123
python src/train.py --config configs/scibert_full.yaml --tag scibert_full_s42 --seed 42

python src/evaluate.py --tags rubert_s42 rubert_s7 rubert_s123 scibert_head_s42 scibert_head_s7 scibert_head_s123 scibert_full_s42
python src/analyze.py                     # сравнение с правилами, пробы, длинный текст, галерея

.venv/Scripts/python -m pytest tests/ -v
```

Веса (по 440–710 МБ) не входят в репозиторий: они больше лимита GitHub и воспроизводятся командами выше. Тест `test_model_checkpoint_schema` пропускается, если веса не обучены.

## Использование маскирования

```python
from masking import mask
masked, mapping, dropped = mask(text, entities)
```

`mask` обрабатывает перекрытия (перекрывающая сущность отбрасывается и возвращается в `dropped`), проверяет границы и совпадение текста, выполняет замены справа налево, сохраняя позиции. `mapping` — соответствие «маркер → исходный текст»; его нельзя сохранять вместе с обезличенным текстом.
