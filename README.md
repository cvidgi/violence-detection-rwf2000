# Violence Detection on RWF-2000 - инженерный baseline-проект

Проект компьютерного зрения по задаче обнаружения агрессии и драк (Violence Detection / Anomaly Detection) в видеопотоке с камер наблюдения. Инженерная постановка задачи как системы зафиксирована в [`PROJECT_PASSPORT.md`](./PROJECT_PASSPORT.md).

Цель проекта на текущем этапе - построить воспроизводимый baseline, служащий эталонной точкой отсчёта для всех последующих улучшений. В качестве baseline-модели выбран предобученный ResNet-50, у которого дообучается классификационная голова под бинарную задачу `Fight / NonFight`.

---

## Данные: RWF-2000

- 2000 клипов (~5 c, ~30 fps), нарезанных из реальных записей камер наблюдения (источник - YouTube), размеченных как Fight / NonFight.
- Официальное разбиение: `train/` (1600 клипов) и `val/` (400 клипов), внутри каждого - подпапки `Fight/` и `NonFight/` (классы сбалансированы 50/50).
- Подробности о происхождении и свойствах данных - в `RWF2000-Video-Database-for-Violence-Detection-master/README.md`.

Фактическая раскладка данных (официальный split автора):

```
data/
└── RWF-2000/
    ├── train/          # 1594 клипа (794 Fight + 800 NonFight)
    │   ├── Fight/       # *.avi
    │   └── NonFight/    # *.avi
    └── test/            # 400 клипов (200 + 200)
        ├── Fight/
        └── NonFight/
```

Валидация формируется как 10% случайная (seed-фиксированная) выборка из `train/`; папка `test/` целиком используется как тестовый набор.

---

## Структура репозитория

```
cv_project/
├── README.md                 # этот файл: состояние проекта и протокол воспроизведения
├── PROJECT_PASSPORT.md        # формализация задачи как инженерной системы (Часть A)
├── data/                      # датасет RWF-2000 (локально, не версионируется)
├── splits/                    # зафиксированные списки train/val/test (манифесты)
├── configs/                   # конфигурации экспериментов (единый источник параметров)
├── src/                       # исходный код пайплайна (данные, модель, обучение, оценка)
├── runs/                      # артефакты запусков: чекпойнты, логи, result.json
└── reports/                   # отчёты и анализ (figures/ - графики)
```

---

## Текущее состояние проекта

| Этап | Описание | Статус |
|------|----------|--------|
| Часть A | Формализация задачи (`PROJECT_PASSPORT.md`) | [v] готово |
| Часть B | Инициализация структуры репозитория | [v] готово |
| Часть C | Реализация сквозного baseline-пайплайна | [v] реализовано |
| Часть D | Фиксация результата baseline (`result.json`, отчёт) | [v] готово |

Зафиксированный baseline (`runs/baseline_resnet50/`, 10 эпох, test = 400 клипов, рабочая точка argmax): accuracy 0.708, precision 0.775, recall 0.585, F1 0.667, ROC-AUC 0.820. Интерпретация - в [`reports/baseline_analysis.md`](./reports/baseline_analysis.md).

Постановка задачи, каркас проекта и сквозной baseline-пайплайн зафиксированы. Baseline-модель: предобученный (ImageNet) ResNet-50 как замороженный кодировщик кадров; из клипа равномерно берётся num_frames кадров, их признаки усредняются по времени (temporal mean pooling), обучается только линейная голова на бинарную задачу `Fight / NonFight`.

---

## Воспроизведение baseline

1. Окружение. Python 3.9+. Установка зависимостей:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

2. Данные. Получить RWF-2000 и разложить по схеме `data/RWF-2000/{train,test}/...` (см. выше).

3. Фиксация разбиения - манифест `splits/v1.json` из официального `train/` (90/10 на train/val) и `test/`:

```bash
python -m src.make_splits --config configs/baseline.yaml
```

4. Обучение (всё управляется одним конфигом; чекпойнт -> `runs/<exp_id>/model.pt`):

```bash
python -m src.train --config configs/baseline.yaml
```

5. Оценка на тесте (метрики -> `runs/<exp_id>/result.json`, предсказания по клипам -> `runs/<exp_id>/predictions_test.csv`):

```bash
python -m src.evaluate --config configs/baseline.yaml --split test
```

Метрики: accuracy, precision, recall, F1, ROC-AUC (позитивный класс - Fight). Решающее правило baseline - argmax логитов (порог по умолчанию); подбор operating point вынесен в последующие семинары.

Устройство задаётся в `configs/baseline.yaml` полем train.device (auto | cpu | mps | cuda).

Гарантия воспроизводимости: все параметры эксперимента (данные, разбиение, модель, обучение, метрики) вынесены в `configs/baseline.yaml`, случайность фиксируется единым seed (train.seed). Одинаковый конфиг -> сопоставимый результат.

---

## Связанные документы

- [`PROJECT_PASSPORT.md`](./PROJECT_PASSPORT.md) - постановка задачи (Часть A).
- `Seminar.md`, `Seminar_2.md`, `Seminar_3.md`, `Seminar_4.md` - задания курса.
