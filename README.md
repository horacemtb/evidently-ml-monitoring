# Мониторинг ML-модели с Evidently и Prometheus

Учебный проект моделирует работу классификатора на новых пакетах данных. Evidently сравнивает возраст и распределение исходов с эталоном. Python считает полноту по группам `Sex`. Prometheus собирает F1 класса `D` и включает алерт, если качество падает ниже порога.

[Презентация PowerPoint](docs/monitoring-demo.pptx) · [Скриншоты проверочного запуска](docs/screenshots/)

## Запуск

Понадобится запущенный Docker Desktop в режиме Linux containers. Выполняйте команды в PowerShell из корня проекта.

```powershell
docker compose up --build -d
```

Первый запуск скачивает образы и зависимости. Python-сервис при старте обучает Random Forest и автоматически проверяет обычный пакет. Проверьте готовность следующей командой. Если сервис ещё стартует, повторите её через несколько секунд.

```powershell
Invoke-RestMethod http://localhost:8000/status | ConvertTo-Json -Depth 6
```

### 1. Обычный пакет

Откройте [отчёт Evidently](http://localhost:8000/reports/normal.html) и [Alerts в Prometheus](http://localhost:9090/alerts). Evidently показывает `Data drift not detected` для `Age` и `Status`, F1 около **0,76**, алерт `ModelF1BelowThreshold` в состоянии `Inactive`. Если метрика ещё не появилась, обновите страницу через несколько секунд. Prometheus собирает значения с [/metrics](http://localhost:8000/metrics) каждые 5 секунд.

### 2. Дрифт и срабатывание алерта

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/scenarios/drift | ConvertTo-Json -Depth 6
```

Откройте [отчёт со сдвигом](http://localhost:8000/reports/drift.html). Для `Age` и `Status` появится `Data drift detected`, F1 снизится примерно до **0,54** при пороге около **0,65**. На странице [Alerts](http://localhost:9090/alerts) дождитесь состояния `Firing`. Обычно оно появляется в течение 20–25 секунд после расчёта. Вкладка `Data Distribution` показывает распределения эталонного и рабочего пакетов.

### 3. Восстановление

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/scenarios/normal | ConvertTo-Json -Depth 6
```

F1 вернётся к исходному значению, а алерт в течение двух интервалов проверки перейдёт в `Inactive`. Чтобы увидеть весь переход, откройте [Query в Prometheus](http://localhost:9090/query), выполните запрос ниже и выберите вкладку **Graph** с диапазоном **5m**.

```promql
{__name__=~"model_f1_score|model_f1_threshold"}
```

### 4. Проверка fairness

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/scenarios/bias | ConvertTo-Json -Depth 6
```

Откройте [fairness по Sex](http://localhost:8000/fairness). Слева обычный пакет, справа тот же пакет с имитацией смещения. Разрыв полноты увеличится примерно с **3 до 54 п. п.** и достигнет учебного порога **20 п. п.** Для возврата к обычному пакету повторите команду из шага 3.

### 5. Остановка

```powershell
docker compose down --volumes
```

Команда удаляет контейнеры проекта и их историю Prometheus. Сгенерированные HTML-файлы Evidently остаются в `outputs/`. PowerPoint и скриншоты находятся в `docs/`.

## Как устроена проверка

- **Данные и модель.** В [data/train.csv](data/train.csv) 7 905 синтетических строк из [Kaggle Playground Series S3E26](https://www.kaggle.com/competitions/playground-series-s3e26/data), лицензия CC BY 4.0. В бинарной задаче используются `C` (цензурированное наблюдение) и `D` (зарегистрированная смерть). После исключения `CL` остаётся 7 630 строк. Деление 60/20/20 стратифицировано по `Sex` и `Status`. Для оценки используются две отложенные выборки, в модель поступают признаки без `id`, `N_Days` и `Sex`.
- **Дрифт.** В рабочем пакете возраст увеличивается на 1 826 дней, случайно выбранные 80% строк `D` исключаются. Метки оставшихся строк сохранены. Evidently применяет тест Колмогорова — Смирнова к `Age` и χ² к `Status` с порогом p-значения 0,01.
- **Fairness.** В отдельном сценарии 75% предсказаний `D` в группе `M` меняются на `C`. Для каждой группы считаются размер, фактические и найденные `D`. По их доле рассчитывается полнота. Исходная группа `M` заметно меньше `F`, а проверка иллюстрирует реакцию на заданное смещение в учебном наборе.
- **Алерт.** Экспортируется F1 из Evidently для положительного класса `D`. Порог равен F1 на эталоне минус 0,10. Условие `model_f1_score < model_f1_threshold` должно выполняться не менее 15 секунд.

Основной сценарий находится в [`monitoring/service.py`](monitoring/service.py), подготовка данных и имитация сдвигов — в [`monitoring/model.py`](monitoring/model.py), расчёты и отчёты — в [`monitoring/checks.py`](monitoring/checks.py). Настройки Prometheus находятся в [`prometheus/`](prometheus/).

## Тесты

С установленным `uv` выполните из корня проекта:

```powershell
uv run --locked python -m pytest -q
```

Тесты проверяют разделение данных, дрифт и падение F1, а также сигнал fairness. Docker для тестов не нужен. GitHub Actions выполняет ту же команду при `push` и в pull request.
