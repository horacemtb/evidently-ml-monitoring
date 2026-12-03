# Мониторинг ML-модели с Evidently и Prometheus

Учебный проект моделирует работу классификатора на новых пакетах данных. Evidently сравнивает возраст и распределение исходов с эталоном. Python считает полноту по группам `Sex`. Prometheus собирает F1 класса `D` и включает алерт, если качество падает ниже порога.

[Презентация PowerPoint](docs/monitoring-demo.pptx) · [Скриншоты проверочного запуска](docs/screenshots/)

## Запуск

Запустить Docker Desktop в режиме Linux containers. Затем выполнить команду в PowerShell из корня проекта.

```powershell
docker compose up --build -d
```

Дождаться ответа со сценарием `normal`. Пока сервис запускается, повторять команду через несколько секунд.

```powershell
Invoke-RestMethod http://localhost:8000/status | ConvertTo-Json -Depth 6
```

### 1. Обычный пакет

Открыть [отчёт Evidently](http://localhost:8000/reports/normal.html) и [Alerts в Prometheus](http://localhost:9090/alerts). Ожидается `Data drift not detected` для `Age` и `Status`, F1 около **0,76** и состояние алерта `Inactive`.

### 2. Дрифт и срабатывание алерта

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/scenarios/drift | ConvertTo-Json -Depth 6
```

В [отчёте со сдвигом](http://localhost:8000/reports/drift.html) проверить `Data drift detected` для `Age` и `Status`, F1 около **0,54** при пороге около **0,65**. Распределения видны на вкладке **Data Distribution**. В [Alerts](http://localhost:9090/alerts) дождаться `Firing` (обычно 20–25 секунд).

### 3. Восстановление

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/scenarios/normal | ConvertTo-Json -Depth 6
```

Проверить, что F1 восстановился, а алерт вернулся в `Inactive`. Для графика открыть [Query в Prometheus](http://localhost:9090/query), выполнить запрос и выбрать **Graph** с диапазоном **5m**.

```promql
{__name__=~"model_f1_score|model_f1_threshold"}
```

### 4. Проверка fairness

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/scenarios/bias | ConvertTo-Json -Depth 6
```

На странице [fairness по Sex](http://localhost:8000/fairness) сравнить разрыв полноты до и после имитации смещения. Ожидается рост примерно с **3 до 54 п. п.** при пороге **20 п. п.**

### 5. Остановка

```powershell
docker compose down --volumes
```

История Prometheus удаляется. HTML-отчёты остаются в `outputs/`.

## Как устроена проверка

- **Данные и модель.** В [data/train.csv](data/train.csv) 7 905 синтетических строк из [Kaggle Playground Series S3E26](https://www.kaggle.com/competitions/playground-series-s3e26/data), лицензия CC BY 4.0. В бинарной задаче используются `C` (цензурированное наблюдение) и `D` (зарегистрированная смерть). После исключения `CL` остаётся 7 630 строк. Деление 60/20/20 стратифицировано по `Sex` и `Status`. Для оценки используются две отложенные выборки, в модель поступают признаки без `id`, `N_Days` и `Sex`.
- **Дрифт.** В рабочем пакете возраст увеличивается на 1 826 дней, случайно выбранные 80% строк `D` исключаются. Метки оставшихся строк сохранены. Evidently применяет тест Колмогорова — Смирнова к `Age` и χ² к `Status` с порогом p-значения 0,01.
- **Fairness.** В отдельном сценарии 75% предсказаний `D` в группе `M` меняются на `C`. Для каждой группы считаются размер, фактические и найденные `D`. По их доле рассчитывается полнота. Исходная группа `M` заметно меньше `F`, а проверка иллюстрирует реакцию на заданное смещение в учебном наборе.
- **Алерт.** Экспортируется F1 из Evidently для положительного класса `D`. Порог равен F1 на эталоне минус 0,10. Условие `model_f1_score < model_f1_threshold` должно выполняться не менее 15 секунд.

Основной сценарий находится в [`monitoring/service.py`](monitoring/service.py), подготовка данных и имитация сдвигов — в [`monitoring/model.py`](monitoring/model.py), расчёты и отчёты — в [`monitoring/checks.py`](monitoring/checks.py). Настройки Prometheus находятся в [`prometheus/`](prometheus/).

## Тесты

С установленным `uv` выполнить команду из корня проекта.

```powershell
uv run --locked python -m pytest -q
```

GitHub Actions запускает те же тесты при `push` и в pull request.
