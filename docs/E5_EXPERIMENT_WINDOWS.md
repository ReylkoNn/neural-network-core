# Черновик: похожие обращения через E5 на CPU

Цель этого этапа: запустить уже скачанную `intfloat/multilingual-e5-small` без обучения и посмотреть, какие тексты она считает похожими. Основной режим правил и LLM-экстрактор не меняются. RuBERT пока не обучаем, Gemma не запускаем.

## Что делает эксперимент

- Берёт 12 вымышленных обращений из `data/e5_probe.json` в существующем входном формате ядра.
- Загружает только локальные safetensors через Transformers, без удалённого кода и сетевой загрузки. Использует CPU, FP32, `eval()`, отключённые градиенты и `inference_mode()`.
- Добавляет `query: ` перед каждым текстом. Это симметричный поиск: все обращения обрабатываются одинаково.
- Усредняет скрытые состояния по токенам с учётом attention mask, затем нормирует вектор до L2-нормы 1. Padding не входит в среднее, специальные токены входят.
- Для каждого обращения находит до трёх других по косинусному сходству. Саму запись исключает, совпадающие тексты с разными ID сохраняет. При равных оценках сортирует по ID.
- Сохраняет ID, исходные тексты, ID домов, оценки и время работы в JSON. Результат не содержит новых инцидентов и не меняет связи в основном ядре.

Это не классификация категорий или состояний. Отрицания, ремонт и повторная поломка здесь не извлекаются отдельными полями. Сходство не является вероятностью и не доказывает общее событие. Универсального порога объединения в коде нет.

Ограничения первой проверки: только явное `synthetic: true`, от 1 до 200 записей, полный попарный поиск. Метка synthetic сама по себе не обезличивает данные: не подставляйте реальные обращения. Текст длиннее 512 токенов, включая префикс и специальные токены, вызывает ошибку, а не незаметное обрезание. Это ограниченный эксперимент, не индекс для большого потока.

Способ pooling и префикс соответствуют [карточке E5](https://huggingface.co/intfloat/multilingual-e5-small). Имя папки не доказывает версию весов. По предыдущему этапу ожидается snapshot `614241f622f53c4eeff9890bdc4f31cfecc418b3`; история загрузки находится в `B:\housing-ml\download-manifest.json`. Этот запуск не вычисляет контрольную сумму весов и не подтверждает их происхождение заново. В отчёт записывается SHA256 входного JSON.

## 1. PowerShell и окружение

Если после восстановления окружения осталось то же окно, переменные уже должны быть заданы. Для воспроизводимости можно выполнить блок повторно. Он не устанавливает пакеты и не меняет системные настройки.

Все следующие команды выполняются в одном окне PowerShell. Не нужны права администратора, активация venv и Ollama.

```powershell
if (Get-Module -Name PSReadLine) { Set-PSReadLineOption -HistorySaveStyle SaveNothing }
$ErrorActionPreference = 'Stop'
$Root = 'B:\housing-ml'
$ModelPython = 'I:\загрузки\kvota-13-arena-f7266249-kvota-13\.venv-gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Root -PathType Container)) { throw 'ML root is missing.' }
if (-not (Test-Path -LiteralPath $ModelPython -PathType Leaf)) { throw 'Existing ML Python is missing.' }

$Paths = @{
    HF_HOME = "$Root\cache\huggingface"
    HF_HUB_CACHE = "$Root\cache\huggingface\hub"
    HF_ASSETS_CACHE = "$Root\cache\huggingface\assets"
    HF_XET_CACHE = "$Root\cache\huggingface\xet"
    HF_DATASETS_CACHE = "$Root\cache\datasets"
    SENTENCE_TRANSFORMERS_HOME = "$Root\cache\sentence-transformers"
    TORCH_HOME = "$Root\cache\torch"
    XDG_CACHE_HOME = "$Root\cache"
    PIP_CACHE_DIR = "$Root\cache\pip"
    PYTHONPYCACHEPREFIX = "$Root\cache\pycache"
    PYTHONUSERBASE = "$Root\python-user"
    TEMP = "$Root\tmp"
    TMP = "$Root\tmp"
    TMPDIR = "$Root\tmp"
}
foreach ($Entry in $Paths.GetEnumerator()) {
    New-Item -ItemType Directory -Path $Entry.Value -Force | Out-Null
    [System.Environment]::SetEnvironmentVariable($Entry.Key, $Entry.Value, 'Process')
}
New-Item -ItemType Directory -Path "$Root\runs" -Force | Out-Null
$env:HF_TOKEN_PATH = "$env:HF_HOME\token"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
$env:HF_HUB_DISABLE_XET = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue
Set-Location -LiteralPath $Root

& $ModelPython -c "import sys, os, tempfile, torch, transformers; print(sys.executable); print('torch', torch.__version__); print('transformers', transformers.__version__); print('TEMP', tempfile.gettempdir()); print('HF_HOME', os.environ['HF_HOME']); print('OFFLINE', os.environ['HF_HUB_OFFLINE'])"
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed. Do not install or upgrade packages.' }
```

Ожидаются ваш существующий Python, torch `2.6.0+cu124`, transformers `4.57.6`, TEMP и HF_HOME на B:, OFFLINE `1`. При другом пути или ошибке сначала остановитесь и пришлите вывод. Это не повод обновлять окружение.

Управляемые кэши, временные файлы и результаты направлены на B:. Пути не должны быть junction или ссылками на C:. Системные записи Windows, pagefile и работу антивируса эта настройка не запрещает.

## 2. Открыть свежие исходники, не трогая веса

Для новой команды нужны исходники этого этапа. Старый ZIP с подготовкой разметки её ещё не содержит. Скачайте ZIP по ссылке из сообщения с результатом этапа и сохраните как `B:\housing-ml\e5-source.zip`. Если файл с таким именем уже есть, используйте другое имя и измените `$Zip` ниже.

Клонирование дополнительно не требуется. Не распаковывайте новый архив поверх старой папки, не переносите и не удаляйте `.venv-gpu`. Веса из `models` повторно не скачиваем.

```powershell
$Zip = "$Root\e5-source.zip"
if (-not (Test-Path -LiteralPath $Zip -PathType Leaf)) { throw 'Save the source ZIP on B: first.' }
$ExtractTo = "$Root\src\e5-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
if (Test-Path -LiteralPath $ExtractTo) { throw 'Choose a new extraction directory.' }
Expand-Archive -LiteralPath $Zip -DestinationPath $ExtractTo
$Folders = @(Get-ChildItem -LiteralPath $ExtractTo -Directory)
if ($Folders.Count -ne 1) { throw 'Expected one repository directory in the ZIP.' }
$Repo = $Folders[0].FullName
Set-Location -LiteralPath $Repo
Get-Location
if (-not (Test-Path -LiteralPath '.\core\semantic_search.py')) { throw 'Wrong source version.' }
if (-not (Test-Path -LiteralPath '.\data\e5_probe.json')) { throw 'Probe data is missing.' }
```

Если актуальные исходники уже распакованы в отдельную папку на B: или I:, вместо распаковки задайте `$Repo` равным её полному пути и перейдите в неё. Рабочая папка должна содержать `core`, `tests` и `data`.

## 3. Проверить код до запуска E5

Сначала основные тесты без ML-зависимостей:

```powershell
py -3.15 -W error::ResourceWarning -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Core tests failed.' }
```

Ожидается `Ran 157 tests` и `OK`. Сообщения об ошибках внутри тестов отказа допустимы; важен итог unittest.

Затем отдельные проверки адаптера в уже имеющемся ML-окружении:

```powershell
& $ModelPython -m unittest discover -s tests_model_runtime -p test_e5_encoder.py -v
if ($LASTEXITCODE -ne 0) { throw 'Encoder runtime tests failed.' }
```

Ожидается `Ran 2 tests` и `OK` без пропусков. Они создают крошечный BERT со случайными весами во временной папке на B:, ничего не скачивают. Проверяют реальный вызов Transformers/torch, префикс, pooling, исключение padding, нормировку, режим без обучения, независимость от размера batch и отказ при превышении бюджета. Это проверка адаптера, не настоящих весов E5 и не качества русского поиска. Сообщение fast tokenizer о более быстром способе padding информационное.

Если зависимостей нет, тесты могут показать `skipped`. Это не подтверждение проверки адаптера. В вашем подтверждённом окружении torch и Transformers уже есть; при ошибке не запускайте pip, пришлите traceback.

## 4. Запустить настоящую E5

Из той же папки репозитория и в том же окне:

```powershell
$ModelPath = "$Root\models\multilingual-e5-small"
foreach ($Name in @('config.json', 'model.safetensors', 'tokenizer.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $ModelPath $Name) -PathType Leaf)) {
        throw "Local model file is missing: $Name"
    }
}
$ReportFile = "$Root\runs\e5-neighbors-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff').json"
$Watch = [System.Diagnostics.Stopwatch]::StartNew()
& $ModelPython -m core.semantic_search --input data/e5_probe.json --model-path "$ModelPath" --output "$ReportFile" --top-k 3 --batch-size 4 --max-tokens 512
$ExitCode = $LASTEXITCODE
$Watch.Stop()
if ($ExitCode -ne 0) { throw 'E5 failed. Stop here and send the complete error.' }
Write-Host ('WALL_SECONDS ' + $Watch.Elapsed.TotalSeconds)
Write-Host ('REPORT ' + $ReportFile)
```

Ожидаются `records: 12`, `embedding_dimension: 384` и новый JSON на B:. Нельзя заранее обещать время на вашей машине. GPU не используется, даже если torch собран с CUDA. Ничего не обучается и веса не перезаписываются.

Внутри JSON `model.load_seconds` измеряет загрузку токенизатора и модели после импорта библиотек; `timing_seconds.encode` включает токенизацию и получение векторов, `rank` измеряет попарное ранжирование. `WALL_SECONDS` включает запуск Python, импорты и сохранение отчёта. Память этот эксперимент не измеряет.

Существующий выходной файл команда откажется перезаписывать. При ошибке нет подмены E5 правилами и нет нового успешного отчёта. Не берите файл от предыдущего запуска за результат неудачной команды.

## 5. Посмотреть тексты и оценки

```powershell
@'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print("MODEL", json.dumps(report["model"], ensure_ascii=False))
print("STATS", report["stats"])
print("TIMING", report["timing_seconds"])
for query in report["queries"]:
    print("\nQUERY", query["id"], query["building_id"], query["text"])
    for neighbor in query["neighbors"]:
        print("  MATCH", neighbor["id"], neighbor["building_id"],
              f'{neighbor["score"]:.6f}', neighbor["text"])
'@ | & $ModelPython - "$ReportFile"
if ($LASTEXITCODE -ne 0) { throw 'Report display failed.' }
```

На что смотреть:

| Записи | Что проверяем вручную |
|---|---|
| P01, P02 | Перефразировки про отопление |
| P04, P05 | Перефразировки про протечку |
| P04, P06 | Один и тот же текст, но разные дома. Высокое сходство не разрешает объединение |
| P04, P07 | Проблема и сообщение о её устранении |
| P08 | Отрицание протечки и жалоба на лифт |
| P09 | Две проблемы в одном тексте |
| P10 | Протечка вернулась после ремонта |
| P01, P12 | Холодные батареи и отсутствие холодной воды |
| P11 | Отдельная тема мусора |

Это диагностические случаи, а не требования, что конкретная пара обязана попасть в top-3. Дом намеренно не входит в текстовый вектор и не фильтрует кандидатов. Мы хотим увидеть риск ложных связей, а не скрыть его фильтром. Для продуктовой связи позже потребуются проверенные ограничения по дому, времени и состоянию и отдельная оценка на размеченных данных.

Пришлите вывод шагов 3-5 либо сам JSON, поскольку он содержит только наши вымышленные тексты. По нему проверим реальные оценки и время. Не будем считать эту подборку независимым тестом качества и подбирать под неё окончательные пороги.

## Ревью этапа простыми словами

Добавлен отдельный инструмент «покажи похожие обращения». Он не принимает решения за инспектора. Код использует общий входной контракт и существующее атомарное сохранение JSON. Основной pipeline, код других участников и инструмент разметки не изменены.

Проверки исходного этапа E5, коммит `5d2bbbf` (исторические числа, не счётчик текущей версии):

| Проверка | Результат |
|---|---|
| Основные тесты без ML-стека | 142, OK |
| Дополнительные тесты LMFE | 12, OK |
| Синтетический набор правил | 58 из 58 |
| Адаптер с torch 2.6.0 / Transformers 4.57.6 на случайном мини-BERT | 2, OK |
| Полный вызов новой CLI с этим мини-BERT | 12 записей, размерность 8, отчёт и SHA256 проверены; не результат E5 |
| Ruff для новых Python-файлов, локальные ссылки и diff | Без ошибок |

Настоящие веса E5 в среде разработки не запускались. Пользовательский запуск на Windows подтверждён приложенным отчётом `e5-neighbors-04b2b558ee5041e48df837c5cfea8e6e.json`: CPU, FP32, 12 записей, размерность 384. SHA256 входного файла совпал с `data/e5_probe.json`.

Загрузка модели и токенизатора после импортов заняла 1,663 с, получение векторов 0,956 с, ранжирование 0,009 с. Это один запуск, без оценки памяти и большого потока.

Перефразировки отопления P01/P02 получили 0,9325. Одинаковые тексты разных домов P04/P06 получили почти 1,0. Устранение протечки и её возврат P07/P10 получили 0,9643. Отопление и протечка P01/P05 получили 0,9012. Эти результаты не дают безопасного порога объединения. Для одиночной темы мусора P11 top-3 всё равно заполнен другими темами: ближайший сосед не обязательно подходящий.

Техническая работоспособность подтверждена на пользовательском ПК. Продуктовая интеграция и независимая оценка качества не выполнены; эксперимент не является готовым компонентом объединения инцидентов.

Следующий этап после разбора E5: отдельно проверить [учебный цикл RuBERT](RUBERT_REHEARSAL_WINDOWS.md) с обучением, сохранением checkpoint и повторной загрузкой. Инструмент [подготовки разметки](CATEGORY_DATA.md) сохраняется, но не требует расширения на этом этапе.
