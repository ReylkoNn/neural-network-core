# Черновик: учебный цикл RuBERT на CPU

Цель: проверить обучение, сохранение и повторную загрузку модели. Не получить хороший классификатор за три шага и не заменить основной pipeline.

Используем уже скачанный `cointegrated/rubert-tiny2` из `B:\housing-ml\models\rubert-tiny2`. Новые веса из интернета не нужны. Пакеты для обучения устанавливаются в новое отдельное окружение на B:. Существующий `.venv-gpu`, Gemma и эксперимент E5 не меняются.

## Что именно проверяем

1. Загружаем локальный BERT через `AutoModelForSequenceClassification`, без удалённого кода и сети. Ожидаемая версия исходных весов по предыдущей загрузке: `e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae`. Имя папки не доказывает версию; историю загрузки смотрим в `B:\housing-ml\download-manifest.json`.
2. Создаём выход на шесть категорий существующего прототипа. Если выходного слоя нет в исходном checkpoint, Transformers инициализирует его заново. Возможно также создание pooler. Отсутствующие веса остального энкодера считаются ошибкой, а не успешной загрузкой.
3. Передаём multi-hot метки: у текста может быть несколько категорий, у отрицательного примера все шесть значений равны нулю. Используем `BCEWithLogitsLoss`, не softmax на один класс.
4. Выполняем три шага AdamW на CPU в FP32. Обучаем энкодер и выходной слой, не только слой поверх замороженных векторов. Batch равен 2, бюджет 64 токена, learning rate `5e-5`, weight decay `0.01`, clip norm `1.0`, seed 42, четыре вычислительных потока.
5. Проверяем конечность loss и градиентов, наличие ненулевого градиента энкодера и изменение контрольных logits после обучения.
6. Сохраняем модель в safetensors, конфигурацию, соответствие категорий и токенизатор. Освобождаем обучаемую модель и оптимизатор. Загружаем сохранённый checkpoint в новый объект на CPU.
7. Сравниваем токенизацию, порядок категорий и logits в режиме `eval()`. Максимальное абсолютное расхождение logits должно быть не более `1e-6`.

В `data/rubert_rehearsal.jsonl` 18 вымышленных записей, шесть категорий, три многометочных и три отрицательных примера. Метки составлены для учебной проверки, не подтверждены независимым разметчиком: `reviewed: false`, `reviewer: null`. Команда не меняет эти поля и не вызывает правила или LLM для получения меток.

Это специальный режим `--mechanics-only`, принимающий только записи с `source: synthetic` и явно заданными `categories`. Он использует существующий парсер разметки. Обычная команда `core.category_data split` по-прежнему требует проверенные записи. Не подставляйте реальные обращения, даже просто изменив им `source`.

Весь набор относится к учебному пулу обучения. При параметрах по умолчанию за три шага с batch 2 используются шесть разных записей из 18; ID фактически использованных примеров записываются в отчёт. Валидационного и тестового набора здесь нет. Три контрольных текста берутся из того же пула, чтобы сравнить численные выходы модели, а не оценить обобщение. Нельзя выдавать это за train/validation/test эксперимент, F1 или точность на реальных данных.

## 1. Восстановить пути в PowerShell

Все действия ниже выполняйте в одном обычном окне PowerShell. Не нужны активация venv и права администратора. Команды записаны преимущественно строчными буквами, с учётом проблемы вставки в предыдущем запуске. После каждой команды дождитесь нового приглашения `PS ...>`; не дописывайте следующий блок к предыдущей строке.

```powershell
if (get-module -name psreadline) { set-psreadlineoption -historysavestyle savenothing }
$erroractionpreference = 'stop'
$root = 'b:\housing-ml'
$bootstrap = 'i:\загрузки\kvota-13-arena-f7266249-kvota-13\.venv-gpu\scripts\python.exe'
if (-not (test-path -literalpath $root -pathtype container)) { throw 'ml root is missing' }
if (-not (test-path -literalpath $bootstrap -pathtype leaf)) { throw 'existing python is missing' }
$paths = @{
    hf_home = "$root\cache\huggingface"
    hf_hub_cache = "$root\cache\huggingface\hub"
    hf_assets_cache = "$root\cache\huggingface\assets"
    hf_xet_cache = "$root\cache\huggingface\xet"
    hf_datasets_cache = "$root\cache\datasets"
    sentence_transformers_home = "$root\cache\sentence-transformers"
    torch_home = "$root\cache\torch"
    xdg_cache_home = "$root\cache"
    pip_cache_dir = "$root\cache\pip"
    pythonpycacheprefix = "$root\cache\pycache"
    pythonuserbase = "$root\python-user"
    temp = "$root\tmp"
    tmp = "$root\tmp"
    tmpdir = "$root\tmp"
}
foreach ($entry in $paths.getenumerator()) {
    new-item -itemtype directory -path $entry.value -force | out-null
    [environment]::setenvironmentvariable($entry.key, $entry.value, 'process')
}
new-item -itemtype directory -path "$root\runs" -force | out-null
$env:hf_token_path = "$env:hf_home\token"
$env:hf_hub_offline = '1'
$env:transformers_offline = '1'
$env:hf_hub_disable_telemetry = '1'
$env:hf_hub_disable_implicit_token = '1'
$env:hf_hub_disable_xet = '1'
$env:pythonnousersite = '1'
$env:pythonioencoding = 'utf-8'
[console]::outputencoding = [text.utf8encoding]::new($false)
remove-item env:transformers_cache -erroraction silentlycontinue
set-location -literalpath $root
get-psdrive -name b
```

Проверьте свободное место: нужны место для нового окружения, кэша pip, checkpoint и его временного сохранения. Желательно иметь несколько свободных ГБ; точный размер установки на Windows здесь не измерен. Исходные веса уже занимают отдельное место и не копируются в новое окружение.

Все управляемые кэши, временные файлы и результаты направлены на B:. Пути не должны вести через junction или ссылки на C:. Это не запрет системных записей Windows, pagefile, антивируса или установленного базового Python на C:.

## 2. Распаковать новые исходники

В ZIP предыдущего этапа нет новой команды. Скачайте исходники по ссылке на конкретный коммит из сообщения этого этапа, сохраните архив на B:. Переименовывать его не обязательно. Клонировать репозиторий дополнительно не нужно.

Выполните строку и в появившемся запросе вставьте полный путь к скачанному ZIP. Внешние кавычки, если они скопированы из Проводника, будут убраны.

```powershell
$zip = (read-host 'full path to the new source zip on b or i').trim('"')
```

Затем отдельно выполните блок:

```powershell
if (-not (test-path -literalpath $zip -pathtype leaf)) { throw 'source zip was not found' }
if ($zip -notmatch '^[bi]:\\') { throw 'use a source zip on b or i' }
$dest = "$root\src\rubert-" + [guid]::newguid().tostring('n')
expand-archive -literalpath $zip -destinationpath $dest
$folders = @(get-childitem -literalpath $dest -directory)
if ($folders.count -ne 1) { throw 'expected one repository folder in the zip' }
$repo = $folders[0].fullname
set-location -literalpath $repo
get-location
if (-not (test-path -literalpath '.\core\rubert_rehearsal.py')) { throw 'wrong source version' }
if (-not (test-path -literalpath '.\data\rubert_rehearsal.jsonl')) { throw 'rehearsal data is missing' }
```

Распаковка создаёт новую папку на B:, не накладывает исходники поверх старых и не затрагивает `.venv-gpu`. Если свежие исходники уже распакованы на B: или I:, вместо распаковки задайте `$repo` их полным путём и выполните `set-location -literalpath $repo`.

## 3. Сначала проверить обычный код

Из новой папки репозитория выполните одну строку:

```powershell
py -3.15 -m unittest discover -s tests -v
```

Ожидается `Ran 157 tests` и `OK`. Сообщения `Error` внутри тестов отказа допустимы; смотрите итог unittest. При `FAILED` или `ERROR` не продолжайте, пришлите конец вывода и traceback.

## 4. Создать отдельное окружение Python 3.11

Сначала проверить интерпретатор, который только создаст новое окружение:

```powershell
& $bootstrap --version
```

Ожидается уже известный Python 3.11.9. Он не получает новых пакетов. Создаём независимое окружение без `--system-site-packages`:

```powershell
$envdir = "$root\venv-rubert-cpu"
if (test-path -literalpath $envdir) { throw 'environment directory already exists; stop and check it, do not overwrite' }
& $bootstrap -m venv "$envdir"
if ($lastexitcode -ne 0) { throw 'venv creation failed' }
$trainpython = "$envdir\scripts\python.exe"
& $trainpython -c "import sys; print(sys.executable); print(sys.prefix)"
if ($lastexitcode -ne 0) { throw 'new python check failed' }
```

Оба напечатанных пути должны относиться к `b:\housing-ml\venv-rubert-cpu`. Если они ведут в `.venv-gpu`, остановитесь. При повторном прохождении этапа существующее окружение не удаляйте: сначала проверьте путь и установленные версии, затем решим, какие шаги пропустить.

## 5. Установить пакеты только в новое окружение

Это единственный новый сетевой этап: скачиваем программные зависимости, не модели. Сначала ставим CPU-сборку torch из [официального индекса PyTorch](https://download.pytorch.org/whl/cpu). Синтаксис соответствует [инструкции для PyTorch 2.6.0](https://pytorch.org/get-started/previous-versions/#v260).

Выполните команду отдельно и дождитесь завершения:

```powershell
& $trainpython -m pip install --disable-pip-version-check --no-input torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if ($lastexitcode -ne 0) { throw 'cpu torch installation failed' }
```

Если установка завершилась ошибкой, остановитесь. Не отключайте проверку TLS и не подменяйте индекс случайным зеркалом. Если установка успешна, выполните отдельно:

```powershell
& $trainpython -m pip install --disable-pip-version-check --no-input -r requirements/rubert-rehearsal.txt
if ($lastexitcode -ne 0) { throw 'rehearsal dependencies installation failed' }
```

CPU-версия `2.6.0+cpu` удовлетворяет требованию `torch==2.6.0`, установленная CPU-сборка должна сохраниться. Основные версии закреплены в requirements, транзитивные зависимости не являются полным lock-файлом. После успешной установки проверьте:

```powershell
& $trainpython -c "import sys, tempfile, os, torch, transformers, huggingface_hub, tokenizers, safetensors, numpy; print(sys.executable); print('torch', torch.__version__); print('transformers', transformers.__version__); print('hub', huggingface_hub.__version__); print('tokenizers', tokenizers.__version__); print('safetensors', safetensors.__version__); print('numpy', numpy.__version__); print('temp', tempfile.gettempdir()); print('hf_home', os.getenv('hf_home'))"
```

Ожидаемые версии: torch `2.6.0+cpu`, Transformers `4.57.6`, huggingface-hub `0.36.0`, tokenizers `0.22.2`, safetensors `0.6.2`, numpy `2.2.6`. Python, TEMP и HF_HOME должны указывать на B:. При другом результате не запускайте обучение, пришлите вывод. Не нужно обновлять рабочий GPU-стек, устанавливать torchvision, torchaudio, Trainer или accelerate.

Для фиксации фактических зависимостей:

```powershell
$packagesfile = "$root\runs\rubert-packages-" + [guid]::newguid().tostring('n') + '.txt'
& $trainpython -m pip freeze | set-content -literalpath $packagesfile -encoding utf8
```

## 6. Проверить настоящий torch без больших весов

Из той же папки репозитория выполните отдельно:

```powershell
& $trainpython -m unittest discover -s tests_model_runtime -v
```

Ожидается `Ran 6 tests` и `OK`, без `skipped`: две проверки адаптера E5 и четыре проверки нового учебного цикла. Они создают случайные мини-BERT во временных папках на B:, не загружают E5 или RuBERT из интернета. Проверяются изменение весов энкодера, сохранение и повторная загрузка, неизменность исходных весов, отказ при длинном тексте, недостающих весах энкодера и расхождении logits после загрузки.

В тесте намеренно повреждённого checkpoint будет предупреждение о недостающем весе энкодера: тест проверяет, что команда его отвергает. Итог должен быть `OK`. Сообщение fast tokenizer про более быстрый padding информационное.

При ошибке сохраните полный traceback и остановитесь. Этот этап не требует LMFE; дополнительные тесты `tests_optional` в новое окружение не переносим.

## 7. Выполнить три шага с локальной RuBERT

Сначала отдельной строкой задайте новую папку результата:

```powershell
$run = "$root\runs\rubert-rehearsal-" + [guid]::newguid().tostring('n')
```

После появления нового приглашения PowerShell выполните целиком одной строкой:

```powershell
& $trainpython -m core.rubert_rehearsal --mechanics-only --input data/rubert_rehearsal.jsonl --model-path "$root\models\rubert-tiny2" --output-dir "$run" --steps 3 --batch-size 2 --max-tokens 64 --seed 42 --threads 4
```

Не добавляйте `query: ` к текстам: этот префикс нужен в нашем эксперименте E5, не в классификаторе RuBERT. GPU и квантование не используются. Время обучения и память на вашем ПК ещё не измерены. Три шага не означают три эпохи. Loss не обязан уменьшаться на каждом шаге, потому что меняются примеры и действует dropout.

При первом создании классификатора предупреждение о новых `classifier.weight` и `classifier.bias` ожидаемо. Возможна инициализация pooler. Код проверяет список отсутствующих весов; не игнорируйте ошибку `incomplete pretrained backbone`.

При успехе будут строки `step 1/3`, `step 2/3`, `step 3/3` с loss, а затем JSON с `optimizer_steps: 3` и проверками:

- `finite_losses: true`;
- `nonzero_backbone_gradient: true`;
- `probe_changed_after_training: true`;
- `reloaded_tokenizer_matches: true`;
- `reload_matches: true`;
- `max_abs_reload_logit_difference` не более `0.000001`.

Существующая папка результата не перезаписывается. Сначала файлы сохраняются рядом с ней во временный каталог. После успешной проверки он переименовывается в итоговую папку. При обычной обработанной ошибке финальный отчёт успеха не создаётся. При аварийном выключении временные файлы могут остаться; не принимайте их за успешный checkpoint.

Ограничения команды: до 32 синтетических записей, от 1 до 20 шагов, batch до 8, бюджет до 128 токенов, до 8 потоков. Превышение токенного бюджета, включая специальные токены, вызывает ошибку без обрезания текста. Значения по умолчанию выше менять перед первым запуском не нужно.

## 8. Посмотреть и прислать отчёт

Путь к файлу:

```powershell
join-path $run 'report.json'
```

В итоговой папке:

| Файл или каталог | Содержимое |
|---|---|
| `checkpoint\model.safetensors` | Сохранённые веса энкодера и классификационного слоя |
| `checkpoint\config.json` | Тип задачи и порядок категорий |
| `checkpoint\tokenizer*`, остальные файлы токенизатора | Локальная токенизация после переноса checkpoint |
| `report.json` | SHA256 входа, версии, использованные ID, loss, проверки, logits и время |

Пришлите **только `report.json`**, не веса и не всю папку checkpoint. В отчёте нет исходных текстов, но применять эту команду всё равно разрешено только к нашим синтетическим примерам.

В `probes` сохраняются logits до обучения, после обучения и после повторной загрузки. `uncalibrated_sigmoid_scores` не являются проверенными вероятностями. Классификационные пороги не выбраны. Не оценивайте качество по тому, сколько значений выше 0,5, или по снижению loss за три шага.

`load_and_tokenize` не включает импорт библиотек; `train` измеряет цикл оптимизатора; `save_reload_verify` включает сохранение и проверку повторной загрузки, но не финальную запись отчёта и переименование; `elapsed_before_report` включает предыдущие этапы и импорты. Это не замер памяти или полного времени жизни процесса.

Checkpoint позволяет заново загрузить полученные модельные веса, но не продолжить обучение в точности с места остановки: состояние оптимизатора и генераторов случайных чисел не сохраняется. Не используем термин «полное восстановление обучения» для этого этапа.

## Ревью простыми словами

Добавлен отдельный учебный инструмент: «сделай несколько шагов обучения и докажи, что сохранённая модель загружается с теми же выходами». Он не определяет состояния проблем, не выделяет цитаты и не связывает инциденты. Основной pipeline, E5 и проверка настоящей разметки не изменены.

Проверки в среде разработки:

| Проверка | Результат |
|---|---|
| Основные тесты без ML-зависимостей | 157, OK |
| Тесты адаптеров и обучения на случайных мини-BERT | 6, OK |
| Дополнительные тесты LMFE | 12, OK |
| Синтетический набор правил | 58 из 58 |
| Полный запуск новой CLI в отдельном процессе с мини-BERT | Три шага, совпадение logits после загрузки, отказ перезаписывать результат |
| Предсказания сохранённой мини-модели в свежем процессе | Три текста, шесть выходов; максимальное расхождение logits с отчётом 0,0 |
| Ruff для новых Python-файлов, pip check, diff и локальные ссылки | Без ошибок |

Настоящие веса RuBERT в среде разработки не запускались. Пользователь подтвердил установку отдельного CPU-окружения на Windows, прохождение шести ML-тестов и запуск с локальной RuBERT; отчёт разобран ниже. Память не измерялась. Возможности чужого ноутбука и скорость на нём не проверены.

На чужом ноутбуке не предполагаем наличие GPU, прав установки или подходящей скорости. Возможность установки и переноса окружения потребуется проверить отдельно. Виртуальное окружение нельзя просто копировать между машинами как воспроизводимую установку.

## Подтверждённый пользовательский запуск

Получен и проверен `report.json` с `experiment: rubert_training_mechanics_v1`. SHA256 входа `198692ddc81d957e416d84b638fa3d2aa431760119b5e6a8f9596bb92331ef57` совпал с `data/rubert_rehearsal.jsonl`.

- Windows, отдельное окружение на B:, torch `2.6.0+cpu`, Transformers `4.57.6`, CPU, FP32.
- В загруженном классификаторе 29 195 646 обучаемых параметров. Новыми оказались только `classifier.bias` и `classifier.weight`; несовпадений размеров и ошибок загрузки нет. Неиспользованные `cls.predictions.*` и `cls.seq_relationship.*` относятся к предобучающим головкам, не к отсутствующему энкодеру.
- Три шага, batch 2, четыре потока. Loss: `0.699940`, `0.686347`, `0.681290`. Это разные batch, не доказательство улучшения качества.
- Ненулевой градиент энкодера подтверждён. Контрольные logits изменились после обучения. После сохранения и загрузки максимальное расхождение logits равно `0.0`; токенизация совпала.

Фактически использованы R07, R16, R15, R08, R09, R17: шесть разных записей из пула 18. В них есть два положительных примера лифта, два электричества, один мусора; R15 содержит две категории. Ещё две записи имеют черновые отрицательные метки. Положительных примеров отопления, воды и протечки крыши в этих шагах не было. Все 18 записей остаются `reviewed: false`.

Контрольные R01–R03 не участвовали в этих шагах оптимизатора, но не являются независимым test-набором: отдельной процедуры выделения и оценки не было. Их назначение состояло в сравнении численных выходов.

| Измеренный этап | Время |
|---|---:|
| Загрузка и токенизация после импортов | 0,475 с |
| Три шага оптимизатора | 1,069 с |
| Сохранение, повторная загрузка и проверка | 0,774 с |
| От начала функции до записи отчёта | 9,742 с |

Последняя строка включает импорты и подготовительную работу, но не весь запуск процесса Python и не финальную запись/публикацию результата. Это один короткий запуск, не оценка памяти или времени обучения большого корпуса.

Механика учебного цикла подтверждена на пользовательском ПК. Классификатор с проверенным качеством не получен. Повторять этот запуск, устанавливать зависимости заново или наращивать шаги ради красивого loss не нужно.

Полного JSON организаторов пока нет. Следующий ограниченный шаг: [ручной разбор существующих синтетических примеров](CATEGORY_REVIEW_PILOT.md). Он не создаёт независимую оценку и не требует нового обучения. Дальнейшую подготовку проверенного корпуса выполняем существующим [инструментом разметки](CATEGORY_DATA.md), когда понятны данные и правила. Финальная архитектура остаётся открытым решением.
