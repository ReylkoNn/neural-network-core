# Загрузка RuBERT-tiny2 и E5 на отдельный диск

Инструкция для Windows PowerShell 5.1 или PowerShell 7. Команды CMD отличаются, не смешивайте синтаксис двух оболочек.

На этом этапе только скачиваем веса и токенизаторы. Не запускаем обучение, не устанавливаем torch и не меняем существующее окружение Gemma. Работа с GPU не требуется.

## Куда будут записываться файлы

Используем `B:\housing-ml`. Диск B: уже использовался для локального кэша модели. Если нужен другой диск, измените только значение `$Root` в первом блоке. Не указывайте C: и не используйте ссылки или junction, ведущие на него.

Внутри будут находиться:

| Каталог | Назначение |
|---|---|
| `models\rubert-tiny2` | Выбранная версия RuBERT и токенизатор |
| `models\multilingual-e5-small` | Выбранная версия E5 и токенизатор |
| `venv-download` | Отдельное Python-окружение только для загрузки |
| `cache` | Управляемые кэши библиотек и Python |
| `tmp` | Временные файлы загрузки и установки |
| `runs` | Место для будущих результатов, на этом этапе обучение не запускается |

Будут скачаны `model.safetensors`, настройки и файлы токенизаторов. Не скачиваем дубли весов `pytorch_model.bin`, дополнительные адаптеры, ONNX и OpenVINO.

Загрузка идёт непосредственно в `models`. Служебные метаданные Hugging Face сохраняются внутри каталогов моделей в `.cache\huggingface`; это не вторая полная копия весов.

Ограничение: мы направляем на B: все управляемые каталоги этого запуска. Это не обещание полного отсутствия любых записей Windows на C:. Системный pagefile, журналирование, история PowerShell, антивирус и установленный базовый Python управляются отдельно. Не меняйте системные настройки ради этой загрузки. Если запрещены вообще любые записи на C:, данная инструкция не обеспечивает такой режим.

## 1. Открыть PowerShell и подготовить пути

Откройте обычное окно PowerShell. Права администратора не нужны. Выполните блок целиком:

```powershell
if (Get-Module -Name PSReadLine) { Set-PSReadLineOption -HistorySaveStyle SaveNothing }
$ErrorActionPreference = 'Stop'
$Root = 'B:\housing-ml'
$BootstrapPython = 'I:\загрузки\kvota-13-arena-f7266249-kvota-13\.venv-gpu\Scripts\python.exe'

$Root = [System.IO.Path]::GetFullPath($Root)
if ($Root -notmatch '^[A-Za-z]:\\' -or $Root.StartsWith('C:', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose an absolute path on a local drive other than C:.'
}
$Drive = [System.IO.Path]::GetPathRoot($Root)
if (-not (Test-Path -LiteralPath $Drive -PathType Container)) {
    throw "Drive is unavailable: $Drive"
}
if (-not (Test-Path -LiteralPath $BootstrapPython -PathType Leaf)) {
    throw "Python was not found: $BootstrapPython"
}

$Paths = @{
    HOUSING_ML_ROOT = $Root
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
foreach ($Folder in @('models', 'runs')) {
    New-Item -ItemType Directory -Path "$Root\$Folder" -Force | Out-Null
}

$env:HF_TOKEN_PATH = "$env:HF_HOME\token"
$env:HF_ENDPOINT = 'https://huggingface.co'
$env:HF_HUB_OFFLINE = '0'
$env:TRANSFORMERS_OFFLINE = '0'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
$env:HF_HUB_DISABLE_XET = '1'
$env:PYTHONNOUSERSITE = '1'
Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue

Set-Location -LiteralPath $Root
Get-Location
Get-PSDrive -Name ($Drive.Substring(0, 1))
$Paths.GetEnumerator() | Sort-Object Name | Format-Table Name, Value -AutoSize
```

В выводе рабочая папка и все пути из таблицы должны быть на выбранном диске. Проверьте свободное место. Оставьте несколько свободных гигабайт для файлов, окружения и служебных операций; это не оценка будущего полного стека обучения.

`$BootstrapPython` указывает на уже существующий Python 3.11.9. Он нужен только для создания нового окружения. Пакеты в `.venv-gpu` не устанавливаются и не обновляются. Если путь больше не существует, остановитесь и уточните путь к Python 3.11, не заменяйте его наугад.

Первая команда отключает запись истории PSReadLine для текущего сеанса, если этот модуль загружен. Сам профиль PowerShell не изменяется.

Переменные установлены только для текущего окна и его дочерних процессов. Системные переменные не изменяются. Для нового окна перед дальнейшей работой повторите настройку путей. Новые инструменты обучения могут иметь собственные каталоги; их проверим отдельно перед установкой.

## 2. Создать отдельное окружение загрузчика

В том же окне выполните:

```powershell
$Python = "$Root\venv-download\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    & $BootstrapPython -m venv "$Root\venv-download"
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the download environment.' }
}

& $Python -c "import sys, tempfile; print('Python:', sys.executable); print('Version:', sys.version); print('Temp:', tempfile.gettempdir())"
if ($LASTEXITCODE -ne 0) { throw 'Could not start the download Python.' }

& $Python -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-user 'huggingface_hub==0.36.0'
if ($LASTEXITCODE -ne 0) { throw 'Download dependency installation failed.' }
```

Ожидаемые пути Python и Temp находятся внутри `B:\housing-ml` или вашего выбранного корня. Если это не так, не переходите к загрузке.

Флаг `--no-cache-dir` отключает кэш pip для этой установки; временные файлы направлены в `tmp`. В окружение устанавливается только загрузчик Hugging Face с его зависимостями. torch, transformers, sentence-transformers и CUDA на этом этапе не устанавливаются.

Активация окружения через `Activate.ps1` не нужна. Менять ExecutionPolicy тоже не нужно.

## 3. Скачать две зафиксированные версии

Проверенные идентификаторы и ревизии:

| Модель | Ревизия |
|---|---|
| `cointegrated/rubert-tiny2` | `e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae` |
| `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |

Ревизии и списки файлов проверены через публичный API репозиториев моделей. Фиксация версии нужна, чтобы команда скачивала одинаковые исходные веса, даже если автор позже изменит основную ветку.

В том же окне выполните весь следующий блок, включая строки `@'` и `'@`:

```powershell
@'
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

root = Path(os.environ["HOUSING_ML_ROOT"])
common = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "modules.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "README.md",
]
models = [
    (
        "cointegrated/rubert-tiny2",
        "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
        "rubert-tiny2",
        common + ["vocab.txt"],
    ),
    (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "multilingual-e5-small",
        common + ["sentencepiece.bpe.model"],
    ),
]
manifest = []
for repo_id, revision, folder, files in models:
    target = root / "models" / folder
    print(f"Downloading {repo_id} to {target}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target),
        allow_patterns=files,
        max_workers=2,
        token=False,
    )
    missing = [name for name in files if not (target / name).is_file()]
    empty = [name for name in files if (target / name).is_file() and (target / name).stat().st_size == 0]
    if missing or empty:
        raise RuntimeError(f"Incomplete download: {repo_id}; missing={missing}; empty={empty}")
    for name in files:
        if name.endswith(".json"):
            json.loads((target / name).read_text(encoding="utf-8"))
    size = sum((target / name).stat().st_size for name in files)
    manifest.append({
        "repo_id": repo_id,
        "revision": revision,
        "directory": str(target),
        "files": files,
        "bytes": size,
    })
    print(f"FILES_OK: {repo_id}; selected files: {len(files)}; bytes: {size}", flush=True)

manifest_path = root / "download-manifest.json"
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"MANIFEST: {manifest_path}")
print("DOWNLOADS_COMPLETE. Model inference and training have not been tested.")
'@ | & $Python -
if ($LASTEXITCODE -ne 0) { throw 'Model download failed. Keep the error output; do not start training.' }
```

Модели публичные и на проверенных ревизиях не требуют согласования доступа. Токен или пароль вводить не нужно. Скрипт явно отключает передачу токена.

При прерывании сети повторите блок загрузки в том же окне. Уже загруженные файлы и служебные метаданные не удаляйте. Не используйте `force_download` без необходимости. Если открыли новое окно, сначала повторите настройку путей и блока окружения.

## 4. Проверить результат

```powershell
Get-Item "$Root\models\rubert-tiny2\model.safetensors"
Get-Item "$Root\models\multilingual-e5-small\model.safetensors"
Get-Content "$Root\download-manifest.json"
```

Должны существовать оба файла весов ненулевого размера. В завершении предыдущего блока нужны две строки `FILES_OK`, строка `MANIFEST` и `DOWNLOADS_COMPLETE`.

Проверка подтверждает наличие выбранных файлов и возможность разобрать JSON-настройки. Она не проверяет загрузку весов в torch, выполнение модели, качество классификации или пригодность для обучения. Это следующий отдельный этап.

Пришлите строки `FILES_OK`, `MANIFEST`, `DOWNLOADS_COMPLETE`. При ошибке пришлите текст ошибки и последние строки вывода. Не присылайте веса и не добавляйте каталоги моделей в Git.

## Что дальше

После подтверждения скачивания подготовим отдельное окружение для первого CPU-запуска моделей. Не устанавливаем весь ML-стек автоматически и не запускаем обучение на этом шаге. Окружение `venv-download` остаётся загрузчиком, а не окружением обучения.

Исходный проект может оставаться на I: или другом несистемном диске. В этой инструкции результаты и кэши создаются под `B:\housing-ml`, вне репозитория. При запуске будущего обучения рабочую папку, выходные каталоги и настройки кэшей нужно сохранить на несистемном диске.

Официальные источники:

- [RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2).
- [E5-small](https://huggingface.co/intfloat/multilingual-e5-small).
- [Загрузка файлов через huggingface_hub 0.36.0](https://huggingface.co/docs/huggingface_hub/v0.36.0/en/guides/download).

Пользователь подтвердил скачивание обеих ревизий на B: и создание manifest. Затем обе модели выполнили локальный forward pass на CPU в FP32 с конечными значениями. Это не подтверждает качество классификации и поиска. Повторять загрузку не нужно; следующий этап описан в [CATEGORY_DATA](CATEGORY_DATA.md). В среде разработки Windows не запускалась; пользовательский результат отделён от локальных программных проверок.
