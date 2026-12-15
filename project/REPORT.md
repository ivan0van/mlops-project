# Поиск статьи AG News по заголовку

У читателя есть заголовок новости. Сервис возвращает пять описаний статей. Один ID — номер записи в исходном CSV, начиная с единицы. В поиск попадает только описание. Заголовок хранится рядом для проверки, клиент может прислать и произвольную фразу на английском.

## Как повторить

Команды выполняются из `project/`. Для клиента и сборки нужны Python 3.13, `curl` и интернет для первой загрузки. Сервер работает в Linux-контейнере на CPU.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build.py 1000 artifacts/pilot
docker build -t promml-news:1 .
docker run -d --name news-pilot -p 127.0.0.1:18004:8000 \
  --mount "type=bind,source=$PWD/artifacts/pilot,target=/catalog,readonly" promml-news:1
curl -fsS --retry 30 --retry-all-errors --retry-delay 1 localhost:18004/v2/models/search/ready
python client.py --catalog artifacts/pilot "UN urged to punish Burundian Hutu rebels"
python check.py --catalog artifacts/pilot --size 1000 --output artifacts/pilot-check.json
docker stop news-pilot
docker rm news-pilot

python build.py 100000 artifacts/full
docker run -d --name news-full -p 127.0.0.1:18004:8000 \
  --mount "type=bind,source=$PWD/artifacts/full,target=/catalog,readonly" promml-news:1
curl -fsS --retry 30 --retry-all-errors --retry-delay 1 localhost:18004/v2/models/search/ready
python check.py
docker restart news-full
curl -fsS --retry 30 --retry-all-errors --retry-delay 1 localhost:18004/v2/models/search/ready
python check.py --output artifacts/after-restart.json
python client.py "UN urged to punish Burundian Hutu rebels"
docker stop news-full
docker rm news-full
```

Сервер проверен в Docker на Linux arm64 с 4 виртуальными ядрами и 8 ГиБ памяти. Образ сервера основан на `python:3.12.12-slim`. Из официального пакета NVIDIA `nvidia-pytriton==0.7.0` взяты бинарник Triton 2.51.0 и Python backend со stub для Python 3.12. Запускается непосредственно `tritonserver`. Бэкенд использует FAISS 1.13.2 и NumPy 1.26.4. Во время проверки контейнер с полным каталогом занимал 136,6 МиБ по `docker stats`.

Сборка создаёт новый каталог. Для повторной независимой сборки укажите другой путь. Если индекс уже существует, начните с запуска контейнера с этим каталогом. Код клиента и проверки можно выполнить в отдельном окружении с тем же `requirements.txt`. Сборка индекса проверяет SHA-256 исходных данных, весов и токенизатора.

## Откуда берутся векторы

Используется обучающая часть AG News с отдельными полями заголовка и описания. Данные зафиксированы на ревизии `555590db4219b1243abb1918effd6a7425a2d75f`. Скрипт читает CSV в исходном порядке, обрабатывает HTML-сущности, заменяет обратные косые черты пробелами и схлопывает пробелы. Из одинаковых после очистки и приведения регистра описаний остаётся первое. Из-за пропущенных дублей последовательность ID может иметь пропуски. [AG News training data](https://github.com/mhjabreel/CharCnn_Keras/blob/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv/train.csv)

Модель `sentence-transformers/static-retrieval-mrl-en-v1`, ревизия `f60985c706f192d45d218078e49e5a8b6f15283a`, хранит обученный вектор для каждого токена. Общий для клиента и сборки класс `Encoder` разбивает текст родным токенизатором без специальных токенов, берёт среднее по векторам и делит его на длину. Модель обучена допускать усечение. Здесь оставлены первые 256 координат из 1024. Это позволяет вчетверо сократить память под векторы. У статической модели один и тот же токен получает одинаковый вектор в разных контекстах. [Model card](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1)

Для двух единичных векторов скалярное произведение равно косинусу угла. Поэтому `IndexFlatIP` может перебрать все векторы и выбрать пять самых больших произведений. `IndexIDMap2` связывает позицию в FAISS с номером строки CSV. Текст ответа клиент берёт из `articles.jsonl`. Triton при старте читает `news.faiss` один раз. В его каталоге одна модель на Python backend, запрос и ответ имеют формы `FP32[256]` и `INT64[5]`. Веса энкодера серверу не нужны.

## Время сборки и размер индекса

Python 3.13.12, macOS 26.2 arm64. Время от загрузки энкодера до записи файлов, исходный CSV и веса уже скачаны. Пилот занял 0,09 с, файл индекса весил 1 032 090 байт. При увеличении каталога в сто раз ожидался индекс около 103 МБ. Для полного каталога сборка заняла 3,10 с, пиковая память процесса по `getrusage` составила 362 МиБ. Получились 100 000 векторов размерности 256 и 100 000 уникальных ID. Файл индекса занял 103 200 090 байт, каталог JSONL — ещё 27 228 749 байт.

Для контрольного запуска в пустой каталог скопировали только исходники и конфигурацию. После установки зависимостей в новый venv сборка повторно скачала данные и веса. Контрольные суммы обоих файлов совпали. Второй контейнер с этим индексом вернул тот же результат для всех 24 сетевых запросов на поиск.

| Файл | SHA-256 |
| --- | --- |
| news.faiss | a9b12888211e07bfa90f6e24bf42cdbc85e04f84aee0c542470a284e7f51b712 |
| articles.jsonl | 273525ff6f051b8f7be0bebfb46a3a08e3f2bd4cc2f54a9aff9d86f9e0ee4451 |

## Проверка качества

В `queries.json` зафиксированы 12 заголовков, ожидаемые ID и причина выбора каждой статьи. Это заголовки исходных пар «заголовок — описание». Тест проверяет, что ни один запрос целиком не совпадает с описанием в индексе. Попадание засчитывается, когда среди пяти ID есть именно статья из исходной пары. Выборка небольшая и служит для демонстрации поведения поиска.

На пилоте запрос `UN urged to punish Burundian Hutu rebels` прошёл через Triton и вернул первым ID 636 — описание экстренного заседания Совбеза ООН по событиям в Бурунди. Ожидаемая для этого заголовка статья имеет ID 3463 и появляется только в полном каталоге. В пяти размеченных парах, доступных на пилоте, было два попадания.

На полном каталоге 12 из 12 заново закодированных описаний нашли собственную статью первой. Для всех ответов проверены существование ID в каталоге и контракт `INT64[5]`. Заголовки дали **Hit@5 = 6/12 = 0,50**. После перезапуска Triton с тем же файлом оба теста дали побайтно одинаковый JSON. В обоих запусках сервер вернул HTTP 400 для вектора длины 255, следующий запрос длины 256 успешно прошёл. Для каждого запроса сохранены ожидаемый ID, пятёрка ответов и тексты статей. [Full search results](results.json)

### Какую статью нашёл сервис

На полном каталоге отправляем тот же заголовок, что и на пилоте. Ожидаемый ID 3463 заранее указан в `queries.json`.

```bash
python client.py "UN urged to punish Burundian Hutu rebels"
```

| ID из ответа Triton | Описание из каталога |
| ---: | --- |
| 3463 | AFRICAN leaders appealed to the United Nations Security Council yesterday to impose sanctions on the Burundian rebel group that claimed responsibility for the massacre of at least 160 refugees at a UN camp in Burundi. |
| 2387 | BUJUMBURA, Burundi -- Burundi and Rwanda threatened yesterday to send soldiers into neighboring Congo to hunt down Hutu extremists responsible for slaughtering more than 160 Congolese Tutsi refugees at a UN camp in Burundi -- deployments that could reignite a regional conflict in this part of Africa. |
| 8237 | AFP - The Hutu rebel movement which has claimed responsibility for last week's massacre of about 160 Congolese Tutsis at a refugee camp in Burundi said it was ready to appear before an international tribunal. |
| 5730 | The Hutu rebel movement which claims responsibility for last week 's massacre of Congolese Tutsis at a refugee camp in Burundi says, unrepentantly, it is ready to appear before an international tribunal. |
| 1326 | Reuters - The Burundian army said on Tuesday it might cross into neighboring Congo to pursue rebels and militia it blames for massacring 160 Congolese Tutsi refugees at a camp in western Burundi. |

Первая статья (3463) описывает именно обращение африканских лидеров в Совбез ООН с просьбой ввести санкции. Остальные четыре относятся к тому же нападению, но сообщают о других событиях. В статьях 2387 и 1326 обсуждается возможное преследование повстанцев в Конго. В 8237 и 5730 повстанцы заявляют о готовности предстать перед трибуналом. Поэтому попадание засчитано по ID 3463. На пилоте этой статьи ещё не было.
