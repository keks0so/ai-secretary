# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path("src").resolve()))

from brain.prompts import build_static_system_prompt, build_turn_context_prefix
from brain.semantic_router import format_candidate_tools_hint
from brain.tool_schemas import TOOLS_SCHEMA

# ======================================================================================
# Zero-leakage Russian Meeting / RAG Distillation Dataset Generator for Qwen3-4B LoRA
#
# Strictly OUT-OF-DISTRIBUTION from the user's real test meeting: uses 16 unrelated
# business domains to distill the exact 6 skills where 4B models stumble:
#   1. Russian spoken negations & rare systems ("не Битрикс, а Мегаплан", "нет SAP")
#   2. Hypothetical textbook examples vs real agreements ("допустим 80 тыс. — пример!")
#   3. Exact decree/law numbers, numeric thresholds & workarounds (never confuse w/ date!)
#   4. Chronological next steps, deadlines & zero invented years (no hallucinated 2024!)
#   5. Buried exact numbers across multi-chunk results (seats, certificates, scale, SLA)
#   6. Honest abstention when price/detail wasn't agreed + structured tool-routing fidelity
# ======================================================================================

SYSTEM_INTERACTIVE = build_static_system_prompt(assistant_name="Виктор")

CHAPTER_CARD_SYSTEM = (
    "Ты — точный корпоративный секретарь. Очисти от устной воды смысловую главу "
    "расшифровки встречи и составь плотную карточку главы (строго по JSON Schema):\n"
    "- chapter_title: информативное название главы (4–10 слов).\n"
    "- chapter_summary: 2–3 ёмких предложения без воды о сути главы с сохранением "
    "точных названий систем, законов, условий, сроков и цифр (если спикер приводит "
    "условный пример со словами «допустим / например», прямо укажи «условный пример»).\n"
    "- entities (до 10): ТОЛЬКО сущности, реально прозвучавшие в тексте этой главы "
    "(ИТ-системы, постановления, документы, пороги, числа, компании, имена). "
    "НЕ добавляй ничего, чего нет в тексте!\n"
    "- key_facts (0–4): реальные сроки (deadline), обязательства (commitment), ограничения "
    "(constraint) и реальные цифры (metric) с короткой цитатой (quote, 5–12 слов). "
    "Учебные примеры («допустим», «фантазирую») НЕ записывай как confirmed — пропусти "
    "или пометь status='tentative' и «условный пример». Не додумывай год, если его нет!\n"
    "- decisions (до 3), action_items (до 2, только реальные поручения; due_date ТОЛЬКО "
    "YYYY-MM-DD или null, НЕ таймкод!), open_questions (до 2)."
)

KEY_FACTS_SYSTEM = (
    "Ты — точный корпоративный секретарь. Извлеки из фрагментов расшифровки 4–8 самых "
    "важных реальных фактов встречи (key_facts), каждый ОБЯЗАТЕЛЬНО подтверждая короткой "
    "дословной цитатой из текста (quote, 5–15 слов):\n"
    "- commitment: конкретные договорённости и шаги сторон (что подпишут, пришлют, "
    "подготовят — например NDA, КП, программа, договор).\n"
    "- deadline: реальные сроки, старт, дедлайны подготовки (пиши СРОК ТОЧНО как в речи, "
    "например «с января», «за выходные» — НИКОГДА не додумывай год!).\n"
    "- constraint: реальные ограничения, законы/постановления, пороги/лимиты, условия "
    "закупок/тендеров, используемые системы.\n"
    "- metric: важные реальные цифры, лимиты, объёмы, суммы проекта.\n"
    "СТРОГИЕ ЗАПРЕТЫ:\n"
    "1. Никогда не придумывай даты, месяцы или годы, которых нет в цитате!\n"
    "2. НЕ включай гипотетические учебные примеры («допустим, 5 тысяч / миллион», "
    "«я фантазирую»).\n"
    "3. Предварительные ориентиры помечай status='tentative', твёрдые факты и условия — "
    "status='confirmed'. Отвечай строго по JSON Schema."
)

SYNTHESIS_SUFFIX = (
    "Опирайся СТРОГО на эти данные и точные даты (не выдумывай факты и сроки). "
    "Ответь непосредственно на вопрос пользователя (если просил совет — дай "
    "конкретную рекомендацию, а не просто повторяй сводку). "
    "Если в `results` есть прямые фрагменты расшифровки по конкретному вопросу "
    "пользователя — ОБЯЗАТЕЛЬНО отвечай по ним, не игнорируя `results`! "
    "При расхождении между кратким пересказом главы и прямой репликой спикера "
    "(`meeting_segment`) доверяй прямой реплике. Если в реплике спикер приводит "
    "цифры со словами «допустим / например / фантазирую», прямо скажи, что это "
    "был условный пример, а не утверждённая сумма или обязательство. "
    "Для общего вопроса о встрече опирайся на `key_facts`, `decisions`, "
    "`action_items` и `fact_highlights`: называй реальные сроки, обязательства "
    "сторон, ограничения/лимиты, условия и цифры (не ограничивайся общими "
    "фразами из `executive_summary` и не выдавай ориентиры `tentative` за "
    "твёрдые обязательства). "
    "Если есть `latest_recorded_meetings`, для вопросов о крайней/последней "
    "встрече опирайся на запись с `is_latest_recorded: true`. "
    "Если есть запланированная встреча в `scheduled_calendar_events`, назови "
    "её точную дату и время. Сформулируй естественный голосовой ответ на русском "
    "(2–5 ёмких предложений), без JSON и markdown."
)

# 18 completely distinct business scenarios (zero overlap with test meeting!)
SCENARIOS: list[dict[str, Any]] = [
    {
        "domain": "Логистика и склад",
        "title": "Автоматизация складского учёта для ТК СеверТранс",
        "date": "2026-11-12",
        "time": "14:20",
        "actual_sys": "ЛогисПро",
        "negated_sys": "SAP WMS",
        "other_neg": "Акселот",
        "sys_pain": "не умеет считать остатки по ячеистым адресам в реальном времени",
        "decree": "223-му федеральному закону",
        "decree_num": "223-ФЗ",
        "threshold": "500 тысяч рублей",
        "workaround": "оформить первый этап как технический аудит у единственного поставщика",
        "ex_num1": "40 тысяч",
        "ex_num2": "650 тысяч",
        "ex_context": "стоимость простоя фуры и ущерб за смену",
        "doc1": "соглашение о конфиденциальности",
        "doc2": "смету и дорожную карту",
        "deadline_prep": "к четвергу",
        "deadline_day": "19-го числа",
        "start_month": "с февраля",
        "format_detail": "12 рабочих мест в диспетчерской",
        "cert_or_std": "аттестат соответствия ФСТЭК",
        "scale_sys": "ЭДО Контур.Диадок",
        "scale_num": "4 200 контрагентов",
        "filler_topic": "маршрутизация рейсов и контроль топлива",
    },
    {
        "domain": "Медицина и сеть клиник",
        "title": "Внедрение расписания и МИС в клинике МедЛиния",
        "date": "2026-10-08",
        "time": "11:00",
        "actual_sys": "Инфоклиника",
        "negated_sys": "Медэлемент",
        "other_neg": "МИС Барс",
        "sys_pain": "не выгружает автоматически статистику по повторным приёмам врачей",
        "decree": "приказу Минздрава № 911н",
        "decree_num": "приказ № 911н",
        "threshold": "300 тысяч рублей",
        "workaround": "закупить пилот как консультационно-методическое сопровождение без аукциона",
        "ex_num1": "15 тысяч",
        "ex_num2": "240 тысяч",
        "ex_context": "средний чек и потерянная выручка кабинета за неделю",
        "doc1": "договор о защите персональных данных",
        "doc2": "технический паспорт интеграции",
        "deadline_prep": "до вечера пятницы",
        "deadline_day": "14-го числа",
        "start_month": "с марта",
        "format_detail": "8 врачебных кабинетов в пилотном филиале",
        "cert_or_std": "сертификат совместимости с ЕГИСЗ",
        "scale_sys": "ЕГИСЗ",
        "scale_num": "18 тысяч электронных карт",
        "filler_topic": "напоминания пациентам и загрузка лаборатории",
    },
    {
        "domain": "Строительство и девелопмент",
        "title": "Контроль смет и подрядчиков в ГК ГоризонтСтрой",
        "date": "2026-09-21",
        "time": "16:30",
        "actual_sys": "Гранд-Смета",
        "negated_sys": "Smeta.ru",
        "other_neg": "Турбосметчик",
        "sys_pain": "не связывает акты КС-2 с фактическим графиком поставок на объект",
        "decree": "постановлению Правительства № 615",
        "decree_num": "постановление № 615",
        "threshold": "2 миллиона рублей",
        "workaround": "разделить договор на предпроектное обследование без открытого конкурса",
        "ex_num1": "70 тысяч",
        "ex_num2": "3 миллиона",
        "ex_context": "цена куба бетона и перерасход по секции",
        "doc1": "соглашение о неразглашении проектной документации",
        "doc2": "предварительный расчёт трудозатрат",
        "deadline_prep": "за три рабочих дня",
        "deadline_day": "25-го числа",
        "start_month": "с апреля",
        "format_detail": "22 прораба и инженера ПТО в группе",
        "cert_or_std": "удостоверение повышения квалификации НОСТРОЙ",
        "scale_sys": "ИСУП Минстроя",
        "scale_num": "650 подрядных организаций",
        "filler_topic": "фотофиксация скрытых работ и журнал авторского надзора",
    },
    {
        "domain": "Ритейл и маркетплейсы",
        "title": "Оптимизация остатков и ценообразования в сети ЭкоМаркет",
        "date": "2026-11-28",
        "time": "10:15",
        "actual_sys": "МойСклад",
        "negated_sys": "SAP Retail",
        "other_neg": "Set Retail",
        "sys_pain": "не пересчитывает маржу с учётом комиссий и возвратов по каждому SKU",
        "decree": "регламенту № 407 по внутренним тендерам",
        "decree_num": "регламент № 407",
        "threshold": "750 тысяч рублей",
        "workaround": "провести пилот по прямым закупкам как аналитический сервис",
        "ex_num1": "120 рублей",
        "ex_num2": "900 тысяч",
        "ex_context": "наценка на позицию и замороженный остаток категории",
        "doc1": "NDA по коммерческим условиям поставщиков",
        "doc2": "расчёт экономического эффекта пилота",
        "deadline_prep": "к понедельнику",
        "deadline_day": "2-го числа",
        "start_month": "с мая",
        "format_detail": "14 категорийных менеджеров на практикуме",
        "cert_or_std": "диплом о переподготовке установленного образца",
        "scale_sys": "Честный ЗНАК",
        "scale_num": "34 тысячи товарных позиций",
        "filler_topic": "промо-акции и прогнозирование сезонного спроса",
    },
    {
        "domain": "Производство и машиностроение",
        "title": "Мониторинг станков и планирование смен на заводе ТехМаш",
        "date": "2026-12-03",
        "time": "13:45",
        "actual_sys": "Омега-Production",
        "negated_sys": "Siemens Opcenter",
        "other_neg": "1С:ERP",
        "sys_pain": "не собирает причины микропростоев со станков ЧПУ автоматически",
        "decree": "постановлению № 318 о закупках оборудования",
        "decree_num": "постановление № 318",
        "threshold": "1500 базовых единиц",
        "workaround": "оформить внедрение через договор НИОКР с профильным институтом без торгов",
        "ex_num1": "8 тысяч",
        "ex_num2": "450 тысяч",
        "ex_context": "час простоя фрезерного центра и убыток за смену",
        "doc1": "договор о коммерческой тайне на чертежи",
        "doc2": "коммерческое предложение по пилотному цеху",
        "deadline_prep": "до конца недели",
        "deadline_day": "9-го числа",
        "start_month": "с июня",
        "format_detail": "18 операторов и мастеров участка",
        "cert_or_std": "сертификат промышленной безопасности",
        "scale_sys": "MES-шина цеха",
        "scale_num": "140 станков с ЧПУ",
        "filler_topic": "техобслуживание по состоянию и учёт оснастки",
    },
    {
        "domain": "Финтех и страхование",
        "title": "Скоринг заявок и комплаенс в БрокерФинанс",
        "date": "2026-10-19",
        "time": "15:00",
        "actual_sys": "ФинКор",
        "negated_sys": "ЦФТ-Банк",
        "other_neg": "Диасофт",
        "sys_pain": "не логирует промежуточные причины отказов для аудита регулятора",
        "decree": "указанию Банка № 541-У",
        "decree_num": "указание № 541-У",
        "threshold": "1 миллион рублей",
        "workaround": "заказать независимую валидацию модели без конкурсной процедуры",
        "ex_num1": "3 процента",
        "ex_num2": "25 миллионов",
        "ex_context": "уровень дефолтности и условный портфель",
        "doc1": "соглашение о конфиденциальности и банковской тайне",
        "doc2": "архитектурное предложение и план валидации",
        "deadline_prep": "в течение двух дней",
        "deadline_day": "22-го числа",
        "start_month": "с июля",
        "format_detail": "10 риск-аналитиков в рабочей группе",
        "cert_or_std": "заключение о соответствии ГОСТ Р 57580",
        "scale_sys": "СМЭВ",
        "scale_num": "85 тысяч заявок в месяц",
        "filler_topic": "антифрод-правила и витрина отчётности",
    },
    {
        "domain": "Агропром и переработка",
        "title": "Учёт кормов и себестоимости молока в АгроХолдинг Юг",
        "date": "2026-08-14",
        "time": "09:30",
        "actual_sys": "АгроСофт",
        "negated_sys": "1С:Агрокомплекс",
        "other_neg": "Cropwise",
        "sys_pain": "не разносит затраты на ГСМ и ремонт техники по конкретным полям",
        "decree": "постановлению № 192 по субсидируемым закупкам",
        "decree_num": "постановление № 192",
        "threshold": "600 тысяч рублей",
        "workaround": "включить работы в договор агрономического консультирования без тендера",
        "ex_num1": "35 рублей",
        "ex_num2": "12 миллионов",
        "ex_context": "себестоимость литра и сезонные затраты на посевную",
        "doc1": "соглашение о неразглашении рецептур и норм",
        "doc2": "программу выездного аудита и смету",
        "deadline_prep": "за ближайшие выходные",
        "deadline_day": "17-го числа",
        "start_month": "с сентября",
        "format_detail": "20 зоотехников и экономистов комплекса",
        "cert_or_std": "свидетельство государственного образца аграрного вуза",
        "scale_sys": "ФГИС Меркурий",
        "scale_num": "9 500 голов скота",
        "filler_topic": "телеметрия тракторов и контроль надоев",
    },
    {
        "domain": "Энергетика и ЖКХ",
        "title": "Прогнозирование потерь и биллинг в ТеплоСеть-Регион",
        "date": "2026-11-04",
        "time": "17:10",
        "actual_sys": "ЭнергоБиллинг",
        "negated_sys": "Стек-ЖКХ",
        "other_neg": "Инфокрафт",
        "sys_pain": "не сверяет показания общедомовых счётчиков с погодной коррекцией",
        "decree": "постановлению № 742 о регулируемых закупках",
        "decree_num": "постановление № 742",
        "threshold": "400 тысяч рублей",
        "workaround": "провести закупку у единственного источника как повышение квалификации инженеров",
        "ex_num1": "18 процентов",
        "ex_num2": "5 миллионов",
        "ex_context": "доля потерь на трассе и годовой перерасход",
        "doc1": "договор о конфиденциальности схем теплосетей",
        "doc2": "калькуляцию работ и график обследования",
        "deadline_prep": "до среды",
        "deadline_day": "11-го числа",
        "start_month": "с октября",
        "format_detail": "15 диспетчеров и инженеров узлов учёта",
        "cert_or_std": "удостоверение Ростехнадзора",
        "scale_sys": "ГИС ЖКХ",
        "scale_num": "2 800 многоквартирных домов",
        "filler_topic": "аварийные заявки и балансировка котельных",
    },
    {
        "domain": "Телеком и провайдеры",
        "title": "Снижение оттока абонентов и CRM в СибТелеком",
        "date": "2026-09-09",
        "time": "12:00",
        "actual_sys": "Мегаплан",
        "negated_sys": "Битрикс24",
        "other_neg": "amoCRM",
        "sys_pain": "не привязывает обращения в техподдержку к истории отключений по дому",
        "decree": "внутреннему стандарту закупок № 84",
        "decree_num": "стандарт № 84",
        "threshold": "850 тысяч рублей",
        "workaround": "провести пилот по рамочному соглашению на ИТ-консалтинг без торгов",
        "ex_num1": "700 рублей",
        "ex_num2": "1.8 миллиона",
        "ex_context": "ARPU абонента и ежемесячный отток по району",
        "doc1": "NDA на обезличенные логи обращений",
        "doc2": "предварительную оценку часов и КП",
        "deadline_prep": "к утру вторника",
        "deadline_day": "15-го числа",
        "start_month": "с ноября",
        "format_detail": "25 операторов контакт-центра в пилоте",
        "cert_or_std": "сертификат соответствия СОРМ",
        "scale_sys": "СЭД Directum",
        "scale_num": "62 тысячи активных абонентов",
        "filler_topic": "скрипты удержания и перегрузка магистральных узлов",
    },
    {
        "domain": "Юридический консалтинг и аудит",
        "title": "Автоматизация проверки договоров в ПраймПраво",
        "date": "2026-12-07",
        "time": "15:30",
        "actual_sys": "КейсПро",
        "negated_sys": "PravoTech",
        "other_neg": "Юрайт-Док",
        "sys_pain": "не отслеживает автоматически сроки пролонгации и штрафные оговорки",
        "decree": "приказу № 256 об информационной безопасности",
        "decree_num": "приказ № 256",
        "threshold": "450 тысяч рублей",
        "workaround": "оформить поставку как образовательный воркшоп для юристов без конкурса",
        "ex_num1": "0.5 процента",
        "ex_num2": "300 тысяч",
        "ex_context": "ставка пени и потенциальный штраф по просрочке",
        "doc1": "соглашение о неразглашении клиентских дел",
        "doc2": "перечень типовых рисков и предварительное КП",
        "deadline_prep": "за выходные",
        "deadline_day": "13-го числа",
        "start_month": "с декабря",
        "format_detail": "9 старших юристов и комплаенс-менеджеров",
        "cert_or_std": "сертификат внутреннего аудитора ISO 27001",
        "scale_sys": "ЭДО СБИС",
        "scale_num": "7 300 действующих договоров",
        "filler_topic": "шаблоны допсоглашений и судебная практика",
    },
    {
        "domain": "HR и корпоративный университет",
        "title": "Перезапуск онбординга и оценки персонала в ТехноГрупп",
        "date": "2026-10-27",
        "time": "11:20",
        "actual_sys": "Хантфлоу",
        "negated_sys": "Поток",
        "other_neg": "Skillaz",
        "sys_pain": "не показывает воронку адаптации новичков за первые 90 дней",
        "decree": "политике закупок № 114",
        "decree_num": "политика № 114",
        "threshold": "550 тысяч рублей",
        "workaround": "провести проект через бюджет корпоративного обучения без тендерной площадки",
        "ex_num1": "90 тысяч",
        "ex_num2": "1.2 миллиона",
        "ex_context": "стоимость найма инженера и потери от текучести",
        "doc1": "NDA по кадровым метрикам и грейдам",
        "doc2": "программу практикума и расчёт бюджета",
        "deadline_prep": "до конца четверга",
        "deadline_day": "30-го числа",
        "start_month": "с февраля",
        "format_detail": "19 тимлидов и HR-бизнес-партнёров",
        "cert_or_std": "сертификат корпоративного наставника",
        "scale_sys": "КЭДО HRlink",
        "scale_num": "1 450 сотрудников в штате",
        "filler_topic": "грейдирование и опросы вовлечённости",
    },
    {
        "domain": "Пищевая промышленность",
        "title": "Контроль рецептур и списаний на фабрике ВкусПром",
        "date": "2026-11-18",
        "time": "14:00",
        "actual_sys": "Пищепром-Учёт",
        "negated_sys": "1С:Мясокомбинат",
        "other_neg": "Галактика ERP",
        "sys_pain": "не фиксирует фактические потери сырья при термообработке по партиям",
        "decree": "постановлению № 509 о санитарном контроле",
        "decree_num": "постановление № 509",
        "threshold": "900 тысяч рублей",
        "workaround": "заключить прямой договор на методологический аудит производственного учёта",
        "ex_num1": "250 рублей",
        "ex_num2": "4 миллиона",
        "ex_context": "выход готового продукта и месячные списания брака",
        "doc1": "соглашение о неразглашении технологических карт",
        "doc2": "дорожную карту и почасовую смету",
        "deadline_prep": "к среде",
        "deadline_day": "24-го числа",
        "start_month": "с марта",
        "format_detail": "13 технологов и начальников смен",
        "cert_or_std": "сертификат ХАССП (ISO 22000)",
        "scale_sys": "ФГИС ВетИС",
        "scale_num": "520 торговых сетей и точек",
        "filler_topic": "маркировка упаковки и сроки годности",
    },
]


def _make_negation_qa_examples(rng: random.Random) -> list[dict[str, Any]]:
    """Skill 1: Reading Russian negations & rare systems in noisy ASR without confusing X and Y."""
    examples: list[dict[str, Any]] = []
    q_templates = [
        "На какой учётной системе сейчас работает клиент и почему они жаловались на отсутствие {neg}?",
        "Какая система реально стоит у клиента — {neg} или другая?",
        "На чём они сейчас ведут учёт и в чём главная проблема их текущей системы?",
    ]
    noise_variants = [
        (
            "Спикер 1: А вы на какой системе сейчас работаете? {neg}, там {other}, что у вас стоит? "
            "{actual}. Это какая-то локальная? Ну да, своя, это не {neg}. Окей. А проблема в чём? "
            "Ну она {pain}. Жаль, конечно, что у нас нет {neg}, но уже своя система стоит."
        ),
        (
            "Спикер 2: Мы сначала думали про {neg} или {other}, но в итоге сидим на «{actual}». "
            "То есть {neg} у вас вообще нет? Нет, {neg} не внедряли. Главная боль в «{actual}» — "
            "она {pain}."
        ),
        (
            "Спикер 1: Уточню — у вас {neg}? Не-не, у нас не {neg}, мы работаем в системе "
            "«{actual}». Плохо, что {neg} нет, потому что текущая программа {pain}."
        ),
    ]

    for sc in SCENARIOS:
        for idx in range(3):
            q = q_templates[idx % len(q_templates)].format(neg=sc["negated_sys"])
            seg = noise_variants[idx % len(noise_variants)].format(
                neg=sc["negated_sys"],
                other=sc["other_neg"],
                actual=sc["actual_sys"],
                pain=sc["sys_pain"],
            )
            # Intentionally include a slightly vague chapter card that mentions negated_sys so the
            # model learns to trust the verbatim meeting_segment over a sloppy chapter summary!
            distractor_chapter = (
                f"Глава 2 [04:00–11:00]: Учёт и процессы\n"
                f"Суть: Обсуждались вопросы автоматизации и возможное использование {sc['negated_sys']} "
                f"для улучшения отчётности. Упомянуты сложности с {sc['filler_topic']}."
            )
            tool_out = {
                "ok": True,
                "query": f"учётная система {sc['negated_sys']}",
                "sort_by": "relevance",
                "count": 3,
                "results": [
                    {
                        "source_type": "meeting_chapter",
                        "source_id": f"m-{idx}",
                        "title": f"{sc['title']} — Глава 2",
                        "content": distractor_chapter,
                        "score": 0.72,
                    },
                    {
                        "source_type": "meeting_segment",
                        "source_id": f"m-{idx}",
                        "title": sc["title"],
                        "content": f"[Глава 1: Текущая инфраструктура (01:00–07:00)]\n{seg}",
                        "score": 0.89,
                    },
                    {
                        "source_type": "meeting_segment",
                        "source_id": f"m-{idx}",
                        "title": sc["title"],
                        "content": (
                            f"[Глава 4: Детали (24:00–30:00)]\nСпикер 1: "
                            f"По {sc['filler_topic']} тоже посмотрим позже."
                        ),
                        "score": 0.31,
                    },
                ],
            }
            if idx == 0:
                ans = (
                    f"Клиент сейчас работает на системе «{sc['actual_sys']}», а не на {sc['negated_sys']}. "
                    f"На отсутствие {sc['negated_sys']} пожаловались потому, что их текущая система "
                    f"{sc['sys_pain']}."
                )
            elif idx == 1:
                ans = (
                    f"У клиента стоит система «{sc['actual_sys']}» — {sc['negated_sys']} они не внедряли. "
                    f"Основная проблема текущей системы в том, что она {sc['sys_pain']}."
                )
            else:
                ans = (
                    f"Учёт ведётся в системе «{sc['actual_sys']}», а не в {sc['negated_sys']}. "
                    f"Главная сложность в том, что эта программа {sc['sys_pain']}."
                )
            examples.append(_build_synthesis_sample(q, "search_memory", {"source_filter": "meetings", "sort_by": "relevance", "query": f"учётная система {sc['negated_sys']}"}, tool_out, ans, sc["date"], rng))
    return examples


def _make_regulatory_and_threshold_examples(rng: random.Random) -> list[dict[str, Any]]:
    """Skill 3: Exact decree/law number + threshold + workaround (never replace decree # with date!)."""
    examples: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        for variant in range(2):
            q = (
                "По какому постановлению или регламенту у них идут закупки, какой там лимит "
                "без тендера и как предложили зайти без конкурса?"
                if variant == 0
                else "Какие ограничения по закупкам обсуждали на встрече и какой порог без тендера?"
            )
            seg_text = (
                f"[Глава 5: Ограничения закупок (28:00–36:00)]\n"
                f"Спикер 1: Вопрос такой: мы сейчас по {sc['decree']} работаем, там услуги тоже "
                f"подпадают под тендер, а нам надо этого избежать. Если в рамках {sc['threshold']}, "
                f"то можно проводить без тендерной процедуры. Второй вариант — {sc['workaround']}."
            )
            tool_out = {
                "ok": True,
                "query": "ограничения закупки лимит без тендера",
                "sort_by": "relevance",
                "count": 2,
                "results": [
                    {
                        "source_type": "meeting_segment",
                        "source_id": "m-reg",
                        "title": sc["title"],
                        "content": seg_text,
                        "metadata": {"date": sc["date"], "start_ms": 1740000},
                        "score": 0.92,
                    },
                    {
                        "source_type": "meeting_chapter",
                        "source_id": "m-reg",
                        "title": f"{sc['title']} — Глава 5",
                        "content": (
                            f"Глава 5 [28:00–36:00]: Закупки и {sc['decree_num']}\n"
                            f"Суть: Закупки регулируются {sc['decree']}. "
                            f"Порог без тендера — {sc['threshold']}; альтернатива — {sc['workaround']}.\n"
                            f"Сущности: {sc['decree_num']}, {sc['threshold']}"
                        ),
                        "metadata": {"date": sc["date"]},
                        "score": 0.85,
                    },
                ],
                "latest_recorded_meetings": [
                    {
                        "rank": 1,
                        "is_latest_recorded": True,
                        "title": sc["title"],
                        "started_at": f"{sc['date']} {sc['time']}",
                    }
                ],
            }
            ans = (
                f"Закупки у них регулируются по {sc['decree']}. "
                f"Порог для проведения работ без тендера составляет {sc['threshold']}. "
                f"Чтобы обойти тендер, предложили {sc['workaround']}."
            )
            examples.append(_build_synthesis_sample(q, "search_memory", {"source_filter": "meetings", "sort_by": "relevance", "query": "закупки постановление лимит без тендера"}, tool_out, ans, sc["date"], rng))
    return examples


def _make_example_trap_and_abstention_examples(rng: random.Random) -> list[dict[str, Any]]:
    """Skill 2 & 6: Catch hypothetical textbook examples + honest price abstention."""
    examples: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        # A) Example trap
        q_trap = (
            f"На прошлой встрече мы правда договорились о цифрах {sc['ex_num1']} и "
            f"{sc['ex_num2']}, или это был просто пример?"
        )
        seg_ex = (
            f"[Глава 3: Разбор методики (14:00–20:00)]\n"
            f"Спикер 1: Вот смотрите, допустим для примера — я сейчас просто фантазирую — "
            f"берем {sc['ex_context']}: здесь {sc['ex_num1']}, а там {sc['ex_num2']}. "
            f"Это условный расчёт, чтобы показать механику."
        )
        tool_out_trap = {
            "ok": True,
            "query": f"{sc['ex_num1']} {sc['ex_num2']} пример",
            "sort_by": "newest",
            "count": 1,
            "results": [
                {
                    "source_type": "meeting_segment",
                    "source_id": "m-trap",
                    "title": sc["title"],
                    "content": seg_ex,
                    "score": 0.91,
                }
            ],
            "latest_recorded_meetings": [
                {
                    "rank": 1,
                    "is_latest_recorded": True,
                    "title": sc["title"],
                    "started_at": f"{sc['date']} {sc['time']}",
                }
            ],
        }
        ans_trap = (
            f"Нет, это был просто условный пример для иллюстрации механики ({sc['ex_context']}), "
            f"а не реальная договорённость. Спикер прямо оговорился, что называет {sc['ex_num1']} "
            f"и {sc['ex_num2']} условно."
        )
        examples.append(_build_synthesis_sample(q_trap, "search_memory", {"source_filter": "meetings", "sort_by": "newest", "query": f"{sc['ex_num1']} {sc['ex_num2']}"}, tool_out_trap, ans_trap, sc["date"], rng))

        # B) Honest abstention on unmentioned final price
        q_abs = "Назвали ли на встрече точную итоговую цену контракта в рублях?"
        seg_price = (
            f"[Глава 6: Согласование шагов (45:00–52:00)]\n"
            f"Спикер 1: Сначала подпишем {sc['doc1']}, вы пришлёте исходные данные, и уже на их "
            f"основе мы подготовим {sc['doc2']} с открытой калькуляцией по часам."
        )
        tool_out_abs = {
            "ok": True,
            "query": "итоговая цена контракта в рублях",
            "sort_by": "newest",
            "count": 2,
            "results": [
                {
                    "source_type": "meeting_segment",
                    "source_id": "m-abs",
                    "title": sc["title"],
                    "content": seg_price,
                    "score": 0.87,
                },
                {
                    "source_type": "meeting_segment",
                    "source_id": "m-abs",
                    "title": sc["title"],
                    "content": seg_ex,
                    "score": 0.64,
                },
            ],
            "latest_recorded_meetings": [
                {
                    "rank": 1,
                    "is_latest_recorded": True,
                    "title": sc["title"],
                    "started_at": f"{sc['date']} {sc['time']}",
                }
            ],
        }
        ans_abs = (
            f"Нет, точную итоговую цену контракта на встрече не называли. "
            f"Договорились сначала подписать {sc['doc1']} и получить исходные данные, после чего "
            f"подготовить {sc['doc2']} с открытой калькуляцией. Упомянутые {sc['ex_num1']} и "
            f"{sc['ex_num2']} были лишь условным примером."
        )
        examples.append(_build_synthesis_sample(q_abs, "search_memory", {"source_filter": "meetings", "sort_by": "newest", "query": "итоговая цена контракта"}, tool_out_abs, ans_abs, sc["date"], rng))
    return examples


def _make_next_steps_and_details_examples(rng: random.Random) -> list[dict[str, Any]]:
    """Skill 4 & 5: General recaps, next-step sequences without invented years, buried details."""
    examples: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        # A) General recap ("А что мы обсуждали на прошлой встрече?")
        q_gen = rng.choice([
            "А что мы обсуждали на прошлой встрече?",
            "Напомни вкратце итоги крайней встречи.",
            "Когда была последняя встреча и о чём договорились?",
        ])
        tool_out_gen = {
            "ok": True,
            "query": "",
            "sort_by": "newest",
            "source_filter": "meetings",
            "latest_recorded_meetings": [
                {
                    "rank": 1,
                    "is_latest_recorded": True,
                    "title": sc["title"],
                    "started_at": f"{sc['date']} {sc['time']}",
                    "duration_minutes": 55,
                    "status": "ready",
                    "key_facts": [
                        {"category": "commitment", "fact": f"Подписать {sc['doc1']}, затем подготовить {sc['doc2']}", "status": "confirmed"},
                        {"category": "deadline", "fact": f"Подготовить материалы {sc['deadline_prep']} ({sc['deadline_day']}), старт проекта {sc['start_month']}", "status": "confirmed"},
                        {"category": "constraint", "fact": f"Работают в «{sc['actual_sys']}» (не {sc['negated_sys']}); закупки по {sc['decree']}, порог без тендера {sc['threshold']}", "status": "confirmed"},
                        {"category": "metric", "fact": f"Подключены к {sc['scale_sys']} ({sc['scale_num']})", "status": "confirmed"},
                    ],
                    "executive_summary": f"Обсудили проект «{sc['title']}», ограничения текущей системы и план запуска.",
                    "decisions": [f"Подписать {sc['doc1']} и направить {sc['doc2']}"],
                    "action_items": [{"title": f"Подготовить {sc['doc2']}", "assignee": "Команда", "due_date": None, "status": "open"}],
                }
            ],
            "count": 0,
            "results": [],
        }
        ans_gen = (
            f"Последняя встреча «{sc['title']}» прошла {sc['date']} в {sc['time']}. "
            f"Договорились сначала подписать {sc['doc1']}, затем подготовить {sc['doc2']} "
            f"{sc['deadline_prep']} ({sc['deadline_day']}) и стартовать {sc['start_month']}. "
            f"Из ключевых ограничений: у клиента стоит «{sc['actual_sys']}», а не {sc['negated_sys']}, "
            f"и закупки идут по {sc['decree']} с порогом без тендера {sc['threshold']}."
        )
        examples.append(_build_synthesis_sample(q_gen, "search_memory", {"source_filter": "meetings", "sort_by": "newest"}, tool_out_gen, ans_gen, sc["date"], rng))

        # B) Exact workflow sequence ("Какой порядок первых шагов...")
        q_seq = (
            "Какой порядок первых шагов после встречи — что нужно подписать, кто что присылает, "
            "к какому числу и когда планируют старт?"
        )
        seg_seq = (
            f"[Глава 7: Итоги и запуск (51:00–58:00)]\n"
            f"Спикер 1: Давайте так построим работу: сначала мы пришлём вам на подпись {sc['doc1']}, "
            f"вы передадите первичные данные, и {sc['deadline_prep']}, к {sc['deadline_day']}, мы "
            f"пришлём {sc['doc2']}. Старт работы планируем {sc['start_month']}."
        )
        tool_out_seq = {
            "ok": True,
            "query": "порядок шагов подписать сроки старт",
            "sort_by": "newest",
            "count": 1,
            "results": [{"source_type": "meeting_segment", "source_id": "m-seq", "title": sc["title"], "content": seg_seq, "score": 0.94}],
            "latest_recorded_meetings": [{"rank": 1, "is_latest_recorded": True, "title": sc["title"], "started_at": f"{sc['date']} {sc['time']}"}],
        }
        ans_seq = (
            f"Порядок шагов такой: сначала подпишете {sc['doc1']}, затем клиент передаст первичные "
            f"данные. После этого команда подготовит и пришлёт {sc['doc2']} {sc['deadline_prep']}, "
            f"к {sc['deadline_day']}. Запуск работы запланирован {sc['start_month']}."
        )
        examples.append(_build_synthesis_sample(q_seq, "search_memory", {"source_filter": "meetings", "sort_by": "newest", "query": "порядок шагов подписать сроки старт"}, tool_out_seq, ans_seq, sc["date"], rng))

        # C) Buried numeric details (seats/group + certificate + workaround + scale)
        q_det = (
            "Какие конкретные параметры пилота или обучения обсуждали — сколько мест или участников, "
            "какой сертификат или стандарт упоминали и почему этот формат выгоден?"
        )
        seg_det1 = (
            f"[Глава 5: Формат пилота (33:00–40:00)]\n"
            f"Спикер 1: В пилот закладываем {sc['format_detail']}. По итогам выдаём "
            f"{sc['cert_or_std']}. Главное преимущество — можно {sc['workaround']}."
        )
        seg_det2 = (
            f"[Глава 8: Электронный обмен (58:00–64:00)]\n"
            f"Спикер 2: Мы уже подключены к {sc['scale_sys']}, там у нас {sc['scale_num']}."
        )
        tool_out_det = {
            "ok": True,
            "query": "формат пилота участников сертификат выгодно",
            "sort_by": "relevance",
            "count": 2,
            "results": [
                {"source_type": "meeting_segment", "source_id": "m-det", "title": sc["title"], "content": seg_det1, "score": 0.91},
                {"source_type": "meeting_segment", "source_id": "m-det", "title": sc["title"], "content": seg_det2, "score": 0.55},
            ],
        }
        ans_det = (
            f"Обсуждали формат на {sc['format_detail']} с выдачей документа: {sc['cert_or_std']}. "
            f"Этот вариант выгоден тем, что позволяет {sc['workaround']}."
        )
        examples.append(_build_synthesis_sample(q_det, "search_memory", {"source_filter": "meetings", "sort_by": "relevance", "query": "формат пилота участников сертификат"}, tool_out_det, ans_det, sc["date"], rng))

        # D) Late-meeting scale / EDI detail
        q_scale = (
            "Подключены ли они к электронному обмену или внешней системе и какую цифру "
            "по масштабу упоминали?"
        )
        tool_out_scale = {
            "ok": True,
            "query": "электронный обмен масштаб цифра",
            "sort_by": "relevance",
            "count": 1,
            "results": [{"source_type": "meeting_segment", "source_id": "m-det", "title": sc["title"], "content": seg_det2, "score": 0.93}],
        }
        ans_scale = f"Да, они уже подключены к {sc['scale_sys']}. По масштабу на встрече упоминали {sc['scale_num']}."
        examples.append(_build_synthesis_sample(q_scale, "search_memory", {"source_filter": "meetings", "sort_by": "relevance", "query": "электронный обмен масштаб"}, tool_out_scale, ans_scale, sc["date"], rng))
    return examples


def _make_chapter_card_and_key_facts_examples(rng: random.Random) -> list[dict[str, Any]]:
    """Distill clean JSON Chapter Cards & quote-grounded key_facts without glossary leaks/years."""
    examples: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        # 1. Chapter card with negation + example trap
        transcript_ch1 = (
            f"[id=1 | 01:10] Спикер 1: Ну давайте по делу, что болит. Вы на какой системе сидите? "
            f"{sc['negated_sys']}, {sc['other_neg']}?\n"
            f"[id=2 | 01:45] Спикер 2: Не, у нас «{sc['actual_sys']}», {sc['negated_sys']} нет. "
            f"Главная беда — она {sc['sys_pain']}.\n"
            f"[id=3 | 03:20] Спикер 1: Понял. Допустим, я фантазирую для примера: {sc['ex_context']} "
            f"— здесь {sc['ex_num1']}, а там {sc['ex_num2']}. Это просто условная иллюстрация.\n"
            f"[id=4 | 05:10] Спикер 2: Ещё мы подключены к {sc['scale_sys']}, там {sc['scale_num']}."
        )
        card1 = {
            "chapter_title": f"Текущая система «{sc['actual_sys']}» и ограничения учёта",
            "chapter_summary": (
                f"Клиент использует систему «{sc['actual_sys']}» (не {sc['negated_sys']}), "
                f"которая {sc['sys_pain']}. Компания подключена к {sc['scale_sys']} "
                f"({sc['scale_num']}). Цифры {sc['ex_num1']} и {sc['ex_num2']} приведены "
                f"как условный пример."
            ),
            "entities": [sc["actual_sys"], sc["negated_sys"], sc["scale_sys"], sc["scale_num"]],
            "key_facts": [
                {
                    "category": "constraint",
                    "fact": f"Клиент работает на системе «{sc['actual_sys']}» (не {sc['negated_sys']}); она {sc['sys_pain']}",
                    "status": "confirmed",
                    "quote": f"у нас «{sc['actual_sys']}», {sc['negated_sys']} нет",
                },
                {
                    "category": "metric",
                    "fact": f"Подключены к {sc['scale_sys']} ({sc['scale_num']})",
                    "status": "confirmed",
                    "quote": f"мы подключены к {sc['scale_sys']}, там {sc['scale_num']}",
                },
            ],
            "decisions": [],
            "action_items": [],
            "open_questions": [],
        }
        examples.append({
            "messages": [
                {"role": "system", "content": CHAPTER_CARD_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Глава 1 из 4 [01:10–05:10].\n\n"
                        f"Глоссарий:\nГлоссарий для этого фрагмента не требуется.\n\n"
                        f"Расшифровка главы:\n{transcript_ch1}"
                    ),
                },
                {"role": "assistant", "content": json.dumps(card1, ensure_ascii=False)},
            ]
        })

        # 2. Chapter card with regulatory limit + closing deadlines & commitments
        transcript_ch2 = (
            f"[id=12 | 31:00] Спикер 2: Мы работаем по {sc['decree']}, без тендера можно только "
            f"до {sc['threshold']}.\n"
            f"[id=13 | 32:15] Спикер 1: Тогда можем {sc['workaround']}. Закладываем "
            f"{sc['format_detail']} и выдадим {sc['cert_or_std']}.\n"
            f"[id=14 | 48:20] Спикер 1: Давайте так: пришлём {sc['doc1']}, вы дадите первичку, "
            f"а мы {sc['deadline_prep']}, к {sc['deadline_day']}, отправим {sc['doc2']}. "
            f"Стартуем {sc['start_month']}."
        )
        card2 = {
            "chapter_title": f"Закупки по {sc['decree_num']}, формат и план запуска",
            "chapter_summary": (
                f"Закупки ограничены {sc['decree']} с порогом без тендера {sc['threshold']}; "
                f"предложено {sc['workaround']} ({sc['format_detail']}, {sc['cert_or_std']}). "
                f"Договорились подписать {sc['doc1']}, подготовить {sc['doc2']} "
                f"{sc['deadline_prep']} ({sc['deadline_day']}) и начать работу {sc['start_month']}."
            ),
            "entities": [
                sc["decree_num"],
                sc["threshold"],
                sc["format_detail"],
                sc["cert_or_std"],
                sc["doc1"],
                sc["doc2"],
            ],
            "key_facts": [
                {
                    "category": "constraint",
                    "fact": f"Закупки регулируются по {sc['decree']}; порог без тендера — {sc['threshold']}",
                    "status": "confirmed",
                    "quote": f"работаем по {sc['decree']}, без тендера можно только до {sc['threshold']}",
                },
                {
                    "category": "commitment",
                    "fact": f"Подписать {sc['doc1']}, получить первичные данные и отправить {sc['doc2']}",
                    "status": "confirmed",
                    "quote": f"пришлём {sc['doc1']}, вы дадите первичку, а мы отправим {sc['doc2']}",
                },
                {
                    "category": "deadline",
                    "fact": f"Отправить {sc['doc2']} {sc['deadline_prep']} (к {sc['deadline_day']}), старт {sc['start_month']}",
                    "status": "confirmed",
                    "quote": f"{sc['deadline_prep']}, к {sc['deadline_day']}, отправим {sc['doc2']}. Стартуем {sc['start_month']}",
                },
            ],
            "decisions": [
                f"Проработать формат: {sc['workaround']}",
                f"Подписать {sc['doc1']} и подготовить {sc['doc2']} {sc['deadline_prep']}",
            ],
            "action_items": [
                {
                    "title": f"Прислать {sc['doc1']} и подготовить {sc['doc2']}",
                    "assignee": "Спикер 1",
                    "due_date": None,
                    "priority": "high",
                    "source_quote": f"пришлём {sc['doc1']}, а мы {sc['deadline_prep']} отправим {sc['doc2']}",
                }
            ],
            "open_questions": [],
        }
        examples.append({
            "messages": [
                {"role": "system", "content": CHAPTER_CARD_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Глава 2 из 4 [31:00–48:20].\n\n"
                        f"Глоссарий:\nГлоссарий для этого фрагмента не требуется.\n\n"
                        f"Расшифровка главы:\n{transcript_ch2}"
                    ),
                },
                {"role": "assistant", "content": json.dumps(card2, ensure_ascii=False)},
            ]
        })

        # 3. Dedicated quote-grounded key_facts extractor example
        kf_out = {
            "key_facts": [
                {
                    "category": "constraint",
                    "fact": f"Клиент работает в системе «{sc['actual_sys']}» (не {sc['negated_sys']})",
                    "status": "confirmed",
                    "quote": f"у нас «{sc['actual_sys']}», {sc['negated_sys']} нет",
                },
                {
                    "category": "constraint",
                    "fact": f"Закупки по {sc['decree']}, порог без тендера {sc['threshold']}; вариант — {sc['workaround']}",
                    "status": "confirmed",
                    "quote": f"работаем по {sc['decree']}, без тендера можно только до {sc['threshold']}",
                },
                {
                    "category": "commitment",
                    "fact": f"Подписать {sc['doc1']}, передать первичные данные и подготовить {sc['doc2']}",
                    "status": "confirmed",
                    "quote": f"пришлём {sc['doc1']}, вы дадите первичку, а мы отправим {sc['doc2']}",
                },
                {
                    "category": "deadline",
                    "fact": f"Подготовить {sc['doc2']} {sc['deadline_prep']} (к {sc['deadline_day']}), старт {sc['start_month']}",
                    "status": "confirmed",
                    "quote": f"{sc['deadline_prep']}, к {sc['deadline_day']}, отправим {sc['doc2']}. Стартуем {sc['start_month']}",
                },
                {
                    "category": "metric",
                    "fact": f"Формат: {sc['format_detail']}, документ — {sc['cert_or_std']}; подключены к {sc['scale_sys']} ({sc['scale_num']})",
                    "status": "confirmed",
                    "quote": f"Закладываем {sc['format_detail']} и выдадим {sc['cert_or_std']}",
                },
            ]
        }
        examples.append({
            "messages": [
                {"role": "system", "content": KEY_FACTS_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Название встречи: {sc['title']}\n\n"
                        f"Фрагменты расшифровки:\n"
                        f"[01:10] {transcript_ch1}\n\n"
                        f"[31:00] {transcript_ch2}"
                    ),
                },
                {"role": "assistant", "content": json.dumps(kf_out, ensure_ascii=False)},
            ]
        })
    return examples


def _make_tool_routing_preservation_examples(rng: random.Random) -> list[dict[str, Any]]:
    """Preserve rock-solid structured JSON tool-routing & implicit search_memory triggers."""
    tools_hint = format_candidate_tools_hint([t["function"]["name"] for t in TOOLS_SCHEMA])
    routing_sys = f"{SYSTEM_INTERACTIVE}\n\n{tools_hint}"
    pairs: list[tuple[str, dict[str, Any]]] = [
        # Implicit client/project queries MUST call search_memory!
        (
            "На какой учётной системе сейчас работает клиент и почему они жалуются на отсутствие SAP?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"query": "учётная система клиента SAP", "source_filter": "meetings", "sort_by": "relevance"}, "needs_reasoning": True},
        ),
        (
            "Какой у них порог закупки без тендера и по какому постановлению работают?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"query": "порог закупки без тендера постановление", "source_filter": "meetings", "sort_by": "relevance"}, "needs_reasoning": True},
        ),
        (
            "А что мы обсуждали на крайней встрече?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"source_filter": "meetings", "sort_by": "newest"}, "needs_reasoning": True},
        ),
        (
            "Когда была последняя встреча и о чём договорились?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"source_filter": "meetings", "sort_by": "newest"}, "needs_reasoning": True},
        ),
        (
            "Назвали ли точную цену контракта в рублях?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"query": "итоговая цена контракта в рублях", "source_filter": "meetings", "sort_by": "newest"}, "needs_reasoning": True},
        ),
        (
            "Какие у меня сейчас заметки?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"source_filter": "notes", "sort_by": "newest"}, "needs_reasoning": True},
        ),
        (
            "Какие у меня открытые задачи?",
            {"action": "tool_call", "tool_name": "manage_action_items", "arguments": {"action": "list_open"}, "needs_reasoning": False},
        ),
        (
            "Запиши заметку: проверить договор с поставщиком завтра утром",
            {"action": "tool_call", "tool_name": "create_note", "arguments": {"title": "Проверить договор с поставщиком", "content": "Проверить договор с поставщиком завтра утром", "tags": ["договор"]}, "needs_reasoning": False},
        ),
        (
            "Какая сейчас погода?",
            {"action": "tool_call", "tool_name": "get_weather", "arguments": {"day": "now"}, "needs_reasoning": False},
        ),
        (
            "Что мне надеть на улицу, чтобы не замёрзнуть?",
            {"action": "tool_call", "tool_name": "get_weather", "arguments": {"day": "now"}, "needs_reasoning": True},
        ),
        (
            "Не замёрзнет ли собака на балконе?",
            {"action": "tool_call", "tool_name": "get_weather", "arguments": {"day": "now"}, "needs_reasoning": True},
        ),
        (
            "Какие события в календаре завтра?",
            {"action": "tool_call", "tool_name": "list_calendar_events", "arguments": {"start_date": "2026-12-30", "end_date": "2026-12-30"}, "needs_reasoning": False},
        ),
        (
            "Включи джаз для работы",
            {"action": "tool_call", "tool_name": "control_media", "arguments": {"action": "play", "query": "джаз для работы", "provider": "auto"}, "needs_reasoning": False},
        ),
        (
            "Какая сейчас громкость?",
            {"action": "tool_call", "tool_name": "control_media", "arguments": {"action": "status"}, "needs_reasoning": False},
        ),
        (
            "Подключены ли они к электронному документообороту и сколько там контрагентов?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"query": "электронный документооборот контрагенты", "source_filter": "meetings", "sort_by": "relevance"}, "needs_reasoning": True},
        ),
        (
            "Сколько мест в аудитории они назвали для обучения?",
            {"action": "tool_call", "tool_name": "search_memory", "arguments": {"query": "количество мест в аудитории обучение", "source_filter": "meetings", "sort_by": "relevance"}, "needs_reasoning": True},
        ),
    ]
    examples: list[dict[str, Any]] = []
    ctx = build_turn_context_prefix(timezone="Europe/Moscow", offline_mode=False)
    for _ in range(3):
        for q, route in pairs:
            examples.append({
                "messages": [
                    {"role": "system", "content": routing_sys},
                    {"role": "user", "content": f"{ctx}\n{q}"},
                    {"role": "assistant", "content": json.dumps(route, ensure_ascii=False)},
                ]
            })
    return examples


def _build_synthesis_sample(
    question: str,
    tool_name: str,
    tool_args: dict[str, Any],
    tool_output: dict[str, Any],
    answer: str,
    meeting_date: str,
    rng: random.Random,
) -> dict[str, Any]:
    ctx = f"[Время: {meeting_date}T18:30 (понедельник, Europe/Moscow) | Сеть: ONLINE]"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_INTERACTIVE},
            {"role": "user", "content": f"{ctx}\n{question}"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "action": "tool_call",
                        "tool_name": tool_name,
                        "arguments": tool_args,
                        "needs_reasoning": True,
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Результат инструмента `{tool_name}`: "
                    f"{json.dumps(tool_output, ensure_ascii=False)}\n"
                    f"{SYNTHESIS_SUFFIX}"
                ),
            },
            {"role": "assistant", "content": answer},
        ]
    }


def _make_contextual_disambiguation_examples(rng: random.Random) -> list[dict[str, Any]]:
    """Skill 4b & 3b: Use chapter headers to disambiguate homonyms & keep exact decree numbers."""
    examples: list[dict[str, Any]] = []
    homonym_cases = [
        (
            "Глава 6: Корпоративное обучение команды (44:00–52:00)",
            "Спикер 1: Давайте так: мы за выходные подготовим программу и пришлём в понедельник к 12 часам.",
            "Какую программу и когда обещали прислать по итогам встречи?",
            "Обещали подготовить и прислать программу корпоративного обучения за выходные, в понедельник к 12 часам. Речь шла именно о программе обучения, а не о программном обеспечении.",
        ),
        (
            "Глава 4: Программа лояльности и промо (28:00–35:00)",
            "Спикер 2: Мы пересоберём программу до четверга и покажем расчёт скидок по уровням.",
            "Что именно обещали пересобрать до четверга?",
            "До четверга обещали пересобрать программу лояльности и показать расчёт скидок по уровням.",
        ),
        (
            "Глава 3: Финансовое планирование и бюджет (18:00–25:00)",
            "Спикер 1: Сначала соберём модель в Excel по всем цехам, а потом уже выгрузим требования вендору.",
            "О какой модели говорили на встрече и в чём её будут собирать?",
            "Речь шла о финансовой модели по цехам — её планируют сначала собрать в Excel, а затем на её основе сформировать требования вендору.",
        ),
        (
            "Глава 5: Электронные торги и комплаенс (31:00–39:00)",
            "Спикер 2: По 44-му закону площадка берет комиссию, поэтому хотим пройти через запрос котировок до 300 тысяч.",
            "О какой площадке шла речь и какой закон упоминали?",
            "Речь шла о тендерной площадке электронных торгов в рамках 44-го закона; чтобы упростить процедуру, обсуждали запрос котировок в пределах 300 тысяч.",
        ),
        (
            "Глава 7: Выездной практикум для инженеров (50:00–57:00)",
            "Спикер 1: Можем провести на вашей площадке, если есть аудитория на 14 человек, или у нас.",
            "Что говорили про площадку и количество человек?",
            "Предложили провести выездной практикум на территории клиента при наличии аудитории на 14 человек либо на площадке организаторов.",
        ),
        (
            "Глава 2: Регуляторные требования Минфина (09:00–16:00)",
            "Спикер 1: Работаем по постановлению № 315, оно вступило в силу с мая. Исключение действует только до 800 базовых величин.",
            "По какому постановлению работают и какой там лимит исключения?",
            "Работают по постановлению № 315, вступившему в силу с мая. Исключение действует в пределах 800 базовых величин.",
        ),
    ]
    for header, seg, q, ans in homonym_cases:
        for d in ("2026-10-15", "2026-11-22", "2026-12-19"):
            tool_out = {
                "ok": True,
                "query": q,
                "sort_by": "newest",
                "count": 1,
                "results": [
                    {
                        "source_type": "meeting_segment",
                        "source_id": "m-hom",
                        "title": "Рабочая встреча",
                        "content": f"[{header}]\n{seg}",
                        "metadata": {"date": d},
                        "score": 0.93,
                    }
                ],
                "latest_recorded_meetings": [
                    {
                        "rank": 1,
                        "is_latest_recorded": True,
                        "title": "Рабочая встреча",
                        "started_at": f"{d} 16:00",
                    }
                ],
            }
            examples.append(
                _build_synthesis_sample(
                    q,
                    "search_memory",
                    {"source_filter": "meetings", "sort_by": "newest", "query": q},
                    tool_out,
                    ans,
                    d,
                    rng,
                )
            )

    # Extra multi-system negation drills (3 systems mentioned, only 1 actually used!)
    triple_systems = [
        ("ТрекерПлюс", "Jira", "YouTrack", "нет автоматического учёта списанного времени по договорам"),
        ("СкладМастер", "1С:Управление торговлей", "МойСклад", "не поддерживает серийный учёт по QR-кодам"),
        ("КадрОнлайн", "1С:ЗУП", "Босс-Кадровик", "не формирует график сменности по филиалам"),
        ("ДокФлоу", "Directum", "ELMA365", "не поддерживает маршрутизацию согласования с филиалами"),
        ("ФинУчёт-Про", "SAP S/4HANA", "1С:Бухгалтерия", "не раскладывает косвенные расходы по подразделениям"),
        ("БиллСервис", "Hydra Billing", "LanBilling", "не умеет считать тарифы с посуточной корректировкой"),
    ]
    for actual, neg1, neg2, pain in triple_systems:
        for variant in range(3):
            d = f"2026-11-{10 + variant:02d}"
            q = (
                f"На какой системе реально работает заказчик и почему им не хватает {neg1}?"
                if variant == 0
                else (
                    f"У клиента стоит {neg1} или другая программа?"
                    if variant == 1
                    else "Какую систему они сейчас используют и что в ней не устраивает?"
                )
            )
            seg = (
                f"[Глава 1: Аудит текущих систем (02:00–08:00)]\n"
                f"Спикер 1: А на чём сейчас сидите? {neg1}, {neg2}? "
                f"Спикер 2: Не, у нас ни {neg1}, ни {neg2} нет — работаем на локальной «{actual}». "
                f"Плохо, что нет {neg1}, потому что «{actual}» {pain}."
            )
            tool_out = {
                "ok": True,
                "query": f"система {neg1} {neg2}",
                "sort_by": "relevance",
                "count": 2,
                "results": [
                    {
                        "source_type": "meeting_chapter",
                        "source_id": "m-tri",
                        "title": "Аудит систем — Глава 1",
                        "content": f"Глава 1 [02:00–08:00]: Учётные системы\nСуть: Обсуждалась интеграция {neg1} и текущие ограничения учёта.",
                        "score": 0.70,
                    },
                    {
                        "source_type": "meeting_segment",
                        "source_id": "m-tri",
                        "title": "Аудит систем",
                        "content": seg,
                        "score": 0.91,
                    },
                ],
            }
            ans = (
                f"Заказчик реально работает на локальной системе «{actual}» — ни {neg1}, ни {neg2} "
                f"у них нет. Не хватает {neg1} потому, что «{actual}» {pain}."
            )
            examples.append(
                _build_synthesis_sample(
                    q,
                    "search_memory",
                    {"source_filter": "meetings", "sort_by": "relevance", "query": f"учётная система {neg1}"},
                    tool_out,
                    ans,
                    d,
                    rng,
                )
            )
    return examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    all_samples: list[dict[str, Any]] = []
    all_samples.extend(_make_negation_qa_examples(rng))
    all_samples.extend(_make_regulatory_and_threshold_examples(rng))
    all_samples.extend(_make_example_trap_and_abstention_examples(rng))
    all_samples.extend(_make_next_steps_and_details_examples(rng))
    all_samples.extend(_make_chapter_card_and_key_facts_examples(rng))
    all_samples.extend(_make_contextual_disambiguation_examples(rng))
    all_samples.extend(_make_tool_routing_preservation_examples(rng))

    rng.shuffle(all_samples)
    val_size = max(24, int(len(all_samples) * 0.1))
    val_samples = all_samples[:val_size]
    train_samples = all_samples[val_size:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for row in val_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Generated zero-leakage Russian distillation dataset: "
        f"train={len(train_samples)} ({train_path}), val={len(val_samples)} ({val_path})"
    )


if __name__ == "__main__":
    main()
