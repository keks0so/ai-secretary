# ruff: noqa: E501
from __future__ import annotations

import html
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset as HFDataset
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

# ======================================================================================
# Боевая LoRA v2 for Qwen3-4B (PrivateDeskAI Russian Meeting & Grounded RAG Specialist)
#
# Optimal 4-Pillar Russian Corpus (~1,080 curated samples: 960 train / 120 stratified val):
#   1. Vikhrmodels/Grounded-RAG-RU-v2 (350 samples: 250 multi-doc GPT-4-Turbo synthesis
#      + 100 unanswerable OOD abstention) — teaches multi-chunk synthesis & anti-hallucination
#   2. d0rj/dialogsum-ru (200 samples: 130 spoken dialogue RAG recaps + 70 dialogue ->
#      MAP_BLOCK_SCHEMA Chapter Cards) — real Russian multi-speaker conversations
#   3. Noisy-ASR Business Meeting Drills (380 samples, ZERO leakage from test meeting!) —
#      negations vs misleading chapters, decree/limits, balanced hypothetical vs real numbers,
#      next steps & price abstention, business Chapter Cards
#   4. IlyaGusev/saiga_scored (150 samples, opus_score >= 8, Russian non-code) —
#      anti-forgetting voice-fluency anchor
#
# Strict Dual-Scale production design:
#   - Tool routing stays at Base scale=0.0 (LlamaServerClient.set_lora_scale)
#   - LoRA v2 activates ONLY on search_memory synthesis & meeting chapter/fact extraction
# ======================================================================================

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")
OUT_ADAPTER_DIR = Path(os.environ.get("OUT_ADAPTER_DIR", "/content/lora_v2_adapter"))
OUT_GGUF = Path(os.environ.get("OUT_GGUF", "/content/qwen3-4b-meeting-facts-lora-v2.gguf"))
METRICS_JSON = Path(os.environ.get("METRICS_JSON", "/content/train_v2_metrics.json"))
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "896"))
EPOCHS = float(os.environ.get("EPOCHS", "1.0"))
SEED = int(os.environ.get("SEED", "2026"))

SYSTEM_INTERACTIVE = (
    "Тебя зовут Виктор. Ты — локальный приватный голосовой ассистент кабинета и переговорной комнаты.\n\n"
    "Правила поведения:\n"
    "1. Твои ответы будут озвучены голосом (TTS). Отвечай кратко, ясно, естественным русским языком, "
    "без markdown-разметки, списков со звёздочками и URL. Максимум 2–5 предложений.\n"
    "2. Никогда не выдумывай факты, даты, годы, названия систем или номера постановлений.\n"
    "3. При пересказе встречи делай упор на конкретику из `key_facts`, `decisions`, `action_items` "
    "и `results`: называй главные договорённости, сроки, ограничения, условия и реальные цифры.\n"
    "4. При расхождении между пересказом главы и прямой репликой спикера (`meeting_segment`) "
    "доверяй прямой реплике. Отличай условные примеры («допустим / например / фантазирую») от "
    "реальных обязательств и честно сообщай, если итоговая цена или деталь не была определена."
)

SYNTHESIS_SUFFIX = (
    "Опирайся СТРОГО на эти данные и точные даты (не выдумывай факты и сроки). "
    "Ответь непосредственно на вопрос пользователя. "
    "Если в `results` есть прямые фрагменты расшифровки по конкретному вопросу пользователя — "
    "ОБЯЗАТЕЛЬНО отвечай по ним, не игнорируя `results`! "
    "При расхождении между кратким пересказом главы и прямой репликой спикера (`meeting_segment`) "
    "доверяй прямой реплике. Если в реплике спикер приводит цифры со словами "
    "«допустим / например / фантазирую», прямо скажи, что это был условный пример, а не "
    "утверждённая сумма или обязательство. "
    "Сформулируй естественный голосовой ответ на русском (2–5 ёмких предложений), без JSON и markdown."
)

CHAPTER_CARD_SYSTEM = (
    "Ты — точный корпоративный секретарь. Очисти от устной воды смысловую главу расшифровки "
    "встречи и составь плотную карточку главы (строго по JSON Schema):\n"
    "- chapter_title: информативное название главы (4–10 слов).\n"
    "- chapter_summary: 2–3 ёмких предложения без воды о сути главы с сохранением точных "
    "названий систем, законов, условий, сроков и цифр (условные примеры помечай «условный пример»).\n"
    "- entities (до 10): ТОЛЬКО сущности, реально прозвучавшие в тексте этой главы.\n"
    "- key_facts (0–4): реальные сроки, обязательства, ограничения и цифры с короткой цитатой. "
    "Не додумывай год, если его нет в речи!\n"
    "- decisions (до 3), action_items (до 2, due_date ТОЛЬКО YYYY-MM-DD или null), open_questions (до 2)."
)

# Strictly forbidden substrings from the user's held-out real test meeting (ZERO LEAKAGE!)
FORBIDDEN_LEAK_RE = re.compile(
    r"профит|168-м|168-го|168\s*постановлен|1000\s*базов|16\s*посадоч|11\s*тысяч\s*предприяти",
    flags=re.IGNORECASE,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BROKEN_HTML_HEAD_RE = re.compile(r"^[^<\n]{0,12}>")
_WS_RE = re.compile(r"\s+")
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_NUM_LIST_RE = re.compile(r"(?m)^\s*\d+\.\s+")
_BOILERPLATE_OOD_RE = re.compile(
    r"\s*(Моя способность отвечать|Если у вас есть другие вопросы|Пожалуйста, уточните).*",
    flags=re.IGNORECASE | re.DOTALL,
)
_PROPER_ENTITY_RE = re.compile(r"\b[А-ЯЁA-Z][а-яёa-zA-Z0-9-]{2,}\b")


def _clean_doc_text(raw: str, max_chars: int = 420) -> str:
    txt = html.unescape(raw or "")
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = _BROKEN_HTML_HEAD_RE.sub(" ", txt)
    txt = _WS_RE.sub(" ", txt).strip()
    if len(txt) > max_chars:
        cut = txt[:max_chars].rsplit(" ", 1)[0]
        txt = (cut or txt[:max_chars]).rstrip(" ,;:") + "..."
    return txt


def _clean_voice_answer(raw: str, max_chars: int = 480) -> str:
    txt = (raw or "").strip()
    txt = _MD_BOLD_RE.sub(r"\1", txt)
    txt = _MD_BULLET_RE.sub("", txt)
    txt = _NUM_LIST_RE.sub("", txt)
    txt = txt.replace("`", "").replace("#", "")
    txt = re.sub(r"\n{2,}", " ", txt)
    txt = txt.replace("\n", " ")
    txt = _WS_RE.sub(" ", txt).strip()
    if len(txt) > max_chars:
        sents = re.split(r"(?<=[.!?])\s+", txt)
        kept: list[str] = []
        total = 0
        for s in sents:
            if total + len(s) + 1 > max_chars and kept:
                break
            kept.append(s)
            total += len(s) + 1
        txt = " ".join(kept).strip()
    return txt


def _wrap_rag_sample(
    question: str,
    tool_args: dict[str, Any],
    tool_output: dict[str, Any],
    answer: str,
    meeting_date: str,
) -> dict[str, Any]:
    ctx = f"[Время: {meeting_date}T18:15 (вторник, Europe/Moscow) | Сеть: ONLINE]"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_INTERACTIVE},
            {"role": "user", "content": f"{ctx}\n{question}"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "action": "tool_call",
                        "tool_name": "search_memory",
                        "arguments": tool_args,
                        "needs_reasoning": True,
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Результат инструмента `search_memory`: "
                    f"{json.dumps(tool_output, ensure_ascii=False)}\n"
                    f"{SYNTHESIS_SUFFIX}"
                ),
            },
            {"role": "assistant", "content": answer},
        ]
    }


def build_grounded_rag_ru_samples(
    rng: random.Random,
    n_good: int = 250,
    n_ood: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pillar 1: Vikhrmodels/Grounded-RAG-RU-v2 (GPT-4-Turbo multi-doc synthesis + OOD abstention)."""
    print("Loading Vikhrmodels/Grounded-RAG-RU-v2...", flush=True)
    ds = load_dataset("Vikhrmodels/Grounded-RAG-RU-v2", split="train", streaming=True)
    good_samples: list[dict[str, Any]] = []
    ood_samples: list[dict[str, Any]] = []
    cluster_counts: dict[Any, int] = {}

    ood_templates = [
        "В найденных записях и материалах нет ответа на этот вопрос — эта деталь не упоминалась.",
        "По имеющимся фрагментам записей об этом ничего не говорится, поэтому точную информацию назвать не могу.",
        "В доступных материалах и расшифровках таких данных нет.",
        "Этот момент в найденных записях не отражён — подтверждённой информации по нему нет.",
    ]

    for row in ds:
        if len(good_samples) >= n_good and len(ood_samples) >= n_ood:
            break
        row_type = str(row.get("type") or "").lower()
        if row_type == "good" and len(good_samples) >= n_good:
            continue
        if row_type == "ood" and len(ood_samples) >= n_ood:
            continue
        if row_type not in {"good", "ood"}:
            continue

        cluster = row.get("cluster")
        if cluster_counts.get(cluster, 0) >= 2:
            continue

        conv = row.get("conversation") or []
        docs_raw = None
        user_q = None
        rel_ids: list[int] = []
        final_asst = None
        for m in conv:
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role == "documents":
                docs_raw = content
            elif role == "user":
                user_q = content
            elif role == "assistant":
                if content.startswith("{") and "relevant_doc_ids" in content:
                    try:
                        parsed = json.loads(content)
                        rel_ids = [int(x) for x in (parsed.get("relevant_doc_ids") or [])]
                    except Exception:
                        rel_ids = []
                else:
                    final_asst = content

        if not docs_raw or not user_q or not final_asst:
            continue
        if len(user_q) < 15 or len(user_q) > 240:
            continue
        try:
            docs = json.loads(docs_raw)
        except Exception:
            continue
        if not isinstance(docs, list) or len(docs) < 2:
            continue

        # Select relevant docs (for good) + 1-2 distractors -> compact 2-3 chunks fitting 896 tokens
        docs_by_id = {int(d.get("doc_id", idx)): d for idx, d in enumerate(docs) if isinstance(d, dict)}
        chosen_docs: list[dict[str, Any]] = []
        if row_type == "good":
            if not rel_ids or len(rel_ids) > 2:
                continue
            for rid in rel_ids:
                if rid in docs_by_id:
                    chosen_docs.append(docs_by_id[rid])
            if not chosen_docs:
                continue
            distractors = [d for did, d in docs_by_id.items() if did not in rel_ids]
            rng.shuffle(distractors)
            chosen_docs.extend(distractors[: max(1, 3 - len(chosen_docs))])
        else:
            all_docs = list(docs_by_id.values())
            rng.shuffle(all_docs)
            chosen_docs = all_docs[:3]

        chunks: list[dict[str, Any]] = []
        for idx_c, d in enumerate(chosen_docs):
            title = _clean_doc_text(str(d.get("title") or "Материал"), max_chars=70)
            body = _clean_doc_text(str(d.get("content") or ""), max_chars=380)
            if len(body) < 40:
                continue
            chunks.append(
                {
                    "source_type": "meeting_segment",
                    "source_id": f"grag-{row.get('id', idx_c)}",
                    "title": title,
                    "content": f"[Глава {idx_c + 1}: {title}]\n{body}",
                    "score": round(rng.uniform(0.55, 0.94), 3),
                }
            )
        if len(chunks) < 2:
            continue
        rng.shuffle(chunks)

        if row_type == "good":
            ans = _clean_voice_answer(final_asst, max_chars=440)
            if len(ans) < 35 or "http" in ans or "```" in ans:
                continue
        else:
            cleaned_ood = _BOILERPLATE_OOD_RE.sub("", final_asst).strip()
            cleaned_ood = _clean_voice_answer(cleaned_ood, max_chars=240)
            if len(cleaned_ood) >= 35 and rng.random() < 0.55:
                ans = cleaned_ood
            else:
                ans = rng.choice(ood_templates)

        if FORBIDDEN_LEAK_RE.search(user_q) or FORBIDDEN_LEAK_RE.search(ans):
            continue
        if any(FORBIDDEN_LEAK_RE.search(c["content"]) for c in chunks):
            continue
        if len(re.findall(r"[а-яА-ЯёЁ]", ans)) < 25:
            continue

        date_str = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        tool_out = {
            "ok": True,
            "query": user_q[:80],
            "sort_by": "relevance",
            "count": len(chunks),
            "results": chunks,
        }
        sample = _wrap_rag_sample(
            user_q,
            {"source_filter": "meetings", "sort_by": "relevance", "query": user_q[:80]},
            tool_out,
            ans,
            date_str,
        )
        cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
        if row_type == "good":
            good_samples.append(sample)
        else:
            ood_samples.append(sample)

    print(
        f"Built Grounded-RAG-RU-v2: good={len(good_samples)}, ood={len(ood_samples)} "
        f"(clusters={len(cluster_counts)})",
        flush=True,
    )
    return good_samples, ood_samples


def _format_dialogsum_speakers(dialogue: str) -> str:
    txt = dialogue.replace("#Person1#:", "Спикер 1:").replace("#Person2#:", "Спикер 2:")
    txt = txt.replace("#Person3#:", "Спикер 3:").replace("#Person4#:", "Спикер 4:")
    return txt.strip()


def _extract_grounded_entities(text: str, topic: str) -> list[str]:
    stop = {
        "Спикер", "Привет", "Здравствуйте", "Спасибо", "Хорошо", "Конечно", "Да", "Нет",
        "Что", "Как", "Когда", "Почему", "Пожалуйста", "Давайте", "Смотрите", "Просто",
        "Это", "Вот", "Там", "Здесь", "Если", "Тогда", "Потом", "Может", "Очень",
    }
    found: list[str] = []
    if topic and 3 <= len(topic) <= 45:
        found.append(topic.strip())
    for m in _PROPER_ENTITY_RE.findall(text):
        if m in stop or m in found:
            continue
        found.append(m)
        if len(found) >= 6:
            break
    return found


def build_dialogsum_ru_samples(
    rng: random.Random,
    n_rag: int = 130,
    n_cards: int = 70,
) -> list[dict[str, Any]]:
    """Pillar 2: d0rj/dialogsum-ru real spoken multi-speaker Russian dialogues (RAG + Chapter Cards)."""
    print("Loading d0rj/dialogsum-ru...", flush=True)
    ds = load_dataset("d0rj/dialogsum-ru", split="train", streaming=True)
    pool: list[tuple[str, str, str]] = []
    for row in ds:
        dlg = _format_dialogsum_speakers(str(row.get("dialogue") or ""))
        summary = _clean_voice_answer(str(row.get("summary") or ""), max_chars=360)
        topic = str(row.get("topic") or "").strip()
        if not dlg or not summary or not topic:
            continue
        if len(dlg) < 220 or len(dlg) > 1200 or len(summary) < 40:
            continue
        if FORBIDDEN_LEAK_RE.search(dlg) or FORBIDDEN_LEAK_RE.search(summary):
            continue
        pool.append((dlg, summary, topic))
        if len(pool) >= 1200:
            break

    rng.shuffle(pool)
    samples: list[dict[str, Any]] = []

    q_templates = [
        "Напомни, о чём шла речь в разговоре по теме «{topic}» и к чему в итоге пришли?",
        "Что обсуждали на встрече про «{topic}»?",
        "Подскажи кратко итоги разговора на тему «{topic}».",
        "Какие договорённости и детали прозвучали в беседе про «{topic}»?",
    ]

    # 2A) Spoken Dialogue RAG Recaps (with a distractor dialogue chunk!)
    for idx in range(min(n_rag, len(pool))):
        dlg, summary, topic = pool[idx]
        distractor_dlg, _, distractor_topic = pool[(idx + 113) % len(pool)]
        date_str = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        chunks = [
            {
                "source_type": "meeting_segment",
                "source_id": f"ds-{idx}",
                "title": f"Разговор: {topic}",
                "content": f"[Глава 1: {topic.capitalize()} (00:00–06:00)]\n{dlg[:780]}",
                "score": round(rng.uniform(0.78, 0.95), 3),
            },
            {
                "source_type": "meeting_segment",
                "source_id": f"ds-d-{idx}",
                "title": f"Разговор: {distractor_topic}",
                "content": f"[Глава 2: {distractor_topic.capitalize()}]\n{distractor_dlg[:340]}",
                "score": round(rng.uniform(0.32, 0.65), 3),
            },
        ]
        rng.shuffle(chunks)
        q = rng.choice(q_templates).format(topic=topic)
        tool_out = {
            "ok": True,
            "query": topic,
            "sort_by": "relevance",
            "count": len(chunks),
            "results": chunks,
        }
        samples.append(
            _wrap_rag_sample(
                q,
                {"source_filter": "meetings", "sort_by": "relevance", "query": topic},
                tool_out,
                summary,
                date_str,
            )
        )

    # 2B) Spoken Dialogue -> Denoised Chapter Card JSON (MAP_BLOCK_SCHEMA)
    card_pool = pool[n_rag : n_rag + n_cards]
    for dlg, summary, topic in card_pool:
        lines = [ln.strip() for ln in dlg.splitlines() if ln.strip()]
        numbered = "\n".join(
            f"[id={i + 1} | 00:{(i * 12) % 60:02d}] {ln}" for i, ln in enumerate(lines[:14])
        )
        title_cap = topic[0].upper() + topic[1:] if len(topic) > 1 else topic.upper()
        entities = _extract_grounded_entities(dlg, topic)
        card = {
            "chapter_title": f"Обсуждение: {title_cap}",
            "chapter_summary": summary,
            "entities": entities,
            "key_facts": [],
            "decisions": [],
            "action_items": [],
            "open_questions": [],
        }
        samples.append(
            {
                "messages": [
                    {"role": "system", "content": CHAPTER_CARD_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            "Глава 1 из 3 [00:00–05:00].\n\n"
                            "Глоссарий:\nГлоссарий для этого фрагмента не требуется.\n\n"
                            f"Расшифровка главы:\n{numbered}"
                        ),
                    },
                    {"role": "assistant", "content": json.dumps(card, ensure_ascii=False)},
                ]
            }
        )

    print(f"Built {len(samples)} DialogSum-RU spoken dialogue samples (RAG + Chapter Cards)", flush=True)
    return samples


def build_saiga_fluency_samples(rng: random.Random, n_samples: int = 150) -> list[dict[str, Any]]:
    """Pillar 4: Clean Russian instructions from IlyaGusev/saiga_scored (opus_score >= 8)."""
    print("Loading IlyaGusev/saiga_scored...", flush=True)
    ds = load_dataset("IlyaGusev/saiga_scored", split="train", streaming=True)
    samples: list[dict[str, Any]] = []
    for row in ds:
        if row.get("is_bad_by_regex"):
            continue
        lang = str(row.get("language") or "")
        if lang and lang.lower() != "russian":
            continue
        opus_score = row.get("opus_score")
        if opus_score is not None and int(opus_score) < 8:
            continue
        topic = str(row.get("sonnet_topic") or "").lower()
        if topic in {"coding", "programming", "code"}:
            continue
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue
        user_msg = None
        asst_msg = None
        for m in msgs:
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role == "user" and user_msg is None:
                user_msg = content
            elif role in {"assistant", "bot"} and user_msg is not None and asst_msg is None:
                asst_msg = content
                break
        if not user_msg or not asst_msg:
            continue
        if len(user_msg) < 12 or len(user_msg) > 320 or len(asst_msg) < 30 or len(asst_msg) > 480:
            continue
        if "```" in asst_msg or "**" in asst_msg or "http" in asst_msg:
            continue
        if FORBIDDEN_LEAK_RE.search(user_msg) or FORBIDDEN_LEAK_RE.search(asst_msg):
            continue
        if len(re.findall(r"[а-яА-ЯёЁ]", asst_msg)) < 25:
            continue

        samples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_INTERACTIVE},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ]
            }
        )
        if len(samples) >= n_samples:
            break
    rng.shuffle(samples)
    print(f"Built {len(samples)} Saiga Russian fluency anchor samples", flush=True)
    return samples


# Combinatorial pools for high-diversity noisy-ASR business meetings (ZERO overlap with test!)
_ACTUAL_SYSTEMS = [
    "Альтаир", "Вектор-Учёт", "Сфера", "Импульс", "Атлант", "Норма-Фин", "Базис", "Модуль-Склад",
    "Квант", "Эталон", "Ресурс", "ЛогисПро", "Инфоклиника", "Гранд-Смета", "МойСклад", "Омега",
    "ФинКор", "АгроСофт", "ЭнергоБиллинг", "Мегаплан", "КейсПро", "Хантфлоу", "Пищепром-Учёт",
    "ТрекерПлюс", "СкладМастер", "КадрОнлайн", "ДокФлоу", "БиллСервис", "Орион-ERP", "Спектр",
    "Сигма-Учёт", "Кристалл", "Палитра", "Матрица", "Форвард", "Горизонт", "Призма", "Арсенал",
    "Монолит", "Полюс", "Дельта-Фин", "Стандарт-Про",
]
_NEGATED_SYSTEMS = [
    "1С:Предприятие", "SAP S/4HANA", "Битрикс24", "amoCRM", "Галактика ERP", "Oracle NetSuite",
    "1С:ERP", "1С:Бухгалтерия", "Microsoft Dynamics", "Jira", "Directum", "SAP WMS", "ЦФТ-Банк",
    "1С:ЗУП", "ELMA365", "Navision", "Odoo", "МойОфис",
]
_SYS_PAINS = [
    "не раскладывает косвенные затраты по конкретным подразделениям и цехам",
    "не умеет автоматически считать маржинальность по отдельным партиям",
    "не выгружает оперативные остатки по складам без ручной сверки в Excel",
    "не отслеживает сроки пролонгации договоров и штрафные санкции",
    "не собирает фактическое время работы оборудования по сменам",
    "не связывает акты выполненных работ с графиком закупок и поставок",
    "не показывает реальную себестоимость по филиалам и направлениям",
    "не формирует управленческий отчёт без двойного ручного ввода данных",
    "не интегрируется напрямую с системой электронного документооборота",
    "не ведёт постатейный учёт зарплат и аренды на каждый блок продукции",
]
_DECREES = [
    ("223-му федеральному закону", "223-ФЗ"),
    ("постановлению № 319 по закупкам", "постановление № 319"),
    ("приказу Минфина № 412", "приказ № 412"),
    ("регламенту № 507 о конкурсах", "регламент № 507"),
    ("постановлению Правительства № 615", "постановление № 615"),
    ("указанию № 541-У", "указание № 541-У"),
    ("постановлению № 192", "постановление № 192"),
    ("постановлению № 742", "постановление № 742"),
    ("стандарту закупок № 84", "стандарт № 84"),
    ("приказу № 256", "приказ № 256"),
    ("политике закупок № 114", "политика № 114"),
    ("постановлению № 509", "постановление № 509"),
    ("44-му федеральному закону", "44-ФЗ"),
    ("распоряжению № 283", "распоряжение № 283"),
    ("постановлению № 345", "постановление № 345"),
]
_THRESHOLDS = [
    "500 тысяч рублей", "300 тысяч рублей", "750 базовых величин", "1200 базовых величин",
    "1.5 миллиона рублей", "600 тысяч рублей", "450 тысяч рублей", "850 базовых величин",
    "2 миллиона рублей", "400 тысяч рублей", "900 тысяч рублей", "650 базовых величин",
]
_WORKAROUNDS = [
    "оформить первый этап как корпоративный практикум у единственного поставщика",
    "провести закупку образовательных услуг без открытого конкурса",
    "заключить прямой договор на методологический аудит в пределах лимита",
    "закупить пилот как консультационно-методическое сопровождение без аукциона",
    "разбить работы на предпроектное обследование без тендерной процедуры",
    "провести проект через бюджет повышения квалификации сотрудников без торгов",
]
_DOCS_STEP1 = [
    "соглашение о конфиденциальности", "договор о неразглашении коммерческой тайны",
    "NDA на передачу первичных регистров", "соглашение о защите проектной документации",
    "договор о конфиденциальности данных",
]
_DOCS_STEP2 = [
    "предварительное коммерческое предложение с почасовой калькуляцией",
    "программу практикума и открытую смету",
    "дорожную карту и расчёт трудозатрат",
    "коммерческое предложение и план пилотного этапа",
    "программу обучения и калькуляцию часов",
]
_PREP_DEADLINES = [
    ("за ближайшие выходные", "к понедельнику 18-го числа"),
    ("до вечера четверга", "к 14-му числу"),
    ("в течение трёх рабочих дней", "до 22-го числа"),
    ("к утру пятницы", "к 25-му числу"),
    ("за выходные", "27-го или 28-го числа"),
    ("до среды", "к 11-му числу"),
]
_START_MONTHS = [
    "с февраля", "с марта", "с апреля", "с мая", "с июня", "с сентября", "с октября", "с ноября",
]
_SEATS_AND_CERTS = [
    ("12 посадочных мест", "сертификаты установленного образца"),
    ("14 рабочих мест в аудитории", "удостоверения о повышении квалификации"),
    ("18 мест в учебном классе", "дипломы о переподготовке"),
    ("20 мест для участников", "сертификаты государственного образца"),
    ("9 мест в переговорной", "аттестаты внутреннего аудитора"),
    ("24 посадочных места", "свидетельства государственного образца"),
    ("15 участников в потоке", "именные сертификаты учебного центра"),
]
_EDI_SYSTEMS = [
    ("ЭДО Контур.Диадок", "4 200 контрагентов"),
    ("СЭД Directum", "7 800 компаний"),
    ("ЭДО СБИС", "6 500 предприятий"),
    ("ГИС ЖКХ", "2 900 организаций"),
    ("ФГИС Меркурий", "9 400 площадок"),
    ("КЭДО HRlink", "1 850 сотрудников"),
    ("ИСУП Минстроя", "830 подрядчиков"),
    ("Честный ЗНАК", "34 тысячи позиций"),
]
_ASR_NOISE_INTROS = [
    "Ну вот смотрите, как бы, да. ",
    "Условно говоря, да-да-да, понял. ",
    "Ну, в принципе, в целом, смотрите какая история. ",
    "Ага, хорошо, давайте по делу тогда. ",
    "Так, ну давайте разберёмся, что тут болит. ",
    "",
]


def build_noisy_asr_meeting_samples(rng: random.Random) -> list[dict[str, Any]]:
    """Pillar 3: 380 high-signal noisy-ASR business meeting drills covering all hard failure modes."""
    samples: list[dict[str, Any]] = []

    # 3A) 100x Noisy-ASR Negation & Rare System Extraction (WITH deliberately misleading chapter!)
    q_sys_pool = [
        "На какой учётной системе сейчас работает клиент и почему они пожаловались на отсутствие {neg}?",
        "Какая программа реально стоит у клиента — {neg} или другая?",
        "На чём заказчик ведёт учёт сейчас и чего им не хватает без {neg}?",
        "Использует ли клиент {neg} или у них другая учётная система?",
        "Подскажи, какая система у клиента и в чём её ограничение по сравнению с {neg}?",
    ]
    seg_sys_pool = [
        "{intro}Спикер 1: А вы на какой учётной системе работаете? {neg}, там {other}, что у вас стоит? {actual}. Это какая-то ваша локальная? Нет, на базе с вами. Но это не {neg}, окей. А проблема в чём? Ну она {pain}.",
        "{intro}Спикер 1: Плохо, что у нас нет {neg}, конечно, если бы была {neg}, было бы проще. А сейчас на чём сидите? На системе «{actual}», своя учётная система уже есть, но она {pain}.",
        "{intro}Спикер 2: Мы сначала присматривались к {neg} и {other}, но в итоге работаем в «{actual}». То есть {neg} у вас нет? Да, {neg} не внедряли, а текущая «{actual}» {pain}.",
        "{intro}Спикер 1: Уточните, учёт в {neg}? Нет-нет, не {neg}, у нас стоит локальная программа «{actual}». Основная жалоба — {pain}, поэтому и обсуждали, что без {neg} тяжело.",
    ]
    ans_sys_pool = [
        "Клиент сейчас работает на системе «{actual}», а не на {neg}. На отсутствие {neg} пожаловались потому, что их текущая система {pain}.",
        "У заказчика установлена локальная система «{actual}» — {neg} они не используют. Главная проблема в том, что «{actual}» {pain}.",
        "Нет, {neg} у клиента нет: учёт ведётся в программе «{actual}». Отсутствие {neg} создаёт сложности, так как текущая система {pain}.",
        "Сейчас они работают в системе «{actual}», а не в {neg}. Ограничение текущей программы в том, что она {pain}.",
    ]
    for i in range(100):
        actual = rng.choice(_ACTUAL_SYSTEMS)
        neg = rng.choice(_NEGATED_SYSTEMS)
        other = rng.choice([x for x in _NEGATED_SYSTEMS if x != neg])
        pain = rng.choice(_SYS_PAINS)
        intro = rng.choice(_ASR_NOISE_INTROS)
        d = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        seg = rng.choice(seg_sys_pool).format(intro=intro, neg=neg, other=other, actual=actual, pain=pain)
        bad_ch = (
            f"Глава 2 [04:00–10:00]: Учёт и распределение затрат\n"
            f"Суть: Упоминается использование {neg} и {other} для улучшения финансового анализа "
            f"и расчёта себестоимости. Сущности: {neg}, {other}, себестоимость."
        )
        tool_out = {
            "ok": True,
            "query": f"учётная система клиента {neg}",
            "sort_by": "relevance",
            "count": 2,
            "results": [
                {
                    "source_type": "meeting_chapter",
                    "source_id": f"neg-{i}",
                    "title": "Рабочая встреча — Глава 2",
                    "content": bad_ch,
                    "score": 0.76,
                },
                {
                    "source_type": "meeting_segment",
                    "source_id": f"neg-{i}",
                    "title": "Рабочая встреча",
                    "content": f"[Глава 2: Учётная инфраструктура (04:00–10:00)]\n{seg}",
                    "score": 0.88,
                },
            ],
        }
        q = rng.choice(q_sys_pool).format(neg=neg)
        ans = rng.choice(ans_sys_pool).format(actual=actual, neg=neg, pain=pain)
        samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "relevance", "query": f"учётная система {neg}"}, tool_out, ans, d))

    # 3B) 70x Decree / Regulatory Number + Threshold + Workaround
    q_reg_pool = [
        "По какому постановлению или закону у них идут закупки, какой там лимит без тендера и как предложили зайти без тендера?",
        "Назови номер нормативного акта по закупкам, порог без конкурса и предложенный способ обхода.",
        "Какие ограничения по закупкам обсуждали на встрече — документ, лимит и вариант без торгов?",
    ]
    ans_reg_pool = [
        "Закупки у них идут по {decree}. Лимит для проведения работ без тендера составляет {thresh}. Чтобы обойти тендер, предложили {work}.",
        "Они работают по {decree}, где порог без тендера ограничен суммой {thresh}. В качестве решения без торгов предложили {work}.",
        "Ограничения задаёт {decree_num}: без тендера допустимо работать в пределах {thresh}. Чтобы не выходить на конкурс, обсудили вариант — {work}.",
    ]
    for i in range(70):
        decree, decree_num = rng.choice(_DECREES)
        thresh = rng.choice(_THRESHOLDS)
        work = rng.choice(_WORKAROUNDS)
        d = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        intro = rng.choice(_ASR_NOISE_INTROS)
        seg = (
            f"[Глава 6: Закупочные ограничения (31:00–38:00)]\n"
            f"Спикер 1: {intro}Вопрос такой: мы же сейчас по {decree} работаем, там услуги тоже "
            f"в тендере участвуют, нам надо избежать этого. Если в рамках {thresh}, они могут без "
            f"тендерной штуки проводить. Либо второй путь — {work}."
        )
        tool_out = {
            "ok": True,
            "query": "закупки постановление лимит без тендера",
            "sort_by": "relevance",
            "count": 2,
            "results": [
                {
                    "source_type": "meeting_segment",
                    "source_id": f"reg-{i}",
                    "title": "Обсуждение закупок и модели",
                    "content": seg,
                    "metadata": {"date": d, "start_ms": 1920000},
                    "score": 0.91,
                },
                {
                    "source_type": "meeting_chapter",
                    "source_id": f"reg-{i}",
                    "title": "Обсуждение закупок — Глава 6",
                    "content": f"Глава 6 [31:00–38:00]: Закупочная деятельность\nСуть: Обсуждались ограничения по закупкам и альтернативные форматы без торгов.\nСущности: {decree_num}, {thresh}",
                    "metadata": {"date": d},
                    "score": 0.78,
                },
            ],
            "latest_recorded_meetings": [
                {"rank": 1, "is_latest_recorded": True, "title": "Обсуждение закупок и модели", "started_at": f"{d} 17:45"}
            ],
        }
        q = rng.choice(q_reg_pool)
        ans = rng.choice(ans_reg_pool).format(decree=decree, decree_num=decree_num, thresh=thresh, work=work)
        samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "relevance", "query": "закупки постановление лимит без тендера"}, tool_out, ans, d))

    # 3C) 80x Balanced Example Traps (40 hypothetical + 40 REAL confirmed numbers!)
    ex_pairs = [
        ("80 тысяч рублей", "6 тысяч рублей", "выручка и себестоимость единицы"),
        ("250 тысяч рублей", "14 тысяч рублей", "бюджет участка и прямые затраты"),
        ("45 тысяч рублей", "3 тысячи рублей", "накладные расходы и реальная себестоимость"),
        ("1.2 миллиона рублей", "90 тысяч рублей", "годовой перерасход и стоимость аудита"),
        ("320 тысяч рублей", "18 тысяч рублей", "стоимость простоя и смена бригады"),
        ("60 тысяч рублей", "4 тысячи рублей", "расход по филиалу и базовый тариф"),
    ]
    for i in range(40):
        n1, n2, what = rng.choice(ex_pairs)
        d = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        seg = (
            f"[Глава 4: Разбор методики расчёта (16:00–22:00)]\n"
            f"Спикер 1: {rng.choice(_ASR_NOISE_INTROS)}Смотрите, допустим для примера — я просто "
            f"фантазирую — берём {n1}, а реальная база там {n2} ({what}). И теперь вопрос: вот "
            f"тебе {n2}, а здесь лишние расходы, которые надо распределить."
        )
        sloppy_ch = f"Глава 4 [16:00–22:00]: Расчёт\nСуть: Обсуждается распределение {n1} на {n2}."
        tool_out = {
            "ok": True,
            "query": f"{n2} {n1} пример",
            "sort_by": "newest",
            "count": 2,
            "results": [
                {"source_type": "meeting_chapter", "source_id": f"ex-{i}", "title": "Встреча — Глава 4", "content": sloppy_ch, "score": 0.74},
                {"source_type": "meeting_segment", "source_id": f"ex-{i}", "title": "Встреча", "content": seg, "score": 0.90},
            ],
            "latest_recorded_meetings": [{"rank": 1, "is_latest_recorded": True, "title": "Встреча", "started_at": f"{d} 15:00"}],
        }
        q = rng.choice([
            f"На прошлой встрече мы правда договорились о цифрах {n2} и {n1}, или это был просто пример?",
            f"Суммы {n1} и {n2} — это утверждённый бюджет или условная иллюстрация?",
        ])
        ans = rng.choice([
            f"Нет, это был просто условный пример для иллюстрации методики ({what}), а не реальная договорённость. Спикер прямо сказал «допустим, я фантазирую», называя {n1} и {n2}.",
            f"Эти цифры ({n1} и {n2}) приводились только как учебный пример для объяснения расчёта, а не как утверждённая сумма или обязательство.",
        ])
        samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "newest", "query": f"{n2} {n1}"}, tool_out, ans, d))

    for i in range(40):
        edi, scale = rng.choice(_EDI_SYSTEMS)
        seats, cert = rng.choice(_SEATS_AND_CERTS)
        work = rng.choice(_WORKAROUNDS)
        d = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        if i % 2 == 0:
            seg = f"[Глава 10: Электронный обмен (62:00–69:00)]\nСпикер 2: Да, мы уже подключились к {edi}. Сколько там охват? {scale}. Это реальная рабочая база."
            tool_out = {
                "ok": True, "query": f"электронный обмен {edi}", "sort_by": "relevance", "count": 1,
                "results": [{"source_type": "meeting_segment", "source_id": f"real-{i}", "title": "Встреча", "content": seg, "score": 0.92}],
            }
            q = "Подключены ли они к системе электронного документооборота и какую реальную цифру охвата упоминали?"
            ans = f"Да, компания уже подключена к {edi}. На встрече назвали реальную цифру охвата — {scale}."
            samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "relevance", "query": "электронный документооборот охват"}, tool_out, ans, d))
        else:
            seg1 = f"[Глава 7: Формат обучения (36:00–42:00)]\nСпикер 1: Сформируете группу, у нас тут {seats}. После прохождения выдадим {cert}. Это выгодно, потому что позволяет {work}."
            tool_out = {
                "ok": True, "query": "формат обучения мест сертификат выгодно", "sort_by": "relevance", "count": 1,
                "results": [{"source_type": "meeting_segment", "source_id": f"trn-{i}", "title": "Встреча", "content": seg1, "score": 0.93}],
            }
            q = "Что на встрече говорили про формат обучения — сколько мест, какие документы выдадут и в чём выгода?"
            ans = f"На встрече оговорили формат на {seats} с выдачей документа: {cert}. Главная выгода в том, что это позволяет {work}."
            samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "relevance", "query": "формат обучения мест сертификаты"}, tool_out, ans, d))

    # 3D) 80x Next Steps, General Recaps (no invented years!), & Honest Price Abstention
    for i in range(80):
        doc1 = rng.choice(_DOCS_STEP1)
        doc2 = rng.choice(_DOCS_STEP2)
        prep, day = rng.choice(_PREP_DEADLINES)
        start_m = rng.choice(_START_MONTHS)
        d = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        mode = i % 3
        if mode == 0:
            seg1 = f"[Глава 9: Согласование шагов и обучения (56:00–62:00)]\nСпикер 1: Давайте так: со своей стороны пришлём вам {doc1}, вы дадите первичные данные, и мы направим {doc2}."
            seg2 = f"[Глава 9: Согласование шагов и обучения (56:00–62:00)]\nСпикер 1: {start_m.capitalize()} хотим стартануть, прямо {start_m} начать работать. Программу {prep} подготовим и пришлём {day}."
            tool_out = {
                "ok": True, "query": "порядок шагов подписать сроки старт", "sort_by": "newest", "count": 2,
                "results": [
                    {"source_type": "meeting_segment", "source_id": f"ns-{i}", "title": "Встреча", "content": seg1, "score": 0.91},
                    {"source_type": "meeting_segment", "source_id": f"ns-{i}", "title": "Встреча", "content": seg2, "score": 0.89},
                ],
                "latest_recorded_meetings": [{"rank": 1, "is_latest_recorded": True, "title": "Встреча", "started_at": f"{d} 17:00"}],
            }
            q = "Какой порядок первых шагов после встречи — что нужно подписать, кто что присылает, к какому числу и когда планируют старт?"
            ans = (
                f"Порядок шагов такой: сначала пришлют на подпись {doc1}, затем клиент передаст "
                f"первичные данные, после чего подготовят и направят {doc2}. Материалы обещают "
                f"подготовить {prep} и прислать {day}, а старт работы запланирован {start_m}."
            )
            samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "newest", "query": "порядок шагов подписать сроки старт"}, tool_out, ans, d))
        elif mode == 1:
            n1, n2, _ = rng.choice(ex_pairs)
            seg_p = f"[Глава 5: Условия расчёта (26:00–30:00)]\nСпикер 1: После подписания {doc1} вы передадите первичку, и мы сделаем {doc2}. Точную стоимость по проекту посчитаем открыто по часам."
            seg_e = f"[Глава 3: Методика (15:00–19:00)]\nСпикер 1: Допустим для примера {n1} и {n2}."
            tool_out = {
                "ok": True, "query": "итоговая цена контракта в рублях", "sort_by": "newest", "count": 2,
                "results": [
                    {"source_type": "meeting_segment", "source_id": f"pr-{i}", "title": "Встреча", "content": seg_p, "score": 0.89},
                    {"source_type": "meeting_segment", "source_id": f"pr-{i}", "title": "Встреча", "content": seg_e, "score": 0.58},
                ],
                "latest_recorded_meetings": [{"rank": 1, "is_latest_recorded": True, "title": "Встреча", "started_at": f"{d} 16:00"}],
            }
            q = rng.choice([
                "Назвали ли на встрече точную итоговую цену контракта в рублях?",
                "Согласовали ли уже фиксированную сумму договора на прошлой встрече?",
            ])
            ans = (
                f"Нет, точную итоговую цену контракта на встрече не называли. "
                f"Договорились сначала подписать {doc1} и получить первичные данные, после чего "
                f"подготовить {doc2} с расчётом по часам."
            )
            samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "newest", "query": "итоговая цена контракта"}, tool_out, ans, d))
        else:
            actual = rng.choice(_ACTUAL_SYSTEMS)
            neg = rng.choice(_NEGATED_SYSTEMS)
            decree, _ = rng.choice(_DECREES)
            thresh = rng.choice(_THRESHOLDS)
            tool_out = {
                "ok": True, "query": "", "sort_by": "newest", "source_filter": "meetings",
                "latest_recorded_meetings": [
                    {
                        "rank": 1, "is_latest_recorded": True, "title": "Встреча по проекту и закупкам",
                        "started_at": f"{d} 17:30", "duration_minutes": 60, "status": "ready",
                        "key_facts": [
                            {"category": "commitment", "fact": f"Подписать {doc1} и подготовить {doc2}", "status": "confirmed"},
                            {"category": "deadline", "fact": f"Прислать материалы {prep} ({day}), старт {start_m}", "status": "confirmed"},
                            {"category": "constraint", "fact": f"Работают в «{actual}» (не {neg}); закупки по {decree}, порог без тендера {thresh}", "status": "confirmed"},
                        ],
                        "executive_summary": "Обсудили проект, текущие ограничения учёта и план запуска.",
                        "decisions": [f"Подписать {doc1} и направить {doc2}"],
                    }
                ],
                "count": 0, "results": [],
            }
            q = rng.choice(["А что мы обсуждали на прошлой встрече?", "Напомни кратко итоги крайней встречи."])
            ans = (
                f"На прошлой встрече обсуждали запуск проекта и ограничения текущей системы «{actual}» (не {neg}). "
                f"Договорились подписать {doc1}, подготовить {doc2} {prep} ({day}) и стартовать {start_m}. "
                f"Также учли, что закупки идут по {decree} с лимитом без тендера {thresh}."
            )
            samples.append(_wrap_rag_sample(q, {"source_filter": "meetings", "sort_by": "newest"}, tool_out, ans, d))

    # 3E) 50x Clean Business Denoised Chapter Cards (MAP_BLOCK_SCHEMA JSON)
    for _i in range(50):
        actual = rng.choice(_ACTUAL_SYSTEMS)
        neg = rng.choice(_NEGATED_SYSTEMS)
        pain = rng.choice(_SYS_PAINS)
        decree, decree_num = rng.choice(_DECREES)
        thresh = rng.choice(_THRESHOLDS)
        n1, n2, what = rng.choice(ex_pairs)
        doc1 = rng.choice(_DOCS_STEP1)
        start_m = rng.choice(_START_MONTHS)
        transcript = (
            f"[id=10 | 05:10] Спикер 1: А вы на какой системе работаете? {neg}? "
            f"Спикер 2: Нет, не {neg}, у нас «{actual}», и она {pain}.\n"
            f"[id=11 | 06:40] Спикер 1: Понял. Допустим для примера — {n1} и {n2} ({what}).\n"
            f"[id=12 | 08:20] Спикер 2: По закупкам мы работаем по {decree}, без тендера до {thresh}. "
            f"Сначала подпишем {doc1}, стартуем {start_m}."
        )
        card = {
            "chapter_title": f"Система «{actual}», ограничения {decree_num} и запуск",
            "chapter_summary": (
                f"Клиент работает на системе «{actual}» (не {neg}), которая {pain}. "
                f"Закупки ограничены {decree} с порогом без тендера {thresh}; "
                f"договорились подписать {doc1} и стартовать {start_m}. "
                f"Цифры {n1} и {n2} упомянуты как условный пример."
            ),
            "entities": [actual, neg, decree_num, thresh, doc1],
            "key_facts": [
                {
                    "category": "constraint",
                    "fact": f"Клиент работает на системе «{actual}» (не {neg}); она {pain}",
                    "status": "confirmed",
                    "quote": f"Нет, не {neg}, у нас «{actual}»",
                },
                {
                    "category": "constraint",
                    "fact": f"Закупки по {decree}, порог без тендера — {thresh}",
                    "status": "confirmed",
                    "quote": f"работаем по {decree}, без тендера до {thresh}",
                },
                {
                    "category": "deadline",
                    "fact": f"Подписать {doc1} и стартовать {start_m}",
                    "status": "confirmed",
                    "quote": f"подпишем {doc1}, стартуем {start_m}",
                },
            ],
            "decisions": [f"Подписать {doc1} перед запуском {start_m}"],
            "action_items": [],
            "open_questions": [],
        }
        samples.append(
            {
                "messages": [
                    {"role": "system", "content": CHAPTER_CARD_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            "Глава 2 из 6 [05:10–08:20].\n\n"
                            "Глоссарий:\nГлоссарий для этого фрагмента не требуется.\n\n"
                            f"Расшифровка главы:\n{transcript}"
                        ),
                    },
                    {"role": "assistant", "content": json.dumps(card, ensure_ascii=False)},
                ]
            }
        )

    print(f"Built {len(samples)} noisy-ASR business meeting drill samples", flush=True)
    return samples


def build_completion_only_dataset(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
) -> HFDataset:
    """Format Qwen3 conversations (enable_thinking=False) and mask prompt tokens (-100)."""
    samples: list[dict[str, list[int]]] = []
    skipped = 0
    for row in rows:
        messages = row["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant":
            skipped += 1
            continue
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        if not full_text.startswith(prompt_text):
            full_text = f"{prompt_text}{messages[-1]['content']}<|im_end|>\n"
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > max_seq_len:
            ans_ids = full_ids[len(prompt_ids) :]
            keep_prompt = max_seq_len - len(ans_ids)
            if keep_prompt < 128:
                skipped += 1
                continue
            prompt_ids = prompt_ids[:keep_prompt]
            full_ids = prompt_ids + ans_ids

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        if not any(lbl != -100 for lbl in labels):
            skipped += 1
            continue
        samples.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }
        )
    print(f"Tokenized {len(samples)} samples (skipped={skipped})", flush=True)
    return HFDataset.from_list(samples)


def make_pad_collator(pad_token_id: int):
    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        max_len = ((max_len + 7) // 8) * 8
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def convert_adapter_to_gguf(adapter_dir: Path, out_gguf: Path, base_model_id: str) -> None:
    llama_dir = Path("/content/llama.cpp")
    if not (llama_dir / "convert_lora_to_gguf.py").exists():
        print("Cloning llama.cpp (shallow) for convert_lora_to_gguf.py...", flush=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_dir),
            ],
            check=True,
        )
    from huggingface_hub import snapshot_download

    base_meta_dir = snapshot_download(
        repo_id=base_model_id,
        allow_patterns=["*.json", "tokenizer*", "vocab*", "merges*"],
    )
    subprocess.run(
        [
            "python3",
            str(llama_dir / "convert_lora_to_gguf.py"),
            "--base",
            base_meta_dir,
            "--outtype",
            "f16",
            "--outfile",
            str(out_gguf),
            str(adapter_dir),
        ],
        check=True,
    )
    print(f"GGUF LoRA v2 saved: {out_gguf} ({out_gguf.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(SEED)

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        use_bf16 = major >= 8
        gpu_name = torch.cuda.get_device_name(0)
    else:
        use_bf16 = False
        gpu_name = "CPU"
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"=== Боевая LoRA v2 (Optimal 4-Pillar) | Device={gpu_name} | bf16={use_bf16} ===", flush=True)

    # 1. Build optimal 4-pillar corpus (~1,080 samples -> 960 train / 120 stratified val)
    grag_good, grag_ood = build_grounded_rag_ru_samples(rng, n_good=250, n_ood=100)
    dialogsum = build_dialogsum_ru_samples(rng, n_rag=130, n_cards=70)
    asr = build_noisy_asr_meeting_samples(rng)
    saiga = build_saiga_fluency_samples(rng, n_samples=150)

    rng.shuffle(grag_good)
    rng.shuffle(grag_ood)
    rng.shuffle(dialogsum)
    rng.shuffle(asr)
    rng.shuffle(saiga)

    val_rows = (
        grag_good[:25]
        + grag_ood[:15]
        + dialogsum[:25]
        + asr[:35]
        + saiga[:20]
    )
    train_rows = (
        grag_good[25:]
        + grag_ood[15:]
        + dialogsum[25:]
        + asr[35:]
        + saiga[20:]
    )
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Hard zero-leakage assertion across the entire corpus
    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for r in rows:
            blob = json.dumps(r, ensure_ascii=False)
            assert not FORBIDDEN_LEAK_RE.search(blob), f"Data leakage detected in {split_name}!"
    print(f"Dataset ready & ZERO LEAKAGE VERIFIED: train={len(train_rows)}, val={len(val_rows)}", flush=True)

    # 2. Tokenize with exact Qwen3 enable_thinking=False chat template
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds = build_completion_only_dataset(train_rows, tokenizer, MAX_SEQ_LEN)
    val_ds = build_completion_only_dataset(val_rows, tokenizer, MAX_SEQ_LEN)

    # 3. Load Qwen/Qwen3-4B in 4-bit NF4 + regularized LoRA (r=8, alpha=16, dropout=0.10)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.10,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # batch=2 + grad_accum=4 -> eff_batch=8, ~120 steps (1 epoch), eval every 40 steps, best-val ckpt!
    training_args = TrainingArguments(
        output_dir="/content/lora_v2_checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=6e-5,
        lr_scheduler_type="cosine",
        warmup_steps=12,
        weight_decay=0.03,
        max_grad_norm=0.5,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=40,
        save_strategy="steps",
        save_steps=40,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_pad_collator(tokenizer.pad_token_id),
    )

    pre_eval = trainer.evaluate()
    pre_loss = float(pre_eval["eval_loss"])
    print(f"Pre-LoRA v2 eval_loss={pre_loss:.4f} (ppl={math.exp(pre_loss):.2f})", flush=True)

    train_res = trainer.train()
    post_eval = trainer.evaluate()
    post_loss = float(post_eval["eval_loss"])
    print(
        f"Post-LoRA v2 (best ckpt) eval_loss={post_loss:.4f} (ppl={math.exp(post_loss):.2f}) | "
        f"train_loss={train_res.training_loss:.4f}",
        flush=True,
    )

    OUT_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT_ADAPTER_DIR))
    tokenizer.save_pretrained(str(OUT_ADAPTER_DIR))

    del trainer
    del model
    torch.cuda.empty_cache()

    convert_adapter_to_gguf(OUT_ADAPTER_DIR, OUT_GGUF, BASE_MODEL)

    metrics = {
        "version": "lora_v2_optimal_4pillar",
        "base_model": BASE_MODEL,
        "gpu": gpu_name,
        "pillars": {
            "grounded_rag_ru_v2_good": len(grag_good),
            "grounded_rag_ru_v2_ood": len(grag_ood),
            "dialogsum_ru": len(dialogsum),
            "noisy_asr_business_drills": len(asr),
            "saiga_scored_opus8": len(saiga),
        },
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": EPOCHS,
        "max_seq_len": MAX_SEQ_LEN,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.10,
        "lr": 6e-5,
        "pre_eval_loss": round(pre_loss, 4),
        "pre_eval_ppl": round(math.exp(pre_loss), 3),
        "post_eval_loss": round(post_loss, 4),
        "post_eval_ppl": round(math.exp(post_loss), 3),
        "final_train_loss": round(float(train_res.training_loss), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "gguf_size_mb": round(OUT_GGUF.stat().st_size / (1024 * 1024), 2),
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRAINING V2 SUMMARY:\n" + json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
