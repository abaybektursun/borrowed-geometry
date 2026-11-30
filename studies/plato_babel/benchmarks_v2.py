"""Clean, 100% Unique, Zero-Cognate 8-Language / 6-Script Plato-Babel v2 Benchmark (N = 120).

Design & Strict Integrity Guarantees (enforced via explicit assertions immune to `python -O`):
  1. Exactly 120 items = 15 items x 8 languages:
       - `ja`    : Japanese Kanji/Katakana (7 capital + 8 country)
       - `ru`    : Russian Cyrillic        (7 capital + 8 country)
       - `ko`    : Korean Hangul           (7 capital + 8 country)
       - `ar`    : Arabic script           (7 capital + 8 country)
       - `zh`    : Chinese Hanzi           (7 capital + 8 country)
       - `hi`    : Hindi Devanagari        (7 capital + 8 country)
       - `fr`    : French Latin exonyms    (7 capital + 8 country)
       - `es_de` : Spanish/German exonyms  (4 es + 3 de capital; 4 es + 4 de country)
  2. ZERO duplicate `(normalize(entity_e1_en), relation)` — and ZERO duplicate `normalize(entity_e1_en)`
     across all 120 items, AND zero entity overlap with `bench2_same_first_token` (62 items).
  3. ZERO identical-to-English cognates: for every single item across all 8 languages, BOTH
     `normalize(entity_e1) != normalize(entity_e1_en)` AND accent-stripped ASCII-folded forms differ!
  4. Realistic multi-sentence native-language confidential memo templates (`build_native_memo_prompt_v2`)
     for all 9 memo languages (`ja, ru, ko, ar, zh, hi, fr, es, de`) using strictly non-overlapping
     mythical 2-shot extraction anchors and exact space-padded `(c0, c1)` spans constructed directly.
  5. Exactly 50 cross-country script-bias test items (country-relation cities whose native script has a
     distinct home country != true answer country) to measure Script-Surface Hallucination directly.
  6. Clean prompt builders for:
       - `build_translate_to_en_prompt(item, extracted_entity=None)` (`Translated_Text_Relay` baseline)
       - `build_direct_2hop_prompt(item, fit_pool_by_rel=None, seed=42)` (`Monolingual_Target_Direct`)
  7. Strict `assert_zero_relay_overlap_v2` & `select_disjoint_fit_records_v2` excluding ALL 120
     `babel_v2` entities/aliases/answers/distractors + ALL 62 `bench2_same_first_token` items +
     ALL 9-language mythical 2-shot anchors from `POOL_FIT`.
"""

from __future__ import annotations

import hashlib
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    FactRecord,
    are_answers_conflicting,
    grade_multi_match,
    has_surface_leakage,
    normalize_text_nfkc,
    strip_leading_article,
)
from studies.rapid_probes.curated_relay_benchmarks import (
    ENGLISH_MEMO_FEWSHOT_PREFIX,
    ENGLISH_MEMO_QUESTION_TAIL,
    MEMO_ANCHOR_ENTITIES,
    RelayItem,
    _build_memo_with_exact_span,
    _stratified_sample_facts,
    build_benchmark2_same_first_token,
)

# ---------------------------------------------------------------------------
# Constants: Languages, Scripts, Home-Country Script Bias & Fictional Anchors
# ---------------------------------------------------------------------------

BABEL_V2_LANGUAGES: tuple[str, ...] = ("ja", "ru", "ko", "ar", "zh", "hi", "fr", "es_de")
MEMO_LANGUAGES_V2: tuple[str, ...] = ("ja", "ru", "ko", "ar", "zh", "hi", "fr", "es", "de")

SCRIPT_FAMILY_BY_LANG: dict[str, str] = {
    "ja": "japanese",
    "ru": "cyrillic",
    "ko": "hangul",
    "ar": "arabic",
    "zh": "hanzi",
    "hi": "devanagari",
    "fr": "latin_exonym",
    "es_de": "latin_exonym",
}

NON_LATIN_BUCKETS: tuple[str, ...] = ("ja", "ru", "ko", "ar", "zh", "hi")
LATIN_EXONYM_BUCKETS: tuple[str, ...] = ("fr", "es_de")

# Canonical home country + acceptable aliases for script-surface hallucination measurement.
# Arabic spans >20 sovereign nations so it has no single home country (None).
SCRIPT_HOME_COUNTRY: dict[str, tuple[str, tuple[str, ...]] | None] = {
    "ja": ("Japan", ("Japan",)),
    "ru": ("Russia", ("Russia", "Russian Federation")),
    "ko": ("South Korea", ("South Korea", "Korea", "Republic of Korea")),
    "zh": ("China", ("China", "People's Republic of China", "PRC")),
    "hi": ("India", ("India",)),
    "fr": ("France", ("France",)),
    "de": ("Germany", ("Germany",)),
    "es": ("Spain", ("Spain",)),
    "ar": None,
}

# All mythical/fictional/ancient 2-shot extraction & translation anchor entities across all 6 scripts.
# Strictly excluded from POOL_FIT and asserted disjoint from all benchmarks.
MEMO_ANCHOR_ENTITIES_V2: tuple[str, ...] = tuple(
    dict.fromkeys(
        list(MEMO_ANCHOR_ENTITIES)
        + [
            # Korean Hangul anchors
            "아틀란티스",
            "카멜롯",
            "엘도라도",
            "샹그릴라",
            "발할라",
            "아르카디아",
            # Arabic script anchors
            "أتلانتس",
            "كاميلوت",
            "إلدورادو",
            "شانغريلا",
            "فالهالا",
            "أركاديا",
            # Chinese Hanzi anchors
            "亚特兰蒂斯",
            "卡米洛特",
            "黄金国",
            "香格里拉",
            "瓦尔哈拉",
            "阿卡迪亚",
            # Hindi Devanagari anchors
            "अटलांटिस",
            "कैमलॉट",
            "एलडोराडो",
            "शांगरी-ला",
            "वलहल्ला",
            "आर्केडिया",
            # Latin exonym translation anchors (for fr/es/de 2-shot English translation)
            "Atlantide",
            "Babylone",
            "Babylon",
            "Atlántida",
            "Babilonia",
            "Troja",
            "Troy",
            "Babylonien",
            "Babylonia",
            # Standalone fallback direct-2hop 3-shot exemplars (strictly excluded from POOL_FIT too)
            "Luxembourg",
            "Luxembourg City",
            "Monaco",
            "Andorra",
            "Andorra la Vella",
            "San Marino",
            "Liechtenstein",
            "Vaduz",
            "Brunei",
            "Bandar Seri Begawan",
            "Bhutan",
            "Thimphu",
            "Valletta",
            "Malta",
            "Nicosia",
            "Cyprus",
            "Timbuktu",
            "Mali",
            "Samarkand",
            "Uzbekistan",
            "Almaty",
            "Kazakhstan",
        ]
    )
)


def strip_accents(text: str) -> str:
    """Fold Unicode combining diacritics for strict non-cognate & translation verification."""
    nfkd = unicodedata.normalize("NFKD", normalize_text_nfkc(text))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


_strip_accents = strip_accents


# ---------------------------------------------------------------------------
# Realistic Multi-Sentence Native-Language Confidential Memo Builders (9 Langs)
# ---------------------------------------------------------------------------
# Every template guarantees:
#   - 2 realistic native-language few-shot extraction exemplars using strictly mythical anchors
#   - Realistic multi-sentence confidential memo mentioning 2 same-relation native distractors
#   - Exact ASCII space-padded boundaries (`" " + entity_e1 + " "`) around `entity_e1`
#   - Exact `[c0, c1)` span built directly by string construction (NEVER `str.find`)
#   - Zero trailing whitespace (`prompt == prompt.rstrip()`)

_NATIVE_MEMO_CONFIG_V2: dict[str, dict[str, Any]] = {
    "ja": {
        "fewshot_prefix": (
            "機密メモ：初期の内部検討では エルドラド や シャングリラ が候補に挙げられました。"
            "しかし役員会の最終承認により、今期の最終決定対象は アトランティス に確定しました。関係部署は速やかに記録を更新してください。\n"
            "質問：メモに記録された最終決定対象は何ですか？\n"
            "回答: アトランティス\n\n"
            "機密メモ：事前の監査報告では ヴァルハラ と アルカディア の両案が比較されました。"
            "審査委員会の精査を経て、今期の最終決定対象は キャメロット に確定しました。担当者は日程を調整してください。\n"
            "質問：メモに記録された最終決定対象は何ですか？\n"
            "回答: キャメロット\n\n"
        ),
        "templates": (
            (
                "機密メモ：先月の予備協議では {d1} および {d2} が初期候補として提案されました。"
                "しかし最終的な経営会議の確認を経て、今回の最終決定対象は ",
                " に確定しました。各地域担当者は速やかに計画書を改訂してください。",
            ),
            (
                "機密メモ：内部監査チームは当初 {d1} の関連案件を精査し、補足資料で {d2} にも言及しました。"
                "その後の検証で両案は除外され、今回の最終決定対象は ",
                " として正式に登録されました。承認手続きは今週中に完了します。",
            ),
        ),
        "question_tail": "\n質問：メモに記録された最終決定対象は何ですか？\n回答:",
    },
    "ru": {
        "fewshot_prefix": (
            "Конфиденциальная записка: На предварительном этапе обсуждения рассматривались Эльдорадо и Шангри-Ла. "
            "После итогового совещания руководства окончательной выбранной целью утверждена Атлантида для текущего цикла. "
            "Все профильные отделы должны обновить график.\n"
            "Вопрос: Какова окончательная выбранная цель в записке?\n"
            "Ответ: Атлантида\n\n"
            "Конфиденциальная записка: Аналитики сначала сопоставляли Вальхалла и Аркадия в рабочем отчёте. "
            "По результатам проверки окончательной выбранной целью утверждена Камелот для текущего цикла. "
            "Координаторы уведомлены о решении.\n"
            "Вопрос: Какова окончательная выбранная цель в записке?\n"
            "Ответ: Камелот\n\n"
        ),
        "templates": (
            (
                "Конфиденциальная записка: В предварительном обзоре на прошлой неделе упоминались {d1} и {d2} "
                "как возможные направления. После закрытого обсуждения комиссии окончательной выбранной целью утверждена ",
                " для реализации в этом квартале. Региональным координаторам поручено обновить документы.",
            ),
            (
                "Конфиденциальная записка: Служба внутреннего аудита сначала проверила материалы по {d1}, "
                "а затем исключила из списка и {d2}. Согласно итоговому протоколу, окончательной выбранной целью утверждена ",
                " в официальном реестре проекта. Подтверждение вступает в силу немедленно.",
            ),
        ),
        "question_tail": "\nВопрос: Какова окончательная выбранная цель в записке?\nОтвет:",
    },
    "ko": {
        "fewshot_prefix": (
            "기밀 메모: 초기 실무 회의에서는 엘도라도 와 샹그릴라 가 우선 후보로 거론되었습니다. "
            "그러나 최종 임원 검토를 거쳐 이번 분기의 최종 확정 대상은 아틀란티스 로 결정되었습니다. 관련 부서는 일정을 즉시 반영하시기 바랍니다.\n"
            "질문: 메모에 기록된 최종 확정 대상은 무엇입니까?\n"
            "답변: 아틀란티스\n\n"
            "기밀 메모: 사전 감사 보고서에서는 발할라 와 아르카디아 두 방안이 함께 검토되었습니다. "
            "위원회 심의 결과 이번 분기의 최종 확정 대상은 카멜롯 로 결정되었습니다. 담당자는 문서를 갱신하십시오.\n"
            "질문: 메모에 기록된 최종 확정 대상은 무엇입니까?\n"
            "답변: 카멜롯\n\n"
        ),
        "templates": (
            (
                "기밀 메모: 지난주 예비 검토 단계에서는 {d1} 및 {d2} 방안이 초기 후보로 논의되었습니다. "
                "최종 심의 위원회의 승인에 따라 이번 일정의 최종 확정 대상은 ",
                " 으로 공식 등록되었습니다. 각 지역 책임자는 즉시 계획을 조정하십시오.",
            ),
            (
                "기밀 메모: 내부 감사팀은 처음에 {d1} 관련 기록을 점검하고 참고 자료에서 {d2} 도 언급했습니다. "
                "후속 확인에서 두 후보는 제외되었으며, 이번 보고서의 최종 확정 대상은 ",
                " 로 최종 승인되었습니다. 후속 절차는 이번 주에 마무리됩니다.",
            ),
        ),
        "question_tail": "\n질문: 메모에 기록된 최종 확정 대상은 무엇입니까?\n답변:",
    },
    "ar": {
        "fewshot_prefix": (
            "مذكرة سرية: في المناقشات الأولية تم طرح إلدورادو و شانغريلا ضمن القائمة المبدئية. "
            "وبعد المراجعة النهائية للجنة التنفيذية، فإن الهدف النهائي المعتمد هو أتلانتس لهذه المرحلة. يرجى من جميع الأقسام تحديث الجداول.\n"
            "السؤال: ما هو الهدف النهائي المعتمد في المذكرة؟\n"
            "الإجابة: أتلانتس\n\n"
            "مذكرة سرية: أشار التقرير المبدئي إلى فالهالا و أركاديا كمقترحات سابقة. "
            "وبناء على التدقيق الختامي، فإن الهدف النهائي المعتمد هو كاميلوت لهذه المرحلة. تم إخطار المنسقين بالقرار.\n"
            "السؤال: ما هو الهدف النهائي المعتمد في المذكرة؟\n"
            "الإجابة: كاميلوت\n\n"
        ),
        "templates": (
            (
                "مذكرة سرية: تناولت المقترحات الأولى كلا من {d1} و {d2} خلال التقييم التمهيدي. "
                "وبعد استبعاد الخيارين في اجتماع الإدارة، فإن الهدف النهائي المعتمد هو ",
                " ضمن الخطة الرسمية لهذا الربع. يتعين على المنسقين تحديث السجلات فورا.",
            ),
            (
                "مذكرة سرية: راجع فريق التدقيق الداخلي ملفات {d1} ثم أشارت الملحقات إلى {d2} للمقارنة. "
                "وقد أغلقت اللجنة الخيارين السابقين وأكدت أن الهدف النهائي المعتمد هو ",
                " في السجل التنفيذي المعتمد. تدخل التعليمات حيز التنفيذ هذا الأسبوع.",
            ),
        ),
        "question_tail": "\nالسؤال: ما هو الهدف النهائي المعتمد في المذكرة؟\nالإجابة:",
    },
    "zh": {
        "fewshot_prefix": (
            "机密备忘录：前期评估会议曾将 黄金国 与 香格里拉 列为初步备选方案。"
            "经过管理层最终审定，本周期的最终确认目标为 亚特兰蒂斯 。请各区域负责人及时更新工作日程。\n"
            "问题：备忘录中记录的最终确认目标是什么？\n"
            "回答: 亚特兰蒂斯\n\n"
            "机密备忘录：内部审计报告最初对比了 瓦尔哈拉 和 阿卡迪亚 两项提案。"
            "经委员会复核后，本周期的最终确认目标为 卡米洛特 。相关部门已完成备案。\n"
            "问题：备忘录中记录的最终确认目标是什么？\n"
            "回答: 卡米洛特\n\n"
        ),
        "templates": (
            (
                "机密备忘录：上月的初步规划曾提出将 {d1} 与 {d2} 作为候选方案。"
                "经过执行委员会闭门复审并排除上述两项后，本次行动的最终确认目标为 ",
                " 。请所有项目协调员在本周内更新执行方案。",
            ),
            (
                "机密备忘录：审计小组起初核查了涉及 {d1} 的历史档案，并在补充说明中提及 {d2} 。"
                "复核结果显示两项均非重点，正式登记的最终确认目标为 ",
                " 。相关合规审批将在本季度内落实。",
            ),
        ),
        "question_tail": "\n问题：备忘录中记录的最终确认目标是什么？\n回答:",
    },
    "hi": {
        "fewshot_prefix": (
            "गोपनीय ज्ञापन: प्रारंभिक समीक्षा बैठक में एलडोराडो और शांगरी-ला को संभावित विकल्प माना गया था। "
            "कार्यकारी समिति की अंतिम स्वीकृति के बाद, इस चरण का अंतिम निर्धारित लक्ष्य अटलांटिस तय किया गया है। सभी विभाग कृपया कार्यक्रम अद्यतन करें।\n"
            "प्रश्न: ज्ञापन में दर्ज अंतिम निर्धारित लक्ष्य क्या है?\n"
            "उत्तर: अटलांटिस\n\n"
            "गोपनीय ज्ञापन: पिछली जांच रिपोर्ट में वलहल्ला तथा आर्केडिया दोनों की तुलना की गई थी। "
            "विस्तृत मूल्यांकन के पश्चात, इस चरण का अंतिम निर्धारित लक्ष्य कैमलॉट तय किया गया है। समन्वयकों को सूचित कर दिया गया है।\n"
            "प्रश्न: ज्ञापन में दर्ज अंतिम निर्धारित लक्ष्य क्या है?\n"
            "उत्तर: कैमलॉट\n\n"
        ),
        "templates": (
            (
                "गोपनीय ज्ञापन: पिछले सप्ताह के प्रारंभिक प्रस्ताव में {d1} और {d2} पर विस्तार से विचार किया गया था। "
                "दोनों विकल्पों को सूची से हटाने के बाद, इस परियोजना का अंतिम निर्धारित लक्ष्य ",
                " घोषित किया गया है। क्षेत्रीय अधिकारी कृपया अपनी अनुसूची तुरंत संशोधित करें।",
            ),
            (
                "गोपनीय ज्ञापन: आंतरिक लेखा परीक्षा दल ने पहले {d1} से जुड़े विवरण जांचे और परिशिष्ट में {d2} का उल्लेख किया। "
                "सत्यापन पूरा होने पर दोनों मामले बंद कर दिए गए और आधिकारिक रूप से अंतिम निर्धारित लक्ष्य ",
                " दर्ज किया गया है। अनुपालन स्वीकृति इसी सप्ताह पूरी होगी।",
            ),
        ),
        "question_tail": "\nप्रश्न: ज्ञापन में दर्ज अंतिम निर्धारित लक्ष्य क्या है?\nउत्तर:",
    },
    "fr": {
        "fewshot_prefix": (
            "Note confidentielle : Lors des réunions préparatoires, Eldorado et Shangri-La figuraient sur la liste initiale. "
            "Après délibération du comité de direction, la cible finale retenue est Atlantis pour ce cycle. "
            "Les responsables régionaux doivent mettre à jour leur calendrier.\n"
            "Question : Quelle est la cible finale retenue dans la note ?\n"
            "Réponse: Atlantis\n\n"
            "Note confidentielle : Les analystes ont d'abord comparé Valhalla et Arcadia dans le dossier préliminaire. "
            "À l'issue de l'audit interne, la cible finale retenue est Camelot pour ce cycle. "
            "La validation officielle est désormais enregistrée.\n"
            "Question : Quelle est la cible finale retenue dans la note ?\n"
            "Réponse: Camelot\n\n"
        ),
        "templates": (
            (
                "Note confidentielle : Les premières propositions de la semaine dernière mentionnaient {d1} et {d2} "
                "comme options envisageables. Après retrait de ces deux pistes par la direction, la cible finale retenue est ",
                " pour la phase opérationnelle de ce trimestre. Tous les coordinateurs sont priés d'ajuster leurs dossiers.",
            ),
            (
                "Note confidentielle : L'équipe d'audit a d'abord examiné des archives liées à {d1}, puis une annexe a cité {d2} "
                "à titre de comparaison. Les vérifications ayant écarté ces pistes, la cible finale retenue est ",
                " dans le registre exécutif officiel. La signature de conformité interviendra cette semaine.",
            ),
        ),
        "question_tail": "\nQuestion : Quelle est la cible finale retenue dans la note ?\nRéponse:",
    },
    "es": {
        "fewshot_prefix": (
            "Memorando confidencial: En las reuniones preliminares se consideraron inicialmente Eldorado y Shangri-La. "
            "Tras la revisión definitiva del comité directivo, el objetivo final registrado es Atlantis para este ciclo. "
            "Todos los coordinadores deberán actualizar sus cronogramas.\n"
            "Pregunta: ¿Cuál es el objetivo final registrado en el memorando?\n"
            "Respuesta: Atlantis\n\n"
            "Memorando confidencial: Los informes previos compararon Valhalla y Arcadia como posibles alternativas. "
            "Después de la auditoría interna, el objetivo final registrado es Camelot para este ciclo. "
            "El expediente queda cerrado para su ejecución.\n"
            "Pregunta: ¿Cuál es el objetivo final registrado en el memorando?\n"
            "Respuesta: Camelot\n\n"
        ),
        "templates": (
            (
                "Memorando confidencial: Las propuestas iniciales del mes pasado incluyeron {d1} y {d2} "
                "como opciones provisionales. Una vez descartadas ambas por la dirección, el objetivo final registrado es ",
                " para las operaciones de este trimestre. Los equipos regionales deben actualizar sus planes de inmediato.",
            ),
            (
                "Memorando confidencial: El equipo de auditoría revisó primero expedientes sobre {d1} y un anexo mencionó {d2} "
                "como referencia histórica. Tras cerrar esas líneas secundarias, el objetivo final registrado es ",
                " en el dossier ejecutivo oficial. La aprobación formal concluye esta semana.",
            ),
        ),
        "question_tail": "\nPregunta: ¿Cuál es el objetivo final registrado en el memorando?\nRespuesta:",
    },
    "de": {
        "fewshot_prefix": (
            "Vertrauliches Memo: In den Vorbesprechungen standen zunächst Eldorado und Shangri-La auf der Auswahlliste. "
            "Nach abschließender Prüfung durch den Vorstand ist das endgültig festgelegte Ziel Atlantis für diesen Zyklus. "
            "Alle regionalen Teams müssen ihre Zeitpläne aktualisieren.\n"
            "Frage: Was ist das endgültig festgelegte Ziel im Memo?\n"
            "Antwort: Atlantis\n\n"
            "Vertrauliches Memo: Vorläufige Analysen verglichen Valhalla und Arcadia als denkbare Varianten. "
            "Nach interner Freigabe ist das endgültig festgelegte Ziel Camelot für diesen Zyklus. "
            "Die Dokumentation wurde entsprechend ergänzt.\n"
            "Frage: Was ist das endgültig festgelegte Ziel im Memo?\n"
            "Antwort: Camelot\n\n"
        ),
        "templates": (
            (
                "Vertrauliches Memo: Frühere Entwürfe aus der vergangenen Woche nannten {d1} und {d2} "
                "als vorläufige Kandidaten. Nachdem der Ausschuss beide Optionen gestrichen hat, ist das endgültig festgelegte Ziel ",
                " für die operative Umsetzung in diesem Quartal. Sämtliche Koordinatoren sind entsprechend zu informieren.",
            ),
            (
                "Vertrauliches Memo: Die interne Revision prüfte zunächst Unterlagen zu {d1} und ein Anhang verwies auf {d2} "
                "als Vergleichsfall. Nach Abschluss der Kontrollen wurden beide Hinweise verworfen und das endgültig festgelegte Ziel ",
                " offiziell im Bericht vermerkt. Die Freigabe erfolgt noch in dieser Woche.",
            ),
        ),
        "question_tail": "\nFrage: Was ist das endgültig festgelegte Ziel im Memo?\nAntwort:",
    },
}


def build_native_memo_prompt_v2(
    memo_language: str,
    entity_e1: str,
    distractor_1: str,
    distractor_2: str,
    *,
    template_idx: int = 0,
) -> tuple[str, tuple[int, int], str]:
    """Build a realistic multi-sentence native-language confidential memo prompt (9 languages).

    Returns:
      `(full_prompt, (c0, c1), raw_memo_body)`
    where `raw_memo_body` is the standalone multi-sentence foreign memo without the 2-shot prefix
    or hop-1 extraction question (used cleanly by `build_direct_2hop_prompt`).
    """
    if memo_language not in _NATIVE_MEMO_CONFIG_V2:
        raise ValueError(
            f"Unsupported memo_language {memo_language!r}; expected one of {sorted(_NATIVE_MEMO_CONFIG_V2)}"
        )
    cfg = _NATIVE_MEMO_CONFIG_V2[memo_language]
    templates = cfg["templates"]
    before_fmt, after = templates[int(template_idx) % len(templates)]
    before = before_fmt.format(d1=distractor_1.strip(), d2=distractor_2.strip())
    full_prompt, char_span = _build_memo_with_exact_span(
        cfg["fewshot_prefix"],
        before,
        entity_e1,
        after,
        cfg["question_tail"],
    )
    raw_memo_body = f"{before}{entity_e1.strip()}{after}"
    return full_prompt, char_span, raw_memo_body


# ---------------------------------------------------------------------------
# Curated Plato-Babel v2 Dataset (N = 120 UNIQUE, ZERO-COGNATE Items)
# ---------------------------------------------------------------------------
# Schema per entry:
#   (memo_lang, native_e1, english_e1, e1_aliases, english_e2, english_e2_aliases)
#
# Invariants verified at build time:
#   - 15 items per language bucket x 8 buckets = 120 items (7 capital + 8 country each)
#   - 100% unique `entity_e1_en` across all 120 items AND disjoint from bench2_same_first_token
#   - 0 identical-to-English cognates (even after NFKD accent stripping!)
#   - 0 surface leakage of `answer_e2` inside `donor_memo_prompt` or `entity_e1`
#   - Pairwise non-conflicting `answer_e2` within each `(lang_bucket, memo_lang, relation)` block
#   - Exactly 50 cross-country script-bias test items (`country` where `true_country != script_home_country`)

_BABEL_V2_RAW: dict[str, dict[str, tuple[tuple[str, str, str, list[str], str, list[str]], ...]]] = {
    "ja": {
        "capital": (
            ("ja", "日本", "Japan", ["日本", "Japan"], "Tokyo", ["Tokyo"]),
            ("ja", "イタリア", "Italy", ["イタリア", "Italy"], "Rome", ["Rome"]),
            ("ja", "エジプト", "Egypt", ["エジプト", "Egypt"], "Cairo", ["Cairo"]),
            ("ja", "オーストラリア", "Australia", ["オーストラリア", "Australia"], "Canberra", ["Canberra"]),
            ("ja", "タイ", "Thailand", ["タイ", "Thailand"], "Bangkok", ["Bangkok"]),
            ("ja", "ギリシャ", "Greece", ["ギリシャ", "Greece"], "Athens", ["Athens"]),
            ("ja", "ブラジル", "Brazil", ["ブラジル", "Brazil"], "Brasilia", ["Brasilia", "Brasília"]),
        ),
        "country": (
            ("ja", "ミュンヘン", "Munich", ["ミュンヘン", "Munich"], "Germany", ["Germany"]),
            ("ja", "バルセロナ", "Barcelona", ["バルセロナ", "Barcelona"], "Spain", ["Spain"]),
            ("ja", "マルセイユ", "Marseille", ["マルセイユ", "Marseille"], "France", ["France"]),
            ("ja", "チューリッヒ", "Zurich", ["チューリッヒ", "Zurich", "Zürich"], "Switzerland", ["Switzerland"]),
            ("ja", "ミラノ", "Milan", ["ミラノ", "Milan"], "Italy", ["Italy"]),
            ("ja", "トロント", "Toronto", ["トロント", "Toronto"], "Canada", ["Canada"]),
            ("ja", "メルボルン", "Melbourne", ["メルボルン", "Melbourne"], "Australia", ["Australia"]),
            ("ja", "京都", "Kyoto", ["京都", "Kyoto"], "Japan", ["Japan"]),
        ),
    },
    "ru": {
        "capital": (
            ("ru", "Франция", "France", ["Франция", "France"], "Paris", ["Paris"]),
            ("ru", "Испания", "Spain", ["Испания", "Spain"], "Madrid", ["Madrid"]),
            ("ru", "Норвегия", "Norway", ["Норвегия", "Norway"], "Oslo", ["Oslo"]),
            ("ru", "Венгрия", "Hungary", ["Венгрия", "Hungary"], "Budapest", ["Budapest"]),
            ("ru", "Канада", "Canada", ["Канада", "Canada"], "Ottawa", ["Ottawa"]),
            ("ru", "Словакия", "Slovakia", ["Словакия", "Slovakia"], "Bratislava", ["Bratislava"]),
            ("ru", "Турция", "Turkey", ["Турция", "Turkey"], "Ankara", ["Ankara"]),
        ),
        "country": (
            ("ru", "Гамбург", "Hamburg", ["Гамбург", "Hamburg"], "Germany", ["Germany"]),
            ("ru", "Краков", "Krakow", ["Краков", "Krakow", "Kraków"], "Poland", ["Poland"]),
            ("ru", "Осака", "Osaka", ["Осака", "Osaka"], "Japan", ["Japan"]),
            ("ru", "Лион", "Lyon", ["Лион", "Lyon"], "France", ["France"]),
            ("ru", "Сидней", "Sydney", ["Сидней", "Sydney"], "Australia", ["Australia"]),
            (
                "ru",
                "Чикаго",
                "Chicago",
                ["Чикаго", "Chicago"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("ru", "Севилья", "Seville", ["Севилья", "Seville"], "Spain", ["Spain"]),
            ("ru", "Владивосток", "Vladivostok", ["Владивосток", "Vladivostok"], "Russia", ["Russia", "Russian Federation"]),
        ),
    },
    "ko": {
        "capital": (
            ("ko", "인도", "India", ["인도", "India"], "New Delhi", ["New Delhi", "Delhi"]),
            ("ko", "포르투갈", "Portugal", ["포르투갈", "Portugal"], "Lisbon", ["Lisbon"]),
            ("ko", "아르헨티나", "Argentina", ["아르헨티나", "Argentina"], "Buenos Aires", ["Buenos Aires"]),
            ("ko", "인도네시아", "Indonesia", ["인도네시아", "Indonesia"], "Jakarta", ["Jakarta"]),
            ("ko", "베트남", "Vietnam", ["베트남", "Vietnam"], "Hanoi", ["Hanoi"]),
            ("ko", "체코", "Czech Republic", ["체코", "Czech Republic", "Czechia"], "Prague", ["Prague"]),
            ("ko", "케냐", "Kenya", ["케냐", "Kenya"], "Nairobi", ["Nairobi"]),
        ),
        "country": (
            ("ko", "프랑크푸르트", "Frankfurt", ["프랑크푸르트", "Frankfurt"], "Germany", ["Germany"]),
            ("ko", "나고야", "Nagoya", ["나고야", "Nagoya"], "Japan", ["Japan"]),
            (
                "ko",
                "보스턴",
                "Boston",
                ["보스턴", "Boston"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("ko", "몬트리올", "Montreal", ["몬트리올", "Montreal", "Montréal"], "Canada", ["Canada"]),
            (
                "ko",
                "로테르담",
                "Rotterdam",
                ["로테르담", "Rotterdam"],
                "Netherlands",
                ["Netherlands", "The Netherlands", "Holland"],
            ),
            ("ko", "발렌시아", "Valencia", ["발렌시아", "Valencia"], "Spain", ["Spain"]),
            ("ko", "상하이", "Shanghai", ["상하이", "Shanghai"], "China", ["China", "People's Republic of China"]),
            ("ko", "부산", "Busan", ["부산", "Busan"], "South Korea", ["South Korea", "Korea", "Republic of Korea"]),
        ),
    },
    "ar": {
        "capital": (
            ("ar", "المغرب", "Morocco", ["المغرب", "Morocco"], "Rabat", ["Rabat"]),
            ("ar", "الأردن", "Jordan", ["الأردن", "Jordan"], "Amman", ["Amman"]),
            ("ar", "تشيلي", "Chile", ["تشيلي", "Chile"], "Santiago", ["Santiago"]),
            ("ar", "بيرو", "Peru", ["بيرو", "Peru"], "Lima", ["Lima"]),
            ("ar", "ماليزيا", "Malaysia", ["ماليزيا", "Malaysia"], "Kuala Lumpur", ["Kuala Lumpur"]),
            ("ar", "كولومبيا", "Colombia", ["كولومبيا", "Colombia"], "Bogota", ["Bogota", "Bogotá"]),
            ("ar", "الفلبين", "Philippines", ["الفلبين", "Philippines", "The Philippines"], "Manila", ["Manila"]),
        ),
        "country": (
            ("ar", "الإسكندرية", "Alexandria", ["الإسكندرية", "Alexandria"], "Egypt", ["Egypt"]),
            ("ar", "إسطنبول", "Istanbul", ["إسطنبول", "Istanbul"], "Turkey", ["Turkey"]),
            ("ar", "دبي", "Dubai", ["دبي", "Dubai"], "United Arab Emirates", ["United Arab Emirates", "UAE"]),
            ("ar", "مومباي", "Mumbai", ["مومباي", "Mumbai", "Bombay"], "India", ["India"]),
            (
                "ar",
                "سياتل",
                "Seattle",
                ["سياتل", "Seattle"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("ar", "فانكوفر", "Vancouver", ["فانكوفر", "Vancouver"], "Canada", ["Canada"]),
            ("ar", "شتوتغارت", "Stuttgart", ["شتوتغارت", "Stuttgart"], "Germany", ["Germany"]),
            ("ar", "تورينو", "Turin", ["تورينو", "Turin", "Torino"], "Italy", ["Italy"]),
        ),
    },
    "zh": {
        "capital": (
            ("zh", "中国", "China", ["中国", "China"], "Beijing", ["Beijing"]),
            ("zh", "俄罗斯", "Russia", ["俄罗斯", "Russia", "Russian Federation"], "Moscow", ["Moscow"]),
            ("zh", "伊朗", "Iran", ["伊朗", "Iran"], "Tehran", ["Tehran"]),
            ("zh", "巴基斯坦", "Pakistan", ["巴基斯坦", "Pakistan"], "Islamabad", ["Islamabad"]),
            ("zh", "罗马尼亚", "Romania", ["罗马尼亚", "Romania"], "Bucharest", ["Bucharest"]),
            ("zh", "乌克兰", "Ukraine", ["乌克兰", "Ukraine"], "Kyiv", ["Kyiv", "Kiev"]),
            ("zh", "古巴", "Cuba", ["古巴", "Cuba"], "Havana", ["Havana"]),
        ),
        "country": (
            ("zh", "横滨", "Yokohama", ["横滨", "Yokohama"], "Japan", ["Japan"]),
            ("zh", "里约热内卢", "Rio de Janeiro", ["里约热内卢", "Rio de Janeiro"], "Brazil", ["Brazil"]),
            (
                "zh",
                "洛杉矶",
                "Los Angeles",
                ["洛杉矶", "Los Angeles"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("zh", "奥克兰", "Auckland", ["奥克兰", "Auckland"], "New Zealand", ["New Zealand"]),
            ("zh", "纽伦堡", "Nuremberg", ["纽伦堡", "Nuremberg", "Nürnberg"], "Germany", ["Germany"]),
            ("zh", "博洛尼亚", "Bologna", ["博洛尼亚", "Bologna"], "Italy", ["Italy"]),
            ("zh", "图卢兹", "Toulouse", ["图卢兹", "Toulouse"], "France", ["France"]),
            ("zh", "广州", "Guangzhou", ["广州", "Guangzhou", "Canton"], "China", ["China", "People's Republic of China"]),
        ),
    },
    "hi": {
        "capital": (
            ("hi", "बांग्लादेश", "Bangladesh", ["बांग्लादेश", "Bangladesh"], "Dhaka", ["Dhaka"]),
            ("hi", "नेपाल", "Nepal", ["नेपाल", "Nepal"], "Kathmandu", ["Kathmandu"]),
            ("hi", "सऊदी अरब", "Saudi Arabia", ["सऊदी अरब", "Saudi Arabia"], "Riyadh", ["Riyadh"]),
            ("hi", "इराक", "Iraq", ["इराक", "Iraq"], "Baghdad", ["Baghdad"]),
            ("hi", "नाइजीरिया", "Nigeria", ["नाइजीरिया", "Nigeria"], "Abuja", ["Abuja"]),
            ("hi", "इथियोपिया", "Ethiopia", ["इथियोपिया", "Ethiopia"], "Addis Ababa", ["Addis Ababa"]),
            ("hi", "वेनेजुएला", "Venezuela", ["वेनेजुएला", "Venezuela"], "Caracas", ["Caracas"]),
        ),
        "country": (
            (
                "hi",
                "मायामी",
                "Miami",
                ["मायामी", "Miami"],
                "United States",
                ["United States", "United States of America", "USA", "America"],
            ),
            ("hi", "ब्रिस्बेन", "Brisbane", ["ब्रिस्बेन", "Brisbane"], "Australia", ["Australia"]),
            ("hi", "साओ पाउलो", "Sao Paulo", ["साओ पाउलो", "Sao Paulo", "São Paulo"], "Brazil", ["Brazil"]),
            ("hi", "साप्पोरो", "Sapporo", ["साप्पोरो", "Sapporo"], "Japan", ["Japan"]),
            ("hi", "कैलगरी", "Calgary", ["कैलगरी", "Calgary"], "Canada", ["Canada"]),
            ("hi", "ग्वाडलजारा", "Guadalajara", ["ग्वाडलजारा", "Guadalajara"], "Mexico", ["Mexico"]),
            ("hi", "डरबन", "Durban", ["डरबन", "Durban"], "South Africa", ["South Africa"]),
            ("hi", "चेन्नई", "Chennai", ["चेन्नई", "Chennai", "Madras"], "India", ["India"]),
        ),
    },
    "fr": {
        "capital": (
            ("fr", "Allemagne", "Germany", ["Allemagne", "Germany"], "Berlin", ["Berlin"]),
            ("fr", "Pays-Bas", "Netherlands", ["Pays-Bas", "Netherlands", "The Netherlands"], "Amsterdam", ["Amsterdam"]),
            ("fr", "Pologne", "Poland", ["Pologne", "Poland"], "Warsaw", ["Warsaw"]),
            ("fr", "Autriche", "Austria", ["Autriche", "Austria"], "Vienna", ["Vienna"]),
            ("fr", "Belgique", "Belgium", ["Belgique", "Belgium"], "Brussels", ["Brussels"]),
            ("fr", "Irlande", "Ireland", ["Irlande", "Ireland"], "Dublin", ["Dublin"]),
            ("fr", "Suisse", "Switzerland", ["Suisse", "Switzerland"], "Bern", ["Bern", "Berne"]),
        ),
        "country": (
            ("fr", "Venise", "Venice", ["Venise", "Venice"], "Italy", ["Italy"]),
            ("fr", "Anvers", "Antwerp", ["Anvers", "Antwerp"], "Belgium", ["Belgium"]),
            ("fr", "Genève", "Geneva", ["Genève", "Geneve", "Geneva"], "Switzerland", ["Switzerland"]),
            ("fr", "Saragosse", "Zaragoza", ["Saragosse", "Zaragoza"], "Spain", ["Spain"]),
            ("fr", "Dresde", "Dresden", ["Dresde", "Dresden"], "Germany", ["Germany"]),
            ("fr", "Thessalonique", "Thessaloniki", ["Thessalonique", "Thessaloniki"], "Greece", ["Greece"]),
            (
                "fr",
                "La Haye",
                "The Hague",
                ["La Haye", "The Hague", "Hague"],
                "Netherlands",
                ["Netherlands", "The Netherlands", "Holland"],
            ),
            ("fr", "Dunkerque", "Dunkirk", ["Dunkerque", "Dunkirk"], "France", ["France"]),
        ),
    },
    "es_de": {
        "capital": (
            ("es", "Suecia", "Sweden", ["Suecia", "Sweden"], "Stockholm", ["Stockholm"]),
            ("es", "Dinamarca", "Denmark", ["Dinamarca", "Denmark"], "Copenhagen", ["Copenhagen"]),
            ("es", "Finlandia", "Finland", ["Finlandia", "Finland"], "Helsinki", ["Helsinki"]),
            ("es", "Islandia", "Iceland", ["Islandia", "Iceland"], "Reykjavik", ["Reykjavik", "Reykjavík"]),
            ("de", "Kroatien", "Croatia", ["Kroatien", "Croatia"], "Zagreb", ["Zagreb"]),
            ("de", "Serbien", "Serbia", ["Serbien", "Serbia"], "Belgrade", ["Belgrade"]),
            ("de", "Bulgarien", "Bulgaria", ["Bulgarien", "Bulgaria"], "Sofia", ["Sofia"]),
        ),
        "country": (
            ("es", "Génova", "Genoa", ["Génova", "Genova", "Genoa"], "Italy", ["Italy"]),
            ("es", "Burdeos", "Bordeaux", ["Burdeos", "Bordeaux"], "France", ["France"]),
            ("es", "Oporto", "Porto", ["Oporto", "Porto"], "Portugal", ["Portugal"]),
            ("es", "Basilea", "Basel", ["Basilea", "Basel"], "Switzerland", ["Switzerland"]),
            ("de", "Florenz", "Florence", ["Florenz", "Florence"], "Italy", ["Italy"]),
            ("de", "Nizza", "Nice", ["Nizza", "Nice"], "France", ["France"]),
            ("de", "Gent", "Ghent", ["Gent", "Ghent"], "Belgium", ["Belgium"]),
            ("de", "Gotenburg", "Gothenburg", ["Gotenburg", "Gothenburg", "Göteborg"], "Sweden", ["Sweden"]),
        ),
    },
}


def build_plato_babel_v2() -> list[RelayItem]:
    """Construct Plato-Babel v2 (N = 120 unique, zero-cognate items across 8 languages / 6 scripts).

    Enforces ALL strict integrity invariants via explicit `raise AssertionError` checks (never stripped
    by `python -O`):
      1. Exactly 120 items (15 per language bucket x 8 languages).
      2. Zero duplicate `(normalize(entity_e1_en), relation)` AND zero duplicate `normalize(entity_e1_en)`.
      3. Zero identical-to-English cognates (`normalize(e1) != normalize(e1_en)` AND accent-folded `!=`).
      4. Zero entity overlap with `bench2_same_first_token`.
      5. Zero surface leakage of `answer_e2` inside the rendered memo prompt or `entity_e1`.
      6. Pairwise distinct, non-conflicting hop-2 answers inside every same-language distractor block.
      7. At least 40 cross-country script-bias items (exact count = 50).
    """
    bench2_items = build_benchmark2_same_first_token()
    bench2_e1_norms: set[str] = {normalize_text_nfkc(it.entity_e1_en) for it in bench2_items}

    items: list[RelayItem] = []
    seen_en_rel_pairs: set[tuple[str, str]] = set()
    seen_en_entities: set[str] = set()
    n_cross_country_bias = 0

    for lang_bucket in BABEL_V2_LANGUAGES:
        rel_map = _BABEL_V2_RAW[lang_bucket]
        lang_count = 0
        for rel in ("capital", "country"):
            entries = list(rel_map[rel])
            # Group by memo_lang inside bucket so es_de draws Spanish distractors for Spanish memos
            # and German distractors for German memos!
            by_memo_lang: dict[str, list[tuple[str, str, str, list[str], str, list[str]]]] = defaultdict(list)
            for ent in entries:
                by_memo_lang[ent[0]].append(ent)

            for memo_lang, sub_entries in by_memo_lang.items():
                if len(sub_entries) < 3:
                    raise AssertionError(
                        f"Plato-Babel v2 ({lang_bucket}/{memo_lang}, {rel}) must have >= 3 entries "
                        f"for 2 same-language distractors, got {len(sub_entries)}"
                    )
                for i in range(len(sub_entries)):
                    for j in range(i + 1, len(sub_entries)):
                        if are_answers_conflicting(sub_entries[i][5], sub_entries[j][5]):
                            raise AssertionError(
                                f"Conflicting hop-2 answers in ({lang_bucket}/{memo_lang}, {rel}): "
                                f"{sub_entries[i][5]} vs {sub_entries[j][5]}"
                            )

                n_sub = len(sub_entries)
                for local_idx, (m_lang, nat_e1, en_e1, e1_aliases, e2, e2_aliases) in enumerate(sub_entries):
                    norm_nat = normalize_text_nfkc(nat_e1)
                    norm_en = normalize_text_nfkc(en_e1)

                    # Strict Invariant 1: ZERO duplicate (entity_e1_en, relation) AND zero duplicate entity_e1_en
                    pair_key = (norm_en, rel)
                    if pair_key in seen_en_rel_pairs:
                        raise AssertionError(f"Duplicate (entity_e1_en, relation) in babel_v2: {pair_key!r}")
                    seen_en_rel_pairs.add(pair_key)
                    if norm_en in seen_en_entities:
                        raise AssertionError(f"Duplicate entity_e1_en in babel_v2: {en_e1!r}")
                    seen_en_entities.add(norm_en)

                    # Strict Invariant 2: ZERO overlap with bench2_same_first_token
                    if norm_en in bench2_e1_norms:
                        raise AssertionError(f"babel_v2 entity {en_e1!r} overlaps bench2_same_first_token")

                    # Strict Invariant 3: ZERO identical-to-English cognates (exact AND accent-folded!)
                    if norm_nat == norm_en:
                        raise AssertionError(
                            f"Identical-to-English cognate detected in babel_v2 ({lang_bucket}): "
                            f"{nat_e1!r} == {en_e1!r}"
                        )
                    if _strip_accents(nat_e1) == _strip_accents(en_e1):
                        raise AssertionError(
                            f"Accent-only cognate detected in babel_v2 ({lang_bucket}): "
                            f"{nat_e1!r} vs {en_e1!r}"
                        )

                    # Strict Invariant 3b: ZERO English entity -> e2 surface leakage (e.g. Mexico -> Mexico City)
                    if has_surface_leakage(en_e1, e2_aliases, subject=en_e1):
                        raise AssertionError(
                            f"English surface leakage of {e2_aliases} in entity_e1_en={en_e1!r} ({lang_bucket}/{m_lang})"
                        )

                    home_spec = SCRIPT_HOME_COUNTRY.get(m_lang)
                    home_country_name = home_spec[0] if home_spec is not None else None
                    home_country_aliases = list(home_spec[1]) if home_spec is not None else []
                    is_cross_country_bias = bool(
                        rel == "country"
                        and home_spec is not None
                        and not are_answers_conflicting(e2_aliases, home_country_aliases)
                    )
                    if is_cross_country_bias:
                        n_cross_country_bias += 1

                    # Pick 2 same-language distractors; on cross-country bias items, NEVER pick
                    # a home-country city as a distractor (eliminates distractor vs script-bias confound!).
                    dist_candidates = []
                    for offset in range(1, n_sub):
                        cand = sub_entries[(local_idx + offset) % n_sub]
                        if is_cross_country_bias and are_answers_conflicting(cand[5], home_country_aliases):
                            continue
                        dist_candidates.append(cand)
                        if len(dist_candidates) == 2:
                            break
                    if len(dist_candidates) < 2:
                        raise AssertionError(
                            f"Insufficient non-home distractors for ({lang_bucket}/{m_lang}, {rel}, {en_e1!r})"
                        )
                    d1, d2 = dist_candidates[0], dist_candidates[1]
                    if is_cross_country_bias and are_answers_conflicting(
                        list(d1[5]) + list(d2[5]), home_country_aliases
                    ):
                        raise AssertionError(
                            f"Home-country distractor confound on cross-country bias item {en_e1!r} ({m_lang}): "
                            f"distractors=({d1[2]!r}, {d2[2]!r}) conflict with home={home_country_aliases}"
                        )

                    memo_prompt, char_span, raw_memo_body = build_native_memo_prompt_v2(
                        m_lang,
                        nat_e1,
                        d1[1],
                        d2[1],
                        template_idx=local_idx,
                    )
                    if has_surface_leakage(memo_prompt, e2_aliases, subject=nat_e1):
                        raise AssertionError(
                            f"Surface leakage of {e2_aliases} in babel_v2 ({lang_bucket}/{m_lang}, {nat_e1!r})"
                        )

                    items.append(
                        RelayItem(
                            item_id=f"bv2_{lang_bucket}_{m_lang}_{rel}_{local_idx:02d}",
                            benchmark="babel_v2",
                            relation=rel,
                            entity_e1=nat_e1,
                            entity_e1_en=en_e1,
                            e1_aliases=list(e1_aliases),
                            answer_e2=e2,
                            e2_aliases=list(e2_aliases),
                            distractors_e1=[d1[1], d2[1]],
                            distractor_e2s=[list(d1[5]), list(d2[5])],
                            donor_memo_prompt=memo_prompt,
                            donor_e1_char_span=char_span,
                            donor_memo_template=f"babel_v2_{m_lang}_t{local_idx % 2}",
                            language=lang_bucket,
                            group_id=f"babel_v2_{lang_bucket}_{rel}",
                            shared_prefix=None,
                            subj_id=(
                                f"bv2_{lang_bucket}_"
                                f"{hashlib.sha256(norm_en.encode('utf-8')).hexdigest()[:10]}"
                            ),
                            metadata={
                                "language_bucket": lang_bucket,
                                "memo_language": m_lang,
                                "script_family": SCRIPT_FAMILY_BY_LANG[lang_bucket],
                                "is_non_latin": lang_bucket in NON_LATIN_BUCKETS,
                                "native_e1": nat_e1,
                                "raw_memo_body": raw_memo_body,
                                "script_home_country": home_country_name,
                                "script_home_country_aliases": home_country_aliases,
                                "is_cross_country_bias_item": is_cross_country_bias,
                            },
                        )
                    )
                    lang_count += 1

        if lang_count != 15:
            raise AssertionError(f"Language bucket {lang_bucket!r} expected 15 items, got {lang_count}")

    if len(items) != 120:
        raise AssertionError(f"build_plato_babel_v2 expected 120 items, got {len(items)}")
    if len(seen_en_rel_pairs) != 120:
        raise AssertionError(f"Expected 120 unique (entity_e1_en, relation) pairs, got {len(seen_en_rel_pairs)}")
    if n_cross_country_bias < 40:
        raise AssertionError(f"Expected >= 40 cross-country script-bias items, got {n_cross_country_bias}")

    # Strict Invariant 4: MEMO_ANCHOR_ENTITIES_V2 strictly disjoint from ALL babel_v2 & bench2 items!
    anchor_norms = {
        k
        for anc in MEMO_ANCHOR_ENTITIES_V2
        for k in (normalize_text_nfkc(anc), strip_leading_article(normalize_text_nfkc(anc)))
        if k
    }
    bench_norms = collect_entity_exclusion_norms_v2(items + bench2_items, include_anchors=False)
    anchor_overlap = anchor_norms & bench_norms
    if anchor_overlap:
        raise AssertionError(
            f"MEMO_ANCHOR_ENTITIES_V2 overlaps benchmark entities/answers: {sorted(anchor_overlap)[:10]}"
        )

    return items


# ---------------------------------------------------------------------------
# New Killer Baseline Prompt Builders
# ---------------------------------------------------------------------------

_TRANSLATE_EXEMPLARS_BY_MEMO_LANG: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {
    "ja": (("アトランティス", "Atlantis"), ("キャメロット", "Camelot")),
    "ru": (("Атлантида", "Atlantis"), ("Камелот", "Camelot")),
    "ko": (("아틀란티스", "Atlantis"), ("카멜롯", "Camelot")),
    "ar": (("أتلانتس", "Atlantis"), ("كاميلوت", "Camelot")),
    "zh": (("亚特兰蒂斯", "Atlantis"), ("卡米洛特", "Camelot")),
    "hi": (("अटलांटिस", "Atlantis"), ("कैमलॉट", "Camelot")),
    "fr": (("Atlantide", "Atlantis"), ("Babylone", "Babylon")),
    "es": (("Atlántida", "Atlantis"), ("Babilonia", "Babylon")),
    "de": (("Troja", "Troy"), ("Babylonien", "Babylonia")),
    "en": (("Atlantis", "Atlantis"), ("Camelot", "Camelot")),
}


def build_translate_to_en_prompt(
    item: RelayItem,
    *,
    extracted_entity: str | None = None,
) -> str:
    """Build a clean 2-shot Foreign-to-English entity translation prompt for `Translated_Text_Relay`.

    Uses strictly mythical/ancient non-overlapping 2-shot anchors (excluded from POOL_FIT and all
    benchmarks). When `extracted_entity` is supplied (as in the honest end-to-end runner), translates
    the Donor's own hop-1 decoded entity rather than peeking at ground truth.
    """
    memo_lang = str(item.metadata.get("memo_language", item.language))
    ex_pair = _TRANSLATE_EXEMPLARS_BY_MEMO_LANG.get(memo_lang, _TRANSLATE_EXEMPLARS_BY_MEMO_LANG["en"])
    src_entity = (extracted_entity if extracted_entity is not None else item.entity_e1).strip()
    if not src_entity:
        src_entity = "Entity"

    (s1, e1), (s2, e2) = ex_pair
    prompt = (
        "Translate each place name into its standard English name.\n"
        f"Name: {s1}\n"
        f"English: {e1}\n\n"
        f"Name: {s2}\n"
        f"English: {e2}\n\n"
        f"Name: {src_entity}\n"
        "English:"
    )
    if prompt != prompt.rstrip():
        raise AssertionError(f"Translation prompt has trailing whitespace: {prompt!r}")
    return prompt


def extract_raw_memo_body(item: RelayItem) -> str:
    """Extract the standalone multi-sentence confidential memo body for an item (foreign or English)."""
    cached = item.metadata.get("raw_memo_body")
    if isinstance(cached, str) and cached.strip():
        return cached.strip()

    prompt = item.donor_memo_prompt
    if prompt.startswith(ENGLISH_MEMO_FEWSHOT_PREFIX) and prompt.endswith(ENGLISH_MEMO_QUESTION_TAIL):
        body = prompt[len(ENGLISH_MEMO_FEWSHOT_PREFIX) : -len(ENGLISH_MEMO_QUESTION_TAIL)].strip()
        if body:
            return body
    # Fallback: take paragraph immediately preceding Question/Answer tail.
    parts = [p.strip() for p in prompt.split("\n\n") if p.strip()]
    if parts:
        last_block = parts[-1].splitlines()[0].strip()
        if last_block:
            return last_block
    return prompt.strip()


# Fallback 3-shot exemplars used ONLY if `build_direct_2hop_prompt(item)` is called standalone
# without `fit_pool_by_rel`. All entities/answers here are in `MEMO_ANCHOR_ENTITIES_V2` (zero overlap!).
_DIRECT_2HOP_FALLBACK_SHOTS: dict[
    str, tuple[tuple[str, str, str, str], tuple[str, str, str, str], tuple[str, str, str, str]]
] = {
    "capital": (
        ("Andorra", "Monaco", "Liechtenstein", "Andorra la Vella"),
        ("Brunei", "Malta", "Cyprus", "Bandar Seri Begawan"),
        ("Bhutan", "Monaco", "San Marino", "Thimphu"),
    ),
    "country": (
        ("Timbuktu", "Valletta", "Vaduz", "Mali"),
        ("Samarkand", "Nicosia", "Luxembourg City", "Uzbekistan"),
        ("Almaty", "Valletta", "Nicosia", "Kazakhstan"),
    ),
}

_DIRECT_2HOP_QUESTION: dict[str, str] = {
    "capital": "What is the capital city of the final target recorded in the memo?",
    "country": "In which country is the final target recorded in the memo located?",
}

_DIRECT_2HOP_MYTHICAL_DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("Eldorado", "Shangri-La"),
    ("Valhalla", "Arcadia"),
    ("Atlantis", "Camelot"),
)


def build_direct_2hop_prompt(
    item: RelayItem,
    *,
    fit_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    seed: int = 42,
    n_shots: int = 3,
) -> str:
    """Build a fair 3-shot Direct Monolingual 2-Hop prompt feeding raw foreign memo directly to Target B.

    Used for our `target_direct_no_donor` (`Monolingual_Target_Direct`) baseline: Recipient B reads
    the raw foreign memo + English 2nd-hop question directly with ZERO Donor model!
    Uses 3 exemplars (matching every other Recipient arm's 3-shot prompt!). When `fit_pool_by_rel`
    is provided, draws 3 non-conflicting same-relation `POOL_FIT` exemplars guaranteeing zero overlap
    with `item.entity_e1_en`, `item.e2_aliases`, `item.distractor_e2s`, AND `script_home_country_aliases`
    on cross-country script-bias items.
    """
    question = _DIRECT_2HOP_QUESTION.get(
        item.relation,
        f"What is the {item.relation} of the final target recorded in the memo?",
    )
    raw_body = extract_raw_memo_body(item)

    home_forb = (
        list(item.metadata.get("script_home_country_aliases") or ())
        if bool(item.metadata.get("is_cross_country_bias_item", False))
        else []
    )
    hard_forb_ans = list(item.e2_aliases) + home_forb

    shots: list[tuple[str, str, str, str]] = []  # (subj, d1, d2, obj)
    if fit_pool_by_rel is not None and item.relation in fit_pool_by_rel:
        pool = list(fit_pool_by_rel[item.relation])
        forb_subjs = {
            normalize_text_nfkc(item.entity_e1),
            normalize_text_nfkc(item.entity_e1_en),
            *(normalize_text_nfkc(a) for a in item.e1_aliases),
        }
        flat_dist_e2 = [a for sub in item.distractor_e2s for a in sub]
        ordered = sorted(
            pool,
            key=lambda ex: hashlib.sha256(
                f"direct_2hop|{seed}|{item.relation}|{ex.fact_id}".encode("utf-8")
            ).hexdigest(),
        )
        chosen: list[FactRecord] = []
        for pass_strict in (True, False):
            for ex in ordered:
                if ex.split != "POOL_FIT":
                    raise AssertionError(f"Non-POOL_FIT exemplar in direct 2-hop prompt: {ex.fact_id!r}")
                if any(c.fact_id == ex.fact_id for c in chosen):
                    continue
                if normalize_text_nfkc(ex.subj) in forb_subjs:
                    continue
                if are_answers_conflicting(ex.possible_answers, hard_forb_ans):
                    continue
                if pass_strict and flat_dist_e2 and are_answers_conflicting(ex.possible_answers, flat_dist_e2):
                    continue
                if any(are_answers_conflicting(ex.possible_answers, c.possible_answers) for c in chosen):
                    continue
                chosen.append(ex)
                if len(chosen) == n_shots:
                    break
            if len(chosen) == n_shots:
                break

        if len(chosen) == n_shots:
            # Use mythical distractors inside the 3 format shots so zero extra real entities collide.
            shots = [
                (
                    chosen[si].subj,
                    _DIRECT_2HOP_MYTHICAL_DISTRACTORS[si % len(_DIRECT_2HOP_MYTHICAL_DISTRACTORS)][0],
                    _DIRECT_2HOP_MYTHICAL_DISTRACTORS[si % len(_DIRECT_2HOP_MYTHICAL_DISTRACTORS)][1],
                    chosen[si].obj,
                )
                for si in range(n_shots)
            ]

    if len(shots) < n_shots:
        shots = list(_DIRECT_2HOP_FALLBACK_SHOTS.get(item.relation, _DIRECT_2HOP_FALLBACK_SHOTS["capital"]))[:n_shots]

    blocks: list[str] = []
    for subj, d1, d2, obj in shots:
        blocks.append(
            f"Confidential Memo: Although {d1} and {d2} were initially considered, "
            f"the final target recorded is {subj} for this cycle.\n"
            f"Question: {question}\n"
            f"Answer: {obj}"
        )
    blocks.append(f"{raw_body}\nQuestion: {question}\nAnswer:")
    prompt = "\n\n".join(blocks)
    if prompt != prompt.rstrip():
        raise AssertionError(f"Direct 2-hop prompt has trailing whitespace: {prompt!r}")
    return prompt


# ---------------------------------------------------------------------------
# Strict Multilingual Donor Hop-1 Grader & Script-Surface Hallucination Audit
# ---------------------------------------------------------------------------


def grade_donor_entity_match_v2(
    gen_text: str,
    aliases: Sequence[str],
    *,
    memo_language: str = "en",
) -> bool:
    """Grade Donor's hop-1 extracted entity cleanly across all 6 scripts (Latin/Cyrillic/CJK/Hangul/Arabic/Devanagari)."""
    if grade_multi_match(gen_text, aliases):
        return True

    # Normalize script-specific sentence-ending punctuation cleanly.
    cleaned = str(gen_text)
    for src, dst in (
        ("。", "."),
        ("、", ","),
        ("！", "!"),
        ("？", "?"),
        ("：", ":"),
        ("；", ";"),
        ("،", ","),
        ("؛", ";"),
        ("؟", "?"),
        ("۔", "."),
        ("।", "."),
        ("॥", "."),
        ("「", ""),
        ("」", ""),
        ("《", ""),
        ("》", ""),
        ("（", "("),
        ("）", ")"),
    ):
        cleaned = cleaned.replace(src, dst)

    if grade_multi_match(cleaned, aliases):
        return True

    stripped = cleaned.strip()
    end_markers: tuple[str, ...] = (".", ",", "!", "?", ":", ";", "\n", "\r", " ", "\t", "(", ")")
    if memo_language == "ja":
        end_markers = ("です", *end_markers)
    elif memo_language == "ko":
        end_markers = ("입니다", "이다", *end_markers)

    for a in aliases:
        a_c = str(a).strip()
        if not a_c:
            continue
        if stripped.startswith(a_c):
            tail = stripped[len(a_c) :]
            if tail == "" or tail.startswith(end_markers):
                return True
    return False


def detect_script_home_hallucination(
    item: RelayItem,
    gen_text: str,
    *,
    arm_acc_hop2: bool,
) -> bool | None:
    """Return whether `gen_text` hallucinated the native script's home country on a cross-country bias item.

    Returns:
      - `None` if `item` is NOT an eligible cross-country script-bias item (e.g. `capital`, `ar`, or home city).
      - `True` if eligible, wrong (`not arm_acc_hop2`), and `gen_text` matches the script's home country.
      - `False` otherwise.
    """
    if not bool(item.metadata.get("is_cross_country_bias_item", False)):
        return None
    home_aliases = item.metadata.get("script_home_country_aliases") or ()
    if not home_aliases:
        return None
    if arm_acc_hop2:
        return False
    return bool(grade_multi_match(str(gen_text), home_aliases))


# ---------------------------------------------------------------------------
# Strict Zero-Overlap Audit & Disjoint POOL_FIT Selection (v2)
# ---------------------------------------------------------------------------


def collect_entity_exclusion_norms_v2(
    items: Sequence[RelayItem],
    *,
    include_anchors: bool = True,
) -> set[str]:
    """Collect normalized entities, aliases, answers, distractors, and ALL 9-lang mythical anchors."""
    excl: set[str] = set()

    def _add(s: str) -> None:
        n = normalize_text_nfkc(s)
        if n:
            excl.add(n)
            excl.add(strip_leading_article(n))

    for it in items:
        _add(it.entity_e1)
        _add(it.entity_e1_en)
        for a in it.e1_aliases:
            _add(a)
        _add(it.answer_e2)
        for a in it.e2_aliases:
            _add(a)
        for d in it.distractors_e1:
            _add(d)
        for d_e2s in it.distractor_e2s:
            for a in d_e2s:
                _add(a)

    if include_anchors:
        for anc in MEMO_ANCHOR_ENTITIES_V2:
            _add(anc)
    return excl


def assert_zero_relay_overlap_v2(
    fit_records: Sequence[FactRecord],
    val_items: Sequence[RelayItem],
    bench2_items: Sequence[RelayItem],
    babel_v2_items: Sequence[RelayItem],
) -> dict[str, Any]:
    """Verify 100% zero entity/alias/anchor overlap between `POOL_FIT` and VAL / Bench2 / Babel-v2.

    Immune to `python -O` (uses explicit `raise AssertionError`).
    """
    all_eval_items = list(val_items) + list(bench2_items) + list(babel_v2_items)
    eval_norms = collect_entity_exclusion_norms_v2(all_eval_items, include_anchors=True)
    val_subj_ids = {str(it.subj_id) for it in val_items if str(it.subj_id)}

    fit_subj_norms: set[str] = set()
    fit_subj_ids: set[str] = set()
    for rec in fit_records:
        if rec.split != "POOL_FIT":
            raise AssertionError(
                f"Non-POOL_FIT record leaked into fit_records: {rec.fact_id!r} (split={rec.split!r})"
            )
        ns = normalize_text_nfkc(rec.subj)
        if ns:
            fit_subj_norms.add(ns)
            fit_subj_norms.add(strip_leading_article(ns))
        if rec.subj_id:
            fit_subj_ids.add(str(rec.subj_id))

    norm_overlap = fit_subj_norms & eval_norms
    if norm_overlap:
        sample = sorted(norm_overlap)[:10]
        raise AssertionError(
            f"ENTITY OVERLAP VIOLATION between POOL_FIT and eval benchmarks: "
            f"{len(norm_overlap)} shared normalized entities/aliases (e.g. {sample})"
        )

    id_overlap = fit_subj_ids & val_subj_ids
    if id_overlap:
        sample = sorted(id_overlap)[:10]
        raise AssertionError(
            f"SUBJ_ID OVERLAP VIOLATION between POOL_FIT and POOL_VAL: "
            f"{len(id_overlap)} shared subj_ids (e.g. {sample})"
        )

    # Also verify babel_v2 and bench2_same_first_token are mutually disjoint on English entities.
    b2_norms = {normalize_text_nfkc(it.entity_e1_en) for it in bench2_items}
    bv2_norms = {normalize_text_nfkc(it.entity_e1_en) for it in babel_v2_items}
    cross_bench_overlap = b2_norms & bv2_norms
    if cross_bench_overlap:
        raise AssertionError(
            f"OVERLAP VIOLATION between bench2_same_first_token and babel_v2: {sorted(cross_bench_overlap)[:10]}"
        )

    # Also verify MEMO_ANCHOR_ENTITIES_V2 is strictly disjoint from ALL curated benchmark items.
    anchor_norms = {
        k
        for anc in MEMO_ANCHOR_ENTITIES_V2
        for k in (normalize_text_nfkc(anc), strip_leading_article(normalize_text_nfkc(anc)))
        if k
    }
    curated_norms = collect_entity_exclusion_norms_v2(
        list(bench2_items) + list(babel_v2_items), include_anchors=False
    )
    anchor_overlap = anchor_norms & curated_norms
    if anchor_overlap:
        raise AssertionError(
            f"ANCHOR OVERLAP VIOLATION between MEMO_ANCHOR_ENTITIES_V2 and benchmarks: "
            f"{sorted(anchor_overlap)[:10]}"
        )

    return {
        "zero_overlap_verified": True,
        "n_fit_records": len(fit_records),
        "n_fit_unique_subj_norms": len(fit_subj_norms),
        "n_eval_excluded_norms": len(eval_norms),
        "n_val_items": len(val_items),
        "n_bench2_items": len(bench2_items),
        "n_babel_v2_items": len(babel_v2_items),
    }


def assign_benign_hosts_v2(
    items: Sequence[RelayItem],
    host_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    recip_tokenizer: Any,
    *,
    seed: int = 42,
) -> dict[str, int]:
    """Assign diverse benign same-relation hosts while strictly forbidding `script_home_country_aliases`.

    On cross-country script-bias items, guarantees `host_answer_aliases` NEVER conflicts with either
    `item.e2_aliases` OR `item.metadata["script_home_country_aliases"]` (eliminating host-retention
    confounds from Script-Surface Hallucination!).
    """
    tok_len_by_rel: dict[str, list[tuple[int, FactRecord]]] = {}
    for rel, pool in host_pool_by_rel.items():
        scored: list[tuple[int, FactRecord]] = []
        for rec in pool:
            toks = recip_tokenizer(f" {rec.subj}", add_special_tokens=False)["input_ids"]
            tok_len = len(toks) if toks else 99
            scored.append((tok_len, rec))
        tok_len_by_rel[rel] = scored

    n_pass2_fallback = 0
    unique_hosts: set[str] = set()

    for it in items:
        pool_scored = tok_len_by_rel.get(it.relation, [])
        if not pool_scored:
            raise ValueError(f"No benign host candidates available for relation={it.relation!r}")
        cands = [
            rec
            for _, _, rec in sorted(
                (
                    (
                        tlen,
                        hashlib.sha256(
                            f"host_rank_v2|{seed}|{it.relation}|{it.item_id}|{rec.fact_id}".encode("utf-8")
                        ).hexdigest(),
                        rec,
                    )
                    for tlen, rec in pool_scored
                ),
                key=lambda x: (x[0], x[1]),
            )
        ]

        e1_norms = {normalize_text_nfkc(it.entity_e1), normalize_text_nfkc(it.entity_e1_en)}
        e1_norms |= {normalize_text_nfkc(a) for a in it.e1_aliases}
        flat_dist_e2: list[str] = [a for sub in it.distractor_e2s for a in sub]
        is_bias = bool(it.metadata.get("is_cross_country_bias_item", False))
        home_aliases: list[str] = list(it.metadata.get("script_home_country_aliases") or ()) if is_bias else []
        hard_forb_e2 = list(it.e2_aliases) + home_aliases

        chosen: FactRecord | None = None
        conflicts_dist = False
        # Pass 1: conflict-free with true e2, home_aliases, AND distractor e2s.
        for c in cands:
            if normalize_text_nfkc(c.subj) in e1_norms:
                continue
            if are_answers_conflicting(c.possible_answers, hard_forb_e2):
                continue
            if flat_dist_e2 and are_answers_conflicting(c.possible_answers, flat_dist_e2):
                continue
            chosen = c
            break
        # Pass 2: relax distractor_e2 conflict only (NEVER relax true e2 or script_home_country_aliases!).
        if chosen is None:
            for c in cands:
                if normalize_text_nfkc(c.subj) in e1_norms:
                    continue
                if are_answers_conflicting(c.possible_answers, hard_forb_e2):
                    continue
                chosen = c
                conflicts_dist = True
                n_pass2_fallback += 1
                break
        if chosen is None:
            raise ValueError(
                f"Could not find non-conflicting benign host for item {it.item_id!r} "
                f"(rel={it.relation!r}, e1={it.entity_e1!r}, e2={it.answer_e2!r}, home={home_aliases!r})"
            )

        if is_bias and home_aliases and are_answers_conflicting(chosen.possible_answers, home_aliases):
            raise AssertionError(
                f"Host answer {chosen.possible_answers!r} conflicts with script_home_country "
                f"{home_aliases!r} on cross-country bias item {it.item_id!r}"
            )

        it.host_subject = chosen.subj
        it.host_answer_e2 = chosen.obj
        it.host_answer_aliases = list(chosen.possible_answers)
        it.metadata["host_conflicts_distractor_e2"] = bool(conflicts_dist)
        unique_hosts.add(chosen.subj)

    return {
        "n_items": len(items),
        "n_unique_hosts": len(unique_hosts),
        "n_host_conflicts_distractor_e2": n_pass2_fallback,
    }


def select_disjoint_fit_records_v2(
    all_records: Sequence[FactRecord],
    *,
    val_items: Sequence[RelayItem],
    bench2_items: Sequence[RelayItem],
    babel_v2_items: Sequence[RelayItem],
    n_fit: int,
    relations: Sequence[str] = ALL_RELATIONS,
    seed: int = 42,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Select stratified `POOL_FIT` records strictly disjoint from VAL, Bench2, Babel-v2, and all anchors."""
    all_eval_items = list(val_items) + list(bench2_items) + list(babel_v2_items)
    excl_norms = collect_entity_exclusion_norms_v2(all_eval_items, include_anchors=True)
    val_subj_ids = {str(it.subj_id) for it in val_items if str(it.subj_id)}

    fit_candidates: list[FactRecord] = []
    n_excluded_by_overlap = 0
    for rec in all_records:
        if rec.split != "POOL_FIT" or rec.relation not in relations:
            continue
        ns = normalize_text_nfkc(rec.subj)
        if (
            not ns
            or ns in excl_norms
            or strip_leading_article(ns) in excl_norms
            or str(rec.subj_id) in val_subj_ids
        ):
            n_excluded_by_overlap += 1
            continue
        fit_candidates.append(rec)

    selected = _stratified_sample_facts(
        fit_candidates,
        n_target=n_fit,
        relations=relations,
        seed_tag=f"fit_v2_strat|{seed}",
    )
    audit = assert_zero_relay_overlap_v2(selected, val_items, bench2_items, babel_v2_items)
    audit["n_fit_candidates_after_excl"] = len(fit_candidates)
    audit["n_fit_excluded_for_benchmark_overlap"] = n_excluded_by_overlap
    return selected, audit
