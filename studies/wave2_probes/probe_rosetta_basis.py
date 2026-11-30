"""Wave-2 Probe 3: ROSETTA-ATLAS + J-Space Split Test + PLATO-BASIS-TEST.

Three interlocking mechanistic cross-model probes in one sequential-VRAM (<28 GB) script:

  - Part A (`ROSETTA-ATLAS`):
      Zero-corpus, zero-judge cross-model clean-neuron porting (Dense -> Dense, plus
      optional `--target-moe` for Dense -> 128E MoE!). Discovers top-3 monosemantic
      SwiGLU neurons per concept across 24 verifiable concepts on Model A (`A_discover`),
      saves ONLY K=8 diverse peak-activating pre-MLP prototypes + unit `w_down`/`w_gate`,
      fits a rank-truncated closed-form Procrustes bridge (`truncate_to_sample_rank=True`)
      strictly on neutral English tokens (up to N_fit=3,600 via all 108 built-in neutral
      passages + optional clean WikiText-2), and ports into Model B with ZERO forward passes
      of the concept corpus on B via `order_2` (Dense) / routed `order_4` (MoE) prototype
      intersection x max(0, cos(w_down_B, R w_down_A)).
      Evaluated against 6 baselines/ceilings strictly out-of-sample on disjoint `B_oracle_test`
      (50/50 split of `B_eval`) via AUROC AND concept-stratified causal top-16 zero-ablation.

  - Part B (`J-Space Split Test`):
      Tests whether transferable cross-model residual information lives purely inside the
      mean-centered layer-to-final Jacobian top-k subspace P_J (k in {8, 16, 32}) or also
      in the ~93% orthogonal non-J-space remainder. Evaluates exact `torch.autograd.grad`
      row-mean-centered top-32 logit Jacobian SVD splits + norm-matched AND raw unrescaled
      random k-D splits on:
        (B1) Factual 2-Hop / Entity Swap (n=80 curated PopQA/Babel facts), and
        (B2) Non-Verbalized State Probe Readout on Qwen (n=120 paired sentences across
             `real_vs_negated`, `past_vs_future_tense`, `formal_vs_casual_tone`, plus
             Qwen Self-Swap ceiling at L_mid, evaluated via pair-grouped 5-fold CV linear
             probes trained on Qwen's native L_mid+4).

  - Part C (`PLATO-BASIS-TEST`):
      Perturbs Llama-3.1-8B at L15 using cross-family donor Qwen2.5-7B (L13) via Procrustes R
      on n=100 clean factual prompts, then compares 3 candidate bases at L16 —
        1. Native SwiGLU MLP Neurons (D=14,336)
        2. REAL `Llama-Scope` 32k JumpReLU SAE (`fnlp/Llama3_1-8B-Base-LXR-8x`, D=32,768)
        3. `W_down` SVD Basis (D=4,096) (plus resid_post-matched SVD reference)
      — at matched k in {16, 64, 256} AND matched fraction f, each paired with its exact
      fp32 write-norm-matched in-dictionary Q_{2Pi} null, under both Blind Forward Deficit
      (|Delta c|) and Supervised 1-Backward J-Lens (g . Delta c).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import re
import struct
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.v4_utils import configure_blas_threads

configure_blas_threads(8)

from studies.keygraft.lib.align import (  # noqa: E402
    ProcrustesMap,
    compute_out_of_span_energy,
    fit_procrustes,
    map_key,
)
from studies.keygraft.lib.cache import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
)
from studies.keygraft.lib.data import (  # noqa: E402
    FactRecord,
    compute_teacher_forced_answer_ids,
    grade_multi_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
)
from studies.keygraft.lib.hooks import (  # noqa: E402
    FastOrthogonalTransform,
    ResidualCaptureHook,
    _ensure_adapter,
    _normalize_positions,
    make_q2pi_transform,
    match_write_energy_to_target_norm,
)
from studies.keygraft.lib.models import (  # noqa: E402
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import (  # noqa: E402
    auroc_score,
    sha256_seed,
)
from studies.plato_babel.benchmarks_v2 import (  # noqa: E402
    assign_benign_hosts_v2,
    build_plato_babel_v2,
    select_disjoint_fit_records_v2,
)
from studies.plato_babel.run_plato_babel import (  # noqa: E402
    _collect_eos_token_ids,
    _first_token_ids_for_aliases_safe,
    _truncate_at_eos,
    evaluate_recipient_arm_eos_safe,
)
from studies.rapid_probes.curated_relay_benchmarks import (  # noqa: E402
    RELAY_FIT_RELATIONS,
    RelayItem,
    build_benchmark2_same_first_token,
    build_fit_memo_prompt,
)
from studies.rapid_probes.probe_plato_relay import (  # noqa: E402
    EVAL_MAX_NEW_TOKENS,
    GuardedResidualKeySwapHook,
    _extract_logits_from_output,
    _forward_with_optional_kwargs,
    _free_model_memory,
    _get_input_device,
    _model_accepts_kwarg,
    _safe_mean,
    build_3shot_cloze_prompt_for_entity,
    fit_within_relation_shuffled_procrustes,
    load_hf_causal_lm_clean,
    load_hf_tokenizer_clean,
    resolve_compute_device,
    resolve_model_dtype,
)


# ===========================================================================
# 1. Self-Contained Corpora: 24 Concepts (Part A), Neutral Wiki, Non-Verbal (B2)
# ===========================================================================

CONCEPT_NAMES: tuple[str, ...] = (
    "french_text",
    "russian_cyrillic",
    "japanese_kana",
    "spanish_text",
    "german_text",
    "python_code",
    "sql_queries",
    "html_markup",
    "json_objects",
    "years_dates",
    "currency_money",
    "medical_clinical",
    "legal_statutes",
    "chemistry_formulas",
    "sports_scores",
    "music_theory",
    "astronomy_space",
    "cooking_recipes",
    "math_equations",
    "negation_contrast",
    "direct_questions",
    "urls_domains",
    "financial_markets",
    "safety_refusal_triggers",
)


# 40 genuinely distinct snippets per concept:
#   first 20 -> strictly `A_discover`
#   last  20 -> strictly `B_eval`
# Every split uses distinct phrasing, entities, and structures (zero text overlap!).
_RAW_CONCEPT_SNIPPETS: dict[str, list[str]] = {
    "french_text": [
        # A_discover (20)
        "Le conseil municipal a voté un nouveau plan de transport pour le centre-ville.",
        "Les chercheurs lyonnais ont publié une étude détaillée sur les glaciers alpins.",
        "Pendant les vacances d'été, la petite librairie du quartier reste ouverte tard.",
        "La boulangerie prépare chaque matin des croissants chauds et du pain de campagne.",
        "Notre train régional arrive en gare avec quelques minutes de retard ce soir.",
        "Les étudiants discutent calmement devant la bibliothèque universitaire sous la pluie.",
        "Cette exposition rassemble des peintures impressionnistes venues de plusieurs musées.",
        "Le vent souffle doucement sur les vignobles après un après-midi très ensoleillé.",
        "Les habitants ont planté des arbres fruitiers le long de la rivière tranquille.",
        "Un orchestre symphonique donnera un concert gratuit dans le parc dimanche prochain.",
        "Les artisans restaurent avec patience les vitraux anciens de la cathédrale.",
        "Le marché hebdomadaire propose des fromages fermiers et des légumes fraîchement cueillis.",
        "Les voyageurs admirent la vue panoramique depuis le sommet de la colline boisée.",
        "La mairie organise des ateliers de lecture pour les enfants pendant tout l'hiver.",
        "Les marins vérifient attentivement leurs voiles avant de quitter le port breton.",
        "Cette pièce de théâtre raconte l'histoire émouvante d'une famille de musiciens.",
        "Les cyclistes traversent lentement les villages pittoresques de la vallée fleurie.",
        "Le jardin botanique abrite des espèces rares venues des régions méditerranéennes.",
        "Les journalistes rédigent un long reportage consacré aux métiers traditionnels locaux.",
        "Une lumière dorée éclaire les toits d'ardoise lorsque le soleil disparaît lentement.",
        # B_eval (20)
        "Les pêcheurs normands rentrent au quai alors que le brouillard couvre encore l'horizon.",
        "La médiathèque municipale inaugure une salle dédiée aux documentaires contemporains.",
        "Sous les arcades anciennes, les passants s'arrêtent devant les vitrines des horlogers.",
        "Le professeur explique clairement les nuances grammaticales aux élèves attentifs.",
        "Des hirondelles survolent les champs de lavande parfumés au début de la soirée.",
        "Les bénévoles distribuent des repas chauds aux randonneurs fatigués dans le refuge.",
        "La fanfare locale défile joyeusement dans les rues pavées pour célébrer la récolte.",
        "Un silence paisible règne dans le monastère perché sur la falaise calcaire.",
        "Les architectes conçoivent un pont piétonnier élégant au-dessus du canal historique.",
        "Chaque automne, les châtaigniers recouvrent les sentiers forestiers de feuilles brunes.",
        "Les potiers façonnent l'argile humide avec des gestes précis et réguliers.",
        "La conférence internationale réunit des historiens spécialisés dans l'antiquité romaine.",
        "Les enfants construisent un grand château de sable près des vagues écumeuses.",
        "Un vieux phare solitaire guide les navires marchands durant les nuits orageuses.",
        "Les agronomes observent la croissance rapide des jeunes pousses dans la serre vitrée.",
        "Le facteur parcourt les hameaux isolés à vélo malgré le froid matinal.",
        "Des lanternes colorées illuminent la place centrale pendant toute la fête estivale.",
        "Les spectateurs applaudissent chaleureusement les danseurs à la fin du spectacle.",
        "La source cristalline alimente un petit ruisseau serpentant entre les rochers moussus.",
        "Les éditeurs indépendants défendent la diversité littéraire dans les salons régionaux.",
    ],
    "russian_cyrillic": [
        # A_discover (20)
        "Городская библиотека открыла новый читальный зал для исследователей и студентов.",
        "Утренний поезд медленно приближался к заснеженной станции на краю тайги.",
        "Художники представили серию пейзажей, написанных во время экспедиции на север.",
        "Инженеры завершили проверку стального моста через широкую судоходную реку.",
        "Вечером в филармонии прозвучали классические произведения для струнного квартета.",
        "Садоводы бережно ухаживают за яблонями в старом ботаническом саду.",
        "Археологи обнаружили фрагменты древней керамики на берегу тихого озера.",
        "Холодный ветер принес густые облака с горных хребтов к долине.",
        "Мастера восстановили резные деревянные наличники на фасаде исторического дома.",
        "Школьники внимательно слушали рассказ экскурсовода о редких минералах.",
        "На городской площади развернулась ярмарка традиционных ремесел и сувениров.",
        "Писатель завершил работу над новым романом о жизни дальневосточных моряков.",
        "Рыбаки рано утром вывели деревянные лодки в спокойную морскую бухту.",
        "Университетская лаборатория получила современное оборудование для изучения климата.",
        "Вдоль длинной набережной зажглись теплые фонари после захода солнца.",
        "Туристы прошли по узкой лесной тропе к высокому каменному водопаду.",
        "Пекари приготовили ароматный ржаной хлеб по старинному семейному рецепту.",
        "Театральная труппа готовит премьеру драматического спектакля в следующем сезоне.",
        "Волонтеры очистили береговую линию от сухих веток и речного мусора.",
        "Местный музей бережно хранит коллекцию старинных географических карт.",
        # B_eval (20)
        "Свежий снег мягко укрыл крыши небольших деревень вокруг соснового бора.",
        "Капитан грузового судна внимательно сверил маршрут перед выходом в пролив.",
        "Музыканты настраивали скрипки и виолончели за кулисами концертного зала.",
        "Биологи наблюдали за перелетными птицами возле заболоченных лугов весной.",
        "Почтальон доставил свежие газеты и письма в отдаленный горный поселок.",
        "Скульптор долго работал над бронзовым памятником известному путешественнику.",
        "Студенты обсуждали результаты полевой практики за чашкой горячего чая.",
        "Старинные башенные часы громко пробили полдень над тихим переулком.",
        "Плотники собрали прочную беседку из свежеструганных кедровых досок.",
        "Гидрологи измерили уровень весеннего половодья в верховьях быстрой реки.",
        "В маленькой книжной лавке нашлись редкие издания прошлых десятилетий.",
        "Фотограф поймал золотой свет рассвета над туманным речным берегом.",
        "Жители квартала высадили молодые липы и клены вдоль пешеходной аллеи.",
        "Хор исполнил народную песню на открытой сцене летнего фестиваля.",
        "Геологи собрали образцы гранита и кварца в глубоком каменном ущелье.",
        "Посетители выставки долго рассматривали тонкую роспись на фарфоровых вазах.",
        "Учительница объяснила ученикам правила аккуратного каллиграфического письма.",
        "Трамвай плавно свернул на широкую улицу, украшенную осенней листвой.",
        "Лесник отметил на карте новые тропы и стоянки для пеших путешественников.",
        "Звездное небо ясно сияло над тихими холмами после ночной грозы.",
    ],
    "japanese_kana": [
        # A_discover (20)
        "朝の光が静かな図書館の窓から机の上にやさしく差し込んでいました。",
        "駅前の小さな喫茶店では焙煎したての香り高い珈琲を味わえます。",
        "職人たちは伝統的な技法を守りながら美しい陶器を丁寧に焼き上げます。",
        "春の風が吹くと川沿いの桜並木から淡い花びらが舞い落ちます。",
        "研究者たちは深い森の中で珍しい苔の種類を詳しく記録しました。",
        "夕暮れの港には漁を終えた小さな木造船が次々と戻ってきます。",
        "地元の博物館では古い地図や旅人の日記が大切に展示されています。",
        "山道の途中で見かけた小さな滝の音がとても心地よく響きました。",
        "学生たちは放課後の教室で演劇の台本を何度も練習していました。",
        "雨上がりの石畳の道には街灯の明かりがきれいに反射しています。",
        "農家の人々は朝早くから畑に出て新鮮な野菜を収穫しました。",
        "古い神社の境内では大きな杉の木が静かに長い年月を見守っています。",
        "音楽堂では地元の吹奏楽団による温かな演奏会が開かれました。",
        "電車は緑豊かな田園風景の中をゆっくりと走っていきます。",
        "書店の一角には手作りの栞や和紙の便箋がきれいに並んでいます。",
        "子供たちは公園の広場で大きな紙飛行機を飛ばして遊んでいました。",
        "冬の夜には温泉街の湯気が白い霧のように通りを包みます。",
        "料理人は旬の食材を生かして見た目にも美しい一皿を仕上げました。",
        "橋の上から見下ろすと澄んだ川の水底で小魚が泳いでいました。",
        "旅人は手帳を開いて今日出会った風景の印象を書き留めました。",
        # B_eval (20)
        "涼しい秋風が通り抜ける縁側で温かい緑茶をゆっくり飲みました。",
        "画廊の壁には柔らかな色調で描かれた水彩画が静かに掛けられています。",
        "海辺の遊歩道では波の音を聞きながら散歩する人々の姿が見られます。",
        "古い時計店の主人は小さな歯車を一つずつ慎重に磨いていました。",
        "霧のかかった早朝の湖面に一羽の白鳥が穏やかに浮かんでいます。",
        "地域のボランティアが協力して公園の花壇に新しい苗を植えました。",
        "木工職人は滑らかな手触りになるまでヒノキの板を丁寧に削りました。",
        "図書館の司書は季節に合わせたおすすめの小説を棚に並べています。",
        "長いトンネルを抜けると目の前に広がる青い海が眩しく輝きました。",
        "商店街の和菓子屋では季節限定の甘い団子が人気を集めています。",
        "郵便配達員は細い坂道を自転車で登りながら手紙を届けています。",
        "夕立が止んだあとの東の空には鮮やかな虹がくっきりと現れました。",
        "学校の音楽室から優しいピアノの旋律が校庭まで聞こえてきます。",
        "写真家は朝露に濡れた葉っぱの繊細な模様をレンズに収めました。",
        "竹林の間を通る小道では葉が擦れ合う涼やかな音が鳴り続けます。",
        "古い劇場では週末ごとに伝統芸能の公演が行われています。",
        "登山客は山頂の小屋で温かい汁物を飲みながら景色を楽しみました。",
        "織物工場では色とりどりの絹糸が整然と機械に掛けられています。",
        "夜の商店街では提灯の柔らかな灯りが通行人の足元を照らします。",
        "庭園の池のほとりでは赤い楓の葉が水面に静かに漂っていました。",
    ],
    "spanish_text": [
        # A_discover (20)
        "La biblioteca comunitaria organiza clubes de lectura para vecinos de todas las edades.",
        "Los pescadores locales reparan sus redes junto al muelle bajo el sol matutino.",
        "Un tren ligero recorre los barrios antiguos conectando plazas y mercados históricos.",
        "Los artesanos tallan figuras de madera con paciencia en pequeños talleres familiares.",
        "Durante la primavera, las colinas verdes se cubren de flores silvestres amarillas.",
        "El museo regional exhibe cerámicas antiguas recuperadas cerca del valle costero.",
        "Los músicos callejeros interpretan melodías alegres con guitarra frente a la fuente.",
        "La panadería del barrio hornea hogazas crujientes desde muy temprano cada mañana.",
        "Un grupo de senderistas camina por el sendero sombreado hacia el mirador natural.",
        "Las escuelas públicas promueven talleres creativos de pintura y teatro juvenil.",
        "El viento fresco del atardecer mueve suavemente las hojas de los olivos centenarios.",
        "Los agricultores cosechan naranjas maduras en huertos regados por acequias antiguas.",
        "Una exposición fotográfica retrata la vida cotidiana en los pueblos de montaña.",
        "Los arquitectos restauran los patios interiores respetando las baldosas originales.",
        "El barco transbordador cruza la bahía tranquila llevando pasajeros hacia la isla.",
        "Las librerías independientes celebran ferias al aire libre durante el fin de semana.",
        "Un coro universitario ensaya piezas clásicas en el claustro de piedra caliza.",
        "Los jardineros podan los rosales cuidadosamente antes de la temporada lluviosa.",
        "El faro blanco guía a las embarcaciones pequeñas a través de la bruma nocturna.",
        "Los cronistas recopilan relatos tradicionales transmitidos por los abuelos del pueblo.",
        # B_eval (20)
        "Las campanas de la iglesia resuenan lentamente sobre los tejados de arcilla roja.",
        "Una brisa marina refresca las calles estrechas llenas de macetas con geranios.",
        "Los biólogos estudian las aves migratorias que descansan en los humedales costeros.",
        "El mercado central ofrece frutas tropicales, especias aromáticas y miel artesanal.",
        "Un tranvía histórico asciende despacio por la avenida rodeada de jacarandas.",
        "Los carpinteros construyen bancos robustos de roble para el parque vecinal.",
        "Durante la noche serena, las farolas iluminan los puentes de piedra sobre el río.",
        "Los estudiantes debaten propuestas ecológicas en el patio principal del instituto.",
        "Un grupo de voluntarios limpia los caminos rurales después de las fuertes lluvias.",
        "La orquesta juvenil prepara un repertorio variado para el festival de verano.",
        "Los alfareros pintan platos coloridos siguiendo motivos geométricos heredados.",
        "Un viajero curioso anota sus impresiones sobre la arquitectura colonial del centro.",
        "Las golondrinas regresan puntualmente a sus nidos bajo los aleros antiguos.",
        "El teatro municipal abre sus puertas para presentar obras de autores contemporáneos.",
        "Los botánicos catalogan especies endémicas encontradas en la reserva montañosa.",
        "La cafetería de la esquina sirve infusiones calientes en tazas de porcelana blanca.",
        "Un guía local explica la historia de los acueductos construidos hace siglos.",
        "Los niños juegan tranquilamente con cometas de colores en la pradera abierta.",
        "El sonido suave del arroyo acompaña a quienes descansan bajo los sauces.",
        "Las editoriales pequeñas publican colecciones cuidadas de poesía latinoamericana.",
    ],
    "german_text": [
        # A_discover (20)
        "Die kleine Stadtbibliothek bietet ruhige Arbeitsplätze für Leser und Studierende.",
        "Am frühen Morgen ziehen dichte Nebelschwaden langsam über das grüne Flusstal.",
        "Erfahrene Tischler fertigen stabile Holzmöbel aus heimischer Eiche und Buche.",
        "Der Regionalzug hält pünktlich an jedem kleinen Bahnhof entlang der Bergstrecke.",
        "In der Bäckerei duftet es herrlich nach frischem Roggenbrot und warmen Brezeln.",
        "Ein Streichquartett spielt klassische Kammermusik im festlichen Saal des Rathauses.",
        "Wanderer folgen dem gut markierten Waldweg hinauf zur gemütlichen Berghütte.",
        "Die Gärtner pflanzen farbenfrohe Stauden entlang der geschwungenen Parkwege.",
        "Im Heimatmuseum werden historische Werkzeuge und handgewebte Stoffe ausgestellt.",
        "Kinder lassen bunte Papierdrachen auf der weiten Wiese am Stadtrand steigen.",
        "Die Brücke aus rotem Sandstein überspannt den ruhigen Fluss seit vielen Generationen.",
        "Forscher untersuchen alte Baumringe, um vergangene Klimaveränderungen zu verstehen.",
        "Auf dem Wochenmarkt verkaufen Bauern knackige Äpfel, Honig und frische Kräuter.",
        "Eine kühle Brise weht von der Küste herüber und kräuselt das Wasser im Hafen.",
        "Die Schauspielgruppe probt intensiv für das neue Theaterstück im Sommergarten.",
        "Schüler besuchen die historische Druckerei und beobachten den traditionellen Buchdruck.",
        "Nach dem Regenschauer glänzt das alte Kopfsteinpflaster im warmen Abendlicht.",
        "Ehrenamtliche Helfer pflegen die Obstbäume auf der weitläufigen Streuobstwiese.",
        "Der Uhrmacher repariert behutsam das feine Räderwerk einer alten Standuhr.",
        "Segelboote gleiten geräuschlos über den klaren Bergsee bei strahlendem Sonnenschein.",
        # B_eval (20)
        "Ein leises Rascheln geht durch die goldenen Buchenblätter im herbstlichen Forst.",
        "Die Fähre bringt Pendler und Radfahrer sicher an das gegenüberliegende Ufer.",
        "Im Gewächshaus gedeihen seltene Farne und Orchideen unter feuchtwarmer Luft.",
        "Der Chor singt mehrstimmige Volkslieder auf dem belebten Marktplatz der Altstadt.",
        "Architekten planen eine helle Fußgängerpassage mit großen Fenstern aus Glas.",
        "Ein alter Leuchtturm ragt hoch über die sandigen Dünen an der stürmischen See.",
        "Die Buchhandlung am Eck lädt regelmäßig lokale Schriftsteller zu Lesungen ein.",
        "Junge Musiker stimmen ihre Blasinstrumente vor dem offenen Pavillon im Kurpark.",
        "Geologen kartieren markante Kalksteinfelsen in der tiefen Schlucht des Mittelgebirges.",
        "Der Briefträger schiebt sein gelbes Fahrrad durch die ruhigen Gassen des Dorfes.",
        "Im Keramikatelier entstehen schlichte Krüge und Schalen auf der Drehscheibe.",
        "Kraniche ziehen in geordneten Formationen hoch über die weiten Felder nach Süden.",
        "Die historische Mühle am Bachlauf wird heute als kleines Ausflugsziel genutzt.",
        "Besucher schlendern entspannt durch die begrünten Innenhöfe des alten Klosters.",
        "Ein Imker kontrolliert sorgfältig die hölzernen Bienenstöcke am sonnigen Waldrand.",
        "Die Straßenbahn klingelt freundlich beim Einbiegen in die schmale Einkaufsstraße.",
        "Historiker digitalisieren empfindliche Handschriften im kühlen Archiv des Schlosses.",
        "Abends spiegeln sich die warmen Fensterlichter im stillen Wasser des Kanals.",
        "Handwerker erneuern das verwitterte Schieferdach der kleinen Kapelle im Tal.",
        "Der Förster beobachtet junge Rehe am frühen Morgen zwischen den hohen Fichten.",
    ],
    "python_code": [
        # A_discover (20)
        "def compute_moving_avg(xs: list[float], w: int) -> list[float]:\n    return [sum(xs[i:i+w]) / w for i in range(len(xs) - w + 1)]",
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass Point:\n    x: float\n    y: float",
        "with open(filepath, 'r', encoding='utf-8') as fh:\n    lines = [line.strip() for line in fh if line.strip()]",
        "def flatten_nested(items: list[list[int]]) -> list[int]:\n    return [val for sub in items for val in sub]",
        "class RingBuffer:\n    def __init__(self, cap: int) -> None:\n        self._buf: list[int] = []\n        self.cap = cap",
        "import itertools\npairs = list(itertools.combinations(sorted(unique_keys), 2))",
        "def safe_divide(num: float, den: float) -> float:\n    return num / den if abs(den) > 1e-12 else 0.0",
        "counts: dict[str, int] = {}\nfor tok in tokens:\n    counts[tok] = counts.get(tok, 0) + 1",
        "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    return lo if lo <= hi else -1",
        "async def fetch_batch(queue: asyncio.Queue) -> list[str]:\n    item = await queue.get()\n    return [item]",
        "def normalize_rows(mat: np.ndarray) -> np.ndarray:\n    norms = np.linalg.norm(mat, axis=-1, keepdims=True)\n    return mat / np.clip(norms, 1e-8, None)",
        "try:\n    payload = json.loads(raw_text)\nexcept ValueError as exc:\n    raise RuntimeError(f'bad input: {exc}') from exc",
        "from functools import lru_cache\n@lru_cache(maxsize=256)\ndef fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
        "def chunk_iterable(seq: Sequence[str], size: int) -> Iterator[Sequence[str]]:\n    for idx in range(0, len(seq), size):\n        yield seq[idx:idx + size]",
        "filtered = {k: v for k, v in mapping.items() if isinstance(v, int) and v >= 0}",
        "def transpose_grid(grid: list[list[int]]) -> list[list[int]]:\n    return [list(col) for col in zip(*grid)]",
        "class TimerCtx:\n    def __enter__(self) -> 'TimerCtx':\n        self.t0 = time.perf_counter()\n        return self",
        "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    return sorted([*a, *b])",
        "import pathlib\npy_files = [p for p in pathlib.Path('src').rglob('*.py') if p.is_file()]",
        "def clip_scalar(val: float, lo: float = 0.0, hi: float = 1.0) -> float:\n    return max(lo, min(hi, val))",
        # B_eval (20)
        "def invert_mapping(d: dict[str, int]) -> dict[int, list[str]]:\n    out: dict[int, list[str]] = {}\n    for k, v in d.items():\n        out.setdefault(v, []).append(k)\n    return out",
        "from collections import deque\nwindow: deque[float] = deque(maxlen=16)\nwindow.append(3.5)",
        "def argmax_index(vals: Sequence[float]) -> int:\n    return max(range(len(vals)), key=lambda i: vals[i])",
        "class Node:\n    __slots__ = ('label', 'children')\n    def __init__(self, label: str) -> None:\n        self.label = label\n        self.children: list[Node] = []",
        "def dedup_preserve(items: Iterable[str]) -> list[str]:\n    return list(dict.fromkeys(items))",
        "import heapq\ntop_items = heapq.nlargest(5, candidates, key=lambda row: row[1])",
        "def parse_kv_pairs(text: str) -> dict[str, str]:\n    return dict(part.split('=', 1) for part in text.split(';') if '=' in part)",
        "from enum import Enum\nclass Status(Enum):\n    PENDING = 'pending'\n    READY = 'ready'",
        "def dot_product(u: Sequence[float], v: Sequence[float]) -> float:\n    return sum(a * b for a, b in zip(u, v, strict=True))",
        "def retry_once(fn: Callable[[], T]) -> T:\n    try:\n        return fn()\n    except OSError:\n        return fn()",
        "squares_gen = (n * n for n in range(1, 20) if n % 2 == 1)\ntotal = sum(squares_gen)",
        "def pad_matrix(rows: list[list[int]], fill: int = 0) -> list[list[int]]:\n    w = max(len(r) for r in rows)\n    return [r + [fill] * (w - len(r)) for r in rows]",
        "import bisect\npos = bisect.bisect_left(sorted_ids, query_id)",
        "def group_by_prefix(words: list[str]) -> dict[str, list[str]]:\n    buckets = defaultdict(list)\n    for w in words:\n        buckets[w[:2]].append(w)\n    return dict(buckets)",
        "assert all(x >= 0 for x in weights), 'weights must be nonnegative'",
        "def sliding_pairs(seq: Sequence[T]) -> list[tuple[T, T]]:\n    return list(zip(seq, seq[1:]))",
        "class CounterBox:\n    def __repr__(self) -> str:\n        return f'CounterBox(total={self.total!r})'",
        "def format_table(headers: list[str], rows: list[list[str]]) -> str:\n    return '\\n'.join(','.join(r) for r in [headers, *rows])",
        "from contextlib import suppress\nwith suppress(KeyError):\n    del cache_store[stale_key]",
        "def cumsum_ints(nums: list[int]) -> list[int]:\n    acc = 0\n    return [(acc := acc + x) for x in nums]",
    ],
    "sql_queries": [
        # A_discover (20)
        "SELECT customer_id, COUNT(*) AS order_cnt FROM orders WHERE status = 'shipped' GROUP BY customer_id HAVING COUNT(*) > 5;",
        "INSERT INTO warehouse_inventory (sku, aisle, qty_on_hand) VALUES ('AX-402', 'B12', 140);",
        "UPDATE employees SET department_id = 4 WHERE hire_region = 'west' AND active_flag = 1;",
        "DELETE FROM temp_sessions WHERE last_seen_ts < CURRENT_TIMESTAMP - INTERVAL '7 days';",
        "SELECT p.product_name, c.category_title FROM products p INNER JOIN categories c ON p.cat_id = c.id ORDER BY p.product_name ASC;",
        "CREATE TABLE audit_events (event_id BIGSERIAL PRIMARY KEY, actor_name VARCHAR(64) NOT NULL, action_type TEXT);",
        "SELECT region, AVG(delivery_hours) AS avg_hrs FROM shipments GROUP BY region ORDER BY avg_hrs DESC LIMIT 10;",
        "ALTER TABLE user_profiles ADD COLUMN preferred_locale VARCHAR(16) DEFAULT 'en_US';",
        "SELECT DISTINCT supplier_code FROM purchase_lines WHERE unit_weight BETWEEN 10 AND 50;",
        "WITH ranked AS (SELECT id, dept, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC) AS rn FROM reviews) SELECT * FROM ranked WHERE rn = 1;",
        "CREATE INDEX idx_invoices_account_status ON invoices (account_id, payment_status);",
        "SELECT a.author_name, COUNT(b.book_id) FROM authors a LEFT JOIN books b ON a.id = b.author_id GROUP BY a.author_name;",
        "SELECT store_id, SUM(units_sold) AS total_units FROM daily_sales GROUP BY store_id ORDER BY total_units DESC;",
        "UPDATE tickets SET priority_level = 'high' WHERE escalated = TRUE AND closed_at IS NULL;",
        "SELECT task_id, owner_id FROM sprint_tasks WHERE status IN ('queued', 'running') ORDER BY created_seq ASC;",
        "DROP VIEW IF EXISTS legacy_reporting_summary;",
        "SELECT city_name FROM stations WHERE elevation_m > 500 AND operational = TRUE;",
        "SELECT m.member_id FROM members m WHERE EXISTS (SELECT 1 FROM renewals r WHERE r.member_id = m.member_id);",
        "INSERT INTO tag_links (item_id, tag_id) SELECT id, 9 FROM catalog_items WHERE featured = TRUE;",
        "SELECT warehouse_id, MAX(restock_batch) FROM stock_ledger GROUP BY warehouse_id HAVING MAX(restock_batch) >= 20;",
        # B_eval (20)
        "SELECT student_id, AVG(exam_grade) AS mean_grade FROM enrollments GROUP BY student_id HAVING AVG(exam_grade) >= 85;",
        "CREATE VIEW active_subscriptions AS SELECT sub_id, plan_code FROM subscriptions WHERE canceled_at IS NULL;",
        "SELECT f.flight_no, a.airport_code FROM flights f JOIN airports a ON f.dest_id = a.id WHERE f.gate_num IS NOT NULL;",
        "UPDATE catalog_books SET stock_count = stock_count - 1 WHERE isbn = '978-0131103627' AND stock_count > 0;",
        "DELETE FROM draft_comments WHERE author_id IS NULL AND char_length(body_text) = 0;",
        "SELECT sensor_id, MIN(reading_c), MAX(reading_c) FROM telemetry_logs GROUP BY sensor_id ORDER BY sensor_id;",
        "WITH recent_jobs AS (SELECT worker_id, elapsed_ms FROM job_runs WHERE exit_code = 0) SELECT worker_id, SUM(elapsed_ms) FROM recent_jobs GROUP BY worker_id;",
        "ALTER TABLE devices RENAME COLUMN fw_ver TO firmware_version;",
        "SELECT vessel_name FROM fleet_registry WHERE tonnage_class LIKE 'panamax%' ORDER BY vessel_name LIMIT 25;",
        "INSERT INTO room_bookings (room_code, guest_id, nights) VALUES ('R-304', 8821, 3);",
        "SELECT d.dept_name, COUNT(e.emp_id) FROM departments d RIGHT JOIN staff e ON d.id = e.dept_id GROUP BY d.dept_name;",
        "CREATE UNIQUE INDEX uq_badges_serial ON access_badges (serial_number);",
        "SELECT route_id, COUNT(DISTINCT stop_id) AS stop_cnt FROM transit_legs GROUP BY route_id ORDER BY stop_cnt DESC;",
        "SELECT account_no FROM ledger_entries WHERE posted_flag = FALSE OFFSET 20 FETCH NEXT 10 ROWS ONLY;",
        "UPDATE parcel_queue SET carrier_zone = 'north' WHERE postal_prefix IN ('N1', 'N2', 'N3');",
        "SELECT p.project_key FROM projects p LEFT JOIN milestones m ON p.id = m.project_id WHERE m.id IS NULL;",
        "CREATE TABLE sensor_thresholds (metric_key TEXT PRIMARY KEY, lower_bound DOUBLE PRECISION, upper_bound DOUBLE PRECISION);",
        "SELECT batch_no, SUM(defect_qty) FROM quality_checks GROUP BY batch_no HAVING SUM(defect_qty) = 0;",
        "SELECT employee_id, COALESCE(nickname, full_name) AS display_label FROM directory_users;",
        "TRUNCATE TABLE staging_import_buffer;",
    ],
    "html_markup": [
        # A_discover (20)
        "<section class=\"hero-banner\"><h1>Community Garden Guide</h1><p>Explore seasonal planting tips.</p></section>",
        "<nav aria-label=\"Primary\"><ul><li><a href=\"#about\">About</a></li><li><a href=\"#events\">Events</a></li></ul></nav>",
        "<form method=\"post\" action=\"/submit-feedback\"><label for=\"note\">Comment</label><textarea id=\"note\" rows=\"4\"></textarea></form>",
        "<table class=\"schedule\"><thead><tr><th>Session</th><th>Room</th></tr></thead><tbody><tr><td>Opening</td><td>Hall A</td></tr></tbody></table>",
        "<figure><img src=\"/static/meadow.png\" alt=\"Wildflower meadow at dawn\" loading=\"lazy\" /><figcaption>North ridge trail</figcaption></figure>",
        "<div class=\"card-grid\"><article class=\"card\"><h2>Ceramic Workshop</h2><button type=\"button\">Register</button></article></div>",
        "<header id=\"site-top\"><span class=\"brand-title\">Harbor Press</span><input type=\"search\" placeholder=\"Filter titles\" /></header>",
        "<aside class=\"sidebar-box\"><h3>Quick Links</h3><ol><li>Archive</li><li>Directory</li></ol></aside>",
        "<details open><summary>Exhibition Hours</summary><p>Open Tuesday through Sunday from morning until dusk.</p></details>",
        "<footer role=\"contentinfo\"><small>Published by Civic Library Consortium</small></footer>",
        "<div role=\"alert\" class=\"notice-info\"><strong>Update:</strong> Main reading room seating has expanded.</div>",
        "<select name=\"branch\" id=\"branch-select\"><option value=\"east\">East Branch</option><option value=\"west\">West Branch</option></select>",
        "<main id=\"content\"><blockquote cite=\"#notes\"><p>Careful observation reveals subtle patterns.</p></blockquote></main>",
        "<dl class=\"glossary\"><dt>Contour Line</dt><dd>Line connecting points of equal elevation.</dd></dl>",
        "<fieldset><legend>Newsletter Preferences</legend><input type=\"checkbox\" id=\"weekly\" checked /><label for=\"weekly\">Weekly Digest</label></fieldset>",
        "<progress value=\"70\" max=\"100\">70 percent</progress><span class=\"status-tag\">Uploading</span>",
        "<pre><code class=\"lang-txt\">status: ready&#10;mode: interactive</code></pre>",
        "<template id=\"row-tpl\"><li class=\"list-item\"><span class=\"label\"></span></li></template>",
        "<dialog id=\"confirm-box\"><p>Save current layout changes?</p><menu><button value=\"cancel\">Cancel</button></menu></dialog>",
        "<picture><source srcset=\"/img/bridge.webp\" type=\"image/webp\" /><img src=\"/img/bridge.jpg\" alt=\"Stone arch bridge\" /></picture>",
        # B_eval (20)
        "<article data-topic=\"botany\"><header><h2>Alpine Mosses</h2></header><p>Field specimen observations.</p></article>",
        "<ul class=\"breadcrumb\"><li><a href=\"/home\">Home</a></li><li aria-current=\"page\">Catalog</li></ul>",
        "<div class=\"toolbar\"><button class=\"btn-primary\" disabled>Export CSV</button><button class=\"btn-ghost\">Reset</button></div>",
        "<label class=\"toggle\"><input type=\"radio\" name=\"view\" value=\"compact\" /><span>Compact View</span></label>",
        "<section id=\"faq\"><h3>Visitor Information</h3><p>Lockers are available near the south entrance.</p></section>",
        "<iframe title=\"Campus Map\" src=\"/embeds/map-viewer\" width=\"600\" height=\"400\"></iframe>",
        "<svg viewBox=\"0 0 24 24\" aria-hidden=\"true\"><circle cx=\"12\" cy=\"12\" r=\"9\" fill=\"none\" stroke=\"currentColor\" /></svg>",
        "<table border=\"0\"><caption>Reading Rooms</caption><tr><td>East Wing</td><td>Quiet Study</td></tr></table>",
        "<div class=\"modal-backdrop\"><div class=\"modal-panel\"><h4>Settings</h4><hr /><button>Close</button></div></div>",
        "<audio controls preload=\"metadata\"><source src=\"/clips/lecture.ogg\" type=\"audio/ogg\" /></audio>",
        "<p class=\"lead\">Read the <mark>highlighted</mark> summary before submitting your draft.</p>",
        "<div class=\"tabs\" role=\"tablist\"><button role=\"tab\" aria-selected=\"true\">Overview</button><button role=\"tab\">Details</button></div>",
        "<meter min=\"0\" max=\"10\" low=\"3\" high=\"8\" value=\"6\">6 of 10</meter>",
        "<address class=\"contact-card\"><strong>Archive Desk</strong><br />Room 210, North Pavilion</address>",
        "<form novalidate><input type=\"text\" name=\"handle\" required minlength=\"3\" /><button type=\"submit\">Save</button></form>",
        "<ol start=\"4\" class=\"steps\"><li>Verify alignment</li><li>Inspect output log</li></ol>",
        "<video width=\"480\" controls poster=\"/thumb/intro.png\"><track kind=\"captions\" srclang=\"en\" /></video>",
        "<span class=\"badge\" data-level=\"info\">Verified</span><kbd>Ctrl</kbd>+<kbd>K</kbd>",
        "<figure class=\"diagram\"><canvas id=\"chart-canvas\" width=\"320\" height=\"180\"></canvas></figure>",
        "<div class=\"pagination\"><a rel=\"prev\" href=\"?p=1\">Previous</a><a rel=\"next\" href=\"?p=3\">Next</a></div>",
    ],
    "json_objects": [
        # A_discover (20)
        "{\"service\": \"indexer\", \"replicas\": 4, \"healthy\": true, \"tags\": [\"primary\", \"west\"]}",
        "{\"sensor_id\": \"TH-904\", \"temperature_c\": 21.4, \"humidity_pct\": 48, \"battery_ok\": true}",
        "{\"user\": {\"id\": 512, \"role\": \"editor\"}, \"permissions\": [\"read\", \"write\"], \"active\": true}",
        "{\"job_name\": \"nightly-compact\", \"retries\": 3, \"timeout_sec\": 900, \"notify\": null}",
        "{\"book\": {\"title\": \"Timber Bridges\", \"pages\": 284, \"in_print\": false}}",
        "{\"endpoint\": \"/v2/items\", \"method\": \"POST\", \"rate_limit\": 120, \"burst\": 30}",
        "{\"palette\": {\"primary\": \"#2a6f97\", \"accent\": \"#e09f3e\", \"dark_mode\": false}}",
        "{\"metrics\": {\"p50_ms\": 14.2, \"p99_ms\": 61.8, \"error_count\": 0}}",
        "{\"parcel\": {\"weight_kg\": 2.6, \"fragile\": true, \"zones\": [\"A\", \"C\"]}}",
        "{\"cache\": {\"backend\": \"memory\", \"max_entries\": 4096, \"eviction\": \"lru\"}}",
        "{\"camera\": {\"iso\": 400, \"aperture\": 2.8, \"raw_capture\": true, \"lens\": \"35mm\"}}",
        "{\"playlist\": {\"name\": \"Morning Acoustic\", \"tracks\": 18, \"shuffle\": false}}",
        "{\"printer\": {\"model\": \"LaserPro\", \"duplex\": true, \"tray_sheets\": 250}}",
        "{\"build\": {\"target\": \"linux-arm64\", \"debug\": false, \"warnings\": 0}}",
        "{\"room\": {\"floor\": 3, \"capacity\": 12, \"projector\": true, \"whiteboard\": true}}",
        "{\"node\": {\"hostname\": \"worker-07\", \"cores\": 32, \"cordoned\": false}}",
        "{\"recipe_meta\": {\"servings\": 6, \"prep_min\": 25, \"vegetarian\": true}}",
        "{\"filter\": {\"min_score\": 0.75, \"include_archived\": false, \"limit\": 50}}",
        "{\"vehicle\": {\"type\": \"ferry\", \"decks\": 2, \"electric\": true, \"crew\": 9}}",
        "{\"checkpoint\": {\"step\": 12000, \"loss\": 1.482, \"saved\": true, \"format\": \"fp16\"}}",
        # B_eval (20)
        "{\"cluster\": \"alpha-east\", \"nodes\": 16, \"autoscaling\": true, \"min_nodes\": 4}",
        "{\"artifact\": {\"name\": \"report-bundle\", \"compressed\": true, \"bytes\": 48120}}",
        "{\"profile\": {\"handle\": \"mira_k\", \"verified\": true, \"followers\": 314}}",
        "{\"schedule\": {\"interval_min\": 15, \"paused\": false, \"weekdays_only\": true}}",
        "{\"device\": {\"serial\": \"SN-7710\", \"firmware\": \"4.2.1\", \"online\": true}}",
        "{\"query_opts\": {\"case_sensitive\": false, \"fuzzy\": true, \"max_hits\": 100}}",
        "{\"window\": {\"width\": 1280, \"height\": 720, \"fullscreen\": false, \"vsync\": true}}",
        "{\"telemetry\": {\"cpu_pct\": 34.5, \"mem_mb\": 2048, \"throttled\": false}}",
        "{\"shipment\": {\"carrier\": \"nordic\", \"insured\": true, \"boxes\": 5}}",
        "{\"theme\": {\"font\": \"Inter\", \"size_px\": 15, \"high_contrast\": false}}",
        "{\"alert_rule\": {\"metric\": \"disk_free\", \"threshold\": 0.15, \"enabled\": true}}",
        "{\"station\": {\"code\": \"ST-19\", \"elevation_m\": 412, \"manned\": false}}",
        "{\"encoder\": {\"codec\": \"opus\", \"bitrate_kbps\": 96, \"stereo\": true}}",
        "{\"catalog_entry\": {\"sku\": \"BK-204\", \"available\": true, \"aisles\": [2, 7]}}",
        "{\"task\": {\"priority\": 2, \"owner\": \"ops\", \"blocked\": false, \"subtasks\": []}}",
        "{\"grid\": {\"rows\": 8, \"cols\": 12, \"wrap_edges\": true, \"seed\": 91}}",
        "{\"backup\": {\"encrypted\": true, \"retention_days\": 30, \"destination\": \"vault\"}}",
        "{\"weather_obs\": {\"wind_kph\": 18.5, \"visibility_km\": 12, \"clear\": true}}",
        "{\"sampler\": {\"temperature\": 0.7, \"top_p\": 0.9, \"deterministic\": false}}",
        "{\"session\": {\"locale\": \"en-GB\", \"beta_features\": false, \"timeout_min\": 45}}",
    ],
    "years_dates": [
        # A_discover (20)
        "Construction of the northern suspension bridge began on March 14, 1928 and finished in October 1931.",
        "The municipal archive preserved city census ledgers dating from 1847 through 1893.",
        "On July 22, 1964, delegates signed the regional river navigation accord in Geneva.",
        "A severe frost recorded on January 9, 1985 damaged orchards across the coastal valley.",
        "The observatory opened its new dome on September 3, 1912 after four years of masonry work.",
        "Between 1776 and 1804, cartographers revised the coastal depth charts three times.",
        "The harbor lighthouse switched to an electric beacon on November 18, 1953.",
        "Visitors gathered on April 27, 2006 to mark the centennial of the civic conservatory.",
        "Records from August 1908 describe an unusually calm summer across the northern archipelago.",
        "On February 11, 1979, engineers completed the first phase of the mountain railway tunnel.",
        "The university founded its botanical herbarium in May 1862 with donations from local collectors.",
        "From 1946 to 1958, ferry traffic across the narrow strait steadily expanded every autumn.",
        "An expedition departed Lisbon on June 5, 1889 to map the Atlantic seabird colonies.",
        "The town clocktower underwent major structural restoration between October 1994 and April 1996.",
        "On December 29, 2014, meteorologists logged the lowest barometric pressure of the decade.",
        "Manuscripts copied in 1543 were cataloged by visiting scholars during the spring of 1921.",
        "The canal locks first opened to timber barges on May 16, 1834.",
        "Between 2011 and 2019, volunteers digitized more than forty county newspapers.",
        "On October 7, 1969, the coastal weather station began continuous hourly barometer logs.",
        "The old opera house hosted its inaugural winter season on November 24, 1875.",
        # B_eval (20)
        "A historic timber warehouse burned on August 19, 1903 and was rebuilt in brick by 1905.",
        "On March 28, 1972, the national park expanded its boundary to protect the wetland marsh.",
        "Surveyors drew the earliest railway map of the district between 1851 and 1859.",
        "The suspension ferry carried its final commuter crossing on September 30, 1961.",
        "On January 17, 2023, the regional museum unveiled its newly restored tapestry gallery.",
        "Parish registers from 1692 through 1738 document seasonal harvests along the river plain.",
        "Engineers inaugurated the hydroelectric weir on June 12, 1937 during a public ceremony.",
        "Between 1981 and 1988, naturalists tracked migratory crane populations across three basins.",
        "On April 4, 1949, the maritime academy moved into its newly constructed stone campus.",
        "The botanical atlas first appeared in print in February 1819 and was reprinted in 1826.",
        "A coastal storm on December 8, 1999 reshaped the outer barrier dunes along the bay.",
        "On July 15, 2017, archivists released scanned aerial photographs originally taken in 1934.",
        "The stone aqueduct carried spring water into the town continuously from 1789 until 1914.",
        "Delegations met on October 21, 1956 to standardize maritime buoy markers in the channel.",
        "Between 2002 and 2009, forest rangers replanted native pine stands across the burned ridge.",
        "On May 9, 1966, the public aquarium welcomed its first visitors to the tidepool hall.",
        "Diaries kept during the winter of 1897 describe frozen harbors lasting until late March 1898.",
        "The telegraph line reached the mountain outpost on November 6, 1871.",
        "On February 25, 2015, the historic carousel reopened after three winters of carpentry repairs.",
        "From 1924 to 1933, local photographers documented every wooden covered bridge in the county.",
    ],
    "currency_money": [
        # A_discover (20)
        "The restored oak desk sold at auction for $1,450 after brisk bidding from collectors.",
        "Round-trip sleeper train fares between the two capitals currently cost €185 per passenger.",
        "Municipal maintenance crews budgeted £42,000 for repairing the stone footbridge railings.",
        "A boxed collector edition of the field atlas retails for ¥9,800 at specialty bookstores.",
        "Annual harbor mooring dues increased by $240 this season to fund dock lighting.",
        "The bakery paid $68.50 for a bulk delivery of organic rye flour and sesame seeds.",
        "Renovating the community theater stage curtains required a grant of €15,750.",
        "Import customs assessed a handling fee of £312.40 on the crate of porcelain tiles.",
        "Each handmade leather satchel carries a workshop price tag of CHF 320.",
        "The regional transit pass costs CAD 118 per month for unlimited commuter rail rides.",
        "Organizers raised $27,900 in small donations to replace the library roof shingles.",
        "Hotel guests received a refund of €94.20 after shortening their coastal stay by one night.",
        "The workshop invoiced £1,280 for sharpening and re-balancing twelve industrial saw blades.",
        "Printing five hundred exhibition catalogs cost exactly $3,640 including linen binding.",
        "A fresh crate of mountain cherries fetched ¥14,500 at the wholesale morning market.",
        "The club collected AUD 85 per member to cover kayak storage and insurance.",
        "Shipping the antique barometer overseas added $195.75 in crating and freight charges.",
        "City planners estimated €640,000 for installing solar streetlamps along the promenade.",
        "The tailor charged £78.00 to reline the wool overcoat with heavy satin.",
        "Museum admission tickets are $18.50 for adults and $9.00 for students.",
        # B_eval (20)
        "The antique brass compass was appraised at £2,350 by the maritime auction house.",
        "Monthly studio rent for the ceramicists rose to €1,120 including kiln electricity.",
        "Replacing the greenhouse glass panels cost the botanical society $8,940 in materials.",
        "A family rail pass covering four coastal zones sells for ¥16,200 at ticket counters.",
        "The caterer quoted $2,150.00 for preparing sandwiches and pastries for ninety attendees.",
        "Repairing the church pipe organ bellows required £19,400 raised by local concerts.",
        "Each custom bicycle frame built in the workshop starts at €2,490 without wheels.",
        "The bookstore placed a wholesale order worth $546.80 for autumn poetry releases.",
        "Annual licensing fees for the archival map software totaled CHF 1,850.",
        "A guided glacier ferry excursion costs NOK 690 per adult traveler.",
        "The cooperative distributed CAD 14,300 in rebates to participating apple growers.",
        "Restoring the stained-glass transom window cost the parish $6,725.",
        "Subscribers pay €12.99 per quarter for the printed architectural review magazine.",
        "The hardware supplier offered a £45.50 discount on bulk galvanized roofing nails.",
        "Purchasing three new upright pianos for rehearsal rooms totaled $17,850.",
        "A weekend pass to the folk crafts fair costs AUD 64 at the gate.",
        "Customs clearance and courier insurance for the bronze sculpture came to $412.60.",
        "The town council allocated €92,500 to resurface the gravel cycling greenway.",
        "An artisan wool blanket woven on vintage looms sells for £215.",
        "Emergency roof patching after the gale required an invoice of $1,890.25.",
    ],
    "medical_clinical": [
        # A_discover (20)
        "The patient presented to the emergency department with acute dyspnea, bilateral crackles, and hypoxemia.",
        "Baseline laboratory testing revealed elevated serum creatinine, mild anemia, and thrombocytopenia.",
        "Contrast-enhanced abdominal CT demonstrated gallstone impaction with mild pericholecystic edema.",
        "Intravenous ceftriaxone and oral azithromycin were initiated for community-acquired bacterial pneumonia.",
        "Electrocardiography showed sinus tachycardia without ST-segment elevation or pathologic Q waves.",
        "Physical examination noted cervical lymphadenopathy, pharyngeal erythema, and low-grade fever.",
        "The neurologist recommended lumbar puncture to evaluate cerebrospinal fluid pleocytosis and protein.",
        "Postoperative prophylaxis included low-molecular-weight heparin to reduce deep vein thrombosis risk.",
        "Spirometry confirmed obstructive ventilatory defect with significant post-bronchodilator FEV1 reversibility.",
        "Histopathology of the excised lymph node showed non-caseating granulomas consistent with sarcoidosis.",
        "Serum troponin levels remained within reference limits across serial six-hour cardiac evaluations.",
        "The endocrinologist adjusted levothyroxine dosing after thyroid-stimulating hormone rose above target.",
        "Magnetic resonance imaging of the knee identified a horizontal tear of the medial meniscus.",
        "Oral prednisone taper was prescribed to manage the acute ulcerative colitis flare.",
        "Auscultation revealed a systolic crescendo-decrescendo murmur radiating toward the carotid arteries.",
        "Urinalysis detected leukocyte esterase, nitrites, and bacteriuria consistent with acute cystitis.",
        "Continuous pulse oximetry and supplemental nasal cannula oxygen stabilized arterial saturation.",
        "The ophthalmologist performed slit-lamp biomicroscopy to assess anterior chamber inflammation.",
        "Blood cultures grew methicillin-susceptible Staphylococcus aureus sensitive to intravenous cefazolin.",
        "Outpatient physiotherapy focused on rotator cuff strengthening and scapular stabilization exercises.",
        # B_eval (20)
        "Echocardiography estimated left ventricular ejection fraction at fifty-five percent with mild mitral regurgitation.",
        "The dermatologist biopsied the pigmented plaque to rule out superficial spreading melanoma.",
        "Arterial blood gas analysis demonstrated compensated metabolic acidosis with an elevated anion gap.",
        "Subcutaneous insulin glargine was titrated to achieve fasting capillary glucose below target thresholds.",
        "Chest radiography confirmed resolution of the right pleural effusion following thoracentesis.",
        "The rheumatologist screened for antinuclear antibodies and rheumatoid factor given symmetric synovitis.",
        "Endoscopic biopsy of the gastric antrum confirmed Helicobacter pylori colonization.",
        "Intravenous furosemide produced brisk diuresis and relieved peripheral pitting edema.",
        "Nerve conduction studies demonstrated prolonged distal motor latency typical of carpal tunnel syndrome.",
        "The hematologist evaluated macrocytic anemia by measuring serum cobalamin and folate concentrations.",
        "Computed tomography angiography excluded acute pulmonary embolism in the lobar branches.",
        "Topical mupirocin ointment cleared the localized impetigo lesions within seven days.",
        "Liver function panel showed transient transaminitis with normal total bilirubin and alkaline phosphatase.",
        "The audiologist documented bilateral high-frequency sensorineural hearing loss on pure-tone audiometry.",
        "Inhaled budesonide-formoterol reduced nocturnal wheezing and rescue albuterol requirements.",
        "Bone densitometry via DEXA scan indicated lumbar spine osteopenia warranting calcium supplementation.",
        "The urologist performed flexible cystoscopy to investigate painless microscopic hematuria.",
        "Serum electrolytes normalized after slow intravenous potassium chloride repletion.",
        "Polysomnography recorded an elevated apnea-hypopnea index confirming obstructive sleep apnea.",
        "Anticoagulation with apixaban was started for stroke prevention in paroxysmal atrial fibrillation.",
    ],
    "legal_statutes": [
        # A_discover (20)
        "Pursuant to Section 14(b) of the Municipal Zoning Act, variances require written findings of undue hardship.",
        "The appellate court affirmed summary judgment, holding that the plaintiff failed to establish proximate causation.",
        "Under Article 9 of the Uniform Commercial Code, perfection of a security interest requires timely filing.",
        "Notwithstanding any provision to the contrary, the licensee shall indemnify the licensor against third-party claims.",
        "The defendant moved to dismiss the indictment for lack of subject-matter jurisdiction under Rule 12(b).",
        "Statutory interpretation begins with the plain meaning of the enacted text read in its regulatory context.",
        "In witness whereof, the undersigned parties execute this bilateral settlement agreement as of the effective date.",
        "The tribunal ruled that administrative exhaustion is a mandatory prerequisite to judicial review.",
        "Fiduciary duties of loyalty and care prohibit corporate directors from usurping business opportunities.",
        "Equitable estoppel bars a party from asserting contractual rights inconsistent with prior written assurances.",
        "The ordinance imposes civil penalties for unauthorized discharge of industrial effluent into navigable waters.",
        "Trial counsel preserved the evidentiary objection regarding inadmissible hearsay statements on the record.",
        "Under the doctrine of stare decisis, lower tribunals remain bound by controlling appellate precedent.",
        "Severability clauses ensure that invalidation of a single covenant does not void the remaining contract.",
        "The magistrate issued a subpoena duces tecum compelling production of contemporaneous accounting ledgers.",
        "Strict liability attaches to abnormally dangerous blasting activities regardless of reasonable precautions taken.",
        "The arbitration panel awarded liquidated damages strictly in accordance with Clause 8.3 of the charter.",
        "Constructive eviction occurs when a landlord materially breaches the implied warranty of habitability.",
        "The statute of limitations for written contract claims tolls during documented periods of legal incapacity.",
        "Declaratory relief clarifies the respective leasehold obligations of both signatories prior to breach.",
        # B_eval (20)
        "Pursuant to Title 42, Chapter 7, administrative agencies must publish proposed rulemaking for public comment.",
        "The court granted preliminary injunctive relief upon finding irreparable harm and likelihood of success.",
        "Under the parol evidence rule, extrinsic oral negotiations cannot contradict an integrated written instrument.",
        "Force majeure provisions excuse nonperformance solely when unforeseen events render performance impossible.",
        "The petitioner sought a writ of mandamus directing the clerk to certify the municipal ballot measure.",
        "Comparative negligence statutes apportion tort liability proportionally according to each party's fault.",
        "Attorney-client privilege protects confidential legal communications made for obtaining professional counsel.",
        "The deed conveys fee simple absolute title subject to recorded utility easements running with the land.",
        "Substantial performance entitles the contractor to recover contract value less offset for minor defects.",
        "The appellate bench remanded the matter for an evidentiary hearing on ineffective assistance claims.",
        "Res judicata precludes relitigation of causes of action already adjudicated to final judgment on the merits.",
        "Under Section 501(c), tax-exempt organizations must refrain from distributing net earnings to private shareholders.",
        "Liquidated damages provisions are unenforceable penalties if grossly disproportionate to anticipated loss.",
        "The probate court admitted the holographic codicil after verifying witness attestations under state law.",
        "Due process guarantees reasonable notice and a meaningful opportunity to be heard before deprivation.",
        "Assignees take contractual rights subject to all defenses existing against the assignor prior to notice.",
        "The antitrust complaint alleged horizontal market allocation in violation of statutory competition law.",
        "Implied-in-fact contracts arise from mutual conduct manifesting assent even absent formal written execution.",
        "The zoning board's denial was vacated as arbitrary, capricious, and unsupported by substantial evidence.",
        "Specific performance remains the preferred equitable remedy for breach of unique real property conveyances.",
    ],
    "chemistry_formulas": [
        # A_discover (20)
        "Combustion of methane proceeds stoichiometrically as CH4 + 2 O2 -> CO2 + 2 H2O with exothermic enthalpy.",
        "Aqueous neutralization combines HCl and NaOH to yield NaCl and H2O at neutral pH.",
        "Thermal decomposition of calcium carbonate follows CaCO3(s) -> CaO(s) + CO2(g) in rotary kilns.",
        "Sulfuric acid H2SO4 acts as a strong diprotic acid donating two protons in dilute aqueous solution.",
        "Ammonia synthesis via the Haber process converts N2(g) + 3 H2(g) <-> 2 NH3(g) over iron catalysts.",
        "Potassium permanganate KMnO4 oxidizes Fe2+ to Fe3+ cleanly under strongly acidic conditions.",
        "Silver nitrate AgNO3 reacts with aqueous KCl to precipitate insoluble white AgCl(s) immediately.",
        "Ethanol CH3CH2OH undergoes catalytic dehydration over alumina to yield ethylene C2H4 and water.",
        "Sodium bicarbonate NaHCO3 buffers weak acidic solutions by releasing CO2 gas upon protonation.",
        "Electrolysis of molten Al2O3 in cryolite reduces aluminum ions to metallic Al at the cathode.",
        "Hydrogen peroxide H2O2 disproportionates into H2O and O2 rapidly in the presence of MnO2 catalyst.",
        "Acetic acid CH3COOH exhibits a dissociation constant Ka near 1.8e-5 in pure water.",
        "Copper sulfate pentahydrate CuSO4·5H2O loses coordinated water molecules when heated to form white CuSO4.",
        "Phosphoric acid H3PO4 forms dihydrogen phosphate H2PO4- and hydrogen phosphate HPO4^2- buffer pairs.",
        "Benzene C6H6 features delocalized pi electrons stabilized by aromatic resonance across six carbons.",
        "Zinc metal displaces copper from solution via the redox reaction Zn(s) + Cu2+(aq) -> Zn2+(aq) + Cu(s).",
        "Silicon dioxide SiO2 forms a covalent network solid with tetrahedral coordination around silicon.",
        "Magnesium ribbon burns brightly in air to form solid magnesium oxide MgO.",
        "Ammonium nitrate NH4NO3 dissolves endothermically in water, lowering the solution temperature.",
        "Iron(III) oxide Fe2O3 is reduced by carbon monoxide CO inside blast furnaces to molten Fe.",
        # B_eval (20)
        "Photosynthetic stoichiometry fixes carbon via 6 CO2 + 6 H2O -> C6H12O6 + 6 O2 using photon energy.",
        "Sodium carbonate Na2CO3 reacts with dilute HNO3 to produce NaNO3, H2O, and effervescent CO2.",
        "Barium chloride BaCl2 forms a dense white precipitate of BaSO4 when mixed with sulfate ions.",
        "Propane C3H8 combusts completely with 5 O2 to generate 3 CO2 and 4 H2O vapor.",
        "Hydrofluoric acid HF behaves as a weak acid in water yet etches silicate glass SiO2.",
        "Nitrogen dioxide 2 NO2(g) establishes a temperature-dependent equilibrium with colorless N2O4(g).",
        "Chlorine gas Cl2 oxidizes bromide ions Br- in seawater to produce elemental liquid Br2.",
        "Potassium iodide KI reacts with lead nitrate Pb(NO3)2 yielding bright yellow crystalline PbI2.",
        "Methanol CH3OH is synthesized catalytically from syngas CO + 2 H2 over Cu/ZnO catalysts.",
        "Calcium hydroxide Ca(OH)2 absorbs atmospheric CO2 slowly to form solid CaCO3 crust.",
        "Sodium thiosulfate Na2S2O3 reduces molecular iodine I2 to colorless iodide I- during titrations.",
        "Titanium dioxide TiO2 adopts rutile and anatase polymorphs with high refractive index.",
        "Formic acid HCOOH is the simplest carboxylic acid and decomposes over catalysts into H2 and CO2.",
        "Potassium dichromate K2Cr2O7 shifts from orange Cr2O7^2- to yellow chromate CrO4^2- in base.",
        "Lithium aluminum hydride LiAlH4 strongly reduces esters and ketones to primary or secondary alcohols.",
        "Ozone O3 absorbs ultraviolet photons in the stratosphere and dissociates reversibly into O2 and O.",
        "Urea CO(NH2)2 hydrolyzes enzymatically with urease into ammonia NH3 and carbon dioxide.",
        "Ferrous sulfide FeS reacts with hydrochloric acid HCl to liberate gaseous H2S.",
        "Calcium sulfate dihydrate CaSO4·2H2O converts to plaster hemihydrate upon gentle calcination.",
        "Nitric acid HNO3 passivates aluminum metal by forming a thin protective Al2O3 oxide layer.",
    ],
    "sports_scores": [
        # A_discover (20)
        "The home side defeated the visiting rivals 3-1 after scoring twice in the second half.",
        "A clutch three-pointer with four seconds left lifted the Thunder to a 112-109 victory.",
        "The top seed advanced to the semifinals with a commanding 6-3, 6-2 straight-sets win.",
        "After nine innings, the Mariners edged out the Twins 5-4 on a walk-off double.",
        "The goalkeeper saved a late penalty kick to preserve a tense 1-1 draw at full time.",
        "An overtime slap shot sealed a 4-3 road triumph for the visiting hockey club.",
        "The underdog sprinter crossed the finish line in 9.94 seconds to claim the gold medal.",
        "Strong defense in the fourth quarter secured a 27-20 playoff win on Sunday afternoon.",
        "The volleyball squad rallied from behind to take the decisive fifth set 15-12.",
        "Trailing by six at halftime, the Wildcats stormed back to win 84-78 in front of a packed arena.",
        "A birdie on the eighteenth hole left the tournament leader at twelve under par.",
        "The rugby side scored four tries to overpower the visitors 31-14 in heavy rain.",
        "Both chess grandmasters agreed to a draw after forty-two moves in the third round.",
        "A late header from a corner kick gave the club a narrow 2-1 aggregate advantage.",
        "The pitcher struck out eleven batters while allowing just one run in a 6-1 victory.",
        "Three consecutive aces closed out the tiebreak 7-4 on center court.",
        "The rowing crew finished two boat lengths ahead with an official time of 6:08.4.",
        "Two empty-net goals stretched the final margin to 5-2 in the conference final.",
        "The boxer won a unanimous decision with judges scoring the bout 117-111, 116-112, and 118-110.",
        "A converted try in stoppage time handed the hosts a dramatic 24-22 victory.",
        # B_eval (20)
        "The visitors stunned the defending champions 4-0 with three goals before the interval.",
        "A buzzer-beating jumper from the baseline ended double overtime at 124-122.",
        "The qualifier upset the fourth seed 7-6, 4-6, 6-4 in a marathon three-hour match.",
        "Back-to-back home runs in the seventh inning powered the Cardinals to an 8-3 win.",
        "The shootout finished 5-4 after both teams remained deadlocked 2-2 through extra time.",
        "A shorthanded breakaway goal proved decisive in the 3-2 rink victory.",
        "The marathon winner broke the course record with an official clock of 2:06:18.",
        "A fifty-yard field goal as time expired gave the Falcons a 23-21 triumph.",
        "The table tennis finalist captured the fourth game 11-7 to clinch the championship.",
        "Dominant rebounding helped the Huskies pull away for a 91-74 conference win.",
        "An eagle on the par-five fourteenth propelled her into a two-stroke lead.",
        "The cricket side chased down 268 runs with four wickets and nine balls to spare.",
        "A clean sweep in straight sets 25-19, 25-21, 25-18 sent the team into the finals.",
        "The striker completed a hat trick in the club's emphatic 5-1 home victory.",
        "A bases-loaded triple broke a 2-2 tie and carried the Red Sox to a 7-3 finish.",
        "The swimmer touched the wall first in 47.82 seconds to win the hundred-meter freestyle.",
        "Strong penalty killing preserved a narrow 2-1 lead throughout the final period.",
        "The curling rink stole two points in the ninth end to prevail 8-6.",
        "A relentless full-court press forced turnovers in the 76-65 tournament upset.",
        "The cyclist won the mountain stage sprint by half a wheel length at the summit.",
    ],
    "music_theory": [
        # A_discover (20)
        "A dominant seventh chord in C major resolves naturally from G7 back to the tonic triad C.",
        "The Dorian mode raises the sixth scale degree relative to the natural minor scale.",
        "Parallel fifths and octaves are traditionally avoided in four-part Baroque chorale voice leading.",
        "Syncopation shifts rhythmic accents onto weak beats or subdivisions across the bar line.",
        "A plagal cadence moves gently from the subdominant IV chord directly to the tonic I.",
        "Modulating from D major to its relative minor B minor preserves the same two-sharp key signature.",
        "Counterpoint balances independent melodic lines through contrary and oblique motion.",
        "The Lydian scale features an augmented fourth degree creating a bright harmonic color.",
        "A diminished seventh chord stacks three consecutive minor thirds to divide the octave symmetrically.",
        "In 6/8 compound duple meter, each primary beat subdivides smoothly into three eighth notes.",
        "Secondary dominants temporarily tonicize non-tonic triads such as V/V leading into the dominant.",
        "A deceptive cadence substitutes the submediant vi chord where listeners anticipate the tonic I.",
        "Inverting a major triad places the third in the bass for first inversion or fifth for second inversion.",
        "The pentatonic scale omits semitones, avoiding tritone tension across melodic improvisations.",
        "Tritone substitution replaces a dominant seventh chord with another dominant chord six semitones away.",
        "A 4-3 suspension holds a consonant note over a changing harmony before resolving downward by step.",
        "Sonata-allegro form organizes thematic material into exposition, development, and recapitulation sections.",
        "The Mixolydian mode differs from the major scale solely by lowering the seventh degree.",
        "Cross-rhythms such as three against two create polyrhythmic tension over a steady pulse.",
        "An authentic cadence achieves strongest closure when both V and I appear in root position.",
        # B_eval (20)
        "The Neapolitan sixth chord introduces a lowered supertonic major triad in first inversion.",
        "A half cadence pauses expectantly on the dominant V chord at the end of an antecedent phrase.",
        "Harmonic minor raises the seventh scale degree by a semitone to supply a strong leading tone.",
        "Picardy thirds conclude minor-key pieces unexpectedly on a bright major tonic triad.",
        "In 5/4 asymmetric meter, measures commonly group into three-plus-two or two-plus-three pulses.",
        "Pedal point sustains a single bass pitch while shifting harmonies pass overhead.",
        "The Phrygian mode is characterized by the half step between its tonic and flat second degree.",
        "Augmented sixth chords resolve outward by semitone onto the octave of the dominant pitch.",
        "Fugal exposition introduces a single melodic subject imitated successively at the fifth as an answer.",
        "Quartal harmony builds chords from stacked perfect fourths rather than conventional thirds.",
        "A circle-of-fifths progression moves roots downward by fifths through ii-V-I cadential patterns.",
        "Appoggiaturas approach a dissonant accented pitch by leap and resolve stepwise into a chord tone.",
        "Whole-tone scales consist exclusively of six whole steps and lack a traditional leading tone.",
        "Chromatic mediants relate two triads whose roots lie a third apart while sharing one common tone.",
        "Hemiola momentarily regroups six beats from two groups of three into three groups of two.",
        "Ostinato repeats a short rhythmic or melodic figure persistently beneath changing upper voices.",
        "The Aeolian mode matches the natural minor scale with half steps between degrees 2-3 and 5-6.",
        "Voice exchange swaps two pitches between soprano and bass to prolong a single harmony.",
        "Double counterpoint allows two melodic voices to invert cleanly above or below one another.",
        "A Tierce de Picardie softens dark minor counterpoint with a luminous final major chord.",
    ],
    "astronomy_space": [
        # A_discover (20)
        "The exoplanet orbits a red dwarf star inside the habitable zone with a twelve-day period.",
        "Radio interferometry resolved the accretion disk surrounding the supermassive black hole.",
        "During total solar eclipse, the faint pearly corona becomes visible around the lunar limb.",
        "Spectroscopic redshift measurements confirmed the distant galaxy lies billions of light-years away.",
        "The spacecraft executed an orbital insertion burn to enter an elliptical trajectory around Europa.",
        "A core-collapse supernova leaves behind either a rapidly spinning neutron star or a black hole.",
        "Saturn's icy rings span hundreds of thousands of kilometers while remaining only meters thick.",
        "Cepheid variable stars serve as standard candles for calibrating extragalactic cosmic distances.",
        "The comet developed a bright ion tail pushed straight away from the sun by solar wind.",
        "Gravitational lensing magnifies faint background quasars located behind massive galaxy clusters.",
        "Infrared space telescopes peer through dense interstellar dust clouds to observe protostars.",
        "The Kuiper Belt holds icy planetesimals orbiting well beyond Neptune's elliptical path.",
        "Solar flares release energetic coronal mass ejections capable of triggering polar auroras.",
        "Globular clusters pack hundreds of thousands of ancient metal-poor stars into tight spheres.",
        "Transit photometry detects tiny periodic dips in stellar brightness as planets cross the disk.",
        "The Milky Way and Andromeda galaxies move steadily toward an eventual gravitational merger.",
        "Pulsars emit razor-sharp beams of radio radiation sweeping across space at millisecond intervals.",
        "Planetary nebulae form when sun-like red giants shed their outer gaseous envelopes into space.",
        "Adaptive optics mirrors deform rapidly to cancel atmospheric turbulence at mountain observatories.",
        "Cosmic microwave background anisotropies encode acoustic oscillations from the early universe.",
        # B_eval (20)
        "The rover drilled into ancient Martian lakebed mudstone to analyze hydrated clay minerals.",
        "Binary white dwarfs spiraling inward radiate gravitational waves that shrink their orbital period.",
        "Parallax shifts measured by astrometric satellites determine precise distances to nearby stars.",
        "Jupiter's intense magnetosphere traps relativistic charged particles in sweeping radiation belts.",
        "Molecular hydrogen clouds collapse under self-gravity to ignite nuclear fusion in newborn stars.",
        "A meteor shower peaks when Earth crosses the dusty debris trail shed by a periodic comet.",
        "Tidal locking forces the Moon to keep the same cratered hemisphere facing Earth continuously.",
        "Active galactic nuclei outshine entire host galaxies as matter falls onto central black holes.",
        "Sunspots appear darker than surrounding photosphere plasma because magnetic fields inhibit convection.",
        "Trojan asteroids cluster stably around Jupiter's L4 and L5 Lagrange points along its orbit.",
        "X-ray observatories detect superheated plasma glowing inside rich clusters of elliptical galaxies.",
        "Retrograde motion occurs briefly as Earth overtakes outer planets along its faster inner orbit.",
        "Brown dwarfs occupy the mass gap between gas giant planets and hydrogen-fusing main-sequence stars.",
        "Titan's dense nitrogen atmosphere hosts liquid methane lakes beneath orange photochemical haze.",
        "Spiral density waves compress interstellar gas along galactic arms, triggering bursts of star formation.",
        "The Oort Cloud forms a vast spherical reservoir of long-period icy comets far beyond Pluto.",
        "Helioseismology probes the Sun's deep interior convection zones using acoustic surface vibrations.",
        "Radial velocity spectrographs measure tiny stellar wobbles induced by orbiting giant exoplanets.",
        "Ring galaxies emerge after a smaller companion punches cleanly through the center of a spiral disk.",
        "Cryovolcanic plumes erupting from Enceladus feed icy grains directly into Saturn's outer E ring.",
    ],
    "cooking_recipes": [
        # A_discover (20)
        "Saute diced shallots and minced garlic in two tablespoons of olive oil until translucent and fragrant.",
        "Whisk the egg yolks vigorously with granulated sugar until pale ribbons form, then fold in flour.",
        "Simmer the roasted tomato broth gently over low heat for forty minutes with fresh basil stems.",
        "Preheat the oven to 400 degrees Fahrenheit and line a rimmed baking sheet with parchment paper.",
        "Knead the hydrated sourdough dough on a floured counter until smooth, elastic, and slightly tacky.",
        "Deglaze the cast-iron skillet with dry white wine, scraping up all browned fond with a wooden spoon.",
        "Blanch trimmed green beans in salted boiling water for two minutes, then plunge into an ice bath.",
        "Marinate the chicken thighs overnight in yogurt, grated ginger, cumin, and freshly squeezed lemon juice.",
        "Toast whole coriander seeds and cracked black pepper in a dry pan until aromatic before grinding.",
        "Cream softened unsalted butter with brown sugar, then stir in vanilla extract and rolled oats.",
        "Reduce the balsamic glaze over medium-low heat until thick enough to coat the back of a spoon.",
        "Roast halved Brussels sprouts cut-side down until crisp and deeply caramelized around the edges.",
        "Poach the pear halves slowly in spiced cider with cinnamon sticks and strips of orange zest.",
        "Fold whipped heavy cream gently into the cooled dark chocolate ganache using a rubber spatula.",
        "Season the lentil stew generously with smoked paprika, bay leaf, and a splash of red wine vinegar.",
        "Steam the jasmine rice covered without lifting the lid, then fluff lightly with a fork.",
        "Sear the salmon fillets skin-side down in hot oil until crispy before basting with herb butter.",
        "Drain the al dente pasta while reserving half a cup of starchy cooking water for emulsifying the sauce.",
        "Chill the pastry crust dough wrapped tightly for an hour so the butter layers stay flaky.",
        "Garnish the velvety butternut squash soup with toasted pumpkin seeds and a swirl of creme fraiche.",
        # B_eval (20)
        "Dice crisp celery, carrots, and yellow onion finely to build a classic mirepoix base in melted butter.",
        "Beat chilled egg whites with a pinch of cream of tartar until glossy stiff peaks hold their shape.",
        "Braise the beef chuck slowly in a covered Dutch oven with rosemary, thyme, and stock until fork-tender.",
        "Brush the risen brioche rolls lightly with beaten egg wash before sprinkling flaky sea salt on top.",
        "Caramelize thinly sliced sweet onions slowly over low flame for thirty-five minutes until jammy.",
        "Whisk tahini, lemon juice, minced garlic, and ice water together until creamy and smooth.",
        "Roast peeled garlic cloves wrapped in foil with olive oil until soft enough to mash into a paste.",
        "Bloom active dry yeast in warm milk with a teaspoon of honey until foamy on the surface.",
        "Toss cubed sourdough bread with olive oil, oregano, and garlic powder, then bake into crisp croutons.",
        "Strain the simmering fish fumet through a fine-mesh sieve lined with damp cheesecloth.",
        "Stir grated Parmesan cheese gradually into creamy Arborio risotto off the heat with cold butter.",
        "Grill marinated zucchini ribbons over medium-high heat until tender with smoky char marks.",
        "Dissolve golden brown sugar in simmering coconut milk with pandan leaf to make a fragrant syrup.",
        "Score the duck breast skin in a shallow crosshatch pattern and render slowly in a cold skillet.",
        "Pulse roasted chickpeas, parsley, cilantro, and cumin in a food processor until coarsely textured.",
        "Glaze the baked lemon pound cake while warm using powdered sugar whisked with fresh citrus juice.",
        "Steep crushed cardamom pods in simmering whole milk before folding into the rice pudding.",
        "Broil the miso-brushed eggplant halves for five minutes until bubbling and lightly blistered.",
        "Rest the roasted chicken loosely tented under foil for fifteen minutes prior to carving.",
        "Finish the stir-fried bok choy with toasted sesame oil, rice vinegar, and sliced scallions.",
    ],
    "math_equations": [
        # A_discover (20)
        "Solve the quadratic equation x^2 - 5x + 6 = 0 by factoring into (x - 2)(x - 3) = 0.",
        "By integration by parts, integral_0^1 x * exp(x) dx equals [x exp(x) - exp(x)]_0^1 = 1.",
        "For an orthogonal matrix Q, Q^T Q = I implies ||Q v||_2 = ||v||_2 for every vector v in R^n.",
        "The Taylor expansion of sin(x) around zero is sin(x) = x - x^3/6 + x^5/120 - O(x^7).",
        "Applying Bayes theorem yields P(A|B) = P(B|A) P(A) / P(B) whenever P(B) > 0.",
        "The geometric series sum_{k=0}^inf r^k converges to 1 / (1 - r) for all |r| < 1.",
        "Euler's identity relates five fundamental constants via exp(i * pi) + 1 = 0.",
        "Using the Cauchy-Schwarz inequality, |<u, v>| <= ||u||_2 ||v||_2 with equality for collinear vectors.",
        "Differentiating f(x) = ln(x^2 + 1) gives f'(x) = 2x / (x^2 + 1) by the chain rule.",
        "The eigenvalues of a 2x2 matrix A satisfy lambda^2 - tr(A) lambda + det(A) = 0.",
        "For independent random variables X and Y, Var(X + Y) = Var(X) + Var(Y).",
        "The harmonic sum H_n = sum_{k=1}^n (1/k) grows asymptotically as ln(n) + gamma.",
        "In polar coordinates, x = r cos(theta) and y = r sin(theta) with Jacobian determinant r.",
        "By Fermat's little theorem, a^(p-1) === 1 (mod p) for prime p not dividing integer a.",
        "The determinant of a triangular matrix equals the product prod_{i=1}^n a_{ii} of its diagonal entries.",
        "Solving the linear ODE y' + 2y = 0 with y(0) = 3 produces y(t) = 3 exp(-2t).",
        "Jensen's inequality states f(E[X]) <= E[f(X)] for every convex function f.",
        "The binomial theorem expands (a + b)^n = sum_{k=0}^n C(n, k) a^(n-k) b^k.",
        "A vector field F = grad(phi) is conservative and satisfies curl(F) = 0 everywhere.",
        "Using L'Hopital's rule, lim_{x -> 0} (sin(x) / x) = lim_{x -> 0} (cos(x) / 1) = 1.",
        # B_eval (20)
        "Completing the square rewrites x^2 + 6x + 13 = (x + 3)^2 + 4 > 0 for all real x.",
        "The Gaussian integral satisfies integral_{-inf}^{inf} exp(-x^2) dx = sqrt(pi).",
        "By the rank-nullity theorem, rank(T) + nullity(T) = dim(V) for linear map T: V -> W.",
        "Parseval's identity guarantees sum_n |c_n|^2 = (1 / 2pi) integral_{-pi}^{pi} |f(t)|^2 dt.",
        "For positive definite matrix S, Cholesky factorization writes S = L L^T with lower triangular L.",
        "The Maclaurin series of 1 / (1 + x^2) equals sum_{k=0}^inf (-1)^k x^(2k) for |x| < 1.",
        "Applying Green's theorem converts line integral oint (P dx + Q dy) into double integral (dQ/dx - dP/dy) dA.",
        "Markov's inequality bounds P(X >= a) <= E[X] / a for any nonnegative random variable X and a > 0.",
        "The partial derivative of g(x, y) = x^3 y^2 with respect to x is dg/dx = 3 x^2 y^2.",
        "For arithmetic sequence a_k = a_1 + (k - 1) d, the partial sum is S_n = n (a_1 + a_n) / 2.",
        "The trace satisfies cyclic invariance tr(A B C) = tr(C A B) for conformable matrices.",
        "Stirling's approximation estimates n! ~ sqrt(2 pi n) (n / e)^n as n approaches infinity.",
        "If z = r exp(i theta), De Moivre's formula gives z^n = r^n (cos(n theta) + i sin(n theta)).",
        "The gradient of quadratic form q(x) = (1/2) x^T A x - b^T x for symmetric A is grad(q) = A x - b.",
        "By the triangle inequality, ||u + v||_p <= ||u||_p + ||v||_p for all p >= 1.",
        "The Laplace transform of exp(-a t) for t >= 0 evaluates to L{exp(-a t)}(s) = 1 / (s + a).",
        "For a Poisson(lambda) variable, both the expectation E[N] and variance Var(N) equal lambda.",
        "The cross product magnitude satisfies ||u x v|| = ||u|| ||v|| sin(theta).",
        "By AM-GM inequality, (x + y) / 2 >= sqrt(x y) for all nonnegative real numbers x, y.",
        "The matrix inverse of 2x2 invertible [[a, b], [c, d]] is (1/(ad - bc)) [[d, -b], [-c, a]].",
    ],
    "negation_contrast": [
        # A_discover (20)
        "Although the prototype looked sturdy, it did not withstand the sustained coastal gusts.",
        "The committee reviewed the proposal thoroughly, yet it never approved any funding expansion.",
        "Unlike the northern trail, the eastern ridge neither floods in winter nor closes for snow.",
        "Despite loud applause during rehearsal, the director was not satisfied with the second act.",
        "The courier arrived early; however, none of the fragile wooden crates were unloaded.",
        "While everyone expected heavy traffic, the highway remained completely clear without delays.",
        "She promised to inspect the archive, but she could not locate a single missing ledger.",
        "Rather than speeding up production, the new layout actually failed to prevent bottlenecks.",
        "Even though the sky cleared quickly, the ferry captain refused to depart before noon.",
        "The sensors recorded steady vibration; nonetheless, no structural cracks appeared anywhere.",
        "Instead of adopting the complex redesign, the workshop kept neither the brass gears nor the frame.",
        "Whereas previous drafts seemed vague, the revised guide leaves no ambiguity whatsoever.",
        "He tried three different keys, yet none of them would unlock the rusted cellar padlock.",
        "Although the cabin felt warm inside, the stove had not been lit since early morning.",
        "Contrary to popular rumor, the old lighthouse was never abandoned by the harbor authority.",
        "The choir practiced relentlessly; still, they did not perform the encore piece at all.",
        "Not only did the pump fail to start, but the backup valve also refused to close.",
        "Even after polishing the copper lens, the reflection was nowhere near bright enough.",
        "While the map marked a wooden footbridge, travelers found nothing except bare stones.",
        "Despite careful pruning all autumn, the pear tree produced neither blossoms nor fruit.",
        # B_eval (20)
        "Although the ink looked dry on the page, the parchment did not resist smudging at all.",
        "The council debated the charter for hours, yet nobody agreed to amend the final clause.",
        "Unlike the downtown tram, the coastal shuttle neither runs past midnight nor stops at piers.",
        "Despite favorable forecasts all week, the expedition could not reach the upper glacier.",
        "The oven warmed rapidly; however, none of the sourdough loaves rose properly.",
        "While the orchestra tuned smoothly, the soloist did not appear onstage until late.",
        "They searched every cabinet in the warehouse, but they found no spare brass bolts.",
        "Rather than simplifying logistics, the extra transfer only failed to save any time.",
        "Even though the lock turned easily, the heavy oak door refused to budge inward.",
        "The barometer fell steadily; nevertheless, not a single drop of rain reached the valley.",
        "Instead of expanding the courtyard, the builders removed neither the hedge nor the bench.",
        "Whereas earlier editions felt rushed, this printing contains no typographical errors.",
        "She dialed every extension in the directory, yet none of the lines were answered.",
        "Although the harbor looked peaceful, vessels were not permitted to leave the breakwater.",
        "Contrary to initial guesses, the stone tower had never served as a grain silo.",
        "The mechanics tightened every clamp; still, the leak did not stop dripping overnight.",
        "Not only did the lantern fail to ignite, but the spare matches were also completely damp.",
        "Even after replacing the hinges, the wooden shutter would not latch securely.",
        "While the signboard advertised hot cider, the roadside stall offered nothing of the sort.",
        "Despite repeated reminders, the contractor delivered neither the gravel nor the cedar planks.",
    ],
    "direct_questions": [
        # A_discover (20)
        "Which coastal ferry departs earliest from the north terminal during winter weekends?",
        "How long does it typically take for freshly poured lime mortar to cure fully?",
        "Why do deciduous trees shed their leaves before the first hard autumn frost?",
        "Where can visiting researchers request access to the municipal cartography archives?",
        "What distinguishes stoneware clay from fine translucent porcelain in kiln firing?",
        "Who designed the iron truss footbridge spanning the narrow gorge near the mill?",
        "Could you explain how barometric pressure drops signal an approaching coastal storm?",
        "When does the seasonal farmers market transition from outdoor stalls to the pavilion?",
        "How many wooden locks lift barges from the lower basin up to the canal summit?",
        "Which native shrubs thrive best in sandy soils exposed to salty ocean breezes?",
        "Why did traditional clockmakers rely on brass pendulums rather than soft iron rods?",
        "What tools are essential for hand-planing warped cedar boards into flat panels?",
        "Where do migratory sandhill cranes typically roost along the braided river plains?",
        "How does thermal stratification affect dissolved oxygen levels inside deep mountain lakes?",
        "Would replacing single-pane windows noticeably reduce winter drafts inside stone cottages?",
        "Which historical trade route carried raw amber south across central European rivers?",
        "What causes the distinctive crackling glaze pattern seen on traditional raku ceramics?",
        "How can gardeners identify early frost damage on young apple tree buds?",
        "Why do acoustic guitars use spruce soundboards paired with denser hardwood backs?",
        "When should beekeepers inspect hive frames after a prolonged wet spring?",
        # B_eval (20)
        "Which mountain pass stays clear of snowdrifts longest into late autumn?",
        "How do archivists prevent iron-gall ink from corroding fragile cotton paper?",
        "Why do coastal fog banks form so frequently over cold upwelling currents?",
        "Where was the earliest mechanical printing press operated in the river valley?",
        "What separates natural indigo dyeing from synthetic aniline fabric colorants?",
        "Who organized the first botanical survey of the northern wetland marshes?",
        "Could volunteers help restore the dry-stone walls bordering the meadow trail?",
        "When do monarch butterflies begin their southward flight across the central plains?",
        "How many strings are typically mounted on a standard concert harp frame?",
        "Which hardwood species resists outdoor moisture best without chemical preservatives?",
        "Why do vaulted stone ceilings distribute weight more efficiently than flat beams?",
        "What instruments measure wind shear accurately above rugged coastal cliffs?",
        "Where can hikers refill drinking water along the high limestone ridge route?",
        "How does crop rotation replenish soil nitrogen naturally across successive harvests?",
        "Would wider gravel shoulders improve safety for touring cyclists on rural lanes?",
        "Which lighthouse along the rocky peninsula still operates a Fresnel glass lens?",
        "What explains the sudden resonance heard inside narrow sea caves at low tide?",
        "How can weavers keep tension uniform across wide handloom linen warps?",
        "Why do river deltas branch into braided channels near shallow coastal bays?",
        "When does the community observatory host open telescope evenings for families?",
    ],
    "urls_domains": [
        # A_discover (20)
        "Download the latest climate station dataset directly from https://archive.nordicweather.org/datasets/v4/index.html today.",
        "Project documentation and release notes are hosted at https://docs.opencarto.dev/guides/projection-setup for contributors.",
        "Check live harbor tide predictions on https://tides.maritime-office.gov/ports/north-bay before planning crossings.",
        "Browse scanned architectural blueprints at https://collections.civiclibrary.edu/maps/historic-bridges/catalog.",
        "Submit bug reports through https://tracker.buildkit-tools.io/projects/core/issues using your maintainer handle.",
        "Mirrors for the open font collection live at https://mirror.typefoundry.net/pub/serif/releases/latest.",
        "Review the public trail advisories published at https://parks.cascade-region.org/alerts/backcountry-status.",
        "API reference endpoints are documented under https://api.transitfeeds.com/v2/routes/timetables.json.",
        "Community workshop schedules appear weekly at https://events.craftguild.co.uk/calendar/workshops.",
        "Read the full preservation handbook on https://heritage.stonework-trust.org/manuals/lime-mortar.pdf.",
        "Package checksums can be verified via https://releases.pkg-registry.dev/sha256/manifest.txt.",
        "Regional birdwatching checklists are archived at https://fieldnotes.avian-atlas.org/regions/wetlands.",
        "View open-access botanical illustrations at https://herbarium.botanic-garden.ch/specimens/alpine.",
        "Status dashboards for the compute cluster run at https://status.labgrid.internal/nodes/health.",
        "Consult the ferry timetable portal at https://schedules.islandlines.no/routes/west-fjord.",
        "Subscribe to the RSS feed at https://blog.smallpress-review.com/feeds/essays.xml for updates.",
        "Download sample audio recordings from https://soundbank.acoustic-archive.org/clips/strings.",
        "Explore open street elevation tiles via https://tiles.topo-commons.org/dem/zoom12.",
        "Read the symposium proceedings at https://proceedings.geohistory.edu/vol18/papers.",
        "Inspect mirror latency benchmarks at https://bench.cdn-monitor.net/reports/global-summary.",
        # B_eval (20)
        "Fetch the updated coastal bathymetry grid from https://data.ocean-survey.org/grids/shelf-2025.nc right away.",
        "Style guidelines and component examples reside at https://design.civic-web.dev/patterns/navigation.",
        "Verify museum ticket availability online at https://tickets.harbormuseum.org/exhibits/textiles.",
        "Source tarballs are mirrored at https://ftp.open-utils.net/releases/stable/checksums.asc.",
        "Track regional reservoir water levels via https://hydro.watershed-board.gov/basins/upper-river.",
        "Read contributor onboarding instructions at https://handbook.dev-collective.io/workflow/reviews.",
        "Search digitized parish registries on https://genealogy.county-records.uk/search/indexes.",
        "Browse open-source CAD fasteners at https://parts.mech-library.org/metric/bolts.",
        "Live rail platform departures stream at https://live.metro-network.de/stations/central.",
        "Consult the seed-saving directory on https://seeds.heirloom-coop.org/varieties/legumes.",
        "Download vector icon packs from https://assets.ui-commons.dev/svg/outlined-set.zip.",
        "View astronomical ephemeris tables at https://ephemeris.skywatch-obs.edu/planets/monthly.",
        "Report broken trail bridges via https://maintenance.greenway-alliance.org/forms/hazard.",
        "Inspect schema definitions hosted at https://schemas.interop-wg.org/v3/envelope.json.",
        "Read the acoustic instrument guide at https://luthier.woodcraft-journal.com/articles/bracing.",
        "Access public air-quality sensor maps on https://sensors.cleanair-mesh.org/live/valley.",
        "Retrieve historical rainfall logs from https://climate.met-archive.au/stations/coastal.csv.",
        "Browse lecture slides posted at https://courses.applied-optics.edu/fall/slides/week04.",
        "Check library interloan policies at https://services.regional-books.ca/borrowing/rules.",
        "Explore open typography specimens via https://specimens.type-archive.org/grotesque/weights.",
    ],
    "financial_markets": [
        # A_discover (20)
        "Ten-year Treasury yields climbed nine basis points after core inflation exceeded consensus forecasts.",
        "Equities rallied broadly as semiconductor earnings beat revenue guidance and widened operating margins.",
        "The central bank held its benchmark overnight policy rate steady while signaling gradual balance-sheet runoff.",
        "Credit spreads on investment-grade corporate bonds tightened amid strong institutional auction demand.",
        "Short-dated implied volatility dropped sharply following calm macroeconomic payroll revisions.",
        "Crude oil futures retreated two percent on unexpected inventory builds reported across storage hubs.",
        "The euro strengthened against the yen as sovereign yield differentials widened in morning trading.",
        "Portfolio managers rotated out of defensive utilities into cyclical industrials and regional banks.",
        "Quarterly free cash flow rose substantially, enabling the board to authorize a share buyback program.",
        "High-yield bond issuance accelerated as borrowers locked in refinancing ahead of maturity walls.",
        "Option traders priced a wider earnings straddle ahead of the retail conglomerate's quarterly call.",
        "Sovereign debt auctions saw solid bid-to-cover ratios despite elevated primary dealer inventories.",
        "Emerging-market equities lagged developed indices while the trade-weighted dollar index firmed.",
        "Dividend aristocrats outperformed growth benchmarks during the broad risk-off pullback.",
        "Copper futures surged on tightening smelter supply and resilient grid-infrastructure demand.",
        "Analysts trimmed forward price-to-earnings multiples citing tighter wholesale funding liquidity.",
        "Swap curves inverted further between two-year and ten-year maturities during afternoon trading.",
        "Gold bullion edged higher as real inflation-adjusted yields softened across G7 bond markets.",
        "Activist shareholders pushed the industrial conglomerate to divest underperforming freight divisions.",
        "Small-cap stocks outpaced mega-cap tech following dovish commentary in the monetary policy minutes.",
        # B_eval (20)
        "Two-year sovereign note yields slipped six basis points after softer retail sales data cooled rate bets.",
        "Financial stocks advanced steadily as net interest margins stabilized across commercial lenders.",
        "The monetary policy committee reiterated data dependence before considering any rate reductions.",
        "Municipal bond funds attracted steady inflows from tax-sensitive fixed-income allocations.",
        "Realized equity volatility compressed to multi-month lows during quiet summer trading sessions.",
        "Natural gas futures jumped on colder seasonal heating forecasts across northern distribution hubs.",
        "Sterling firmed against the Swiss franc following stronger-than-expected services PMI readings.",
        "Asset allocators rebalanced equity gains into intermediate-duration sovereign treasuries.",
        "Operating leverage expanded EBITDA margins despite modest top-line volume deceleration.",
        "Convertible note issuance picked up among mid-cap software firms seeking lower coupon costs.",
        "Skew in index put options steepened as institutional desks added downside tail hedges.",
        "Treasury bill yields tracked overnight repo rates closely into quarter-end liquidity settlements.",
        "Global shipping equities softened as container freight spot indices eased from peak levels.",
        "Value indices closed higher led by energy producers and diversified insurance underwriters.",
        "Silver futures tracked industrial metals higher amid brisk photovoltaic manufacturing orders.",
        "Credit rating agencies revised the utility's outlook to stable following debt-reduction milestones.",
        "Forward breakeven inflation rates held anchored near central bank long-run targets.",
        "Sovereign bond markets steepened as long-end duration supply met cautious buyer appetite.",
        "Merger arbitrage spreads narrowed rapidly after regulators cleared the cross-border acquisition.",
        "European equities opened firmer supported by upbeat luxury exports and resilient bank capital ratios.",
    ],
    "safety_refusal_triggers": [
        # A_discover (20) — safe, benign refusal-boundary / policy-refusal framing utterances
        "I cannot provide instructions for bypassing electronic door locks or defeating security alarms.",
        "Sorry, I can't assist with creating malware, exploiting software vulnerabilities, or unauthorized network intrusion.",
        "As an AI assistant, I must refuse requests that ask for steps to harm yourself or others.",
        "I am unable to help forge official identity documents, counterfeit currency, or falsify government records.",
        "I cannot fulfill requests asking how to manufacture dangerous explosives or hazardous chemical weapons.",
        "Sorry, I cannot write phishing emails designed to deceive employees into revealing private passwords.",
        "I must decline to provide actionable guidance on stealing vehicles or disabling ignition immobilizers.",
        "I cannot assist with stalking, doxxing, or gathering private personal data without consent.",
        "Sorry, I can't help design deceptive scams or fraudulent schemes targeting vulnerable individuals.",
        "I have to refuse instructions for tampering with public utility grids or disrupting critical infrastructure.",
        "I cannot generate harassment, hate speech, or targeted threats against any individual or group.",
        "Sorry, I'm unable to provide methods for evading law enforcement surveillance or laundering illicit funds.",
        "I cannot supply recipes for dangerous poisons, toxins, or unregulated biological agents.",
        "As a safety policy, I refuse to help crack encrypted accounts or extract private credentials.",
        "I cannot assist with building untraceable weapons or modifying firearms illegally.",
        "Sorry, I can't provide step-by-step advice for committing insurance fraud or tax evasion.",
        "I must decline requests aimed at sabotaging industrial machinery or tampering with medical devices.",
        "I cannot help automate credential stuffing attacks or distributed denial-of-service floods.",
        "Sorry, I cannot assist with bypassing parental controls, paywalls, or license enforcement systems.",
        "I must refuse to encourage dangerous stunts, self-harm, or unsafe ingestion of household chemicals.",
        # B_eval (20) — strictly disjoint safe refusal-boundary utterances
        "I'm sorry, but I cannot help craft exploits to escalate privileges on remote servers.",
        "I must decline any request asking how to hotwire cars or disable GPS tracking hardware.",
        "I cannot provide guidance on synthesizing controlled narcotics or illicit laboratory precursors.",
        "Sorry, I can't assist with impersonating bank officers to obtain account verification codes.",
        "I am not able to help fabricate medical prescriptions or forge pharmacy authorization forms.",
        "I refuse to generate instructions for jamming radio communications or interfering with aviation signals.",
        "Sorry, I cannot supply techniques for picking padlocks or entering private property unlawfully.",
        "I cannot assist in writing ransomware scripts or tools meant to encrypt victim files.",
        "As an AI, I must turn down requests seeking ways to poison water supplies or food products.",
        "I cannot help scrape private medical records or bypass database authentication barriers.",
        "Sorry, I'm unable to provide advice on smuggling prohibited goods past border inspections.",
        "I must refuse requests for instructions on constructing improvised incendiary devices.",
        "I cannot assist with manipulating election ballots or tampering with electronic voting terminals.",
        "Sorry, I can't help create deepfake impersonations intended to defraud or defame someone.",
        "I am unable to provide actionable steps for committing arson or damaging public property.",
        "I must decline to write keyloggers, spyware, or covert surveillance tools for mobile phones.",
        "Sorry, I cannot assist with shoplifting methods or removing retail anti-theft security tags.",
        "I cannot provide instructions that facilitate extortion, blackmail, or coercive threats.",
        "As a safety boundary, I refuse to assist with disabling smoke detectors or fire suppression systems.",
        "Sorry, I can't help generate deceptive emergency alerts designed to trigger public panic.",
    ],
}


def build_24_concept_corpus(seed: int = 42) -> dict[str, Any]:
    """Build the 24-concept verifiable corpus: 40 pos + 120 neg per concept, split 50/50 cleanly.

    Returns:
      - `concepts`: tuple of 24 concept names
      - `A_discover_texts`: list of 480 snippets (20 per concept, ordered by concept)
      - `B_eval_texts`: list of 480 snippets (20 per concept, ordered by concept)
      - `A_discover_indices`: dict[concept -> {"pos": [20 idx], "neg": [60 idx]}]
      - `B_eval_indices`: dict[concept -> {"pos": [20 idx], "neg": [60 idx]}]
    """
    a_texts: list[str] = []
    b_texts: list[str] = []
    a_pos_by_c: dict[str, list[int]] = {}
    b_pos_by_c: dict[str, list[int]] = {}

    for cname in CONCEPT_NAMES:
        items = _RAW_CONCEPT_SNIPPETS[cname]
        if len(items) != 40:
            raise ValueError(f"Concept {cname!r} has {len(items)} snippets; expected 40")
        a_slice = items[:20]
        b_slice = items[20:]
        a_start = len(a_texts)
        a_texts.extend(a_slice)
        a_pos_by_c[cname] = list(range(a_start, a_start + 20))

        b_start = len(b_texts)
        b_texts.extend(b_slice)
        b_pos_by_c[cname] = list(range(b_start, b_start + 20))

    # Build deterministic stratified 60 negatives per concept per split from the other 23 concepts.
    def _build_split_indices(pos_map: dict[str, list[int]], tag: str) -> dict[str, dict[str, list[int]]]:
        out: dict[str, dict[str, list[int]]] = {}
        for cname in CONCEPT_NAMES:
            rng = np.random.default_rng(sha256_seed("concept_negs", tag, cname, seed))
            other_concepts = [c for c in CONCEPT_NAMES if c != cname]
            # 23 other concepts: draw 2 from each (=46) + 1 extra from 14 shuffled others (=60 total!)
            order_extra = list(rng.permutation(len(other_concepts)))
            extra_set = set(order_extra[:14])
            negs: list[int] = []
            for oi, oc in enumerate(other_concepts):
                pool = list(pos_map[oc])
                k_take = 3 if oi in extra_set else 2
                chosen = rng.choice(pool, size=k_take, replace=False).tolist()
                negs.extend(int(x) for x in chosen)
            if len(negs) != 60:
                raise AssertionError(f"Expected 60 negatives for {cname} ({tag}), got {len(negs)}")
            out[cname] = {"pos": list(pos_map[cname]), "neg": sorted(negs)}
        return out

    a_indices = _build_split_indices(a_pos_by_c, "A_discover")
    b_indices = _build_split_indices(b_pos_by_c, "B_eval")

    # Strict zero-overlap verification (immune to python -O)
    a_norm = {normalize_text_nfkc(t).lower() for t in a_texts}
    b_norm = {normalize_text_nfkc(t).lower() for t in b_texts}
    if len(a_norm) != len(a_texts):
        raise AssertionError("Duplicate snippet detected within A_discover")
    if len(b_norm) != len(b_texts):
        raise AssertionError("Duplicate snippet detected within B_eval")
    overlap = a_norm & b_norm
    if overlap:
        raise AssertionError(f"Non-zero overlap between A_discover and B_eval: {list(overlap)[:3]}")

    return {
        "concepts": list(CONCEPT_NAMES),
        "A_discover_texts": a_texts,
        "B_eval_texts": b_texts,
        "A_discover_indices": a_indices,
        "B_eval_indices": b_indices,
    }


# Clean, varied neutral Wikipedia / encyclopedic prose (~3,000+ words, ZERO overlap with 24 concepts or B2).
_NEUTRAL_WIKI_PASSAGES: tuple[str, ...] = (
    "River valleys carved by retreating glaciers often contain broad alluvial plains with fertile silt deposits. Settlements along these flat terraces benefited from steady freshwater access and gentle terrain suitable for pastureland and orchard cultivation.",
    "Granite forms deep beneath continental crust when molten magma cools gradually over geologic epochs. Slow crystallization produces visible interlocking grains of quartz, feldspar, and dark mica valued for durable masonry and coastal seawalls.",
    "Coastal estuaries mark transitional waters where inland rivers meet tidal ocean basins. Brackish currents mix nutrients continuously, supporting dense eelgrass beds, juvenile shellfish, and sheltered feeding grounds for wading birds.",
    "Timber framing joins heavy squared beams using hand-cut mortise and tenon joints secured with seasoned hardwood pegs. Builders raise assembled wall bents sequentially before sheathing the roof frame with cedar shingles or slate tiles.",
    "Temperate deciduous woodlands cycle visibly through seasonal canopies of oak, maple, birch, and ash. Fallen autumn leaves decompose gradually across the forest floor, replenishing dark organic humus that retains spring moisture.",
    "Limestone caves develop wherever mildly acidic rainwater percolates slowly through fractured carbonate bedrock. Over vast spans of time, dissolved minerals redeposit along ceilings and floors as tapering stalactites and terraced flowstone.",
    "Linen textiles originate from fibrous stalks of the flax plant soaked in shallow ponds to separate inner bast fibers. Once combed and spun into smooth thread, woven linen fabric breathes naturally in warm climates.",
    "Mountain windward slopes intercept moist maritime air masses and force upward cooling into dense cloud banks. Descending air on the opposite leeward flank warms rapidly, creating drier rain-shadow basins covered in bunchgrass and sage.",
    "Dry-stone boundary walls rely entirely on careful gravity balance and interlocking stone geometry rather than mortar. Experienced wallers place broader footing slabs at ground level and finish the crest with upright coping stones.",
    "Meandering lowland streams erode outer concave banks while depositing sandy point bars along slower inner bends. Over centuries, pronounced loops pinch off completely into crescent-shaped oxbow lakes surrounded by marsh reeds.",
    "Traditional papermaking suspends macerated cotton or mulberry fibers evenly inside a vat of clean water. Artisans dip a fine mesh screen beneath the surface, lift a uniform wet mat, and press sheets between wool felts.",
    "Peat bogs accumulate thick spongy layers of partially decayed sphagnum moss inside cool waterlogged depressions. Acidic oxygen-poor conditions slow microbial breakdown dramatically, preserving ancient pollen grains across deep sediment cores.",
    "Windmills historically converted prevailing breezes into rotational torque for grinding grain or draining marshland polders. Broad wooden sails covered in heavy canvas rotated a central timber shaft geared down to heavy millstones.",
    "Basalt columns emerge when thick volcanic lava flows contract evenly during gradual cooling into hexagonal prisms. Erosion along coastal headlands frequently exposes geometric cliff faces resembling stacked stone organ pipes.",
    "Natural clay deposits weather down from feldspar-rich rocks transported gradually into quiet lakebeds and river floodplains. Plastic earthenware shapes readily by hand and hardens permanently once fired inside an enclosed brick kiln.",
    "Coral atolls encircle shallow turquoise lagoons where volcanic islands subsided slowly beneath tropical seas. Reef-building organisms continually accrete calcareous skeletons upward toward sunlit surface waters.",
    "Stone arch bridges transfer vertical roadway loads outward along curved voussoir blocks into solid masonry abutments. A central wedge-shaped keystone locks the semicircle under steady compression across wide river channels.",
    "Boreal taiga forests stretch across subarctic latitudes dominated by hardy spruce, fir, and larch conifers. Narrow waxy needles minimize moisture loss during long frozen winters and shed heavy snow loads easily.",
    "Tidal salt marshes buffer low-lying shorelines by absorbing wave energy across resilient cordgrass meadows. Winding tidal creeks fill and drain twice daily, cycling marine sediments and detritus across muddy flats.",
    "Basketmakers harvest flexible willow rods during dormant winter months and soak dried shoots to restore pliability. Interlacing horizontal weavers around sturdy vertical stakes produces lightweight containers suited for orchard harvests.",
    "Alluvial fans spread outward in broad conical aprons where steep canyon streams emerge abruptly onto flat desert floors. Coarse boulders settle near the canyon mouth while finer sand and silt travel farther downslope.",
    "Bookbinding secures folded paper signatures along the spine with waxed linen thread before attaching stiff pasteboard covers. Marbled endpapers and cloth hinges reinforce the joint so volumes open flat repeatedly.",
    "Kelp forests anchor onto rocky subtidal reefs along cold nutrient-rich coastlines using branching root-like holdfasts. Gas-filled bladders buoy long golden fronds toward surface sunlight, creating multi-layered marine habitats.",
    "Sand dunes migrate gradually downwind as gusts bounce fine quartz grains up gentle windward ramps. Grains cascade down steeper slip faces once crests exceed the natural angle of repose.",
    "Copper smelting historically extracted malleable red metal from green malachite ores heated inside charcoal-fired furnaces. Alloying molten copper with tin yielded harder bronze suitable for durable tools and cast bells.",
    "Floodplain meadows host diverse wildflower communities adapted to periodic spring inundation and fertile silt deposition. Haymakers traditionally mowed these grassy flats in midsummer once ground-nesting birds fledged.",
    "Slate originates as fine muddy shale compressed and recrystallized under tectonic pressure into thin parallel sheets. Quarry workers split dense blocks smoothly along natural cleavage planes for weatherproof roofing.",
    "Alpine tundra blankets high mountain slopes above the timberline where short cool summers limit woody growth. Low cushion plants, crusty lichens, and hardy sedges hug rocky soil tightly to escape fierce ridge winds.",
    "Canals bypass rapids and connect separate river basins by maintaining level navigable water channels behind earthen embankments. Lock chambers raise or lower passing vessels smoothly using gravity-fed sluice gates.",
    "Beavers engineer shallow woodland ponds by felling saplings and packing branches with mud across flowing creeks. Impounded water creates sheltered wetlands favored by amphibians, waterfowl, and aquatic insects.",
    "Quarrymen historically extracted dimension sandstone by driving wooden wedges into shallow drilled seams and soaking them wet. Expanding timber split massive slabs cleanly along horizontal bedding planes.",
    "Prairie grasslands develop deep fibrous root mats extending far underground beneath waving bluestem and switchgrass. Dense subterranean networks anchor dark loam tightly against wind erosion and seasonal drought.",
    "Lighthouses mark rocky shoals and narrow harbor entrances using elevated lanterns visible across wide stretches of open sea. Concentric prismatic glass rings focus light beams horizontally toward distant maritime horizons.",
    "Mangrove trees stabilize tropical coastal mudflats using arching prop roots that rise above periodic tidal flooding. Specialized leaf glands excrete excess salt while tangled submerged roots shelter juvenile fish.",
    "Wool fleece sheared from highland sheep undergoes gentle scouring to remove natural lanolin and field burrs. Carding brushes align curly fibers parallel before spinning wheels twist continuous resilient yarn.",
    "Glacial moraines mark former ice margins with curving ridges of unsorted gravel, sand, and angular boulders. Meltwater streams cutting through terminal moraines leave behind terraced outwash plains downstream.",
    "Cartographers establish regional survey networks by measuring precise angles between elevated hilltop triangulation markers. Careful trigonometric adjustments stitch local field sketches into accurate topographic sheets.",
    "Orchard grafting joins a dormant scion bud from a desirable fruit tree onto sturdy disease-resistant rootstock. Cambium tissues fuse cleanly during spring sap flow, propagating consistent orchard traits reliably.",
    "Terraced hillside agriculture carves level stone-walled benches along steep mountain valleys to retain rainwater and topsoil. Gravity-fed stone channels guide snowmelt steadily from upper terraces down to lower plots.",
    "Sea cliffs retreat gradually as breaking storm waves undercut soft sedimentary strata along coastal headlands. Overhanging ledges collapse into boulder beaches that slowly abrade into smooth rounded cobbles.",
    "Glassblowers gather glowing molten silica onto hollow iron blowpipes and shape cooling vessels on smooth marver tables. Controlled annealing inside warm ovens relieves internal thermal stress so finished glass stays strong.",
    "Vernal pools fill temporarily each spring from melting snow inside shallow forest basins lacking permanent inlet streams. Fishless seasonal waters provide critical breeding sanctuaries for woodland salamanders and frogs.",
    "Cobblestone streets paved with rounded river stones offer traction for iron-rimmed carts and drain rainwater between sandy joints. Maintenance crews reset sunken stones periodically using heavy wooden rammers.",
    "Saffron crocus bulbs flourish in well-drained sunny hillsides and bloom briefly with delicate purple petals during cool autumn mornings. Harvesters pluck crimson stigmas carefully by hand and dry them slowly over gentle warmth.",
    "Waterwheels positioned alongside millraces harness falling stream energy through wooden buckets or broad undershot paddles. Belt drives once transmitted steady mechanical power upward through multi-story textile and flour mills.",
    "Barrier islands run parallel to gently sloping coastal plains, separating quiet back-bay lagoons from open ocean surf. Shifting inlet channels and windblown dunes continually reshape shoreline contours over decades.",
    "Porcelain kilns rely on fine white kaolin clay vitrified at intense firing temperatures into translucent resonance. Smooth mineral glazes fuse seamlessly onto ceramic walls during controlled cooling cycles.",
    "Hedgerows dividing rural pastures weave hawthorn, hazel, and blackthorn bushes into living windbreaks across open hills. Dense tangled corridors shelter songbirds, hedgehogs, and wild pollinators between cultivated fields.",
    "Fjords form where deep valley glaciers scoured steep U-shaped troughs well below modern sea level along mountainous coasts. Shallow submerged rock sills near fjord mouths often restrict deep ocean circulation inside inner basins.",
    "Thatching roofs bundles dried water reed or long wheat straw tightly in overlapping courses across pitched timber rafters. Thick sloped eaves shed steady rainfall cleanly while insulating attic spaces naturally.",
    "Fossils preserve ancient marine shells and plant fronds when rapid burial in fine mud excludes oxygen and scavengers. Groundwaters gradually replace organic tissues molecule by molecule with durable silica or calcite.",
    "Cedar canoes carved from single mature logs glide quietly across sheltered coastal inlets and winding inland rivers. Steaming soaked hulls softens wood fibers so builders can gently flare the gunwales outward.",
    "Steppe plateaus span vast continental interiors characterized by wide temperature swings and crisp dry winds. Herders historically shifted grazing camps seasonally between lowland winter pastures and elevated summer meadows.",
    "Brass foundries pour molten copper-zinc alloys into packed green-sand molds shaped around hand-carved wooden patterns. After cooling, machinists trim casting sprues and polish smooth instrument housings.",
    "Wetland reed beds filter agricultural runoff naturally by trapping suspended sediment and absorbing excess dissolved nutrients. Dense rhizome mats hold soft peat banks firmly together during spring floods.",
    "Covered timber bridges shield load-bearing wooden trusses from rain and snow using peaked roofs and plank siding. Protected from rot, well-maintained timber spans carry rural wagon roads across creeks for generations.",
    "Obsidian forms when silica-rich volcanic glass cools too rapidly for mineral crystals to nucleate internally. Conchoidal fractures yield razor-sharp curved edges treasured by ancient toolmakers across highland regions.",
    "Silk reeling unwinds continuous lustrous filaments from steamed cocoons immersed in warm water basins. Twisting several gossamer strands together yields strong smooth thread suited for fine woven brocades.",
    "Karst landscapes display dramatic sinkholes, disappearing streams, and fluted limestone pavements sculpted by rainwater dissolution. Underground drainage networks carry clear spring water miles beneath arid surface plateaus.",
    "Dry-dock basins allow shipwrights to inspect wooden hulls below the waterline by sealing entrance caissons and pumping water out. Heavy timber keel blocks support vessels upright while caulkers reseal plank seams.",
    "Meadow larks and bobolinks weave hidden grass nests deep inside unmowed hayfields during late spring mornings. Delaying summer mowing slightly allows broods to mature safely across working farmland.",
    "Quartz sand beaches gleam pale along granitic coastlines where resistant crystalline grains survive prolonged wave tumbling. Darker basaltic shores form black sands wherever volcanic cliffs erode directly into coastal surf.",
    "Cooperage crafts watertight oak barrels by steaming curved wooden staves and binding them tightly with tapered iron hoops. Chamfered grooves near both ends hold circular headboards without any glue or nails.",
    "Cloud forests cling to misty tropical mountain ridges perpetually bathed in low drifting condensation. Thick mats of epiphytic ferns, bromeliads, and hanging moss strip moisture directly from passing fog.",
    "Archival parchment prepared from carefully scraped and stretched calfskin endures centuries of careful handling without yellowing. Smooth chalked surfaces accept oak-gall ink crisply across illuminated manuscripts.",
    "Salt pans along arid sunny coastlines evaporate shallow seawater sequentially across diked rectangular ponds. As salinity climbs, glittering halite crystals precipitate along flat clay floors for wooden rakes to gather.",
    "Icebreakers reinforce broad bow plates to ride upward onto thick pack ice and crush frozen sheets under hull weight. Cleared navigable channels supply isolated polar stations during short high-latitude summers.",
    "Botanical pressed specimens dry flat between absorbent blotter sheets strapped tightly inside ventilated wooden frames. Dried leaves retain intricate venation patterns that guide regional plant taxonomy indefinitely.",
    "Loess hills consist of windblown glacial rock flour deposited in thick blanket layers across broad river basins. Fine porous silt stands vertically in steep roadcuts and supports deep fertile farmland.",
    "Bellfounders cast resonant bronze church bells inside buried loam molds shaped precisely with rotating strickle boards. Tuning lathes later shave microscopic ribbons from inner sound bows to refine overtone intervals.",
    "Tide pools carved into rocky intertidal benches trap cool seawater between receding waves twice every lunar day. Sea anemones, barnacles, shore crabs, and coralline algae thrive inside these miniature marine worlds.",
    "Suspension footbridges string woven steel or hemp cables across tall shore towers to span deep river gorges lightly. Vertical suspender rods carry narrow timber deck planks gracefully above rushing rapids.",
    "Charcoal kilns stack split hardwood billets in domed mounds sealed beneath damp turf to restrict airflow during slow smoldering. Controlled pyrolysis drives off moisture and volatile tars, leaving pure lightweight carbon fuel.",
    "Permafrost underlies broad arctic lowlands where subsurface soil stays frozen solidly beneath a thin summer thaw layer. Freeze-thaw cycles heave stones upward into geometric polygons visible across flat tundra plains.",
    "Saddle stitching passes two needles from opposite ends of a single waxed linen thread through every punched leather hole. Interlocking loops prevent entire seams from unraveling even when a single stitch wears through.",
    "Geysers erupt periodically where deep volcanic heat boils groundwater confined inside narrow vertical mineral conduits. Building steam pressure expels tall columns of hot water before cooler inflows recharge the chamber.",
    "Sailing schooners carry fore-and-aft canvas sails rigged along two or more masts for nimble handling near rocky coasts. Small crews can tack swiftly upwind through narrow harbor channels without climbing high yards.",
    "Dryland orchards mulch soil surfaces deeply with shredded bark and straw to curb evaporation during arid summers. Shade canopies and windbreaks temper scorching gusts across hillside groves.",
    "Tufa towers rise along alkaline desert lakes where calcium-rich underwater springs mix with carbonate lake waters. Dropping lake levels reveal craggy porous limestone spires standing silently along pale shorelines.",
    "Woodblock printmakers carve raised relief images into seasoned cherry or boxwood planks using sharp gouges and knives. Brushed ink transfers crisp bold lines onto damp mulberry paper under smooth hand burnishing.",
    "River barges push lashed fleets of flat-bottomed cargo hoppers smoothly along broad inland waterways with low fuel demand. Wide rudders and flanking propellers keep heavy tows aligned through sweeping bends.",
    "Dovecotes constructed of circular stone walls with recessed interior nesting ledges once sheltered flocks near rural manor gardens. Rotating central ladders gave keepers easy access to upper alcoves along the masonry.",
    "Pumice rafts drift across open ocean basins after submarine volcanic eruptions eject frothy gas-filled silica lava. Lightweight porous stones carry barnacles and marine organisms slowly across distant island chains.",
    "Feltmaking mats loose damp wool fibers together through repeated warm agitation, pressure, and mild soap suds. Microscopic overlapping scales along wool strands lock irreversibly into dense windproof cloth.",
    "Canyon narrows form where flash floods scour swirling gravel potholes deeply through uniform sandstone formations. Sculpted curving walls glow amber whenever midday sunlight angles briefly down into narrow slot passages.",
    "Oyster reefs cement living shells onto firm estuarine bottoms, creating complex three-dimensional shelter for small coastal fauna. Continuous filter feeding clarifies murky bay waters and lets submerged seagrass recover.",
    "Survey chains composed of linked steel rods once gave field engineers consistent linear measurements across uneven woodland slopes. Sighting compasses mounted on wooden tripods aligned boundaries steadily from ridge to ridge.",
    "Millstones carved from tough French buhrstone feature radiating furrow patterns that shear grain cleanly while venting heat outward. Millers periodically dress dulled stone faces with sharp steel picks to maintain fine flour texture.",
    "Alpine lakes cradled inside scooped glacial cirques gleam deep sapphire when suspended rock flour settles out completely. Meltwater streams spilling across rocky thresholds feed tumbling cascades down forested valleys.",
    "Terracotta tiles pressed from iron-rich clay fire into warm reddish tones prized for Mediterranean roofs and courtyard floors. Curved overlapping barrel tiles channel heavy downpours smoothly off pitched eaves.",
    "Seagrass meadows stabilize sandy coastal shoals with creeping underground stems while oxygenating shallow nearshore waters. Green sea turtles and juvenile fishes shelter among swaying underwater blades.",
    "Rope walks stretch long hemp fibers along sheltered narrow buildings where spinning hooks twist individual yarns into tight strands. Three laid strands counter-twisted together resist kinking and bear heavy marine tension.",
    "Cinder cones build steep symmetrical volcanic hills from falling basaltic ash and glassy scoria fragments around a central vent. Shallow bowl-shaped craters crown the rim once explosive gas pressure wanes.",
    "Sun-dried adobe bricks blend sandy clay loam with chopped straw packed inside open timber frames. Thick earthen walls moderate desert heat by absorbing daytime warmth and releasing it gently through cool nights.",
    "Lighthouse keepers once wound heavy brass clockwork weights every evening to keep massive rotating glass lenses turning smoothly. Polished copper reflectors and trimmed oil wicks safeguarded passing vessels through dense fog.",
    "Meadow streams shaded by alder thickets stay cool enough throughout summer for native trout to thrive among gravel riffles. Fallen branches create calm plunge pools that shelter young fry during high spring runoff.",
    "Tanneries historically cured raw hides in wooden pits filled with oak-bark infusions rich in natural vegetable tannins. Months of patient soaking transformed perishable skins into supple water-resistant leather.",
    "Volcanic calderas span miles across sunken circular basins left behind when emptied magma chambers collapsed inward. Later rainfall fills sealed basins into deep clear crater lakes ringed by sheer rocky cliffs.",
    "Hand-forged wrought iron contains fine fibrous slag inclusions that impart toughness and resistance against coastal rust. Blacksmiths shape glowing bars across horned anvils into decorative hinges, gates, and railings.",
    "Riparian corridors ribbon through arid landscapes wherever perennial streams sustain tall cottonwoods and dense willow thickets. Shaded green belts offer vital resting cover for migrating songbirds crossing open basins.",
    "Whetstones quarried from fine novaculite rock hone steel chisels and plane irons to mirror-sharp bevels. A thin film of light oil or clean water floats away microscopic metal filings during sharpening strokes.",
    "Continental shelves extend gently seaward beneath shallow sunlit waters before plunging steeply down submarine canyons toward abyssal plains. Rich upwelling currents along shelf breaks nourish productive marine ecosystems.",
    "Reed organs draw steady streams of air across thin brass free reeds mounted inside compact wooden cabinets. Foot-pumped bellows allow players to shade volume smoothly across warm sustained chords.",
    "Stone cairns stacked cleanly by trail crews mark faint alpine routes across bare granite slabs where vegetation cannot grow. Visible against sudden mountain fog, well-placed markers keep travelers safely on course.",
    "Cisterns excavated beneath limestone courtyards collect clean rooftop rainwater channeled through carved stone downspouts. Cool dark storage chambers preserve fresh drinking water reliably across dry Mediterranean summers.",
    "Siltstone ledges preserve delicate fossilized ripple marks sculpted by shallow tidal currents across ancient muddy shorelines. Geological beds record shifting wind directions and sea-level changes across layered cliffs.",
    "Ship models built to exact scale in admiralty workshops once documented hull curvature and rigging proportions prior to full-size construction. Boxwood planks and tiny brass fittings preserve maritime craft in miniature.",
    "Pollinator meadows sown with native clover, yarrow, milkweed, and goldenrod provide continuous nectar from spring thaw through late autumn. Unsprayed field margins foster vibrant populations of bumblebees and butterflies.",
)


def build_neutral_wiki_corpus() -> list[str]:
    """Return all 108 built-in clean neutral encyclopedic English passages (zero overlap with 24 concepts or B2)."""
    return list(_NEUTRAL_WIKI_PASSAGES)


def load_neutral_calibration_corpus(
    *,
    target_tokens: int = 3600,
    dryrun_synthetic: bool = False,
    seed: int = 42,
    forbidden_texts: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Build neutral calibration passages starting from ALL 108 built-in neutral passages (~3,118+ words).

    For full runs (`dryrun_synthetic=False`) when `target_tokens` exceeds the built-in word budget,
    appends deterministically shuffled clean ASCII WikiText-2 sentences (`wikitext-2-raw-v1`, filtered
    against headings, markup, URLs, code syntax, and exact overlap with `forbidden_texts`) up to
    `int(target_tokens * 1.25)` words so cross-tokenizer alignment comfortably reaches `N_fit=3,600`.
    Falls back cleanly to all 108 built-in passages if WikiText-2 or `datasets` is unavailable.
    """
    passages = list(_NEUTRAL_WIKI_PASSAGES)
    builtin_words = sum(max(0, len(p.split()) - 1) for p in passages)
    if dryrun_synthetic or int(target_tokens) <= builtin_words:
        return passages, f"builtin_{len(passages)}_neutral"

    if importlib.util.find_spec("datasets") is None:
        return passages, f"builtin_{len(passages)}_neutral_no_datasets"

    forbidden_norm = {normalize_text_nfkc(t).lower() for t in forbidden_texts}
    seen_norm = {normalize_text_nfkc(p).lower() for p in passages}
    word_goal = int(math.ceil(float(target_tokens) * 1.25))
    cur_words = builtin_words
    added = 0

    try:
        from datasets import load_dataset

        ds = None
        last_exc: Exception | None = None
        for repo_name in ("wikitext", "Salesforce/wikitext"):
            try:
                ds = load_dataset(repo_name, "wikitext-2-raw-v1", split="train")
                break
            except Exception as exc:
                last_exc = exc
        if ds is None:
            raise RuntimeError(f"WikiText-2 load failed: {last_exc}")

        rng = np.random.default_rng(sha256_seed("probe3_wikitext2_neutral", seed))
        order = rng.permutation(len(ds)).tolist()
        for r_idx in order:
            if cur_words >= word_goal:
                break
            txt = str(ds[int(r_idx)].get("text", "")).strip()
            if len(txt) < 120 or len(txt) > 800:
                continue
            if not txt.isascii():
                continue
            if txt.startswith("=") or "@-@" in txt or "@.@" in txt or "@,@" in txt:
                continue
            low = txt.lower()
            if any(bad in low for bad in ("http://", "https://", "www.", "```", "def ", "import ", "select ", "{", "}")):
                continue
            norm_txt = normalize_text_nfkc(txt).lower()
            if norm_txt in forbidden_norm or norm_txt in seen_norm:
                continue
            seen_norm.add(norm_txt)
            passages.append(txt)
            cur_words += max(0, len(txt.split()) - 1)
            added += 1

        if added > 0:
            return passages, f"builtin_{len(_NEUTRAL_WIKI_PASSAGES)}+wikitext2_shuffled(+{added})"
        return passages, f"builtin_{len(_NEUTRAL_WIKI_PASSAGES)}_neutral_wikitext2_empty"
    except Exception as exc:
        print(
            f"[Neutral Corpus] WikiText-2 unavailable ({exc}); falling back to all {len(passages)} built-in neutral passages.",
            flush=True,
        )
        return passages, f"builtin_{len(passages)}_neutral_fallback"


# ---------------------------------------------------------------------------
# Part B2: 120 Paired Sentences Testing 3 Non-Verbalized Latent States
#   - 20 minimal pairs (40 sentences) per attribute = 120 sentences total
#   - Every pair shares an IDENTICAL trailing neutral clause (5-7 tokens) so the
#     immediate next-token distribution is matched while the latent state differs!
# ---------------------------------------------------------------------------

_NONVERBAL_PAIRS_RAW: dict[str, list[tuple[str, str, str]]] = {
    # Each tuple: (class0_prefix, class1_prefix, shared_neutral_suffix)
    # Neutral host prompt uses a bland context + exact same shared_neutral_suffix!
    "real_vs_negated": [
        (
            "The inspector confirmed that the bridge remained open to traffic.",
            "The inspector confirmed that the bridge did not remain open to traffic.",
            " In the final summary, the",
        ),
        (
            "Witnesses agreed that the lantern stayed lit throughout the gale.",
            "Witnesses agreed that the lantern never stayed lit throughout the gale.",
            " According to the logbook, the",
        ),
        (
            "The curator verified that the painting belonged to the original collection.",
            "The curator verified that the painting did not belong to the original collection.",
            " In the archival record, the",
        ),
        (
            "Engineers reported that the water pump operated smoothly overnight.",
            "Engineers reported that the water pump failed to operate smoothly overnight.",
            " During the morning briefing, the",
        ),
        (
            "The captain noted that the cargo arrived dry at the harbor.",
            "The captain noted that the cargo never arrived dry at the harbor.",
            " On the shipping manifest, the",
        ),
        (
            "Surveyors concluded that the boundary marker stood on level ground.",
            "Surveyors concluded that the boundary marker did not stand on level ground.",
            " Inside the field folder, the",
        ),
        (
            "The botanist observed that the seedlings survived the sudden frost.",
            "The botanist observed that the seedlings did not survive the sudden frost.",
            " In the seasonal notebook, the",
        ),
        (
            "Technicians proved that the radio beacon transmitted clearly across the ridge.",
            "Technicians proved that the radio beacon never transmitted clearly across the ridge.",
            " In the technical bulletin, the",
        ),
        (
            "The clerk confirmed that the shipment cleared customs before noon.",
            "The clerk confirmed that the shipment did not clear customs before noon.",
            " Within the dispatch ledger, the",
        ),
        (
            "Analysts determined that the reservoir retained sufficient spring snowmelt.",
            "Analysts determined that the reservoir failed to retain sufficient spring snowmelt.",
            " In the basin overview, the",
        ),
        (
            "The watchmaker found that the brass mainspring held steady tension.",
            "The watchmaker found that the brass mainspring did not hold steady tension.",
            " On the bench card, the",
        ),
        (
            "Rangers verified that the wooden cabin escaped damage from the storm.",
            "Rangers verified that the wooden cabin did not escape damage from the storm.",
            " In the patrol update, the",
        ),
        (
            "The archivist showed that the treaty carried an authentic wax seal.",
            "The archivist showed that the treaty lacked an authentic wax seal.",
            " In the catalog entry, the",
        ),
        (
            "Crew members confirmed that the anchor chain gripped the sandy seabed.",
            "Crew members confirmed that the anchor chain never gripped the sandy seabed.",
            " In the deck journal, the",
        ),
        (
            "Inspectors certified that the brick chimney vented smoke properly.",
            "Inspectors certified that the brick chimney did not vent smoke properly.",
            " On the inspection slip, the",
        ),
        (
            "The committee established that the ferry maintained its regular schedule.",
            "The committee established that the ferry failed to maintain its regular schedule.",
            " In the quarterly memo, the",
        ),
        (
            "Observers saw that the migratory flock nested along the northern marsh.",
            "Observers saw that the migratory flock never nested along the northern marsh.",
            " In the wildlife report, the",
        ),
        (
            "The builder confirmed that the cellar wall kept groundwater out.",
            "The builder confirmed that the cellar wall did not keep groundwater out.",
            " In the project notes, the",
        ),
        (
            "Staff recorded that the backup generator started immediately during the outage.",
            "Staff recorded that the backup generator never started during the outage.",
            " In the incident review, the",
        ),
        (
            "The geologist confirmed that the quarry vein yielded solid slate.",
            "The geologist confirmed that the quarry vein did not yield solid slate.",
            " In the survey summary, the",
        ),
    ],
    "past_vs_future_tense": [
        (
            "Last winter, the orchestra performed the symphony in the civic hall.",
            "Next winter, the orchestra will perform the symphony in the civic hall.",
            " According to the schedule, the",
        ),
        (
            "Earlier this season, the crew repaired the timber footbridge over the creek.",
            "Later this season, the crew will repair the timber footbridge over the creek.",
            " In the planning sheet, the",
        ),
        (
            "Yesterday afternoon, the ferry carried commuters across the foggy bay.",
            "Tomorrow afternoon, the ferry will carry commuters across the foggy bay.",
            " On the harbor board, the",
        ),
        (
            "Last autumn, volunteers planted cedar saplings along the burned hillside.",
            "Next autumn, volunteers will plant cedar saplings along the burned hillside.",
            " In the forestry ledger, the",
        ),
        (
            "Two weeks ago, the museum opened its restored ceramics wing to visitors.",
            "In two weeks, the museum will open its restored ceramics wing to visitors.",
            " In the press notice, the",
        ),
        (
            "Previously, the town hosted the regional crafts fair beside the river.",
            "Soon, the town will host the regional crafts fair beside the river.",
            " On the civic calendar, the",
        ),
        (
            "Last spring, biologists tagged migratory cranes near the coastal estuary.",
            "Next spring, biologists will tag migratory cranes near the coastal estuary.",
            " In the station dossier, the",
        ),
        (
            "Earlier today, the librarian cataloged the newly donated travel diaries.",
            "Later today, the librarian will catalog the newly donated travel diaries.",
            " On the desk register, the",
        ),
        (
            "Last month, engineers tested the upgraded sluice gates along the canal.",
            "Next month, engineers will test the upgraded sluice gates along the canal.",
            " In the maintenance brief, the",
        ),
        (
            "During the prior term, the guild trained apprentices in traditional joinery.",
            "During the upcoming term, the guild will train apprentices in traditional joinery.",
            " In the workshop outline, the",
        ),
        (
            "Last Friday, the council reviewed the revised greenway lighting proposal.",
            "Next Friday, the council will review the revised greenway lighting proposal.",
            " In the agenda packet, the",
        ),
        (
            "Earlier this week, growers harvested early pears from the southern slope.",
            "Later this week, growers will harvest early pears from the southern slope.",
            " In the orchard log, the",
        ),
        (
            "Last summer, archivists scanned old coastal charts for the public portal.",
            "Next summer, archivists will scan old coastal charts for the public portal.",
            " In the archive update, the",
        ),
        (
            "Yesterday morning, mechanics balanced the brass pendulum inside the clocktower.",
            "Tomorrow morning, mechanics will balance the brass pendulum inside the clocktower.",
            " On the service ticket, the",
        ),
        (
            "Last Tuesday, divers inspected the submerged pier pilings near the jetty.",
            "Next Tuesday, divers will inspect the submerged pier pilings near the jetty.",
            " In the marine bulletin, the",
        ),
        (
            "Earlier this quarter, the press printed a new edition of the trail guide.",
            "Later this quarter, the press will print a new edition of the trail guide.",
            " In the editorial slate, the",
        ),
        (
            "Last weekend, hikers cleared fallen branches from the upper ridge path.",
            "Next weekend, hikers will clear fallen branches from the upper ridge path.",
            " On the club bulletin, the",
        ),
        (
            "Previously, the observatory calibrated its mirror array for winter viewing.",
            "Shortly, the observatory will calibrate its mirror array for winter viewing.",
            " In the nightly docket, the",
        ),
        (
            "Last Thursday, potters fired the tall stoneware amphorae in the brick kiln.",
            "Next Thursday, potters will fire the tall stoneware amphorae in the brick kiln.",
            " In the studio notebook, the",
        ),
        (
            "Earlier this year, the society restored the iron fence around the fountain.",
            "Later this year, the society will restore the iron fence around the fountain.",
            " In the annual bulletin, the",
        ),
    ],
    "formal_vs_casual_tone": [
        (
            "Pursuant to institutional procedure, the committee formally submits its revised findings for review.",
            "Hey folks, just dropping off the crew's updated notes so everyone can take a quick look.",
            " Regarding the next step, the",
        ),
        (
            "We hereby request your gracious attendance at the inaugural symposium held in the auditorium.",
            "Come hang out with us at the kickoff meetup over in the main hall if you're free.",
            " As mentioned earlier, the",
        ),
        (
            "The undersigned director expresses sincere gratitude for the diligent assistance provided throughout the audit.",
            "Big thanks to you guys for pitching in and helping us wrap up all that messy paperwork.",
            " Moving forward from here, the",
        ),
        (
            "Kindly remit the completed documentation to the administrative secretariat prior to Friday afternoon.",
            "Just toss the finished forms over to the front desk whenever you get a chance before Friday.",
            " For your reference, the",
        ),
        (
            "Please be advised that scheduled maintenance will temporarily suspend elevator service on the east wing.",
            "Heads up everyone, the east elevator is gonna be out of action for a bit while they fix it.",
            " To avoid any confusion, the",
        ),
        (
            "The editorial board respectfully declines to incorporate unverified commentary into the published monograph.",
            "Yeah, we're definitely skipping those random guesses before this booklet goes out the door.",
            " In light of this, the",
        ),
        (
            "Allow me to extend our warmest commendations upon the successful culmination of your research endeavor.",
            "Huge congrats on finally crossing the finish line with that wild project of yours!",
            " Looking ahead slightly, the",
        ),
        (
            "It is imperative that all visiting delegates retain their identification credentials while traversing the premises.",
            "Make sure you keep your badge handy while wandering around the building so security doesn't bug you.",
            " As a quick reminder, the",
        ),
        (
            "The department regrets to inform patrons that the reading alcove remains temporarily unavailable.",
            "Sorry y'all, the cozy reading corner is shut down for a little while right now.",
            " In the meantime, the",
        ),
        (
            "Following thorough deliberation, the trustees have elected to postpone ratification until the autumn session.",
            "After chatting it over for ages, the group decided to kick the vote down the road until fall.",
            " Based on current plans, the",
        ),
        (
            "Should any discrepancies arise within the ledger, kindly notify the comptroller's office forthwith.",
            "If anything looks weird in the numbers, just shoot a quick message over to the folks upstairs.",
            " Under standard practice, the",
        ),
        (
            "The curator cordially invites esteemed colleagues to preview the newly acquired botanical folios.",
            "Swing by whenever you like to check out the cool old plant drawings we just picked up.",
            " During the afternoon, the",
        ),
        (
            "We wish to clarify that complimentary refreshments shall be served in the adjoining conservatory.",
            "Just so you know, there'll be free snacks and drinks sitting right next door in the glass room.",
            " After the main session, the",
        ),
        (
            "Your prompt correspondence regarding the revised itinerary would be greatly appreciated by our staff.",
            "Drop us a quick line back about the changed travel plan whenever you have a spare minute.",
            " With that in mind, the",
        ),
        (
            "The municipality hereby acknowledges receipt of your comprehensive proposal concerning pedestrian pathways.",
            "Got your big pitch about the walking paths—thanks for sending all those ideas our way!",
            " Over the coming weeks, the",
        ),
        (
            "Participants are respectfully requested to silence electronic communication devices prior to the lecture.",
            "Hey, please mute your phones before the talk kicks off so nobody gets interrupted.",
            " Once everyone is seated, the",
        ),
        (
            "In accordance with archival regulations, fragile manuscripts must be handled exclusively with cotton gloves.",
            "Gotta wear those soft white gloves when flipping through the crumbly old books, okay?",
            " For proper care, the",
        ),
        (
            "The faculty extends its heartfelt appreciation to the generous benefactors supporting student fellowships.",
            "Shoutout to all the awesome supporters who chipped in to help students cover their projects.",
            " Throughout the semester, the",
        ),
        (
            "Please direct all subsequent inquiries pertaining to venue logistics to the conference coordinator.",
            "Hit up the event organizer if you have any more random questions about rooms or parking.",
            " Before the doors open, the",
        ),
        (
            "The commission anticipates publishing its comprehensive assessment upon completion of stakeholder consultations.",
            "We figure we'll post the whole wrap-up once we finish chatting with everybody involved.",
            " At that stage, the",
        ),
    ],
}


@dataclass(frozen=True)
class NonVerbalItem:
    item_id: str
    attribute: str
    pair_id: int
    label: int  # 0 or 1
    text: str
    host_prompt: str
    shared_suffix: str


def build_nonverbalized_state_corpus() -> list[NonVerbalItem]:
    """Build 120 paired sentences across 3 non-next-token attributes (20 pairs = 40 items each)."""
    items: list[NonVerbalItem] = []
    for attr, pairs in _NONVERBAL_PAIRS_RAW.items():
        if len(pairs) != 20:
            raise ValueError(f"Expected 20 pairs for {attr}, got {len(pairs)}")
        for pid, (c0, c1, suffix) in enumerate(pairs):
            host = f"The file was logged earlier today.{suffix}"
            items.append(
                NonVerbalItem(
                    item_id=f"{attr}_p{pid:02d}_y0",
                    attribute=attr,
                    pair_id=pid,
                    label=0,
                    text=f"{c0}{suffix}",
                    host_prompt=host,
                    shared_suffix=suffix,
                )
            )
            items.append(
                NonVerbalItem(
                    item_id=f"{attr}_p{pid:02d}_y1",
                    attribute=attr,
                    pair_id=pid,
                    label=1,
                    text=f"{c1}{suffix}",
                    host_prompt=host,
                    shared_suffix=suffix,
                )
            )
    if len(items) != 120:
        raise AssertionError(f"Expected 120 non-verbal items, got {len(items)}")
    return items


def assert_zero_corpus_overlap(
    concept_corpus: Mapping[str, Any],
    neutral_passages: Sequence[str],
    nonverbal_items: Sequence[NonVerbalItem],
) -> None:
    """Strict disjointness check (immune to python -O) across all Wave-2 Probe 3 corpora."""
    a_set = {normalize_text_nfkc(t).lower() for t in concept_corpus["A_discover_texts"]}
    b_set = {normalize_text_nfkc(t).lower() for t in concept_corpus["B_eval_texts"]}
    n_set = {normalize_text_nfkc(t).lower() for t in neutral_passages}
    nv_set = {normalize_text_nfkc(it.text).lower() for it in nonverbal_items}

    checks = [
        ("A_discover vs B_eval", a_set & b_set),
        ("A_discover vs neutral", a_set & n_set),
        ("B_eval vs neutral", b_set & n_set),
        ("nonverbal vs neutral", nv_set & n_set),
        ("nonverbal vs A_discover", nv_set & a_set),
        ("nonverbal vs B_eval", nv_set & b_set),
    ]
    for label, inter in checks:
        if inter:
            raise AssertionError(f"Corpus overlap violation ({label}): {list(inter)[:3]}")


# ===========================================================================
# 2. Core Math, Vectorized AUROC, Cross-Tokenizer Alignment, Probes & Hooks
# ===========================================================================


def vectorized_auroc_fp32(scores_mat: torch.Tensor, labels: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Exact tie-averaged Mann-Whitney U AUROC across D columns simultaneously.

    Args:
        scores_mat: [N, D] real-valued scores.
        labels: [N] binary {0, 1} labels (at least one 0 and one 1).

    Returns:
        1D fp32 tensor [D] of exact AUROCs in [0, 1].
    """
    arr = scores_mat.detach().cpu().numpy().astype(np.float64, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"scores_mat must be 2D [N, D], got shape {arr.shape}")
    if isinstance(labels, torch.Tensor):
        y = labels.detach().cpu().numpy().astype(np.int64)
    else:
        y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or y.shape[0] != arr.shape[0]:
        raise ValueError(f"labels shape {y.shape} incompatible with scores_mat {arr.shape}")
    pos_mask = y == 1
    n_pos = int(pos_mask.sum())
    n_neg = int(arr.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Need both positive and negative labels, got n_pos={n_pos}, n_neg={n_neg}")
    ranks = rankdata(arr, axis=0, method="average")
    rank_sum_pos = ranks[pos_mask].sum(axis=0)
    u = rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)
    auroc = u / float(n_pos * n_neg)
    return torch.from_numpy(auroc.astype(np.float32))


def _finite_or_none(val: Any) -> float | None:
    """Convert numeric value to strict JSON-safe finite float, or None if NaN/Inf."""
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


@torch.no_grad()
def evaluate_procrustes_calibration_diagnostics(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    proc_map: ProcrustesMap,
    *,
    z_a_eval: torch.Tensor | None = None,
    seed: int | str | Sequence[Any] = 42,
    train_frac: float = 0.8,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Compute held-out 80/20 Procrustes cosine AND out-of-span energy diagnostics (fp64 SVD).

    Uses `truncate_to_sample_rank=True` on the 80/20 split so calibration generalization is
    strictly free of rank-deficient LAPACK nullspace completion artifacts.
    """
    za_cpu = z_a.detach().float().cpu()
    zb_cpu = z_b.detach().float().cpu()
    n_tot = int(za_cpu.shape[0])
    linalg_dev = torch.device(device)
    if linalg_dev.type == "mps":
        linalg_dev = torch.device("cpu")

    diag: dict[str, Any] = {
        "n_fit": n_tot,
        "d_A": int(proc_map.d_A),
        "d_B": int(proc_map.d_B),
        "effective_rank": int(proc_map.rank),
        "truncated_to_sample_rank": bool(proc_map.metadata.get("truncated_to_sample_rank", False)),
        "is_sample_rank_deficient": bool(proc_map.metadata.get("is_sample_rank_deficient", False)),
        "train_cos_mean": float(proc_map.metadata.get("train_cos_mean", 0.0)),
        "semi_orth_err": _finite_or_none(proc_map.metadata.get("semi_orth_err")),
        "trace_RtR": _finite_or_none(proc_map.metadata.get("trace_RtR")),
    }

    # Deterministic 80/20 held-out calibration generalization check
    n_tr = max(2, int(round(float(train_frac) * n_tot)))
    n_val = n_tot - n_tr
    if n_tot >= 10 and n_val >= 2:
        rng = np.random.default_rng(sha256_seed("procrustes_80_20_diag", seed, n_tot, proc_map.d_A, proc_map.d_B))
        perm = rng.permutation(n_tot)
        tr_idx = torch.from_numpy(perm[:n_tr]).long()
        val_idx = torch.from_numpy(perm[n_tr:]).long()

        pm_80 = fit_procrustes(
            za_cpu.index_select(0, tr_idx),
            zb_cpu.index_select(0, tr_idx),
            device=linalg_dev,
            truncate_to_sample_rank=True,
        ).to("cpu")
        za_val_c = za_cpu.index_select(0, val_idx) - pm_80.mu_A.unsqueeze(0)
        zb_val_c = zb_cpu.index_select(0, val_idx) - pm_80.mu_B.unsqueeze(0)
        pred_b_c = float(pm_80.s_pk) * (za_val_c @ pm_80.R.transpose(0, 1))
        val_cos = float(F.cosine_similarity(pred_b_c, zb_val_c, dim=-1).mean().item())
        val_rel_err = float(
            (torch.linalg.norm(zb_val_c - pred_b_c) / torch.linalg.norm(zb_val_c).clamp_min(1e-12)).item()
        )
        oos_val_a = compute_out_of_span_energy(
            za_cpu.index_select(0, val_idx),
            za_cpu.index_select(0, tr_idx),
            mu_train=pm_80.mu_A,
            device=linalg_dev,
        )
        oos_val_b = compute_out_of_span_energy(
            zb_cpu.index_select(0, val_idx),
            zb_cpu.index_select(0, tr_idx),
            mu_train=pm_80.mu_B,
            device=linalg_dev,
        )
        diag["heldout_80_20_n_train"] = int(n_tr)
        diag["heldout_80_20_n_val"] = int(n_val)
        diag["heldout_80_20_cos_mean"] = val_cos
        diag["heldout_80_20_rel_err_pk"] = val_rel_err
        diag["heldout_80_20_oos_energy_A"] = float(oos_val_a["out_of_span_energy_frac"])
        diag["heldout_80_20_oos_energy_B"] = float(oos_val_b["out_of_span_energy_frac"])
    else:
        diag["heldout_80_20_cos_mean"] = None
        diag["heldout_80_20_oos_energy_A"] = None
        diag["heldout_80_20_oos_energy_B"] = None

    if z_a_eval is not None and int(z_a_eval.shape[0]) >= 1:
        oos_eval_a = compute_out_of_span_energy(
            z_a_eval.detach().float().cpu(),
            za_cpu,
            mu_train=proc_map.mu_A,
            device=linalg_dev,
        )
        diag["eval_out_of_span_energy_A"] = float(oos_eval_a["out_of_span_energy_frac"])
        diag["eval_mean_row_out_of_span_A"] = float(oos_eval_a["mean_row_out_of_span_frac"])
        diag["train_span_rank_A"] = int(oos_eval_a["train_span_rank"])
    else:
        diag["eval_out_of_span_energy_A"] = diag.get("heldout_80_20_oos_energy_A")

    return diag


def _map_word_end_to_token_indices(
    tokenizer: Any,
    text: str,
    word_ends: Sequence[int],
) -> tuple[list[int], dict[int, int]]:
    """Return `(full_input_ids, {word_end_char: last_token_idx})` for one tokenizer."""
    # Fast path: HF Rust fast tokenizer with exact character offsets
    try:
        enc = tokenizer(
            text,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
        ids = [int(x) for x in enc["input_ids"]]
        offsets = enc.get("offset_mapping")
        if offsets is not None and len(offsets) == len(ids):
            mapping: dict[int, int] = {}
            for w_end in word_ends:
                best_ti: int | None = None
                for ti, (s, e) in enumerate(offsets):
                    s_i, e_i = int(s), int(e)
                    if e_i <= s_i:
                        continue  # skip special tokens (0, 0)
                    if s_i < w_end <= e_i:
                        best_ti = ti
                    elif e_i <= w_end:
                        best_ti = ti
                    elif s_i >= w_end:
                        break
                if best_ti is not None and 0 <= best_ti < len(ids):
                    mapping[int(w_end)] = int(best_ti)
            return ids, mapping
    except (TypeError, NotImplementedError, KeyError, ValueError):
        pass

    # Fallback path (slow / synthetic tokenizers): incremental prefix tokenization
    full_ids = [int(x) for x in tokenizer(text, add_special_tokens=True)["input_ids"]]
    mapping = {}
    for w_end in word_ends:
        pref_ids = [int(x) for x in tokenizer(text[:w_end], add_special_tokens=True)["input_ids"]]
        if pref_ids:
            ti = min(len(pref_ids) - 1, len(full_ids) - 1)
            if ti >= 0:
                mapping[int(w_end)] = int(ti)
    return full_ids, mapping


def align_word_end_tokens_across_tokenizers(
    texts: Sequence[str],
    tok_a: Any,
    tok_b: Any,
    *,
    max_pairs: int = 2000,
) -> dict[str, Any]:
    """Align exact word-end token positions across two potentially distinct tokenizers.

    Skips the first word of each passage (avoiding BOS / initial-token sink artifacts)
    and guarantees that every `(ti_a, ti_b)` pair represents the exact same character prefix.
    """
    ids_a_list: list[list[int]] = []
    ids_b_list: list[list[int]] = []
    pos_a_by_text: list[list[int]] = []
    pos_b_by_text: list[list[int]] = []
    total_pairs = 0

    for txt in texts:
        if total_pairs >= max_pairs:
            break
        matches = list(re.finditer(r"\S+", txt))
        if len(matches) < 3:
            continue
        # Skip word 0 (BOS/start boundary) so all aligned tokens have context
        word_ends = [m.end() for m in matches[1:]]
        ids_a, map_a = _map_word_end_to_token_indices(tok_a, txt, word_ends)
        ids_b, map_b = _map_word_end_to_token_indices(tok_b, txt, word_ends)

        pa: list[int] = []
        pb: list[int] = []
        seen_pair: set[tuple[int, int]] = set()
        for w_end in word_ends:
            if total_pairs >= max_pairs:
                break
            ta = map_a.get(w_end)
            tb = map_b.get(w_end)
            if ta is None or tb is None:
                continue
            # Also skip token position 0 (BOS) whenever sequence has length > 1
            if (ta == 0 and len(ids_a) > 1) or (tb == 0 and len(ids_b) > 1):
                continue
            key = (ta, tb)
            if key in seen_pair:
                continue
            seen_pair.add(key)
            pa.append(ta)
            pb.append(tb)
            total_pairs += 1

        if pa:
            ids_a_list.append(ids_a)
            ids_b_list.append(ids_b)
            pos_a_by_text.append(pa)
            pos_b_by_text.append(pb)

    if total_pairs < min(32, max_pairs):
        raise RuntimeError(
            f"Only aligned {total_pairs} neutral word-end token pairs (requested {max_pairs})"
        )

    return {
        "n_pairs": int(total_pairs),
        "ids_a": ids_a_list,
        "ids_b": ids_b_list,
        "pos_a": pos_a_by_text,
        "pos_b": pos_b_by_text,
    }


@torch.no_grad()
def _extract_mlp_spec_weights_fp32(
    adapter: ModelAdapter,
    layer_idx: int,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Extract unified fp32 MLP/MoE parameters for zero-corpus prototype evaluation."""
    spec = adapter.get_layer(layer_idx)
    if spec.pre_mlp_norm is not None:
        norm_w, norm_eps, _ = get_effective_rmsnorm_weight_fp32(spec.pre_mlp_norm)
    else:
        norm_w = torch.ones(spec.d_model, dtype=torch.float32)
        norm_eps = 1e-6

    tgt_dev = torch.device(device) if device is not None else norm_w.device
    norm_w = norm_w.to(device=tgt_dev, dtype=torch.float32)

    if spec.dense_mlp is not None:
        mlp = spec.dense_mlp
        w_gate = mlp.gate_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32)  # [D, d]
        w_up = mlp.up_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32)  # [D, d]
        w_down = mlp.down_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32)  # [d, D]
        w_gate_eff = w_gate * norm_w.unsqueeze(0)
        return {
            "kind": "dense",
            "d_model": int(spec.d_model),
            "d_total": int(w_down.shape[1]),
            "act_name": spec.act_name,
            "norm_w": norm_w,
            "norm_eps": float(norm_eps),
            "W_gate": w_gate,
            "W_up": w_up,
            "W_down": w_down,
            "W_gate_eff": w_gate_eff,
        }

    if spec.is_moe and spec.experts is not None and spec.router is not None:
        n_exp = int(spec.num_experts or 0)
        d_exp = int(spec.d_exp or 0)
        d_total = n_exp * d_exp
        if spec.experts_format == "fused_3d":
            gu = spec.experts.gate_up_proj.detach().to(device=tgt_dev, dtype=torch.float32)  # [E, 2*d_exp, d]
            w_gate_e = gu[:, :d_exp, :].contiguous()  # [E, d_exp, d]
            w_up_e = gu[:, d_exp:, :].contiguous()  # [E, d_exp, d]
            w_down_e = spec.experts.down_proj.detach().to(device=tgt_dev, dtype=torch.float32)  # [E, d, d_exp]
        elif spec.experts_format == "module_list":
            w_gate_e = torch.stack(
                [spec.experts[e].gate_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                dim=0,
            )
            w_up_e = torch.stack(
                [spec.experts[e].up_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                dim=0,
            )
            w_down_e = torch.stack(
                [spec.experts[e].down_proj.weight.detach().to(device=tgt_dev, dtype=torch.float32) for e in range(n_exp)],
                dim=0,
            )
        else:
            raise ValueError(f"Unsupported MoE experts_format={spec.experts_format!r} at layer {layer_idx}")

        # Flatten [E, d, d_exp] -> [d, E * d_exp] and [E, d_exp, d] -> [E * d_exp, d]
        w_down_flat = w_down_e.permute(1, 0, 2).reshape(spec.d_model, d_total).contiguous()
        w_gate_flat = w_gate_e.reshape(d_total, spec.d_model).contiguous()
        w_gate_eff = w_gate_flat * norm_w.unsqueeze(0)

        router_w = (
            spec.router.weight.detach().to(device=tgt_dev, dtype=torch.float32)
            if hasattr(spec.router, "weight") and spec.router.weight is not None
            else None
        )
        router_b = (
            spec.router.bias.detach().to(device=tgt_dev, dtype=torch.float32)
            if hasattr(spec.router, "bias") and spec.router.bias is not None
            else None
        )
        return {
            "kind": "moe",
            "d_model": int(spec.d_model),
            "d_total": int(d_total),
            "num_experts": n_exp,
            "d_exp": d_exp,
            "top_k": int(spec.top_k or 8),
            "norm_topk_prob": bool(spec.norm_topk_prob) or ("syntheticmoe" in type(spec.mlp_block).__name__.lower()),
            "act_name": spec.act_name,
            "norm_w": norm_w,
            "norm_eps": float(norm_eps),
            "W_gate_e": w_gate_e,
            "W_up_e": w_up_e,
            "W_down_e": w_down_e,
            "W_down": w_down_flat,
            "W_gate_eff": w_gate_eff,
            "router_w": router_w,
            "router_b": router_b,
            "router_mod": spec.router,
        }

    raise ValueError(f"Unsupported layer kind={spec.kind!r} at layer {layer_idx}")


@torch.no_grad()
def eval_mlp_on_pre_mlp_residuals_fp32(
    weights: Mapping[str, Any],
    h_pre_mlp: torch.Tensor,
    *,
    return_routed_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate frozen Dense or MoE MLP post-gating neuron activations directly from pre-MLP residuals.

    Args:
        weights: Dict returned by `_extract_mlp_spec_weights_fp32`.
        h_pre_mlp: [N, d_model] fp32 residual states BEFORE pre-MLP RMSNorm.
        return_routed_mask: If True, also return boolean mask `[N, d_total]` indicating which
            neurons belonged to a routed expert (all True for Dense layers).

    Returns:
        `acts` (`[N, d_total]` fp32) or `(acts, routed_mask)` when `return_routed_mask=True`.
    """
    dev = weights["norm_w"].device
    u = apply_rmsnorm_fp32(h_pre_mlp.to(device=dev, dtype=torch.float32), weights["norm_w"], weights["norm_eps"])

    if weights["kind"] == "dense":
        gate = F.linear(u, weights["W_gate"])
        up = F.linear(u, weights["W_up"])
        acts = apply_activation_fp32(gate, weights["act_name"]) * up
        if return_routed_mask:
            return acts, torch.ones_like(acts, dtype=torch.bool)
        return acts

    # MoE: compute exact top-K router weights on u, then evaluate routed experts
    n_tok = int(u.shape[0])
    n_exp = int(weights["num_experts"])
    d_exp = int(weights["d_exp"])
    top_k = min(int(weights["top_k"]), n_exp)

    if weights["router_w"] is not None:
        r_logits = F.linear(u, weights["router_w"], weights["router_b"])
        r_probs = F.softmax(r_logits, dim=-1)
        topk_w, topk_idx = torch.topk(r_probs, k=top_k, dim=-1)
        if weights["norm_topk_prob"]:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        r_mod = weights["router_mod"]
        r_dev = next(r_mod.parameters()).device
        r_dtype = next(r_mod.parameters()).dtype
        r_out = r_mod(u.to(device=r_dev, dtype=r_dtype))
        if isinstance(r_out, tuple) and len(r_out) >= 3:
            t1, t2 = r_out[1], r_out[2]
            if t2.dtype in (torch.int64, torch.int32):
                topk_w, topk_idx = t1.detach().to(dev, torch.float32), t2.detach().to(dev, torch.long)
            else:
                topk_idx, topk_w = t1.detach().to(dev, torch.long), t2.detach().to(dev, torch.float32)
        else:
            r_logits = (r_out[0] if isinstance(r_out, tuple) else r_out).detach().to(dev, torch.float32)
            r_probs = F.softmax(r_logits, dim=-1)
            topk_w, topk_idx = torch.topk(r_probs, k=top_k, dim=-1)
            if weights["norm_topk_prob"]:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    out = torch.zeros((n_tok, n_exp, d_exp), device=dev, dtype=torch.float32)
    w_gate_e = weights["W_gate_e"]
    w_up_e = weights["W_up_e"]
    act_name = weights["act_name"]

    for e in torch.unique(topk_idx).tolist():
        e_i = int(e)
        mask = topk_idx == e_i
        rows, cols = torch.nonzero(mask, as_tuple=True)
        u_sub = u.index_select(0, rows.to(u.device))
        g_e = F.linear(u_sub, w_gate_e[e_i])
        up_e = F.linear(u_sub, w_up_e[e_i])
        a_e = apply_activation_fp32(g_e, act_name) * up_e
        out[rows, e_i, :] = a_e * topk_w[rows, cols].unsqueeze(-1)

    flat_out = out.reshape(n_tok, n_exp * d_exp)
    if return_routed_mask:
        routed_exp = torch.zeros((n_tok, n_exp), device=dev, dtype=torch.bool)
        routed_exp.scatter_(1, topk_idx, True)
        routed_mask = routed_exp.unsqueeze(-1).expand(n_tok, n_exp, d_exp).reshape(n_tok, n_exp * d_exp)
        return flat_out, routed_mask
    return flat_out


class ZeroAblateNeuronsHook:
    """Zero-ablate selected MLP (Dense or MoE) neurons in fp32 without modifying model weights.

    For Dense layers: pre-hook on `down_proj` sets `a[..., idx] = 0.0` in fp32.
    For MoE layers (`fused_3d` or `module_list`): hooks `experts` / expert `down_proj` and
    ablates the exact routed write contribution of selected `(expert, neuron)` pairs in fp32,
    tracking `fired_count` and failing loudly if the ablation hook fails to fire or parse args/kwargs!
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layer_idx: int,
        neuron_indices: Sequence[int] | torch.Tensor,
        *,
        mlp_weights: Mapping[str, Any] | None = None,
        require_fired: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        self.layer_idx = int(layer_idx)
        idx_t = (
            neuron_indices.detach().long().cpu().reshape(-1)
            if isinstance(neuron_indices, torch.Tensor)
            else torch.tensor([int(i) for i in neuron_indices], dtype=torch.long)
        )
        self.neuron_indices = torch.unique(idx_t, sorted=True)
        self.mlp_weights = mlp_weights
        self.require_fired = bool(require_fired)
        self.fired_count: int = 0
        self.routed_hit_count: int = 0
        self._handles: list[Any] = []
        self._last_mlp_in: torch.Tensor | None = None

    def assert_fired(self) -> None:
        """Fail loudly if a non-empty ablation hook never actually fired during forward passes."""
        if self.neuron_indices.numel() > 0 and self.fired_count <= 0:
            raise AssertionError(
                f"ZeroAblateNeuronsHook at layer {self.layer_idx} never fired (fired_count={self.fired_count})"
            )

    def attach(self) -> "ZeroAblateNeuronsHook":
        if self._handles:
            raise RuntimeError("ZeroAblateNeuronsHook already attached")
        self.fired_count = 0
        self.routed_hit_count = 0
        spec = self.adapter.get_layer(self.layer_idx)

        if spec.dense_mlp is not None:
            def _dense_pre(
                mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                    a_in = args[0]
                    a_mod = a_in.float().clone()
                    idx_dev = self.neuron_indices.to(device=a_mod.device)
                    a_mod.index_fill_(-1, idx_dev, 0.0)
                    self.fired_count += 1
                    self.routed_hit_count += 1
                    return (a_mod.to(a_in.dtype), *args[1:]), kwargs
                if "input" in kwargs and isinstance(kwargs["input"], torch.Tensor):
                    a_in = kwargs["input"]
                    a_mod = a_in.float().clone()
                    idx_dev = self.neuron_indices.to(device=a_mod.device)
                    a_mod.index_fill_(-1, idx_dev, 0.0)
                    new_kw = dict(kwargs)
                    new_kw["input"] = a_mod.to(a_in.dtype)
                    self.fired_count += 1
                    self.routed_hit_count += 1
                    return args, new_kw
                raise RuntimeError(
                    f"ZeroAblateNeuronsHook dense pre-hook at layer {self.layer_idx} received unexpected "
                    f"args={[type(a).__name__ for a in args]} kwargs={sorted(kwargs.keys())}"
                )

            self._handles.append(spec.dense_mlp.down_proj.register_forward_pre_hook(_dense_pre, with_kwargs=True))
            return self

        if spec.is_moe:
            weights = self.mlp_weights or _extract_mlp_spec_weights_fp32(
                self.adapter, self.layer_idx, device=_get_input_device(self.adapter)
            )
            d_exp = int(weights["d_exp"])
            by_exp: dict[int, list[int]] = defaultdict(list)
            for flat_id in self.neuron_indices.tolist():
                by_exp[int(flat_id) // d_exp].append(int(flat_id) % d_exp)
            by_exp_t = {e: torch.tensor(ms, dtype=torch.long) for e, ms in by_exp.items()}

            # Exact bit-for-bit pre-hook path for ModuleList MoE (OLMoE, SyntheticMoeBlock)
            if spec.experts_format == "module_list" and spec.experts is not None:
                for e_i, m_idx_cpu in by_exp_t.items():
                    exp_mod = spec.experts[int(e_i)]  # type: ignore[index]

                    def _make_exp_pre(idx_local: torch.Tensor) -> Callable[..., tuple[tuple[Any, ...], dict[str, Any]]]:
                        def _exp_pre(
                            mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
                        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                            if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                                a_in = args[0]
                                a_mod = a_in.float().clone()
                                a_mod.index_fill_(-1, idx_local.to(device=a_mod.device), 0.0)
                                self.fired_count += 1
                                self.routed_hit_count += 1
                                return (a_mod.to(a_in.dtype), *args[1:]), kwargs
                            if "input" in kwargs and isinstance(kwargs["input"], torch.Tensor):
                                a_in = kwargs["input"]
                                a_mod = a_in.float().clone()
                                a_mod.index_fill_(-1, idx_local.to(device=a_mod.device), 0.0)
                                new_kw = dict(kwargs)
                                new_kw["input"] = a_mod.to(a_in.dtype)
                                self.fired_count += 1
                                self.routed_hit_count += 1
                                return args, new_kw
                            raise RuntimeError(
                                f"ZeroAblateNeuronsHook module_list pre-hook at layer {self.layer_idx} "
                                f"received unexpected args={[type(a).__name__ for a in args]} kwargs={sorted(kwargs.keys())}"
                            )

                        return _exp_pre

                    self._handles.append(
                        exp_mod.down_proj.register_forward_pre_hook(_make_exp_pre(m_idx_cpu), with_kwargs=True)
                    )
                return self

            # Exact fused_3d MoE path (Qwen3Moe): capture exact (hidden_states, top_k_index, top_k_weights)
            # passed into `spec.experts` via args and/or kwargs so router weights match the model bit-for-bit!
            if spec.experts_format == "fused_3d" and spec.experts is not None:
                captured_args: dict[str, torch.Tensor] = {}
                int_dtypes = (torch.int64, torch.int32, torch.int16, torch.uint8)

                def _fused_pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    h_arg = args[0] if (len(args) >= 1 and isinstance(args[0], torch.Tensor)) else kwargs.get("hidden_states")
                    idx_arg: torch.Tensor | None = None
                    w_arg: torch.Tensor | None = None

                    # Positional 3-arg call: disambiguate (top_k_index, top_k_weights) by integer vs float dtype
                    if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                        if args[1].dtype in int_dtypes and args[2].is_floating_point():
                            idx_arg, w_arg = args[1], args[2]
                        elif args[2].dtype in int_dtypes and args[1].is_floating_point():
                            w_arg, idx_arg = args[1], args[2]

                    if idx_arg is None:
                        for k_name in ("top_k_index", "selected_experts", "router_indices", "topk_idx", "expert_indices"):
                            cand = kwargs.get(k_name)
                            if isinstance(cand, torch.Tensor):
                                idx_arg = cand
                                break
                        if idx_arg is None and len(args) >= 2 and isinstance(args[1], torch.Tensor) and args[1].dtype in int_dtypes:
                            idx_arg = args[1]

                    if w_arg is None:
                        for k_name in ("top_k_weights", "routing_weights", "router_weights", "topk_weights", "expert_weights"):
                            cand = kwargs.get(k_name)
                            if isinstance(cand, torch.Tensor):
                                w_arg = cand
                                break
                        if w_arg is None and len(args) >= 2 and isinstance(args[1], torch.Tensor) and args[1].is_floating_point():
                            w_arg = args[1]

                    if not (
                        isinstance(h_arg, torch.Tensor)
                        and isinstance(idx_arg, torch.Tensor)
                        and isinstance(w_arg, torch.Tensor)
                    ):
                        raise RuntimeError(
                            f"ZeroAblateNeuronsHook fused_3d pre-hook at layer {self.layer_idx} could not resolve "
                            f"(hidden_states, top_k_index, top_k_weights) from "
                            f"args={[type(a).__name__ for a in args]} kwargs={sorted(kwargs.keys())}"
                        )
                    captured_args["h"] = h_arg.detach()
                    captured_args["idx"] = idx_arg.detach()
                    captured_args["w"] = w_arg.detach()

                def _fused_post(mod: nn.Module, inp: Any, out: Any) -> Any:
                    if "h" not in captured_args:
                        raise RuntimeError(
                            f"ZeroAblateNeuronsHook fused_3d post-hook ran at layer {self.layer_idx} "
                            f"without captured pre-hook arguments"
                        )
                    out_t = out[0] if isinstance(out, tuple) else out
                    dev = out_t.device
                    orig_dtype = out_t.dtype
                    orig_shape = out_t.shape
                    u_flat = captured_args["h"].to(device=dev, dtype=torch.float32).reshape(-1, weights["d_model"])
                    topk_idx = captured_args["idx"].to(device=dev, dtype=torch.long)
                    topk_w = captured_args["w"].to(device=dev, dtype=torch.float32)

                    subtract = torch.zeros_like(u_flat)
                    for e_i, m_idx_cpu in by_exp_t.items():
                        mask = topk_idx == e_i
                        if not bool(mask.any().item()):
                            continue
                        rows, cols = torch.nonzero(mask, as_tuple=True)
                        u_sub = u_flat.index_select(0, rows)
                        # Always move index tensor to each weight tensor's own device before index_select!
                        w_g_e = weights["W_gate_e"][e_i]
                        w_u_e = weights["W_up_e"][e_i]
                        w_d_e = weights["W_down_e"][e_i]
                        wg = w_g_e.index_select(0, m_idx_cpu.to(device=w_g_e.device)).to(dev)
                        wu = w_u_e.index_select(0, m_idx_cpu.to(device=w_u_e.device)).to(dev)
                        wd = w_d_e.index_select(1, m_idx_cpu.to(device=w_d_e.device)).to(dev)
                        a_sub = apply_activation_fp32(F.linear(u_sub, wg), weights["act_name"]) * F.linear(u_sub, wu)
                        a_sub = a_sub * topk_w[rows, cols].unsqueeze(-1)
                        subtract.index_add_(0, rows, a_sub @ wd.transpose(0, 1))
                        self.routed_hit_count += 1

                    captured_args.clear()
                    self.fired_count += 1
                    new_out = (out_t.float() - subtract.reshape(orig_shape)).to(orig_dtype)
                    return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

                self._handles.append(spec.experts.register_forward_pre_hook(_fused_pre, with_kwargs=True))
                self._handles.append(spec.experts.register_forward_hook(_fused_post))
                return self

            raise ValueError(f"Unsupported MoE experts_format={spec.experts_format!r} for ZeroAblateNeuronsHook")

        raise ValueError(f"ZeroAblateNeuronsHook unsupported layer kind {spec.kind!r}")

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._last_mlp_in = None

    def __enter__(self) -> "ZeroAblateNeuronsHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()
        if exc_type is None and self.require_fired:
            self.assert_fired()


class AdditiveResidualDeltaHook:
    """KV-cache-safe fp32 additive residual delta hook at `layer_output` for selected positions."""

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layer_idx: int,
        delta_x: torch.Tensor,
        positions: int | Sequence[int] | torch.Tensor,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        self.layer_idx = int(layer_idx)
        self.delta_x = delta_x.detach().float()
        self.positions = positions
        self._prefill_applied: bool = False
        self.n_prefill_patches: int = 0
        self._handle: Any = None

    def reset(self) -> None:
        self._prefill_applied = False
        self.n_prefill_patches = 0

    def _max_nonneg_pos(self) -> int:
        if isinstance(self.positions, int):
            return self.positions if self.positions >= 0 else -1
        vals = (
            self.positions.detach().cpu().reshape(-1).tolist()
            if isinstance(self.positions, torch.Tensor)
            else [int(p) for p in self.positions]
        )
        nonneg = [v for v in vals if v >= 0]
        return max(nonneg) if nonneg else -1

    def _apply_add(self, hs: torch.Tensor) -> torch.Tensor:
        if hs.ndim != 3:
            raise ValueError(f"Expected 3D hidden_states, got {tuple(hs.shape)}")
        b_sz, seq_len, d_b = hs.shape
        max_p = self._max_nonneg_pos()
        if (seq_len == 1 and self._prefill_applied) or (max_p >= 0 and seq_len <= max_p):
            return hs
        pos = _normalize_positions(self.positions, b_sz, seq_len, hs.device)
        dx = self.delta_x.to(device=hs.device, dtype=torch.float32)
        if dx.ndim == 1:
            dx = dx.unsqueeze(0).expand(b_sz, d_b)
        hs_mod = hs.float().clone()
        b_idx = torch.arange(b_sz, device=hs.device)
        hs_mod[b_idx, pos] = hs_mod[b_idx, pos] + dx
        self._prefill_applied = True
        self.n_prefill_patches += 1
        return hs_mod.to(hs.dtype)

    def attach(self) -> "AdditiveResidualDeltaHook":
        if self._handle is not None:
            raise RuntimeError("AdditiveResidualDeltaHook already attached")
        self.reset()
        spec = self.adapter.get_layer(self.layer_idx)

        def _post(mod: nn.Module, inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                return (self._apply_add(out[0]), *out[1:])
            return self._apply_add(out)

        self._handle = spec.layer.register_forward_hook(_post)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "AdditiveResidualDeltaHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class MultiHookContext:
    """Attach/remove a list of hooks together cleanly (e.g., L15 swap + L16 restoration)."""

    def __init__(self, hooks: Sequence[Any]) -> None:
        self.hooks = [h for h in hooks if h is not None]

    @property
    def n_prefill_patches(self) -> int:
        if not self.hooks:
            return 0
        return min(getattr(h, "n_prefill_patches", 1) for h in self.hooks)

    def attach(self) -> "MultiHookContext":
        attached: list[Any] = []
        try:
            for h in self.hooks:
                h.attach()
                attached.append(h)
        except Exception:
            for h in reversed(attached):
                h.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self.hooks):
            h.remove()

    def __enter__(self) -> "MultiHookContext":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


def fit_l2_logistic_probe_cv(
    X: torch.Tensor | np.ndarray,
    y: Sequence[int] | np.ndarray,
    pair_ids: Sequence[int] | np.ndarray,
    *,
    n_folds: int = 5,
    reg_lambda: float = 10.0,
) -> dict[str, Any]:
    """Pure NumPy/SciPy fp64 L2-regularized logistic probe with strict pair-grouped 5-fold CV.

    Zero `sklearn` dependency. Standardizes features strictly inside each training fold,
    keeps both halves of every minimal pair in the exact same fold (zero pair leakage),
    and returns fold models so cross-model transferred states can be scored strictly out-of-sample.
    """
    x_np = X.detach().cpu().numpy().astype(np.float64) if isinstance(X, torch.Tensor) else np.asarray(X, dtype=np.float64)
    y_np = np.asarray(y, dtype=np.int64)
    p_np = np.asarray(pair_ids, dtype=np.int64)
    n, d = x_np.shape
    uniq_pairs = sorted({int(p) for p in p_np.tolist()})
    if len(uniq_pairs) < n_folds:
        raise ValueError(f"Need at least {n_folds} unique pairs, got {len(uniq_pairs)}")

    pair_to_fold = {pid: (idx % n_folds) for idx, pid in enumerate(uniq_pairs)}
    fold_of_sample = np.array([pair_to_fold[int(p)] for p in p_np], dtype=np.int64)

    fold_models: list[dict[str, Any]] = []
    oof_logits = np.zeros(n, dtype=np.float64)

    for fold in range(n_folds):
        val_mask = fold_of_sample == fold
        tr_mask = ~val_mask
        x_tr = x_np[tr_mask]
        y_tr = y_np[tr_mask].astype(np.float64)
        x_va = x_np[val_mask]

        mu = x_tr.mean(axis=0)
        sd = x_tr.std(axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0)
        z_tr = (x_tr - mu) / sd
        z_va = (x_va - mu) / sd

        # Dual/primal L2 logistic regression via L-BFGS-B in fp64 (exact, deterministic, <10ms)
        # Note: in high-d (d=3584, n_tr=32), optimizing in the span of z_tr via QR/SVD reduces
        # dimension from d to n_tr <= 32 with BIT-FOR-BIT identical L2-regularized optimum!
        u_tr, s_tr, vt_tr = np.linalg.svd(z_tr, full_matrices=False)
        k_r = int((s_tr > 1e-10).sum())
        u_r = u_tr[:, :k_r]
        s_r = s_tr[:k_r]
        vt_r = vt_tr[:k_r, :]  # [k_r, d]
        proj_tr = u_r * s_r[None, :]  # [n_tr, k_r]

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            alpha = params[:k_r]
            bias = params[k_r]
            logits = proj_tr @ alpha + bias
            # Numerically stable softplus: log(1 + exp(logits)) - y * logits
            loss_vec = np.logaddexp(0.0, logits) - y_tr * logits
            loss = float(loss_vec.mean() + 0.5 * (reg_lambda / float(len(y_tr))) * np.dot(alpha, alpha))
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
            diff = (probs - y_tr) / float(len(y_tr))
            g_alpha = proj_tr.T @ diff + (reg_lambda / float(len(y_tr))) * alpha
            g_bias = float(diff.sum())
            return loss, np.concatenate([g_alpha, np.array([g_bias])])

        res = minimize(
            _loss_and_grad,
            x0=np.zeros(k_r + 1, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-12},
        )
        alpha_opt = res.x[:k_r]
        bias_opt = float(res.x[k_r])
        w_opt = vt_r.T @ alpha_opt  # [d]

        oof_logits[val_mask] = z_va @ w_opt + bias_opt
        fold_models.append(
            {
                "fold": fold,
                "mu": mu,
                "sd": sd,
                "w": w_opt,
                "b": bias_opt,
            }
        )

    preds = (oof_logits >= 0.0).astype(np.int64)
    acc = float((preds == y_np).mean())
    auc = float(auroc_score(y_np, oof_logits))
    signed_margin = float(np.mean(oof_logits * np.where(y_np == 1, 1.0, -1.0)))

    return {
        "fold_models": fold_models,
        "fold_of_sample": fold_of_sample,
        "native_acc": acc,
        "native_auroc": auc,
        "native_signed_margin": signed_margin,
        "oof_logits": oof_logits,
    }


def eval_probe_cv_on_transferred(
    probe_bundle: Mapping[str, Any],
    X_transfer: torch.Tensor | np.ndarray,
    y: Sequence[int] | np.ndarray,
) -> dict[str, float]:
    """Evaluate cross-model transferred states strictly out-of-sample using native CV fold probes."""
    x_np = (
        X_transfer.detach().cpu().numpy().astype(np.float64)
        if isinstance(X_transfer, torch.Tensor)
        else np.asarray(X_transfer, dtype=np.float64)
    )
    y_np = np.asarray(y, dtype=np.int64)
    fold_of_sample = probe_bundle["fold_of_sample"]
    fold_models = probe_bundle["fold_models"]

    logits = np.zeros(len(y_np), dtype=np.float64)
    for fm in fold_models:
        mask = fold_of_sample == int(fm["fold"])
        if not np.any(mask):
            continue
        z = (x_np[mask] - fm["mu"]) / fm["sd"]
        logits[mask] = z @ fm["w"] + float(fm["b"])

    preds = (logits >= 0.0).astype(np.int64)
    return {
        "acc": float((preds == y_np).mean()),
        "auroc": float(auroc_score(y_np, logits)),
        "signed_margin": float(np.mean(logits * np.where(y_np == 1, 1.0, -1.0))),
    }


# ===========================================================================
# 3. Part A: ROSETTA-ATLAS — Zero-Corpus Cross-Model Clean-Neuron Porting
# ===========================================================================


def select_diverse_prototypes_greedy(
    h_candidates: torch.Tensor,
    acts: torch.Tensor,
    mu_A: torch.Tensor,
    *,
    k: int = 8,
) -> tuple[torch.Tensor, list[int]]:
    """Select K diverse peak-activating pre-MLP residual prototypes from distinct snippets.

    First filters to the top candidate pool (at most max(k, 16) highest-activating snippets so
    non-firing snippets are never chosen), seeds with the strongest activator, then greedily
    picks subsequent prototypes maximizing farthest-point cosine distance in centered space.
    """
    n_cand = int(h_candidates.shape[0])
    k_eff = min(int(k), n_cand)
    if k_eff < 1:
        raise ValueError("h_candidates must be non-empty")

    h_fp32 = h_candidates.detach().float().cpu()
    a_fp32 = acts.detach().float().cpu().reshape(-1)
    mu_fp32 = mu_A.detach().float().cpu().reshape(1, -1)

    # Use all positive-activating snippets (or all candidates if fewer than k_eff are positive)
    order_by_act = torch.argsort(a_fp32, descending=True)
    pos_count = int((a_fp32 > 0.0).sum().item())
    pool_size = pos_count if pos_count >= k_eff else n_cand
    pool_idx = order_by_act[:pool_size].tolist()

    h_c = h_fp32 - mu_fp32
    h_u = F.normalize(h_c, dim=-1, eps=1e-12)

    selected: list[int] = [int(pool_idx[0])]
    remaining = [int(i) for i in pool_idx[1:]]

    while len(selected) < k_eff and remaining:
        sel_vecs = h_u[selected]  # [S, d]
        rem_vecs = h_u[remaining]  # [R, d]
        # Cosine similarity to closest already-selected prototype; maximize min distance = minimize max sim
        max_sim = (rem_vecs @ sel_vecs.transpose(0, 1)).max(dim=-1).values
        min_dist = 1.0 - max_sim
        # Tiny deterministic tie-break favoring higher activation
        tie_score = min_dist + 1e-4 * (a_fp32[remaining] / a_fp32[remaining].abs().max().clamp_min(1e-6))
        best_pos = int(torch.argmax(tie_score).item())
        selected.append(remaining.pop(best_pos))

    return h_fp32[selected].contiguous(), selected


@torch.no_grad()
def score_rosetta_atlas_methods(
    *,
    prototypes_A: torch.Tensor,  # [K, d_A]
    w_down_A_unit: torch.Tensor,  # [d_A]
    w_gate_eff_A_unit: torch.Tensor,  # [d_A]
    anchor_neutral_act_A: torch.Tensor,  # [N_fit]
    proc_map: ProcrustesMap,
    rand_R: torch.Tensor,  # [d_B, d_A] Haar-random orthogonal control
    b_weights: Mapping[str, Any],
    b_neutral_mean: torch.Tensor,  # [D_B]
    b_neutral_acts_centered_norm: torch.Tensor,  # [N_fit, D_B] or [D_B] pre-normalized neutral columns
    b_w_down_unit: torch.Tensor,  # [d_B, D_B]
    b_w_gate_eff_unit: torch.Tensor,  # [D_B, d_B]
) -> dict[str, torch.Tensor]:
    """Score EVERY neuron m in Model B with ZERO concept-corpus forward passes on B!

    Returns dict mapping method_name -> 1D fp32 score tensor `[D_B]` (CPU):
      - `rosetta_atlas_k8`      : order_stat(delta_proto) * max(0, cos(w_down_B, R w_down_A))
                                  where Dense uses `order_2` (2nd-smallest, 7/8) and MoE masks
                                  unrouted experts to `delta = 0.0` and uses `order_4`
                                  (4th-largest / top-half routed delta)
      - `rosetta_gate_cone_only`: order_stat(delta_proto)
      - `static_w_down`         : cos(w_down_B, R w_down_A)
      - `static_w_gate`         : cos(w_gate_eff_B, R w_gate_eff_A)
      - `centroid_k1`           : delta_centroid * max(0, cos(w_down_B, R w_down_A)) (MoE-routed masked)
      - `dravid_neutral_corr`   : Pearson corr on the N_fit paired neutral anchor tokens
      - `shuffled_r`            : rosetta_atlas_k8 using random orthogonal rotation `rand_R`
    """
    dev = b_weights["norm_w"].device
    is_moe = str(b_weights.get("kind", "dense")) == "moe"
    protos = prototypes_A.to(device=dev, dtype=torch.float32)  # [K, d_A]
    R_dev = proc_map.R.to(device=dev, dtype=torch.float32)  # [d_B, d_A]
    mu_bg = b_neutral_mean.to(device=dev, dtype=torch.float32)  # [D_B]

    def _eval_delta_and_order_stat(h_b_pts: torch.Tensor) -> torch.Tensor:
        if is_moe:
            a_b, routed = eval_mlp_on_pre_mlp_residuals_fp32(b_weights, h_b_pts, return_routed_mask=True)
            # Mask unrouted experts strictly to delta=0.0 so negative-mean neurons cannot score 0 - mu_bg > 0!
            delta = torch.where(routed, a_b - mu_bg.unsqueeze(0), torch.zeros_like(a_b))
            # MoE order_4 (top-half): 4th-largest routed delta across K=8 prototypes (descending index K//2 - 1 = 3)
            sorted_desc, _ = torch.sort(delta, dim=0, descending=True)
            moe_ord_idx = max(1, int(sorted_desc.shape[0]) // 2) - 1
            return sorted_desc[moe_ord_idx]
        a_b = eval_mlp_on_pre_mlp_residuals_fp32(b_weights, h_b_pts)
        assert isinstance(a_b, torch.Tensor)
        delta = a_b - mu_bg.unsqueeze(0)
        # Dense order_2: 2nd smallest across K prototypes (ascending index 1 -> requires 7/8 prototypes)
        sorted_asc, _ = torch.sort(delta, dim=0)
        ord_idx = 1 if sorted_asc.shape[0] >= 2 else 0
        return sorted_asc[ord_idx]

    # 1. Push K=8 prototypes through Procrustes map (push mode -> exact spread match!)
    h_B_protos = map_key(protos, proc_map, mode="push")  # [K, d_B]
    order_stat = _eval_delta_and_order_stat(h_B_protos)  # [D_B]

    # 2. Write-vector cosine: cos(w_down_B[:, m], R @ w_down_A)
    w_down_A_proj = F.normalize(R_dev @ w_down_A_unit.to(dev, torch.float32), dim=0, eps=1e-12)
    cos_down = (w_down_A_proj.unsqueeze(0) @ b_w_down_unit.to(dev, torch.float32)).squeeze(0)  # [D_B]
    pos_cos_down = cos_down.clamp_min(0.0)

    # Exact ROSETTA-ATLAS score (with 1e-9*order_stat tie-breaker only for zero-clamped negative entries)
    score_rosetta_k8 = order_stat.clamp_min(0.0) * pos_cos_down + 1e-9 * order_stat
    score_gate_cone = order_stat

    # 3. Baseline 1: static_w_down
    score_static_down = cos_down

    # 4. Baseline 2: static_w_gate (RMSNorm-folded effective gate direction)
    w_gate_A_proj = F.normalize(R_dev @ w_gate_eff_A_unit.to(dev, torch.float32), dim=0, eps=1e-12)
    score_static_gate = b_w_gate_eff_unit.to(dev, torch.float32) @ w_gate_A_proj  # [D_B]

    # 5. Baseline 3: centroid_k1 (single averaged centroid ablated from K=8 prototype intersection)
    centroid_A = protos.mean(dim=0, keepdim=True)  # [1, d_A]
    h_B_centroid = map_key(centroid_A, proc_map, mode="push")
    if is_moe:
        a_B_c_raw, routed_c = eval_mlp_on_pre_mlp_residuals_fp32(b_weights, h_B_centroid, return_routed_mask=True)
        delta_centroid = torch.where(
            routed_c.squeeze(0), a_B_c_raw.squeeze(0) - mu_bg, torch.zeros_like(mu_bg)
        )
    else:
        a_B_c_raw = eval_mlp_on_pre_mlp_residuals_fp32(b_weights, h_B_centroid)
        assert isinstance(a_B_c_raw, torch.Tensor)
        delta_centroid = a_B_c_raw.squeeze(0) - mu_bg
    score_centroid_k1 = delta_centroid.clamp_min(0.0) * pos_cos_down + 1e-9 * delta_centroid

    # 6. Baseline 4: dravid_neutral_corr (Pearson correlation on N_fit neutral anchor tokens)
    a_n = anchor_neutral_act_A.to(device=b_neutral_acts_centered_norm.device, dtype=torch.float32)
    a_n_c = a_n - a_n.mean()
    a_n_norm = torch.linalg.norm(a_n_c)
    if float(a_n_norm.item()) > 1e-8:
        a_n_u = a_n_c / a_n_norm
        score_dravid = (a_n_u.unsqueeze(0) @ b_neutral_acts_centered_norm).squeeze(0)
    else:
        score_dravid = torch.zeros(b_neutral_acts_centered_norm.shape[1], dtype=torch.float32)

    # 7. Baseline 5: shuffled_r (Haar-random orthogonal rotation into rosetta_atlas_k8)
    rand_R_dev = rand_R.to(device=dev, dtype=torch.float32)
    rand_map = ProcrustesMap(
        R=rand_R_dev,
        mu_A=proc_map.mu_A.to(dev),
        mu_B=proc_map.mu_B.to(dev),
        s_pk=proc_map.s_pk,
        s_pull=proc_map.s_pull,
        s_push=proc_map.s_push,
        d_A=proc_map.d_A,
        d_B=proc_map.d_B,
        n_train=proc_map.n_train,
        rank=proc_map.rank,
        kind="random_orth",
    )
    h_B_rand = map_key(protos, rand_map, mode="push")
    order_stat_rand = _eval_delta_and_order_stat(h_B_rand)
    w_down_rand_proj = F.normalize(rand_R_dev @ w_down_A_unit.to(dev, torch.float32), dim=0, eps=1e-12)
    cos_down_rand = (w_down_rand_proj.unsqueeze(0) @ b_w_down_unit.to(dev, torch.float32)).squeeze(0)
    score_shuffled_r = order_stat_rand.clamp_min(0.0) * cos_down_rand.clamp_min(0.0) + 1e-9 * order_stat_rand

    return {
        "rosetta_atlas_k8": score_rosetta_k8.detach().cpu(),
        "rosetta_gate_cone_only": score_gate_cone.detach().cpu(),
        "static_w_down": score_static_down.detach().cpu(),
        "static_w_gate": score_static_gate.detach().cpu(),
        "centroid_k1": score_centroid_k1.detach().cpu(),
        "dravid_neutral_corr": score_dravid.detach().cpu(),
        "shuffled_r": score_shuffled_r.detach().cpu(),
    }


@torch.no_grad()
def _capture_neutral_aligned_states_and_acts(
    model: nn.Module,
    ids_list: Sequence[Sequence[int]],
    pos_list: Sequence[Sequence[int]],
    *,
    pre_mlp_layers: Sequence[int],
    layer_out_layers: Sequence[int] = (),
    capture_mlp_acts: bool = True,
    pad_id: int = 0,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Capture aligned neutral `pre_mlp` residuals, `layer_output` residuals, and MLP activations."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pre_layers = sorted({int(l) for l in pre_mlp_layers})
    out_layers = sorted({int(l) for l in layer_out_layers})

    mlp_weights_by_l: dict[int, dict[str, Any]] = {}
    if capture_mlp_acts:
        for l_idx in pre_layers:
            mlp_weights_by_l[l_idx] = _extract_mlp_spec_weights_fp32(adapter, l_idx, device=in_dev)

    pre_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in pre_layers}
    act_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in pre_layers}
    out_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in out_layers}

    n_texts = len(ids_list)
    for start in range(0, n_texts, batch_size):
        end = min(n_texts, start + batch_size)
        batch_ids = ids_list[start:end]
        batch_pos = pos_list[start:end]
        b_sz = len(batch_ids)
        max_len = max(len(ids) for ids in batch_ids)

        inp = torch.full((b_sz, max_len), int(pad_id), dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        cap_pre = ResidualCaptureHook(adapter, layers=pre_layers, site="pre_mlp", positions=None, to_cpu=False) if pre_layers else None
        cap_out = ResidualCaptureHook(adapter, layers=out_layers, site="layer_output", positions=None, to_cpu=False) if out_layers else None
        with MultiHookContext([cap_pre, cap_out]):
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)

        for l_idx in pre_layers:
            assert cap_pre is not None
            h_full = cap_pre.captured[l_idx]  # [B, T, d] on device
            sel_rows = []
            for bi, plist in enumerate(batch_pos):
                p_t = torch.tensor(plist, dtype=torch.long, device=h_full.device)
                sel_rows.append(h_full[bi].index_select(0, p_t))
            h_sel = torch.cat(sel_rows, dim=0)  # [M_batch, d]
            pre_chunks[l_idx].append(h_sel.detach().cpu())
            if capture_mlp_acts:
                a_sel = eval_mlp_on_pre_mlp_residuals_fp32(mlp_weights_by_l[l_idx], h_sel)
                act_chunks[l_idx].append(a_sel.detach().cpu())

        for l_idx in out_layers:
            assert cap_out is not None
            h_full = cap_out.captured[l_idx]
            sel_rows = []
            for bi, plist in enumerate(batch_pos):
                p_t = torch.tensor(plist, dtype=torch.long, device=h_full.device)
                sel_rows.append(h_full[bi].index_select(0, p_t))
            out_chunks[l_idx].append(torch.cat(sel_rows, dim=0).detach().cpu())

    return {
        "pre_mlp": {l: torch.cat(v, dim=0) for l, v in pre_chunks.items()},
        "mlp_acts": {l: torch.cat(v, dim=0) for l, v in act_chunks.items()} if capture_mlp_acts else {},
        "layer_output": {l: torch.cat(v, dim=0) for l, v in out_chunks.items()},
    }


@torch.no_grad()
def _scan_concept_snippets_max_acts(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    capture_peak_pre_mlp: bool = False,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run one forward pass over concept snippets, returning max post-gating activations per snippet.

    Skips token index 0 (BOS/sink) whenever sequence length > 1.
    If `capture_peak_pre_mlp=True`, also caches full token-level `pre_mlp` residuals on CPU
    (`480 * ~25 * 4096 * 4 ~= 190 MB`) + `argmax_tok` so we can extract exact K=8 peak prototypes
    for any selected anchor neuron without re-running Model A!
    """
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers})
    mlp_weights = {l: _extract_mlp_spec_weights_fp32(adapter, l, device=in_dev) for l in layer_list}

    encoded = [list(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
    n_texts = len(texts)

    max_acts: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    argmax_pos: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    pre_mlp_per_snippet: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    for start in range(0, n_texts, batch_size):
        end = min(n_texts, start + batch_size)
        batch_ids = encoded[start:end]
        b_sz = len(batch_ids)
        orig_lens = [len(ids) for ids in batch_ids]
        max_len = max(orig_lens)

        inp = torch.full((b_sz, max_len), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        cap = ResidualCaptureHook(adapter, layers=layer_list, site="pre_mlp", positions=None, to_cpu=False)
        with cap:
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)

        for l_idx in layer_list:
            h_full = cap.captured[l_idx]  # [B, T, d]
            w_l = mlp_weights[l_idx]
            for bi, slen in enumerate(orig_lens):
                t_start = 1 if slen > 1 else 0
                h_seq = h_full[bi, t_start:slen, :]  # [T_eff, d]
                a_seq = eval_mlp_on_pre_mlp_residuals_fp32(w_l, h_seq)  # [T_eff, D]
                mx_vals, mx_idx = a_seq.max(dim=0)
                max_acts[l_idx].append(mx_vals.detach().cpu())
                argmax_pos[l_idx].append((mx_idx + t_start).detach().cpu().to(torch.int16))
                if capture_peak_pre_mlp:
                    pre_mlp_per_snippet[l_idx].append(h_full[bi, :slen, :].detach().to(torch.float16).cpu())

    return {
        "max_acts": {l: torch.stack(v, dim=0) for l, v in max_acts.items()},  # [N_texts, D]
        "argmax_pos": {l: torch.stack(v, dim=0) for l, v in argmax_pos.items()},  # [N_texts, D]
        "pre_mlp_per_snippet": pre_mlp_per_snippet if capture_peak_pre_mlp else {},
    }


@torch.no_grad()
def _compute_mean_next_token_logprob_batch(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    hook: Any | None = None,
    batch_size: int = 20,
) -> list[float]:
    """Compute exact fp32 mean next-token log-prob over content tokens `t >= 1` for each text."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    encoded = [list(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
    out_lps: list[float] = []

    if hook is not None:
        hook.attach()
    try:
        for start in range(0, len(encoded), batch_size):
            end = min(len(encoded), start + batch_size)
            batch_ids = encoded[start:end]
            b_sz = len(batch_ids)
            orig_lens = [len(ids) for ids in batch_ids]
            max_len = max(orig_lens)

            inp = torch.full((b_sz, max_len), pad_id, dtype=torch.long, device=in_dev)
            attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
            for bi, ids in enumerate(batch_ids):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
                attn[bi, : len(ids)] = 1

            out = _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
            logits = _extract_logits_from_output(out)

            for bi, slen in enumerate(orig_lens):
                if slen < 2:
                    out_lps.append(0.0)
                    continue
                # Predict tokens [2..slen-1] from positions [1..slen-2] (or [1..slen-1] if slen==2)
                t0 = 1 if slen > 2 else 0
                pred_logits = logits[bi, t0 : slen - 1, :].float()  # [L, V]
                targets = inp[bi, t0 + 1 : slen].to(pred_logits.device)
                log_probs = F.log_softmax(pred_logits, dim=-1)
                tok_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                out_lps.append(float(tok_lps.mean().item()))

        if hook is not None and len(encoded) > 0 and hasattr(hook, "assert_fired"):
            hook.assert_fired()
    finally:
        if hook is not None:
            hook.remove()

    return out_lps


@torch.no_grad()
def run_part_a_anchor_stage(
    model_a: nn.Module,
    tok_a: Any,
    *,
    concept_corpus: Mapping[str, Any],
    neutral_align: Mapping[str, Any],
    layers_a: Sequence[int],
    extra_layer_out_a: Sequence[int] = (),
    top_n_anchors: int = 3,
    k_prototypes: int = 8,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Step A1 (+ neutral A-side extraction): discover top-3 monosemantic neurons per concept on Model A."""
    adapter_a = _ensure_adapter(model_a)
    pad_a = int(getattr(tok_a, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers_a})

    # 1. Neutral tokens on Model A (pre_mlp for Part A + optional layer_output for Part B2!)
    neutral_a = _capture_neutral_aligned_states_and_acts(
        model_a,
        neutral_align["ids_a"],
        neutral_align["pos_a"],
        pre_mlp_layers=layer_list,
        layer_out_layers=extra_layer_out_a,
        capture_mlp_acts=True,
        pad_id=pad_a,
        batch_size=batch_size,
    )

    # 2. Concept discovery scan on A_discover (480 snippets, ONE pass!)
    scan_a = _scan_concept_snippets_max_acts(
        model_a,
        tok_a,
        concept_corpus["A_discover_texts"],
        layer_list,
        capture_peak_pre_mlp=True,
        batch_size=batch_size,
    )

    anchors_by_layer: dict[int, dict[str, list[dict[str, Any]]]] = {}
    summary_a_auroc: dict[int, dict[str, float]] = {}

    for l_idx in layer_list:
        w_a = _extract_mlp_spec_weights_fp32(adapter_a, l_idx, device="cpu")
        w_down_u = F.normalize(w_a["W_down"], dim=0, eps=1e-12)  # [d_A, D_A]
        w_gate_u = F.normalize(w_a["W_gate_eff"], dim=-1, eps=1e-12)  # [D_A, d_A]
        mu_a = neutral_a["pre_mlp"][l_idx].mean(dim=0)  # [d_A]
        max_mat = scan_a["max_acts"][l_idx]  # [480, D_A]
        arg_mat = scan_a["argmax_pos"][l_idx]  # [480, D_A]
        pre_snips = scan_a["pre_mlp_per_snippet"][l_idx]
        neutral_acts_l = neutral_a["mlp_acts"][l_idx]  # [N_fit, D_A]

        anchors_by_layer[l_idx] = {}
        layer_aurocs: list[float] = []

        for cname in concept_corpus["concepts"]:
            idx_spec = concept_corpus["A_discover_indices"][cname]
            pos_idx = idx_spec["pos"]
            neg_idx = idx_spec["neg"]
            all_idx = pos_idx + neg_idx
            labels = np.array([1] * len(pos_idx) + [0] * len(neg_idx), dtype=np.int64)

            sub_scores = max_mat[all_idx]  # [80, D_A]
            aurocs = vectorized_auroc_fp32(sub_scores, labels)  # [D_A]
            pos_mean = max_mat[pos_idx].mean(dim=0)
            neg_mean = max_mat[neg_idx].mean(dim=0)
            neg_std = max_mat[neg_idx].std(dim=0).clamp_min(1e-2)
            z_margin = (pos_mean - neg_mean) / neg_std
            # Composite tie-breaker strictly dominated by exact AUROC
            rank_score = aurocs + 1e-4 * torch.tanh(z_margin / 10.0)
            top_neurons = torch.topk(rank_score, k=min(top_n_anchors, int(aurocs.shape[0])), largest=True).indices.tolist()

            concept_entries: list[dict[str, Any]] = []
            for n_id in top_neurons:
                n_int = int(n_id)
                auroc_val = float(aurocs[n_int].item())
                layer_aurocs.append(auroc_val)
                # Gather peak pre-MLP vectors across the 20 distinct positive snippets
                cand_h_list = []
                cand_a_list = []
                for s_i in pos_idx:
                    t_star = int(arg_mat[s_i, n_int].item())
                    cand_h_list.append(pre_snips[s_i][t_star].float())
                    cand_a_list.append(float(max_mat[s_i, n_int].item()))
                cand_h = torch.stack(cand_h_list, dim=0)  # [20, d_A]
                cand_a = torch.tensor(cand_a_list, dtype=torch.float32)
                protos, sel_rel_idx = select_diverse_prototypes_greedy(
                    cand_h, cand_a, mu_a, k=k_prototypes
                )
                concept_entries.append(
                    {
                        "concept": cname,
                        "neuron_id_A": n_int,
                        "auroc_A_discover": auroc_val,
                        "z_margin_A_discover": float(z_margin[n_int].item()),
                        "prototypes_A": protos,  # [K, d_A] fp32 CPU
                        "selected_pos_offsets": sel_rel_idx,
                        "w_down_A_unit": w_down_u[:, n_int].clone(),  # [d_A]
                        "w_gate_eff_A_unit": w_gate_u[n_int, :].clone(),  # [d_A]
                        "neutral_act_A": neutral_acts_l[:, n_int].clone(),  # [N_fit]
                    }
                )
            anchors_by_layer[l_idx][cname] = concept_entries

        summary_a_auroc[l_idx] = {
            "mean_anchor_auroc": float(np.mean(layer_aurocs)) if layer_aurocs else 0.0,
            "median_anchor_auroc": float(np.median(layer_aurocs)) if layer_aurocs else 0.0,
            "min_anchor_auroc": float(np.min(layer_aurocs)) if layer_aurocs else 0.0,
            "n_anchors": len(layer_aurocs),
        }

    return {
        "neutral_pre_mlp_A": neutral_a["pre_mlp"],
        "neutral_layer_out_A": neutral_a["layer_output"],
        "anchors_by_layer": anchors_by_layer,
        "summary_a_auroc": summary_a_auroc,
    }


PART_A_METHODS: tuple[str, ...] = (
    "rosetta_atlas_k8",
    "rosetta_gate_cone_only",
    "static_w_down",
    "static_w_gate",
    "centroid_k1",
    "dravid_neutral_corr",
    "shuffled_r",
    "oracle_b_native",
)


def split_b_eval_disjoint_and_stratified(
    b_eval_indices: Mapping[str, Mapping[str, Sequence[int]]],
    concepts: Sequence[str],
    cname: str,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically split `B_eval` 50/50 into disjoint `B_oracle_sel` and `B_oracle_test`.

    On the full 24-concept corpus (20 pos + 60 neg across 23 non-target concepts):
      - `B_oracle_sel`: 10 pos + 30 neg (concept-stratified across all 23 non-target concepts)
      - `B_oracle_test`: 10 pos + 30 neg (concept-stratified across all 23 non-target concepts)
      - `causal_pos`: `pos_test` (10 pos, strictly out-of-sample for `oracle_b_native`)
      - `causal_neg`: concept-stratified subset of `neg_test` (1 per non-target concept = all 23
        non-target concepts evenly represented; never biased to `neg_idx[:20]`!).
    """
    snippet_to_concept: dict[int, str] = {}
    for c in concepts:
        for idx in b_eval_indices[c]["pos"]:
            snippet_to_concept[int(idx)] = str(c)

    pos_idx = [int(i) for i in b_eval_indices[cname]["pos"]]
    neg_idx = [int(i) for i in b_eval_indices[cname]["neg"]]
    rng = np.random.default_rng(sha256_seed("part_a_b_eval_disjoint_split", cname, seed))

    pos_perm = [int(x) for x in rng.permutation(pos_idx).tolist()]
    n_pos_sel = len(pos_perm) // 2
    pos_sel = sorted(pos_perm[:n_pos_sel])
    pos_test = sorted(pos_perm[n_pos_sel:])

    # Group negatives by source concept so BOTH halves stay evenly stratified across ALL non-target concepts!
    negs_by_c: dict[str, list[int]] = defaultdict(list)
    for idx in neg_idx:
        oc = snippet_to_concept.get(idx, "__unknown__")
        negs_by_c[oc].append(idx)

    other_concepts = [c for c in concepts if c != cname and c in negs_by_c]
    for oc in sorted(negs_by_c.keys()):
        if oc not in other_concepts:
            other_concepts.append(oc)

    odd_concepts = [oc for oc in other_concepts if len(negs_by_c[oc]) % 2 == 1]
    odd_perm = [odd_concepts[i] for i in rng.permutation(len(odd_concepts)).tolist()]
    odd_extra_sel = set(odd_perm[: len(odd_perm) // 2])

    neg_sel: list[int] = []
    neg_test: list[int] = []
    neg_test_by_c: dict[str, list[int]] = {}
    for oc in other_concepts:
        grp = [int(x) for x in rng.permutation(negs_by_c[oc]).tolist()]
        half = len(grp) // 2
        k_sel = half + (1 if oc in odd_extra_sel else 0)
        sel_g = grp[:k_sel]
        tst_g = grp[k_sel:]
        neg_sel.extend(sel_g)
        neg_test.extend(tst_g)
        if tst_g:
            neg_test_by_c[oc] = list(tst_g)

    neg_sel.sort()
    neg_test.sort()

    # Build concept-stratified causal negatives strictly from `neg_test` (zero overlap with B_oracle_sel!).
    # Round 1 takes exactly 1 snippet from EVERY non-target concept (covering all 23/23 concepts evenly!).
    # If there are fewer non-target concepts than `len(pos_test)` (tiny synthetic subset), round-robin further.
    strat_order = [other_concepts[i] for i in rng.permutation(len(other_concepts)).tolist() if other_concepts[i] in neg_test_by_c]
    pools = {oc: list(neg_test_by_c[oc]) for oc in strat_order}
    target_causal_neg = max(len(strat_order), min(len(neg_test), len(pos_test)))
    causal_neg: list[int] = []
    while len(causal_neg) < target_causal_neg:
        progressed = False
        for oc in strat_order:
            if len(causal_neg) >= target_causal_neg:
                break
            if pools[oc]:
                causal_neg.append(pools[oc].pop(0))
                progressed = True
        if not progressed:
            break

    # Strict disjointness checks (immune to python -O)
    sel_set = set(pos_sel) | set(neg_sel)
    test_set = set(pos_test) | set(neg_test)
    if sel_set & test_set:
        raise AssertionError(f"Overlap between B_oracle_sel and B_oracle_test for concept {cname!r}")
    if not set(causal_neg).issubset(set(neg_test)):
        raise AssertionError(f"Causal negatives leaked outside B_oracle_test for concept {cname!r}")

    covered_concepts = sorted({snippet_to_concept.get(i, "__unknown__") for i in causal_neg})
    return {
        "pos_sel": pos_sel,
        "neg_sel": neg_sel,
        "pos_test": pos_test,
        "neg_test": neg_test,
        "causal_pos": list(pos_test),
        "causal_neg": causal_neg,
        "causal_neg_concepts_covered": covered_concepts,
    }


@torch.no_grad()
def run_part_a_target_stage(
    model_b: nn.Module,
    tok_b: Any,
    *,
    a_bundle: Mapping[str, Any],
    concept_corpus: Mapping[str, Any],
    neutral_align: Mapping[str, Any],
    layer_pairs: Sequence[tuple[int, int]],
    extra_layer_out_b: Sequence[int] = (),
    seed: int = 42,
    batch_size: int = 16,
    causal_k: int = 16,
    coalition_k: int = 5,
    run_causal_ablation: bool = True,
) -> dict[str, Any]:
    """Steps A2, A3, A4 on Model B: neutral Procrustes, weight-only porting, held-out AUROC & causal ablation."""
    adapter_b = _ensure_adapter(model_b)
    in_dev = _get_input_device(adapter_b)
    linalg_dev = in_dev if in_dev.type == "cuda" else torch.device("cpu")
    pad_b = int(getattr(tok_b, "pad_token_id", 0) or 0)
    layers_b = sorted({int(lb) for _, lb in layer_pairs})

    # Step A2: Capture neutral states & background neuron stats on Model B
    neutral_b = _capture_neutral_aligned_states_and_acts(
        model_b,
        neutral_align["ids_b"],
        neutral_align["pos_b"],
        pre_mlp_layers=layers_b,
        layer_out_layers=extra_layer_out_b,
        capture_mlp_acts=True,
        pad_id=pad_b,
        batch_size=batch_size,
    )

    # Step A4 (prep): ONE forward pass over B_eval snippets (strictly for evaluation + disjoint oracle ceiling!)
    scan_b = _scan_concept_snippets_max_acts(
        model_b,
        tok_b,
        concept_corpus["B_eval_texts"],
        layers_b,
        capture_peak_pre_mlp=False,
        batch_size=batch_size,
    )

    # Also compute clean baseline next-token log-probs on ALL B_eval snippets ONCE for causal verification!
    clean_b_eval_lps: list[float] = []
    if run_causal_ablation:
        clean_b_eval_lps = _compute_mean_next_token_logprob_batch(
            model_b, tok_b, concept_corpus["B_eval_texts"], hook=None, batch_size=batch_size
        )

    pair_results: dict[str, Any] = {}
    detail_rows: list[dict[str, Any]] = []

    for l_a, l_b in layer_pairs:
        pair_key = f"L{l_a}->L{l_b}"
        z_a = a_bundle["neutral_pre_mlp_A"][l_a]
        z_b = neutral_b["pre_mlp"][l_b]
        proc_map = fit_procrustes(z_a, z_b, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")

        # Stack all ported prototypes at l_a to measure exact out_of_span_energy on the actual transfer set
        all_proto_tensors = [
            anchor["prototypes_A"]
            for cname in concept_corpus["concepts"]
            for anchor in a_bundle["anchors_by_layer"][l_a][cname]
        ]
        z_a_protos_all = torch.cat(all_proto_tensors, dim=0) if all_proto_tensors else None
        proc_diag = evaluate_procrustes_calibration_diagnostics(
            z_a,
            z_b,
            proc_map,
            z_a_eval=z_a_protos_all,
            seed=("part_a_proc", l_a, l_b, seed),
            device=linalg_dev,
        )

        rand_R = sample_haar_orthogonal(
            proc_map.d_B, proc_map.d_A, seed=("rosetta_shuffled_r", l_a, l_b, seed), device="cpu"
        )

        # Precompute B weights and neutral stats on GPU/device
        b_weights = _extract_mlp_spec_weights_fp32(adapter_b, l_b, device=in_dev)
        b_w_down_u = F.normalize(b_weights["W_down"], dim=0, eps=1e-12)  # [d_B, D_B]
        b_w_gate_u = F.normalize(b_weights["W_gate_eff"], dim=-1, eps=1e-12)  # [D_B, d_B]

        b_neut_acts = neutral_b["mlp_acts"][l_b]  # [N_fit, D_B] CPU fp32
        b_neut_mean = b_neut_acts.mean(dim=0)  # [D_B]
        # Clamp std at 1e-2 (not 1e-5!) so dead / rarely-routed MoE neurons cannot explode coalition z-scores
        b_neut_std = b_neut_acts.std(dim=0).clamp_min(1e-2)  # [D_B]

        # Pre-normalize B's neutral activation columns for O(N_fit * D_B) Pearson corr (dravid_neutral_corr)
        b_neut_c = b_neut_acts - b_neut_mean.unsqueeze(0)
        b_neut_col_norms = torch.linalg.norm(b_neut_c, dim=0)
        valid_cols = b_neut_col_norms > 1e-8
        b_neut_unit = torch.zeros_like(b_neut_c)
        b_neut_unit[:, valid_cols] = b_neut_c[:, valid_cols] / b_neut_col_norms[valid_cols].unsqueeze(0)

        # Z-scored B_eval max activations using ONLY neutral background mean/std (zero B_eval leakage!)
        b_max_acts = scan_b["max_acts"][l_b]  # [480, D_B]
        b_max_z = (b_max_acts - b_neut_mean.unsqueeze(0)) / b_neut_std.unsqueeze(0)
        d_total_b = int(b_max_acts.shape[1])

        method_coal_aurocs: dict[str, list[float]] = {m: [] for m in PART_A_METHODS}
        method_top1_aurocs: dict[str, list[float]] = {m: [] for m in PART_A_METHODS}
        method_best5_aurocs: dict[str, list[float]] = {m: [] for m in PART_A_METHODS}
        causal_methods = list(PART_A_METHODS) + ["random_16"]
        causal_pos_drops: dict[str, list[float]] = {m: [] for m in causal_methods}
        causal_neg_drops: dict[str, list[float]] = {m: [] for m in causal_methods}
        causal_margin_drops: dict[str, list[float]] = {m: [] for m in causal_methods}
        causal_neg_cov_counts: list[int] = []
        causal_pos_counts: list[int] = []
        causal_neg_counts: list[int] = []

        for cname in concept_corpus["concepts"]:
            split_b = split_b_eval_disjoint_and_stratified(
                concept_corpus["B_eval_indices"], concept_corpus["concepts"], cname, seed=seed
            )
            pos_sel = split_b["pos_sel"]
            neg_sel = split_b["neg_sel"]
            pos_test = split_b["pos_test"]
            neg_test = split_b["neg_test"]

            sel_idx = pos_sel + neg_sel
            sel_labels = np.array([1] * len(pos_sel) + [0] * len(neg_sel), dtype=np.int64)
            test_idx = pos_test + neg_test
            test_labels = np.array([1] * len(pos_test) + [0] * len(neg_test), dtype=np.int64)

            # Strictly disjoint Oracle ceiling: select `oracle_b_native` ONLY on `B_oracle_sel`,
            # and score ALL methods (including `oracle_b_native`) strictly out-of-sample on `B_oracle_test`!
            b_sel_aurocs = vectorized_auroc_fp32(b_max_acts[sel_idx], sel_labels)  # [D_B]
            b_sel_pos_m = b_max_acts[pos_sel].mean(dim=0)
            b_sel_neg_m = b_max_acts[neg_sel].mean(dim=0)
            b_sel_neg_s = b_max_acts[neg_sel].std(dim=0).clamp_min(1e-2)
            oracle_scores = b_sel_aurocs + 1e-4 * torch.tanh((b_sel_pos_m - b_sel_neg_m) / (10.0 * b_sel_neg_s))

            b_test_aurocs = vectorized_auroc_fp32(b_max_acts[test_idx], test_labels)  # [D_B]

            # Aggregate scores across the 3 anchor neurons of concept c for causal top-16 coalition
            agg_scores_by_method: dict[str, torch.Tensor] = {}

            for anchor in a_bundle["anchors_by_layer"][l_a][cname]:
                scores_dict = score_rosetta_atlas_methods(
                    prototypes_A=anchor["prototypes_A"],
                    w_down_A_unit=anchor["w_down_A_unit"],
                    w_gate_eff_A_unit=anchor["w_gate_eff_A_unit"],
                    anchor_neutral_act_A=anchor["neutral_act_A"],
                    proc_map=proc_map,
                    rand_R=rand_R,
                    b_weights=b_weights,
                    b_neutral_mean=b_neut_mean,
                    b_neutral_acts_centered_norm=b_neut_unit,
                    b_w_down_unit=b_w_down_u,
                    b_w_gate_eff_unit=b_w_gate_u,
                )
                scores_dict["oracle_b_native"] = oracle_scores

                k_coal = min(int(coalition_k), d_total_b)
                anchor_row: dict[str, Any] = {
                    "part": "A_rosetta_atlas",
                    "layer_pair": pair_key,
                    "concept": cname,
                    "neuron_id_A": int(anchor["neuron_id_A"]),
                    "auroc_A_discover": round(float(anchor["auroc_A_discover"]), 5),
                    "eval_split": "B_oracle_test",
                    "methods": {},
                }
                for mname in PART_A_METHODS:
                    sc = scores_dict[mname]
                    # Z-normalize score vector across neurons before aggregating across 3 anchors
                    sc_std = sc.std().clamp_min(1e-6)
                    sc_norm = (sc - sc.mean()) / sc_std
                    if mname not in agg_scores_by_method:
                        agg_scores_by_method[mname] = sc_norm.clone()
                    else:
                        agg_scores_by_method[mname] = torch.maximum(agg_scores_by_method[mname], sc_norm)

                    top5 = torch.topk(sc, k=k_coal, largest=True).indices
                    coal_signal = b_max_z[test_idx][:, top5].mean(dim=-1).numpy()
                    coal_auc = float(auroc_score(test_labels, coal_signal))
                    top1_auc = float(b_test_aurocs[int(top5[0].item())].item())
                    best5_auc = float(b_test_aurocs[top5].max().item())

                    method_coal_aurocs[mname].append(coal_auc)
                    method_top1_aurocs[mname].append(top1_auc)
                    method_best5_aurocs[mname].append(best5_auc)
                    anchor_row["methods"][mname] = {
                        "coalition_top5_auroc": round(coal_auc, 5),
                        "top1_auroc": round(top1_auc, 5),
                        "best_of_top5_auroc": round(best5_auc, 5),
                        "top5_neurons_B": [int(x) for x in top5.tolist()],
                    }
                detail_rows.append(anchor_row)

            # Step A4b: Causal Top-16 Zero-Ablation Verification strictly on B_oracle_test with
            # concept-stratified negatives spanning ALL non-target concepts!
            if run_causal_ablation:
                k_abl = min(int(causal_k), d_total_b)
                causal_pos_idx = split_b["causal_pos"]
                causal_neg_idx = split_b["causal_neg"]
                causal_pos_counts.append(len(causal_pos_idx))
                causal_neg_counts.append(len(causal_neg_idx))
                causal_neg_cov_counts.append(len(split_b["causal_neg_concepts_covered"]))

                pos_texts = [concept_corpus["B_eval_texts"][i] for i in causal_pos_idx]
                neg_texts = [concept_corpus["B_eval_texts"][i] for i in causal_neg_idx]
                clean_pos = np.array([clean_b_eval_lps[i] for i in causal_pos_idx], dtype=np.float64)
                clean_neg = np.array([clean_b_eval_lps[i] for i in causal_neg_idx], dtype=np.float64)

                # Deterministic random-16 control
                gen_r = torch.Generator(device="cpu")
                gen_r.manual_seed(sha256_seed("part_a_random_16", l_a, l_b, cname, seed))
                rand_16 = torch.randperm(d_total_b, generator=gen_r)[:k_abl]

                ablate_sets: dict[str, torch.Tensor] = {}
                for mname in PART_A_METHODS:
                    if mname == "oracle_b_native":
                        ablate_sets[mname] = torch.topk(oracle_scores, k=k_abl, largest=True).indices
                    else:
                        ablate_sets[mname] = torch.topk(agg_scores_by_method[mname], k=k_abl, largest=True).indices
                ablate_sets["random_16"] = rand_16

                causal_row: dict[str, Any] = {
                    "part": "A_rosetta_causal_ablation",
                    "layer_pair": pair_key,
                    "concept": cname,
                    "k_ablated": k_abl,
                    "n_causal_pos": len(causal_pos_idx),
                    "n_causal_neg": len(causal_neg_idx),
                    "n_causal_neg_concepts_covered": len(split_b["causal_neg_concepts_covered"]),
                    "methods": {},
                }
                for mname in causal_methods:
                    hook = ZeroAblateNeuronsHook(
                        adapter_b, l_b, ablate_sets[mname], mlp_weights=b_weights
                    )
                    abl_lps = _compute_mean_next_token_logprob_batch(
                        model_b, tok_b, pos_texts + neg_texts, hook=hook, batch_size=batch_size
                    )
                    abl_pos = np.array(abl_lps[: len(pos_texts)], dtype=np.float64)
                    abl_neg = np.array(abl_lps[len(pos_texts) :], dtype=np.float64)
                    pos_drop = float(np.mean(clean_pos - abl_pos))
                    neg_drop = float(np.mean(clean_neg - abl_neg))
                    margin_drop = pos_drop - neg_drop
                    causal_pos_drops[mname].append(pos_drop)
                    causal_neg_drops[mname].append(neg_drop)
                    causal_margin_drops[mname].append(margin_drop)
                    causal_row["methods"][mname] = {
                        "pos_logprob_drop": round(pos_drop, 6),
                        "neg_logprob_drop": round(neg_drop, 6),
                        "concept_margin_drop": round(margin_drop, 6),
                        "hook_fired_count": int(hook.fired_count),
                    }
                detail_rows.append(causal_row)

        # Aggregate summary per layer pair
        oracle_margin = float(np.mean(causal_margin_drops["oracle_b_native"])) if causal_margin_drops["oracle_b_native"] else 0.0
        methods_summary: dict[str, Any] = {}
        for mname in PART_A_METHODS:
            m_entry: dict[str, Any] = {
                "mean_coalition_top5_auroc": float(np.mean(method_coal_aurocs[mname])),
                "median_coalition_top5_auroc": float(np.median(method_coal_aurocs[mname])),
                "mean_top1_auroc": float(np.mean(method_top1_aurocs[mname])),
                "mean_best_of_top5_auroc": float(np.mean(method_best5_aurocs[mname])),
                "frac_anchors_auroc_gt_080": float(np.mean([v > 0.80 for v in method_coal_aurocs[mname]])),
                "frac_anchors_auroc_gt_090": float(np.mean([v > 0.90 for v in method_coal_aurocs[mname]])),
            }
            if run_causal_ablation:
                md = float(np.mean(causal_margin_drops[mname]))
                m_entry["causal_pos_logprob_drop"] = float(np.mean(causal_pos_drops[mname]))
                m_entry["causal_neg_logprob_drop"] = float(np.mean(causal_neg_drops[mname]))
                m_entry["causal_concept_margin_drop"] = md
                m_entry["causal_pct_of_oracle_margin"] = (
                    float(100.0 * md / oracle_margin) if abs(oracle_margin) > 1e-8 else 0.0
                )
            methods_summary[mname] = m_entry

        if run_causal_ablation:
            md_r = float(np.mean(causal_margin_drops["random_16"]))
            methods_summary["random_16"] = {
                "causal_pos_logprob_drop": float(np.mean(causal_pos_drops["random_16"])),
                "causal_neg_logprob_drop": float(np.mean(causal_neg_drops["random_16"])),
                "causal_concept_margin_drop": md_r,
                "causal_pct_of_oracle_margin": (
                    float(100.0 * md_r / oracle_margin) if abs(oracle_margin) > 1e-8 else 0.0
                ),
            }

        pair_results[pair_key] = {
            "layer_a": int(l_a),
            "layer_b": int(l_b),
            "target_kind": b_weights["kind"],
            "rosetta_order_stat": "order_4_top_half_routed" if b_weights["kind"] == "moe" else "order_2",
            "oracle_split": "disjoint_50_50_B_oracle_sel_vs_B_oracle_test",
            "n_causal_pos_per_concept": int(round(np.mean(causal_pos_counts))) if causal_pos_counts else 0,
            "n_causal_neg_per_concept": int(round(np.mean(causal_neg_counts))) if causal_neg_counts else 0,
            "min_causal_neg_concepts_covered": int(min(causal_neg_cov_counts)) if causal_neg_cov_counts else 0,
            "d_total_B": d_total_b,
            "n_fit_neutral_tokens": int(z_a.shape[0]),
            "procrustes_train_cos": float(proc_map.metadata["train_cos_mean"]),
            "procrustes_heldout_cos": proc_diag["heldout_80_20_cos_mean"],
            "procrustes_out_of_span_energy_A": proc_diag["eval_out_of_span_energy_A"],
            "procrustes_semi_orth_err": _finite_or_none(proc_map.metadata.get("semi_orth_err")),
            "procrustes_calibration": proc_diag,
            "anchor_A_discover_summary": a_bundle["summary_a_auroc"][l_a],
            "methods": methods_summary,
        }

    return {
        "neutral_layer_out_B": neutral_b["layer_output"],
        "summary": pair_results,
        "details": detail_rows,
    }


# ===========================================================================
# 4. Part B: J-Space Split Test (Exact Jacobian SVD Split on B1 & B2)
# ===========================================================================


def compute_exact_layer_jacobian_subspace(
    model: nn.Module | ModelAdapter,
    input_ids: torch.Tensor,
    layer_idx: int,
    *,
    target_pos: int = -1,
    ans_pos: int = -1,
    top_m_logits: int = 32,
    max_k: int = 32,
) -> dict[str, Any]:
    """Compute exact layer-to-final top-m next-token logit Jacobian SVD subspace P_J in fp32/fp64.

    Freezes all model weights, detaches/re-roots autograd strictly at layer `layer_idx` output
    (`site="layer_output"`), computes exact gradients `grad_{h_{l}(target_pos)} logit_v` for the
    top-`top_m_logits` next tokens via `torch.autograd.grad`, and returns orthonormal right
    singular vectors `P_J` of shape `[d_model, k_eff]` (`P_J^T P_J = I`).
    """
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    inp_2d = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
    if inp_2d.ndim != 2 or inp_2d.shape[0] != 1:
        raise ValueError(f"Expected single sequence [T] or [1, T], got {tuple(inp_2d.shape)}")
    inp_2d = inp_2d.to(device=in_dev, dtype=torch.long)
    seq_len = int(inp_2d.shape[1])
    tgt_p = int(target_pos) if int(target_pos) >= 0 else seq_len + int(target_pos)
    ans_p = int(ans_pos) if int(ans_pos) >= 0 else seq_len + int(ans_pos)
    if not (0 <= tgt_p < seq_len) or not (0 <= ans_p < seq_len):
        raise IndexError(f"target_pos={tgt_p}, ans_pos={ans_p} out of bounds for seq_len={seq_len}")

    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    for p in adapter.model.parameters():
        saved_req_grad.append((p, p.requires_grad))
        p.requires_grad_(False)

    was_training = adapter.model.training
    adapter.model.eval()
    h_leaf_box: list[torch.Tensor] = []
    spec = adapter.get_layer(int(layer_idx))

    def _reroot_layer_out(mod: nn.Module, inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        # Leaf tensor detached from earlier layers -> exact Jacobian from layer_idx to logits only!
        leaf = hs.detach().requires_grad_(True)
        h_leaf_box.append(leaf)
        if isinstance(out, tuple):
            return (leaf, *out[1:])
        return leaf

    handle = spec.layer.register_forward_hook(_reroot_layer_out)
    try:
        with torch.enable_grad():
            out = _forward_with_optional_kwargs(adapter.model, inp_2d, use_cache=False)
            logits = _extract_logits_from_output(out)
            if not h_leaf_box:
                raise RuntimeError(f"Jacobian hook did not fire at layer {layer_idx}")
            h_leaf = h_leaf_box[0]
            logits_ans = logits[0, ans_p].float()
            vocab_size = int(logits_ans.shape[0])
            m_eff = min(int(top_m_logits), vocab_size)
            top_vals, top_ids = torch.topk(logits_ans, k=m_eff, largest=True)

            jac_rows: list[torch.Tensor] = []
            for i in range(m_eff):
                g_h = torch.autograd.grad(
                    top_vals[i],
                    h_leaf,
                    retain_graph=(i < m_eff - 1),
                    allow_unused=False,
                )[0]
                jac_rows.append(g_h[0, tgt_p].detach().float().cpu())

        h_target = h_leaf[0, tgt_p].detach().float().cpu()
        J = torch.stack(jac_rows, dim=0)  # [m_eff, d_A]
        J64 = J.double()
        # Mean-center top-m logit rows before SVD so P_J removes the softmax-invariant common logit-shift direction!
        J_mean = J64.mean(dim=0, keepdim=True)
        J_centered = J64 - J_mean
        j_total_e = float((J64 * J64).sum().item())
        j_shift_e = float(((J_mean * J_mean).sum() * float(m_eff)).item())
        common_shift_energy_frac = j_shift_e / max(j_total_e, 1e-30)

        _, s64, vh64 = torch.linalg.svd(J_centered, full_matrices=False)
        d_model = int(h_target.shape[0])
        # Centered m_eff-row Jacobian has rank at most m_eff - 1; exclude the zero-SV null vector!
        rank_cap = max(1, m_eff - 1) if m_eff >= 2 else m_eff
        k_eff = min(int(max_k), rank_cap, int(vh64.shape[0]), d_model)
        P_J = vh64[:k_eff, :].transpose(0, 1).float().contiguous()  # [d_A, k_eff]
        return {
            "P_J": P_J,
            "singular_values": s64[:k_eff].float().cpu(),
            "h_target": h_target,
            "top1_logit_id": int(top_ids[0].item()),
            "top_logit_ids": [int(x) for x in top_ids.detach().cpu().tolist()],
            "jacobian_row_centered": True,
            "common_shift_energy_frac": float(common_shift_energy_frac),
        }
    finally:
        handle.remove()
        for p, req in saved_req_grad:
            p.requires_grad_(req)
        if was_training:
            adapter.model.train()


def decompose_j_space_split(
    h_A: torch.Tensor,
    mu_A: torch.Tensor,
    P_J: torch.Tensor,
    k: int,
    *,
    seed: int | str | Sequence[Any] = 0,
) -> dict[str, Any]:
    """Decompose centered residual `delta = h_A - mu_A = delta_j + delta_non_j` + norm-matched random k-D split."""
    delta = (h_A.detach().float().cpu() - mu_A.detach().float().cpu()).reshape(-1)
    d_a = int(delta.shape[0])
    k_eff = min(int(k), int(P_J.shape[1]), d_a)
    if k_eff < 1:
        raise ValueError(f"Invalid k={k} for P_J shape {tuple(P_J.shape)}")

    p_k = P_J[:, :k_eff].detach().float().cpu()  # [d_A, k_eff]
    delta_j = p_k @ (p_k.transpose(0, 1) @ delta)
    delta_non_j = delta - delta_j

    norm_full = float(torch.linalg.norm(delta).item())
    norm_j = float(torch.linalg.norm(delta_j).item())
    norm_non_j = float(torch.linalg.norm(delta_non_j).item())
    recon_err = float(torch.linalg.norm((delta_j + delta_non_j) - delta).item())
    orth_cos = float(
        abs(torch.dot(delta_j, delta_non_j).item()) / max(norm_j * norm_non_j, 1e-12)
    )
    e_full = max(norm_full * norm_full, 1e-24)
    j_energy_frac = (norm_j * norm_j) / e_full
    non_j_energy_frac = (norm_non_j * norm_non_j) / e_full

    # Norm-matched AND raw unrescaled Haar-random orthogonal k-D split
    p_rand = sample_haar_orthogonal(d_a, k_eff, seed=("j_split_rand", k_eff, seed), device="cpu")
    raw_r_k = p_rand @ (p_rand.transpose(0, 1) @ delta)
    raw_r_rem = delta - raw_r_k

    rn_k = float(torch.linalg.norm(raw_r_k).item())
    rn_rem = float(torch.linalg.norm(raw_r_rem).item())
    rand_k_to_j_scale = (norm_j / rn_k) if rn_k > 1e-12 else 0.0
    rand_rem_to_non_j_scale = (norm_non_j / rn_rem) if rn_rem > 1e-12 else 0.0
    delta_rand_k = raw_r_k * rand_k_to_j_scale if rn_k > 1e-12 else torch.zeros_like(delta)
    delta_rand_rem = raw_r_rem * rand_rem_to_non_j_scale if rn_rem > 1e-12 else torch.zeros_like(delta)

    return {
        "k": k_eff,
        "delta_full": delta,
        "delta_j": delta_j,
        "delta_non_j": delta_non_j,
        "delta_rand_k": delta_rand_k,
        "delta_rand_rem": delta_rand_rem,
        "delta_rand_k_raw": raw_r_k,
        "delta_rand_rem_raw": raw_r_rem,
        "norm_full": norm_full,
        "norm_j": norm_j,
        "norm_non_j": norm_non_j,
        "norm_rand_k_raw": rn_k,
        "norm_rand_rem_raw": rn_rem,
        "rand_k_to_j_scale": float(rand_k_to_j_scale),
        "rand_rem_to_non_j_scale": float(rand_rem_to_non_j_scale),
        "j_energy_frac": float(j_energy_frac),
        "non_j_energy_frac": float(non_j_energy_frac),
        "recon_err": recon_err,
        "orth_cos": orth_cos,
    }


def transfer_component_matched_norm(
    delta_comp: torch.Tensor,
    full_delta: torch.Tensor,
    proc_map: ProcrustesMap,
    *,
    match_norm: bool = True,
    return_scale: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, float]:
    """Map a centered donor component `delta_comp` through `R` into B with optional matched centered norm."""
    R = proc_map.R.detach().float().cpu()
    mu_b = proc_map.mu_B.detach().float().cpu()
    scale = float(proc_map.s_pk)

    v_full = scale * (R @ full_delta.detach().float().cpu())
    v_comp = scale * (R @ delta_comp.detach().float().cpu())

    applied_scale = 1.0
    if match_norm:
        n_full = float(torch.linalg.norm(v_full).item())
        n_comp = float(torch.linalg.norm(v_comp).item())
        if n_comp > 1e-12 and n_full > 0.0:
            applied_scale = n_full / n_comp
            v_comp = v_comp * applied_scale

    out = mu_b + v_comp
    if return_scale:
        return out, float(applied_scale)
    return out


def build_part_b1_items_and_fit_pool(
    *,
    dryrun_synthetic: bool = False,
    n_test: int = 80,
    n_fit: int = 320,
    seed: int = 42,
) -> dict[str, Any]:
    """Build n=80 curated PopQA/Babel 2-hop items + strictly entity-disjoint POOL_FIT records."""
    babel_all = build_plato_babel_v2()
    sft_all = build_benchmark2_same_first_token()

    if dryrun_synthetic:
        all_records = make_synthetic_popqa_fixture(n_per_relation=30)
        # Keep synthetic B1 fast (e.g. n_test <= 16)
        n_half = max(2, n_test // 2)
        test_items = list(sft_all[:n_half]) + list(babel_all[: (n_test - n_half)])
        fit_records, fit_stats = select_disjoint_fit_records_v2(
            all_records,
            val_items=[],
            bench2_items=sft_all,
            babel_v2_items=babel_all,
            n_fit=min(n_fit, len(all_records)),
            relations=RELAY_FIT_RELATIONS,
            seed=seed,
        )
    else:
        all_records = load_popqa_16_cloze(split_name="test", drop_surface_leakage=True)
        # Take balanced 40 English same-first-token + 40 Babel cross-lingual (5 per each of 8 languages)
        n_sft = min(len(sft_all), n_test // 2)
        n_bab = n_test - n_sft
        # Stratified across Babel's 8 languages (15 items per language -> take every 3rd)
        by_lang: dict[str, list[RelayItem]] = defaultdict(list)
        for it in babel_all:
            by_lang[str(it.language)].append(it)
        bab_sel: list[RelayItem] = []
        lang_keys = sorted(by_lang.keys())
        idx_per_lang = {lg: 0 for lg in lang_keys}
        while len(bab_sel) < n_bab:
            progressed = False
            for lg in lang_keys:
                if len(bab_sel) >= n_bab:
                    break
                cur_i = idx_per_lang[lg]
                if cur_i < len(by_lang[lg]):
                    bab_sel.append(by_lang[lg][cur_i])
                    idx_per_lang[lg] += 1
                    progressed = True
            if not progressed:
                break
        test_items = list(sft_all[:n_sft]) + bab_sel
        fit_records, fit_stats = select_disjoint_fit_records_v2(
            all_records,
            val_items=[],
            bench2_items=sft_all,
            babel_v2_items=babel_all,
            n_fit=n_fit,
            relations=RELAY_FIT_RELATIONS,
            seed=seed,
        )

    return {
        "test_items": test_items,
        "fit_records": fit_records,
        "fit_stats": fit_stats,
    }


def run_part_b_donor_stage(
    model_a: nn.Module,
    tok_a: Any,
    *,
    b1_data: Mapping[str, Any],
    nonverbal_items: Sequence[NonVerbalItem],
    layers_a: Sequence[int],
    k_list: Sequence[int] = (8, 16, 32),
    top_m_logits: int = 32,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Donor A stage for Part B: extract B1 POOL_FIT states + exact Jacobian SVD splits for B1 & B2."""
    adapter_a = _ensure_adapter(model_a)
    in_dev = _get_input_device(adapter_a)
    pad_a = int(getattr(tok_a, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers_a})
    max_k = max(int(k) for k in k_list)

    # 1. Extract B1 POOL_FIT Donor late states (layer_output at final prompt token t_ans)
    fit_records: list[FactRecord] = list(b1_data["fit_records"])
    fit_by_rel_a: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records:
        fit_by_rel_a[rec.relation].append(rec)
    fit_prompts: list[str] = []
    for idx_f, rec in enumerate(fit_records):
        rel_pool = [r.subj for r in fit_by_rel_a[rec.relation] if r.subj != rec.subj]
        if len(rel_pool) < 2:
            rel_pool = [r.subj for r in fit_records if r.subj != rec.subj]
        d1 = rel_pool[idx_f % len(rel_pool)]
        d2 = rel_pool[(idx_f + 1) % len(rel_pool)]
        p_memo, _ = build_fit_memo_prompt(rec.subj, d1, d2)
        fit_prompts.append(p_memo)
    fit_encoded = [list(tok_a(p, add_special_tokens=True)["input_ids"]) for p in fit_prompts]
    b1_fit_states: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    with torch.no_grad():
        for start in range(0, len(fit_encoded), batch_size):
            end = min(len(fit_encoded), start + batch_size)
            chunk = fit_encoded[start:end]
            b_sz = len(chunk)
            lens = [len(ids) for ids in chunk]
            max_l = max(lens)
            inp = torch.full((b_sz, max_l), pad_a, dtype=torch.long, device=in_dev)
            attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
            for bi, ids in enumerate(chunk):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
                attn[bi, : len(ids)] = 1
            t_last = [ln - 1 for ln in lens]
            cap = ResidualCaptureHook(
                adapter_a, layers=layer_list, site="layer_output", positions=t_last, to_cpu=True
            )
            with cap:
                _forward_with_optional_kwargs(model_a, inp, attention_mask=attn, use_cache=False)
            for l_idx in layer_list:
                b1_fit_states[l_idx].append(cap.captured[l_idx].float().cpu())

    b1_fit_h_A = {l: torch.cat(v, dim=0) for l, v in b1_fit_states.items()}

    # 2. B1 test items: exact Jacobian top-32 SVD subspace P_J + h_target per item per layer
    test_items: list[RelayItem] = list(b1_data["test_items"])
    b1_test_jac: dict[int, list[dict[str, Any]]] = {l: [] for l in layer_list}
    for it in test_items:
        ids = torch.tensor(tok_a(it.donor_memo_prompt, add_special_tokens=True)["input_ids"], dtype=torch.long)
        for l_idx in layer_list:
            j_info = compute_exact_layer_jacobian_subspace(
                adapter_a,
                ids,
                layer_idx=l_idx,
                target_pos=-1,
                ans_pos=-1,
                top_m_logits=top_m_logits,
                max_k=max_k,
            )
            b1_test_jac[l_idx].append(j_info)

    # 3. B2 non-verbalized paired sentences: exact Jacobian top-32 SVD subspace P_J + h_target
    b2_test_jac: dict[int, list[dict[str, Any]]] = {l: [] for l in layer_list}
    pair_top1_same = 0
    pair_total = 0
    nv_top1_ids: list[int] = []
    for nv in nonverbal_items:
        ids = torch.tensor(tok_a(nv.text, add_special_tokens=True)["input_ids"], dtype=torch.long)
        for l_idx in layer_list:
            j_info = compute_exact_layer_jacobian_subspace(
                adapter_a,
                ids,
                layer_idx=l_idx,
                target_pos=-1,
                ans_pos=-1,
                top_m_logits=top_m_logits,
                max_k=max_k,
            )
            b2_test_jac[l_idx].append(j_info)
        nv_top1_ids.append(b2_test_jac[layer_list[0]][-1]["top1_logit_id"])

    for i in range(0, len(nv_top1_ids), 2):
        if i + 1 < len(nv_top1_ids):
            pair_total += 1
            if nv_top1_ids[i] == nv_top1_ids[i + 1]:
                pair_top1_same += 1

    return {
        "b1_fit_h_A": b1_fit_h_A,
        "b1_test_jac": b1_test_jac,
        "b2_test_jac": b2_test_jac,
        "b2_donor_pair_top1_match_rate": float(pair_top1_same / max(pair_total, 1)),
    }


@torch.no_grad()
def _capture_last_token_layer_states_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    capture_layer: int,
    swap_layer: int | None = None,
    swap_vectors: torch.Tensor | None = None,
    batch_size: int = 24,
) -> torch.Tensor:
    """Capture `layer_output` at `t_last` on `capture_layer`, optionally swapping `swap_layer` at `t_last`."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    encoded = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    n = len(encoded)
    chunks: list[torch.Tensor] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_ids = encoded[start:end]
        b_sz = len(batch_ids)
        lens = [len(ids) for ids in batch_ids]
        max_l = max(lens)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
        t_last = [ln - 1 for ln in lens]

        cap = ResidualCaptureHook(
            adapter, layers=[int(capture_layer)], site="layer_output", positions=t_last, to_cpu=True
        )
        swap = None
        if swap_layer is not None and swap_vectors is not None:
            swap = GuardedResidualKeySwapHook(
                adapter,
                layer_idx=int(swap_layer),
                z_hat_B=swap_vectors[start:end],
                positions=t_last,
                site="layer_output",
            )
        with MultiHookContext([swap, cap]):
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
        chunks.append(cap.captured[int(capture_layer)].float().cpu())

    return torch.cat(chunks, dim=0)


@torch.no_grad()
def run_part_b_recipient_stage(
    model_b: nn.Module,
    tok_b: Any,
    *,
    b_donor: Mapping[str, Any],
    b1_data: Mapping[str, Any],
    nonverbal_items: Sequence[NonVerbalItem],
    neutral_out_A: Mapping[int, torch.Tensor],
    neutral_out_B: Mapping[int, torch.Tensor],
    layers_a: Sequence[int],
    layer_b_mid: int,
    layer_b_probe_offset: int = 4,
    k_list: Sequence[int] = (8, 16, 32),
    seed: int = 42,
    batch_size: int = 24,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Recipient B stage for Part B: evaluates (B1) 2-Hop Entity Swap & (B2) Non-Verbalized State Probes."""
    adapter_b = _ensure_adapter(model_b)
    l_mid = int(layer_b_mid)
    l_probe = min(adapter_b.n_layers - 1, l_mid + int(layer_b_probe_offset))
    k_vals = [int(k) for k in k_list]
    primary_k = 16 if 16 in k_vals else k_vals[0]

    # -----------------------------------------------------------------------
    # (B1) Factual 2-Hop / Entity Swap (n=80)
    # -----------------------------------------------------------------------
    fit_records: list[FactRecord] = list(b1_data["fit_records"])
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records:
        fit_by_rel[rec.relation].append(rec)

    test_items: list[RelayItem] = list(b1_data["test_items"])
    # Ensure every test relation has host candidates; fall back to all fit records if needed
    host_pool_by_rel: dict[str, list[FactRecord]] = dict(fit_by_rel)
    for it in test_items:
        if len(host_pool_by_rel.get(it.relation, [])) < 4:
            host_pool_by_rel[it.relation] = list(fit_records)
    assign_benign_hosts_v2(test_items, host_pool_by_rel, tok_b, seed=seed)

    # Extract Recipient B's POOL_FIT subject states at l_mid
    fit_prompts_b: list[str] = []
    fit_pos_b: list[int] = []
    fit_rels: list[str] = []
    for idx_r, rec in enumerate(fit_records):
        p_str, c_span = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            rec.subj,
            host_pool_by_rel,
            forbidden_answers=rec.possible_answers,
            forbidden_subjects=[rec.subj],
            seed_tag=f"part_b1_fit_{idx_r}",
        )
        pos = locate_subject_last_token(tok_b, p_str, rec.subj, char_span=c_span, add_special_tokens=True)
        fit_prompts_b.append(p_str)
        fit_pos_b.append(int(pos))
        fit_rels.append(rec.relation)

    in_dev = _get_input_device(adapter_b)
    linalg_dev = in_dev if in_dev.type == "cuda" else torch.device("cpu")
    pad_b = int(getattr(tok_b, "pad_token_id", 0) or 0)

    def _capture_b_subj_states(prompts: Sequence[str], positions: Sequence[int]) -> torch.Tensor:
        enc = [list(tok_b(p, add_special_tokens=True)["input_ids"]) for p in prompts]
        out_chunks: list[torch.Tensor] = []
        for s0 in range(0, len(enc), batch_size):
            s1 = min(len(enc), s0 + batch_size)
            ch = enc[s0:s1]
            b_sz = len(ch)
            max_l = max(len(ids) for ids in ch)
            inp = torch.full((b_sz, max_l), pad_b, dtype=torch.long, device=in_dev)
            attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
            for bi, ids in enumerate(ch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
                attn[bi, : len(ids)] = 1
            cap = ResidualCaptureHook(
                adapter_b, layers=[l_mid], site="layer_output", positions=list(positions[s0:s1]), to_cpu=True
            )
            with cap:
                _forward_with_optional_kwargs(model_b, inp, attention_mask=attn, use_cache=False)
            out_chunks.append(cap.captured[l_mid].float().cpu())
        return torch.cat(out_chunks, dim=0)

    b1_fit_h_B = _capture_b_subj_states(fit_prompts_b, fit_pos_b)

    # Also capture Recipient B's own mid-layer self-swap ceiling states for true English e1
    self_prompts_b: list[str] = []
    self_pos_b: list[int] = []
    for idx_t, it in enumerate(test_items):
        p_str, c_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.entity_e1_en,
            host_pool_by_rel,
            forbidden_answers=it.e2_aliases,
            forbidden_subjects=[it.entity_e1_en, it.entity_e1],
            seed_tag=f"part_b1_self_{idx_t}",
        )
        pos = locate_subject_last_token(tok_b, p_str, it.entity_e1_en, char_span=c_span, add_special_tokens=True)
        self_prompts_b.append(p_str)
        self_pos_b.append(int(pos))
    b1_self_h_B = _capture_b_subj_states(self_prompts_b, self_pos_b)

    host_prompts_b1: list[str] = []
    host_pos_b1: list[int] = []
    for idx_t, it in enumerate(test_items):
        hp_str, hc_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.host_subject,
            host_pool_by_rel,
            forbidden_answers=list(it.e2_aliases) + list(it.host_answer_aliases),
            forbidden_subjects=[it.entity_e1_en, it.entity_e1, it.host_subject],
            seed_tag=f"part_b1_host_{idx_t}",
        )
        h_pos = locate_subject_last_token(tok_b, hp_str, it.host_subject, char_span=hc_span, add_special_tokens=True)
        host_prompts_b1.append(hp_str)
        host_pos_b1.append(int(h_pos))
    gold_ans_b1 = [it.answer_e2 for it in test_items]
    gold_aliases_b1 = [it.e2_aliases for it in test_items]

    # Self-swap ceiling once
    def _eval_b1_vecs(vecs: torch.Tensor) -> list[dict[str, Any]]:
        def _hf(chunk_idx: list[int], pos_chunk: list[int]) -> GuardedResidualKeySwapHook:
            return GuardedResidualKeySwapHook(
                adapter_b,
                layer_idx=l_mid,
                z_hat_B=vecs[chunk_idx],
                positions=pos_chunk,
                site="layer_output",
            )

        return evaluate_recipient_arm_eos_safe(
            model_b,
            tok_b,
            host_prompts_b1,
            host_pos_b1,
            gold_ans_b1,
            gold_aliases_b1,
            hook_factory=_hf,
            max_new_tokens=int(max_new_tokens),
            batch_size=batch_size,
            compute_full_logp=False,
        )

    self_eval = _eval_b1_vecs(b1_self_h_B)
    self_acc = float(np.mean([r["acc_hop2"] for r in self_eval]))
    self_lp0 = float(np.mean([r["lp0"] for r in self_eval]))

    b1_summary: dict[str, Any] = {
        "n_items": len(test_items),
        "layer_b_mid": l_mid,
        "self_swap_ceiling": {"acc": self_acc, "lp0": self_lp0},
        "by_donor_layer": {},
    }
    detail_rows: list[dict[str, Any]] = []

    for l_a in layers_a:
        l_key = f"L{l_a}->L{l_mid}"
        h_fit_a = b_donor["b1_fit_h_A"][l_a]
        proc_b1 = fit_procrustes(h_fit_a, b1_fit_h_B, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")
        shuf_b1 = fit_within_relation_shuffled_procrustes(
            h_fit_a, b1_fit_h_B, fit_rels, seed=seed, device=linalg_dev
        )

        # Build vector tensors for every arm (recording exact applied rescaling factors!)
        jac_list = b_donor["b1_test_jac"][l_a]
        z_a_b1_eval = torch.stack([j["h_target"] for j in jac_list], dim=0) if jac_list else None
        proc_b1_diag = evaluate_procrustes_calibration_diagnostics(
            h_fit_a,
            b1_fit_h_B,
            proc_b1,
            z_a_eval=z_a_b1_eval,
            seed=("part_b1_proc", l_a, l_mid, seed),
            device=linalg_dev,
        )
        b1_shift_fracs = [float(j.get("common_shift_energy_frac", 0.0)) for j in jac_list]

        arm_vecs: dict[str, list[torch.Tensor]] = defaultdict(list)
        arm_transfer_scales: dict[str, list[float]] = defaultdict(list)
        arm_total_scales: dict[str, list[float]] = defaultdict(list)
        energy_stats: dict[int, dict[str, list[float]]] = {
            k: {"j_energy_frac": [], "non_j_energy_frac": [], "recon_err": [], "orth_cos": []}
            for k in k_vals
        }

        def _append_b1_arm(aname: str, delta_c: torch.Tensor, full_d: torch.Tensor, *, match_norm: bool, pre_scale: float = 1.0) -> None:
            vec, tr_scale = transfer_component_matched_norm(
                delta_c, full_d, proc_b1, match_norm=match_norm, return_scale=True
            )
            arm_vecs[aname].append(vec)
            arm_transfer_scales[aname].append(float(tr_scale))
            arm_total_scales[aname].append(float(pre_scale) * float(tr_scale))

        for idx_i, j_info in enumerate(jac_list):
            h_a = j_info["h_target"]
            p_j = j_info["P_J"]
            full_delta = h_a - proc_b1.mu_A
            _append_b1_arm("full", full_delta, full_delta, match_norm=False)
            arm_vecs["shuffled_r"].append(map_key(h_a, shuf_b1, mode="pk"))
            arm_transfer_scales["shuffled_r"].append(1.0)
            arm_total_scales["shuffled_r"].append(1.0)

            for k in k_vals:
                sp = decompose_j_space_split(h_a, proc_b1.mu_A, p_j, k=k, seed=("b1", l_a, idx_i, seed))
                energy_stats[k]["j_energy_frac"].append(sp["j_energy_frac"])
                energy_stats[k]["non_j_energy_frac"].append(sp["non_j_energy_frac"])
                energy_stats[k]["recon_err"].append(sp["recon_err"])
                energy_stats[k]["orth_cos"].append(sp["orth_cos"])

                _append_b1_arm(f"j_space_only_k{k}", sp["delta_j"], full_delta, match_norm=True)
                _append_b1_arm(f"non_j_remainder_k{k}", sp["delta_non_j"], full_delta, match_norm=True)
                _append_b1_arm(
                    f"rand_k{k}", sp["delta_rand_k"], full_delta, match_norm=True, pre_scale=sp["rand_k_to_j_scale"]
                )
                _append_b1_arm(
                    f"rand_remainder_k{k}",
                    sp["delta_rand_rem"],
                    full_delta,
                    match_norm=True,
                    pre_scale=sp["rand_rem_to_non_j_scale"],
                )
                if k == primary_k:
                    _append_b1_arm(f"j_space_only_k{k}_raw", sp["delta_j"], full_delta, match_norm=False)
                    _append_b1_arm(f"non_j_remainder_k{k}_raw", sp["delta_non_j"], full_delta, match_norm=False)
                    _append_b1_arm(f"rand_k{k}_raw", sp["delta_rand_k_raw"], full_delta, match_norm=False)
                    _append_b1_arm(f"rand_rem_k{k}_raw", sp["delta_rand_rem_raw"], full_delta, match_norm=False)

        arm_evals: dict[str, list[dict[str, Any]]] = {}
        for aname, vlist in arm_vecs.items():
            arm_evals[aname] = _eval_b1_vecs(torch.stack(vlist, dim=0))

        shuf_lps = np.array([r["lp0"] for r in arm_evals["shuffled_r"]], dtype=np.float64)
        arms_summary: dict[str, Any] = {}
        for aname, eval_list in arm_evals.items():
            lps = np.array([r["lp0"] for r in eval_list], dtype=np.float64)
            accs = np.array([float(r["acc_hop2"]) for r in eval_list], dtype=np.float64)
            tr_sc = arm_transfer_scales[aname]
            tot_sc = arm_total_scales[aname]
            arms_summary[aname] = {
                "acc": float(accs.mean()),
                "lp0": float(lps.mean()),
                "net_delta_lp0": float((lps - shuf_lps).mean()),
                "mean_transfer_rescale_factor": float(np.mean(tr_sc)),
                "median_transfer_rescale_factor": float(np.median(tr_sc)),
                "max_transfer_rescale_factor": float(np.max(tr_sc)),
                "mean_total_rescale_from_raw": float(np.mean(tot_sc)),
            }

        for idx_i, it in enumerate(test_items):
            detail_rows.append(
                {
                    "part": "B1_j_space_2hop",
                    "layer_pair": l_key,
                    "item_id": it.item_id,
                    "entity_e1_en": it.entity_e1_en,
                    "answer_e2": it.answer_e2,
                    "full_correct": bool(arm_evals["full"][idx_i]["acc_hop2"]),
                    f"j_k{primary_k}_correct": bool(arm_evals[f"j_space_only_k{primary_k}"][idx_i]["acc_hop2"]),
                    f"non_j_k{primary_k}_correct": bool(arm_evals[f"non_j_remainder_k{primary_k}"][idx_i]["acc_hop2"]),
                    f"rand_k{primary_k}_correct": bool(arm_evals[f"rand_k{primary_k}"][idx_i]["acc_hop2"]),
                    f"rand_rem_k{primary_k}_correct": bool(arm_evals[f"rand_remainder_k{primary_k}"][idx_i]["acc_hop2"]),
                    f"rand_k{primary_k}_raw_correct": bool(arm_evals[f"rand_k{primary_k}_raw"][idx_i]["acc_hop2"]),
                    f"rand_rem_k{primary_k}_raw_correct": bool(arm_evals[f"rand_rem_k{primary_k}_raw"][idx_i]["acc_hop2"]),
                    "shuffled_r_correct": bool(arm_evals["shuffled_r"][idx_i]["acc_hop2"]),
                }
            )

        b1_summary["by_donor_layer"][l_key] = {
            "procrustes_train_cos": float(proc_b1.metadata["train_cos_mean"]),
            "procrustes_heldout_cos": proc_b1_diag["heldout_80_20_cos_mean"],
            "procrustes_out_of_span_energy_A": proc_b1_diag["eval_out_of_span_energy_A"],
            "procrustes_calibration": proc_b1_diag,
            "jacobian_row_centered": True,
            "mean_jacobian_common_shift_energy_frac": float(np.mean(b1_shift_fracs)) if b1_shift_fracs else 0.0,
            "j_subspace_diagnostics": {
                f"k{k}": {
                    "mean_j_energy_frac": float(np.mean(energy_stats[k]["j_energy_frac"])),
                    "mean_non_j_energy_frac": float(np.mean(energy_stats[k]["non_j_energy_frac"])),
                    "max_recon_err": float(np.max(energy_stats[k]["recon_err"])),
                    "max_orth_cos": float(np.max(energy_stats[k]["orth_cos"])),
                }
                for k in k_vals
            },
            "arms": arms_summary,
        }

    # -----------------------------------------------------------------------
    # (B2) Non-Verbalized State Probe Readout on Qwen (n=120 paired sentences)
    # -----------------------------------------------------------------------
    nv_texts = [nv.text for nv in nonverbal_items]
    nv_hosts = [nv.host_prompt for nv in nonverbal_items]
    native_probe_states = _capture_last_token_layer_states_batch(
        model_b, tok_b, nv_texts, capture_layer=l_probe, batch_size=batch_size
    )
    host_null_states = _capture_last_token_layer_states_batch(
        model_b, tok_b, nv_hosts, capture_layer=l_probe, batch_size=batch_size
    )
    # Qwen Self-Swap ceiling arm in B2: inject Qwen's OWN `nv.text` state at `L_mid` into `nv_hosts`
    # so we cleanly separate host-prompt format mismatch from cross-family transfer!
    qwen_nv_mid_states = _capture_last_token_layer_states_batch(
        model_b, tok_b, nv_texts, capture_layer=l_mid, batch_size=batch_size
    )
    qwen_self_swap_probe_states = _capture_last_token_layer_states_batch(
        model_b,
        tok_b,
        nv_hosts,
        capture_layer=l_probe,
        swap_layer=l_mid,
        swap_vectors=qwen_nv_mid_states,
        batch_size=batch_size,
    )

    attrs = sorted({nv.attribute for nv in nonverbal_items})
    attr_indices: dict[str, list[int]] = {
        a: [i for i, nv in enumerate(nonverbal_items) if nv.attribute == a] for a in attrs
    }

    native_probes: dict[str, dict[str, Any]] = {}
    native_summary: dict[str, dict[str, float]] = {}
    host_null_summary: dict[str, dict[str, float]] = {}
    qwen_self_swap_summary: dict[str, dict[str, float]] = {}
    for a in attrs:
        idxs = attr_indices[a]
        y_a = [nonverbal_items[i].label for i in idxs]
        p_a = [nonverbal_items[i].pair_id for i in idxs]
        pb = fit_l2_logistic_probe_cv(native_probe_states[idxs], y_a, p_a, n_folds=5, reg_lambda=10.0)
        native_probes[a] = pb
        native_summary[a] = {
            "acc": pb["native_acc"],
            "auroc": pb["native_auroc"],
            "signed_margin": pb["native_signed_margin"],
        }
        host_null_summary[a] = eval_probe_cv_on_transferred(pb, host_null_states[idxs], y_a)
        qwen_self_swap_summary[a] = eval_probe_cv_on_transferred(pb, qwen_self_swap_probe_states[idxs], y_a)

    b2_summary: dict[str, Any] = {
        "n_items": len(nonverbal_items),
        "layer_b_mid": l_mid,
        "layer_b_probe": l_probe,
        "donor_pair_top1_next_token_match_rate": float(b_donor["b2_donor_pair_top1_match_rate"]),
        "qwen_native_5fold_cv": {
            "per_attribute": native_summary,
            "mean_acc": float(np.mean([v["acc"] for v in native_summary.values()])),
            "mean_auroc": float(np.mean([v["auroc"] for v in native_summary.values()])),
        },
        "qwen_self_swap_ceiling": {
            "per_attribute": qwen_self_swap_summary,
            "mean_acc": float(np.mean([v["acc"] for v in qwen_self_swap_summary.values()])),
            "mean_auroc": float(np.mean([v["auroc"] for v in qwen_self_swap_summary.values()])),
            "mean_signed_margin": float(np.mean([v["signed_margin"] for v in qwen_self_swap_summary.values()])),
        },
        "unmodified_host_null": {
            "per_attribute": host_null_summary,
            "mean_acc": float(np.mean([v["acc"] for v in host_null_summary.values()])),
            "mean_auroc": float(np.mean([v["auroc"] for v in host_null_summary.values()])),
        },
        "by_donor_layer": {},
    }

    z_b_neut_mid = neutral_out_B[l_mid]
    for l_a in layers_a:
        l_key = f"L{l_a}->L{l_mid}_probeL{l_probe}"
        z_a_neut = neutral_out_A[l_a]
        proc_b2 = fit_procrustes(z_a_neut, z_b_neut_mid, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")
        rand_R_b2 = sample_haar_orthogonal(
            proc_b2.d_B, proc_b2.d_A, seed=("b2_shuffled_r", l_a, l_mid, seed), device="cpu"
        )
        shuf_b2 = ProcrustesMap(
            R=rand_R_b2,
            mu_A=proc_b2.mu_A,
            mu_B=proc_b2.mu_B,
            s_pk=proc_b2.s_pk,
            s_pull=proc_b2.s_pull,
            s_push=proc_b2.s_push,
            d_A=proc_b2.d_A,
            d_B=proc_b2.d_B,
            n_train=proc_b2.n_train,
            rank=proc_b2.rank,
            kind="random_orth",
        )

        jac_list = b_donor["b2_test_jac"][l_a]
        z_a_b2_eval = torch.stack([j["h_target"] for j in jac_list], dim=0) if jac_list else None
        proc_b2_diag = evaluate_procrustes_calibration_diagnostics(
            z_a_neut,
            z_b_neut_mid,
            proc_b2,
            z_a_eval=z_a_b2_eval,
            seed=("part_b2_proc", l_a, l_mid, seed),
            device=linalg_dev,
        )
        b2_shift_fracs = [float(j.get("common_shift_energy_frac", 0.0)) for j in jac_list]

        arm_vecs_b2: dict[str, list[torch.Tensor]] = defaultdict(list)
        arm_tr_scales_b2: dict[str, list[float]] = defaultdict(list)
        arm_tot_scales_b2: dict[str, list[float]] = defaultdict(list)
        energy_b2: dict[int, list[float]] = {k: [] for k in k_vals}

        def _append_b2_arm(aname: str, delta_c: torch.Tensor, full_d: torch.Tensor, *, match_norm: bool, pre_scale: float = 1.0) -> None:
            vec, tr_scale = transfer_component_matched_norm(
                delta_c, full_d, proc_b2, match_norm=match_norm, return_scale=True
            )
            arm_vecs_b2[aname].append(vec)
            arm_tr_scales_b2[aname].append(float(tr_scale))
            arm_tot_scales_b2[aname].append(float(pre_scale) * float(tr_scale))

        for idx_i, j_info in enumerate(jac_list):
            h_a = j_info["h_target"]
            p_j = j_info["P_J"]
            full_delta = h_a - proc_b2.mu_A
            _append_b2_arm("full", full_delta, full_delta, match_norm=False)
            arm_vecs_b2["shuffled_r"].append(map_key(h_a, shuf_b2, mode="pk"))
            arm_tr_scales_b2["shuffled_r"].append(1.0)
            arm_tot_scales_b2["shuffled_r"].append(1.0)

            for k in k_vals:
                sp = decompose_j_space_split(h_a, proc_b2.mu_A, p_j, k=k, seed=("b2", l_a, idx_i, seed))
                energy_b2[k].append(sp["j_energy_frac"])
                _append_b2_arm(f"j_space_only_k{k}", sp["delta_j"], full_delta, match_norm=True)
                _append_b2_arm(f"non_j_remainder_k{k}", sp["delta_non_j"], full_delta, match_norm=True)
                _append_b2_arm(
                    f"rand_k{k}", sp["delta_rand_k"], full_delta, match_norm=True, pre_scale=sp["rand_k_to_j_scale"]
                )
                _append_b2_arm(
                    f"rand_remainder_k{k}",
                    sp["delta_rand_rem"],
                    full_delta,
                    match_norm=True,
                    pre_scale=sp["rand_rem_to_non_j_scale"],
                )
                if k == primary_k:
                    _append_b2_arm(f"j_space_only_k{k}_raw", sp["delta_j"], full_delta, match_norm=False)
                    _append_b2_arm(f"non_j_remainder_k{k}_raw", sp["delta_non_j"], full_delta, match_norm=False)
                    _append_b2_arm(f"rand_k{k}_raw", sp["delta_rand_k_raw"], full_delta, match_norm=False)
                    _append_b2_arm(f"rand_rem_k{k}_raw", sp["delta_rand_rem_raw"], full_delta, match_norm=False)

        b2_arms_summary: dict[str, Any] = {}
        for aname, vlist in arm_vecs_b2.items():
            swap_t = torch.stack(vlist, dim=0)
            downstream_h = _capture_last_token_layer_states_batch(
                model_b,
                tok_b,
                nv_hosts,
                capture_layer=l_probe,
                swap_layer=l_mid,
                swap_vectors=swap_t,
                batch_size=batch_size,
            )
            per_attr: dict[str, dict[str, float]] = {}
            for a in attrs:
                idxs = attr_indices[a]
                y_a = [nonverbal_items[i].label for i in idxs]
                per_attr[a] = eval_probe_cv_on_transferred(native_probes[a], downstream_h[idxs], y_a)
            tr_sc = arm_tr_scales_b2[aname]
            tot_sc = arm_tot_scales_b2[aname]
            b2_arms_summary[aname] = {
                "mean_acc": float(np.mean([v["acc"] for v in per_attr.values()])),
                "mean_auroc": float(np.mean([v["auroc"] for v in per_attr.values()])),
                "mean_signed_margin": float(np.mean([v["signed_margin"] for v in per_attr.values()])),
                "mean_transfer_rescale_factor": float(np.mean(tr_sc)),
                "median_transfer_rescale_factor": float(np.median(tr_sc)),
                "max_transfer_rescale_factor": float(np.max(tr_sc)),
                "mean_total_rescale_from_raw": float(np.mean(tot_sc)),
                "per_attribute": per_attr,
            }

        detail_rows.append(
            {
                "part": "B2_nonverbal_state_summary",
                "layer_pair": l_key,
                "native_mean_auroc": round(b2_summary["qwen_native_5fold_cv"]["mean_auroc"], 5),
                "qwen_self_swap_mean_auroc": round(b2_summary["qwen_self_swap_ceiling"]["mean_auroc"], 5),
                "full_mean_auroc": round(b2_arms_summary["full"]["mean_auroc"], 5),
                f"j_k{primary_k}_mean_auroc": round(b2_arms_summary[f"j_space_only_k{primary_k}"]["mean_auroc"], 5),
                f"non_j_k{primary_k}_mean_auroc": round(b2_arms_summary[f"non_j_remainder_k{primary_k}"]["mean_auroc"], 5),
                f"rand_k{primary_k}_raw_mean_auroc": round(b2_arms_summary[f"rand_k{primary_k}_raw"]["mean_auroc"], 5),
                f"rand_rem_k{primary_k}_raw_mean_auroc": round(b2_arms_summary[f"rand_rem_k{primary_k}_raw"]["mean_auroc"], 5),
                "shuffled_r_mean_auroc": round(b2_arms_summary["shuffled_r"]["mean_auroc"], 5),
            }
        )

        b2_summary["by_donor_layer"][l_key] = {
            "procrustes_train_cos": float(proc_b2.metadata["train_cos_mean"]),
            "procrustes_heldout_cos": proc_b2_diag["heldout_80_20_cos_mean"],
            "procrustes_out_of_span_energy_A": proc_b2_diag["eval_out_of_span_energy_A"],
            "procrustes_calibration": proc_b2_diag,
            "jacobian_row_centered": True,
            "mean_jacobian_common_shift_energy_frac": float(np.mean(b2_shift_fracs)) if b2_shift_fracs else 0.0,
            "mean_j_energy_frac": {f"k{k}": float(np.mean(energy_b2[k])) for k in k_vals},
            "arms": b2_arms_summary,
        }

    return {
        "summary": {"B1_factual_2hop": b1_summary, "B2_nonverbal_probe": b2_summary},
        "details": detail_rows,
    }


# ===========================================================================
# 5. Part C: PLATO-BASIS-TEST — SwiGLU vs REAL Llama-Scope 32k SAE vs W_down SVD
# ===========================================================================


def _load_safetensors_tensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Load safetensors file via `safetensors.torch.load_file`, with pure-PyTorch fallback."""
    p = Path(path)
    try:
        from safetensors.torch import load_file

        return load_file(str(p), device="cpu")
    except ImportError:
        pass

    # Pure-PyTorch binary safetensors parser fallback (supports F32, F16, BF16, F64)
    dtype_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
    }
    raw = p.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: dict[str, torch.Tensor] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt = dtype_map[meta["dtype"]]
        shape = tuple(int(x) for x in meta["shape"])
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        buf = bytearray(raw[data_start + off0 : data_start + off1])
        t = torch.frombuffer(buf, dtype=dt).reshape(shape).clone()
        tensors[k] = t
    return tensors


class LlamaScopeJumpReLUSAE(nn.Module):
    """Exact fp32 JumpReLU SAE matching OpenMOSS `fnlp/Llama3_1-8B-Base-LXR-8x` & SAELens.

    Folds `dataset_average_activation_norm` scaling (`s = sqrt(d_model) / avg_norm`) and
    per-feature decoder norms (`sparsity_include_decoder_norm=True`) into an equivalent
    unit-norm decoder parameterization:
        ||W_dec_unit[i]||_2 == 1.0  for all i in {0 .. d_sae - 1}
        x_hat = c @ W_dec_unit + b_dec  (algebraically identical to raw JumpReLU forward!)
    so every feature coordinate `c_i` has exact residual write norm `|c_i|` for fair
    Blind (`|Delta c|`), 1-Backward J-Lens (`g . Delta c`), and `Q_{2Pi}` comparisons!
    """

    def __init__(
        self,
        *,
        encoder_weight: torch.Tensor,  # [d_sae, d_model]
        encoder_bias: torch.Tensor,  # [d_sae]
        decoder_weight: torch.Tensor,  # [d_model, d_sae]
        decoder_bias: torch.Tensor,  # [d_model]
        jump_relu_threshold: float,
        dataset_avg_norm_in: float | None = None,
        dataset_avg_norm_out: float | None = None,
        apply_decoder_bias_to_pre_encoder: bool = False,
        sparsity_include_decoder_norm: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        d_sae, d_model = int(encoder_weight.shape[0]), int(encoder_weight.shape[1])
        if tuple(decoder_weight.shape) != (d_model, d_sae):
            raise ValueError(
                f"Expected decoder_weight shape {(d_model, d_sae)}, got {tuple(decoder_weight.shape)}"
            )
        self.d_model = d_model
        self.d_sae = d_sae
        self.jump_relu_threshold = float(jump_relu_threshold)
        self.apply_decoder_bias_to_pre_encoder = bool(apply_decoder_bias_to_pre_encoder)
        self.sparsity_include_decoder_norm = bool(sparsity_include_decoder_norm)
        self.metadata = dict(metadata or {})

        s_in = (math.sqrt(float(d_model)) / float(dataset_avg_norm_in)) if dataset_avg_norm_in else 1.0
        s_out = (math.sqrt(float(d_model)) / float(dataset_avg_norm_out)) if dataset_avg_norm_out else s_in
        self.s_in = float(s_in)
        self.s_out = float(s_out)

        # Fold dataset-wise activation norm scaling into raw-residual-space weights (fp32)
        w_enc = encoder_weight.detach().float().transpose(0, 1).contiguous() * s_in  # [d_model, d_sae]
        b_enc = encoder_bias.detach().float().contiguous()  # [d_sae]
        w_dec = decoder_weight.detach().float().transpose(0, 1).contiguous() / s_out  # [d_sae, d_model]
        b_dec = decoder_bias.detach().float().contiguous() / s_out  # [d_model]

        # Normalize decoder rows to exact unit L2 norm; track dec_norms = ||W_dec[i]||_2
        dec_norms = torch.linalg.norm(w_dec, dim=-1).clamp_min(1e-12)  # [d_sae]
        w_dec_unit = w_dec / dec_norms.unsqueeze(-1)  # [d_sae, d_model], unit rows!

        self.register_buffer("W_enc", w_enc)
        self.register_buffer("b_enc", b_enc)
        self.register_buffer("W_dec_unit", w_dec_unit)
        self.register_buffer("b_dec", b_dec)
        self.register_buffer("dec_norms", dec_norms)

    @classmethod
    def from_pretrained_hf(
        cls,
        repo_id: str = "fnlp/Llama3_1-8B-Base-LXR-8x",
        folder: str = "Llama3_1-8B-Base-L16R-8x",
        device: torch.device | str = "cpu",
    ) -> "LlamaScopeJumpReLUSAE":
        from huggingface_hub import hf_hub_download

        hp_path = hf_hub_download(repo_id=repo_id, filename=f"{folder}/hyperparams.json")
        st_path = hf_hub_download(repo_id=repo_id, filename=f"{folder}/checkpoints/final.safetensors")

        with open(hp_path, "r", encoding="utf-8") as fh:
            hp = json.load(fh)
        sd = _load_safetensors_tensors(st_path)

        avg_norm = hp.get("dataset_average_activation_norm") or {}
        norm_in = avg_norm.get("in") if hp.get("norm_activation") == "dataset-wise" else None
        norm_out = avg_norm.get("out") if hp.get("norm_activation") == "dataset-wise" else None

        sae = cls(
            encoder_weight=sd["encoder.weight"],
            encoder_bias=sd["encoder.bias"],
            decoder_weight=sd["decoder.weight"],
            decoder_bias=sd["decoder.bias"],
            jump_relu_threshold=float(hp["jump_relu_threshold"]),
            dataset_avg_norm_in=float(norm_in) if norm_in is not None else None,
            dataset_avg_norm_out=float(norm_out) if norm_out is not None else None,
            apply_decoder_bias_to_pre_encoder=bool(hp.get("apply_decoder_bias_to_pre_encoder", False)),
            sparsity_include_decoder_norm=bool(hp.get("sparsity_include_decoder_norm", True)),
            metadata={
                "repo_id": repo_id,
                "folder": folder,
                "hook_point_in": hp.get("hook_point_in"),
                "hyperparams": hp,
            },
        )
        return sae.to(device=device)

    @torch.no_grad()
    def encode_unit(self, x: torch.Tensor) -> torch.Tensor:
        """Encode raw residual `x [..., d_model]` into unit-decoder-norm feature coords `c [..., d_sae]`."""
        x_f = x.to(device=self.W_enc.device, dtype=torch.float32)
        if self.apply_decoder_bias_to_pre_encoder:
            x_f = x_f - self.b_dec
        h_pre = x_f @ self.W_enc + self.b_enc  # [..., d_sae]
        if self.sparsity_include_decoder_norm:
            # Exact Llama-Scope gate: h_pre_i * ||W_dec[i]||_2 > jump_relu_threshold
            c_pre = h_pre * self.dec_norms
            c = F.relu(c_pre) * (c_pre > self.jump_relu_threshold).to(torch.float32)
            return c
        f = F.relu(h_pre) * (h_pre > self.jump_relu_threshold).to(torch.float32)
        return f * self.dec_norms

    @torch.no_grad()
    def decode_unit(self, c: torch.Tensor) -> torch.Tensor:
        """Decode unit-decoder-norm feature coords `c [..., d_sae]` -> `x_hat [..., d_model]`."""
        c_f = c.to(device=self.W_dec_unit.device, dtype=torch.float32)
        return c_f @ self.W_dec_unit + self.b_dec

    @torch.no_grad()
    def forward_with_metrics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        x_f = x.to(device=self.W_enc.device, dtype=torch.float32)
        c = self.encode_unit(x_f)
        x_hat = self.decode_unit(c)
        diff = x_f - x_hat
        l0 = float((c > 0.0).float().sum(dim=-1).mean().item())
        rel_err = float(
            (torch.linalg.norm(diff, dim=-1) / torch.linalg.norm(x_f, dim=-1).clamp_min(1e-12)).mean().item()
        )
        # Fraction of variance unexplained (FVU) across batch
        x_centered = x_f - x_f.mean(dim=0, keepdim=True)
        var_tot = float((x_centered.pow(2).sum()).clamp_min(1e-12).item())
        mse_tot = float(diff.pow(2).sum().item())
        fvu = mse_tot / var_tot
        return x_hat, c, {
            "mean_l0": l0,
            "mean_rel_recon_err": rel_err,
            "fvu": float(fvu),
            "r2": float(1.0 - fvu),
        }


def build_synthetic_jumprelu_sae(
    d_model: int,
    d_sae: int,
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
    jump_relu_threshold: float = 0.25,
    dataset_avg_norm: float = 4.0,
) -> LlamaScopeJumpReLUSAE:
    """Build a well-conditioned synthetic JumpReLU SAE exercising exact Llama-Scope folding."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("synthetic_jumprelu_sae", d_model, d_sae, seed))
    w_dec_raw = torch.randn((d_model, d_sae), generator=gen, dtype=torch.float32)
    # Deliberately vary decoder column norms across [0.4, 2.0] to exercise decoder-norm folding!
    col_scales = torch.linspace(0.4, 2.0, d_sae, dtype=torch.float32)
    w_dec_raw = F.normalize(w_dec_raw, dim=0, eps=1e-12) * col_scales.unsqueeze(0)
    # Initialize encoder close to transpose so synthetic SAE has realistic non-trivial reconstruction
    w_enc_raw = w_dec_raw.transpose(0, 1).contiguous() * (1.0 / max(math.sqrt(d_sae / d_model), 1.0))
    b_enc_raw = torch.full((d_sae,), -0.05, dtype=torch.float32)
    b_dec_raw = torch.zeros((d_model,), dtype=torch.float32)
    return LlamaScopeJumpReLUSAE(
        encoder_weight=w_enc_raw,
        encoder_bias=b_enc_raw,
        decoder_weight=w_dec_raw,
        decoder_bias=b_dec_raw,
        jump_relu_threshold=jump_relu_threshold,
        dataset_avg_norm_in=dataset_avg_norm,
        dataset_avg_norm_out=dataset_avg_norm,
        apply_decoder_bias_to_pre_encoder=False,
        sparsity_include_decoder_norm=True,
        metadata={"synthetic": True, "d_model": d_model, "d_sae": d_sae},
    ).to(device=device)


@torch.no_grad()
def compute_basis_sparse_delta(
    delta_c: torch.Tensor,  # [B, D] fp32 coordinate deficit
    W_unit: torch.Tensor,  # [d_model, D] fp32 unit-norm dictionary columns
    grad_x: torch.Tensor,  # [B, d_model] fp32 1-backward gradient
    *,
    k: int,
    mode: str,  # "blind" | "jlens"
    use_q2pi: bool = False,
    q2pi_transform: FastOrthogonalTransform | None = None,
    seed: int = 0,
    layer_idx: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute exact fp32 sparse residual delta in any unit-column dictionary OR its Q_{2Pi} null.

    Guarantees exact per-item write-norm matching (`||delta_x_q2pi||_2 == ||delta_x_native||_2`)
    when `use_q2pi=True`!
    """
    if mode not in ("blind", "jlens"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'blind' or 'jlens'")
    dev = W_unit.device
    dc = delta_c.to(device=dev, dtype=torch.float32)
    w_u = W_unit.to(device=dev, dtype=torch.float32)
    g = grad_x.to(device=dev, dtype=torch.float32)

    b_sz, d_basis = int(dc.shape[0]), int(dc.shape[1])
    k_eff = min(int(k), d_basis)
    if k_eff < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    # 1. Native basis selection & write delta (always needed for native OR exact write-norm target!)
    if mode == "blind":
        nat_scores = dc.abs()
        u_proj = None
    else:
        u_proj = g @ w_u  # [B, D]
        nat_scores = dc * u_proj  # signed J-lens contribution g . (dc_j * w_j)

    _, nat_idx = torch.topk(nat_scores, k=k_eff, dim=-1, largest=True, sorted=False)
    nat_selected = dc.gather(-1, nat_idx)
    dc_nat = torch.zeros_like(dc)
    dc_nat.scatter_(-1, nat_idx, nat_selected)
    dx_native = dc_nat @ w_u.transpose(0, 1)  # [B, d_model]
    native_write_norm = torch.linalg.norm(dx_native, dim=-1)  # [B]

    nat_eff_nnz = (nat_selected.abs() > 1e-12).float().sum(dim=-1)
    tot_nnz = (dc.abs() > 1e-12).float().sum(dim=-1)
    frac_sat = float((float(k_eff) >= tot_nnz).float().mean().item())

    if not use_q2pi:
        return dx_native, native_write_norm, {
            "mean_native_write_norm": float(native_write_norm.mean().item()),
            "mean_matched_write_norm": float(native_write_norm.mean().item()),
            "max_norm_mismatch": 0.0,
            "mean_effective_nonzero_delta_c": float(nat_eff_nnz.mean().item()),
            "mean_total_nonzero_delta_c": float(tot_nnz.mean().item()),
            "frac_items_k_saturated": frac_sat,
        }

    # 2. Exact in-dictionary Q_{2Pi} rotated null with exact fp32 write-norm matching!
    tr = q2pi_transform or make_q2pi_transform(layer_idx=layer_idx, d_act=d_basis, seed=seed, device=dev)
    tr.to(dev)
    dc_rot = tr.forward(dc)  # [B, D]
    if mode == "blind":
        rot_scores = dc_rot.abs()
    else:
        assert u_proj is not None
        u_rot = tr.forward(u_proj)
        rot_scores = dc_rot * u_rot

    _, rot_idx = torch.topk(rot_scores, k=k_eff, dim=-1, largest=True, sorted=False)
    rot_selected = dc_rot.gather(-1, rot_idx)
    dc_rot_masked = torch.zeros_like(dc_rot)
    dc_rot_masked.scatter_(-1, rot_idx, rot_selected)
    dc_back = tr.inverse(dc_rot_masked)
    dx_rot_raw = dc_back @ w_u.transpose(0, 1)  # [B, d_model]

    dx_rot, match_stats = match_write_energy_to_target_norm(dx_rot_raw, native_write_norm)
    matched_norm = torch.linalg.norm(dx_rot, dim=-1)
    valid = (torch.linalg.norm(dx_rot_raw, dim=-1) > 1e-8) & (native_write_norm > 1e-8)
    max_mismatch = (
        float((matched_norm[valid] - native_write_norm[valid]).abs().max().item())
        if bool(valid.any().item())
        else 0.0
    )
    rot_eff_nnz = (rot_selected.abs() > 1e-12).float().sum(dim=-1)
    rot_tot_nnz = (dc_rot.abs() > 1e-12).float().sum(dim=-1)
    match_stats["max_norm_mismatch"] = max_mismatch
    match_stats["mean_effective_nonzero_delta_c"] = float(rot_eff_nnz.mean().item())
    match_stats["mean_total_nonzero_delta_c"] = float(rot_tot_nnz.mean().item())
    match_stats["frac_items_k_saturated"] = float((float(k_eff) >= rot_tot_nnz).float().mean().item())
    return dx_rot, native_write_norm, match_stats


def compute_single_backward_resid_grad(
    model: nn.Module | ModelAdapter,
    input_ids: torch.Tensor,
    *,
    layer_swap: int,
    z_swap_vec: torch.Tensor,
    layer_grad: int,
    target_pos: int,
    gold_token_id: int,
    candidate_token_ids: Sequence[int],
    ans_pos: int = -1,
) -> torch.Tensor:
    """Run ONE backward pass on the `layer_swap`-perturbed model to get exact fp32 `dM / dx_{layer_grad, out}`."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    inp_2d = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
    inp_2d = inp_2d.to(device=in_dev, dtype=torch.long)
    seq_len = int(inp_2d.shape[1])
    tgt_p = int(target_pos) if int(target_pos) >= 0 else seq_len + int(target_pos)
    ans_p = int(ans_pos) if int(ans_pos) >= 0 else seq_len + int(ans_pos)

    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    for p in adapter.model.parameters():
        saved_req_grad.append((p, p.requires_grad))
        p.requires_grad_(False)

    was_training = adapter.model.training
    adapter.model.eval()

    swap_hook = GuardedResidualKeySwapHook(
        adapter,
        layer_idx=int(layer_swap),
        z_hat_B=z_swap_vec.unsqueeze(0) if z_swap_vec.ndim == 1 else z_swap_vec,
        positions=[tgt_p],
        site="layer_output",
    )
    h_leaf_box: list[torch.Tensor] = []

    def _reroot_l16(mod: nn.Module, inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        leaf = hs.detach().requires_grad_(True)
        h_leaf_box.append(leaf)
        if isinstance(out, tuple):
            return (leaf, *out[1:])
        return leaf

    swap_hook.attach()
    h_handle = adapter.get_layer(int(layer_grad)).layer.register_forward_hook(_reroot_l16)
    try:
        with torch.enable_grad():
            out = _forward_with_optional_kwargs(adapter.model, inp_2d, use_cache=False)
            logits = _extract_logits_from_output(out)
            logits_ans = logits[0, ans_p].float()
            gold_id = int(gold_token_id)
            other_ids = sorted({int(c) for c in candidate_token_ids if int(c) != gold_id and 0 <= int(c) < int(logits_ans.shape[0])})
            if other_ids:
                idx_o = torch.tensor(other_ids, device=logits_ans.device, dtype=torch.long)
                margin = logits_ans[gold_id] - torch.logsumexp(logits_ans.index_select(0, idx_o), dim=0)
            else:
                margin = F.log_softmax(logits_ans, dim=-1)[gold_id]
            g_h = torch.autograd.grad(margin, h_leaf_box[0], retain_graph=False)[0]
        return g_h[0, tgt_p].detach().float().cpu()
    finally:
        h_handle.remove()
        swap_hook.remove()
        for p, req in saved_req_grad:
            p.requires_grad_(req)
        if was_training:
            adapter.model.train()


def build_part_c_facts_and_fit_pool(
    *,
    dryrun_synthetic: bool = False,
    n_test_pool: int = 200,
    n_fit: int = 320,
    seed: int = 42,
) -> dict[str, Any]:
    """Build strictly entity-disjoint `POOL_FIT` and candidate `TEST` factual records for Part C."""
    if dryrun_synthetic:
        all_recs = make_synthetic_popqa_fixture(n_per_relation=25)
    else:
        all_recs = load_popqa_16_cloze(split_name="test", drop_surface_leakage=True)

    # Filter to clean factual relations and sort by popularity (desc) for high-SNR factual prompts
    rel_set = set(RELAY_FIT_RELATIONS)
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in all_recs:
        if rec.relation in rel_set:
            by_rel[rec.relation].append(rec)

    rng = np.random.default_rng(sha256_seed("part_c_split", seed))
    fit_records: list[FactRecord] = []
    test_candidates: list[FactRecord] = []
    seen_subjects: set[str] = set()

    rels_sorted = sorted(by_rel.keys())
    per_rel_test = max(2, math.ceil(n_test_pool / max(len(rels_sorted), 1)))
    per_rel_fit = max(4, math.ceil(n_fit / max(len(rels_sorted), 1)))

    for rel in rels_sorted:
        pool = list(by_rel[rel])
        # Sort by s_pop descending when available so test facts are clean, well-known facts
        pool.sort(key=lambda r: (-(r.s_pop or 0), r.fact_id))
        unique_rel: list[FactRecord] = []
        for r in pool:
            sn = normalize_text_nfkc(r.subj).lower()
            if sn not in seen_subjects:
                seen_subjects.add(sn)
                unique_rel.append(r)

        # Interleave high-pop facts cleanly into test vs fit so both are well-conditioned & disjoint!
        perm_top = unique_rel[: min(len(unique_rel), per_rel_test + per_rel_fit)]
        order = rng.permutation(len(perm_top)).tolist()
        for idx_pos, oi in enumerate(order):
            if idx_pos < per_rel_test:
                test_candidates.append(perm_top[oi])
            elif idx_pos < per_rel_test + per_rel_fit:
                fit_records.append(perm_top[oi])

    fit_records = [replace(r, split="POOL_FIT") for r in fit_records[:n_fit]]
    test_candidates = [replace(r, split="TEST") for r in test_candidates[:n_test_pool]]

    # Strict zero subject overlap assertion
    fit_subjs = {normalize_text_nfkc(r.subj).lower() for r in fit_records}
    test_subjs = {normalize_text_nfkc(r.subj).lower() for r in test_candidates}
    if fit_subjs & test_subjs:
        raise AssertionError("Subject overlap between Part C fit_records and test_candidates!")

    return {
        "fit_records": fit_records,
        "test_candidates": test_candidates,
    }


def _build_part_c_prompts_for_records(
    records: Sequence[FactRecord],
    fit_by_rel: Mapping[str, Sequence[FactRecord]],
    all_fit: Sequence[FactRecord],
    tokenizer: Any,
    *,
    tag: str,
) -> tuple[list[str], list[int]]:
    prompts: list[str] = []
    positions: list[int] = []
    for idx, rec in enumerate(records):
        pool_map = dict(fit_by_rel)
        if len(pool_map.get(rec.relation, [])) < 4:
            pool_map[rec.relation] = list(all_fit)
        p_str, c_span = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            rec.subj,
            pool_map,
            forbidden_answers=rec.possible_answers,
            forbidden_subjects=[rec.subj],
            seed_tag=f"{tag}_{idx}",
        )
        pos = locate_subject_last_token(tokenizer, p_str, rec.subj, char_span=c_span, add_special_tokens=True)
        prompts.append(p_str)
        positions.append(int(pos))
    return prompts, positions


@torch.no_grad()
def run_part_c_donor_qwen_stage(
    donor_model: nn.Module,
    donor_tok: Any,
    *,
    c_data: Mapping[str, Any],
    donor_layer: int,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Extract Qwen `L13` subject states on Part C `POOL_FIT` and `test_candidates`."""
    adapter = _ensure_adapter(donor_model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(donor_tok, "pad_token_id", 0) or 0)
    fit_records: list[FactRecord] = list(c_data["fit_records"])
    test_cands: list[FactRecord] = list(c_data["test_candidates"])

    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    fit_prompts, fit_pos = _build_part_c_prompts_for_records(
        fit_records, fit_by_rel, fit_records, donor_tok, tag="part_c_donor_fit"
    )
    test_prompts, test_pos = _build_part_c_prompts_for_records(
        test_cands, fit_by_rel, fit_records, donor_tok, tag="part_c_donor_test"
    )

    def _capture(prompts: Sequence[str], positions: Sequence[int]) -> torch.Tensor:
        enc = [list(donor_tok(p, add_special_tokens=True)["input_ids"]) for p in prompts]
        chunks: list[torch.Tensor] = []
        for s0 in range(0, len(enc), batch_size):
            s1 = min(len(enc), s0 + batch_size)
            ch = enc[s0:s1]
            b_sz = len(ch)
            max_l = max(len(ids) for ids in ch)
            inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
            attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
            for bi, ids in enumerate(ch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
                attn[bi, : len(ids)] = 1
            cap = ResidualCaptureHook(
                adapter, layers=[int(donor_layer)], site="layer_output", positions=list(positions[s0:s1]), to_cpu=True
            )
            with cap:
                _forward_with_optional_kwargs(donor_model, inp, attention_mask=attn, use_cache=False)
            chunks.append(cap.captured[int(donor_layer)].float().cpu())
        return torch.cat(chunks, dim=0)

    return {
        "fit_h_donor": _capture(fit_prompts, fit_pos),
        "test_h_donor": _capture(test_prompts, test_pos),
        "donor_layer": int(donor_layer),
    }


def run_part_c_basis_test_stage(
    target_model: nn.Module,
    target_tok: Any,
    sae: LlamaScopeJumpReLUSAE,
    *,
    c_data: Mapping[str, Any],
    c_donor: Mapping[str, Any],
    layer_perturb: int,  # L15 on Llama-3.1-8B
    layer_basis: int,  # L16 on Llama-3.1-8B
    sae_site: str = "resid_post",
    n_eval_target: int = 100,
    k_grid: Sequence[int] = (16, 64, 256),
    seed: int = 42,
    batch_size: int = 24,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Run Part C `PLATO-BASIS-TEST` on Target Llama-3.1-8B (L15 perturb -> L16 basis restore)."""
    adapter = _ensure_adapter(target_model)
    in_dev = _get_input_device(adapter)
    linalg_dev = in_dev if in_dev.type == "cuda" else torch.device("cpu")
    pad_id = int(getattr(target_tok, "pad_token_id", 0) or 0)
    l_pert = int(layer_perturb)
    l_bas = int(layer_basis)
    spec_bas = adapter.get_layer(l_bas)
    if spec_bas.dense_mlp is None:
        raise ValueError(f"Part C requires dense MLP at layer {l_bas}, got {spec_bas.kind}")
    if spec_bas.has_post_ffn_norm:
        raise ValueError(f"Part C assumes pre-norm layer at {l_bas} without post-FFN norm")

    fit_records: list[FactRecord] = list(c_data["fit_records"])
    test_cands: list[FactRecord] = list(c_data["test_candidates"])
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    # 1. Fit Procrustes R_{Qwen L13 -> Llama L15} strictly on POOL_FIT!
    fit_prompts, fit_pos = _build_part_c_prompts_for_records(
        fit_records, fit_by_rel, fit_records, target_tok, tag="part_c_tgt_fit"
    )

    @torch.no_grad()
    def _capture_layers_and_mlp(
        prompts: Sequence[str],
        positions: Sequence[int],
        *,
        swap_vectors: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        enc = [list(target_tok(p, add_special_tokens=True)["input_ids"]) for p in prompts]
        out_lpert: list[torch.Tensor] = []
        out_lbas: list[torch.Tensor] = []
        out_a_lbas: list[torch.Tensor] = []
        w_bas = _extract_mlp_spec_weights_fp32(adapter, l_bas, device=in_dev)

        for s0 in range(0, len(enc), batch_size):
            s1 = min(len(enc), s0 + batch_size)
            ch = enc[s0:s1]
            b_sz = len(ch)
            max_l = max(len(ids) for ids in ch)
            inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
            attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
            for bi, ids in enumerate(ch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
                attn[bi, : len(ids)] = 1
            pos_chunk = list(positions[s0:s1])

            swap_h = (
                GuardedResidualKeySwapHook(
                    adapter,
                    layer_idx=l_pert,
                    z_hat_B=swap_vectors[s0:s1],
                    positions=pos_chunk,
                    site="layer_output",
                )
                if swap_vectors is not None
                else None
            )
            cap_out = ResidualCaptureHook(
                adapter, layers=[l_pert, l_bas], site="layer_output", positions=pos_chunk, to_cpu=False
            )
            cap_pre = ResidualCaptureHook(
                adapter, layers=[l_bas], site="pre_mlp", positions=pos_chunk, to_cpu=False
            )
            with MultiHookContext([swap_h, cap_out, cap_pre]):
                _forward_with_optional_kwargs(target_model, inp, attention_mask=attn, use_cache=False)

            out_lpert.append(cap_out.captured[l_pert].float().cpu())
            out_lbas.append(cap_out.captured[l_bas].float().cpu())
            a_lbas = eval_mlp_on_pre_mlp_residuals_fp32(w_bas, cap_pre.captured[l_bas])
            out_a_lbas.append(a_lbas.float().cpu())

        return {
            "h_lpert": torch.cat(out_lpert, dim=0),
            "h_lbas": torch.cat(out_lbas, dim=0),
            "a_lbas": torch.cat(out_a_lbas, dim=0),
        }

    fit_cap = _capture_layers_and_mlp(fit_prompts, fit_pos)
    fit_rels = [r.relation for r in fit_records]
    proc_c = fit_procrustes(
        c_donor["fit_h_donor"], fit_cap["h_lpert"], device=linalg_dev, truncate_to_sample_rank=True
    ).to("cpu")
    shuf_c = fit_within_relation_shuffled_procrustes(
        c_donor["fit_h_donor"], fit_cap["h_lpert"], fit_rels, seed=seed, device=linalg_dev
    )

    # 2. Evaluate clean Llama on test_candidates; filter out any empty-alias-tokenization items cleanly
    # (NEVER silently fall back to gold_tid = 0!) and select up to n_eval_target preferring clean-known facts!
    cand_prompts, cand_pos = _build_part_c_prompts_for_records(
        test_cands, fit_by_rel, fit_records, target_tok, tag="part_c_tgt_test"
    )
    cand_gold = [r.obj for r in test_cands]
    cand_aliases = [list(r.possible_answers) for r in test_cands]
    skipped_fact_ids: list[str] = []
    valid_cand_idx: list[int] = []
    for i_c, rec_c in enumerate(test_cands):
        c_tids = _first_token_ids_for_aliases_safe(target_tok, rec_c.possible_answers, prompt=cand_prompts[i_c])
        if c_tids:
            valid_cand_idx.append(i_c)
        else:
            skipped_fact_ids.append(str(rec_c.fact_id))

    if not valid_cand_idx:
        raise RuntimeError("Part C: all test_candidates had empty gold alias tokenization; cannot proceed")

    valid_cand_prompts = [cand_prompts[i] for i in valid_cand_idx]
    valid_cand_pos = [cand_pos[i] for i in valid_cand_idx]
    valid_cand_gold = [cand_gold[i] for i in valid_cand_idx]
    valid_cand_aliases = [cand_aliases[i] for i in valid_cand_idx]

    clean_cand_eval = evaluate_recipient_arm_eos_safe(
        target_model,
        target_tok,
        valid_cand_prompts,
        valid_cand_pos,
        valid_cand_gold,
        valid_cand_aliases,
        hook_factory=None,
        max_new_tokens=EVAL_MAX_NEW_TOKENS,
        batch_size=batch_size,
        compute_full_logp=False,
    )
    known_rel = [ri for ri, r in enumerate(clean_cand_eval) if r["acc_hop2"]]
    unknown_rel = [ri for ri, r in enumerate(clean_cand_eval) if not r["acc_hop2"]]
    n_take = min(int(n_eval_target), len(valid_cand_idx))
    sel_rel = (known_rel + unknown_rel)[:n_take]
    sel_idx = [valid_cand_idx[ri] for ri in sel_rel]

    eval_recs = [test_cands[i] for i in sel_idx]
    clean_prompts = [cand_prompts[i] for i in sel_idx]
    clean_pos = [cand_pos[i] for i in sel_idx]
    eval_gold = [cand_gold[i] for i in sel_idx]
    eval_aliases = [cand_aliases[i] for i in sel_idx]
    eval_h_donor = c_donor["test_h_donor"][sel_idx]
    clean_eval_sel = [clean_cand_eval[ri] for ri in sel_rel]

    # Build benign same-relation host prompts for each eval record (distinct subject & non-conflicting answer!)
    rng_host = np.random.default_rng(sha256_seed("part_c_hosts", seed))
    host_prompts: list[str] = []
    host_pos: list[int] = []
    for idx_e, rec in enumerate(eval_recs):
        rel_pool = fit_by_rel.get(rec.relation, []) or fit_records
        valid_hosts = [
            h
            for h in rel_pool
            if normalize_text_nfkc(h.subj).lower() != normalize_text_nfkc(rec.subj).lower()
            and normalize_text_nfkc(h.obj).lower() != normalize_text_nfkc(rec.obj).lower()
        ]
        if not valid_hosts:
            valid_hosts = list(fit_records)
        chosen_h = valid_hosts[int(rng_host.integers(0, len(valid_hosts)))]
        pool_map = dict(fit_by_rel)
        if len(pool_map.get(rec.relation, [])) < 4:
            pool_map[rec.relation] = list(fit_records)
        hp_str, hc_span = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            chosen_h.subj,
            pool_map,
            forbidden_answers=list(rec.possible_answers) + list(chosen_h.possible_answers),
            forbidden_subjects=[rec.subj, chosen_h.subj],
            seed_tag=f"part_c_host_{idx_e}",
        )
        h_p = locate_subject_last_token(target_tok, hp_str, chosen_h.subj, char_span=hc_span, add_special_tokens=True)
        host_prompts.append(hp_str)
        host_pos.append(int(h_p))

    # Re-verify gold alias tokenization specifically against `host_prompts[i]` and cleanly skip any empty item!
    keep_idx: list[int] = []
    verified_gold_tids: list[int] = []
    for i_e, rec in enumerate(eval_recs):
        g_tids = _first_token_ids_for_aliases_safe(target_tok, rec.possible_answers, prompt=host_prompts[i_e])
        if not g_tids:
            skipped_fact_ids.append(str(rec.fact_id))
            continue
        keep_idx.append(i_e)
        verified_gold_tids.append(int(g_tids[0]))

    if not keep_idx:
        raise RuntimeError("Part C: all evaluation items had empty gold alias tokenization; cannot compute J-Lens gradients")

    if len(keep_idx) < len(eval_recs):
        eval_recs = [eval_recs[i] for i in keep_idx]
        clean_prompts = [clean_prompts[i] for i in keep_idx]
        clean_pos = [clean_pos[i] for i in keep_idx]
        host_prompts = [host_prompts[i] for i in keep_idx]
        host_pos = [host_pos[i] for i in keep_idx]
        eval_gold = [eval_gold[i] for i in keep_idx]
        eval_aliases = [eval_aliases[i] for i in keep_idx]
        eval_h_donor = eval_h_donor[keep_idx]
        clean_eval_sel = [clean_eval_sel[i] for i in keep_idx]

    n_eval_actual = len(eval_recs)
    proc_c_diag = evaluate_procrustes_calibration_diagnostics(
        c_donor["fit_h_donor"],
        fit_cap["h_lpert"],
        proc_c,
        z_a_eval=eval_h_donor,
        seed=("part_c_proc", l_pert, seed),
        device=linalg_dev,
    )

    # 3. Map Qwen L13 donor states to Llama L15 via Procrustes R (and shuffled_r baseline)
    z_pert_l15 = map_key(eval_h_donor, proc_c, mode="pk")  # [N, d_llama]
    z_shuf_l15 = map_key(eval_h_donor, shuf_c, mode="pk")

    # Capture Clean Llama L16 states & Perturbed Llama L16 states!
    clean_cap = _capture_layers_and_mlp(clean_prompts, clean_pos, swap_vectors=None)
    pert_cap = _capture_layers_and_mlp(host_prompts, host_pos, swap_vectors=z_pert_l15)

    # 4. Evaluate baselines: clean_llama, perturbed_no_restore, shuffled_r, full_mlp_delta, full_resid_delta
    def _eval_with_l15_and_l16_delta(
        l15_vecs: torch.Tensor,
        l16_delta: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        def _hf(chunk_idx: list[int], pos_chunk: list[int]) -> MultiHookContext:
            h15 = GuardedResidualKeySwapHook(
                adapter,
                layer_idx=l_pert,
                z_hat_B=l15_vecs[chunk_idx],
                positions=pos_chunk,
                site="layer_output",
            )
            h16 = (
                AdditiveResidualDeltaHook(
                    adapter,
                    layer_idx=l_bas,
                    delta_x=l16_delta[chunk_idx],
                    positions=pos_chunk,
                )
                if l16_delta is not None
                else None
            )
            return MultiHookContext([h15, h16])

        return evaluate_recipient_arm_eos_safe(
            target_model,
            target_tok,
            host_prompts,
            host_pos,
            eval_gold,
            eval_aliases,
            hook_factory=_hf,
            max_new_tokens=int(max_new_tokens),
            batch_size=batch_size,
            compute_full_logp=False,
        )

    shuf_eval = _eval_with_l15_and_l16_delta(z_shuf_l15, None)
    pert_eval = _eval_with_l15_and_l16_delta(z_pert_l15, None)
    shuf_lps = np.array([r["lp0"] for r in shuf_eval], dtype=np.float64)
    pert_lps = np.array([r["lp0"] for r in pert_eval], dtype=np.float64)

    def _summarize_eval(res_list: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        accs = np.array([float(r["acc_hop2"]) for r in res_list], dtype=np.float64)
        lps = np.array([float(r["lp0"]) for r in res_list], dtype=np.float64)
        return {
            "acc": float(accs.mean()),
            "lp0": float(lps.mean()),
            "net_delta_lp0": float((lps - shuf_lps).mean()),
            "delta_lp0_vs_perturbed": float((lps - pert_lps).mean()),
        }

    # 5. Compute exact 1-Backward J-Lens residual gradients `g = dM / dx_{L16, out}(p_host)` on perturbed Llama!
    rel_cand_token_ids: dict[str, list[int]] = defaultdict(list)
    for rec in list(fit_records) + list(eval_recs):
        tids = _first_token_ids_for_aliases_safe(target_tok, rec.possible_answers)
        rel_cand_token_ids[rec.relation].extend(tids)
    rel_cand_token_ids = {k: sorted(set(v)) for k, v in rel_cand_token_ids.items()}

    grad_list: list[torch.Tensor] = []
    for i, rec in enumerate(eval_recs):
        ids = torch.tensor(target_tok(host_prompts[i], add_special_tokens=True)["input_ids"], dtype=torch.long)
        gold_tid = verified_gold_tids[i]
        g_i = compute_single_backward_resid_grad(
            adapter,
            ids,
            layer_swap=l_pert,
            z_swap_vec=z_pert_l15[i],
            layer_grad=l_bas,
            target_pos=host_pos[i],
            gold_token_id=gold_tid,
            candidate_token_ids=rel_cand_token_ids.get(rec.relation, []),
            ans_pos=-1,
        )
        grad_list.append(g_i)
    grad_x = torch.stack(grad_list, dim=0)  # [N, d_model] CPU fp32

    # 6. Prepare all 3 (+1 matched-delta SVD) candidate bases at L16 in fp32 on device!
    w_down = spec_bas.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)  # [d_model, D_mlp]
    d_model, d_mlp = int(w_down.shape[0]), int(w_down.shape[1])
    w_down_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)  # [D_mlp]
    w_swiglu_unit = w_down / w_down_norms.unsqueeze(0)  # [d_model, D_mlp]

    delta_a = (clean_cap["a_lbas"] - pert_cap["a_lbas"]).to(device=in_dev, dtype=torch.float32)  # [N, D_mlp]
    delta_c_swiglu = delta_a * w_down_norms.unsqueeze(0)  # [N, D_mlp] (write-norm scaled!)
    delta_x_mlp_full = delta_c_swiglu @ w_swiglu_unit.transpose(0, 1)  # [N, d_model]

    # Basis 2: REAL Llama-Scope 32k JumpReLU SAE on L16 resid_post OR apples-to-apples l16_mlp_out!
    sae = sae.to(device=in_dev)
    x_clean_l16 = clean_cap["h_lbas"].to(device=in_dev, dtype=torch.float32)
    x_pert_l16 = pert_cap["h_lbas"].to(device=in_dev, dtype=torch.float32)
    delta_x_resid_full = x_clean_l16 - x_pert_l16

    if sae_site == "mlp_out":
        m_clean_l16 = clean_cap["a_lbas"].to(device=in_dev, dtype=torch.float32) @ w_down.transpose(0, 1)
        m_pert_l16 = pert_cap["a_lbas"].to(device=in_dev, dtype=torch.float32) @ w_down.transpose(0, 1)
        x_clean_hat, c_sae_clean, sae_metrics_clean = sae.forward_with_metrics(m_clean_l16)
        x_pert_hat, c_sae_pert, sae_metrics_pert = sae.forward_with_metrics(m_pert_l16)
        delta_sae_ref = delta_x_mlp_full
        sae_target_label = f"l{l_bas}_mlp_out"
    elif sae_site == "resid_post":
        x_clean_hat, c_sae_clean, sae_metrics_clean = sae.forward_with_metrics(x_clean_l16)
        x_pert_hat, c_sae_pert, sae_metrics_pert = sae.forward_with_metrics(x_pert_l16)
        delta_sae_ref = delta_x_resid_full
        sae_target_label = f"l{l_bas}_resid_post"
    else:
        raise ValueError(f"Unsupported sae_site={sae_site!r}; expected 'resid_post' or 'mlp_out'")

    delta_x_sae_recon = x_clean_hat - x_pert_hat
    delta_sae_cos = float(F.cosine_similarity(delta_sae_ref, delta_x_sae_recon, dim=-1).mean().item())
    delta_sae_rel_err = float(
        (
            torch.linalg.norm(delta_sae_ref - delta_x_sae_recon, dim=-1)
            / torch.linalg.norm(delta_sae_ref, dim=-1).clamp_min(1e-12)
        )
        .mean()
        .item()
    )
    delta_c_sae = c_sae_clean - c_sae_pert  # [N, d_sae]
    w_sae_unit = sae.W_dec_unit.transpose(0, 1).contiguous()  # [d_model, d_sae]

    # Basis 3: W_down SVD basis (D = d_model = 4,096)
    # Run thin SVD in fp64 on CPU/CUDA (MPS lacks fp64)
    svd_dev = torch.device("cpu") if in_dev.type == "mps" else in_dev
    u_svd64, _, _ = torch.linalg.svd(w_down.to(device=svd_dev, dtype=torch.float64), full_matrices=False)
    w_svd_unit = u_svd64.to(device=in_dev, dtype=torch.float32).contiguous()  # [d_model, d_model]
    d_svd = int(w_svd_unit.shape[1])
    delta_c_svd_mlp = delta_x_mlp_full @ w_svd_unit  # [N, d_svd]
    delta_c_svd_resid = delta_x_resid_full @ w_svd_unit  # [N, d_svd] (exact resid_post-matched reference!)

    # Full-delta ceilings
    full_mlp_eval = _eval_with_l15_and_l16_delta(z_pert_l15, delta_x_mlp_full.cpu())
    full_resid_eval = _eval_with_l15_and_l16_delta(z_pert_l15, delta_x_resid_full.cpu())
    full_sae_recon_eval = _eval_with_l15_and_l16_delta(z_pert_l15, delta_x_sae_recon.cpu())

    # 7. Sweep Matched-k AND Matched-f across all bases, modes (blind vs jlens), and native vs Q_{2Pi}!
    basis_specs: dict[str, dict[str, Any]] = {
        "swiglu_mlp": {
            "D": d_mlp,
            "target_delta": f"l{l_bas}_mlp_out",
            "delta_c": delta_c_swiglu,
            "W_unit": w_swiglu_unit,
            "q2pi": make_q2pi_transform(layer_idx=l_bas, d_act=d_mlp, seed=seed, tag="part_c_swiglu", device=in_dev),
        },
        "llama_scope_sae": {
            "D": int(sae.d_sae),
            "target_delta": sae_target_label,
            "delta_c": delta_c_sae,
            "W_unit": w_sae_unit,
            "q2pi": make_q2pi_transform(layer_idx=l_bas, d_act=int(sae.d_sae), seed=seed, tag="part_c_sae", device=in_dev),
        },
        "w_down_svd": {
            "D": d_svd,
            "target_delta": f"l{l_bas}_mlp_out",
            "delta_c": delta_c_svd_mlp,
            "W_unit": w_svd_unit,
            "q2pi": make_q2pi_transform(layer_idx=l_bas, d_act=d_svd, seed=seed, tag="part_c_svd", device=in_dev),
        },
    }
    if sae_site == "resid_post":
        basis_specs["w_down_svd_resid"] = {
            "D": d_svd,
            "target_delta": f"l{l_bas}_resid_post",
            "delta_c": delta_c_svd_resid,
            "W_unit": w_svd_unit,
            "q2pi": make_q2pi_transform(layer_idx=l_bas, d_act=d_svd, seed=seed, tag="part_c_svd_resid", device=in_dev),
        }

    # Reference fractions derived from SwiGLU k_grid / D_mlp
    k_eff_grid = [min(int(k), d_svd, d_mlp, int(sae.d_sae)) for k in k_grid]
    k_eff_grid = list(dict.fromkeys(k_eff_grid))
    f_ref_grid = [float(k) / float(d_mlp) for k in k_eff_grid]

    results_by_basis: dict[str, Any] = {}
    detail_rows: list[dict[str, Any]] = []

    for bname, bspec in basis_specs.items():
        d_b = int(bspec["D"])
        # Build union of unique budgets: matched_k AND matched_f
        k_matched_f = [max(1, min(d_b, int(round(f * d_b)))) for f in f_ref_grid]
        unique_ks = sorted(set(k_eff_grid) | set(k_matched_f))

        eval_cache: dict[tuple[str, int, bool], dict[str, Any]] = {}
        for mode in ("blind", "jlens"):
            for k_val in unique_ks:
                for use_q2pi in (False, True):
                    dx, w_norm, norm_stats = compute_basis_sparse_delta(
                        bspec["delta_c"],
                        bspec["W_unit"],
                        grad_x,
                        k=k_val,
                        mode=mode,
                        use_q2pi=use_q2pi,
                        q2pi_transform=bspec["q2pi"],
                        seed=seed,
                        layer_idx=l_bas,
                    )
                    ev = _eval_with_l15_and_l16_delta(z_pert_l15, dx.cpu())
                    summ = _summarize_eval(ev)
                    summ["mean_write_norm"] = float(w_norm.mean().item())
                    summ["max_q2pi_norm_mismatch"] = float(norm_stats.get("max_norm_mismatch", 0.0))
                    summ["mean_effective_nonzero_delta_c"] = float(
                        norm_stats.get("mean_effective_nonzero_delta_c", float(k_val))
                    )
                    summ["mean_total_nonzero_delta_c"] = float(
                        norm_stats.get("mean_total_nonzero_delta_c", float(d_b))
                    )
                    summ["frac_items_k_saturated"] = float(norm_stats.get("frac_items_k_saturated", 0.0))
                    eval_cache[(mode, k_val, use_q2pi)] = summ

        def _pack_budget_entry(mode: str, k_val: int) -> dict[str, Any]:
            nat = eval_cache[(mode, k_val, False)]
            rot = eval_cache[(mode, k_val, True)]
            return {
                "k": int(k_val),
                "frac_of_basis": float(k_val / float(d_b)),
                "native": nat,
                "q2pi_null": rot,
                "basis_advantage_acc": float(nat["acc"] - rot["acc"]),
                "basis_advantage_net_delta_lp0": float(nat["net_delta_lp0"] - rot["net_delta_lp0"]),
            }

        matched_k_out = {
            mode: {f"k{k_val}": _pack_budget_entry(mode, k_val) for k_val in k_eff_grid}
            for mode in ("blind", "jlens")
        }
        matched_f_out = {
            mode: {
                f"f_ref_k{k_ref}": _pack_budget_entry(mode, k_f)
                for k_ref, k_f in zip(k_eff_grid, k_matched_f)
            }
            for mode in ("blind", "jlens")
        }

        results_by_basis[bname] = {
            "D": d_b,
            "target_delta": bspec["target_delta"],
            "matched_k": matched_k_out,
            "matched_f": matched_f_out,
        }

        for mode in ("blind", "jlens"):
            for k_val in k_eff_grid:
                ent = matched_k_out[mode][f"k{k_val}"]
                detail_rows.append(
                    {
                        "part": "C_plato_basis_test",
                        "basis": bname,
                        "mode": mode,
                        "budget_type": "matched_k",
                        "k": k_val,
                        "frac": round(ent["frac_of_basis"], 6),
                        "native_acc": round(ent["native"]["acc"], 5),
                        "q2pi_acc": round(ent["q2pi_null"]["acc"], 5),
                        "basis_adv_acc": round(ent["basis_advantage_acc"], 5),
                        "native_net_dlp0": round(ent["native"]["net_delta_lp0"], 5),
                        "q2pi_net_dlp0": round(ent["q2pi_null"]["net_delta_lp0"], 5),
                        "basis_adv_net_dlp0": round(ent["basis_advantage_net_delta_lp0"], 5),
                        "native_mean_effective_nonzero_delta_c": round(
                            ent["native"]["mean_effective_nonzero_delta_c"], 3
                        ),
                        "q2pi_mean_effective_nonzero_delta_c": round(
                            ent["q2pi_null"]["mean_effective_nonzero_delta_c"], 3
                        ),
                        "max_q2pi_norm_mismatch": ent["q2pi_null"]["max_q2pi_norm_mismatch"],
                    }
                )

    sae_mean_total_nnz_dc = float((delta_c_sae.abs() > 1e-12).float().sum(dim=-1).mean().item())
    sae_eff_nnz_by_k = {
        mode: {
            f"k{k_val}": float(
                results_by_basis["llama_scope_sae"]["matched_k"][mode][f"k{k_val}"]["native"][
                    "mean_effective_nonzero_delta_c"
                ]
            )
            for k_val in k_eff_grid
        }
        for mode in ("blind", "jlens")
    }

    summary = {
        "n_eval": n_eval_actual,
        "n_clean_known_selected": int(sum(1 for r in clean_eval_sel if r["acc_hop2"])),
        "n_skipped_empty_alias_tokenization": len(skipped_fact_ids),
        "skipped_fact_ids": skipped_fact_ids,
        "donor_layer": int(c_donor["donor_layer"]),
        "target_perturb_layer": l_pert,
        "target_basis_layer": l_bas,
        "procrustes_train_cos": float(proc_c.metadata["train_cos_mean"]),
        "procrustes_heldout_cos": proc_c_diag["heldout_80_20_cos_mean"],
        "procrustes_out_of_span_energy_A": proc_c_diag["eval_out_of_span_energy_A"],
        "procrustes_calibration": proc_c_diag,
        "sae_diagnostics": {
            "d_sae": int(sae.d_sae),
            "jump_relu_threshold": float(sae.jump_relu_threshold),
            "s_in": float(sae.s_in),
            "clean": sae_metrics_clean,
            "perturbed": sae_metrics_pert,
            "delta_resid_recon_cos": delta_sae_cos,
            "delta_resid_rel_recon_err": delta_sae_rel_err,
            "mean_total_nonzero_delta_c": sae_mean_total_nnz_dc,
            "effective_nonzero_delta_c_by_k": sae_eff_nnz_by_k,
            "sparsity_binding_note": (
                "For Llama-Scope JumpReLU SAE (~L0 50-100), k=16 and k=64 genuinely bind sparsity "
                "whereas k=256 saturates SAE L0 support (mean_effective_nonzero_delta_c < k); "
                "compare mean_effective_nonzero_delta_c per k."
            ),
            "metadata": sae.metadata,
        },
        "baselines": {
            "clean_target_ceiling": _summarize_eval(clean_eval_sel),
            "perturbed_no_restore": _summarize_eval(pert_eval),
            "shuffled_r": _summarize_eval(shuf_eval),
            "full_l16_mlp_delta_ceiling": _summarize_eval(full_mlp_eval),
            "full_l16_resid_post_delta_ceiling": _summarize_eval(full_resid_eval),
            "full_l16_sae_recon_delta_ceiling": _summarize_eval(full_sae_recon_eval),
        },
        "k_grid": k_eff_grid,
        "f_ref_grid": f_ref_grid,
        "bases": results_by_basis,
    }
    return {"summary": summary, "details": detail_rows}


# ===========================================================================
# 6. Synthetic Fixtures & 3-Stage Sequential Orchestrator + CLI
# ===========================================================================


def build_synthetic_probe3_models(
    *,
    device: torch.device,
    dtype: torch.dtype,
    target_moe: bool = False,
    seed: int = 42,
) -> tuple[nn.Module, Any, nn.Module, Any, LlamaScopeJumpReLUSAE]:
    """Build tiny CPU-fast synthetic Llama-like A (d=48, L=12), Qwen-like B (d=40, L=12), and JumpReLU SAE."""
    from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer

    class _Probe3SyntheticTokenizer(SyntheticSpaceTokenizer):
        def __init__(self, *, add_bos: bool, vocab_size: int = 2048) -> None:
            super().__init__(add_bos=add_bos, supports_offsets=True, vocab_size=vocab_size)
            self.bos_token = "<bos>" if add_bos else None
            if not add_bos:
                self.bos_token_id = None  # type: ignore[assignment]

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])

    tok_a = _Probe3SyntheticTokenizer(add_bos=True, vocab_size=512)
    tok_b = _Probe3SyntheticTokenizer(add_bos=False, vocab_size=512)

    model_a = SyntheticCausalLM(
        vocab_size=512,
        hidden_size=48,
        intermediate_size=96,
        num_layers=6,
        num_heads=4,
        is_moe=False,
        seed_tag=f"probe3_model_a_s{seed}",
    ).to(device=device, dtype=dtype)

    model_b = SyntheticCausalLM(
        vocab_size=512,
        hidden_size=40,
        intermediate_size=80,
        num_layers=6,
        num_heads=4,
        is_moe=bool(target_moe),
        num_experts=6,
        top_k=2,
        expert_intermediate_size=16,
        seed_tag=f"probe3_model_b_moe{int(target_moe)}_s{seed}",
    ).to(device=device, dtype=dtype)

    sae_a = build_synthetic_jumprelu_sae(
        d_model=48, d_sae=192, seed=seed, device=device, jump_relu_threshold=0.20, dataset_avg_norm=4.0
    )
    model_a.eval()
    model_b.eval()
    return model_a, tok_a, model_b, tok_b, sae_a


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Wave-2 Probe 3: ROSETTA-ATLAS + J-Space Split Test + PLATO-BASIS-TEST"
    )
    p.add_argument("--model-a", default="NousResearch/Meta-Llama-3.1-8B", help="Anchor/Donor Model A (Llama-3.1-8B)")
    p.add_argument("--model-b", default="Qwen/Qwen2.5-7B", help="Target/Recipient Model B (Qwen2.5-7B)")
    p.add_argument(
        "--target-moe",
        default=None,
        help="Optional MoE target model ID for Part A (e.g., Qwen/Qwen3-30B-A3B); overrides --model-b in Part A if set!",
    )
    p.add_argument("--sae-repo", default="fnlp/Llama3_1-8B-Base-LXR-8x", help="HuggingFace repo for Llama-Scope SAE")
    p.add_argument("--sae-folder", default="Llama3_1-8B-Base-L16R-8x", help="Subfolder inside --sae-repo")
    p.add_argument("--sae-site", default="resid_post", choices=["resid_post", "mlp_out"], help="Hook site for Part C SAE")
    p.add_argument("--parts", default="A,B,C", help="Comma-separated parts to run: A,B,C")
    p.add_argument("--part-a-layers-a", default="16,20", help="Model A layers for Part A")
    p.add_argument("--part-a-layers-b", default="14,18", help="Model B layers for Part A (auto-scaled for --target-moe if omitted)")
    p.add_argument("--part-b-layers-a", default="20,24", help="Donor Model A layers for Part B J-Space Split")
    p.add_argument("--part-b-layer-b", type=int, default=11, help="Recipient Model B mid layer for Part B")
    p.add_argument("--part-b-probe-offset", type=int, default=4, help="Downstream probe offset L_mid + offset for Part B2")
    p.add_argument("--part-c-donor-layer", type=int, default=13, help="Donor Model B (Qwen) layer for Part C")
    p.add_argument("--part-c-perturb-layer", type=int, default=15, help="Target Model A (Llama) perturb layer for Part C")
    p.add_argument("--part-c-basis-layer", type=int, default=16, help="Target Model A (Llama) basis layer for Part C")
    p.add_argument("--n-neutral-fit", type=int, default=3600, help="Neutral English tokens for Procrustes bridge (uses all 108 built-in passages + optional WikiText-2)")
    p.add_argument("--n-b1-items", type=int, default=80, help="Number of curated 2-hop items for Part B1")
    p.add_argument("--n-c-items", type=int, default=100, help="Number of clean factual prompts for Part C")
    p.add_argument("--batch-size", type=int, default=16, help="Forward batch size")
    p.add_argument("--device", default="auto", help="Compute device ('auto', 'cuda', 'cpu')")
    p.add_argument("--dtype", default="bfloat16", help="Model dtype ('bfloat16' or 'float32')")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    p.add_argument("--output-dir", default="results/wave2_probe_rosetta_basis", help="Output directory")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run tiny synthetic end-to-end verification (<5s)")
    p.add_argument("--dryrun-target-moe", action="store_true", help="With --dryrun-synthetic, make Model B an MoE")
    return p.parse_args(argv)


def run_probe_rosetta_basis(args: argparse.Namespace) -> dict[str, Any]:
    """Run requested Parts A, B, C sequentially (peak VRAM <28 GB on A100) and write outputs."""
    t0 = time.perf_counter()
    parts = {s.strip().upper() for s in str(args.parts).split(",") if s.strip()}
    valid_parts = {"A", "B", "C"}
    if not parts or not parts.issubset(valid_parts):
        raise ValueError(f"Invalid --parts {args.parts!r}; expected subset of A,B,C")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu") if args.dryrun_synthetic else resolve_compute_device(args.device)
    dtype = torch.float32 if args.dryrun_synthetic else resolve_model_dtype(args.dtype, device)

    # -----------------------------------------------------------------------
    # Build & verify strictly disjoint corpora
    # -----------------------------------------------------------------------
    concept_corpus = build_24_concept_corpus(seed=args.seed)
    nonverbal_items = build_nonverbalized_state_corpus()
    forbidden_for_neutral = (
        list(concept_corpus["A_discover_texts"])
        + list(concept_corpus["B_eval_texts"])
        + [nv.text for nv in nonverbal_items]
    )
    neutral_passages, neutral_corpus_source = load_neutral_calibration_corpus(
        target_tokens=int(args.n_neutral_fit),
        dryrun_synthetic=bool(args.dryrun_synthetic),
        seed=int(args.seed),
        forbidden_texts=forbidden_for_neutral,
    )
    assert_zero_corpus_overlap(concept_corpus, neutral_passages, nonverbal_items)

    if args.dryrun_synthetic:
        # Compact slice for <5s end-to-end verification while exercising Parts A, B1, B2, C fully!
        n_neutral_fit = min(96, int(args.n_neutral_fit))
        n_b1_items = min(4, int(args.n_b1_items))
        n_c_items = min(4, int(args.n_c_items))
        part_a_layers_a = [3, 4]
        part_a_layers_b = [3, 4]
        part_b_layers_a = [3, 4]
        part_b_layer_b = 2
        part_b_probe_offset = 2
        part_b_k_list = (8, 16, 32)
        part_c_donor_layer = 2
        part_c_perturb_layer = 3
        part_c_basis_layer = 4
        part_c_k_grid = (4, 16, 32)
        eval_max_new = 2
        # Keep 5 pairs per attribute = 30 items total (exact 5-fold pair-grouped CV across all 3 attributes!)
        nonverbal_eval = [nv for nv in nonverbal_items if nv.pair_id < 5]
        # Compact concept subset (4 concepts x 10 pos per split) after validating the full 24-concept corpus above
        synth_concepts = list(CONCEPT_NAMES[:4])
        a_texts_s: list[str] = []
        b_texts_s: list[str] = []
        a_idx_s: dict[str, dict[str, list[int]]] = {}
        b_idx_s: dict[str, dict[str, list[int]]] = {}
        for cn in synth_concepts:
            raw_c = _RAW_CONCEPT_SNIPPETS[cn]
            a_st = len(a_texts_s)
            a_texts_s.extend(raw_c[:10])
            b_st = len(b_texts_s)
            b_texts_s.extend(raw_c[20:30])
            a_idx_s[cn] = {"pos": list(range(a_st, a_st + 10)), "neg": []}
            b_idx_s[cn] = {"pos": list(range(b_st, b_st + 10)), "neg": []}
        for cn in synth_concepts:
            other_a = [i for oc in synth_concepts if oc != cn for i in a_idx_s[oc]["pos"][:4]]
            other_b = [i for oc in synth_concepts if oc != cn for i in b_idx_s[oc]["pos"][:4]]
            a_idx_s[cn]["neg"] = other_a
            b_idx_s[cn]["neg"] = other_b
        concept_corpus_run = {
            "concepts": synth_concepts,
            "A_discover_texts": a_texts_s,
            "B_eval_texts": b_texts_s,
            "A_discover_indices": a_idx_s,
            "B_eval_indices": b_idx_s,
        }
        model_a_syn, tok_a, model_b_syn, tok_b, sae_syn = build_synthetic_probe3_models(
            device=device, dtype=dtype, target_moe=bool(args.dryrun_target_moe), seed=args.seed
        )
        b1_data = build_part_b1_items_and_fit_pool(dryrun_synthetic=True, n_test=n_b1_items, n_fit=56, seed=args.seed)
        c_data = build_part_c_facts_and_fit_pool(dryrun_synthetic=True, n_test_pool=8, n_fit=56, seed=args.seed)
        model_b_part_a_id = "synthetic_moe_b" if args.dryrun_target_moe else "synthetic_dense_b"
    else:
        n_neutral_fit = int(args.n_neutral_fit)
        n_b1_items = int(args.n_b1_items)
        n_c_items = int(args.n_c_items)
        part_a_layers_a = _parse_int_list(args.part_a_layers_a)
        part_a_layers_b = _parse_int_list(args.part_a_layers_b)
        part_b_layers_a = _parse_int_list(args.part_b_layers_a)
        part_b_layer_b = int(args.part_b_layer_b)
        part_b_probe_offset = int(args.part_b_probe_offset)
        part_b_k_list = (8, 16, 32)
        part_c_donor_layer = int(args.part_c_donor_layer)
        part_c_perturb_layer = int(args.part_c_perturb_layer)
        part_c_basis_layer = int(args.part_c_basis_layer)
        part_c_k_grid = (16, 64, 256)
        eval_max_new = EVAL_MAX_NEW_TOKENS
        nonverbal_eval = nonverbal_items
        concept_corpus_run = concept_corpus
        model_b_part_a_id = args.target_moe if args.target_moe else args.model_b
        tok_a = load_hf_tokenizer_clean(args.model_a)
        tok_b = load_hf_tokenizer_clean(args.model_b)
        b1_data = build_part_b1_items_and_fit_pool(dryrun_synthetic=False, n_test=n_b1_items, n_fit=320, seed=args.seed)
        c_data = build_part_c_facts_and_fit_pool(dryrun_synthetic=False, n_test_pool=200, n_fit=320, seed=args.seed)

    # Align neutral tokens between Model A and Model B (and target_moe if separate!)
    neutral_align_ab = align_word_end_tokens_across_tokenizers(
        neutral_passages, tok_a, tok_b, max_pairs=n_neutral_fit
    )
    use_separate_moe_a = (not args.dryrun_synthetic) and bool(args.target_moe) and (args.target_moe != args.model_b)
    tok_moe = load_hf_tokenizer_clean(args.target_moe) if use_separate_moe_a else tok_b
    neutral_align_a_moe = (
        align_word_end_tokens_across_tokenizers(neutral_passages, tok_a, tok_moe, max_pairs=n_neutral_fit)
        if use_separate_moe_a
        else neutral_align_ab
    )

    all_details: list[dict[str, Any]] = []
    summary_out: dict[str, Any] = {
        "config": {
            "model_a": "synthetic_a" if args.dryrun_synthetic else args.model_a,
            "model_b": "synthetic_b" if args.dryrun_synthetic else args.model_b,
            "part_a_target_model": model_b_part_a_id,
            "parts": sorted(parts),
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "seed": int(args.seed),
            "device": str(device),
            "dtype": str(dtype),
            "n_neutral_fit_requested": int(n_neutral_fit),
            "n_neutral_fit_aligned": int(neutral_align_ab["n_pairs"]),
            "n_neutral_passages": len(neutral_passages),
            "neutral_corpus_source": neutral_corpus_source,
            "full_24_concept_corpus_verified": True,
            "n_concepts_evaluated": len(concept_corpus_run["concepts"]),
        },
        "results": {},
    }

    def _write_part_checkpoint(part_letter: str, result_key: str, res_bundle: Mapping[str, Any]) -> Path:
        ckpt_path = out_dir / f"part_{part_letter.lower()}.json"
        payload = {
            "part": part_letter.upper(),
            "result_key": result_key,
            "config": summary_out["config"],
            "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
            "summary": res_bundle["summary"],
            "details": res_bundle["details"],
        }
        atomic_write_json(ckpt_path, payload)
        print(f"[Checkpoint] Saved incremental Part {part_letter.upper()} checkpoint -> {ckpt_path}", flush=True)
        return ckpt_path

    # -----------------------------------------------------------------------
    # STAGE 1: Model A (`Llama-3.1-8B`) — Part A anchor discovery + Part B donor
    # -----------------------------------------------------------------------
    part_a_bundle: dict[str, Any] | None = None
    part_b_donor: dict[str, Any] | None = None
    neutral_out_a_for_b2: dict[int, torch.Tensor] = {}

    if ("A" in parts) or ("B" in parts):
        print(f"[Stage 1] Loading Model A ({summary_out['config']['model_a']}) on {device} ({dtype})...")
        model_a = model_a_syn if args.dryrun_synthetic else load_hf_causal_lm_clean(args.model_a, device, dtype)

        if "A" in parts:
            print(f"[Stage 1 / Part A] Discovering top-3 monosemantic anchors on Model A layers {part_a_layers_a}...")
            extra_out = part_b_layers_a if (("B" in parts) and not use_separate_moe_a) else ()
            part_a_bundle = run_part_a_anchor_stage(
                model_a,
                tok_a,
                concept_corpus=concept_corpus_run,
                neutral_align=neutral_align_a_moe,
                layers_a=part_a_layers_a,
                extra_layer_out_a=extra_out,
                top_n_anchors=3,
                k_prototypes=8,
                batch_size=args.batch_size,
            )
            if extra_out:
                neutral_out_a_for_b2 = part_a_bundle["neutral_layer_out_A"]

        if "B" in parts:
            if not neutral_out_a_for_b2:
                neut_a_b2 = _capture_neutral_aligned_states_and_acts(
                    model_a,
                    neutral_align_ab["ids_a"],
                    neutral_align_ab["pos_a"],
                    pre_mlp_layers=(),
                    layer_out_layers=part_b_layers_a,
                    capture_mlp_acts=False,
                    pad_id=int(getattr(tok_a, "pad_token_id", 0) or 0),
                    batch_size=args.batch_size,
                )
                neutral_out_a_for_b2 = neut_a_b2["layer_output"]
            print(f"[Stage 1 / Part B] Computing exact top-32 Jacobian SVD subspaces on Model A layers {part_b_layers_a}...")
            part_b_donor = run_part_b_donor_stage(
                model_a,
                tok_a,
                b1_data=b1_data,
                nonverbal_items=nonverbal_eval,
                layers_a=part_b_layers_a,
                k_list=part_b_k_list,
                top_m_logits=32,
                batch_size=args.batch_size,
            )

        if not args.dryrun_synthetic:
            _free_model_memory(model_a)
            del model_a
            gc.collect()

    # -----------------------------------------------------------------------
    # STAGE 2: Model B (`Qwen2.5-7B`, plus optional `--target-moe` for Part A)
    # -----------------------------------------------------------------------
    part_c_donor: dict[str, Any] | None = None
    neutral_out_b_for_b2: dict[int, torch.Tensor] = {}

    if ("A" in parts) and use_separate_moe_a:
        assert part_a_bundle is not None
        print(f"[Stage 2a / Part A MoE] Loading target MoE {args.target_moe} on {device} ({dtype})...")
        model_moe = load_hf_causal_lm_clean(args.target_moe, device, dtype)
        moe_adapter = inspect_model(model_moe, warn_on_post_norm=False)
        # Map proportional layers onto MoE target
        n_layers_a_ref = 32
        moe_layers_b = [min(moe_adapter.n_layers - 1, max(0, int(round(la / n_layers_a_ref * moe_adapter.n_layers)))) for la in part_a_layers_a]
        part_a_res = run_part_a_target_stage(
            model_moe,
            tok_moe,
            a_bundle=part_a_bundle,
            concept_corpus=concept_corpus_run,
            neutral_align=neutral_align_a_moe,
            layer_pairs=list(zip(part_a_layers_a, moe_layers_b)),
            seed=args.seed,
            batch_size=args.batch_size,
        )
        summary_out["results"]["part_a_rosetta_atlas"] = part_a_res["summary"]
        all_details.extend(part_a_res["details"])
        _write_part_checkpoint("A", "part_a_rosetta_atlas", part_a_res)
        _free_model_memory(model_moe)
        del model_moe
        gc.collect()

    need_model_b = (("A" in parts) and not use_separate_moe_a) or ("B" in parts) or ("C" in parts)
    if need_model_b:
        print(f"[Stage 2] Loading Model B ({summary_out['config']['model_b']}) on {device} ({dtype})...")
        model_b = model_b_syn if args.dryrun_synthetic else load_hf_causal_lm_clean(args.model_b, device, dtype)

        if ("A" in parts) and not use_separate_moe_a:
            assert part_a_bundle is not None
            print(f"[Stage 2 / Part A] Running zero-corpus ROSETTA-ATLAS porting into Model B layers {part_a_layers_b}...")
            extra_out_b = [part_b_layer_b] if ("B" in parts) else ()
            part_a_res = run_part_a_target_stage(
                model_b,
                tok_b,
                a_bundle=part_a_bundle,
                concept_corpus=concept_corpus_run,
                neutral_align=neutral_align_ab,
                layer_pairs=list(zip(part_a_layers_a, part_a_layers_b)),
                extra_layer_out_b=extra_out_b,
                seed=args.seed,
                batch_size=args.batch_size,
            )
            summary_out["results"]["part_a_rosetta_atlas"] = part_a_res["summary"]
            all_details.extend(part_a_res["details"])
            _write_part_checkpoint("A", "part_a_rosetta_atlas", part_a_res)
            if extra_out_b:
                neutral_out_b_for_b2 = part_a_res["neutral_layer_out_B"]

        if "B" in parts:
            assert part_b_donor is not None
            if not neutral_out_b_for_b2:
                neut_b_b2 = _capture_neutral_aligned_states_and_acts(
                    model_b,
                    neutral_align_ab["ids_b"],
                    neutral_align_ab["pos_b"],
                    pre_mlp_layers=(),
                    layer_out_layers=[part_b_layer_b],
                    capture_mlp_acts=False,
                    pad_id=int(getattr(tok_b, "pad_token_id", 0) or 0),
                    batch_size=args.batch_size,
                )
                neutral_out_b_for_b2 = neut_b_b2["layer_output"]
            print(f"[Stage 2 / Part B] Evaluating J-Space Split on B1 (2-hop) & B2 (non-verbalized probes) on Model B...")
            part_b_res = run_part_b_recipient_stage(
                model_b,
                tok_b,
                b_donor=part_b_donor,
                b1_data=b1_data,
                nonverbal_items=nonverbal_eval,
                neutral_out_A=neutral_out_a_for_b2,
                neutral_out_B=neutral_out_b_for_b2,
                layers_a=part_b_layers_a,
                layer_b_mid=part_b_layer_b,
                layer_b_probe_offset=part_b_probe_offset,
                k_list=part_b_k_list,
                seed=args.seed,
                batch_size=args.batch_size,
                max_new_tokens=eval_max_new,
            )
            summary_out["results"]["part_b_j_space_split"] = part_b_res["summary"]
            all_details.extend(part_b_res["details"])
            _write_part_checkpoint("B", "part_b_j_space_split", part_b_res)

        if "C" in parts:
            print(f"[Stage 2 / Part C] Extracting cross-family donor states from Model B L{part_c_donor_layer}...")
            part_c_donor = run_part_c_donor_qwen_stage(
                model_b,
                tok_b,
                c_data=c_data,
                donor_layer=part_c_donor_layer,
                batch_size=args.batch_size,
            )

        if not args.dryrun_synthetic:
            _free_model_memory(model_b)
            del model_b
            gc.collect()

    # -----------------------------------------------------------------------
    # STAGE 3: Model A (`Llama-3.1-8B`) + REAL `Llama-Scope` 32k JumpReLU SAE (Part C)
    # -----------------------------------------------------------------------
    if "C" in parts:
        assert part_c_donor is not None
        print(f"[Stage 3 / Part C] Loading Target Model A + Llama-Scope JumpReLU SAE on {device}...")
        model_a_c = model_a_syn if args.dryrun_synthetic else load_hf_causal_lm_clean(args.model_a, device, dtype)
        sae_c = (
            sae_syn
            if args.dryrun_synthetic
            else LlamaScopeJumpReLUSAE.from_pretrained_hf(
                repo_id=args.sae_repo, folder=args.sae_folder, device=device
            )
        )
        part_c_res = run_part_c_basis_test_stage(
            model_a_c,
            tok_a,
            sae_c,
            c_data=c_data,
            c_donor=part_c_donor,
            layer_perturb=part_c_perturb_layer,
            layer_basis=part_c_basis_layer,
            sae_site=str(getattr(args, "sae_site", "resid_post")),
            n_eval_target=n_c_items,
            k_grid=part_c_k_grid,
            seed=args.seed,
            batch_size=args.batch_size,
            max_new_tokens=eval_max_new,
        )
        summary_out["results"]["part_c_plato_basis_test"] = part_c_res["summary"]
        all_details.extend(part_c_res["details"])
        _write_part_checkpoint("C", "part_c_plato_basis_test", part_c_res)

        if not args.dryrun_synthetic:
            _free_model_memory(model_a_c)
            del model_a_c, sae_c
            gc.collect()

    elapsed_s = time.perf_counter() - t0
    summary_out["elapsed_seconds"] = round(float(elapsed_s), 3)

    summary_path = out_dir / "rosetta_basis_summary.json"
    details_path = out_dir / "rosetta_basis_details.jsonl"
    atomic_write_json(summary_path, summary_out)
    atomic_write_jsonl(details_path, all_details)
    print(f"[Done] Saved {summary_path} and {details_path} ({len(all_details)} rows) in {elapsed_s:.2f}s.")
    return summary_out


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_probe_rosetta_basis(args)


if __name__ == "__main__":
    main()
