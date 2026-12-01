"""Benchmark & Regime Builders for U1 (`studies/attribution_leakage/`).

Wraps `in_dist_cf` and `plato_xfamily` cleanly from Wave-3 / KEYGRAFT while fixing
the critical Wave-3 omission:
  - `InDistCFItem` explicitly computes and stores BOTH `gold_first_tid` AND
    `corrupt_own_first_tid` via `compute_teacher_forced_answer_ids` on the corrupt
    entity's own gold answer, asserting distinct valid tokenization and failing
    loudly if missing on `in_dist_cf`.
  - `prepare_u1_regime_state(...)` supports BOTH Dense MLPs (Llama-3.1, Gemma-2)
    and MoE blocks (Qwen3-30B-A3B), records `corrupt_tids` on BOTH `in_dist_cf`
    (`corrupt_own_first_tid`) and `plato_xfamily` (the perturbed model's top-1
    predicted wrong token ID `pert_top1_tid`, so `-Delta z_tilde_corrupt` is
    well-defined on every regime), and captures fp32 `x_resid`, `m_raw`, `m_post`,
    `h_pre_mlp`, `ln2_norm`, `ln2_unit_rms`, and (for dense layers) `mlp_acts`.
  - Also provides Stage-1 standard multi-layer circuit benchmark loaders:
    `load_sva_dataset` (Marks et al. Subject-Verb Agreement templates) and
    `load_mib_ioi_dataset` (`mib-bench/ioi` from HuggingFace), each with clean
    offline synthetic fallbacks for `--dryrun-synthetic` verification.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import (
    ProcrustesMap,
    compute_out_of_span_energy,
    fit_procrustes,
    map_key,
)
from studies.keygraft.lib.data import (
    AnswerTokenizationError,
    FactRecord,
    are_answers_conflicting,
    compute_teacher_forced_answer_ids,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    render_template,
)
from studies.keygraft.lib.hooks import (
    ResidualCaptureHook,
    _ensure_adapter,
    _normalize_positions,
)
from studies.keygraft.lib.models import (
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
)
from studies.keygraft.lib.stats import sha256_seed
from studies.keygraft.lib.v4_utils import resolve_linalg_device
from studies.plato_babel.run_plato_babel import (
    _collect_eos_token_ids,
    _first_token_ids_for_aliases_safe,
)
from studies.rapid_probes.curated_relay_benchmarks import RELAY_FIT_RELATIONS
from studies.rapid_probes.probe_plato_relay import (
    GuardedResidualKeySwapHook,
    _extract_logits_from_output,
    _forward_with_optional_kwargs,
    _get_input_device,
    build_3shot_cloze_prompt_for_entity,
    fit_within_relation_shuffled_procrustes,
)


# ===========================================================================
# 1. Core Dataclasses
# ===========================================================================


@dataclass(frozen=True)
class PrecomputedPromptGrade:
    """Exact precomputed first-token gold ID and alias match sets for one prompt."""

    gold_first_tid: int
    valid_top1_ids: frozenset[int]
    valid_norm_full: frozenset[str]


@dataclass
class InDistCFItem:
    """In-distribution counterfactual entity-swap pair with verified dual token IDs.

    Explicitly records BOTH `gold_first_tid` (clean entity gold answer) AND
    `corrupt_own_first_tid` (corrupt entity's own gold answer) computed via
    `compute_teacher_forced_answer_ids`. Fails loudly if either ID is invalid
    or if they collide.
    """

    item_idx: int
    rec_clean: FactRecord
    rec_corrupt: FactRecord
    p_clean: str
    p_corrupt: str
    pos_clean: int
    pos_corrupt: int
    shared_prefix: str
    gold_first_tid: int
    corrupt_own_first_tid: int
    gold_answer: str
    corrupt_own_answer: str
    valid_gold_top1_ids: frozenset[int] = field(default_factory=frozenset)
    valid_corrupt_top1_ids: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.gold_first_tid is None or int(self.gold_first_tid) < 0:
            raise ValueError(
                f"InDistCFItem[{self.item_idx}]: invalid gold_first_tid={self.gold_first_tid!r}"
            )
        if self.corrupt_own_first_tid is None or int(self.corrupt_own_first_tid) < 0:
            raise ValueError(
                f"InDistCFItem[{self.item_idx}]: missing/invalid corrupt_own_first_tid="
                f"{self.corrupt_own_first_tid!r}"
            )
        if int(self.gold_first_tid) == int(self.corrupt_own_first_tid):
            raise ValueError(
                f"InDistCFItem[{self.item_idx}]: gold_first_tid ({self.gold_first_tid}) collides "
                f"with corrupt_own_first_tid ({self.corrupt_own_first_tid}) for "
                f"{self.gold_answer!r} vs {self.corrupt_own_answer!r}"
            )
        if self.p_clean.rsplit("\n", 1)[0] != self.p_corrupt.rsplit("\n", 1)[0]:
            raise ValueError(
                f"InDistCFItem[{self.item_idx}]: shared 3-shot prefix mismatch between p_clean and p_corrupt"
            )
        self.gold_first_tid = int(self.gold_first_tid)
        self.corrupt_own_first_tid = int(self.corrupt_own_first_tid)
        self.pos_clean = int(self.pos_clean)
        self.pos_corrupt = int(self.pos_corrupt)


@dataclass
class ContrastivePairItem:
    """Standard Stage-1 contrastive benchmark item (Marks SVA or MIB-IOI)."""

    item_id: str
    benchmark: str  # "sva" | "mib_ioi"
    p_clean: str
    p_corrupt: str
    gold_answer: str
    corrupt_answer: str
    gold_first_tid: int | None = None
    corrupt_own_first_tid: int | None = None
    pos_clean: int | None = None
    pos_corrupt: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class U1RegimeState:
    """Unified per-(layer, regime) state returned by `prepare_u1_regime_state`.

    Supports both attribute access (`state.clean_x_resid`) and mapping access
    (`state["clean_x_resid"]`) for seamless integration with downstream runners.
    """

    regime: str
    layer_idx: int
    layer_perturb: int
    donor_layer_idx: int | None
    prompts: list[str]
    positions: list[int]
    grades: list[PrecomputedPromptGrade]
    gold_tids: list[int]
    corrupt_tids: list[int]
    pool_cands_per_item: list[list[int]]
    clean_x_resid: torch.Tensor  # [N, d_model] fp32 CPU
    pert_x_resid: torch.Tensor  # [N, d_model] fp32 CPU
    clean_m_raw: torch.Tensor  # [N, d_model] fp32 CPU
    pert_m_raw: torch.Tensor  # [N, d_model] fp32 CPU
    clean_m_post: torch.Tensor  # [N, d_model] fp32 CPU
    pert_m_post: torch.Tensor  # [N, d_model] fp32 CPU
    metadata: dict[str, Any]
    # Auxiliary states needed by suffix evaluators, transcoders, and native MLP bases
    swap_vectors: torch.Tensor  # [N, d_model] fp32 CPU injected at layer_perturb
    clean_prompts: list[str] = field(default_factory=list)
    clean_positions: list[int] = field(default_factory=list)
    corrupt_prompts: list[str] | None = None
    corrupt_positions: list[int] | None = None
    clean_h_pre_mlp: torch.Tensor | None = None  # [N, d_model] fp32 CPU
    pert_h_pre_mlp: torch.Tensor | None = None  # [N, d_model] fp32 CPU
    clean_ln2_norm: torch.Tensor | None = None  # [N, d_model] fp32 CPU (Llama-Scope TC input)
    pert_ln2_norm: torch.Tensor | None = None  # [N, d_model] fp32 CPU
    clean_ln2_unit_rms: torch.Tensor | None = None  # [N, d_model] fp32 CPU (Gemma-Scope 2B TC input)
    pert_ln2_unit_rms: torch.Tensor | None = None  # [N, d_model] fp32 CPU
    clean_mlp_acts: torch.Tensor | None = None  # [N, D_mlp] fp32 CPU (dense MLP only)
    pert_mlp_acts: torch.Tensor | None = None  # [N, D_mlp] fp32 CPU
    clean_lps: np.ndarray | None = None
    clean_acc: np.ndarray | None = None
    pert_lps: np.ndarray | None = None
    pert_acc: np.ndarray | None = None
    pert_top1_tids: list[int] | None = None
    corrupt_lps: np.ndarray | None = None
    corrupt_acc: np.ndarray | None = None
    corrupt_own_acc: np.ndarray | None = None
    shuf_lps: np.ndarray | None = None
    shuf_acc: np.ndarray | None = None
    items: list[InDistCFItem] | None = None
    eval_recs: list[FactRecord] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self) -> list[str]:
        return list(self.__dataclass_fields__.keys())

    def items_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ===========================================================================
# 2. Neutral Calibration Corpus & Cross-Tokenizer Alignment (Self-Contained)
# ===========================================================================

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


def load_neutral_calibration_corpus(
    *,
    target_tokens: int = 3600,
    synthetic: bool = False,
    seed: int = 42,
    forbidden_texts: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Load built-in 108 neutral passages + optional WikiText-2 sentences up to `target_tokens`."""
    passages = list(_NEUTRAL_WIKI_PASSAGES)
    builtin_words = sum(max(0, len(p.split()) - 1) for p in passages)
    if synthetic or int(target_tokens) <= builtin_words:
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

        rng = np.random.default_rng(sha256_seed("u1_wikitext2_neutral", seed))
        order = rng.permutation(len(ds)).tolist()
        for r_idx in order:
            if cur_words >= word_goal:
                break
            txt = str(ds[int(r_idx)].get("text", "")).strip()
            if len(txt) < 120 or len(txt) > 800 or not txt.isascii():
                continue
            if txt.startswith("=") or "@-@" in txt or "@.@" in txt or "@,@" in txt:
                continue
            low = txt.lower()
            if any(
                bad in low
                for bad in ("http://", "https://", "www.", "```", "def ", "import ", "select ", "{", "}")
            ):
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
    except Exception:
        return passages, f"builtin_{len(passages)}_neutral_fallback"


def _map_word_end_to_token_indices(
    tokenizer: Any,
    text: str,
    word_ends: Sequence[int],
) -> tuple[list[int], dict[int, int]]:
    """Return `(full_input_ids, {word_end_char: last_token_idx})` for one tokenizer."""
    try:
        enc = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
        ids = [int(x) for x in enc["input_ids"]]
        offsets = enc.get("offset_mapping")
        if offsets is not None and len(offsets) == len(ids):
            mapping: dict[int, int] = {}
            for w_end in word_ends:
                best_ti: int | None = None
                for ti, (s, e) in enumerate(offsets):
                    s_i, e_i = int(s), int(e)
                    if e_i <= s_i:
                        continue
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
    max_pairs: int = 3600,
) -> dict[str, Any]:
    """Align exact word-end token positions across two potentially distinct tokenizers."""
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

    if total_pairs < min(16, max_pairs):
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


def _finite_or_none(val: Any) -> float | None:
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
    """Compute held-out 80/20 Procrustes cosine and out-of-span energy diagnostics (fp64 SVD)."""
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

    n_tr = max(2, int(round(float(train_frac) * n_tot)))
    n_val = n_tot - n_tr
    if n_tot >= 10 and n_val >= 2:
        rng = np.random.default_rng(
            sha256_seed("u1_procrustes_80_20_diag", seed, n_tot, proc_map.d_A, proc_map.d_B)
        )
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


# ===========================================================================
# 3. Fact Pool, Grading & Hook Helpers (Dense + MoE Safe, Zero Scipy)
# ===========================================================================


class _MultiHookContext:
    """Attach/remove a list of hook objects safely in LIFO order."""

    def __init__(self, hooks: Sequence[Any]) -> None:
        self.hooks = [h for h in hooks if h is not None]

    def __enter__(self) -> "_MultiHookContext":
        for h in self.hooks:
            h.attach()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in reversed(self.hooks):
            h.remove()


class _ModuleOutputCaptureHook:
    """Capture fp32 output tensor of a specific module at `positions` (works for Dense & MoE)."""

    def __init__(
        self,
        module: nn.Module,
        positions: Sequence[int] | None,
        *,
        to_cpu: bool = False,
    ) -> None:
        self.module = module
        self.positions = positions
        self.to_cpu = bool(to_cpu)
        self.captured: torch.Tensor | None = None
        self._handle: Any = None

    def attach(self) -> "_ModuleOutputCaptureHook":
        if self._handle is not None:
            raise RuntimeError("_ModuleOutputCaptureHook already attached")

        def _hook(mod: nn.Module, inp: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            if not isinstance(hs, torch.Tensor):
                return
            x = hs.detach().float()
            if self.positions is not None and x.ndim == 3:
                b_sz, seq_len, _ = x.shape
                pos = _normalize_positions(self.positions, b_sz, seq_len, x.device)
                b_idx = torch.arange(b_sz, device=x.device)
                x = x[b_idx, pos]
            self.captured = x.cpu() if self.to_cpu else x

        self._handle = self.module.register_forward_hook(_hook)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def build_facts_and_fit_pool(
    *,
    synthetic: bool = False,
    n_test_pool: int = 300,
    n_fit: int = 320,
    seed: int = 42,
) -> dict[str, list[FactRecord]]:
    """Build strictly subject-disjoint `POOL_FIT` and candidate `TEST` PopQA-16 records."""
    if synthetic:
        all_recs = make_synthetic_popqa_fixture(n_per_relation=25)
    else:
        all_recs = load_popqa_16_cloze(split_name="test", drop_surface_leakage=True)

    rel_set = set(RELAY_FIT_RELATIONS)
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in all_recs:
        if rec.relation in rel_set:
            by_rel[rec.relation].append(rec)

    rng = np.random.default_rng(sha256_seed("u1_fact_pool_split", seed))
    fit_records: list[FactRecord] = []
    test_candidates: list[FactRecord] = []
    seen_subjects: set[str] = set()

    rels_sorted = sorted(by_rel.keys())
    per_rel_test = max(2, math.ceil(n_test_pool / max(len(rels_sorted), 1)))
    per_rel_fit = max(4, math.ceil(n_fit / max(len(rels_sorted), 1)))

    for rel in rels_sorted:
        pool = list(by_rel[rel])
        pool.sort(key=lambda r: (-(r.s_pop or 0), r.fact_id))
        unique_rel: list[FactRecord] = []
        for r in pool:
            sn = normalize_text_nfkc(r.subj).lower()
            if sn not in seen_subjects:
                seen_subjects.add(sn)
                unique_rel.append(r)

        perm_top = unique_rel[: min(len(unique_rel), per_rel_test + per_rel_fit)]
        order = rng.permutation(len(perm_top)).tolist()
        for idx_pos, oi in enumerate(order):
            if idx_pos < per_rel_test:
                test_candidates.append(perm_top[oi])
            elif idx_pos < per_rel_test + per_rel_fit:
                fit_records.append(perm_top[oi])

    fit_records = [replace(r, split="POOL_FIT") for r in fit_records[:n_fit]]
    test_candidates = [replace(r, split="TEST") for r in test_candidates[:n_test_pool]]

    fit_subjs = {normalize_text_nfkc(r.subj).lower() for r in fit_records}
    test_subjs = {normalize_text_nfkc(r.subj).lower() for r in test_candidates}
    if fit_subjs & test_subjs:
        raise AssertionError("Subject overlap between POOL_FIT and TEST candidates!")

    return {"fit_records": fit_records, "test_candidates": test_candidates}


def compute_strict_first_answer_tid(
    tokenizer: Any,
    prompt: str,
    answer: str,
    *,
    allow_fallback: bool = False,
) -> int:
    """Compute exact first continuation token ID via `compute_teacher_forced_answer_ids`.

    Raises `AnswerTokenizationError` when `allow_fallback=False` if prefix-invariant
    teacher-forced tokenization fails.
    """
    try:
        _, a_ids = compute_teacher_forced_answer_ids(
            tokenizer, prompt, answer, add_special_tokens=True
        )
        return int(a_ids[0])
    except AnswerTokenizationError:
        if not allow_fallback:
            raise
        a_ids = list(tokenizer(f" {answer.strip()}", add_special_tokens=False)["input_ids"])
        if not a_ids:
            a_ids = list(tokenizer(answer.strip(), add_special_tokens=False)["input_ids"])
        if not a_ids:
            raise AnswerTokenizationError(
                f"Answer {answer!r} tokenized to 0 tokens for prompt {prompt!r}"
            )
        return int(a_ids[0])


def precompute_prompt_grades(
    tokenizer: Any,
    prompts: Sequence[str],
    gold_answers: Sequence[str],
    gold_alias_lists: Sequence[Sequence[str]],
    *,
    strict_teacher_forced: bool = False,
) -> list[PrecomputedPromptGrade]:
    """Precompute exact `gold_first_tid` and alias sets once per eval item."""
    grades: list[PrecomputedPromptGrade] = []
    for p, gold_ans, aliases in zip(prompts, gold_answers, gold_alias_lists):
        gold_first_tid = compute_strict_first_answer_tid(
            tokenizer, p, gold_ans, allow_fallback=not strict_teacher_forced
        )
        valid_ids: set[int] = {int(gold_first_tid)}
        valid_norm_full: set[str] = set()
        for ans in aliases:
            ans_clean = ans.strip()
            if not ans_clean:
                continue
            norm_ans = normalize_text_nfkc(ans_clean)
            if norm_ans:
                valid_norm_full.add(norm_ans)
            for v in {ans_clean, ans_clean.lower(), ans_clean.capitalize()}:
                try:
                    _, v_ids = compute_teacher_forced_answer_ids(
                        tokenizer, p, v, add_special_tokens=True
                    )
                    valid_ids.add(int(v_ids[0]))
                except AnswerTokenizationError:
                    for prefix_sp in (" ", ""):
                        ids = tokenizer(f"{prefix_sp}{v}", add_special_tokens=False)["input_ids"]
                        if ids:
                            valid_ids.add(int(ids[0]))

        grades.append(
            PrecomputedPromptGrade(
                gold_first_tid=int(gold_first_tid),
                valid_top1_ids=frozenset(valid_ids),
                valid_norm_full=frozenset(valid_norm_full),
            )
        )
    return grades


def grade_next_logits_fast(
    next_logits_fp32: torch.Tensor,  # [B, V]
    grades: Sequence[PrecomputedPromptGrade],
    tokenizer: Any,
    eos_ids: set[int],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return `(lp0 [B], acc_top1 [B], top1_tids [B])` in exact fp32."""
    logits_f = next_logits_fp32.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    top1_ids = [int(t) for t in torch.argmax(logits_f, dim=-1).detach().cpu().tolist()]
    b_sz = len(grades)
    lp0 = np.empty(b_sz, dtype=np.float64)
    acc = np.empty(b_sz, dtype=np.float64)
    has_decode = hasattr(tokenizer, "decode")
    for i, (g, t0_i) in enumerate(zip(grades, top1_ids)):
        lp0[i] = float(log_probs[i, g.gold_first_tid].item())
        if t0_i in eos_ids:
            acc[i] = 0.0
        elif t0_i in g.valid_top1_ids:
            acc[i] = 1.0
        elif has_decode:
            norm_s = normalize_text_nfkc(tokenizer.decode([t0_i], skip_special_tokens=True))
            acc[i] = 1.0 if (norm_s and norm_s in g.valid_norm_full) else 0.0
        else:
            acc[i] = 0.0
    return lp0, acc, top1_ids


def _select_top1_wrong_tid(
    logits_row_fp32: torch.Tensor,  # [V]
    grade: PrecomputedPromptGrade,
    eos_ids: set[int],
) -> int:
    """Return the model's highest-logit token ID that is NOT a valid gold answer token.

    Prefers non-EOS tokens when available so `-Delta z_tilde_corrupt` tracks the top
    competing lexical prediction rather than a stop token.
    """
    raw_top1 = int(torch.argmax(logits_row_fp32).item())
    forbidden = set(grade.valid_top1_ids) | {int(grade.gold_first_tid)}
    if raw_top1 not in forbidden and raw_top1 not in eos_ids:
        return raw_top1

    masked = logits_row_fp32.detach().float().clone()
    vocab = int(masked.shape[0])
    for tid in forbidden | set(eos_ids):
        if 0 <= int(tid) < vocab:
            masked[int(tid)] = float("-inf")
    cand = int(torch.argmax(masked).item())
    if torch.isfinite(masked[cand]):
        return cand

    # Extreme fallback (tiny vocab): exclude only gold tokens
    masked2 = logits_row_fp32.detach().float().clone()
    for tid in forbidden:
        if 0 <= int(tid) < vocab:
            masked2[int(tid)] = float("-inf")
    return int(torch.argmax(masked2).item())


# ===========================================================================
# 4. In-Distribution Counterfactual (`in_dist_cf`) Builder (Dual-TID Verified)
# ===========================================================================


def _try_build_in_dist_cf_item(
    item_idx: int,
    rec_clean: FactRecord,
    rec_corrupt: FactRecord,
    fit_by_rel: Mapping[str, Sequence[FactRecord]],
    all_fit: Sequence[FactRecord],
    tokenizer: Any,
    *,
    seed: int,
) -> InDistCFItem | None:
    """Attempt to construct one verified `InDistCFItem` with exact shared 3-shot prefix P."""
    rel = rec_clean.relation
    pool_map = {k: list(v) for k, v in fit_by_rel.items()}
    if len(pool_map.get(rel, [])) < 5:
        pool_map[rel] = list(all_fit)

    try:
        p_clean, span_clean = build_3shot_cloze_prompt_for_entity(
            rel,
            rec_clean.subj,
            pool_map,
            forbidden_answers=list(rec_clean.possible_answers),
            soft_forbidden_answers=list(rec_corrupt.possible_answers),
            forbidden_subjects=[rec_clean.subj, rec_corrupt.subj],
            template="T0",
            n_shots=3,
            seed_tag=f"u1_in_dist_cf_s{seed}_{item_idx}_{rec_corrupt.fact_id}",
        )
    except ValueError:
        return None

    prefix_p, _ = p_clean.rsplit("\n", 1)
    corrupt_inst = render_template(rel, rec_corrupt.subj, template="T0")
    p_corrupt = f"{prefix_p}\n{corrupt_inst.prompt}"
    off = len(prefix_p) + 1
    span_corrupt = (off + int(corrupt_inst.char_span[0]), off + int(corrupt_inst.char_span[1]))

    # Strictly compute BOTH gold_first_tid AND corrupt_own_first_tid via teacher-forced concatenation!
    try:
        _, gold_ids = compute_teacher_forced_answer_ids(
            tokenizer, p_clean, rec_clean.obj, add_special_tokens=True
        )
        _, corrupt_ids = compute_teacher_forced_answer_ids(
            tokenizer, p_corrupt, rec_corrupt.obj, add_special_tokens=True
        )
    except AnswerTokenizationError:
        return None

    gold_tid = int(gold_ids[0])
    corrupt_tid = int(corrupt_ids[0])
    if gold_tid == corrupt_tid:
        return None

    valid_gold = frozenset(
        set(_first_token_ids_for_aliases_safe(tokenizer, rec_clean.possible_answers, prompt=p_clean))
        | {gold_tid}
    )
    valid_corrupt = frozenset(
        set(_first_token_ids_for_aliases_safe(tokenizer, rec_corrupt.possible_answers, prompt=p_corrupt))
        | {corrupt_tid}
    )
    # Prevent first-token alias overlap between clean gold and corrupt gold!
    if corrupt_tid in valid_gold or gold_tid in valid_corrupt:
        return None

    try:
        pos_clean = locate_subject_last_token(
            tokenizer, p_clean, rec_clean.subj, char_span=span_clean, add_special_tokens=True
        )
        pos_corrupt = locate_subject_last_token(
            tokenizer, p_corrupt, rec_corrupt.subj, char_span=span_corrupt, add_special_tokens=True
        )
    except Exception:
        return None

    return InDistCFItem(
        item_idx=int(item_idx),
        rec_clean=rec_clean,
        rec_corrupt=rec_corrupt,
        p_clean=p_clean,
        p_corrupt=p_corrupt,
        pos_clean=int(pos_clean),
        pos_corrupt=int(pos_corrupt),
        shared_prefix=prefix_p,
        gold_first_tid=gold_tid,
        corrupt_own_first_tid=corrupt_tid,
        gold_answer=str(rec_clean.obj),
        corrupt_own_answer=str(rec_corrupt.obj),
        valid_gold_top1_ids=valid_gold,
        valid_corrupt_top1_ids=valid_corrupt,
    )


def build_in_dist_cf_items(
    test_candidates: Sequence[FactRecord],
    fit_records: Sequence[FactRecord],
    tokenizer: Any,
    *,
    seed: int = 42,
    max_peer_tries: int = 8,
) -> list[InDistCFItem]:
    """Build same-relation `(p_clean, p_corrupt)` pairs sharing an IDENTICAL 3-shot prefix P.

    Guarantees EVERY returned `InDistCFItem` has verified `gold_first_tid` and
    `corrupt_own_first_tid` computed via `compute_teacher_forced_answer_ids` with
    zero first-token collision.
    """
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    cand_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in test_candidates:
        cand_by_rel[r.relation].append(r)

    items: list[InDistCFItem] = []
    for idx, rec_clean in enumerate(test_candidates):
        rel = rec_clean.relation
        rel_cands = [
            c
            for c in cand_by_rel.get(rel, [])
            if normalize_text_nfkc(c.subj).lower() != normalize_text_nfkc(rec_clean.subj).lower()
            and not are_answers_conflicting(rec_clean.possible_answers, c.possible_answers)
        ]
        if not rel_cands:
            rel_cands = [
                c
                for c in fit_by_rel.get(rel, [])
                if normalize_text_nfkc(c.subj).lower() != normalize_text_nfkc(rec_clean.subj).lower()
                and not are_answers_conflicting(rec_clean.possible_answers, c.possible_answers)
            ]
        if not rel_cands:
            continue

        rng = np.random.default_rng(sha256_seed("u1_in_dist_cf_corrupt", seed, rel, rec_clean.fact_id, idx))
        perm = rng.permutation(len(rel_cands)).tolist()
        for p_idx in perm[: max(1, int(max_peer_tries))]:
            rec_corrupt = rel_cands[p_idx]
            item = _try_build_in_dist_cf_item(
                len(items),
                rec_clean,
                rec_corrupt,
                fit_by_rel,
                fit_records,
                tokenizer,
                seed=seed,
            )
            if item is not None:
                items.append(item)
                break
    return items


# ===========================================================================
# 5. Forward Evaluation & State Capture Helpers (Dense + MoE)
# ===========================================================================


@torch.no_grad()
def _eval_unperturbed_next_logits(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    grades: Sequence[PrecomputedPromptGrade],
    *,
    swap_layer: int | None = None,
    swap_vectors: torch.Tensor | None = None,
    swap_positions: Sequence[int] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Fast batched next-token `(lp0, acc, top1_tids, top1_wrong_tids)` evaluation."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_ids = _collect_eos_token_ids(tokenizer, model)

    n = len(prompts)
    lp0_all = np.empty(n, dtype=np.float64)
    acc_all = np.empty(n, dtype=np.float64)
    top1_all = [0] * n
    top1_wrong_all = [0] * n

    enc = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    order = sorted(range(n), key=lambda i: (len(enc[i]), i))

    for s0 in range(0, n, max(1, int(batch_size))):
        chunk = order[s0 : s0 + max(1, int(batch_size))]
        b_sz = len(chunk)
        max_l = max(len(enc[i]) for i in chunk)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        r_pos: list[int] = []
        for bi, oi in enumerate(chunk):
            ids = enc[oi]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
            r_pos.append(len(ids) - 1)

        swap_h = None
        if swap_vectors is not None and swap_layer is not None:
            if swap_positions is None:
                raise ValueError("swap_positions required when swap_vectors is provided")
            swap_h = GuardedResidualKeySwapHook(
                adapter,
                layer_idx=int(swap_layer),
                z_hat_B=swap_vectors[chunk],
                positions=[int(swap_positions[oi]) for oi in chunk],
                site="layer_output",
            )

        with _MultiHookContext([swap_h]):
            out = _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
            logits = _extract_logits_from_output(out)

        b_idx = torch.arange(b_sz, device=logits.device)
        r_idx = torch.tensor(r_pos, device=logits.device, dtype=torch.long)
        next_logits = logits[b_idx, r_idx, :].float()
        ch_grades = [grades[i] for i in chunk]
        ch_lp0, ch_acc, ch_top1 = grade_next_logits_fast(next_logits, ch_grades, tokenizer, eos_ids)
        for bi, oi in enumerate(chunk):
            lp0_all[oi] = ch_lp0[bi]
            acc_all[oi] = ch_acc[bi]
            top1_all[oi] = ch_top1[bi]
            top1_wrong_all[oi] = _select_top1_wrong_tid(next_logits[bi], grades[oi], eos_ids)

    return {
        "lp0": lp0_all,
        "acc": acc_all,
        "top1_tids": top1_all,
        "top1_wrong_tids": top1_wrong_all,
    }


@torch.no_grad()
def _capture_multi_layer_single_pos(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    positions: Sequence[int],
    layers: Sequence[int],
    *,
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    """Capture `site='layer_output'` fp32 states at one position per prompt across `layers`."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers})
    enc = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    n = len(enc)
    d_m = int(adapter.d_model)
    out = {l: torch.empty((n, d_m), dtype=torch.float32) for l in layer_list}
    order = sorted(range(n), key=lambda i: (len(enc[i]), i))

    for s0 in range(0, n, max(1, int(batch_size))):
        chunk = order[s0 : s0 + max(1, int(batch_size))]
        b_sz = len(chunk)
        max_l = max(len(enc[i]) for i in chunk)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        pos_chunk = [int(positions[oi]) for oi in chunk]
        for bi, oi in enumerate(chunk):
            ids = enc[oi]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
        cap = ResidualCaptureHook(
            adapter, layers=layer_list, site="layer_output", positions=pos_chunk, to_cpu=True
        )
        with cap:
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
        for l_idx in layer_list:
            mat = cap.captured[l_idx].float()
            for bi, oi in enumerate(chunk):
                out[l_idx][oi] = mat[bi]
    return out


@torch.no_grad()
def _capture_multi_layer_tokens(
    model: nn.Module,
    token_id_lists: Sequence[Sequence[int]],
    pos_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    """Capture `site='layer_output'` fp32 states at multiple token positions per text across `layers`."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    layer_list = sorted({int(l) for l in layers})
    out_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    for s0 in range(0, len(token_id_lists), max(1, int(batch_size))):
        s1 = min(len(token_id_lists), s0 + max(1, int(batch_size)))
        ch_ids = token_id_lists[s0:s1]
        ch_pos = pos_lists[s0:s1]
        b_sz = len(ch_ids)
        max_l = max(len(ids) for ids in ch_ids)
        inp = torch.full((b_sz, max_l), int(pad_id), dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(ch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
        cap = ResidualCaptureHook(adapter, layers=layer_list, site="layer_output", positions=None, to_cpu=False)
        with cap:
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
        for l_idx in layer_list:
            hs = cap.captured[l_idx].float()
            picked: list[torch.Tensor] = []
            for bi, p_list in enumerate(ch_pos):
                if p_list:
                    idx_p = torch.tensor(list(p_list), device=hs.device, dtype=torch.long)
                    picked.append(hs[bi].index_select(0, idx_p).cpu())
            if picked:
                out_by_layer[l_idx].append(torch.cat(picked, dim=0))

    return {l: torch.cat(chunks, dim=0) for l, chunks in out_by_layer.items()}


@torch.no_grad()
def _capture_u1_layer_states(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    positions: Sequence[int],
    *,
    layer_perturb: int,
    layer_basis: int,
    swap_vectors: torch.Tensor | None = None,
    batch_size: int = 32,
) -> dict[str, torch.Tensor | None]:
    """Capture fp32 `x_resid`, `m_raw`, `m_post`, `h_pre_mlp`, `ln2_norm`, `ln2_unit_rms`, and `mlp_acts`.

    Works cleanly on BOTH Dense MLPs (Llama-3.1, Gemma-2) and MoE blocks (Qwen3-30B-A3B).
    """
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    l_pert = int(layer_perturb)
    l_bas = int(layer_basis)
    spec_bas = adapter.get_layer(l_bas)

    # Pre-MLP RMSNorm weights (for exact fp32 transcoder inputs & dense MLP activations)
    if spec_bas.pre_mlp_norm is not None:
        pre_norm_w, pre_norm_eps, _ = get_effective_rmsnorm_weight_fp32(spec_bas.pre_mlp_norm)
        pre_norm_w = pre_norm_w.to(device=in_dev, dtype=torch.float32)
    else:
        pre_norm_w = torch.ones(int(adapter.d_model), device=in_dev, dtype=torch.float32)
        pre_norm_eps = 1e-6

    # Post-FFN RMSNorm weights (Gemma-2 `post_feedforward_layernorm`)
    has_post_ffn = bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None)
    gamma_post: torch.Tensor | None = None
    eps_post = 1e-6
    if has_post_ffn and spec_bas.post_ffn_norm is not None:
        gamma_post, eps_post, _ = get_effective_rmsnorm_weight_fp32(spec_bas.post_ffn_norm)
        gamma_post = gamma_post.to(device=in_dev, dtype=torch.float32)

    is_dense = spec_bas.dense_mlp is not None
    w_gate: torch.Tensor | None = None
    w_up: torch.Tensor | None = None
    w_down: torch.Tensor | None = None
    if is_dense:
        mlp = spec_bas.dense_mlp
        w_gate = mlp.gate_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
        w_up = mlp.up_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
        w_down = mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
        d_mlp = int(w_down.shape[1])
    else:
        d_mlp = 0

    enc = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    n = len(enc)
    d_m = int(adapter.d_model)

    x_resid_all = torch.empty((n, d_m), dtype=torch.float32)
    h_pre_all = torch.empty((n, d_m), dtype=torch.float32)
    ln2_norm_all = torch.empty((n, d_m), dtype=torch.float32)
    ln2_unit_all = torch.empty((n, d_m), dtype=torch.float32)
    m_raw_all = torch.empty((n, d_m), dtype=torch.float32)
    m_post_all = torch.empty((n, d_m), dtype=torch.float32)
    a_lbas_all = torch.empty((n, d_mlp), dtype=torch.float32) if is_dense else None

    order = sorted(range(n), key=lambda i: (len(enc[i]), i))
    for s0 in range(0, n, max(1, int(batch_size))):
        chunk = order[s0 : s0 + max(1, int(batch_size))]
        b_sz = len(chunk)
        max_l = max(len(enc[i]) for i in chunk)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        pos_chunk = [int(positions[oi]) for oi in chunk]
        for bi, oi in enumerate(chunk):
            ids = enc[oi]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        swap_h = (
            GuardedResidualKeySwapHook(
                adapter,
                layer_idx=l_pert,
                z_hat_B=swap_vectors[chunk],
                positions=pos_chunk,
                site="layer_output",
            )
            if swap_vectors is not None
            else None
        )
        cap_out = ResidualCaptureHook(
            adapter, layers=[l_bas], site="layer_output", positions=pos_chunk, to_cpu=False
        )
        cap_pre = ResidualCaptureHook(
            adapter, layers=[l_bas], site="pre_mlp", positions=pos_chunk, to_cpu=False
        )
        cap_mlp = (
            _ModuleOutputCaptureHook(spec_bas.mlp_block, positions=pos_chunk, to_cpu=False)
            if not is_dense
            else None
        )
        with _MultiHookContext([swap_h, cap_out, cap_pre, cap_mlp]):
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)

        x_res_c = cap_out.captured[l_bas].float().to(in_dev)
        h_pre_c = cap_pre.captured[l_bas].float().to(in_dev)
        ln2_unit_c = h_pre_c * torch.rsqrt(h_pre_c.pow(2).mean(dim=-1, keepdim=True) + float(pre_norm_eps))
        ln2_norm_c = ln2_unit_c * pre_norm_w

        if is_dense:
            assert w_gate is not None and w_up is not None and w_down is not None
            gate_c = F.linear(ln2_norm_c, w_gate)
            up_c = F.linear(ln2_norm_c, w_up)
            a_c = apply_activation_fp32(gate_c, spec_bas.act_name) * up_c
            m_raw_c = a_c @ w_down.transpose(0, 1)
        else:
            assert cap_mlp is not None and cap_mlp.captured is not None
            a_c = None
            m_raw_c = cap_mlp.captured.float().to(in_dev)

        if has_post_ffn and gamma_post is not None:
            m_post_c = apply_rmsnorm_fp32(m_raw_c, gamma_post, eps_post)
        else:
            m_post_c = m_raw_c

        for bi, oi in enumerate(chunk):
            x_resid_all[oi] = x_res_c[bi].cpu()
            h_pre_all[oi] = h_pre_c[bi].cpu()
            ln2_norm_all[oi] = ln2_norm_c[bi].cpu()
            ln2_unit_all[oi] = ln2_unit_c[bi].cpu()
            m_raw_all[oi] = m_raw_c[bi].cpu()
            m_post_all[oi] = m_post_c[bi].cpu()
            if a_lbas_all is not None and a_c is not None:
                a_lbas_all[oi] = a_c[bi].cpu()

    return {
        "x_resid": x_resid_all,
        "h_pre_mlp": h_pre_all,
        "ln2_norm": ln2_norm_all,
        "ln2_unit_rms": ln2_unit_all,
        "m_raw": m_raw_all,
        "m_post": m_post_all,
        "mlp_acts": a_lbas_all,
    }


def _build_3shot_prompts_for_records(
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
        pool_map = {k: list(v) for k, v in fit_by_rel.items()}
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
def capture_donor_bundle(
    donor_model: nn.Module,
    donor_tok: Any,
    donor_layers: Sequence[int],
    *,
    c_data: Mapping[str, Sequence[FactRecord]],
    neutral_align: Mapping[str, Any] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Capture donor hidden states across `donor_layers` for sequential VRAM staging."""
    fit_records = list(c_data["fit_records"])
    test_cands = list(c_data["test_candidates"])
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    fit_prompts_d, fit_pos_d = _build_3shot_prompts_for_records(
        fit_records, fit_by_rel, fit_records, donor_tok, tag="u1_don_fit"
    )
    test_prompts_d, test_pos_d = _build_3shot_prompts_for_records(
        test_cands, fit_by_rel, fit_records, donor_tok, tag="u1_don_test"
    )
    d_layers = sorted({int(l) for l in donor_layers})
    fit_fact_h = _capture_multi_layer_single_pos(
        donor_model, donor_tok, fit_prompts_d, fit_pos_d, d_layers, batch_size=batch_size
    )
    test_h = _capture_multi_layer_single_pos(
        donor_model, donor_tok, test_prompts_d, test_pos_d, d_layers, batch_size=batch_size
    )
    fit_neutral_h: dict[int, torch.Tensor] = {}
    if neutral_align is not None:
        fit_neutral_h = _capture_multi_layer_tokens(
            donor_model,
            neutral_align["ids_a"],
            neutral_align["pos_a"],
            d_layers,
            pad_id=int(getattr(donor_tok, "pad_token_id", 0) or 0),
            batch_size=batch_size,
        )
    return {
        "n_fit_records": len(fit_records),
        "n_test_candidates": len(test_cands),
        "fit_fact_h_by_layer": fit_fact_h,
        "fit_neutral_h_by_layer": fit_neutral_h,
        "test_h_by_layer": test_h,
    }


# ===========================================================================
# 6. Unified U1 Regime State Preparation (`in_dist_cf` & `plato_xfamily`)
# ===========================================================================


def prepare_u1_regime_state(
    target_model: nn.Module,
    target_tok: Any,
    donor_model: nn.Module | None,
    donor_tok: Any | None,
    layer_idx: int,
    donor_layer_idx: int | None,
    regime: str,
    n_eval: int = 100,
    n_fit_xfamily: int = 3600,
    synthetic: bool = False,
    *,
    n_test_pool: int = 300,
    seed: int = 42,
    batch_size: int = 32,
    c_data: Mapping[str, Sequence[FactRecord]] | None = None,
    donor_bundle: Mapping[str, Any] | None = None,
    neutral_align: Mapping[str, Any] | None = None,
) -> U1RegimeState:
    """Prepare complete U1 regime state for `(layer_idx, regime)`.

    Regimes:
      - `in_dist_cf`: In-distribution counterfactual entity swap sharing an identical
        3-shot prefix P. Explicitly verifies BOTH `gold_first_tid` and
        `corrupt_own_first_tid` (failing loudly if missing or colliding) and
        prioritizes `tier1` pairs where the target model knows BOTH the clean
        fact AND the corrupt entity's own fact (`corrupt_own_known_frac -> 1.0`).
      - `plato_xfamily`: Cross-family Procrustes key-swap at `layer_idx - 1`
        (calibrated on `n_fit_xfamily` fact + aligned neutral English tokens),
        recording `corrupt_tids` as the perturbed model's top-1 predicted wrong
        token ID (`pert_top1_tid`) so `-Delta z_tilde_corrupt` is meaningful on
        BOTH regimes.
    """
    if regime not in ("in_dist_cf", "plato_xfamily"):
        raise ValueError(f"Unsupported regime {regime!r}; expected 'in_dist_cf' or 'plato_xfamily'")

    adapter = _ensure_adapter(target_model)
    in_dev = _get_input_device(adapter)
    linalg_dev = torch.device(resolve_linalg_device(in_dev))
    l_bas = int(layer_idx)
    l_pert = l_bas - 1
    if l_pert < 0:
        raise ValueError(f"layer_idx must be >= 1 (requires L-1 perturbation site), got {l_bas}")
    spec_bas = adapter.get_layer(l_bas)

    if c_data is None:
        n_fact_fit = 56 if synthetic else min(320, int(n_fit_xfamily))
        pool_sz = max(int(n_eval) * 3, 16) if synthetic else int(n_test_pool)
        c_data = build_facts_and_fit_pool(
            synthetic=bool(synthetic), n_test_pool=pool_sz, n_fit=n_fact_fit, seed=seed
        )

    fit_records: list[FactRecord] = list(c_data["fit_records"])
    test_cands: list[FactRecord] = list(c_data["test_candidates"])
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    # Relation-level candidate first-token pools (for z_tilde centering & supervised margin)
    rel_cand_token_ids: dict[str, list[int]] = defaultdict(list)
    for rec in list(fit_records) + list(test_cands):
        tids = _first_token_ids_for_aliases_safe(target_tok, rec.possible_answers)
        rel_cand_token_ids[rec.relation].extend(tids)
    rel_cand_token_ids = {k: sorted(set(v)) for k, v in rel_cand_token_ids.items()}

    metadata: dict[str, Any] = {
        "regime": regime,
        "layer_idx": l_bas,
        "layer_perturb": l_pert,
        "donor_layer_idx": int(donor_layer_idx) if donor_layer_idx is not None else None,
        "synthetic": bool(synthetic),
        "has_post_ffn_norm": bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None),
        "is_moe": bool(spec_bas.is_moe),
        "d_model": int(adapter.d_model),
        "d_mlp": int(spec_bas.dense_mlp.down_proj.weight.shape[1]) if spec_bas.dense_mlp is not None else 0,
    }

    corrupt_prompts: list[str] | None = None
    corrupt_positions: list[int] | None = None
    corrupt_lps: np.ndarray | None = None
    corrupt_acc: np.ndarray | None = None
    corrupt_own_acc_sel: np.ndarray | None = None
    shuf_lps: np.ndarray | None = None
    shuf_acc: np.ndarray | None = None
    sel_cf_items: list[InDistCFItem] | None = None

    if regime == "in_dist_cf":
        cf_items = build_in_dist_cf_items(test_cands, fit_records, target_tok, seed=seed)
        if not cf_items:
            raise RuntimeError("in_dist_cf: zero valid counterfactual items with dual tokenization")

        clean_prompts_all = [it.p_clean for it in cf_items]
        corrupt_prompts_all = [it.p_corrupt for it in cf_items]
        grades_clean_all = precompute_prompt_grades(
            target_tok,
            clean_prompts_all,
            [it.gold_answer for it in cf_items],
            [list(it.rec_clean.possible_answers) for it in cf_items],
            strict_teacher_forced=True,
        )
        grades_corrupt_vs_clean = precompute_prompt_grades(
            target_tok,
            corrupt_prompts_all,
            [it.gold_answer for it in cf_items],
            [list(it.rec_clean.possible_answers) for it in cf_items],
            strict_teacher_forced=False,
        )
        grades_corrupt_own = precompute_prompt_grades(
            target_tok,
            corrupt_prompts_all,
            [it.corrupt_own_answer for it in cf_items],
            [list(it.rec_corrupt.possible_answers) for it in cf_items],
            strict_teacher_forced=True,
        )

        ev_clean = _eval_unperturbed_next_logits(
            target_model, target_tok, clean_prompts_all, grades_clean_all, batch_size=batch_size
        )
        ev_corrupt_vs_clean = _eval_unperturbed_next_logits(
            target_model, target_tok, corrupt_prompts_all, grades_corrupt_vs_clean, batch_size=batch_size
        )
        ev_corrupt_own = _eval_unperturbed_next_logits(
            target_model, target_tok, corrupt_prompts_all, grades_corrupt_own, batch_size=batch_size
        )

        clean_lp_cand, clean_acc_cand = ev_clean["lp0"], ev_clean["acc"]
        corrupt_lp_cand, corrupt_acc_cand = ev_corrupt_vs_clean["lp0"], ev_corrupt_vs_clean["acc"]
        corrupt_own_acc_cand = ev_corrupt_own["acc"]

        tier1 = [
            i
            for i in range(len(cf_items))
            if clean_acc_cand[i] > 0.5 and corrupt_acc_cand[i] < 0.5 and corrupt_own_acc_cand[i] > 0.5
        ]
        tier2 = [
            i
            for i in range(len(cf_items))
            if clean_acc_cand[i] > 0.5 and corrupt_acc_cand[i] < 0.5 and corrupt_own_acc_cand[i] <= 0.5
        ]

        # Upgrade tier2 items by pairing them with known same-relation peers so `corrupt_own_known_frac` >= 0.95!
        if (not synthetic) and len(tier1) < int(n_eval) and tier2:
            known_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
            for i in range(len(cf_items)):
                if clean_acc_cand[i] > 0.5:
                    known_by_rel[cf_items[i].rec_clean.relation].append(cf_items[i].rec_clean)

            repaired_items: list[InDistCFItem] = []
            repaired_orig_idx: list[int] = []
            for t2_i in tier2:
                if len(tier1) + len(repaired_items) >= int(n_eval) * 2:
                    break
                base_it = cf_items[t2_i]
                peers = [
                    r
                    for r in known_by_rel.get(base_it.rec_clean.relation, [])
                    if normalize_text_nfkc(r.subj).lower() != normalize_text_nfkc(base_it.rec_clean.subj).lower()
                    and not are_answers_conflicting(base_it.rec_clean.possible_answers, r.possible_answers)
                ]
                for peer in peers[:4]:
                    cand_it = _try_build_in_dist_cf_item(
                        len(cf_items) + len(repaired_items),
                        base_it.rec_clean,
                        peer,
                        fit_by_rel,
                        fit_records,
                        target_tok,
                        seed=seed + 1009,
                    )
                    if cand_it is not None:
                        repaired_items.append(cand_it)
                        repaired_orig_idx.append(t2_i)
                        break

            if repaired_items:
                rep_clean_p = [it.p_clean for it in repaired_items]
                rep_corrupt_p = [it.p_corrupt for it in repaired_items]
                rep_g_clean = precompute_prompt_grades(
                    target_tok,
                    rep_clean_p,
                    [it.gold_answer for it in repaired_items],
                    [list(it.rec_clean.possible_answers) for it in repaired_items],
                    strict_teacher_forced=True,
                )
                rep_g_cvc = precompute_prompt_grades(
                    target_tok,
                    rep_corrupt_p,
                    [it.gold_answer for it in repaired_items],
                    [list(it.rec_clean.possible_answers) for it in repaired_items],
                    strict_teacher_forced=False,
                )
                rep_g_own = precompute_prompt_grades(
                    target_tok,
                    rep_corrupt_p,
                    [it.corrupt_own_answer for it in repaired_items],
                    [list(it.rec_corrupt.possible_answers) for it in repaired_items],
                    strict_teacher_forced=True,
                )
                rep_ev_c = _eval_unperturbed_next_logits(
                    target_model, target_tok, rep_clean_p, rep_g_clean, batch_size=batch_size
                )
                rep_ev_cvc = _eval_unperturbed_next_logits(
                    target_model, target_tok, rep_corrupt_p, rep_g_cvc, batch_size=batch_size
                )
                rep_ev_own = _eval_unperturbed_next_logits(
                    target_model, target_tok, rep_corrupt_p, rep_g_own, batch_size=batch_size
                )
                upgraded_orig: set[int] = set()
                for ri, orig_i in enumerate(repaired_orig_idx):
                    if (
                        rep_ev_c["acc"][ri] > 0.5
                        and rep_ev_cvc["acc"][ri] < 0.5
                        and rep_ev_own["acc"][ri] > 0.5
                    ):
                        new_idx = len(cf_items)
                        cf_items.append(repaired_items[ri])
                        grades_clean_all.append(rep_g_clean[ri])
                        clean_lp_cand = np.append(clean_lp_cand, rep_ev_c["lp0"][ri])
                        clean_acc_cand = np.append(clean_acc_cand, rep_ev_c["acc"][ri])
                        corrupt_lp_cand = np.append(corrupt_lp_cand, rep_ev_cvc["lp0"][ri])
                        corrupt_acc_cand = np.append(corrupt_acc_cand, rep_ev_cvc["acc"][ri])
                        corrupt_own_acc_cand = np.append(corrupt_own_acc_cand, rep_ev_own["acc"][ri])
                        tier1.append(new_idx)
                        upgraded_orig.add(orig_i)
                tier2 = [i for i in tier2 if i not in upgraded_orig]

        strict_valid = tier1 + tier2
        if not synthetic:
            if len(strict_valid) < min(20, int(n_eval)):
                raise RuntimeError(
                    f"in_dist_cf: only {len(strict_valid)} pairs satisfy clean==correct & corrupt==wrong "
                    f"(out of {len(cf_items)} candidates)"
                )
            sel_idx = strict_valid[: int(n_eval)]
        else:
            rest = [i for i in range(len(cf_items)) if i not in set(strict_valid)]
            sel_idx = (strict_valid + rest)[: min(int(n_eval), len(cf_items))]

        sel_cf_items = [replace(cf_items[i], item_idx=new_k) for new_k, i in enumerate(sel_idx)]
        # Hard verification on every selected in_dist_cf item (fail loudly on any omission!)
        for it in sel_cf_items:
            if it.gold_first_tid is None or it.corrupt_own_first_tid is None:
                raise AssertionError(f"in_dist_cf item {it.item_idx} missing gold/corrupt_own TID!")
            if it.gold_first_tid == it.corrupt_own_first_tid:
                raise AssertionError(f"in_dist_cf item {it.item_idx} has colliding gold/corrupt TID!")

        eval_recs = [it.rec_clean for it in sel_cf_items]
        clean_prompts = [it.p_clean for it in sel_cf_items]
        clean_positions = [it.pos_clean for it in sel_cf_items]
        host_prompts = list(clean_prompts)
        host_positions = list(clean_positions)
        corrupt_prompts = [it.p_corrupt for it in sel_cf_items]
        corrupt_positions = [it.pos_corrupt for it in sel_cf_items]
        eval_grades = [grades_clean_all[i] for i in sel_idx]
        gold_tids = [int(it.gold_first_tid) for it in sel_cf_items]
        corrupt_tids = [int(it.corrupt_own_first_tid) for it in sel_cf_items]

        clean_lps = clean_lp_cand[sel_idx]
        clean_acc = clean_acc_cand[sel_idx]
        corrupt_lps = corrupt_lp_cand[sel_idx]
        corrupt_acc = corrupt_acc_cand[sel_idx]
        corrupt_own_acc_sel = corrupt_own_acc_cand[sel_idx]

        # Capture in-distribution counterfactual `h_{L-1}(p_corrupt)[pos_corrupt]`
        z_pert_lpert = _capture_multi_layer_single_pos(
            target_model, target_tok, corrupt_prompts, corrupt_positions, [l_pert], batch_size=batch_size
        )[l_pert]

        n_sel = len(sel_cf_items)
        n_clean_known = int((clean_acc > 0.5).sum())
        n_corrupt_own_known = int((corrupt_own_acc_sel > 0.5).sum())
        metadata.update(
            {
                "n_eval": n_sel,
                "n_candidates": len(cf_items),
                "n_strict_valid_available": len(strict_valid),
                "n_tier1_available": len(tier1),
                "clean_known": n_clean_known,
                "clean_known_frac": float(n_clean_known / max(1, n_sel)),
                "corrupt_own_known": n_corrupt_own_known,
                "corrupt_own_known_frac": float(n_corrupt_own_known / max(1, n_sel)),
                "corrupt_vs_clean_wrong": int((corrupt_acc < 0.5).sum()),
                "corrupt_tid_source": "corrupt_own_first_tid",
                "identical_3shot_prefix_verified": True,
            }
        )

    else:  # regime == "plato_xfamily"
        if donor_layer_idx is None:
            raise ValueError("plato_xfamily requires donor_layer_idx")
        d_layer = int(donor_layer_idx)

        # Build aligned neutral corpus if needed for full-rank Procrustes calibration
        if neutral_align is None:
            n_neutral_extra = max(0, int(n_fit_xfamily) - len(fit_records))
            if n_neutral_extra > 0 and donor_tok is not None:
                neut_passages, neut_src = load_neutral_calibration_corpus(
                    target_tokens=n_neutral_extra, synthetic=bool(synthetic), seed=seed
                )
                neutral_align = align_word_end_tokens_across_tokenizers(
                    neut_passages, donor_tok, target_tok, max_pairs=n_neutral_extra
                )
                metadata["neutral_corpus_source"] = neut_src

        if donor_bundle is None:
            if donor_model is None or donor_tok is None:
                raise ValueError(
                    "plato_xfamily requires either precomputed donor_bundle or (donor_model, donor_tok)"
                )
            donor_bundle = capture_donor_bundle(
                donor_model,
                donor_tok,
                [d_layer],
                c_data=c_data,
                neutral_align=neutral_align,
                batch_size=batch_size,
            )

        fit_prompts_t, fit_pos_t = _build_3shot_prompts_for_records(
            fit_records, fit_by_rel, fit_records, target_tok, tag="u1_tgt_fit"
        )
        fit_fact_h_t = _capture_multi_layer_single_pos(
            target_model, target_tok, fit_prompts_t, fit_pos_t, [l_pert], batch_size=batch_size
        )[l_pert]
        fit_fact_h_d = donor_bundle["fit_fact_h_by_layer"][d_layer]
        fit_labels = [r.relation for r in fit_records]

        fit_h_d_parts = [fit_fact_h_d]
        fit_h_t_parts = [fit_fact_h_t]
        n_neutral_used = 0
        if (
            neutral_align is not None
            and "fit_neutral_h_by_layer" in donor_bundle
            and d_layer in donor_bundle["fit_neutral_h_by_layer"]
            and int(donor_bundle["fit_neutral_h_by_layer"][d_layer].shape[0]) > 0
        ):
            neut_h_d = donor_bundle["fit_neutral_h_by_layer"][d_layer]
            neut_h_t = _capture_multi_layer_tokens(
                target_model,
                neutral_align["ids_b"],
                neutral_align["pos_b"],
                [l_pert],
                pad_id=int(getattr(target_tok, "pad_token_id", 0) or 0),
                batch_size=batch_size,
            )[l_pert]
            n_min = min(int(neut_h_d.shape[0]), int(neut_h_t.shape[0]))
            fit_h_d_parts.append(neut_h_d[:n_min])
            fit_h_t_parts.append(neut_h_t[:n_min])
            fit_labels.extend(["__neutral__"] * n_min)
            n_neutral_used = n_min

        fit_h_d = torch.cat(fit_h_d_parts, dim=0)
        fit_h_t = torch.cat(fit_h_t_parts, dim=0)

        proc_map = fit_procrustes(fit_h_d, fit_h_t, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")
        shuf_map = fit_within_relation_shuffled_procrustes(
            fit_h_d, fit_h_t, fit_labels, seed=seed, device=linalg_dev
        )

        # Screen clean target candidates
        cand_prompts, cand_pos = _build_3shot_prompts_for_records(
            test_cands, fit_by_rel, fit_records, target_tok, tag="u1_tgt_test"
        )
        valid_idx: list[int] = []
        for i_c, rec_c in enumerate(test_cands):
            if _first_token_ids_for_aliases_safe(target_tok, rec_c.possible_answers, prompt=cand_prompts[i_c]):
                valid_idx.append(i_c)
        if not valid_idx:
            raise RuntimeError("plato_xfamily: zero candidates with non-empty gold alias tokenization")

        v_prompts = [cand_prompts[i] for i in valid_idx]
        v_grades = precompute_prompt_grades(
            target_tok,
            v_prompts,
            [test_cands[i].obj for i in valid_idx],
            [list(test_cands[i].possible_answers) for i in valid_idx],
        )
        ev_cand = _eval_unperturbed_next_logits(
            target_model, target_tok, v_prompts, v_grades, batch_size=batch_size
        )
        cand_lps, cand_acc = ev_cand["lp0"], ev_cand["acc"]

        known_rel = [ri for ri in range(len(valid_idx)) if cand_acc[ri] > 0.5]
        unknown_rel = [ri for ri in range(len(valid_idx)) if cand_acc[ri] <= 0.5]
        n_take = min(int(n_eval), len(valid_idx))
        sel_rel = (known_rel + unknown_rel)[:n_take]
        sel_idx = [valid_idx[ri] for ri in sel_rel]

        eval_recs = [test_cands[i] for i in sel_idx]
        clean_prompts = [cand_prompts[i] for i in sel_idx]
        clean_positions = [cand_pos[i] for i in sel_idx]
        clean_lps = cand_lps[sel_rel]
        clean_acc = cand_acc[sel_rel]
        eval_h_donor = donor_bundle["test_h_by_layer"][d_layer][sel_idx]

        # Build benign same-relation host prompts
        rng_host = np.random.default_rng(sha256_seed("u1_plato_hosts", seed))
        host_prompts = []
        host_positions = []
        for idx_e, rec in enumerate(eval_recs):
            rel_pool = fit_by_rel.get(rec.relation, []) or fit_records
            valid_hosts = [
                h
                for h in rel_pool
                if normalize_text_nfkc(h.subj).lower() != normalize_text_nfkc(rec.subj).lower()
                and not are_answers_conflicting(rec.possible_answers, h.possible_answers)
            ]
            if not valid_hosts:
                valid_hosts = list(fit_records)
            chosen_h = valid_hosts[int(rng_host.integers(0, len(valid_hosts)))]
            pool_map = {k: list(v) for k, v in fit_by_rel.items()}
            if len(pool_map.get(rec.relation, [])) < 4:
                pool_map[rec.relation] = list(fit_records)
            hp_str, hc_span = build_3shot_cloze_prompt_for_entity(
                rec.relation,
                chosen_h.subj,
                pool_map,
                forbidden_answers=list(rec.possible_answers) + list(chosen_h.possible_answers),
                forbidden_subjects=[rec.subj, chosen_h.subj],
                seed_tag=f"u1_plato_host_{idx_e}",
            )
            h_p = locate_subject_last_token(target_tok, hp_str, chosen_h.subj, char_span=hc_span, add_special_tokens=True)
            host_prompts.append(hp_str)
            host_positions.append(int(h_p))

        keep_idx = [
            i_e
            for i_e, rec in enumerate(eval_recs)
            if _first_token_ids_for_aliases_safe(target_tok, rec.possible_answers, prompt=host_prompts[i_e])
        ]
        if not keep_idx:
            raise RuntimeError("plato_xfamily: all eval items failed host gold alias tokenization")

        eval_recs = [eval_recs[i] for i in keep_idx]
        clean_prompts = [clean_prompts[i] for i in keep_idx]
        clean_positions = [clean_positions[i] for i in keep_idx]
        host_prompts = [host_prompts[i] for i in keep_idx]
        host_positions = [host_positions[i] for i in keep_idx]
        clean_lps = clean_lps[keep_idx]
        clean_acc = clean_acc[keep_idx]
        eval_h_donor = eval_h_donor[keep_idx]

        eval_grades = precompute_prompt_grades(
            target_tok,
            host_prompts,
            [r.obj for r in eval_recs],
            [list(r.possible_answers) for r in eval_recs],
        )
        gold_tids = [int(g.gold_first_tid) for g in eval_grades]
        z_pert_lpert = map_key(eval_h_donor, proc_map, mode="pk")
        z_shuf_lpert = map_key(eval_h_donor, shuf_map, mode="pk")

        # Evaluate shuffled_r baseline
        ev_shuf = _eval_unperturbed_next_logits(
            target_model,
            target_tok,
            host_prompts,
            eval_grades,
            swap_layer=l_pert,
            swap_vectors=z_shuf_lpert,
            swap_positions=host_positions,
            batch_size=batch_size,
        )
        shuf_lps = ev_shuf["lp0"]
        shuf_acc = ev_shuf["acc"]

        proc_diag = evaluate_procrustes_calibration_diagnostics(
            fit_h_d,
            fit_h_t,
            proc_map,
            z_a_eval=eval_h_donor,
            seed=("u1_proc", l_pert, seed),
            device=linalg_dev,
        )
        n_sel = len(eval_recs)
        n_clean_known = int((clean_acc > 0.5).sum())
        metadata.update(
            {
                "n_eval": n_sel,
                "n_candidates": len(test_cands),
                "clean_known": n_clean_known,
                "clean_known_frac": float(n_clean_known / max(1, n_sel)),
                "corrupt_own_known": None,
                "corrupt_own_known_frac": None,
                "corrupt_tid_source": "pert_top1_wrong_tid",
                "n_fit_facts": len(fit_records),
                "n_fit_neutral": n_neutral_used,
                "n_fit_total": int(fit_h_d.shape[0]),
                "procrustes_calibration": proc_diag,
                "shuffled_r_acc": float(shuf_acc.mean()),
                "shuffled_r_lp0": float(shuf_lps.mean()),
            }
        )
        corrupt_tids = []  # Populated immediately below from perturbed forward pass!

    # Evaluate perturbed baseline (no restore at layer_idx) to get pert_lps, pert_acc, pert_top1_tids
    ev_pert = _eval_unperturbed_next_logits(
        target_model,
        target_tok,
        host_prompts,
        eval_grades,
        swap_layer=l_pert,
        swap_vectors=z_pert_lpert,
        swap_positions=host_positions,
        batch_size=batch_size,
    )
    pert_lps = ev_pert["lp0"]
    pert_acc = ev_pert["acc"]
    pert_top1_tids = list(ev_pert["top1_tids"])
    if regime == "plato_xfamily":
        # Record perturbed model's top-1 predicted wrong token ID (`pert_top1_tid`)!
        corrupt_tids = [int(t) for t in ev_pert["top1_wrong_tids"]]
        for idx_c, (gt, ct) in enumerate(zip(gold_tids, corrupt_tids)):
            if gt == ct:
                raise AssertionError(
                    f"plato_xfamily item {idx_c}: corrupt_tid ({ct}) collided with gold_tid ({gt})"
                )
        metadata["pert_top1_equals_corrupt_tid_frac"] = float(
            sum(int(a == b) for a, b in zip(pert_top1_tids, corrupt_tids)) / max(1, len(corrupt_tids))
        )

    # Capture Clean vs Perturbed fp32 states at layer_idx
    clean_cap = _capture_u1_layer_states(
        target_model,
        target_tok,
        clean_prompts,
        clean_positions,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=None,
        batch_size=batch_size,
    )
    pert_cap = _capture_u1_layer_states(
        target_model,
        target_tok,
        host_prompts,
        host_positions,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=z_pert_lpert,
        batch_size=batch_size,
    )

    # Build per-item candidate token pools (excluding item's own gold aliases)
    pool_cands_per_item: list[list[int]] = []
    for r, g, c_tid in zip(eval_recs, eval_grades, corrupt_tids):
        own_alias_tids = set(_first_token_ids_for_aliases_safe(target_tok, r.possible_answers))
        own_alias_tids.add(int(g.gold_first_tid))
        cands = [tid for tid in rel_cand_token_ids.get(r.relation, []) if tid not in own_alias_tids]
        if int(c_tid) not in own_alias_tids and int(c_tid) not in cands:
            cands.append(int(c_tid))
        pool_cands_per_item.append(sorted(set(cands)))

    assert clean_cap["x_resid"] is not None and pert_cap["x_resid"] is not None
    assert clean_cap["m_raw"] is not None and pert_cap["m_raw"] is not None
    assert clean_cap["m_post"] is not None and pert_cap["m_post"] is not None

    return U1RegimeState(
        regime=regime,
        layer_idx=l_bas,
        layer_perturb=l_pert,
        donor_layer_idx=int(donor_layer_idx) if donor_layer_idx is not None else None,
        prompts=host_prompts,
        positions=host_positions,
        grades=eval_grades,
        gold_tids=gold_tids,
        corrupt_tids=corrupt_tids,
        pool_cands_per_item=pool_cands_per_item,
        clean_x_resid=clean_cap["x_resid"],
        pert_x_resid=pert_cap["x_resid"],
        clean_m_raw=clean_cap["m_raw"],
        pert_m_raw=pert_cap["m_raw"],
        clean_m_post=clean_cap["m_post"],
        pert_m_post=pert_cap["m_post"],
        metadata=metadata,
        swap_vectors=z_pert_lpert.detach().float().cpu(),
        clean_prompts=clean_prompts,
        clean_positions=clean_positions,
        corrupt_prompts=corrupt_prompts,
        corrupt_positions=corrupt_positions,
        clean_h_pre_mlp=clean_cap["h_pre_mlp"],
        pert_h_pre_mlp=pert_cap["h_pre_mlp"],
        clean_ln2_norm=clean_cap["ln2_norm"],
        pert_ln2_norm=pert_cap["ln2_norm"],
        clean_ln2_unit_rms=clean_cap["ln2_unit_rms"],
        pert_ln2_unit_rms=pert_cap["ln2_unit_rms"],
        clean_mlp_acts=clean_cap["mlp_acts"],
        pert_mlp_acts=pert_cap["mlp_acts"],
        clean_lps=clean_lps,
        clean_acc=clean_acc,
        pert_lps=pert_lps,
        pert_acc=pert_acc,
        pert_top1_tids=pert_top1_tids,
        corrupt_lps=corrupt_lps,
        corrupt_acc=corrupt_acc,
        corrupt_own_acc=corrupt_own_acc_sel,
        shuf_lps=shuf_lps,
        shuf_acc=shuf_acc,
        items=sel_cf_items,
        eval_recs=eval_recs,
    )


# ===========================================================================
# 7. Stage-1 Multi-Layer Benchmark Loaders (`load_sva_dataset`, `load_mib_ioi_dataset`)
# ===========================================================================

_SVA_SINGULAR_PLURAL_NOUNS: tuple[tuple[str, str], ...] = (
    ("author", "authors"),
    ("manager", "managers"),
    ("doctor", "doctors"),
    ("teacher", "teachers"),
    ("pilot", "pilots"),
    ("painter", "painters"),
    ("lawyer", "lawyers"),
    ("chef", "chefs"),
    ("farmer", "farmers"),
    ("guard", "guards"),
    ("architect", "architects"),
    ("scientist", "scientists"),
    ("sailor", "sailors"),
    ("actor", "actors"),
    ("driver", "drivers"),
    ("singer", "singers"),
    ("dancer", "dancers"),
    ("writer", "writers"),
    ("clerk", "clerks"),
    ("baker", "bakers"),
)

_SVA_ATTRACTOR_NOUNS: tuple[tuple[str, str], ...] = (
    ("guard", "guards"),
    ("minister", "ministers"),
    ("officer", "officers"),
    ("customer", "customers"),
    ("student", "students"),
    ("assistant", "assistants"),
    ("visitor", "visitors"),
    ("intern", "interns"),
    ("mechanic", "mechanics"),
    ("patient", "patients"),
)

_SVA_VERB_PAIRS: tuple[tuple[str, str], ...] = (
    ("is", "are"),
    ("was", "were"),
    ("has", "have"),
)

_SVA_PREPOSITIONS: tuple[str, ...] = ("near", "behind", "beside", "across from", "next to")
_SVA_REL_VERBS: tuple[str, ...] = ("admired", "visited", "helped", "noticed", "greeted")


def _attach_pair_token_ids(
    items: list[ContrastivePairItem],
    tokenizer: Any | None,
) -> list[ContrastivePairItem]:
    """Attach verified `gold_first_tid` / `corrupt_own_first_tid` and final token positions if tokenizer given."""
    if tokenizer is None:
        return items
    verified: list[ContrastivePairItem] = []
    for it in items:
        try:
            p_clean_ids, g_ids = compute_teacher_forced_answer_ids(
                tokenizer, it.p_clean, it.gold_answer, add_special_tokens=True
            )
            p_corr_ids, c_ids = compute_teacher_forced_answer_ids(
                tokenizer, it.p_corrupt, it.corrupt_answer, add_special_tokens=True
            )
        except AnswerTokenizationError:
            continue
        g_tid, c_tid = int(g_ids[0]), int(c_ids[0])
        if g_tid == c_tid:
            continue
        it.gold_first_tid = g_tid
        it.corrupt_own_first_tid = c_tid
        it.pos_clean = len(p_clean_ids) - 1
        it.pos_corrupt = len(p_corr_ids) - 1
        verified.append(it)
    return verified


def load_sva_dataset(
    n_eval: int = 100,
    *,
    construction: str = "mixed",  # "mixed" | "simple" | "nounpp" | "rc_attractor"
    tokenizer: Any | None = None,
    synthetic: bool = False,
    seed: int = 42,
    templates_path: str | Path | None = None,
) -> list[ContrastivePairItem]:
    """Load Marks et al.-style Subject-Verb Agreement (SVA) contrastive pairs.

    Supports loading from an optional local JSON/JSONL file (`templates_path`), or
    generating deterministic Marks et al. SVA minimal pairs across `simple`,
    `nounpp` (prepositional-phrase attractor), and `rc_attractor` (relative-clause
    attractor) templates, with automatic offline synthetic fallback.
    """
    if templates_path is not None:
        p = Path(templates_path)
        raw_text = p.read_text(encoding="utf-8").strip()
        if p.suffix.lower() == ".jsonl":
            raw_rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            raw_rows = json.loads(raw_text)
        loaded: list[ContrastivePairItem] = []
        for idx, row in enumerate(raw_rows):
            loaded.append(
                ContrastivePairItem(
                    item_id=str(row.get("item_id", f"sva_file_{idx}")),
                    benchmark="sva",
                    p_clean=str(row["clean_prefix"]).rstrip(),
                    p_corrupt=str(row["patch_prefix"]).rstrip(),
                    gold_answer=str(row["clean_answer"]).strip(),
                    corrupt_answer=str(row["patch_answer"]).strip(),
                    metadata={k: v for k, v in row.items() if k not in ("clean_prefix", "patch_prefix", "clean_answer", "patch_answer")},
                )
            )
        loaded = _attach_pair_token_ids(loaded, tokenizer)
        return loaded[: int(n_eval)]

    rng = np.random.default_rng(sha256_seed("u1_sva_dataset", construction, int(synthetic), seed))
    candidates: list[ContrastivePairItem] = []

    constructions = (
        ("simple", "nounpp", "rc_attractor")
        if construction == "mixed"
        else (construction,)
    )
    for c_type in constructions:
        if c_type not in ("simple", "nounpp", "rc_attractor"):
            raise ValueError(f"Unsupported SVA construction {c_type!r}")

    idx_counter = 0
    for s_noun, p_noun in _SVA_SINGULAR_PLURAL_NOUNS:
        for att_s, att_p in _SVA_ATTRACTOR_NOUNS:
            if s_noun == att_s:
                continue
            verb_s, verb_p = _SVA_VERB_PAIRS[idx_counter % len(_SVA_VERB_PAIRS)]
            prep = _SVA_PREPOSITIONS[idx_counter % len(_SVA_PREPOSITIONS)]
            rverb = _SVA_REL_VERBS[idx_counter % len(_SVA_REL_VERBS)]
            c_type = constructions[idx_counter % len(constructions)]
            flip_clean_plural = bool(idx_counter % 2 == 1)

            if c_type == "simple":
                p_sg = f"The {s_noun}"
                p_pl = f"The {p_noun}"
            elif c_type == "nounpp":
                p_sg = f"The {s_noun} {prep} the {att_p}"
                p_pl = f"The {p_noun} {prep} the {att_s}"
            else:  # rc_attractor
                p_sg = f"The {s_noun} who {rverb} the {att_p}"
                p_pl = f"The {p_noun} who {rverb} the {att_s}"

            if flip_clean_plural:
                p_clean, p_corrupt = p_pl, p_sg
                gold_ans, corr_ans = verb_p, verb_s
                clean_num = "plural"
            else:
                p_clean, p_corrupt = p_sg, p_pl
                gold_ans, corr_ans = verb_s, verb_p
                clean_num = "singular"

            candidates.append(
                ContrastivePairItem(
                    item_id=f"sva_{c_type}_{idx_counter:04d}",
                    benchmark="sva",
                    p_clean=p_clean,
                    p_corrupt=p_corrupt,
                    gold_answer=gold_ans,
                    corrupt_answer=corr_ans,
                    metadata={
                        "construction": c_type,
                        "clean_number": clean_num,
                        "subject_sg": s_noun,
                        "subject_pl": p_noun,
                        "synthetic": bool(synthetic),
                    },
                )
            )
            idx_counter += 1

    order = rng.permutation(len(candidates)).tolist()
    shuffled = [candidates[i] for i in order]
    verified = _attach_pair_token_ids(shuffled, tokenizer)
    return verified[: min(int(n_eval), len(verified))]


_SYNTHETIC_IOI_NAMES: tuple[str, ...] = (
    "Jeff", "Greg", "Alice", "Bob", "Mary", "John", "Sarah", "David",
    "Emma", "Liam", "Noah", "Clara", "Helen", "Frank", "Grace", "Paul",
)
_SYNTHETIC_IOI_PLACES: tuple[str, ...] = ("clinic", "library", "station", "garden", "market", "harbor")
_SYNTHETIC_IOI_OBJECTS: tuple[str, ...] = ("necklace", "letter", "jacket", "ticket", "key", "book")


def load_mib_ioi_dataset(
    n_eval: int = 100,
    *,
    split: str = "dev",
    counterfactual_key: str = "s2_io_flip_counterfactual",
    tokenizer: Any | None = None,
    synthetic: bool = False,
    seed: int = 42,
) -> list[ContrastivePairItem]:
    """Load MIB Indirect Object Identification (`mib-bench/ioi`) contrastive pairs.

    Downloads `{split}.json` cleanly via `huggingface_hub.hf_hub_download` (falling back
    to `datasets.load_dataset('mib-bench/ioi')` if needed) when `synthetic=False`, and
    provides an exact schema-matched offline generator when `synthetic=True`.
    """
    valid_splits = {"train", "dev", "test"}
    if split not in valid_splits:
        raise ValueError(f"Unsupported mib-bench/ioi split {split!r}; expected one of {sorted(valid_splits)}")

    items: list[ContrastivePairItem] = []
    if synthetic:
        rng = np.random.default_rng(sha256_seed("u1_mib_ioi_synthetic", split, seed))
        n_gen = max(int(n_eval) * 2, 24)
        for idx in range(n_gen):
            n_idx = rng.choice(len(_SYNTHETIC_IOI_NAMES), size=3, replace=False)
            subj = _SYNTHETIC_IOI_NAMES[int(n_idx[0])]
            io_name = _SYNTHETIC_IOI_NAMES[int(n_idx[1])]
            rand_c = _SYNTHETIC_IOI_NAMES[int(n_idx[2])]
            place = _SYNTHETIC_IOI_PLACES[idx % len(_SYNTHETIC_IOI_PLACES)]
            obj = _SYNTHETIC_IOI_OBJECTS[idx % len(_SYNTHETIC_IOI_OBJECTS)]
            p_clean = f"After the lunch, {subj} and {io_name} went to the {place}. {subj} gave a {obj} to"
            if counterfactual_key == "abc_counterfactual":
                p_corrupt = f"After the lunch, {subj} and {io_name} went to the {place}. {rand_c} gave a {obj} to"
                corr_ans = subj
            else:
                p_corrupt = f"After the lunch, {io_name} and {subj} went to the {place}. {io_name} gave a {obj} to"
                corr_ans = subj
            items.append(
                ContrastivePairItem(
                    item_id=f"mib_ioi_syn_{idx:04d}",
                    benchmark="mib_ioi",
                    p_clean=p_clean,
                    p_corrupt=p_corrupt,
                    gold_answer=io_name,
                    corrupt_answer=corr_ans,
                    metadata={
                        "split": split,
                        "counterfactual_key": counterfactual_key,
                        "subject": subj,
                        "indirect_object": io_name,
                        "synthetic": True,
                    },
                )
            )
    else:
        raw_rows: list[dict[str, Any]]
        try:
            from huggingface_hub import hf_hub_download

            local_json = hf_hub_download(
                repo_id="mib-bench/ioi",
                filename=f"{split}.json",
                repo_type="dataset",
            )
            raw_rows = json.loads(Path(local_json).read_text(encoding="utf-8"))
        except Exception as hub_exc:
            if importlib.util.find_spec("datasets") is None:
                raise RuntimeError(
                    f"Failed to load mib-bench/ioi/{split}.json via huggingface_hub ({hub_exc}) "
                    "and `datasets` is not installed"
                ) from hub_exc
            from datasets import load_dataset

            ds = load_dataset("mib-bench/ioi", split=split)
            raw_rows = [dict(row) for row in ds]

        rng = np.random.default_rng(sha256_seed("u1_mib_ioi_hf", split, seed))
        order = rng.permutation(len(raw_rows)).tolist()
        for r_i in order:
            row = raw_rows[r_i]
            choices = list(row.get("choices", []))
            ans_key = int(row.get("answerKey", 0))
            if not choices or not (0 <= ans_key < len(choices)):
                continue
            cf = row.get(counterfactual_key)
            if not isinstance(cf, dict) or "prompt" not in cf:
                # Fallback to abc_counterfactual if requested key absent
                cf = row.get("abc_counterfactual")
                if not isinstance(cf, dict) or "prompt" not in cf:
                    continue
            gold_ans = str(choices[ans_key]).strip()
            cf_choices = list(cf.get("choices", []))
            cf_key = int(cf.get("answerKey", -1))
            if cf_choices and 0 <= cf_key < len(cf_choices):
                corr_ans = str(cf_choices[cf_key]).strip()
            else:
                # For abc_counterfactual (answerKey == -1), use the clean subject distractor!
                other = [str(c).strip() for j, c in enumerate(choices) if j != ans_key]
                corr_ans = other[0] if other else str(row.get("metadata", {}).get("subject", "")).strip()
            if not gold_ans or not corr_ans or gold_ans == corr_ans:
                continue

            items.append(
                ContrastivePairItem(
                    item_id=f"mib_ioi_{split}_{r_i:05d}",
                    benchmark="mib_ioi",
                    p_clean=str(row["prompt"]).rstrip(),
                    p_corrupt=str(cf["prompt"]).rstrip(),
                    gold_answer=gold_ans,
                    corrupt_answer=corr_ans,
                    metadata={
                        "split": split,
                        "counterfactual_key": counterfactual_key,
                        "raw_metadata": dict(row.get("metadata", {})),
                        "synthetic": False,
                    },
                )
            )
            if len(items) >= int(n_eval) * 3:
                break

    verified = _attach_pair_token_ids(items, tokenizer)
    return verified[: min(int(n_eval), len(verified))]


__all__ = [
    "PrecomputedPromptGrade",
    "InDistCFItem",
    "ContrastivePairItem",
    "U1RegimeState",
    "build_facts_and_fit_pool",
    "compute_strict_first_answer_tid",
    "precompute_prompt_grades",
    "grade_next_logits_fast",
    "build_in_dist_cf_items",
    "capture_donor_bundle",
    "load_neutral_calibration_corpus",
    "align_word_end_tokens_across_tokenizers",
    "evaluate_procrustes_calibration_diagnostics",
    "prepare_u1_regime_state",
    "load_sva_dataset",
    "load_mib_ioi_dataset",
]
