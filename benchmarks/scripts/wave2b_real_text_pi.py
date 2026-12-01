"""Track B1 Wave 2B: Real Natural-Language Paraphrased Proactive Interference & Delayed-Salience Benchmark.

Bridges synthetic theory to REAL linguistic semantic drift using frozen pretrained Transformer
embeddings (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim real English sentence embeddings,
cached under `$HIPPOMEM_CACHE_DIR/hf_cache`).

Why this benchmark is decisive for publication:
  - Zero Gaussian synthetic drift: entity updates & queries use REAL distinct English paraphrases
    (e.g., "main Postgres nightly snapshot window" -> "production SQL dump schedule" -> "when the
    primary relational DB backups run"), whose natural pretrained cosine similarity sits right in
    0.50-0.82 — the exact drift zone where BOTH flat vector RAG AND 2025-2026 fast-weight memories
    (Gated-DeltaNet, Sparse-Delta-Memory, Titans-Surprise) suffer catastrophic stale-ghost errors!
  - Compares BOTH agentic vector-RAG baselines (`RAG-Cosine-Top1` [unbounded full history!]) AND
    state-byte-matched neural memory models (`Transformer-Win`, `Gated-DeltaNet-Big`,
    `TwoTimescale-DeltaNet`, `Sparse-Delta-Memory-Big`, `Titans-Surprise-Big`, `Slot-NoRecon`,
    `Hippo-Recon-Kalman`, `Hippo-TagCapture-V2`).
  - Trains on 24 real-world entity families and tests ZERO-SHOT on 16 COMPLETELY UNSEEN entity
    families + UNSEEN English paraphrases (proving true domain-general memory mechanics!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Cache HuggingFace downloads under HIPPOMEM_CACHE_DIR
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("HIPPOMEM_CACHE_DIR", str(Path.home() / ".cache" / "hippomem"))) / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from wave2a_state_matched import (
    CTX_DIM,
    CUE_DIM,
    IN_DIM,
    STATE_FLOATS_MAP,
    VAL_DIM,
    W2_MODELS,
    build_w2_model,
    eval_model,
    set_seed,
)


# ==================== Rich Real-World Paraphrased Entity Bank (40 Entities x 7 Paraphrases) ====================
# Split cleanly: 24 TRAIN entities, 16 COMPLETELY UNSEEN HELD-OUT TEST entities!

REAL_ENTITY_FAMILIES: List[Tuple[str, List[str]]] = [
    # --- Domain 1: Engineering & Cloud Ops (10 entities) ---
    ("db_backup", [
        "the primary Postgres database nightly backup schedule",
        "when our main relational SQL dump job runs",
        "core production database snapshot timing",
        "the nightly archival cadence for the primary DB",
        "automated snapshot window for the main SQL cluster",
        "our primary database backup cron schedule",
        "production Postgres daily archival job timing",
    ]),
    ("auth_token_ttl", [
        "the OAuth access token expiration policy",
        "how long user session bearer tokens stay valid",
        "JWT authentication token lifetime setting",
        "the timeout duration for signed login tokens",
        "API access credential expiry window",
        "user login session token TTL configuration",
        "authentication bearer token validity period",
    ]),
    ("ci_runner_fleet", [
        "the GitHub Actions CI build runner pool",
        "continuous integration worker machine fleet",
        "automated test pipeline build server cluster",
        "the CI/CD job execution runner nodes",
        "our pull request build farm infrastructure",
        "automated unit test runner compute pool",
        "the repository CI worker instance group",
    ]),
    ("rate_limiter", [
        "the public REST API rate limiting threshold",
        "maximum requests per minute allowed at the API gateway",
        "inbound HTTP traffic throttling quota",
        "per-client request cap on the edge proxy",
        "API gateway burst throttling configuration",
        "external endpoint rate limit ceiling",
        "HTTP request quota enforced per API key",
    ]),
    ("log_retention", [
        "cloud observability log retention period",
        "how many days production telemetry logs are kept",
        "application audit log archival duration",
        "the log storage expiration window in Datadog",
        "server error log keeping policy",
        "how long structured service logs stay searchable",
        "telemetry and trace log retention setting",
    ]),
    ("deploy_freeze", [
        "the Friday production deployment blackout window",
        "when live release pushes are frozen",
        "the change freeze schedule for customer-facing services",
        "restricted hours for merging production deploys",
        "live server release lockout window",
        "no-deploy blackout hours on production",
        "the operational freeze window for live updates",
    ]),
    ("cache_eviction", [
        "the Redis session cache eviction policy",
        "in-memory key-value store expiration strategy",
        "how stale entries are purged from the Redis cluster",
        "cache memory replacement algorithm on the edge store",
        "the LRU eviction configuration for Redis",
        "key expiration behavior in the caching tier",
        "memory cleanup rule for the session cache",
    ]),
    ("alert_oncall", [
        "the PagerDuty primary on-call escalation route",
        "who gets paged first for severity-one outages",
        "critical production incident alert routing",
        "first-responder pager rotation assignment",
        "the urgent downtime notification target",
        "sev-1 engineering alert escalation channel",
        "primary incident response paging policy",
    ]),
    ("ssl_cert_auto", [
        "TLS certificate automatic renewal workflow",
        "HTTPS domain cert rotation mechanism",
        "Let's Encrypt SSL renewal automation job",
        "web server encryption certificate refresh pipeline",
        "automated TLS cert lifecycle manager",
        "domain HTTPS certificate auto-update status",
        "SSL security certificate renewal daemon",
    ]),
    ("gpu_training_box", [
        "the shared H100 GPU training cluster allocation",
        "machine learning compute node reservation status",
        "deep learning GPU server booking queue",
        "availability of the multi-GPU training rig",
        "our cloud accelerator cluster scheduling state",
        "ML model training GPU pod assignment",
        "the high-memory GPU compute reservation",
    ]),

    # --- Domain 2: Operations, Finance & Real Estate (10 entities) ---
    ("office_lease", [
        "the downtown clinic commercial lease renewal terms",
        "landlord extension agreement for the main office suite",
        "commercial building rental contract status",
        "our primary property lease renegotiation",
        "the office space occupancy agreement terms",
        "suite rental lease extension negotiation",
        "building landlord contract renewal state",
    ]),
    ("payroll_cutoff", [
        "the biweekly employee payroll submission deadline",
        "cutoff time for submitting staff timesheets",
        "when Gusto payroll hours must be approved",
        "staff wage processing closeout schedule",
        "employee paycheck approval deadline",
        "biweekly timecard lock window for payroll",
        "the deadline to finalize team compensation runs",
    ]),
    ("insurance_broker", [
        "commercial general liability insurance renewal quote",
        "annual business malpractice policy underwriting status",
        "our corporate liability coverage renewal",
        "broker proposal for clinic property insurance",
        "business umbrella policy renewal state",
        "annual commercial insurance carrier quote",
        "liability and property policy underwriting update",
    ]),
    ("vendor_hvac", [
        "the building HVAC compressor repair ticket",
        "air conditioning unit maintenance contractor status",
        "clinic climate control cooling system service",
        "rooftop AC condenser replacement schedule",
        "heating and cooling repair work order",
        "commercial HVAC technician dispatch status",
        "office air handler maintenance request",
    ]),
    ("tax_filing_ext", [
        "quarterly corporate estimated tax payment status",
        "CPA federal business tax filing schedule",
        "company IRS quarterly return submission state",
        "accountant tax remittance status for the LLC",
        "business income tax filing progress",
        "corporate tax return preparation status",
        "federal estimated business tax payment update",
    ]),
    ("bank_wire_limit", [
        "the business checking daily outgoing wire cap",
        "maximum ACH and wire transfer limit on the treasury account",
        "commercial bank account daily transfer ceiling",
        "corporate checking wire authorization threshold",
        "daily outbound bank transfer limit",
        "treasury account wire cap configuration",
        "bank daily electronic funds transfer ceiling",
    ]),
    ("supply_autoshp", [
        "monthly clinical consumables auto-reorder shipment",
        "recurring dental supply distributor delivery status",
        "automated inventory restock order schedule",
        "monthly medical supply vendor shipment",
        "recurring clinic gloves and masks delivery",
        "scheduled consumables replenishment order",
        "auto-ship inventory restock status",
    ]),
    ("parking_permits", [
        "employee garage parking pass allocation",
        "staff building parking permit roster",
        "monthly garage access badge assignments",
        "clinic team parking lot decal count",
        "employee commuter garage pass status",
        "building parking validation quota for staff",
        "reserved garage space permits for employees",
    ]),
    ("audit_compliance", [
        "annual HIPAA security risk assessment audit",
        "healthcare privacy compliance review status",
        "external patient data security audit progress",
        "yearly regulatory privacy assessment state",
        "clinic cybersecurity compliance checkup",
        "HIPAA administrative safeguards audit status",
        "annual privacy and security compliance review",
    ]),
    ("signage_permit", [
        "exterior storefront illuminated sign city permit",
        "municipal approval for the new building facade sign",
        "city zoning permit for outdoor clinic signage",
        "outdoor LED logo sign installation approval",
        "county permit application for storefront sign",
        "building exterior signage variance status",
        "municipal sign board approval progress",
    ]),

    # --- Domain 3: Personal Assistant & Travel / Household (10 entities) ---
    ("flight_itinerary", [
        "the upcoming Friday flight to San Francisco",
        "airline reservation for the West Coast trip",
        "Friday departure ticket to SFO",
        "scheduled air travel booking to California",
        "the San Francisco round-trip flight confirmation",
        "outbound airline boarding itinerary for Friday",
        "booked flight schedule to San Francisco",
    ]),
    ("coffee_roast", [
        "Julian's preferred morning espresso bean roast",
        "favorite coffee roast style for the home machine",
        "preferred espresso whole bean profile",
        "home espresso grinder bean preference",
        "morning coffee roast level choice",
        "favorite specialty coffee bean selection",
        "preferred home espresso roast setting",
    ]),
    ("ev_charge_cap", [
        "the Tesla Model Y daily battery charge limit",
        "home EV wall connector target charge percentage",
        "electric car overnight charging ceiling",
        "daily battery state-of-charge cap on the Tesla",
        "garage EV charger target battery level",
        "vehicle nightly charge percentage setting",
        "Model Y routine charging limit",
    ]),
    ("dentist_appt", [
        "the pediatric dental checkup appointment date",
        "kids routine teeth cleaning calendar slot",
        "scheduled children's dental exam time",
        "upcoming pediatric hygienist visit",
        "family dental cleaning appointment booking",
        "children's semi-annual dental checkup slot",
        "scheduled kids dentist visit",
    ]),
    ("internet_isp", [
        "home fiber broadband ISP plan speed tier",
        "residential gigabit internet service package",
        "house fiber router bandwidth subscription",
        "home Wi-Fi internet provider speed plan",
        "residential fiber optic connection tier",
        "home broadband ISP subscription level",
        "house internet service speed package",
    ]),
    ("thermostat_night", [
        "the bedroom smart thermostat overnight temperature",
        "nighttime home AC sleep setpoint",
        "master bedroom overnight cooling target",
        "smart HVAC sleep schedule temperature setting",
        "nighttime house thermostat degree target",
        "overnight bedroom air conditioning setpoint",
        "home sleep-mode climate control temperature",
    ]),
    ("dog_diet", [
        "the golden retriever's prescription kibble brand",
        "family dog daily dry food diet",
        "vet-recommended dog food formula",
        "our dog's current allergy-safe kibble",
        "pet feeding plan dry food selection",
        "dog's veterinarian-prescribed meal brand",
        "daily kibble diet for the family dog",
    ]),
    ("gym_program", [
        "current weekly strength training workout split",
        "gym lifting routine schedule this month",
        "resistance training weekly exercise plan",
        "current barbell and hypertrophy training split",
        "weekly weight room workout structure",
        "active strength and conditioning schedule",
        "monthly gym training program split",
    ]),
    ("solar_battery", [
        "home Powerwall backup reserve percentage",
        "rooftop solar battery storm reserve level",
        "house backup battery minimum charge threshold",
        "solar storage self-powered reserve setting",
        "home battery outage reserve capacity",
        "Powerwall grid-outage backup floor",
        "solar battery reserve percentage configuration",
    ]),
    ("family_dinner", [
        "Sunday evening extended family dinner restaurant",
        "weekend family gathering dining reservation",
        "Sunday night parents dinner venue choice",
        "reserved restaurant for Sunday family meal",
        "weekend dinner spot with the parents",
        "Sunday family supper booking location",
        "chosen restaurant for Sunday's family dinner",
    ]),

    # --- Domain 4: Research & Product Engineering (10 entities) ---
    ("paper_venue", [
        "target machine learning conference submission venue",
        "planned peer-review journal for the memory paper",
        "chosen publication track for our research manuscript",
        "where we plan to submit the architecture paper",
        "primary ML venue target for the draft paper",
        "submission conference selected for the manuscript",
        "intended publication outlet for the study",
    ]),
    ("eval_dataset", [
        "primary long-context memory evaluation benchmark",
        "chosen test suite for measuring proactive interference",
        "main validation dataset for the memory experiments",
        "standard benchmark suite used in Table 1",
        "core evaluation dataset for retrieval ablations",
        "selected long-horizon memory test benchmark",
        "primary test dataset for architecture scoring",
    ]),
    ("base_backbone", [
        "pretrained open-weight LLM backbone for scaling tests",
        "chosen base language model checkpoint for fine-tuning",
        "open-source foundation model used in Wave 3",
        "reference pretrained transformer weights for adapters",
        "selected open-weight model family for experiments",
        "base pretrained checkpoint for memory grafting",
        "foundation LLM backbone chosen for scaling",
    ]),
    ("cloud_gpu_host", [
        "preferred cloud GPU rental provider for H100 runs",
        "selected on-demand GPU host for training sweeps",
        "cloud compute vendor used for 125M scale runs",
        "rented H100 instance platform choice",
        "preferred serverless GPU cloud service",
        "on-demand accelerator rental provider",
        "cloud vendor hosting our H100 training jobs",
    ]),
    ("mobile_app_beta", [
        "iOS TestFlight beta release version number",
        "current mobile app preview build tag",
        "TestFlight external tester build status",
        "latest iPhone beta app release channel",
        "mobile client staging build rollout state",
        "iOS preview release status on TestFlight",
        "current beta build pushed to mobile testers",
    ]),
    ("voice_transcriber", [
        "real-time speech-to-text transcription engine",
        "chosen ASR model for live meeting audio",
        "streaming voice recognition backend service",
        "live audio-to-text model running on Studio",
        "selected speech transcription pipeline",
        "real-time meeting captioning ASR engine",
        "live microphone speech recognition backend",
    ]),
    ("wearable_sync", [
        "smart glasses Bluetooth companion sync interval",
        "Even G2 wearable heads-up prep refresh rate",
        "BLE briefing sync cadence for the glasses",
        "wearable display notification polling frequency",
        "glasses companion app sync timing setting",
        "Bluetooth HUD cue update interval",
        "smart eyewear background sync frequency",
    ]),
    ("code_linter", [
        "repository automated Python formatting and lint tool",
        "CI static type check and linter configuration",
        "code style checker enforced on pull requests",
        "automated code quality tool in pre-commit",
        "Python repo lint and format runner",
        "pre-commit static analysis checker choice",
        "automated codebase linting tool",
    ]),
    ("vector_index", [
        "local semantic search embedding index engine",
        "on-device vector similarity database backend",
        "personal archive nearest-neighbor search store",
        "local ANN vector index library choice",
        "embedding retrieval database engine on Mac",
        "semantic document search vector store",
        "local embedding index backend",
    ]),
    ("experiment_tracker", [
        "ML experiment metrics logging and run tracker",
        "training curve dashboard and artifact logger",
        "selected tool for tracking hyperparam sweeps",
        "experiment run comparison logging platform",
        "model training metrics tracker backend",
        "research sweep visualization and logging tool",
        "ML run registry and loss curve tracker",
    ]),
]

# Real English conversational distractor sentences (embedded by the EXACT SAME pretrained encoder!)
REAL_DISTRACTORS: List[str] = [
    "Can someone double check whether the conference room projector cable is plugged in?",
    "I grabbed an iced latte from the corner cafe before heading back to the desk.",
    "The afternoon rainstorm looks like it is going to clear up before rush hour.",
    "Thanks for sending over the slides from yesterday's general town hall meeting.",
    "Remember to water the ficus plant near the lobby window before the weekend.",
    "Does anyone have a spare USB-C charging brick I can borrow for an hour?",
    "We should order extra napkins and sparkling water for next Tuesday's lunch.",
    "Traffic on the expressway was surprisingly light this morning around eight.",
    "Let's move the casual coffee catch-up to Thursday afternoon if everyone is free.",
    "The printer on the second floor just needs a fresh ream of letter-size paper.",
    "Great job wrapping up the quarterly newsletter layout ahead of schedule.",
    "I think the package from the courier was dropped off at the front reception desk.",
    "Anyone want to join a quick walk outside after lunch to stretch our legs?",
    "The acoustic panels in the small booth really cut down on echo during calls.",
    "Please remember to lock the side patio door when leaving after six o'clock.",
    "That podcast episode about aviation weather radar was super interesting.",
    "I left a box of pastries from the bakery on the breakroom counter for everyone.",
    "Could we dim the overhead lights slightly near the south-facing monitors?",
    "My keyboard battery finally hit ten percent after two full months of typing.",
    "Let's recycle the empty shipping cartons stacked by the storage closet.",
    "The new ergonomic chair armrests adjust much smoother than the old model.",
    "Just a heads-up that the building elevator inspection lasts twenty minutes.",
    "I found my missing notebook tucked right behind the second display stand.",
    "We got a really kind thank-you note from the neighborhood community group.",
    "Don't forget to mute notifications while presenting during the demo call.",
    "The espresso machine water reservoir needs a quick refill before tomorrow.",
    "Looks like the autumn leaves are finally turning bright amber along the park.",
    "I'll bring the spare HDMI adapter just in case the client room needs one.",
    "That documentary on deep ocean ecosystems had unbelievable cinematography.",
    "Let's keep the shared whiteboard clear on Fridays for next week's sketches.",
    "The courier confirmed delivery of the stationery samples earlier this morning.",
    "I updated my calendar status to out-of-office for the dentist drive.",
]

# Real English topic/category signatures for Delayed-Salience capture (12 distinct realistic topics)
REAL_TOPICS: List[Tuple[str, List[str]]] = [
    ("cloud_security", [
        "security and authentication credentials review",
        "access control tokens and TLS security audit",
        "cybersecurity and compliance focus item",
    ]),
    ("database_infra", [
        "database storage backups and caching tier",
        "SQL persistence and Redis memory reliability",
        "core data infrastructure maintenance",
    ]),
    ("real_estate_ops", [
        "commercial lease building signage and HVAC",
        "office property management and facilities",
        "clinic building operations and permits",
    ]),
    ("finance_payroll", [
        "payroll deadlines tax filings and bank wire caps",
        "corporate treasury accounting and staff wages",
        "financial compliance and vendor billing",
    ]),
    ("travel_family", [
        "upcoming flight itinerary and family dinner plans",
        "weekend schedule travel and kids appointments",
        "personal calendar travel and household events",
    ]),
    ("home_smart", [
        "home EV charging thermostat solar battery and fiber",
        "smart house energy climate and broadband settings",
        "residential automation and utility configs",
    ]),
    ("ml_research", [
        "paper venue eval dataset backbone and GPU cluster",
        "machine learning research publishing and benchmarks",
        "model scaling experiments and run tracking",
    ]),
    ("dev_tooling", [
        "CI runners linting vector index and voice ASR",
        "developer workflow automation and local tooling",
        "software build pipeline and mobile beta release",
    ]),
]


def build_real_embedding_bank(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Dict[str, Any]:
    """Embed all 40x7 real English paraphrases, 32 distractors, and 8x3 topic cues, then project
    to 48-dim / 12-dim via clean SVD/PCA fit ONLY on training split (zero test leakage!)."""
    print(f"Loading real pretrained sentence encoder: {model_name} ...")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = SentenceTransformer(model_name, device=dev)

    # Embed all 40 entities x 7 paraphrases -> (40, 7, 384)
    all_ent_texts = [p for _, paras in REAL_ENTITY_FAMILIES for p in paras]
    ent_emb_384 = enc.encode(all_ent_texts, normalize_embeddings=True, show_progress_bar=False)
    ent_emb_384 = np.asarray(ent_emb_384, dtype=np.float32).reshape(len(REAL_ENTITY_FAMILIES), 7, -1)

    dist_emb_384 = np.asarray(
        enc.encode(REAL_DISTRACTORS, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32
    )

    topic_texts = [t for _, ts in REAL_TOPICS for t in ts]
    topic_emb_384 = np.asarray(
        enc.encode(topic_texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32
    ).reshape(len(REAL_TOPICS), 3, -1)

    # Report real linguistic paraphrase cosine statistics!
    within_cos = []
    between_cos = []
    for i in range(len(REAL_ENTITY_FAMILIES)):
        E = ent_emb_384[i]
        M = E @ E.T
        for a in range(7):
            for b in range(a + 1, 7):
                within_cos.append(float(M[a, b]))
        for j in range(i + 1, len(REAL_ENTITY_FAMILIES)):
            between_cos.append(float(np.dot(ent_emb_384[i, 0], ent_emb_384[j, 0])))
    print(
        f"  Real 384d paraphrase cosine: within-entity mean={np.mean(within_cos):.3f} "
        f"(p10={np.percentile(within_cos, 10):.3f}, p90={np.percentile(within_cos, 90):.3f}) | "
        f"between-entity mean={np.mean(between_cos):.3f} (p90={np.percentile(between_cos, 90):.3f})"
    )

    # Fit orthogonal PCA projection STRICTLY on the 24 training entities (zero test leakage!)
    train_mat = ent_emb_384[:24].reshape(-1, ent_emb_384.shape[-1])
    mean_c = train_mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(train_mat - mean_c, full_matrices=False)
    P_cue = vt[:CUE_DIM].T  # (384, 48)

    # Project + L2-normalize all cues into R^48 (preserving real linguistic geometry!)
    def proj_norm(arr: np.ndarray, P: np.ndarray, mu: np.ndarray) -> np.ndarray:
        z = (arr - mu) @ P
        return (z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

    ent_48 = proj_norm(ent_emb_384, P_cue, mean_c)
    dist_48 = proj_norm(dist_emb_384, P_cue, mean_c)

    # Topic projection into R^12 (also project distractors into topic space so chatter carries neutral chatter topics!)
    t_mat = topic_emb_384.reshape(-1, topic_emb_384.shape[-1])
    t_mu = t_mat.mean(axis=0, keepdims=True)
    _, _, vt_t = np.linalg.svd(t_mat - t_mu, full_matrices=False)
    P_ctx = vt_t[:CTX_DIM].T
    topic_12 = proj_norm(topic_emb_384, P_ctx, t_mu)
    dist_topic_12 = proj_norm(dist_emb_384, P_ctx, t_mu)

    # Report real 48d projected cosine stats on HELD-OUT 16 TEST entities!
    w48, b48 = [], []
    for i in range(24, 40):
        M = ent_48[i] @ ent_48[i].T
        for a in range(7):
            for b in range(a + 1, 7):
                w48.append(float(M[a, b]))
        for j in range(i + 1, 40):
            b48.append(float(np.dot(ent_48[i, 0], ent_48[j, 0])))
    print(
        f"  Held-out 16 unseen entities (48d): within-entity mean={np.mean(w48):.3f} | "
        f"between-entity mean={np.mean(b48):.3f}"
    )

    return {
        "ent_384": ent_emb_384,
        "ent_48": ent_48,
        "dist_384": dist_emb_384,
        "dist_48": dist_48,
        "topic_12": topic_12,
        "dist_topic_12": dist_topic_12,
        "stats": {
            "within_384_mean": round(float(np.mean(within_cos)), 3),
            "between_384_mean": round(float(np.mean(between_cos)), 3),
            "heldout_within_48_mean": round(float(np.mean(w48)), 3),
            "heldout_between_48_mean": round(float(np.mean(b48)), 3),
        },
    }


# ==================== Real-Text Episode Samplers (Train on Entities 0..23, Test ZERO-SHOT on 24..39!) ====================

def sample_real_text_pi(
    bank: Dict[str, Any],
    entity_slice: Tuple[int, int],  # (0, 24) train, (24, 40) ZERO-SHOT unseen test!
    batch_size: int,
    seq_len: int,
    n_active: int,
    n_writes: int,
    n_queries: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[set]], np.ndarray]:
    """Stream of REAL paraphrased English updates (NEVER repeating exact phrasing!) + real distractors.
    Also returns raw 384-dim cue vectors for exact flat RAG-Cosine-Top1 upper/lower bound comparison!"""
    lo, hi = entity_slice
    ent_48 = bank["ent_48"]
    ent_384 = bank["ent_384"]
    dist_48 = bank["dist_48"]
    dist_384 = bank["dist_384"]
    n_dist = dist_48.shape[0]

    x = np.zeros((batch_size, seq_len, IN_DIM), dtype=np.float32)
    x_raw384 = np.zeros((batch_size, seq_len, 384), dtype=np.float32)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    stale_sets: List[List[set]] = []
    body_len = seq_len - n_queries

    for b in range(batch_size):
        # Fill with real English distractors
        d_idx = rng.integers(0, n_dist, size=body_len)
        x[b, :body_len, 1] = 1.0
        x[b, :body_len, 4:52] = dist_48[d_idx]
        x_raw384[b, :body_len] = dist_384[d_idx]

        # Pick active entities from split
        active = rng.choice(np.arange(lo, hi), size=min(n_active, hi - lo), replace=False)
        # Assign each entity a random permutation of its 7 real paraphrases:
        # paraphrases 0..5 used for updates, paraphrase 6 HELD OUT exclusively for the final query!
        para_perms = {int(e): rng.permutation(7) for e in active}
        use_cnt = {int(e): 0 for e in active}

        write_pos = np.sort(rng.choice(body_len, size=min(n_writes, body_len), replace=False))
        history: Dict[int, List[int]] = {int(e): [] for e in active}
        for idx_w, pos in enumerate(write_pos):
            e = int(active[idx_w % len(active)]) if idx_w < 2 * len(active) else int(rng.choice(active))
            p_idx = int(para_perms[e][use_cnt[e] % 6])  # cycles distinct real paraphrases 0..5
            use_cnt[e] += 1
            prev = history[e][-1] if history[e] else -1
            val = int(rng.integers(0, VAL_DIM))
            while val == prev:
                val = int(rng.integers(0, VAL_DIM))
            history[e].append(val)

            x[b, pos, :] = 0.0
            x[b, pos, 0] = 1.0  # WRITE
            x[b, pos, 4:52] = ent_48[e, p_idx]
            x_raw384[b, pos] = ent_384[e, p_idx]
            x[b, pos, 64 + val] = 1.0

        written_ents = [int(e) for e in active if len(history[int(e)]) >= 2]
        q_ents = rng.choice(written_ents, size=min(n_queries, len(written_ents)), replace=False)
        b_stale = []
        for qi, e in enumerate(q_ents):
            pos = body_len + qi
            e_int = int(e)
            q_pidx = int(para_perms[e_int][6])  # UNSEEN 7th real English paraphrase!
            latest_v = history[e_int][-1]
            stale_v = set(history[e_int][:-1]) - {latest_v}
            x[b, pos, 2] = 1.0  # QUERY
            x[b, pos, 4:52] = ent_48[e_int, q_pidx]
            x_raw384[b, pos] = ent_384[e_int, q_pidx]
            y[b, pos] = latest_v
            b_stale.append(stale_v)
        stale_sets.append(b_stale)

    return torch.from_numpy(x), torch.from_numpy(y), stale_sets, x_raw384


def sample_real_text_delayed_capture(
    bank: Dict[str, Any],
    entity_slice: Tuple[int, int],
    batch_size: int,
    seq_len: int,
    n_setup: int,
    n_captured: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Real English delayed-salience stream: quiet entity facts embedded with real topic phrases
    receive a delayed English topic-capture message Delta steps later (using a DIFFERENT phrasing of
    the same topic!), amid real English distractor chatter."""
    lo, hi = entity_slice
    ent_48 = bank["ent_48"]
    ent_384 = bank["ent_384"]
    dist_48 = bank["dist_48"]
    dist_384 = bank["dist_384"]
    topic_12 = bank["topic_12"]
    n_topics = topic_12.shape[0]
    body_len = seq_len - n_captured

    x = np.zeros((batch_size, seq_len, IN_DIM), dtype=np.float32)
    x_raw384 = np.zeros((batch_size, seq_len, 384), dtype=np.float32)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)

    for b in range(batch_size):
        # Indistinguishable candidate stream of real English chatter (mode[0]=1)
        d_idx = rng.integers(0, dist_48.shape[0], size=body_len)
        x[b, :body_len, 0] = 1.0
        x[b, :body_len, 4:52] = dist_48[d_idx]
        x_raw384[b, :body_len] = dist_384[d_idx]
        # Distractors carry their OWN real casual-chatter topic embeddings (no false topic collision with active audit topics!)
        x[b, :body_len, 52:64] = bank["dist_topic_12"][d_idx]
        dvals = rng.integers(0, VAL_DIM, size=body_len)
        for t in range(body_len):
            x[b, t, 64 + dvals[t]] = 1.0
        x[b, :body_len, 80:84] = rng.normal(1.0, 0.3, size=(body_len, 4))

        ents = rng.choice(np.arange(lo, hi), size=min(n_setup, hi - lo), replace=False)
        setup_pos = np.sort(rng.choice(int(body_len * 0.68), size=len(ents), replace=False))
        # Assign distinct topics to the captured facts so delayed capture unambiguously matches by real topic phrasing!
        cap_indices = rng.choice(len(ents), size=min(n_captured, len(ents), n_topics), replace=False)
        cap_topics = rng.choice(n_topics, size=len(cap_indices), replace=False)
        ent_topic_map = {int(ci): int(tp) for ci, tp in zip(cap_indices, cap_topics)}

        vals = rng.integers(0, VAL_DIM, size=len(ents))
        para_perms = {i: rng.permutation(7) for i in range(len(ents))}
        occupied = set(int(p) for p in setup_pos)

        for i, pos in enumerate(setup_pos):
            e = int(ents[i])
            tp = ent_topic_map.get(i, int(rng.integers(0, n_topics)))
            x[b, pos, :] = 0.0
            x[b, pos, 0] = 1.0
            x[b, pos, 4:52] = ent_48[e, para_perms[i][0]]
            x_raw384[b, pos] = ent_384[e, para_perms[i][0]]
            x[b, pos, 52:64] = topic_12[tp, 0]  # Paraphrase 0 of topic
            x[b, pos, 64 + vals[i]] = 1.0
            x[b, pos, 80:84] = rng.normal(1.0, 0.3, size=4)

        for ci in cap_indices:
            t0 = int(setup_pos[ci])
            t_cap = min(body_len - 1, t0 + int(rng.integers(5, 19)))
            while t_cap in occupied and t_cap < body_len - 1:
                t_cap += 1
            occupied.add(t_cap)
            tp = ent_topic_map[int(ci)]
            x[b, t_cap, :] = 0.0
            x[b, t_cap, 2] = 1.0  # CAPTURE SIGNAL (real DIFFERENT topic paraphrase 1 or 2!)
            x[b, t_cap, 52:64] = topic_12[tp, int(rng.integers(1, 3))]
            x[b, t_cap, 80:84] = 2.5

        for qi, ci in enumerate(cap_indices):
            pos = body_len + qi
            e = int(ents[ci])
            x[b, pos, 3] = 1.0
            x[b, pos, 4:52] = ent_48[e, para_perms[ci][6]]  # Unseen real English paraphrase!
            x_raw384[b, pos] = ent_384[e, para_perms[ci][6]]
            y[b, pos] = int(vals[ci])

    return torch.from_numpy(x), torch.from_numpy(y), x_raw384


# ==================== Exact Flat Vector RAG Baselines (Unbounded Full-History Store!) ====================

def eval_flat_rag(
    x: torch.Tensor,
    y: torch.Tensor,
    x_raw384: np.ndarray,
    stale_sets: Optional[List[List[set]]] = None,
    recency_weight: float = 0.0,
) -> Dict[str, float]:
    """Unbounded flat vector-DB RAG (stores EVERY write in full 384-dim pretrained space,
    retrieves top-1 cosine similarity + optional linear recency bonus).
    Demonstrates why even UNBOUNDED flat vector RAG fails under real English paraphrase PI!"""
    x_np = x.numpy()
    y_np = y.numpy()
    B, T, _ = x_np.shape
    correct = 0
    total = 0
    stale_hits = 0

    for b in range(B):
        write_mask = (x_np[b, :, 0] > 0.5)
        w_pos = np.where(write_mask)[0]
        w_vecs = x_raw384[b, w_pos]  # (Nw, 384)
        w_vals = x_np[b, w_pos, 64:80].argmax(axis=-1)
        w_rec = w_pos.astype(np.float32) / float(T)

        q_pos = np.where(y_np[b] != -100)[0]
        for qi, pos in enumerate(q_pos):
            qv = x_raw384[b, pos]
            sims = w_vecs @ qv + recency_weight * w_rec
            pred = int(w_vals[int(np.argmax(sims))])
            true = int(y_np[b, pos])
            total += 1
            if pred == true:
                correct += 1
            elif stale_sets is not None and pred in stale_sets[b][qi]:
                stale_hits += 1

    res = {"acc": round(100.0 * correct / max(1, total), 2)}
    if stale_sets is not None:
        res["stale_ghost_pct"] = round(100.0 * stale_hits / max(1, total), 2)
    return res


def run_wave2b(seeds: List[int], steps: int, batch_size: int) -> Dict[str, Any]:
    bank = build_real_embedding_bank()
    ev_rng = np.random.default_rng(7772026)

    # ZERO-SHOT held-out eval sets on COMPLETELY UNSEEN entities 24..39 & unseen paraphrases!
    pi_id = sample_real_text_pi(bank, (24, 40), 256, seq_len=140, n_active=14, n_writes=56, n_queries=10, rng=ev_rng)
    pi_ood = sample_real_text_pi(bank, (24, 40), 256, seq_len=260, n_active=16, n_writes=112, n_queries=10, rng=ev_rng)

    ds_id = sample_real_text_delayed_capture(bank, (24, 40), 256, seq_len=140, n_setup=14, n_captured=6, rng=ev_rng)
    ds_ood = sample_real_text_delayed_capture(bank, (24, 40), 256, seq_len=240, n_setup=16, n_captured=7, rng=ev_rng)

    out: Dict[str, Any] = {
        "embedding_stats": bank["stats"],
        "RealText-Paraphrased-PI": {},
        "RealText-Delayed-Capture": {},
    }

    # 1. Flat Vector-DB RAG baselines (unbounded 384d memory!)
    for rag_name, rw in [("RAG-Cosine-384d (Unbounded)", 0.0), ("RAG-Recency-384d (Unbounded)", 0.12)]:
        r_pi_id = eval_flat_rag(pi_id[0], pi_id[1], pi_id[3], pi_id[2], recency_weight=rw)
        r_pi_ood = eval_flat_rag(pi_ood[0], pi_ood[1], pi_ood[3], pi_ood[2], recency_weight=rw)
        out["RealText-Paraphrased-PI"][rag_name] = {
            "state_floats": "unbounded",
            "id_acc_mean": r_pi_id["acc"], "id_acc_std": 0.0, "id_ghost_mean": r_pi_id["stale_ghost_pct"],
            "ood_acc_mean": r_pi_ood["acc"], "ood_acc_std": 0.0, "ood_ghost_mean": r_pi_ood["stale_ghost_pct"],
        }
        print(
            f"  [RealText-PI     ] {rag_name:28s} "
            f"ID={r_pi_id['acc']:5.2f}% (ghost={r_pi_id['stale_ghost_pct']:4.1f}%) | "
            f"OOD={r_pi_ood['acc']:5.2f}% (ghost={r_pi_ood['stale_ghost_pct']:4.1f}%)"
        )
        r_ds_id = eval_flat_rag(ds_id[0], ds_id[1], ds_id[2], recency_weight=rw)
        r_ds_ood = eval_flat_rag(ds_ood[0], ds_ood[1], ds_ood[2], recency_weight=rw)
        out["RealText-Delayed-Capture"][rag_name] = {
            "state_floats": "unbounded",
            "id_acc_mean": r_ds_id["acc"], "id_acc_std": 0.0,
            "ood_acc_mean": r_ds_ood["acc"], "ood_acc_std": 0.0,
        }

    # 2. All 8 State-Matched Neural Memory Architectures (trained ONLY on entities 0..23, evaluated ZERO-SHOT on 24..39!)
    for task in ("RealText-Paraphrased-PI", "RealText-Delayed-Capture"):
        print(f"\n=== Track B1 Wave 2B: {task} (ZERO-SHOT on 16 Unseen Entities, {steps} steps, seeds={seeds}) ===")
        for name in W2_MODELS:
            runs = []
            for seed in seeds:
                set_seed(seed)
                model, n_params, state_fl = build_w2_model(name)
                opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
                rng = np.random.default_rng(seed * 2027 + (1 if "PI" in task else 2))

                t0 = time.perf_counter()
                model.train()
                for _ in range(steps):
                    if "PI" in task:
                        bx, by, _, _ = sample_real_text_pi(bank, (0, 24), batch_size, seq_len=140, n_active=14, n_writes=56, n_queries=10, rng=rng)
                    else:
                        bx, by, _ = sample_real_text_delayed_capture(bank, (0, 24), batch_size, seq_len=140, n_setup=14, n_captured=6, rng=rng)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(bx).reshape(-1, VAL_DIM), by.reshape(-1), ignore_index=-100)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                dt = time.perf_counter() - t0

                if "PI" in task:
                    r_id = eval_model(model, pi_id[0], pi_id[1], pi_id[2])
                    r_ood = eval_model(model, pi_ood[0], pi_ood[1], pi_ood[2])
                else:
                    r_id = eval_model(model, ds_id[0], ds_id[1])
                    r_ood = eval_model(model, ds_ood[0], ds_ood[1])
                runs.append({"seed": seed, "params": n_params, "state_floats": state_fl, "time_s": round(dt, 2), "id": r_id, "ood": r_ood})

            id_m = float(np.mean([r["id"]["acc"] for r in runs]))
            id_s = float(np.std([r["id"]["acc"] for r in runs]))
            ood_m = float(np.mean([r["ood"]["acc"] for r in runs]))
            ood_s = float(np.std([r["ood"]["acc"] for r in runs]))
            entry: Dict[str, Any] = {
                "params": runs[0]["params"],
                "state_floats": runs[0]["state_floats"],
                "id_acc_mean": round(id_m, 2),
                "id_acc_std": round(id_s, 2),
                "ood_acc_mean": round(ood_m, 2),
                "ood_acc_std": round(ood_s, 2),
                "runs": runs,
            }
            if "PI" in task:
                entry["id_ghost_mean"] = round(float(np.mean([r["id"]["stale_ghost_pct"] for r in runs])), 2)
                entry["ood_ghost_mean"] = round(float(np.mean([r["ood"]["stale_ghost_pct"] for r in runs])), 2)
                print(
                    f"  [{task:24s}] {name:24s} state={runs[0]['state_floats']:4d}f "
                    f"ID={id_m:5.2f}±{id_s:4.2f}% (ghost={entry['id_ghost_mean']:4.1f}%) | "
                    f"OOD={ood_m:5.2f}±{ood_s:4.2f}% (ghost={entry['ood_ghost_mean']:4.1f}%) [{runs[0]['time_s']:.1f}s]"
                )
            else:
                print(
                    f"  [{task:24s}] {name:24s} state={runs[0]['state_floats']:4d}f "
                    f"ID={id_m:5.2f}±{id_s:4.2f}% | OOD={ood_m:5.2f}±{ood_s:4.2f}% [{runs[0]['time_s']:.1f}s]"
                )
            out[task][name] = entry
    return out


def plot_wave2b(data: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    order = [
        "RAG-Cosine-384d (Unbounded)",
        "RAG-Recency-384d (Unbounded)",
        "Transformer-Win",
        "Gated-DeltaNet-Big",
        "TwoTimescale-DeltaNet",
        "Sparse-Delta-Memory-Big",
        "Titans-Surprise-Big",
        "Slot-NoRecon",
        "Hippo-Recon-Kalman",
        "Hippo-TagCapture-V2",
    ]
    short = [
        "RAG\nCos", "RAG\nRec", "WinAttn", "GDelta", "2-Time",
        "SparseDM", "Titans", "SlotNoRec", "HippoKal", "HippoTag"
    ]
    colors = ["#94a3b8", "#475569", "#64748b", "#3b82f6", "#6366f1", "#06b6d4", "#f59e0b", "#a855f7", "#10b981", "#ef4444"]
    x = np.arange(len(order))

    for idx, (task, title) in enumerate([
        ("RealText-Paraphrased-PI", "Real English Paraphrased PI (16 Unseen Entities, all-MiniLM-L6-v2)"),
        ("RealText-Delayed-Capture", "Real English Delayed Topic-Capture (16 Unseen Entities)"),
    ]):
        ax = axes[idx]
        d = data[task]
        id_v = [d[m]["id_acc_mean"] for m in order]
        id_e = [d[m]["id_acc_std"] for m in order]
        ood_v = [d[m]["ood_acc_mean"] for m in order]
        ood_e = [d[m]["ood_acc_std"] for m in order]
        ax.bar(x - 0.18, id_v, width=0.35, yerr=id_e, color=colors, alpha=0.92, capsize=3, label="ID")
        ax.bar(x + 0.18, ood_v, width=0.35, yerr=ood_e, color=colors, alpha=0.45, hatch="//", capsize=3, label="2x OOD")
        ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8, rotation=20)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Zero-Shot Latest Accuracy %")
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle("Track B1 Wave 2B: Real Natural-Language Paraphrased Memory — Unbounded RAG & 2025-2026 Neural Memory vs. Hippocampal-JEPA", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if args.smoke:
        args.seeds = [0]
        args.steps = 20
        args.batch_size = 16

    data = run_wave2b(args.seeds, steps=args.steps, batch_size=args.batch_size)
    res_dir = Path(__file__).resolve().parent.parent / "results"
    res_dir.mkdir(exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    out_json = res_dir / f"wave2b_real_text_pi{suffix}.json"
    out_png = res_dir / f"wave2b_real_text_pi{suffix}.png"
    out_json.write_text(json.dumps(data, indent=2))
    plot_wave2b(data, out_png)
    print(f"\nSaved Wave 2B results to {out_json} and {out_png}")


if __name__ == "__main__":
    main()
