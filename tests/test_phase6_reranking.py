"""Phase 6 Update 2 tests: Cross-Encoder Reranking & 3-Way Retrieval Evaluation."""

from __future__ import annotations

import io
import math
from pathlib import Path
import time
from types import SimpleNamespace
import wave
import pytest
from PIL import Image, ImageDraw

from components.theme import format_retrieval_badges
from database.db import init_db
from services.audio_service import save_audio_memory
from services.document_service import save_pdf_memory
from services.memory_service import create_memory
from services.ocr_service import save_image_memory
from services.rag_service import NO_MEMORY_RESPONSE, ask_recallme
import services.reranker_service as reranker_mod
from services.reranker_service import (
    clear_reranker_cache,
    get_reranker_cache_info,
    get_reranker_model,
    rerank_candidates,
)
from services.search_service import hybrid_search
from utils import config


def _make_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 400)
    return buf.getvalue()


def _make_png() -> bytes:
    img = Image.new("RGB", (200, 80), color=(255, 255, 255))
    ImageDraw.Draw(img).text((10, 20), "Receipt", fill=(0, 0, 0))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _make_pdf(text: str = "Phase 6 Rerank PDF") -> bytes:
    stream = f"BT\n/F1 12 Tf\n72 720 Td\n({text}) Tj\nET\n".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


class _FakeGeminiClient:
    def __init__(self, reply_text: str) -> None:
        self.calls: list[dict[str, object]] = []
        self._reply = reply_text
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(text=self._reply)


class _RuleBasedCrossEncoder:
    """Deterministic lightweight mock CrossEncoder for fast offline unit tests."""

    def __init__(self, keyword_boosts: dict[str, float] | None = None, base_score: float = -8.5) -> None:
        self.keyword_boosts = keyword_boosts or {}
        self.base_score = base_score
        self.predict_calls: list[dict[str, object]] = []

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> list[float]:
        self.predict_calls.append(
            {
                "num_pairs": len(pairs),
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
            }
        )
        scores: list[float] = []
        for query, doc in pairs:
            q_lower = query.lower()
            doc_lower = doc.lower()
            best = self.base_score
            for token, weight in self.keyword_boosts.items():
                tok_l = token.lower()
                if tok_l in q_lower and tok_l in doc_lower:
                    best = max(best, weight)
            scores.append(best)
        return scores


@pytest.fixture()
def stores(tmp_path: Path) -> tuple[Path, Path, Path]:
    db_file = tmp_path / "rerank.db"
    chroma_dir = tmp_path / "rerank_chroma"
    uploads_dir = tmp_path / "rerank_uploads"
    init_db(db_file)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return db_file, chroma_dir, uploads_dir


def test_lazy_loading_and_model_caching(
    stores: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CrossEncoder should load lazily only when needed and cache across calls."""
    db_file, chroma_dir, _ = stores
    clear_reranker_cache()
    load_counter = {"count": 0}

    class _CountingCE:
        def __init__(self, model_name: str, device: str = "cpu", local_files_only: bool = False) -> None:
            load_counter["count"] += 1
            self.model_name = model_name
            self.device = device

        def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16, show_progress_bar: bool = False) -> list[float]:
            return [2.5 for _ in pairs]

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", _CountingCE)

    # Empty candidate list must not load the model at all
    assert rerank_candidates("test query", []) == []
    assert load_counter["count"] == 0

    # Calling disabled or semantic-only search must not load CrossEncoder
    mem = create_memory(
        title="Caching Test Note",
        original_content="Verify lazy singleton CrossEncoder caching behavior.",
        category="Ideas",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    hybrid_search("Caching Test Note", mode="semantic", db_path=db_file, chroma_dir=chroma_dir)
    hybrid_search("Caching Test Note", mode="hybrid", rerank=False, db_path=db_file, chroma_dir=chroma_dir)
    assert load_counter["count"] == 0

    # Multiple hybrid reranked searches should load CrossEncoder only once and reuse cache
    m1 = get_reranker_model("mock/ce-model")
    m2 = get_reranker_model("mock/ce-model")
    assert m1 is m2
    assert load_counter["count"] == 1
    assert get_reranker_cache_info().hits >= 1

    res1 = hybrid_search("Caching Test Note", mode="hybrid", rerank=True, reranker_model=m1, db_path=db_file, chroma_dir=chroma_dir)
    assert len(res1) == 1 and res1[0]["memory"].id == mem.id
    assert res1[0]["reranked"] is True
    assert load_counter["count"] == 1
    clear_reranker_cache()


def test_reranking_order_and_score_metadata_preservation(
    stores: tuple[Path, Path, Path],
) -> None:
    """Reranking must reorder by Cross-Encoder score while preserving IDs, metadata, RRF, and semantic scores."""
    db_file, chroma_dir, _ = stores
    m_distractor = create_memory(
        title="General Meeting Room Policy",
        original_content="Book conference rooms on floor 3 via calendar.",
        category="Career",
        person="Alex",
        tags="policy, office",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m_target = create_memory(
        title="Friday Project Sync",
        original_content="Weekly architecture review with Sarah on Friday at 3 PM.",
        category="Career",
        person="Sarah",
        tags="sync, friday",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    candidates = [
        {
            "memory": m_distractor,
            "rrf_score": 0.0320,
            "semantic_score": 0.72,
            "bm25_score": -2.1,
            "semantic_rank": 1,
            "keyword_rank": 1,
            "retrieval_sources": ["semantic", "keyword"],
            "matched_text": "Book conference rooms",
        },
        {
            "memory": m_target,
            "rrf_score": 0.0155,
            "semantic_score": 0.54,
            "bm25_score": None,
            "semantic_rank": 2,
            "keyword_rank": None,
            "retrieval_sources": ["semantic"],
            "matched_text": "Weekly architecture review",
        },
    ]

    mock_ce = _RuleBasedCrossEncoder(
        keyword_boosts={"sarah": 6.4, "conference": -1.2},
        base_score=-5.0,
    )
    reranked = rerank_candidates(
        query="When is the architecture review with Sarah?",
        candidates=candidates,
        top_k=2,
        batch_size=8,
        reranker_model=mock_ce,
    )

    assert [item["memory"].id for item in reranked] == [m_target.id, m_distractor.id]
    assert mock_ce.predict_calls[0]["batch_size"] == 8

    top = reranked[0]
    assert top["memory"].title == "Friday Project Sync"
    assert top["memory"].person == "Sarah"
    assert top["memory"].tags == ["friday", "sync"]
    assert top["rrf_score"] == pytest.approx(0.0155)
    assert top["semantic_score"] == pytest.approx(0.54)
    assert top["rerank_score"] == pytest.approx(6.4)
    assert top["reranked"] is True
    assert top["retrieval_sources"] == ["semantic"]


def test_model_load_and_inference_failures_fallback_cleanly(
    stores: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading or inference failures must fall back gracefully to hybrid RRF order."""
    db_file, chroma_dir, _ = stores
    mem = create_memory(
        title="Fallback Verification",
        original_content="Passport renewal appointment is on October 14 at 10 AM.",
        category="Important Information",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # 1. Model load failure
    monkeypatch.setattr(
        reranker_mod,
        "get_reranker_model",
        lambda *args, **kwargs: (_ for _ in ()).throw(reranker_mod.RerankerLoadError("offline")),
    )
    load_fallback = hybrid_search(
        "Passport renewal appointment",
        mode="hybrid",
        rerank=True,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(load_fallback) == 1
    assert load_fallback[0]["memory"].id == mem.id
    assert load_fallback[0]["reranked"] is False
    assert load_fallback[0]["rerank_score"] is None

    # 2. Runtime inference failure & NaN score protection
    class _BrokenInferenceCE:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            raise RuntimeError("inference backend failure")

    inf_fallback = rerank_candidates(
        "Passport renewal",
        [{"memory": mem, "rrf_score": 0.02, "semantic_score": 0.8, "retrieval_sources": ["semantic"]}],
        reranker_model=_BrokenInferenceCE(),
    )
    assert len(inf_fallback) == 1
    assert inf_fallback[0]["reranked"] is False
    assert inf_fallback[0]["rerank_score"] is None

    class _NaNInferenceCE:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [math.nan for _ in pairs]

    nan_fallback = rerank_candidates(
        "Passport renewal",
        [{"memory": mem, "rrf_score": 0.02, "semantic_score": 0.8, "retrieval_sources": ["semantic"]}],
        reranker_model=_NaNInferenceCE(),
    )
    assert len(nan_fallback) == 1
    assert nan_fallback[0]["reranked"] is False


def test_rag_reranker_threshold_no_memory_fallback_and_citations(
    stores: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Threshold rejection skips Gemini completely; valid matches preserve citations without % confusion."""
    db_file, chroma_dir, _ = stores
    mem = create_memory(
        title="Dental Appointment",
        original_content="Dental checkup with Dr. Nair at SmileCare on Tuesday 11 AM.",
        category="Health and Fitness",
        person="Dr. Nair",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # Mock Cross-Encoder scoring relevant vs irrelevant
    ce = _RuleBasedCrossEncoder(keyword_boosts={"smilecare": 4.8}, base_score=-9.2)
    fake_llm = _FakeGeminiClient("Your checkup with Dr. Nair is Tuesday at 11 AM.")

    # Below threshold -> returns exact fallback AND never calls Gemini
    miss = ask_recallme(
        question="What is my scuba license number?",
        min_score=0.0,
        rerank=True,
        rerank_threshold=-6.0,
        reranker_model=ce,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=fake_llm,
    )
    assert miss.found is False
    assert miss.answer == NO_MEMORY_RESPONSE
    assert miss.sources == []
    assert len(fake_llm.calls) == 0

    # Above threshold -> calls Gemini once and exposes clean SourceReference + badge formatting
    hit = ask_recallme(
        question="When is my SmileCare dental checkup?",
        rerank=True,
        rerank_threshold=-6.0,
        reranker_model=ce,
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=fake_llm,
    )
    assert hit.found is True
    assert len(fake_llm.calls) == 1
    assert len(hit.sources) == 1
    src = hit.sources[0]
    assert src.memory_id == mem.id
    assert src.reranked is True
    assert src.rerank_score == pytest.approx(4.8)
    assert src.rrf_score is not None

    badges = format_retrieval_badges(
        retrieval_sources=src.retrieval_sources,
        semantic_score=src.score,
        rrf_score=src.rrf_score,
        rerank_score=src.rerank_score,
        reranked=src.reranked,
    )
    assert "Semantic + Keyword" in badges
    assert "Reranked" in badges
    assert "Relevance +4.80" in badges
    assert "%" not in badges

    # Respect RERANKER_ENABLED=False toggle
    monkeypatch.setattr(config, "RERANKER_ENABLED", False)
    off_res = hybrid_search("SmileCare", mode="hybrid", db_path=db_file, chroma_dir=chroma_dir)
    assert len(off_res) == 1
    assert off_res[0]["reranked"] is False
    assert off_res[0]["rerank_score"] is None


def test_multimodal_retrieval_and_modes_with_reranker(
    stores: tuple[Path, Path, Path],
) -> None:
    """Text, audio, image, and PDF retrieval + semantic/keyword modes remain intact."""
    db_file, chroma_dir, uploads_dir = stores

    m_text = create_memory(
        title="System Design Book",
        original_content="Buy Designing Data-Intensive Applications by Martin Kleppmann.",
        category="Shopping",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m_audio = save_audio_memory(
        filename="memo.wav",
        file_bytes=_make_wav(),
        title="Clinic Voice Memo",
        transcript="Refill prescription RX-7741 at GreenCross pharmacy.",
        category="Health and Fitness",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    m_image = save_image_memory(
        filename="bill.png",
        file_bytes=_make_png(),
        title="Monitor Receipt",
        extracted_text="Dell UltraSharp warranty tag TAG-4402.",
        category="Finance",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    m_pdf = save_pdf_memory(
        filename="cert.pdf",
        file_bytes=_make_pdf("Kubernetes CKA-2026 Syllabus"),
        title="CKA Exam Guide",
        extracted_text="Exam code CKA-2026 covers etcd backup and network policies.",
        category="Education",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )

    ce = _RuleBasedCrossEncoder(
        keyword_boosts={"kleppmann": 5.0, "rx-7741": 5.5, "tag-4402": 5.8, "cka-2026": 6.0},
        base_score=-9.0,
    )

    assert hybrid_search("Kleppmann book", mode="hybrid", rerank=True, reranker_model=ce, db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_text.id
    assert hybrid_search("RX-7741", mode="hybrid", rerank=True, reranker_model=ce, db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_audio.id
    assert hybrid_search("TAG-4402", mode="hybrid", rerank=True, reranker_model=ce, db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_image.id
    assert hybrid_search("CKA-2026", mode="hybrid", rerank=True, reranker_model=ce, db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_pdf.id

    # Semantic-only and keyword-only modes remain functional and un-reranked by default
    sem_only = hybrid_search("etcd backup", mode="semantic", db_path=db_file, chroma_dir=chroma_dir)
    assert sem_only[0]["memory"].id == m_pdf.id
    assert sem_only[0]["reranked"] is False

    kw_only = hybrid_search("TAG-4402", mode="keyword", db_path=db_file, chroma_dir=chroma_dir)
    assert kw_only[0]["memory"].id == m_image.id
    assert kw_only[0]["reranked"] is False


def test_retrieval_evaluation_three_way_comparison(
    stores: tuple[Path, Path, Path],
) -> None:
    """Evaluate Semantic-only vs Hybrid (no rerank) vs Hybrid + Cross-Encoder Reranking."""
    db_file, chroma_dir, uploads_dir = stores
    clear_reranker_cache()

    # Realistic 15-memory evaluation corpus with hard entity/keyword distractors across modalities
    entries = [
        ("python_course", create_memory(
            title="Python Bootcamp Tip",
            original_content="Rohan recommended 100 Days of Code Python bootcamp on Udemy.",
            category="Education",
            person="Rohan",
            tags="python, udemy",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("python_distractor", create_memory(
            title="Python Style Guide",
            original_content="Follow PEP 8 formatting rules and type annotations in Python repositories.",
            category="Career",
            tags="python, pep8",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("doctor_vitamin", create_memory(
            title="Vitamin Deficiency Note",
            original_content="Dr. Mehta advised taking Vitamin D3 1000 IU daily after breakfast.",
            category="Health and Fitness",
            person="Dr. Mehta",
            tags="vitamin, health",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("doctor_distractor", create_memory(
            title="Doctor Clinic Hours",
            original_content="General doctor reception desk opens Monday to Saturday at 9 AM for clinic visits.",
            category="Health and Fitness",
            tags="doctor, clinic",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("invoice_id", save_image_memory(
            filename="inv.png",
            file_bytes=_make_png(),
            title="Screen Repair Receipt",
            extracted_text="Repair ticket INV-4829 for AppleCare screen replacement costing 199 USD.",
            category="Finance",
            tags="invoice, repair",
            db_path=db_file,
            chroma_dir=chroma_dir,
            uploads_dir=uploads_dir,
        )),
        ("invoice_distractor", create_memory(
            title="Monthly Expense Process",
            original_content="Submit software reimbursement invoices before the 25th of every month.",
            category="Finance",
            tags="invoice, reimbursement",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("aws_cert", save_pdf_memory(
            filename="aws.pdf",
            file_bytes=_make_pdf("AWS-SAA-C03 Voucher"),
            title="AWS Exam Voucher",
            extracted_text="Voucher AWS-SAA-C03 expires November 30. Book exam via PearsonVUE.",
            category="Career",
            tags="aws, certification",
            db_path=db_file,
            chroma_dir=chroma_dir,
            uploads_dir=uploads_dir,
        )),
        ("dental_appt", save_audio_memory(
            filename="clinic.wav",
            file_bytes=_make_wav(),
            title="SmileCare Dental Voicemail",
            transcript="Dental cleaning appointment with Dr. Ananya Nair at SmileCare on Tuesday at 11 AM.",
            category="Health and Fitness",
            person="Dr. Ananya Nair",
            tags="dentist, appointment",
            db_path=db_file,
            chroma_dir=chroma_dir,
            uploads_dir=uploads_dir,
        )),
        ("lunch_spot", create_memory(
            title="Colleague Lunch Tip",
            original_content="Priya recommended Burma Burma restaurant for vegetarian Burmese food.",
            category="Friends",
            person="Priya",
            tags="restaurant, vegetarian",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("lunch_distractor", create_memory(
            title="Office Pantry Notice",
            original_content="Colleague lunch catering arrives in the cafeteria at 1 PM on Wednesdays.",
            category="Daily Tasks",
            tags="lunch, office",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("book_wish", create_memory(
            title="Engineering Book List",
            original_content="Want to buy Designing Data-Intensive Applications by Martin Kleppmann.",
            category="Shopping",
            tags="book, distributed",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("sql_cte", create_memory(
            title="Database Performance Tip",
            original_content="Use recursive CTEs and EXPLAIN ANALYZE to inspect slow PostgreSQL queries.",
            category="Education",
            tags="postgresql, sql",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("flight_pnr", create_memory(
            title="Flight Confirmation",
            original_content="IndiGo booking PNR-Q8X92M departs Terminal 2 at 06:15 for Bengaluru.",
            category="Travel",
            tags="flight, pnr",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("passport_distractor", create_memory(
            title="Travel Document Checklist",
            original_content="Pack boarding pass, charger, neck pillow, and travel adapter for flights.",
            category="Travel",
            tags="travel, packing",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("run_plan", create_memory(
            title="Cubbon Park Training",
            original_content="Run 8 km tempo intervals Wednesday mornings at Cubbon Park.",
            category="Health and Fitness",
            tags="running, training",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
    ]
    id_by_key = {k: m.id for k, m in entries}

    eval_queries = [
        ("Which Python course did Rohan recommend?", {id_by_key["python_course"]}),
        ("What dosage of Vitamin D3 did my doctor advise?", {id_by_key["doctor_vitamin"]}),
        ("How much did repair ticket INV-4829 cost?", {id_by_key["invoice_id"]}),
        ("When does voucher AWS-SAA-C03 expire?", {id_by_key["aws_cert"]}),
        ("When is my dental cleaning with Dr. Ananya Nair?", {id_by_key["dental_appt"]}),
        ("Where did Priya suggest going for vegetarian Burmese food?", {id_by_key["lunch_spot"]}),
        ("Who wrote Designing Data-Intensive Applications?", {id_by_key["book_wish"]}),
        ("Which SQL command inspects slow PostgreSQL queries?", {id_by_key["sql_cte"]}),
        ("What terminal does booking PNR-Q8X92M depart from?", {id_by_key["flight_pnr"]}),
        ("How many kilometers are in Wednesday morning Cubbon Park runs?", {id_by_key["run_plan"]}),
    ]

    def _run_eval(mode: str, rerank_flag: bool, k: int = 3) -> dict[str, float]:
        precisions: list[float] = []
        recalls: list[float] = []
        rrs: list[float] = []
        started = time.perf_counter()
        for q_text, rel_ids in eval_queries:
            hits = hybrid_search(
                query=q_text,
                top_k=k,
                min_semantic_score=0.0,
                mode=mode,
                rerank=rerank_flag,
                candidate_top_k=12,
                rerank_batch_size=16,
                db_path=db_file,
                chroma_dir=chroma_dir,
            )
            ids = [h["memory"].id for h in hits]
            rel_hits = [mid for mid in ids if mid in rel_ids]
            precisions.append(len(rel_hits) / k)
            recalls.append(len(rel_hits) / len(rel_ids))
            rr = 0.0
            for idx, mid in enumerate(ids, start=1):
                if mid in rel_ids:
                    rr = 1.0 / idx
                    break
            rrs.append(rr)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        n = len(eval_queries)
        return {
            f"P@{k}": round(sum(precisions) / n, 4),
            f"R@{k}": round(sum(recalls) / n, 4),
            "MRR": round(sum(rrs) / n, 4),
            "total_ms": round(elapsed_ms, 1),
        }

    # Ensure real cached model works offline inside sandbox
    get_reranker_model(config.RERANKER_MODEL)
    sem_eval = _run_eval("semantic", rerank_flag=False, k=3)
    hyb_no_rr = _run_eval("hybrid", rerank_flag=False, k=3)
    hyb_with_rr = _run_eval("hybrid", rerank_flag=True, k=3)

    print(
        f"\nEVAL_3WAY model={config.RERANKER_MODEL} "
        f"semantic={sem_eval} hybrid_no_rerank={hyb_no_rr} hybrid_reranked={hyb_with_rr}"
    )

    assert hyb_with_rr["R@3"] >= sem_eval["R@3"]
    assert hyb_with_rr["MRR"] >= hyb_no_rr["MRR"]
    assert hyb_with_rr["MRR"] >= 0.9
