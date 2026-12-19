"""Phase 6 Update 1 tests: Hybrid Search (ChromaDB + SQLite FTS5 + RRF) and Evaluation."""

from __future__ import annotations

import io
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import wave
import pytest
from PIL import Image, ImageDraw

from database.db import get_connection, init_db
from services.audio_service import save_audio_memory
from services.document_service import save_pdf_memory
from services.memory_service import (
    create_memory,
    delete_memory,
    update_memory,
)
from services.ocr_service import save_image_memory
from services.rag_service import NO_MEMORY_RESPONSE, ask_recallme
from services.search_service import (
    build_fts5_query,
    hybrid_search,
    keyword_search,
    reciprocal_rank_fusion,
)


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


def _make_pdf(text: str = "Phase 6 PDF") -> bytes:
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


@pytest.fixture()
def stores(tmp_path: Path) -> tuple[Path, Path, Path]:
    db_file = tmp_path / "hybrid.db"
    chroma_dir = tmp_path / "hybrid_chroma"
    uploads_dir = tmp_path / "hybrid_uploads"
    init_db(db_file)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return db_file, chroma_dir, uploads_dir


def test_empty_and_special_character_queries_safe(stores: tuple[Path, Path, Path]) -> None:
    """Empty strings, punctuation, and FTS5 reserved operators must not raise errors."""
    db_file, chroma_dir, _ = stores

    create_memory(
        title="SQL Error 404 Fix",
        original_content="Fix error_404 in nginx proxy config and SQL-101 query.",
        category="Career",
        tags="nginx, sql-101",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    assert build_fts5_query("") == ""
    assert build_fts5_query("   ???!!!---   ") == ""
    assert keyword_search("", db_path=db_file) == []
    assert keyword_search("???!!!", db_path=db_file) == []
    assert hybrid_search("", db_path=db_file, chroma_dir=chroma_dir) == []
    assert hybrid_search("???!!!", db_path=db_file, chroma_dir=chroma_dir) == []

    # FTS5 boolean operators & special symbols should be neutralized cleanly
    tricky = keyword_search(
        'SQL-101 AND (error_404) OR NOT "quoted" * : ^',
        db_path=db_file,
    )
    assert len(tricky) == 1


def test_rrf_fusion_deduplication_and_ranking_math() -> None:
    """RRF must deduplicate IDs, sum weighted 1/(k+rank), and preserve true semantic scores."""
    sem_hits = [
        {"memory_id": 10, "score": 0.82, "matched_text": "sem 10"},
        {"memory_id": 20, "score": 0.65, "matched_text": "sem 20"},
    ]
    kw_hits = [
        {"memory_id": 20, "bm25_score": -4.5, "matched_text": "kw 20"},
        {"memory_id": 30, "bm25_score": -2.1, "matched_text": "kw 30"},
    ]

    fused = reciprocal_rank_fusion(
        sem_hits, kw_hits, rrf_k=60, semantic_weight=1.0, keyword_weight=1.0
    )
    ids = [item["memory_id"] for item in fused]
    # Memory 20 appears in both (rank 2 semantic + rank 1 keyword) -> highest RRF score
    assert ids == [20, 10, 30]
    assert len(set(ids)) == 3

    item_20 = fused[0]
    expected_20 = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert item_20["rrf_score"] == pytest.approx(expected_20)
    assert item_20["semantic_score"] == pytest.approx(0.65)
    assert item_20["retrieval_sources"] == ["semantic", "keyword"]

    # Keyword-only hit must NOT invent a cosine similarity score
    item_30 = fused[2]
    assert item_30["semantic_score"] is None
    assert item_30["retrieval_sources"] == ["keyword"]


def test_existing_records_indexed_into_fts5_without_modifying_memories(
    tmp_path: Path,
) -> None:
    """Pre-existing SQLite records created before FTS5 must index cleanly without altering content."""
    db_file = tmp_path / "legacy.db"
    with sqlite3.connect(db_file) as conn:
        conn.executescript(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                original_content TEXT NOT NULL,
                extracted_text TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'Important Information',
                person TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'text',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE tags (id INTEGER PRIMARY KEY AUTOINCREMENT, tag_name TEXT NOT NULL UNIQUE);
            CREATE TABLE memory_tags (memory_id INTEGER NOT NULL, tag_id INTEGER NOT NULL, PRIMARY KEY (memory_id, tag_id));
            CREATE TABLE chat_history (id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT NOT NULL, answer TEXT NOT NULL, created_at TEXT NOT NULL);
            INSERT INTO memories (title, original_content, extracted_text, summary, category, person, source_type, created_at, updated_at)
            VALUES ('Legacy Note', 'Invoice INV-7741 paid for cloud hosting.', 'Invoice INV-7741 paid for cloud hosting.', 'Cloud invoice INV-7741', 'Finance', '', 'text', '2026-12-01T10:00:00+05:30', '2026-12-01T10:00:00+05:30');
            """
        )

    init_db(db_file)
    hits = keyword_search("INV-7741", db_path=db_file)
    assert len(hits) == 1
    assert hits[0]["memory_id"] == 1

    with get_connection(db_file) as conn:
        row = conn.execute("SELECT original_content FROM memories WHERE id = 1").fetchone()
    assert row["original_content"] == "Invoice INV-7741 paid for cloud hosting."


def test_new_edited_and_deleted_memory_sync_across_both_systems(
    stores: tuple[Path, Path, Path],
) -> None:
    """New, edited, and deleted memories must stay synchronized in both ChromaDB and FTS5."""
    db_file, chroma_dir, _ = stores

    mem = create_memory(
        title="Kubernetes Cluster Setup",
        original_content="Install kubectl and minikube for local testing.",
        category="Career",
        tags="k8s, devops",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # New memory searchable via keyword, semantic, and hybrid
    assert len(keyword_search("minikube", db_path=db_file)) == 1
    sem_res = hybrid_search(
        "local container orchestration setup",
        mode="semantic",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(sem_res) == 1 and sem_res[0]["memory"].id == mem.id
    hyb_res = hybrid_search(
        "minikube",
        mode="hybrid",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(hyb_res) == 1
    assert hyb_res[0]["retrieval_sources"] == ["semantic", "keyword"]

    # Edit memory: old token disappears, new token appears in both systems
    update_memory(
        memory_id=mem.id,
        title="Terraform Cloud Setup",
        original_content="Use terraform plan and apply for AWS infrastructure.",
        category="Career",
        tags="terraform, aws",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert keyword_search("minikube", db_path=db_file) == []
    assert len(keyword_search("terraform", db_path=db_file)) == 1
    hyb_after_edit = hybrid_search(
        "terraform infrastructure",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert len(hyb_after_edit) == 1
    assert hyb_after_edit[0]["memory"].title == "Terraform Cloud Setup"

    # Delete memory: gone from both FTS5 and ChromaDB
    assert delete_memory(mem.id, db_path=db_file, chroma_dir=chroma_dir) is True
    assert keyword_search("terraform", db_path=db_file) == []
    assert hybrid_search("terraform infrastructure", db_path=db_file, chroma_dir=chroma_dir) == []


def test_multimodal_hybrid_retrieval_and_rag_no_memory_fallback(
    stores: tuple[Path, Path, Path],
) -> None:
    """Hybrid search and RAG must retrieve across text, audio, image, and PDF + preserve fallback."""
    db_file, chroma_dir, uploads_dir = stores

    m_text = create_memory(
        title="Book Wish",
        original_content="Buy Clean Architecture by Robert Martin.",
        category="Shopping",
        tags="book",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m_audio = save_audio_memory(
        filename="sync.wav",
        file_bytes=_make_wav(),
        title="Mentor Call",
        transcript="Dr. Kavita Rao advised applying to ML fellowship code ML-2027.",
        category="Career",
        person="Dr. Kavita Rao",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    m_image = save_image_memory(
        filename="receipt.png",
        file_bytes=_make_png(),
        title="Hardware Receipt",
        extracted_text="Receipt SERIAL-9981 for Keychron K2 mechanical keyboard.",
        category="Finance",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )
    m_pdf = save_pdf_memory(
        filename="syllabus.pdf",
        file_bytes=_make_pdf("CS410 Exam on Graph Algorithms and Dijkstra"),
        title="CS410 Syllabus",
        extracted_text="CS410 Exam covers Graph Algorithms, Dijkstra, and Dynamic Programming.",
        category="Education",
        db_path=db_file,
        chroma_dir=chroma_dir,
        uploads_dir=uploads_dir,
    )

    assert hybrid_search("Clean Architecture", db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_text.id
    assert hybrid_search("ML-2027", db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_audio.id
    assert hybrid_search("SERIAL-9981", db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_image.id
    assert hybrid_search("Dijkstra", db_path=db_file, chroma_dir=chroma_dir)[0]["memory"].id == m_pdf.id

    fake_gemini = _FakeGeminiClient("Your Keychron K2 receipt has serial SERIAL-9981.")
    rag_hit = ask_recallme(
        question="What is the serial number on my Keychron keyboard receipt?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=fake_gemini,
    )
    assert rag_hit.found is True
    assert rag_hit.sources[0].title == "Hardware Receipt"
    assert rag_hit.sources[0].rrf_score is not None

    # Completely unrelated query must return exact no-memory fallback
    rag_miss = ask_recallme(
        question="What is my scuba diving license renewal date?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        api_key="fake-key",
        llm_client=fake_gemini,
    )
    assert rag_miss.found is False
    assert rag_miss.answer == NO_MEMORY_RESPONSE
    assert rag_miss.sources == []


def test_retrieval_evaluation_semantic_vs_hybrid(
    stores: tuple[Path, Path, Path],
) -> None:
    """Evaluate Semantic-Only vs Hybrid (RRF) on a fixed benchmark dataset (P@K, R@K, MRR)."""
    db_file, chroma_dir, uploads_dir = stores

    # Fixed realistic evaluation dataset across all 4 source types
    dataset = [
        ("python_course", create_memory(
            title="Friend Python Recommendation",
            original_content="Rohan suggested 100 Days of Code Python bootcamp on Udemy.",
            category="Education",
            person="Rohan",
            tags="python, udemy",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("invoice_id", save_image_memory(
            filename="inv.png",
            file_bytes=_make_png(),
            title="Laptop Repair Invoice",
            extracted_text="Repair ticket INV-4829 for AppleCare screen replacement costing 199 USD.",
            category="Finance",
            tags="invoice, repair",
            db_path=db_file,
            chroma_dir=chroma_dir,
            uploads_dir=uploads_dir,
        )),
        ("aws_cert", save_pdf_memory(
            filename="aws.pdf",
            file_bytes=_make_pdf("AWS-SAA-C03 Exam Voucher"),
            title="Cloud Certification Voucher",
            extracted_text="Exam code AWS-SAA-C03 expires November 30. Schedule via PearsonVUE.",
            category="Career",
            tags="aws, certification",
            db_path=db_file,
            chroma_dir=chroma_dir,
            uploads_dir=uploads_dir,
        )),
        ("doctor_appt", save_audio_memory(
            filename="clinic.wav",
            file_bytes=_make_wav(),
            title="Dental Checkup Voicemail",
            transcript="Appointment with Dr. Ananya Nair at SmileCare clinic on Tuesday at 11 AM.",
            category="Health and Fitness",
            person="Dr. Ananya Nair",
            db_path=db_file,
            chroma_dir=chroma_dir,
            uploads_dir=uploads_dir,
        )),
        ("book_wish", create_memory(
            title="Book to Buy",
            original_content="Want to purchase Designing Data-Intensive Applications by Martin Kleppmann.",
            category="Shopping",
            tags="book, systems",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("restaurant", create_memory(
            title="Colleague Lunch Tip",
            original_content="Priya recommended trying Burma Burma for vegetarian Burmese food.",
            category="Friends",
            person="Priya",
            tags="restaurant, lunch",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("sql_cte", create_memory(
            title="PostgreSQL Query Tip",
            original_content="Use recursive CTEs and EXPLAIN ANALYZE to tune slow PostgreSQL joins.",
            category="Education",
            tags="postgresql, sql",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("travel_pnr", create_memory(
            title="Bengaluru Flight Booking",
            original_content="IndiGo booking reference PNR-Q8X92M departing Terminal 2 at 06:15.",
            category="Travel",
            tags="flight, pnr",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("fitness_plan", create_memory(
            title="Half Marathon Training",
            original_content="Run 8 km tempo intervals every Wednesday morning at Cubbon Park.",
            category="Health and Fitness",
            tags="running, marathon",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
        ("project_idea", create_memory(
            title="Second Brain Feature Idea",
            original_content="Build offline voice memo indexing with Whisper and local vector search.",
            category="Ideas",
            tags="whisper, idea",
            db_path=db_file,
            chroma_dir=chroma_dir,
        )),
    ]
    id_by_key = {key: mem.id for key, mem in dataset}

    eval_queries = [
        # Semantic paraphrase queries
        ("Which programming course did my buddy suggest?", {id_by_key["python_course"]}),
        ("Where should I go for vegetarian dinner?", {id_by_key["restaurant"]}),
        ("Which systems engineering book did I want to buy?", {id_by_key["book_wish"]}),
        # Exact ID / code / proper-noun queries
        ("INV-4829", {id_by_key["invoice_id"]}),
        ("AWS-SAA-C03", {id_by_key["aws_cert"]}),
        ("PNR-Q8X92M", {id_by_key["travel_pnr"]}),
        ("Dr. Ananya Nair", {id_by_key["doctor_appt"]}),
        ("EXPLAIN ANALYZE PostgreSQL", {id_by_key["sql_cte"]}),
        # Mixed queries
        ("Cubbon Park running schedule", {id_by_key["fitness_plan"]}),
        ("Whisper voice memo indexing idea", {id_by_key["project_idea"]}),
    ]

    def _compute_metrics(mode: str, k: int = 3) -> dict[str, float]:
        precisions: list[float] = []
        recalls: list[float] = []
        recip_ranks: list[float] = []
        for q_text, rel_ids in eval_queries:
            hits = hybrid_search(
                query=q_text,
                top_k=k,
                mode=mode,
                min_semantic_score=0.0,
                db_path=db_file,
                chroma_dir=chroma_dir,
            )
            retrieved_ids = [h["memory"].id for h in hits]
            relevant_found = [mid for mid in retrieved_ids if mid in rel_ids]
            precisions.append(len(relevant_found) / k)
            recalls.append(len(relevant_found) / len(rel_ids))
            rr = 0.0
            for rank_idx, mid in enumerate(retrieved_ids, start=1):
                if mid in rel_ids:
                    rr = 1.0 / rank_idx
                    break
            recip_ranks.append(rr)
        n = len(eval_queries)
        return {
            f"P@{k}": sum(precisions) / n,
            f"R@{k}": sum(recalls) / n,
            "MRR": sum(recip_ranks) / n,
        }

    sem_metrics = _compute_metrics("semantic", k=3)
    hyb_metrics = _compute_metrics("hybrid", k=3)
    print(f"\nEVAL_METRICS semantic={sem_metrics} hybrid={hyb_metrics}")

    # Hybrid must match or outperform semantic-only on Recall@3 and MRR on this mixed dataset
    assert hyb_metrics["R@3"] >= sem_metrics["R@3"]
    assert hyb_metrics["MRR"] >= sem_metrics["MRR"]
    assert hyb_metrics["MRR"] >= 0.9
