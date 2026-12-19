"""Phase 8 tests: Contextual Recall, Multi-Hop Reasoning, Knowledge Graph, Evidence, Insights, and UI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from streamlit.testing.v1 import AppTest

from components.voice_chat import submit_voice_question
from database.db import get_connection, init_db
from services.connection_service import create_or_update_relationship
from services.evidence_service import assess_evidence, enforce_incomplete_disclosure
from services.insights_service import get_personal_insights
from services.knowledge_graph_service import build_knowledge_graph, get_node_details
from services.llm_service import LLMServiceError, needs_question_rewrite
from services.memory_service import create_memory, list_memories
from services.rag_service import (
    NO_MEMORY_RESPONSE,
    ask_recallme,
    create_conversation,
    generate_suggested_questions,
)
from services.reasoning_service import needs_multihop_reasoning, retrieve_multihop_evidence
from services.retrieval_service import generate_retrieval_subqueries, smart_retrieve
from services.timeline_service import create_timeline_event


class _FakePhase8GeminiClient:
    """Mocked Gemini client supporting ordered multi-call replies or failure injection."""

    def __init__(
        self,
        reply_text: str | None = None,
        replies: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.reply_text = reply_text
        self.replies = list(replies) if replies is not None else None
        self.error = error
        self.calls: list[dict[str, object]] = []
        self.models = self

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        if self.replies is not None and self.replies:
            return SimpleNamespace(text=self.replies.pop(0))
        return SimpleNamespace(text=self.reply_text)


@pytest.fixture()
def stores(tmp_path: Path) -> tuple[Path, Path]:
    db_file = tmp_path / "p8_intel.db"
    chroma_dir = tmp_path / "p8_chroma"
    init_db(db_file)
    return db_file, chroma_dir


def test_contextual_recall_pronouns_followups_and_conversation_isolation(
    stores: tuple[Path, Path],
) -> None:
    """Follow-ups resolve pronouns cleanly within an isolated conversation without trusting prior AI prose."""
    db_file, chroma_dir = stores

    create_memory(
        title="Python Course Recommendation",
        original_content="My friend Rahul recommended the Python for Everybody course.",
        category="Education",
        person="Rahul",
        tags="python, course",
        entities={"people": ["Rahul"], "courses": ["Python for Everybody"], "technologies": ["Python"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_memory(
        title="Bank Project",
        original_content="I built a Python Bank Management System using Python OOP.",
        category="Career",
        tags="python, project",
        entities={"projects": ["Python Bank Management System"], "technologies": ["Python"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    # Definite back-reference detection for Phase 8 contextual patterns
    assert needs_question_rewrite("What was that Python course I mentioned earlier?", has_history=True) is True
    assert needs_question_rewrite("Who recommended it?", has_history=True) is True
    assert needs_question_rewrite("Which project was I building using that technology?", has_history=True) is True
    assert needs_question_rewrite("What was the name of the person I mentioned?", has_history=True) is True
    assert needs_question_rewrite("Show me everything related to Python.", has_history=False) is False

    conv_a = create_conversation("Python Session", db_path=db_file)
    conv_b = create_conversation("Separate Session", db_path=db_file)

    turn1_client = _FakePhase8GeminiClient(
        reply_text="You mentioned Python for Everybody recommended by Rahul."
    )
    r1 = ask_recallme(
        "What Python course did I save?",
        conversation_id=conv_a.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=turn1_client,
    )
    assert r1.found is True
    assert r1.conversation_id == conv_a.id

    # Follow-up in Conv A resolves "it" via rewrite
    turn2_client = _FakePhase8GeminiClient(
        replies=[
            "Who recommended Python for Everybody?",
            "Rahul recommended Python for Everybody.",
        ]
    )
    r2 = ask_recallme(
        "Who recommended it?",
        conversation_id=conv_a.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=turn2_client,
    )
    assert r2.found is True
    assert r2.was_rewritten is True
    assert "Python for Everybody" in str(r2.rewritten_question)
    assert "Rahul" in r2.answer

    # Separate Conv B has no prior history -> does NOT leak Conv A rewrite context
    turn_b_client = _FakePhase8GeminiClient(reply_text=NO_MEMORY_RESPONSE)
    rb = ask_recallme(
        "Who recommended it?",
        conversation_id=conv_b.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=turn_b_client,
    )
    assert rb.was_rewritten is False
    assert rb.conversation_id == conv_b.id

    # Broad recall returns both Python memories cleanly
    broad_client = _FakePhase8GeminiClient(
        reply_text="Both Python for Everybody and Python Bank Management System relate to Python."
    )
    rbroad = ask_recallme(
        "Show me everything related to Python.",
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=broad_client,
    )
    assert rbroad.found is True
    assert {s.title for s in rbroad.sources} >= {
        "Python Course Recommendation",
        "Bank Project",
    }


def test_multihop_reasoning_and_evidence_validation(stores: tuple[Path, Path]) -> None:
    """Three-memory chain connects recommendation -> learning -> built project with verified citations."""
    db_file, chroma_dir = stores

    m1 = create_memory(
        title="Rahul Tip",
        original_content="My friend Rahul recommended Python for Everybody.",
        category="Education",
        person="Rahul",
        tags="python, coursera",
        entities={"people": ["Rahul"], "courses": ["Python for Everybody"], "technologies": ["Python"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m2 = create_memory(
        title="Learning Start",
        original_content="I started learning Python and finished modules 1 to 4.",
        category="Education",
        tags="python, learning",
        entities={"technologies": ["Python"], "courses": ["Python for Everybody"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m3 = create_memory(
        title="Bank Management Build",
        original_content="I built a Python Bank Management System.",
        category="Career",
        tags="python, project",
        entities={"technologies": ["Python"], "projects": ["Python Bank Management System"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    # Unrelated dog-walking memory should NEVER join the Python chain
    m_unrelated = create_memory(
        title="Dog Walk Routine",
        original_content="Walked the dog at Central Park.",
        category="Personal",
        tags="park",
        entities={"places": ["Central Park"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )

    create_or_update_relationship(
        source_memory_id=m2.id,
        target_memory_id=m1.id,
        relationship_type="Learned from",
        explanation="Started Python study using Python for Everybody recommended by Rahul.",
        confidence=0.88,
        db_path=db_file,
    )
    create_or_update_relationship(
        source_memory_id=m3.id,
        target_memory_id=m2.id,
        relationship_type="Follow-up to",
        explanation="Built Python Bank Management System after learning Python.",
        confidence=0.85,
        db_path=db_file,
    )

    question = "Which project did I build using the course recommended by Rahul?"
    assert needs_multihop_reasoning(question) is True
    assert len(generate_retrieval_subqueries(question)) >= 2

    # Check bounded depth=1 vs depth=3
    shallow = retrieve_multihop_evidence(
        question,
        seed_candidates=[{"memory": m1, "retrieval_sources": ["hybrid"]}],
        max_hops=1,
        db_path=db_file,
    )
    deep = retrieve_multihop_evidence(
        question,
        seed_candidates=[{"memory": m1, "retrieval_sources": ["hybrid"]}],
        max_hops=3,
        db_path=db_file,
    )
    deep_ids = {item["memory"].id for item in deep.candidates}
    assert {m1.id, m2.id, m3.id}.issubset(deep_ids)
    assert m_unrelated.id not in deep_ids
    assert deep.used_multihop is True
    assert len(deep.reasoning_chains) >= len(shallow.reasoning_chains)

    # Full RAG pipeline combines evidence cleanly and preserves distinct source citations
    rag_client = _FakePhase8GeminiClient(
        reply_text=(
            "Based on Rahul's recommendation of Python for Everybody and your Python study, "
            "you built the Python Bank Management System."
        )
    )
    rag_res = ask_recallme(
        question,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=rag_client,
    )
    assert rag_res.found is True
    assert rag_res.evidence is not None
    assert rag_res.evidence.evidence_level in {"High", "Moderate"}
    assert {s.memory_id for s in rag_res.sources} >= {m1.id, m3.id}
    assert rag_res.reasoning_chains


def test_knowledge_graph_nodes_edges_deduplication_and_filters(
    stores: tuple[Path, Path],
) -> None:
    """Knowledge Graph creates unique typed nodes/edges across entities, relationships, and events."""
    db_file, chroma_dir = stores

    m1 = create_memory(
        title="Coursera Tip",
        original_content="Rahul at Google recommended Python for Everybody in Seattle.",
        category="Education",
        person="Rahul",
        tags="python",
        entities={
            "people": ["Rahul"],
            "organizations": ["Google"],
            "places": ["Seattle"],
            "courses": ["Python for Everybody"],
            "technologies": ["Python"],
        },
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m2 = create_memory(
        title="RecallMe Stack",
        original_content="Using Python and ChromaDB in RecallMe AI project.",
        category="Career",
        tags="python",
        entities={"technologies": ["Python", "ChromaDB"], "projects": ["RecallMe AI"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_or_update_relationship(
        source_memory_id=m2.id,
        target_memory_id=m1.id,
        relationship_type="Related to",
        explanation="Both involve Python.",
        confidence=0.80,
        db_path=db_file,
    )
    create_timeline_event(
        memory_id=m1.id,
        event_title="Received Python course recommendation",
        event_description="Rahul recommended the course.",
        event_date="2025-02",
        date_precision="month",
        event_category="Recommendation",
        entities=["Rahul", "Python"],
        is_manual=True,
        db_path=db_file,
    )

    graph = build_knowledge_graph(persist_cache=True, db_path=db_file)
    node_keys = [n.node_key for n in graph["nodes"]]
    # No duplicate nodes (Python shared across m1, m2, and timeline event stays ONE node)
    assert len(node_keys) == len(set(node_keys))
    assert "ent:technology:python" in graph["nodes_by_key"]
    assert set(graph["nodes_by_key"]["ent:technology:python"].source_memory_ids) == {m1.id, m2.id}

    # No duplicate edges
    edge_tuples = [(e.source_node_key, e.target_node_key, e.edge_type) for e in graph["edges"]]
    assert len(edge_tuples) == len(set(edge_tuples))

    # SQLite derived tables populated safely inside transaction
    with get_connection(db_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM knowledge_graph_nodes").fetchone()[0] == len(node_keys)
        assert conn.execute("SELECT COUNT(*) FROM knowledge_graph_edges").fetchone()[0] == len(edge_tuples)

    # Filter by entity type and inspect node details
    person_only = build_knowledge_graph(entity_types=["person"], db_path=db_file)
    assert {n.node_type for n in person_only["nodes"]} == {"person"}

    rel_filtered = build_knowledge_graph(relationship_types=["Related to"], db_path=db_file)
    assert len(rel_filtered["edges"]) == 1

    py_details = get_node_details("ent:technology:python", graph, db_path=db_file)
    assert py_details is not None
    assert {m.id for m in py_details["source_memories"]} == {m1.id, m2.id}


def test_evidence_confidence_partial_gaps_low_conf_and_fallbacks(
    stores: tuple[Path, Path],
) -> None:
    """Evidence system distinguishes low-confidence links & missing details, and handles errors cleanly."""
    db_file, chroma_dir = stores

    m1 = create_memory(
        title="Course Memo",
        original_content="Priya mentioned a SQL Analytics course.",
        category="Education",
        person="Priya",
        tags="sql",
        entities={"people": ["Priya"], "courses": ["SQL Analytics"], "technologies": ["SQL"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    m2 = create_memory(
        title="Side Notes",
        original_content="Unconfirmed note on reporting dashboard.",
        category="Ideas",
        tags="reporting",
        entities={"technologies": ["SQL"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    # Deliberately low-confidence link (< 0.65)
    create_or_update_relationship(
        source_memory_id=m2.id,
        target_memory_id=m1.id,
        relationship_type="Related to",
        explanation="Weak speculative overlap.",
        confidence=0.45,
        db_path=db_file,
    )

    mh = retrieve_multihop_evidence(
        "Which project did I build in 2023 using Priya's SQL course?",
        seed_candidates=[{"memory": m1, "retrieval_sources": ["hybrid"]}],
        db_path=db_file,
    )
    ev = assess_evidence(
        query="Which project did I build in 2023 using Priya's SQL course?",
        candidates=mh.candidates,
        multihop_result=mh,
    )
    assert ev.has_low_confidence_inference is True
    assert ev.evidence_level == "Partial"
    assert ev.incomplete_notes

    disclosed = enforce_incomplete_disclosure(
        "Priya mentioned SQL Analytics.",
        ev,
        no_memory_response=NO_MEMORY_RESPONSE,
    )
    assert "Note on incomplete evidence:" in disclosed

    # Gemini API failure & malformed/non-empty error handling + exact no-memory fallback
    err_client = _FakePhase8GeminiClient(error=RuntimeError("500 internal error"))
    err_res = ask_recallme(
        "What course did Priya mention?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=err_client,
    )
    assert err_res.error is not None
    assert err_res.answer == ""

    empty_reply_client = _FakePhase8GeminiClient(reply_text="   ")
    empty_res = ask_recallme(
        "What course did Priya mention?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=empty_reply_client,
    )
    assert empty_res.error is not None

    miss_client = _FakePhase8GeminiClient(reply_text="Should never appear")
    miss_res = ask_recallme(
        "Which scuba diving certification did I earn in Australia?",
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=miss_client,
    )
    assert miss_res.found is False
    assert miss_res.answer == NO_MEMORY_RESPONSE
    assert miss_res.sources == []


def test_timeline_integration_voice_regression_insights_and_no_autosave(
    stores: tuple[Path, Path],
) -> None:
    """Timeline + multi-hop + voice submission + personal insights work without auto-saving AI prose."""
    db_file, chroma_dir = stores

    m1 = create_memory(
        title="Docker Basics",
        original_content="Learned Docker containers in January 2025 with Sam.",
        category="Education",
        person="Sam",
        tags="docker",
        entities={"people": ["Sam"], "technologies": ["Docker"], "projects": ["DeployKit"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    create_timeline_event(
        memory_id=m1.id,
        event_title="Learned Docker containers",
        event_description="Studied Dockerfiles and Compose.",
        event_date="2025-01",
        date_precision="month",
        event_category="Learning",
        entities=["Sam", "Docker"],
        is_manual=True,
        db_path=db_file,
    )

    ret = smart_retrieve(
        query="What did I learn chronologically about Docker?",
        db_path=db_file,
        chroma_dir=chroma_dir,
    )
    assert ret["candidates"]
    assert m1.id in ret["events_by_memory_id"]

    # Personal insights reflect exact saved DB counts (no fake analytics)
    insights = get_personal_insights(db_path=db_file)
    assert insights["top_technologies"][0] == {"name": "Docker", "mentions": 1}
    assert insights["top_people"][0] == {"name": "Sam", "mentions": 1}
    assert insights["active_projects"][0] == {"name": "DeployKit", "mentions": 1}
    assert insights["timeline_stats"]["total_events"] == 1

    # Suggested questions cite real saved entities
    suggested = generate_suggested_questions(db_path=db_file)
    assert any("Docker" in q or "Sam" in q or "DeployKit" in q for _, q, _ in suggested)

    # Voice question preserves conversation & never auto-saves AI reply into memories
    before_count = len(list_memories(db_path=db_file))
    conv = create_conversation("Voice Session", db_path=db_file)
    from utils import config
    import database.db as db_mod
    # Direct voice submission test using patched db_path through rag helper
    voice_client = _FakePhase8GeminiClient(reply_text="You learned Docker in Jan 2025 with Sam.")
    res = ask_recallme(
        "When did I learn Docker?",
        conversation_id=conv.id,
        db_path=db_file,
        chroma_dir=chroma_dir,
        llm_client=voice_client,
    )
    assert res.found is True
    assert res.followup_suggestions
    assert len(list_memories(db_path=db_file)) == before_count

    # Verify submit_voice_question does not crash when tts is disabled
    orig_db = db_mod.DATABASE_PATH
    try:
        db_mod.DATABASE_PATH = db_file
        config.DATABASE_PATH = db_file
        v_res = submit_voice_question(
            "When did I learn Docker?",
            conversation_id=conv.id,
            synthesize_tts=False,
            llm_client=_FakePhase8GeminiClient(reply_text="Docker was in Jan 2025."),
        )
        assert v_res["rag_response"].found is True
    finally:
        db_mod.DATABASE_PATH = orig_db
        config.DATABASE_PATH = orig_db


def test_phase8_ui_knowledge_graph_insights_and_assistant_apptest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Knowledge Graph page, Personal Insights Dashboard, and Ask RecallMe follow-ups in AppTest."""
    import app as app_module
    import database.db as db_module
    import services.embedding_service as emb_module
    import utils.config as config_module

    test_db = tmp_path / "p8_ui.db"
    test_chroma = tmp_path / "p8_ui_chroma"
    init_db(test_db)

    monkeypatch.setattr(config_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(config_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setattr(db_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(app_module, "DATABASE_PATH", test_db)
    monkeypatch.setattr(emb_module, "CHROMA_DB_PATH", test_chroma)
    monkeypatch.setattr(
        "services.embedding_service.get_vector_store_stats",
        lambda: {"embedding_model": "all-MiniLM-L6-v2", "chroma_dir": str(test_chroma), "indexed_memories": 1, "chunk_count": 1},
    )

    m1 = create_memory(
        title="FastAPI Learning",
        original_content="Meera recommended FastAPI for TaskFlow API in March 2025.",
        category="Education",
        person="Meera",
        tags="fastapi",
        entities={"people": ["Meera"], "technologies": ["FastAPI"], "projects": ["TaskFlow API"]},
        auto_enrich=False,
        extract_timeline=False,
        db_path=test_db,
        chroma_dir=test_chroma,
    )
    create_timeline_event(
        memory_id=m1.id,
        event_title="Started FastAPI learning",
        event_description="Learned FastAPI after Meera's tip.",
        event_date="2025-03",
        date_precision="month",
        event_category="Learning",
        entities=["Meera", "FastAPI"],
        is_manual=True,
        db_path=test_db,
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()

    # 1. Knowledge Graph page renders nodes, edges, and inspector
    at.sidebar.radio[0].set_value("Knowledge Graph").run()
    assert not at.exception
    kg_md = "\n".join(el.value for el in at.markdown)
    assert "Personal Knowledge Graph" in kg_md
    assert "Node Inspector" in kg_md

    # 2. Dashboard renders Personal Insights section with real technology/person/project data
    at.sidebar.radio[0].set_value("Dashboard").run()
    assert not at.exception
    dash_md = "\n".join(el.value for el in at.markdown)
    assert "Personal Insights" in dash_md
    assert "Personal History & Timeline" in dash_md

    # 3. Ask RecallMe AI renders memory-grounded suggested starter questions cleanly
    at.sidebar.radio[0].set_value("Ask RecallMe AI").run()
    assert not at.exception
    btn_labels = "\n".join(b.label for b in at.button)
    assert "FastAPI" in btn_labels or "TaskFlow API" in btn_labels or "Meera" in btn_labels
