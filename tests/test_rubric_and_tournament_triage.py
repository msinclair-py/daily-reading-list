from __future__ import annotations

import json
from datetime import date
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list.agents import triage_papers
from daily_reading_list.config import (
    CurationSettings,
    EnvAuthConfig,
    ModelProfile,
    ResolvedStageModel,
)
from daily_reading_list.domain import (
    Brief,
    Digest,
    DigestPaper,
    ExtendedSummary,
    Paper,
    PaperTriageAssessment,
    Topic,
    compute_rubric_score,
)
from daily_reading_list.renderer import render_digest_page
from daily_reading_list.sources._common import normalize_publication_type
from tests.support import extract_initial_user_prompt


def _make_stage_model(respond: Any) -> ResolvedStageModel:
    profile = ModelProfile(
        provider="openai_compatible",
        model="test-triage-model",
        base_url="https://example.invalid/v1",
        structured_output_mode="prompted",
        supports_tools=False,
        auth=EnvAuthConfig(type="env", env_var="OPENAI_API_KEY"),
    )
    return ResolvedStageModel(
        profile=profile,
        model=FunctionModel(respond, profile=profile.to_pydantic_ai_profile()),
    )


def _paper(
    paper_id: str,
    *,
    title: str,
    topic_name: str,
    publication_type: str | None = "research_article",
    source: str = "Nature Methods (OpenAlex)",
) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=["Ada Lovelace"],
        published_date=date(2026, 12, 24),
        source=source,
        abstract=f"Abstract for {title}.",
        canonical_url=f"https://example.org/{paper_id}",
        candidate_topics=[topic_name],
        publication_type=publication_type,
    )


def test_rubric_score_derivation_and_hard_floors_reject_off_topic_and_low_quality_papers() -> None:
    # Deterministic half-up 50/50 average overrides inconsistent LLM arithmetic
    assessment = PaperTriageAssessment.model_validate(
        {
            "paper_id": "2612.00001",
            "topical_fit": 7,
            "quality_and_novelty": 6,
            "relevance_score": 10,  # intentionally wrong; must be overwritten to 7
            "matched_topics": ["Biophysics"],
            "rationale": "Solid fit and methods.",
        }
    )
    assert assessment.relevance_score == compute_rubric_score(topical_fit=7, quality_and_novelty=6)
    assert assessment.relevance_score == 7

    topic = Topic(
        name="Biophysics",
        intent="Novel molecular dynamics methods and free-energy calculations.",
        keywords=["molecular dynamics"],
    )
    candidates = [
        _paper("2612.00001", title="Great Off-Topic Paper", topic_name="Biophysics"),
        _paper("2612.00002", title="Low-Quality On-Topic Review", topic_name="Biophysics", publication_type="review"),
        _paper("2612.00003", title="Strong Primary Research", topic_name="Biophysics"),
    ]

    scores = {
        "2612.00001": (5, 10),  # avg 8, but fails min_topical_fit=7
        "2612.00002": (9, 5),   # avg 7, but fails min_quality_score=6
        "2612.00003": (8, 8),   # avg 8, passes both floors
    }

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        prompt_text = extract_initial_user_prompt(messages)
        payload = json.loads(prompt_text)
        assert "candidate_papers" in payload
        # Verify publication_type is passed to Triage
        by_id = {p["paper_id"]: p for p in payload["candidate_papers"]}
        assert by_id["2612.00002"]["publication_type"] == "review"
        return ModelResponse(
            parts=[
                TextPart(
                    content=json.dumps(
                        {
                            "assessments": [
                                {
                                    "paper_id": p["paper_id"],
                                    "topical_fit": scores[p["paper_id"]][0],
                                    "quality_and_novelty": scores[p["paper_id"]][1],
                                    "relevance_score": 9,
                                    "matched_topics": ["Biophysics"],
                                    "rationale": "Rubric evaluated.",
                                }
                                for p in payload["candidate_papers"]
                            ]
                        }
                    )
                )
            ]
        )

    settings = CurationSettings()
    assert settings.min_topical_fit == 7
    assert settings.min_quality_score == 6

    scored_ids, selected = triage_papers(
        stage_model=_make_stage_model(respond),
        topics=[topic],
        candidates=candidates,
        batch_size=18,
        min_relevance_score=settings.min_relevance_score,
        min_topical_fit=settings.min_topical_fit,
        min_quality_score=settings.min_quality_score,
        limit=12,
    )
    assert set(scored_ids) == {"2612.00001", "2612.00002", "2612.00003"}
    # Quality over quota: only the 1 Paper clearing both floors is selected
    assert [item.paper.paper_id for item in selected] == ["2612.00003"]
    assert selected[0].assessment.topical_fit == 8
    assert selected[0].assessment.quality_and_novelty == 8
    assert selected[0].assessment.relevance_score == 8


def test_pass2_tournament_reranks_ties_vetoes_weak_finalist_and_falls_back_gracefully() -> None:
    topic = Topic(
        name="ML Biology",
        intent="Foundation models for protein structure and function.",
        keywords=["protein"],
    )
    candidates = [
        _paper("2612.10001", title="Alpha Tied Paper", topic_name="ML Biology"),
        _paper("2612.10002", title="Narrative Review Finalist", topic_name="ML Biology", publication_type="review"),
        _paper("2612.10003", title="Zeta Stronger Paper", topic_name="ML Biology"),
    ]

    rerank_calls = 0

    def respond_rerank(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal rerank_calls
        prompt_text = extract_initial_user_prompt(messages)
        payload = json.loads(prompt_text)
        if "candidate_papers" in payload:
            return ModelResponse(
                parts=[
                    TextPart(
                        content=json.dumps(
                            {
                                "assessments": [
                                    {
                                        "paper_id": p["paper_id"],
                                        "topical_fit": 8,
                                        "quality_and_novelty": 8,
                                        "relevance_score": 8,
                                        "matched_topics": ["ML Biology"],
                                        "rationale": "Pass 1 tie.",
                                    }
                                    for p in payload["candidate_papers"]
                                ]
                            }
                        )
                    )
                ]
            )
        assert "finalist_papers" in payload
        rerank_calls += 1
        return ModelResponse(
            parts=[
                TextPart(
                    content=json.dumps(
                        {
                            "rankings": [
                                {
                                    "paper_id": "2612.10003",
                                    "rank": 1,
                                    "topical_fit": 9,
                                    "quality_and_novelty": 9,
                                    "vetoed": False,
                                    "rationale": "Clear methodological breakthrough.",
                                },
                                {
                                    "paper_id": "2612.10001",
                                    "rank": 2,
                                    "topical_fit": 8,
                                    "quality_and_novelty": 7,
                                    "vetoed": False,
                                    "rationale": "Solid secondary pick.",
                                },
                                {
                                    "paper_id": "2612.10002",
                                    "rank": 3,
                                    "topical_fit": 8,
                                    "quality_and_novelty": 5,
                                    "vetoed": True,
                                    "rationale": "Generic narrative review vetoed in head-to-head.",
                                },
                            ]
                        }
                    )
                )
            ]
        )

    warnings: list[str] = []
    _, selected = triage_papers(
        stage_model=_make_stage_model(respond_rerank),
        topics=[topic],
        candidates=candidates,
        batch_size=18,
        min_relevance_score=7,
        min_topical_fit=7,
        min_quality_score=6,
        limit=12,
        warnings_out=warnings,
    )
    assert rerank_calls == 1
    assert warnings == []
    # Zeta promoted to #1 over Alpha; Review vetoed completely
    assert [item.paper.paper_id for item in selected] == ["2612.10003", "2612.10001"]
    assert selected[0].comparative_rank == 1
    assert selected[0].assessment.relevance_score == 9
    assert selected[1].comparative_rank == 2
    assert selected[1].assessment.relevance_score == 8

    # Now verify graceful fallback when Pass 2 fails with invalid output
    def respond_pass2_fails(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        prompt_text = extract_initial_user_prompt(messages)
        payload = json.loads(prompt_text)
        if "candidate_papers" in payload:
            return ModelResponse(
                parts=[
                    TextPart(
                        content=json.dumps(
                            {
                                "assessments": [
                                    {
                                        "paper_id": p["paper_id"],
                                        "topical_fit": 8,
                                        "quality_and_novelty": 8,
                                        "relevance_score": 8,
                                        "matched_topics": ["ML Biology"],
                                        "rationale": "Pass 1 ok.",
                                    }
                                    for p in payload["candidate_papers"]
                                ]
                            }
                        )
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="not valid json at all")])

    fallback_warnings: list[str] = []
    _, fallback_selected = triage_papers(
        stage_model=_make_stage_model(respond_pass2_fails),
        topics=[topic],
        candidates=candidates,
        batch_size=18,
        min_relevance_score=7,
        min_topical_fit=7,
        min_quality_score=6,
        limit=12,
        warnings_out=fallback_warnings,
    )
    assert len(fallback_selected) == 3
    assert len(fallback_warnings) == 1
    assert "Pass 2 comparative Triage rerank failed" in fallback_warnings[0]


def test_publication_type_normalization_and_card_ui_rubric_breakdown() -> None:
    assert normalize_publication_type(["Journal Article", "Review"]) == "review"
    assert normalize_publication_type("posted-content") == "preprint"
    assert normalize_publication_type("article") == "research_article"
    assert normalize_publication_type("Editorial") == "editorial"
    assert normalize_publication_type("Letter") == "commentary"
    assert normalize_publication_type(None) is None

    paper_with_rubric = DigestPaper(
        paper=_paper("2612.20001", title="Rubric Paper", topic_name="Biophysics", publication_type="preprint"),
        matched_topics=["Biophysics"],
        relevance_score=9,
        topical_fit=9,
        quality_and_novelty=8,
        triage_rationale="Strong fit and novel method.",
        brief=Brief(takeaway="Brief takeaway."),
        extended_summary=ExtendedSummary(
            problem_and_motivation="Motivation.",
            methodology_and_approach="Method.",
            key_findings="Findings.",
            limitations_and_caveats="Abstract Only caveats.",
            topic_relevance="Relevant to Biophysics.",
        ),
    )
    legacy_paper = DigestPaper(
        paper=_paper("2612.20002", title="Legacy Paper", topic_name="Biophysics", publication_type=None),
        matched_topics=["Biophysics"],
        relevance_score=8,
        triage_rationale="Legacy rationale.",
        brief=Brief(takeaway="Legacy takeaway."),
        extended_summary=ExtendedSummary(
            problem_and_motivation="Motivation.",
            methodology_and_approach="Method.",
            key_findings="Findings.",
            limitations_and_caveats="Abstract Only caveats.",
            topic_relevance="Relevant to Biophysics.",
        ),
    )

    from datetime import UTC, datetime

    html = render_digest_page(
        digest=Digest(
            digest_date=date(2026, 12, 24),
            generated_at=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
            papers=[paper_with_rubric, legacy_paper],
        ),
        archive_dates=[date(2026, 12, 24)],
    )
    assert "data-rubric-breakdown" in html
    assert "Fit 9 &middot; Quality 8" in html
    assert "data-publication-type" in html
    assert "Preprint" in html
    assert "Legacy Paper" in html
