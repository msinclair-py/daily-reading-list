from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from tests.support import (
    StubModelHarness,
    arxiv_entry,
    build_arxiv_atom_feed,
    multi_source_transport,
    write_workspace_configs,
)
from tests.support import extract_csrf_token as _extract_csrf
from tests.support import extract_printed_password as _extract_password
from tests.test_web_reader_and_layouts import _FlipCardDomInspector


def test_dual_mode_profile_topics_editor_validation_cloning_and_malformed_json_recovery(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shared_topics = [
        {
            "name": "Computational Drug Design",
            "intent": "Free-energy perturbation, docking, and scaffold-preserving lead optimization.",
            "keywords": ["free energy perturbation", "molecular docking"],
            "exclude_keywords": ["clinical trial"],
            "max_papers": 5,
        }
    ]
    write_workspace_configs(tmp_path, topics=shared_topics)

    now = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)
    runner = HarnessRunner(workspace_dir=tmp_path, env={}, clock=lambda: now)
    assert main(("profile", "create", "rostova"), runner=runner) == 0
    password = _extract_password(capsys.readouterr().out)

    client = TestClient(runner.create_web_app(), base_url="http://127.0.0.1:8000")

    # 1. Unauthenticated GET /profile/topics redirects to /login?next=/profile/topics;
    #    GET /profile/topics.json requires authentication
    unauth = client.get("/profile/topics", follow_redirects=False)
    assert unauth.status_code in (302, 303)
    assert unauth.headers["location"] == "/login?next=/profile/topics"
    assert client.get("/profile/topics.json").status_code == 401

    # Sign in as @rostova
    assert (
        client.post(
            "/login",
            data={"handle": "rostova", "password": password, "next": "/profile/topics"},
            follow_redirects=False,
        ).status_code
        == 303
    )

    page = client.get("/profile/topics")
    assert page.status_code == 200
    # Shared Topics picker exposes global "Computational Drug Design" for one-click cloning
    assert "Computational Drug Design" in page.text
    assert "Clone from Shared Topics" in page.text
    csrf = _extract_csrf(page.text)

    # 2. Save structured cards (with normalization: trimming & case-insensitive keyword dedup)
    save_cards = client.post(
        "/profile/topics",
        data={
            "csrf_token": csrf,
            "editor_mode": "cards",
            "topic_name": ["  Membrane Permeation  ", "Kinase Allostery"],
            "topic_intent": [
                "  Path-adaptive metadynamics for cyclic peptides.  ",
                "Cryptic alphaC-helix kinase pockets.",
            ],
            "topic_keywords": [
                "  metadynamics , Lipid Bilayer, METADYNAMICS ",
                "cryptic pocket\nallosteric kinase",
            ],
            "topic_exclude_keywords": ["  liposome  , LIPOSOME ", ""],
            "topic_max_papers": ["2", ""],
        },
        follow_redirects=False,
    )
    assert save_cards.status_code == 303
    topics_path = tmp_path / "data" / "profiles" / "rostova" / "topics.json"
    saved_doc = json.loads(topics_path.read_text(encoding="utf-8"))
    assert saved_doc == {
        "topics": [
            {
                "name": "Membrane Permeation",
                "intent": "Path-adaptive metadynamics for cyclic peptides.",
                "keywords": ["metadynamics", "Lipid Bilayer"],
                "exclude_keywords": ["liposome"],
                "max_papers": 2,
            },
            {
                "name": "Kinase Allostery",
                "intent": "Cryptic alphaC-helix kinase pockets.",
                "keywords": ["cryptic pocket", "allosteric kinase"],
                "exclude_keywords": [],
            },
        ]
    }
    saved_bytes_before_invalid = topics_path.read_bytes()

    # Authenticated GET /profile/topics.json returns downloadable JSON
    dl_resp = client.get("/profile/topics.json")
    assert dl_resp.status_code == 200
    assert dl_resp.json() == saved_doc

    # 3. Invalid submissions return 422 inline errors, preserve unsaved input, and write zero disk changes:
    #    (a) Duplicate case-insensitive Topic names
    dup_resp = client.post(
        "/profile/topics",
        data={
            "csrf_token": csrf,
            "editor_mode": "raw",
            "raw_json": json.dumps(
                {
                    "topics": [
                        {
                            "name": "Kinase Allostery",
                            "intent": "Unsaved custom intent A",
                            "keywords": ["kinase"],
                        },
                        {
                            "name": "kinase allostery",
                            "intent": "Unsaved custom intent B",
                            "keywords": ["allostery"],
                        },
                    ]
                }
            ),
        },
    )
    assert dup_resp.status_code == 422
    assert "duplicate" in dup_resp.text.lower()
    assert "Unsaved custom intent B" in dup_resp.text
    assert topics_path.read_bytes() == saved_bytes_before_invalid

    #    (b) Overlapping inclusion & exclusion keywords
    overlap_resp = client.post(
        "/profile/topics",
        data={
            "csrf_token": csrf,
            "editor_mode": "raw",
            "raw_json": json.dumps(
                {
                    "topics": [
                        {
                            "name": "Valid Name",
                            "intent": "Unsaved overlap intent",
                            "keywords": ["Metadynamics", "bilayer"],
                            "exclude_keywords": ["metadynamics"],
                        }
                    ]
                }
            ),
        },
    )
    assert overlap_resp.status_code == 422
    assert "overlap" in overlap_resp.text.lower()
    assert "Unsaved overlap intent" in overlap_resp.text
    assert topics_path.read_bytes() == saved_bytes_before_invalid

    #    (c) Blank keywords, out-of-range max_papers (7), > 8 Topics, and forbidden settings/rss_feeds
    for bad_payload in (
        {"topics": [{"name": "T1", "intent": "Intent", "keywords": ["valid", "   "]}]},
        {"topics": [{"name": "T1", "intent": "Intent", "keywords": ["k1"], "max_papers": 7}]},
        {
            "topics": [
                {"name": f"Topic {idx}", "intent": "Intent", "keywords": [f"kw{idx}"]}
                for idx in range(9)
            ]
        },
        {
            "settings": {"rss_feeds": ["http://169.254.169.254/latest/meta-data"]},
            "topics": [],
        },
    ):
        bad_resp = client.post(
            "/profile/topics",
            data={
                "csrf_token": csrf,
                "editor_mode": "raw",
                "raw_json": json.dumps(bad_payload),
            },
        )
        assert bad_resp.status_code == 422
        assert topics_path.read_bytes() == saved_bytes_before_invalid

    # 4. Malformed on-disk JSON recovery (200 OK instead of 500, prefilled raw text, reset-to-empty,
    #    and immediate clearing of malformed-JSON `last_curation_error` on valid save)
    corrupted_text = '{\n  "topics": [\n    {"name": "Broken Manual Edit", INVALID_SYNTAX\n'
    topics_path.write_text(corrupted_text, encoding="utf-8")
    with sqlite3.connect(tmp_path / "data" / "digests.sqlite3") as conn:
        conn.execute(
            """
            UPDATE profiles
            SET last_curation_status = 'config_error',
                last_curation_error = 'Malformed topics.json prevented Personal Digest curation.'
            WHERE handle = 'rostova'
            """
        )

    recovery_page = client.get("/profile/topics")
    assert recovery_page.status_code == 200
    assert "Broken Manual Edit" in recovery_page.text
    assert "INVALID_SYNTAX" in recovery_page.text
    assert "recovery" in recovery_page.text.lower() or "malformed" in recovery_page.text.lower()

    reset_resp = client.post(
        "/profile/topics",
        data={"csrf_token": csrf, "action": "reset_empty"},
        follow_redirects=False,
    )
    assert reset_resp.status_code == 303
    assert json.loads(topics_path.read_text(encoding="utf-8")) == {"topics": []}
    with sqlite3.connect(tmp_path / "data" / "digests.sqlite3") as conn:
        err_after = conn.execute(
            "SELECT last_curation_error FROM profiles WHERE handle = 'rostova'"
        ).fetchone()[0]
        assert err_after is None

        # Non-config runtime errors mentioning "Topic" or "JSON" must NOT be cleared by `/profile/topics`
        conn.execute(
            """
            UPDATE profiles
            SET last_curation_status = 'error',
                last_curation_error = 'Personal Digest curation failed (Invalid JSON output for Topic Triage).'
            WHERE handle = 'rostova'
            """
        )

    assert (
        client.post(
            "/profile/topics",
            data={"csrf_token": csrf, "action": "reset_empty"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    with sqlite3.connect(tmp_path / "data" / "digests.sqlite3") as conn:
        preserved_runtime_err = conn.execute(
            "SELECT last_curation_error FROM profiles WHERE handle = 'rostova'"
        ).fetchone()[0]
        assert preserved_runtime_err == (
            "Personal Digest curation failed (Invalid JSON output for Topic Triage)."
        )


def test_three_state_feedback_api_reconciles_across_paper_identity_and_renders_history(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        topics=[
            {
                "name": "Macrocycle Permeation",
                "intent": "Membrane permeation thermodynamics of macrocyclic peptides.",
                "keywords": ["macrocyclic peptide"],
            }
        ],
    )

    # Day 1 publishes arXiv preprint 2612.44001; Day 2 publishes journal version with a distinct
    # OpenAlex DOI paper_id (and slightly different punctuation/author format) that resolves to the
    # same canonical title+primary-author PaperIdentity fingerprint if discovered separately, so let's
    # insert Day 1 preprint and Day 2 journal Digest editions to test cross-version reconciliation!
    day1_arxiv = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.44001v1",
                title="Chameleonic Hydrogen Bonding in Macrocyclic Peptide Bilayers",
                authors=["Elena V. Rostova", "Haruto Sato"],
                published="2026-12-14T10:00:00Z",
                summary="Preprint abstract on macrocyclic peptide bilayer permeation.",
            )
        ]
    )
    clock_state = {"now": datetime(2026, 12, 14, 12, 0, tzinfo=UTC)}
    stub_model = StubModelHarness(scores_by_id={"2612.44001": 9})
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={"OPENAI_API_KEY": "sk-test"},
        http_transport=multi_source_transport(
            arxiv=lambda _req: httpx.Response(200, text=day1_arxiv)
        ),
        model_resolver=stub_model.resolve,
        clock=lambda: clock_state["now"],
    )
    assert main(("run",), runner=runner) == 0

    # Also persist a second dated Shared Digest (2026-12-15) containing the journal-published version
    # of the same scholarly Paper (distinct paper_id `doi:10.1021/acs.jctc.6c44001`, matching title+author)
    from daily_reading_list.digest_store import SqliteDigestStore
    from daily_reading_list.domain import Brief, DigestPaper, ExtendedSummary, Paper
    from daily_reading_list.personal_digest_store import SqlitePersonalDigestStore
    from daily_reading_list.profile_store import SqliteProfileStore

    db_path = tmp_path / "data" / "digests.sqlite3"
    store = SqliteDigestStore(db_path)
    profile_store = SqliteProfileStore(db_path)
    personal_store = SqlitePersonalDigestStore(db_path)
    journal_entry = DigestPaper(
        paper=Paper(
            paper_id="doi:10.1021/acs.jctc.6c44001",
            title="Chameleonic Hydrogen Bonding in Macrocyclic Peptide Bilayers!",
            authors=["Rostova, Elena V.", "Sato, Haruto"],
            published_date=datetime(2026, 12, 15, tzinfo=UTC).date(),
            source="J. Chem. Theory Comput.",
            abstract="Journal abstract on macrocyclic peptide bilayer permeation.",
            canonical_url="https://doi.org/10.1021/acs.jctc.6c44001",
            candidate_topics=["Macrocycle Permeation"],
            doi="10.1021/acs.jctc.6c44001",
        ),
        matched_topics=["Macrocycle Permeation"],
        relevance_score=10,
        triage_rationale="Journal version.",
        brief=Brief(takeaway="Journal takeaway on chameleonic hydrogen bonding."),
        extended_summary=ExtendedSummary(
            problem_and_motivation="Motivation",
            methodology_and_approach="Methodology",
            key_findings="Findings",
            limitations_and_caveats="Caveats",
            topic_relevance="Relevance",
        ),
    )
    store.persist_digest_run(
        digest_date=datetime(2026, 12, 15, tzinfo=UTC).date(),
        generated_at=datetime(2026, 12, 15, 12, 0, tzinfo=UTC),
        seen_candidates=[],
        new_papers=[journal_entry],
    )

    assert main(("profile", "create", "lindqvist"), runner=runner) == 0
    pw_1 = _extract_password(capsys.readouterr().out)
    assert main(("profile", "create", "other_reader"), runner=runner) == 0
    pw_2 = _extract_password(capsys.readouterr().out)

    app = runner.create_web_app()
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert (
        client.post(
            "/login",
            data={"handle": "lindqvist", "password": pw_1, "next": "/"},
            follow_redirects=False,
        ).status_code
        == 303
    )
    home_html = client.get("/").text
    csrf = _extract_csrf(home_html)

    # Signed-in flip-card DOM invariant: interactive Feedback buttons exist on flipped back / Extended
    # Summary, NEVER on the unflipped front face
    dom = _FlipCardDomInspector()
    dom.feed(home_html)
    assert dom.any_feedback_button is True
    assert dom.front_has_feedback_button is False

    # Unknown / uncurated paper_id returns 404
    assert (
        client.post(
            "/profile/feedback",
            json={"paper_id": "2612.99999", "sentiment": "up"},
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 404
    )

    # 1. Record thumbs-up on Day 1 arXiv preprint (2612.44001)
    clock_state["now"] = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)
    up_resp = client.post(
        "/profile/feedback",
        json={
            "paper_id": "2612.44001",
            "sentiment": "up",
            "digest_date": "2026-12-14",
            "title": "UNTRUSTED CLIENT TITLE MUST BE IGNORED",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["sentiment"] == "up"

    lindqvist_prof = profile_store.find_profile_by_handle("lindqvist")
    assert lindqvist_prof is not None
    fb_rows = personal_store.list_feedback(lindqvist_prof.profile_id)
    assert len(fb_rows) == 1
    assert fb_rows[0].snapshot.title == "Chameleonic Hydrogen Bonding in Macrocyclic Peptide Bilayers"
    assert fb_rows[0].snapshot.origin_digest_kind == "shared"
    assert fb_rows[0].snapshot.origin_digest_date.isoformat() == "2026-12-14"
    created_ts = fb_rows[0].created_at

    # Cross-version read reconciliation: Day 2 journal edition (doi:10.1021/acs.jctc.6c44001)
    # reflects active `up` Feedback automatically!
    day2_html = client.get("/digests/2026-12-15").text
    assert 'data-feedback="up"' in day2_html
    assert "Feedback: Up" in day2_html

    # Sibling Profile (@other_reader) sees zero Feedback leakage
    other_client = TestClient(app, base_url="http://127.0.0.1:8000")
    other_client.post(
        "/login",
        data={"handle": "other_reader", "password": pw_2, "next": "/"},
        follow_redirects=False,
    )
    assert 'data-feedback="up"' not in other_client.get("/digests/2026-12-15").text

    # 2. Flip judgment to `down` via the Day 2 journal card -> reconciles into a single canonical row,
    #    preserving original created_at while refreshing updated_at!
    clock_state["now"] = datetime(2026, 12, 16, 10, 30, tzinfo=UTC)
    down_resp = client.post(
        "/profile/feedback",
        json={
            "paper_id": "doi:10.1021/acs.jctc.6c44001",
            "sentiment": "down",
            "digest_date": "2026-12-15",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert down_resp.status_code == 200
    assert down_resp.json()["sentiment"] == "down"

    fb_rows_after_flip = personal_store.list_feedback(lindqvist_prof.profile_id)
    assert len(fb_rows_after_flip) == 1
    assert fb_rows_after_flip[0].sentiment == "down"
    assert fb_rows_after_flip[0].created_at == created_ts
    assert fb_rows_after_flip[0].updated_at == clock_state["now"]
    assert 'data-feedback="down"' in client.get("/digests/2026-12-14").text

    # 3. Collapsible "Recorded Feedback" history at bottom of GET /profile/topics lists the judgment
    #    with origin Digest date link and one-click flip/clear actions
    topics_page = client.get("/profile/topics")
    assert topics_page.status_code == 200
    assert "Recorded Feedback" in topics_page.text
    assert "Chameleonic Hydrogen Bonding in Macrocyclic Peptide Bilayers!" in topics_page.text
    assert "/digests/2026-12-15" in topics_page.text

    # 4. Toggle back to neutral (`sentiment: null`) via the Day 1 preprint ID deletes the reconciled row
    clear_resp = client.post(
        "/profile/feedback",
        json={"paper_id": "2612.44001", "sentiment": None},
        headers={"X-CSRF-Token": csrf},
    )
    assert clear_resp.status_code == 200
    assert clear_resp.json()["sentiment"] is None
    assert personal_store.list_feedback(lindqvist_prof.profile_id) == []
    assert 'data-feedback="down"' not in client.get("/digests/2026-12-15").text


def test_profile_curation_settings_ui_validates_paper_limit_and_allowlisted_stage_models(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        topics=[
            {
                "name": "Shared Biophysics",
                "intent": "Shared biophysics intent.",
                "keywords": ["biophysics"],
            }
        ],
        models_config={
            "active_profile": "alcf-default",
            "profiles": {
                "alcf-default": {
                    "label": "GPT-OSS 120B (Tara)",
                    "user_selectable": True,
                    "provider": "openai_compatible",
                    "model": "openai/gpt-oss-120b",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                },
                "alcf-fast": {
                    "label": "GPT-OSS 20B (Tara Fast)",
                    "user_selectable": True,
                    "provider": "openai_compatible",
                    "model": "openai/gpt-oss-20b",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                },
                "hidden-commercial": {
                    "label": "Private Cloud GPT",
                    "user_selectable": False,
                    "provider": "openai",
                    "model": "gpt-4o",
                    "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
                },
            },
        },
    )
    now = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
    runner = HarnessRunner(workspace_dir=tmp_path, env={}, clock=lambda: now)
    assert main(("profile", "create", "sato_1"), runner=runner) == 0
    pw = _extract_password(capsys.readouterr().out)

    client = TestClient(runner.create_web_app(), base_url="http://127.0.0.1:8000")
    assert (
        client.post(
            "/login",
            data={"handle": "sato_1", "password": pw, "next": "/profile/topics"},
            follow_redirects=False,
        ).status_code
        == 303
    )

    page = client.get("/profile/topics")
    assert page.status_code == 200
    assert "GPT-OSS 20B (Tara Fast)" in page.text
    assert "Site Default — GPT-OSS 120B (Tara)" in page.text
    assert "Private Cloud GPT" not in page.text
    assert "hidden-commercial" not in page.text
    csrf = _extract_csrf(page.text)

    # Reject out-of-range daily paper limits (0, 7) and non-allowlisted models
    for bad_data in (
        {"csrf_token": csrf, "editor_mode": "raw", "raw_json": '{"topics": []}', "profile_max_papers": "0"},
        {"csrf_token": csrf, "editor_mode": "raw", "raw_json": '{"topics": []}', "profile_max_papers": "7"},
        {
            "csrf_token": csrf,
            "editor_mode": "raw",
            "raw_json": '{"topics": []}',
            "triage_model_profile": "hidden-commercial",
        },
        {
            "csrf_token": csrf,
            "editor_mode": "raw",
            "raw_json": '{"topics": []}',
            "summarizer_model_profile": "nonexistent-model",
        },
    ):
        assert client.post("/profile/topics", data=bad_data).status_code == 422

    # Valid save persists 5 Papers/day + distinct Triage & Summarizer models while keeping topics.json clean
    ok_save = client.post(
        "/profile/topics",
        data={
            "csrf_token": csrf,
            "editor_mode": "cards",
            "profile_max_papers": "5",
            "triage_model_profile": "alcf-fast",
            "summarizer_model_profile": "alcf-default",
            "topic_name": ["Protein Folding"],
            "topic_intent": ["Coarse-grained folding kinetics."],
            "topic_keywords": ["protein folding"],
            "topic_exclude_keywords": [""],
            "topic_max_papers": ["5"],
        },
        follow_redirects=False,
    )
    assert ok_save.status_code == 303
    topics_path = tmp_path / "data" / "profiles" / "sato_1" / "topics.json"
    assert json.loads(topics_path.read_text(encoding="utf-8")) == {
        "topics": [
            {
                "name": "Protein Folding",
                "intent": "Coarse-grained folding kinetics.",
                "keywords": ["protein folding"],
                "exclude_keywords": [],
                "max_papers": 5,
            }
        ]
    }
    saved_prof = runner._open_profile_store(read_only=True).find_profile_by_handle("sato_1")
    assert saved_prof is not None
    assert saved_prof.max_papers == 5
    assert saved_prof.triage_model_profile == "alcf-fast"
    assert saved_prof.summarizer_model_profile == "alcf-default"

