from typing import Any

import pytest

import triage

REPO_LABEL_NAMES = {"bug", "question", "language: python", "size:S"}


@pytest.fixture
def bug_submission() -> dict[str, Any]:
    return {
        "issue_type": "bug",
        "labels": ["bug", "language: python", "size:S"],
        "summary": "The instrumentor drops the model name on streamed responses.",
        "sufficiency": {
            "current_behavior": "answered",
            "expected_behavior": "answered",
            "where_to_start": "answered",
        },
        "reproduction": {
            "status": "not_attempted",
            "evidence": "No cassette covers the streamed call.",
            "command": "",
            "test_code": "",
        },
        "confidence": {"level": "medium", "reason": "The sandbox couldn't confirm it."},
        "priority": {
            "level": "medium",
            "reason": "Streamed chat spans lose the model name, which every streaming user hits.",
        },
        "open_questions": [],
        "maintainer_questions": [],
        "code_pointers": [],
        "shipped": {"status": "no", "evidence": ""},
        "duplicate_of": {"number": 0, "evidence": ""},
        "possible_duplicates": [],
        "needs_live_recording": False,
        "sensitive_data": "",
    }


def issue_with_labels(*label_names: str) -> dict[str, Any]:
    return {
        "number": 7,
        "author": {"login": "reporter"},
        "labels": [{"name": label_name} for label_name in label_names],
    }


def report_for(*, issue: dict[str, Any], submission: dict[str, Any]) -> str:
    return triage.format_report(
        issue=issue,
        submission=submission,
        verdict="ready",
        labels_added=[],
        labels_removed=[],
        candidate_problem="confidence isn't high",
        close_problem=None,
        session_id="session",
        report_number=1,
        can_rerun=True,
    )


def test_a_graded_bug_has_no_problems(bug_submission: dict[str, Any]) -> None:
    assert (
        triage.find_submission_problems(
            submission=bug_submission, repo_label_names=REPO_LABEL_NAMES
        )
        == []
    )


def test_a_bug_must_have_a_priority(bug_submission: dict[str, Any]) -> None:
    bug_submission["priority"] = {"level": "none", "reason": ""}

    assert triage.find_submission_problems(
        submission=bug_submission, repo_label_names=REPO_LABEL_NAMES
    )


def test_a_question_takes_no_priority(bug_submission: dict[str, Any]) -> None:
    question = {**bug_submission, "issue_type": "question", "labels": ["question"]}
    unprioritized_question = {**question, "priority": {"level": "none", "reason": ""}}

    assert triage.find_submission_problems(submission=question, repo_label_names=REPO_LABEL_NAMES)
    assert (
        triage.find_submission_problems(
            submission=unprioritized_question, repo_label_names=REPO_LABEL_NAMES
        )
        == []
    )


def test_a_priority_needs_a_reason(bug_submission: dict[str, Any]) -> None:
    bug_submission["priority"]["reason"] = "  "

    assert triage.find_submission_problems(
        submission=bug_submission, repo_label_names=REPO_LABEL_NAMES
    )


def test_an_issue_without_a_priority_gets_the_judged_one(bug_submission: dict[str, Any]) -> None:
    labels_added, labels_removed = triage.plan_label_changes(
        issue=issue_with_labels("bug", "triage"), submission=bug_submission, verdict="ready"
    )

    assert "priority: medium" in labels_added
    assert labels_removed == []


def test_an_existing_priority_is_kept(bug_submission: dict[str, Any]) -> None:
    issue = issue_with_labels("bug", "priority: high")

    labels_added, labels_removed = triage.plan_label_changes(
        issue=issue, submission=bug_submission, verdict="ready"
    )

    assert not [label for label in labels_added + labels_removed if label.startswith("priority")]
    assert (
        "| Priority | `priority: high` kept; triage judged `medium`: Streamed chat spans lose the "
        "model name, which every streaming user hits. |"
    ) in report_for(issue=issue, submission=bug_submission).splitlines()


def test_the_report_shows_the_priority_after_the_type(bug_submission: dict[str, Any]) -> None:
    report_lines = report_for(
        issue=issue_with_labels("bug"), submission=bug_submission
    ).splitlines()

    type_row = report_lines.index("| Type | `bug` |")
    assert report_lines[type_row + 1] == (
        "| Priority | `medium`: Streamed chat spans lose the model name, which every streaming "
        "user hits. |"
    )


@pytest.mark.parametrize("verdict", ["needs-information", "duplicate"])
def test_an_issue_still_waiting_on_facts_gets_no_priority(
    bug_submission: dict[str, Any], verdict: str
) -> None:
    issue = issue_with_labels("bug")

    labels_added, _ = triage.plan_label_changes(
        issue=issue, submission=bug_submission, verdict=verdict
    )

    assert "priority: medium" not in labels_added
