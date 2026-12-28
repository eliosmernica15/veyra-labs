"""Approval, persistence, dependency and privacy regression coverage."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import pytest

from agent.core.approval_system import ApprovalSystem
from agent.orchestrator.checkpoint import PlanCheckpointStore
from agent.orchestrator.orchestrator import Orchestrator, Plan, SubTask, decompose_goal
from ml.memory.store import MemoryStore


def test_approval_binding_cannot_be_omitted_reused_or_reapproved():
    approval = ApprovalSystem()
    binding = {"task_id": "task", "description": "read_file", "details": {"path": "one.txt"}}
    approval.request_approval("a", "read_file", "restricted", action_binding=binding)
    assert approval.approve_action("a", "human")["approved"] is True
    assert approval.consume_approval("a", None) is False
    assert approval.consume_approval("a", {**binding, "details": {"path": "other.txt"}}) is False
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: approval.consume_approval("a", binding), range(20)))
    assert sum(results) == 1
    assert approval.approve_action("a", "human")["approved"] is False
    with pytest.raises(ValueError):
        approval.request_approval("a", "overwrite", "restricted")


def test_agent_loop_checks_read_binding_before_real_access(tmp_path, monkeypatch):
    from agent.core import loop as loop_module
    from agent.core.agent_state import AgentContext, AgentTask
    from agent.core.audit_crypto import CryptographicAuditLogger
    from agent.core.loop import AgentLoop
    monkeypatch.setattr(loop_module, "AGENT_MOCK_ONLY", False)
    (tmp_path / "one.txt").write_text("one")
    (tmp_path / "two.txt").write_text("two")
    task = AgentTask(task_id="read-test", objective="read", permission_level="restricted", mock_only=False)
    loop = AgentLoop(task, AgentContext(), audit_logger=CryptographicAuditLogger(log_path=tmp_path / "audit.jsonl"),
                     workspace_path=str(tmp_path))
    loop.propose_action("read_file", {"path": "one.txt", "command": "read_file"})
    # Signed-token path: same exact-binding/replay assertions, but approval
    # requires a verified HMAC token - a bare approval=True can never succeed.
    approval_id = loop.task.proposed_action["approval_id"]
    token = loop.approval_system.issue_human_approval_token(approval_id, principal="human")
    assert loop.authorize_action(
        approval=True, approved_by="human", auth_token=token
    )["status"] == "authorized"
    task.authorized_action["details"]["path"] = "two.txt"
    denied = loop.execute_action(mock_only=False)
    assert denied["executed"] is False and denied["execution_result"]["status"] == "denied"
    task.authorized_action["details"]["path"] = "one.txt"
    permitted = loop.execute_action(mock_only=False)
    # File content is returned as wrapped untrusted data (WP33), never raw.
    assert permitted["executed"] is True and permitted["execution_result"]["content"].endswith("one\n[UNTRUSTED_EXTERNAL_CONTENT_END]")
    replay = loop.execute_action(mock_only=False)
    assert replay["executed"] is False and replay["execution_result"]["status"] == "denied"


def test_dependencies_block_and_missing_primitive_is_not_silently_replaced():
    p = Plan("p", "test", subtasks=[
        SubTask("first", "requires human", "security", "approval_request"),
        SubTask("second", "after", "lead_architect", "general", {"text": "hello"}, ["first"])])
    result = Orchestrator().execute(p)
    assert [t["status"] for t in result["plan"]["subtasks"]] == ["needs_approval", "skipped"]
    assert result["autonomous_execution"] is False
    p2 = Orchestrator().run_goal("generate a 3D model")
    assert p2["plan"]["status"] == "completed_with_failures"
    assert p2["results"]["t1"]["status"] == "needs_input"


def test_checkpoints_resume_reverify_and_detect_corruption(tmp_path):
    store = PlanCheckpointStore(tmp_path)
    initial = decompose_goal("What is 847 x 936?")
    first = store.save(initial)
    result = Orchestrator().execute(initial, checkpoint_store=store)
    names = [first, *result["checkpoints"]]
    assert len(names) == len(set(names)) and all((tmp_path / name).exists() for name in names)
    loaded = store.load(names[-1])
    loaded.subtasks[1].verified = False  # verifier must run again on explicit resume
    resumed = Orchestrator().execute(loaded, resume=True)
    assert resumed["plan"]["subtasks"][1]["verified"] is True
    envelope = json.loads((tmp_path / names[-1]).read_text())
    envelope["plan"]["goal"] = "tampered"
    (tmp_path / names[-1]).write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="checksum"):
        store.load(names[-1])
    with pytest.raises(ValueError):
        store.load("../not-a-checkpoint")
    with pytest.raises(ValueError, match="secret"):
        store.save(decompose_goal("remember password=abcdef"))


def test_plan_schema_and_cycles_rejected():
    p = Plan("p", "g", subtasks=[SubTask("a", "a", "lead_architect", "general", {"text": "x"}, ["b"]),
                                  SubTask("b", "b", "lead_architect", "general", {"text": "x"}, ["a"])])
    with pytest.raises(ValueError, match="cycle"):
        p.topological_order()
    data = decompose_goal("2+2").to_dict()
    data["subtasks"][1]["depends_on"] = []
    with pytest.raises(ValueError, match="verification must"):
        Plan.from_dict(data)


def test_memory_restore_expiry_and_empty_owner_never_means_everyone(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    try:
        alice = store.remember("user", "alice", "color", "blue")
        store.remember("user", "bob", "color", "green")
        assert store.list_records(owner_id="") == []
        assert len(store.list_records(owner_id="alice")) == 1
        assert store.delete("user", "alice", "color") and store.get_by_id(alice.id) is None
        restored = store.remember("user", "alice", "color", "red")
        assert restored.id == alice.id and restored.content == "red"
        assert any(entry["action"] == "restore" for entry in store.audit_trail())
        store.remember("task", "alice", "temporary", "brief", metadata={"expires_at": time.time() + .03})
        time.sleep(.05)
        assert store.get("task", "alice", "temporary") is None
    finally:
        store.close()


def test_registry_seed_is_non_destructive(tmp_path, monkeypatch):
    from scripts.seed_registry import seed_native
    from ml.registry.registry import ModelRegistry
    monkeypatch.chdir(tmp_path)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "checkpoint_final.pt").write_bytes(b"fake local checkpoint")
    registry = ModelRegistry(tmp_path / "registry.json", tmp_path / "audit.jsonl")
    assert seed_native(registry) == ["veyra-000"]
    record = registry.get("veyra-000")
    record.evaluation_results["user_recorded"] = "preserve"
    record.sha256 = "original-hash"
    registry.save()
    seed_native(registry)
    assert record.sha256 == "original-hash" and record.evaluation_results["user_recorded"] == "preserve"


def test_restricted_agent_cannot_create_even_with_approval(tmp_path, monkeypatch):
    from agent.core import loop as loop_module
    from agent.core.agent_state import AgentContext, AgentTask
    from agent.core.audit_crypto import CryptographicAuditLogger
    from agent.core.loop import AgentLoop
    monkeypatch.setattr(loop_module, "AGENT_MOCK_ONLY", False)
    task = AgentTask(task_id="write-test", objective="create", permission_level="restricted", mock_only=False)
    loop = AgentLoop(task, AgentContext(), audit_logger=CryptographicAuditLogger(log_path=tmp_path / "audit.jsonl"),
                     workspace_path=str(tmp_path))
    loop.propose_action("create_file", {"path": "not-created.txt", "content": "x", "command": "create_file"})
    # Even with a verified signed token, restricted level denies creation.
    approval_id = loop.task.proposed_action["approval_id"]
    token = loop.approval_system.issue_human_approval_token(approval_id, principal="human")
    assert loop.authorize_action(
        approval=True, approved_by="human", auth_token=token
    )["status"] == "authorized"
    result = loop.execute_action(mock_only=False)
    assert result["executed"] is False and result["execution_result"]["status"] == "denied"
    assert not (tmp_path / "not-created.txt").exists()


def test_memory_plan_is_read_only_user_scoped_and_requeried_on_resume(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    try:
        store.remember("user", "alice", "color", "blue color")
        store.remember("project", "alice", "color", "project color must not be implicit")
        store.remember("user", "bob", "color", "green color")
        before = store.audit_trail()
        plan = decompose_goal("recall my color")
        first = Orchestrator(memory_store=store, memory_owner="alice").execute(plan)
        assert first["plan"]["status"] == "completed"
        assert [h["record"]["content"] for h in first["results"]["t1"]["hits"]] == ["blue color"]
        second = Orchestrator(memory_store=store, memory_owner="bob").execute(plan, resume=True)
        assert [h["record"]["content"] for h in second["results"]["t1"]["hits"]] == ["green color"]
        assert store.audit_trail() == before  # search did not write or delete a memory
        unavailable = Orchestrator().run_goal("recall my color")
        assert unavailable["results"]["t1"]["status"] == "unavailable"
    finally:
        store.close()
