#!/usr/bin/env python3
"""Comprehensive verification tests for VEYRA GENESIS subsystems (`GENESIS-0` through `GENESIS-14`)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from agent.core.approval_system import ApprovalSystem
from agent.core.config import AGENT_AUTONOMOUS_EXECUTION
from agent.core.veyra_code_v2 import (
    BuildProjectManifest,
    LongHorizonTaskDAG,
    PolyglotRepositoryIndexer,
    ReproductionFirstDebugger,
    TaskDAGNode,
    TypedToolRegistry,
    VeyraBuildEngine,
)
from ml.algorithms.engine import (
    AlgorithmLabEngine,
    CountMinSketch,
    DynamicProgrammingAndStringSuite,
    GraphAlgorithmSuite,
)
from ml.cognitive.interfaces import COGNITIVE_SCHEMA_VERSION, CognitiveEnvelope, KnowledgeOrigin
from ml.data.filters import identify_language
from ml.inference.engine import (
    InferenceProfiler,
    PrefixKVCacheStore,
    quantize_model_dynamic_int8,
    quantize_weights_int4_groupwise,
)
from ml.models.loader import detect_architecture, load_any_checkpoint, save_safetensors_checkpoint
from ml.models.scaling import GENESIS_PRESET_CONFIGS, estimate_memory_profile
from ml.models.scaling_lab import run_architecture_ablation_study
from ml.models.veyra007_008 import NeuralDiagnosticsInspector, Veyra007Config, Veyra007ForCausalLM
from ml.multimodal.genesis_multimodal import GenesisMultimodalHub, train_and_evaluate_multimodal_suite
from ml.post_training.grpo import compute_kto_loss
from ml.rag.research_engine import (
    EvidenceGraphBuilder,
    HybridEvidenceRetriever,
    TokenAwareContextCompressor,
)
from ml.reasoning.v2 import (
    AdaptiveReasoningController,
    FailureDrivenLearningStore,
    PropositionalLogicVerifier,
    ScientificWorkflowEngine,
    SymPyMathLab,
)
from ml.spatial3d.engine import (
    GLTF2Codec,
    MeshGeometryOps,
    ProceduralMeshFactory,
    SpatialPhysicsAndRayEngine,
)


def test_genesis_cognitive_envelope_and_security_invariant() -> None:
    assert AGENT_AUTONOMOUS_EXECUTION is False
    env = CognitiveEnvelope(
        subsystem="reasoning",
        origin=KnowledgeOrigin.DETERMINISTIC_VERIFIER,
        model_id="veyra-007-dense",
        verified=True,
        confidence=0.99,
        payload={"result": 42},
        provenance_notes=["sympy_exact"],
    )
    d = env.to_dict()
    assert d["schema_version"] == COGNITIVE_SCHEMA_VERSION
    assert d["origin"] == "independent_deterministic_verifier"
    assert d["verified"] is True


@pytest.mark.parametrize(
    "cfg",
    [
        Veyra007Config(
            architecture_version="veyra-007",
            vocab_size=96,
            context_length=32,
            embed_dim=48,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate_dim=96,
            qk_norm=True,
            mtp_num_heads=1,
        ),
        Veyra007Config(
            architecture_version="veyra-007-moe",
            vocab_size=96,
            context_length=32,
            embed_dim=48,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate_dim=64,
            qk_norm=True,
            mtp_num_heads=1,
            num_shared_experts=1,
            num_routed_experts=4,
            num_experts_per_tok=2,
        ),
        Veyra007Config(
            architecture_version="veyra-008-hybrid",
            vocab_size=96,
            context_length=32,
            embed_dim=48,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            intermediate_dim=96,
            qk_norm=True,
            mtp_num_heads=1,
            hybrid_linear_attention=True,
            full_attn_interval=2,
        ),
    ],
)
def test_veyra007_008_exact_params_safetensors_and_diagnostics(cfg: Veyra007Config, tmp_path: Path) -> None:
    model = Veyra007ForCausalLM(cfg)
    assert model.num_parameters() == cfg.param_estimate()
    if cfg.num_routed_experts > 0:
        assert cfg.active_params_per_token() < cfg.param_estimate()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    diag = NeuralDiagnosticsInspector.inspect_model(model, x, targets=y)
    assert diag["numerical_instability_detected"] is False
    assert len(diag["activation_stream"]) == cfg.num_layers + 1
    if cfg.num_routed_experts > 0:
        assert len(diag["moe_routing_telemetry"]) == cfg.num_layers

    # Verify KV-cached incremental generation matches greedy deterministic shape
    gen = model.generate(x[:1, :6], max_new_tokens=5, temperature=0.0, use_cache=True)
    assert gen.shape == (1, 11)

    # Verify Safetensors round-trip loader equivalence
    ckpt_dir = tmp_path / "st_ckpt"
    save_safetensors_checkpoint(
        ckpt_dir,
        model,
        {"architecture_version": cfg.architecture_version, "config": cfg.to_dict(), "vocab_size": cfg.vocab_size},
    )
    loaded_model, meta, _ = load_any_checkpoint(ckpt_dir)
    assert detect_architecture(meta.get("config", {})) == cfg.architecture_version
    model.eval()
    loaded_model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x[:1]), loaded_model(x[:1]), atol=1e-6)


def test_scaling_presets_and_ablation_lab() -> None:
    for name in ("veyra-007-mtp-dense", "veyra-007-shared-moe", "veyra-008-hybrid-longctx"):
        assert name in GENESIS_PRESET_CONFIGS
        prof = estimate_memory_profile(GENESIS_PRESET_CONFIGS[name], batch_size=2, seq_len=128, precision="bf16")
        assert prof.total_training_bytes > 0

    rep = run_architecture_ablation_study(vocab_size=64, seq_len=24, steps=6, batch_size=4, seed=7)
    assert len(rep["variants"]) == 5
    assert rep["best_variant"] in {v["variant"] for v in rep["variants"]}
    assert rep["underperforming_variant_preserved"] in {v["variant"] for v in rep["variants"]}


def test_code_language_filter_fix() -> None:
    py_with_english_docstring = '''"""This module provides the main normalization and rotary attention utilities for the model."""
import math
import torch

def compute_norm(x: torch.Tensor) -> torch.Tensor:
    return x / torch.norm(x)

class HelperBlock:
    def forward(self, v):
        return compute_norm(v)
'''
    info = identify_language(py_with_english_docstring)
    assert info["language"] == "code"


def test_reasoning_v2_sympy_dpll_science_and_failure_store() -> None:
    eq_res = SymPyMathLab.solve_equation("x**2 - 5*x + 6 = 0", variable="x")
    assert eq_res["verified"] is True
    assert set(eq_res["solutions"]) == {"2", "3"}

    id_res = SymPyMathLab.verify_algebraic_identity("(x + y)**2", "x**2 + 2*x*y + y**2")
    assert id_res["verified"] is True

    calc_int = SymPyMathLab.calculus("integrate", "3*x**2 + 2*x", variable="x")
    assert calc_int["verified"] is True

    ode_res = SymPyMathLab.solve_first_order_linear_ode("2", "4", y0=(0.0, 5.0))
    assert ode_res["verified"] is True

    la_res = SymPyMathLab.linear_algebra([[2, 1], [1, 3]], rhs_vec=[5, 10])
    assert la_res["verified"] is True
    assert la_res["solution_x"] == ["1", "3"]

    nt_res = SymPyMathLab.number_theory(97, m_val=100)
    assert nt_res["is_prime"] is True
    assert (97 * nt_res["modular_inverse_mod_m"]) % 100 == 1

    # Modus Ponens CNF: P (1) and (not P or Q) ({-1, 2}) |= Q (2)
    logic_res = PropositionalLogicVerifier.verify_entailment([{1}, {-1, 2}], 2)
    assert logic_res["entailed"] is True

    sci = ScientificWorkflowEngine.run_computational_experiment(
        question="Compute kinetic energy E for mass m=4 kg at v=5 m/s",
        concepts=["classical_mechanics", "kinetic_energy"],
        hypotheses=[{"id": "H1", "statement": "Quadratic velocity scaling E = 0.5*m*v^2"}],
        governing_equation="E = 0.5 * m * v**2",
        parameter_bindings={"m": 4.0, "v": 5.0},
        target_variable="E",
    )
    assert sci["verified"] is True
    assert math.isclose(sci["computed_values"][0], 50.0)

    store = FailureDrivenLearningStore()
    ctrl = AdaptiveReasoningController(failure_store=store)
    out = ctrl.solve("Solve for x: 2*x + 10 = 24", candidate_draft="x = 99")
    assert out["verified"] is True
    assert "7" in out["answer"]
    pairs = store.export_verified_improvement_pairs()
    assert len(pairs) == 1


def test_algorithm_lab_certificates_and_challenges() -> None:
    dijk = GraphAlgorithmSuite.dijkstra_with_certificate(
        4, [(0, 1, 2.0), (0, 2, 6.0), (1, 2, 1.0), (2, 3, 3.0)], source=0
    )
    assert dijk["certificate_verified"] is True
    assert dijk["distances"] == [0.0, 2.0, 3.0, 6.0]

    flow = GraphAlgorithmSuite.dinic_max_flow_min_cut(
        4, [(0, 1, 10), (0, 2, 5), (1, 2, 15), (1, 3, 5), (2, 3, 10)], source=0, sink=3
    )
    assert flow["certificate_verified"] is True
    assert flow["max_flow"] == 15

    scc = GraphAlgorithmSuite.tarjan_scc(4, [(0, 1), (1, 2), (2, 0), (2, 3)])
    assert scc["certificate_verified"] is True
    assert scc["scc_count"] == 2

    lis = DynamicProgrammingAndStringSuite.longest_increasing_subsequence_nlogn([3, 1, 5, 2, 6, 4, 9])
    assert lis["certificate_verified"] is True
    assert lis["length"] == 4

    kmp = DynamicProgrammingAndStringSuite.kmp_pattern_search("ababcabcabababd", "ababd")
    assert kmp["certificate_verified"] is True
    assert kmp["matches"] == [10]

    hull = DynamicProgrammingAndStringSuite.convex_hull_2d([(0, 0), (4, 0), (4, 4), (0, 4), (2, 2)])
    assert hull["certificate_verified"] is True
    assert hull["vertex_count"] == 4

    cms = CountMinSketch(epsilon=0.05, delta=0.05)
    cms.add("alpha", 12)
    cms.add("beta", 3)
    assert cms.estimate("alpha") >= 12

    suite = AlgorithmLabEngine.run_genesis_challenge_suite()
    assert suite["all_verified"] is True


def test_veyra_code_v2_debugger_build_engine_and_tool_dag(tmp_path: Path) -> None:
    # 1. Reproduction-First Debugger
    bug_ws = tmp_path / "bug_ws"
    bug_ws.mkdir()
    (bug_ws / "calc.py").write_text("def discount(price: float) -> float:\n    return price + 10.0\n", encoding="utf-8")
    (bug_ws / "test_calc.py").write_text(
        "from calc import discount\ndef test_discount():\n    assert discount(100.0) == 90.0\n",
        encoding="utf-8",
    )
    dbg = ReproductionFirstDebugger.execute_verified_bugfix(
        bug_ws,
        "calc.py",
        "test_calc.py",
        "def discount(price: float) -> float:\n    return price - 10.0\n",
    )
    assert dbg["verified"] is True

    # 2. Incremental Polyglot Indexer cache hits
    indexer = PolyglotRepositoryIndexer(bug_ws)
    r1 = indexer.refresh_index()
    assert r1["incremental_stats"]["parsed"] == 2
    r2 = indexer.refresh_index()
    assert r2["incremental_stats"]["parsed"] == 0
    assert r2["incremental_stats"]["cache_hits"] == 2

    # 3. Veyra Build Engine end-to-end project generation + test verification
    proj_ws = tmp_path / "built_app"
    builder = VeyraBuildEngine(proj_ws)
    manifest = BuildProjectManifest(
        project_name="kv_store_micro",
        goal="Deterministic TTL key-value store",
        architecture_summary="Pure Python library + pytest suite",
        files={
            "store.py": "class MiniStore:\n    def __init__(self):\n        self._d = {}\n    def put(self, k, v):\n        self._d[k] = v\n    def get(self, k):\n        return self._d.get(k)\n",
            "test_store.py": "from store import MiniStore\ndef test_put_get():\n    s = MiniStore()\n    s.put('a', 7)\n    assert s.get('a') == 7\n",
        },
    )
    b_state = builder.build_and_verify(manifest)
    assert b_state["verified"] is True
    assert "delivery_packaging" in b_state["completed_stages"]

    # 4. 16 Typed Tools + Security Gate + Long-Horizon DAG
    approval_mgr = ApprovalSystem(require_signed_token=True)
    reg = TypedToolRegistry(bug_ws, approval_manager=approval_mgr)
    assert len(reg.list_tools()) >= 16

    # Unapproved write must be blocked
    blocked = reg.invoke("fs_write_file", {"path": "notes.txt", "content": "hi"})
    assert blocked["ok"] is False
    assert blocked.get("requires_approval") is True

    dag = LongHorizonTaskDAG(reg)
    dag_res = dag.execute_dag([
        TaskDAGNode("n1", "repo_index_refresh", {}),
        TaskDAGNode("n2", "math_evaluate_exact", {"expression": "6 * 7"}, depends_on=("n1",)),
        TaskDAGNode("n3", "sympy_solve_equation", {"equation": "x - 42 = 0", "variable": "x"}, depends_on=("n2",)),
    ])
    assert dag_res["all_succeeded"] is True
    assert dag_res["execution_order"] == ["n1", "n2", "n3"]


def test_research_hybrid_rag_contradiction_and_compressor() -> None:
    ret = HybridEvidenceRetriever()
    ret.add_documents([
        {"doc_id": "spec_v2", "title": "Spec v2", "text": "max_Batch_limit is 64 in production.", "authority_tier": 1.0, "timestamp_epoch": 2000.0},
        {"doc_id": "note_v1", "title": "Old Note", "text": "max_batch_limit is 16 in production.", "authority_tier": 0.4, "timestamp_epoch": 1000.0},
    ])
    hits = ret.retrieve("What is max_batch_limit in production?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["doc_id"] == "spec_v2"

    graph_rep = EvidenceGraphBuilder.analyze_evidence_pack("max_batch_limit", hits)
    assert graph_rep["contradictions_detected"] is True

    msgs = [{"role": "system", "content": "Never violate safety rules."}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i} verified metric {i * 10} " + ("detail " * 30)}
        for i in range(12)
    ]
    comp = TokenAwareContextCompressor.compress_messages(msgs, max_token_budget=180, keep_recent_turns=2)
    assert comp["compressed"] is True
    assert comp["compressed_tokens"] <= 180
    assert comp["messages"][0]["role"] == "system"


def test_spatial3d_watertight_gltf_glb_raycast_and_kinematics() -> None:
    box = ProceduralMeshFactory.create_box(2.0, 2.0, 2.0)
    box_val = MeshGeometryOps.validate_mesh(box)
    assert box_val["watertight_manifold"] is True
    assert box_val["euler_characteristic"] == 2
    assert math.isclose(box_val["signed_volume"], 8.0, rel_tol=1e-4)

    torus = ProceduralMeshFactory.create_torus(1.5, 0.4, major_segments=16, minor_segments=10)
    torus_val = MeshGeometryOps.validate_mesh(torus)
    assert torus_val["watertight_manifold"] is True
    assert torus_val["euler_characteristic"] == 0  # Genus 1!

    # Inject NaN + duplicate vertex and verify MeshGeometryOps.repair_mesh restores renderability
    dirty_v = np.vstack([box.vertices, [[float("nan"), 0.0, 0.0]]])
    dirty = ProceduralMeshFactory.create_box(1.0, 1.0, 1.0)
    dirty.vertices = dirty_v
    repaired = MeshGeometryOps.repair_mesh(dirty)
    assert MeshGeometryOps.validate_mesh(repaired)["finite_coordinates"] is True

    glb = GLTF2Codec.export_glb_bytes([box, torus])
    imported = GLTF2Codec.import_glb_bytes(glb)
    assert len(imported) == 2
    assert imported[0].faces.shape == box.faces.shape

    hit = SpatialPhysicsAndRayEngine.raycast_mesh(box, [0.0, 0.0, 5.0], [0.0, 0.0, -1.0])
    assert hit["hit"] is True
    assert math.isclose(hit["distance"], 4.0, rel_tol=1e-4)

    fk = SpatialPhysicsAndRayEngine.forward_kinematics_se3([
        {"axis": "z", "angle_rad": math.pi / 2, "link_translation": [2.0, 0.0, 0.0]}
    ])
    assert fk["so3_valid"] is True
    assert math.isclose(fk["end_effector_position"][1], 2.0, abs_tol=1e-4)


def test_multimodal_training_grpo_kto_and_quantization() -> None:
    hub = GenesisMultimodalHub(embed_dim=32)
    assert all(v is False for v in hub.trained_modalities.values())
    trained_hub, mm_rep = train_and_evaluate_multimodal_suite(epochs=15, embed_dim=32, seed=11)
    assert all(v is True for v in trained_hub.trained_modalities.values())
    assert mm_rep["trained_held_out_accuracy"]["vision_acc"] > mm_rep["untrained_random_init_held_out_accuracy"]["vision_acc"]

    # KTO loss sanity check
    kto = compute_kto_loss(
        torch.tensor([-1.2, -1.0]),
        torch.tensor([-2.5, -2.1]),
        torch.tensor([-1.5, -1.3]),
        torch.tensor([-2.0, -1.9]),
    )
    assert torch.isfinite(kto["loss"])

    # Quantization & Prefix KV Cache check
    cfg = Veyra007Config(vocab_size=64, context_length=32, embed_dim=32, num_layers=2, num_heads=4, num_kv_heads=2, intermediate_dim=64)
    m = Veyra007ForCausalLM(cfg).eval()
    q8 = quantize_model_dynamic_int8(m)
    q4, q4_meta = quantize_weights_int4_groupwise(m, group_size=16)
    assert q4_meta["linear_compression_ratio"] > 4.0
    inp = torch.randint(0, 64, (1, 12))
    assert q8(inp).shape == (1, 12, 64)
    assert q4(inp).shape == (1, 12, 64)

    cache = PrefixKVCacheStore()
    prompt = list(range(1, 15))
    p1 = InferenceProfiler.benchmark_generation(m, prompt, max_new_tokens=4, prefix_cache=cache)
    p2 = InferenceProfiler.benchmark_generation(m, prompt[:-1] + [2], max_new_tokens=4, prefix_cache=cache)
    assert p1["cached_prefix_tokens"] == 0
    assert p2["cached_prefix_tokens"] >= 8


def test_reproduction_first_debugger_survives_stale_bytecode(tmp_path: Path) -> None:
    """Regression: a valid fix must verify even though pytest caches bytecode inside the same mtime second.

    Before the fix, `_run_pytest_target` reused the pre-patch `.pyc`, so an applied fix was scored
    as failing and silently rolled back (`verified: False`).
    """
    ws = tmp_path / "stale_ws"
    ws.mkdir()
    (ws / "mod.py").write_text("def double(x: int) -> int:\n    return x + 2\n", encoding="utf-8")
    (ws / "test_mod.py").write_text(
        "from mod import double\ndef test_double():\n    assert double(5) == 10\n",
        encoding="utf-8",
    )

    result = ReproductionFirstDebugger.execute_verified_bugfix(
        ws,
        "mod.py",
        "test_mod.py",
        "def double(x: int) -> int:\n    return x * 2\n",
    )

    assert result["verified"] is True, result
    assert result["rolled_back"] is False
    assert result["target_file"] == "mod.py"
    assert "failed" in result["pre_patch_log"]
    assert "1 passed" in result["post_patch_log"]
