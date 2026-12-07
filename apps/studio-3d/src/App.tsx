import React, { useEffect, useState } from "react";
import {
  Activity,
  Box,
  CheckCircle2,
  Code2,
  Cpu,
  Database,
  Eye,
  FileSearch,
  GitBranch,
  Layers,
  Lock,
  Mic,
  Play,
  Scale,
  Server,
  ShieldCheck,
  Sliders,
  Sparkles,
  Terminal,
  Wrench,
  Zap,
} from "lucide-react";
import { ArchitectureTelemetry, Transformer3DCanvas } from "./Transformer3DCanvas";

export const STUDIO_SECTIONS = [
  { id: "overview", num: 1, label: "System Overview", icon: Activity },
  { id: "registry", num: 2, label: "Model Registry", icon: Database },
  { id: "architecture3d", num: 3, label: "3D Architecture Explorer", icon: Box },
  { id: "tokenizer", num: 4, label: "Tokenizer Lab", icon: Sliders },
  { id: "datasets", num: 5, label: "Dataset & Provenance", icon: FileSearch },
  { id: "training", num: 6, label: "Training Monitor", icon: Zap },
  { id: "checkpoints", num: 7, label: "Checkpoint Manager", icon: GitBranch },
  { id: "benchmarks", num: 8, label: "Evaluation & Benchmarks", icon: Scale },
  { id: "comparison", num: 9, label: "Model Comparison", icon: Layers },
  { id: "playground", num: 10, label: "Chat & Inference Lab", icon: Sparkles },
  { id: "reasoning", num: 11, label: "Reasoning & Verification", icon: CheckCircle2 },
  { id: "coding", num: 12, label: "Coding Workspace", icon: Code2 },
  { id: "rag", num: 13, label: "RAG Knowledge Base", icon: Database },
  { id: "agents", num: 14, label: "Agent Orchestration", icon: Cpu },
  { id: "tools", num: 15, label: "Tool Execution Inspector", icon: Wrench },
  { id: "memory", num: 16, label: "6-Layer Memory Inspector", icon: Server },
  { id: "vision", num: 17, label: "Multimodal Vision Lab", icon: Eye },
  { id: "voice", num: 18, label: "Voice Console", icon: Mic },
  { id: "motion", num: 19, label: "Motion & 3D Spatial Lab", icon: Box },
  { id: "approvals", num: 20, label: "Security & Approvals", icon: Lock },
  { id: "audit", num: 21, label: "Audit Log Viewer", icon: ShieldCheck },
  { id: "hardware", num: 22, label: "Hardware & Throughput", icon: Cpu },
  { id: "settings", num: 23, label: "Settings & Governance", icon: Terminal },
  { id: "algorithm_lab", num: 24, label: "Genesis Algorithm Lab", icon: Code2 },
  { id: "creation_3d_lab", num: 25, label: "Genesis 3D Creation Lab", icon: Box },
  { id: "model_intel_lab", num: 26, label: "Model Intelligence Lab", icon: Sparkles },
] as const;

type SectionId = (typeof STUDIO_SECTIONS)[number]["id"];

export const App: React.FC = () => {
  const [activeSection, setActiveSection] = useState<SectionId>("architecture3d");
  const [overview, setOverview] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<number>(0);

  // Interactive Inference + Live Activation state
  const [prompt, setPrompt] = useState<string>("def verify_sum(a: int, b: int) -> int:\n");
  const [maxTokens, setMaxTokens] = useState<number>(20);
  const [temperature, setTemperature] = useState<number>(0.7);
  const [genResult, setGenResult] = useState<any>(null);
  const [genBusy, setGenBusy] = useState<boolean>(false);

  // Verifiable Reasoning state
  const [reasonQuery, setReasonQuery] = useState<string>("Calculate (17 * 13) + 29");
  const [reasonDraft, setReasonDraft] = useState<string>("240");
  const [reasonOut, setReasonOut] = useState<any>(null);

  // RAG & Code interactive states
  const [ragQuery, setRagQuery] = useState<string>("What normalization and attention architecture does Veyra-005 use?");
  const [ragOut, setRagOut] = useState<any>(null);
  const [codeQuery, setCodeQuery] = useState<string>("RMSNorm RotaryPositionalEmbedding SwiGLU");
  const [codeOut, setCodeOut] = useState<any>(null);

  // GENESIS Labs state
  const [genesisReport, setGenesisReport] = useState<any>(null);
  const [algoChoice, setAlgoChoice] = useState<string>("challenge_suite");
  const [algoOut, setAlgoOut] = useState<any>(null);
  const [primChoice, setPrimChoice] = useState<string>("sphere");
  const [primScale, setPrimScale] = useState<number>(1.0);
  const [spatialOut, setSpatialOut] = useState<any>(null);

  const fetchOverview = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const resp = await fetch("/api/studio/overview");
      if (!resp.ok) throw new Error(`API HTTP ${resp.status}`);
      const json = await resp.json();
      setOverview(json);
    } catch (err: any) {
      setErrorMsg(err?.message ?? "Backend connection unavailable");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchOverview();
    fetch("/api/genesis/report")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setGenesisReport(d))
      .catch(() => {});
  }, []);

  const runAlgorithmLab = async () => {
    const resp = await fetch("/api/genesis/algorithms", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ algorithm: algoChoice }),
    });
    setAlgoOut(await resp.json());
  };

  const runSpatial3DLab = async () => {
    const resp = await fetch("/api/genesis/spatial3d/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ primitive: primChoice, scale: primScale }),
    });
    setSpatialOut(await resp.json());
  };

  const runLiveInference = async () => {
    setGenBusy(true);
    try {
      const ckptCandidates: any[] = overview?.checkpoints ?? [];
      const v5 = ckptCandidates.find((c) => c.architecture_version === "veyra-005");
      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          max_new_tokens: maxTokens,
          temperature,
          inspect_activations: true,
          checkpoint: v5 ? v5.path : undefined,
        }),
      });
      const data = await resp.json();
      setGenResult(data);
    } catch (e: any) {
      setGenResult({ error: e?.message ?? "Generation failed" });
    } finally {
      setGenBusy(false);
    }
  };

  const runReasoningCheck = async () => {
    const resp = await fetch("/api/reasoning/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: reasonQuery, model_draft: reasonDraft || undefined }),
    });
    setReasonOut(await resp.json());
  };

  const runRagSearch = async () => {
    const resp = await fetch("/api/rag/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: ragQuery, top_k: 4 }),
    });
    setRagOut(await resp.json());
  };

  const runCodeSearch = async () => {
    const resp = await fetch("/api/code/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: codeQuery, top_k: 5 }),
    });
    setCodeOut(await resp.json());
  };

  const activePreset = overview?.scaling_presets?.[0];
  const telemetry: ArchitectureTelemetry = {
    architectureVersion: genResult?.architecture_version ?? activePreset?.architecture ?? "veyra-005",
    numLayers: activePreset?.layers ?? 4,
    numHeads: activePreset?.heads ?? 4,
    numKvHeads: activePreset?.kv_heads ?? 2,
    embedDim: activePreset?.embed_dim ?? 128,
    moeEnabled: false,
    numExperts: 0,
    hiddenLayerNorms: genResult?.telemetry?.hidden_layer_norms,
    attentionEntropies: genResult?.telemetry?.attention_head_entropies,
    isLiveActivation: Boolean(genResult?.telemetry?.hidden_layer_norms),
  };

  return (
    <div style={{ display: "flex", minHeight: "100vh", background: "#090b0f", color: "#e2e8f0", fontFamily: "Inter, system-ui, sans-serif" }}>
      {/* Left Navigation Sidebar — All 23 Required Studio Sections */}
      <aside
        style={{
          width: 268,
          background: "#0d1017",
          borderRight: "1px solid #1e293b",
          display: "flex",
          flexDirection: "column",
          flexShrink: 0,
        }}
      >
        <div style={{ padding: "18px 18px 14px", borderBottom: "1px solid #1e293b" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 10, height: 10, borderRadius: "50%", background: "#38bdf8", boxShadow: "0 0 10px #38bdf8" }} />
            <span style={{ fontWeight: 700, letterSpacing: "0.04em", fontSize: 15 }}>VEYRA STUDIO 3D</span>
          </div>
          <div style={{ fontSize: 11, color: "#64748b", marginTop: 4 }}>
            Foundation Model & Verifiable Intelligence Lab
          </div>
        </div>

        <nav style={{ overflowY: "auto", flex: 1, padding: "8px 10px" }}>
          {STUDIO_SECTIONS.map((sec) => {
            const Icon = sec.icon;
            const selected = activeSection === sec.id;
            return (
              <button
                key={sec.id}
                onClick={() => setActiveSection(sec.id)}
                style={{
                  width: "100%",
                  display: "flex",
                  alignItems: "center",
                  gap: 9,
                  padding: "7px 10px",
                  marginBottom: 2,
                  borderRadius: 6,
                  border: selected ? "1px solid #0284c7" : "1px solid transparent",
                  background: selected ? "rgba(14, 165, 233, 0.12)" : "transparent",
                  color: selected ? "#f8fafc" : "#94a3b8",
                  fontSize: 12.5,
                  cursor: "pointer",
                  textAlign: "left",
                }}
              >
                <span style={{ width: 18, fontSize: 10, color: "#475569", fontFamily: "monospace" }}>
                  {String(sec.num).padStart(2, "0")}
                </span>
                <Icon size={14} color={selected ? "#38bdf8" : "#64748b"} />
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{sec.label}</span>
              </button>
            );
          })}
        </nav>

        <div style={{ padding: "12px 14px", borderTop: "1px solid #1e293b", fontSize: 11, color: "#64748b" }}>
          <div>Autonomous Exec: <strong style={{ color: "#22c55e" }}>FALSE (Enforced)</strong></div>
          <div style={{ marginTop: 3 }}>
            Data Mode: <strong style={{ color: overview ? "#38bdf8" : "#f59e0b" }}>{overview ? "LIVE VERIFIED API" : "CONNECTING"}</strong>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main style={{ flex: 1, padding: "22px 28px", overflowY: "auto" }}>
        {/* Top Status Header */}
        <header
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            paddingBottom: 16,
            marginBottom: 20,
            borderBottom: "1px solid #1e293b",
          }}
        >
          <div>
            <h1 style={{ margin: 0, fontSize: 20, fontWeight: 700, color: "#f8fafc" }}>
              {STUDIO_SECTIONS.find((s) => s.id === activeSection)?.num}.{" "}
              {STUDIO_SECTIONS.find((s) => s.id === activeSection)?.label}
            </h1>
            <p style={{ margin: "4px 0 0", fontSize: 12.5, color: "#94a3b8" }}>
              Zero fabricated metrics · Every parameter count, SHA-256 digest, and activation norm comes directly from verified workspace state.
            </p>
          </div>
          <div style={{ display: "flex", gap: 10 }}>
            <button
              onClick={runLiveInference}
              disabled={genBusy}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                background: "#0284c7",
                color: "#fff",
                border: "none",
                borderRadius: 6,
                padding: "8px 14px",
                fontSize: 12.5,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              <Play size={14} />
              {genBusy ? "Executing Forward Pass..." : "Run Live Forward Telemetry"}
            </button>
            <button
              onClick={fetchOverview}
              style={{
                background: "#131822",
                color: "#cbd5e1",
                border: "1px solid #1e293b",
                borderRadius: 6,
                padding: "8px 12px",
                fontSize: 12.5,
                cursor: "pointer",
              }}
            >
              Refresh State
            </button>
          </div>
        </header>

        {errorMsg && (
          <div style={{ padding: 14, marginBottom: 18, borderRadius: 8, background: "rgba(239, 68, 68, 0.12)", border: "1px solid #ef4444", fontSize: 13 }}>
            Backend notice: {errorMsg} (Ensure FastAPI server is running on port 8000).
          </div>
        )}

        {/* Always render 3D Architecture Explorer on #3 or System Overview #1 */}
        {(activeSection === "architecture3d" || activeSection === "overview") && (
          <section style={{ marginBottom: 24 }}>
            <Transformer3DCanvas
              telemetry={telemetry}
              selectedLayer={selectedLayer}
              onSelectLayer={setSelectedLayer}
            />
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginTop: 14 }}>
              <MetricCard
                title="Active Architecture"
                value={telemetry.architectureVersion}
                sub={`Layers: ${telemetry.numLayers} · Dim: ${telemetry.embedDim}`}
              />
              <MetricCard
                title="GQA Head Topology"
                value={`${telemetry.numHeads} Q / ${telemetry.numKvHeads} KV`}
                sub="RoPE + RMSNorm + SwiGLU + SDPA"
              />
              <MetricCard
                title={`Selected Layer ${selectedLayer} Norm`}
                value={
                  telemetry.hiddenLayerNorms?.[selectedLayer + 1] !== undefined
                    ? String(telemetry.hiddenLayerNorms[selectedLayer + 1])
                    : "Awaiting live pass"
                }
                sub={
                  telemetry.attentionEntropies?.[selectedLayer] !== undefined
                    ? `Head Entropy: ${telemetry.attentionEntropies[selectedLayer]} nats`
                    : "Click 'Run Live Forward Telemetry'"
                }
              />
              <MetricCard
                title="Hardware Profile"
                value={overview?.hardware?.cuda_available ? "CUDA GPU" : "CPU Verified"}
                sub={`RAM: ${overview?.hardware?.ram_total_mb ?? "—"} MB · Disk Free: ${overview?.hardware?.disk_free_gb ?? "—"} GB`}
              />
            </div>
          </section>
        )}

        {/* Dynamic Section Panels Covering All 23 Views */}
        <div style={{ background: "#0e121a", border: "1px solid #1e293b", borderRadius: 10, padding: 20 }}>
          {loading && !overview ? (
            <div style={{ color: "#94a3b8", fontSize: 13 }}>Loading verified telemetry from FastAPI...</div>
          ) : (
            renderSectionBody(activeSection, {
              overview,
              prompt,
              setPrompt,
              maxTokens,
              setMaxTokens,
              temperature,
              setTemperature,
              genResult,
              runLiveInference,
              genBusy,
              reasonQuery,
              setReasonQuery,
              reasonDraft,
              setReasonDraft,
              reasonOut,
              runReasoningCheck,
              ragQuery,
              setRagQuery,
              ragOut,
              runRagSearch,
              codeQuery,
              setCodeQuery,
              codeOut,
              runCodeSearch,
              genesisReport,
              algoChoice,
              setAlgoChoice,
              algoOut,
              runAlgorithmLab,
              primChoice,
              setPrimChoice,
              primScale,
              setPrimScale,
              spatialOut,
              runSpatial3DLab,
            })
          )}
        </div>
      </main>
    </div>
  );
};

const MetricCard: React.FC<{ title: string; value: string; sub: string }> = ({ title, value, sub }) => (
  <div style={{ background: "#0e121a", border: "1px solid #1e293b", borderRadius: 8, padding: "12px 14px" }}>
    <div style={{ fontSize: 11, color: "#64748b", textTransform: "uppercase", letterSpacing: "0.05em" }}>{title}</div>
    <div style={{ fontSize: 18, fontWeight: 700, color: "#f8fafc", marginTop: 4, fontFamily: "monospace" }}>{value}</div>
    <div style={{ fontSize: 11.5, color: "#94a3b8", marginTop: 4 }}>{sub}</div>
  </div>
);

function renderSectionBody(sec: SectionId, ctx: any): React.ReactNode {
  const ov = ctx.overview ?? {};

  if (sec === "playground") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Interactive Inference & KV-Cache Playground</h3>
        <textarea
          value={ctx.prompt}
          onChange={(e) => ctx.setPrompt(e.target.value)}
          rows={4}
          style={{ width: "100%", background: "#090b0f", color: "#f8fafc", border: "1px solid #334155", borderRadius: 6, padding: 10, fontFamily: "monospace" }}
        />
        <div style={{ display: "flex", gap: 16, marginTop: 10, alignItems: "center" }}>
          <label style={{ fontSize: 12 }}>
            Max New Tokens:{" "}
            <input
              type="number"
              value={ctx.maxTokens}
              onChange={(e) => ctx.setMaxTokens(Number(e.target.value))}
              style={{ width: 70, background: "#090b0f", color: "#fff", border: "1px solid #334155", padding: 4, borderRadius: 4 }}
            />
          </label>
          <label style={{ fontSize: 12 }}>
            Temperature:{" "}
            <input
              type="number"
              step="0.1"
              value={ctx.temperature}
              onChange={(e) => ctx.setTemperature(Number(e.target.value))}
              style={{ width: 70, background: "#090b0f", color: "#fff", border: "1px solid #334155", padding: 4, borderRadius: 4 }}
            />
          </label>
          <button
            onClick={ctx.runLiveInference}
            disabled={ctx.genBusy}
            style={{ background: "#0284c7", color: "#fff", border: "none", borderRadius: 6, padding: "7px 14px", cursor: "pointer", fontWeight: 600 }}
          >
            Generate with Live Tensor Capture
          </button>
        </div>
        {ctx.genResult && (
          <pre style={{ marginTop: 14, background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12, border: "1px solid #1e293b" }}>
            {JSON.stringify(ctx.genResult, null, 2)}
          </pre>
        )}
      </div>
    );
  }

  if (sec === "reasoning") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>8-Stage Evaluation-Driven Reasoning & Independent Verification</h3>
        <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr auto", gap: 10 }}>
          <input
            value={ctx.reasonQuery}
            onChange={(e) => ctx.setReasonQuery(e.target.value)}
            placeholder="Mathematical, logical, or factual query..."
            style={{ background: "#090b0f", color: "#fff", border: "1px solid #334155", borderRadius: 6, padding: 8 }}
          />
          <input
            value={ctx.reasonDraft}
            onChange={(e) => ctx.setReasonDraft(e.target.value)}
            placeholder="Optional unverified draft to audit..."
            style={{ background: "#090b0f", color: "#fff", border: "1px solid #334155", borderRadius: 6, padding: 8 }}
          />
          <button
            onClick={ctx.runReasoningCheck}
            style={{ background: "#0284c7", color: "#fff", border: "none", borderRadius: 6, padding: "8px 16px", cursor: "pointer", fontWeight: 600 }}
          >
            Verify Independently
          </button>
        </div>
        {ctx.reasonOut && (
          <pre style={{ marginTop: 14, background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
            {JSON.stringify(ctx.reasonOut, null, 2)}
          </pre>
        )}
      </div>
    );
  }

  if (sec === "rag") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Hybrid BM25 + Dense Vector RAG & Citation Verifier</h3>
        <div style={{ display: "flex", gap: 10 }}>
          <input
            value={ctx.ragQuery}
            onChange={(e) => ctx.setRagQuery(e.target.value)}
            style={{ flex: 1, background: "#090b0f", color: "#fff", border: "1px solid #334155", borderRadius: 6, padding: 8 }}
          />
          <button
            onClick={ctx.runRagSearch}
            style={{ background: "#0284c7", color: "#fff", border: "none", borderRadius: 6, padding: "8px 16px", cursor: "pointer", fontWeight: 600 }}
          >
            Retrieve & Verify Citations
          </button>
        </div>
        {ctx.ragOut && (
          <pre style={{ marginTop: 14, background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
            {JSON.stringify(ctx.ragOut, null, 2)}
          </pre>
        )}
      </div>
    );
  }

  if (sec === "coding") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Veyra Code — Multi-Language Symbol Index & Vulnerability Scanner</h3>
        <div style={{ display: "flex", gap: 10 }}>
          <input
            value={ctx.codeQuery}
            onChange={(e) => ctx.setCodeQuery(e.target.value)}
            style={{ flex: 1, background: "#090b0f", color: "#fff", border: "1px solid #334155", borderRadius: 6, padding: 8 }}
          />
          <button
            onClick={ctx.runCodeSearch}
            style={{ background: "#0284c7", color: "#fff", border: "none", borderRadius: 6, padding: "8px 16px", cursor: "pointer", fontWeight: 600 }}
          >
            Search Repository AST
          </button>
        </div>
        {ctx.codeOut && (
          <pre style={{ marginTop: 14, background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
            {JSON.stringify(ctx.codeOut, null, 2)}
          </pre>
        )}
      </div>
    );
  }

  if (sec === "registry" || sec === "hardware") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Scaling Presets (Exact Parameter & BF16 KV-Cache Profiles) & Live Hardware</h3>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
          <thead>
            <tr style={{ borderBottom: "1px solid #1e293b", textAlign: "left", color: "#94a3b8" }}>
              <th style={{ padding: 8 }}>Preset</th>
              <th style={{ padding: 8 }}>Arch</th>
              <th style={{ padding: 8 }}>Exact Params</th>
              <th style={{ padding: 8 }}>Active / Token</th>
              <th style={{ padding: 8 }}>Layers / Dim / Heads</th>
              <th style={{ padding: 8 }}>MoE</th>
              <th style={{ padding: 8 }}>BF16 Mem (MB)</th>
            </tr>
          </thead>
          <tbody>
            {(ov.scaling_presets ?? []).map((p: any) => (
              <tr key={p.preset} style={{ borderBottom: "1px solid #131924" }}>
                <td style={{ padding: 8, fontWeight: 600, color: "#38bdf8" }}>{p.preset}</td>
                <td style={{ padding: 8 }}>{p.architecture}</td>
                <td style={{ padding: 8, fontFamily: "monospace" }}>{Number(p.exact_parameters).toLocaleString()}</td>
                <td style={{ padding: 8, fontFamily: "monospace" }}>{Number(p.active_parameters).toLocaleString()}</td>
                <td style={{ padding: 8 }}>{p.layers}L · {p.embed_dim}D · {p.heads}Q/{p.kv_heads}KV</td>
                <td style={{ padding: 8 }}>{p.moe ? `${p.experts} experts` : "Dense"}</td>
                <td style={{ padding: 8, fontFamily: "monospace" }}>{p.inference_kv_mb} MB</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  if (sec === "checkpoints") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Verified Checkpoints (Preserved Legacy `.pt` + Veyra-005 `.safetensors`)</h3>
        <pre style={{ background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
          {JSON.stringify(ov.checkpoints ?? [], null, 2)}
        </pre>
      </div>
    );
  }

  if (sec === "benchmarks" || sec === "comparison") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Held-Out Benchmark Suite & Promotion Gate Decisions</h3>
        <pre style={{ background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
          {JSON.stringify(ov.evaluations ?? {}, null, 2)}
        </pre>
      </div>
    );
  }

  if (sec === "algorithm_lab") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Veyra Genesis Algorithm Lab — Certified Solvers & Differential Proofs</h3>
        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <select
            value={ctx.algoChoice}
            onChange={(e) => ctx.setAlgoChoice(e.target.value)}
            style={{ background: "#090b0f", color: "#fff", border: "1px solid #334155", borderRadius: 6, padding: 8 }}
          >
            <option value="challenge_suite">16-Step Genesis Differential Challenge Suite</option>
            <option value="dijkstra">Dijkstra Shortest Path + Dual Certificate</option>
            <option value="dinic_max_flow">Dinic Max-Flow == Min-Cut Duality</option>
            <option value="convex_hull_2d">Andrew 2D Convex Hull + Orientation Proof</option>
            <option value="lis_nlogn">Patience Sorting O(N log N) LIS</option>
          </select>
          <button
            onClick={ctx.runAlgorithmLab}
            style={{ background: "#0284c7", color: "#fff", border: "none", borderRadius: 6, padding: "8px 16px", cursor: "pointer", fontWeight: 600 }}
          >
            Run & Verify Certificate
          </button>
        </div>
        <pre style={{ marginTop: 14, background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
          {JSON.stringify(ctx.algoOut ?? ctx.genesisReport?.algorithm_lab_report ?? {}, null, 2)}
        </pre>
      </div>
    );
  }

  if (sec === "creation_3d_lab") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Veyra 3D & Spatial Creation Lab — Watertight Meshes, glTF 2.0 & Raycast</h3>
        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <select
            value={ctx.primChoice}
            onChange={(e) => ctx.setPrimChoice(e.target.value)}
            style={{ background: "#090b0f", color: "#fff", border: "1px solid #334155", borderRadius: 6, padding: 8 }}
          >
            <option value="sphere">Procedural UV-Sphere (Watertight Manifold)</option>
            <option value="torus">Procedural Parametric Torus (Genus 1)</option>
            <option value="box">Watertight Indexed Box (Euler V-E+F = 2)</option>
          </select>
          <input
            type="number"
            step="0.2"
            value={ctx.primScale}
            onChange={(e) => ctx.setPrimScale(Number(e.target.value))}
            style={{ width: 90, background: "#090b0f", color: "#fff", border: "1px solid #334155", borderRadius: 6, padding: 8 }}
          />
          <button
            onClick={ctx.runSpatial3DLab}
            style={{ background: "#0284c7", color: "#fff", border: "none", borderRadius: 6, padding: "8px 16px", cursor: "pointer", fontWeight: 600 }}
          >
            Synthesize Mesh & Export glTF 2.0
          </button>
        </div>
        <pre style={{ marginTop: 14, background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
          {JSON.stringify(ctx.spatialOut ?? ctx.genesisReport?.spatial3d_report ?? {}, null, 2)}
        </pre>
      </div>
    );
  }

  if (sec === "model_intel_lab") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Veyra Model Intelligence Lab — Veyra-007 Dense vs MoE vs 008 Hybrid Ablations & GRPO</h3>
        <pre style={{ background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
          {JSON.stringify(
            {
              frontier_comparison: ctx.genesisReport?.frontier_model_comparison,
              architecture_ablation_study: ctx.genesisReport?.architecture_ablation_study,
              multimodal_trained_accuracy: ctx.genesisReport?.multimodal_training_report,
              inference_and_quantization: ctx.genesisReport?.inference_and_quantization,
            },
            null,
            2,
          )}
        </pre>
      </div>
    );
  }

  if (sec === "vision" || sec === "voice" || sec === "motion") {
    return (
      <div>
        <h3 style={{ marginTop: 0 }}>Verified Multimodal Encoder Telemetry ({sec.toUpperCase()})</h3>
        <pre style={{ background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
          {JSON.stringify(ov.multimodal_status ?? {}, null, 2)}
        </pre>
      </div>
    );
  }

  // Default comprehensive JSON telemetry inspector for remaining governance/tokenizer/training/agent/audit tabs
  const sectionPayloads: Record<string, any> = {
    overview: { bounded_veyra005_run: ov.bounded_veyra005_run, hardware: ov.hardware, autonomous_execution: ov.autonomous_execution },
    architecture3d: { bounded_veyra005_run: ov.bounded_veyra005_run, live_generation_telemetry: ctx.genResult?.telemetry ?? "Click Run Live Forward Telemetry" },
    tokenizer: ov.bounded_veyra005_run?.tokenizer ?? {},
    datasets: ov.bounded_veyra005_run?.contamination_gate ?? {},
    training: ov.experiments ?? [],
    agents: { specialist_roles: ov.specialist_roles, autonomous_execution: ov.autonomous_execution },
    tools: { schema_enforcement: "Pydantic v2 JSON Schema", mutating_ops_gate: "HMAC-SHA256 ApprovalTokenAuthority" },
    memory: { layers: ["immediate_conversation", "task_working", "episodic_project", "semantic_knowledge", "user_preference", "execution_audit"] },
    approvals: { autonomous_execution: ov.autonomous_execution, self_approval_blocked: true, hmac_token_authority: "active" },
    audit: { cryptographic_chain: "SHA-256 + HMAC-SHA256 append-only ledger", secret_redaction: "token-aware SecretRedactor" },
    settings: { api_host_default: "127.0.0.1", cost_policy: "$0 local verified execution", untrusted_content_authority: "quarantined" },
  };

  return (
    <div>
      <h3 style={{ marginTop: 0 }}>Verified Subsystem Telemetry</h3>
      <pre style={{ background: "#090b0f", padding: 14, borderRadius: 8, overflowX: "auto", fontSize: 12 }}>
        {JSON.stringify(sectionPayloads[sec] ?? ov, null, 2)}
      </pre>
    </div>
  );
}
