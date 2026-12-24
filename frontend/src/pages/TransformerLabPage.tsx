import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { FlaskConical, Loader2, Play } from "lucide-react";
import { AttentionHeatmap } from "../components/AttentionHeatmap";
import { api } from "../services/api";
import type { AttentionResponse, DecodingMethod, LanguageEntry } from "../types/api";

type LabTab = "prediction" | "encoder" | "decoder" | "attention" | "architecture";

export function TransformerLabPage() {
  const [languages, setLanguages] = useState<LanguageEntry[]>([]);
  const [targetLang, setTargetLang] = useState("ta");
  const [text, setText] = useState("vanakkam");
  const [decoding, setDecoding] = useState<DecodingMethod>("greedy");
  const [activeTab, setActiveTab] = useState<LabTab>("prediction");

  const [encLayer, setEncLayer] = useState(0);
  const [decLayer, setDecLayer] = useState(0);
  const [headIdx, setHeadIdx] = useState(0);

  const [trace, setTrace] = useState<AttentionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getLanguages()
      .then((res) => {
        setLanguages(res.languages);
        const firstOp = res.languages.find((l) => l.operational);
        if (firstOp) {
          setTargetLang(firstOp.code);
          setText(firstOp.sample_roman);
        }
      })
      .catch(() => {});
  }, []);

  async function runInspection() {
    if (!text.trim()) {
      setError("Enter Romanized text to inspect.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.inspectAttention({
        text: text.trim(),
        target_language: targetLang,
        decoding,
        beam_width: 4,
      });
      setTrace(res);
      setEncLayer(0);
      setDecLayer(0);
      setHeadIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Attention inspection failed");
    } finally {
      setLoading(false);
    }
  }

  const operationalLangs = languages.filter((l) => l.operational);

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900 flex items-center gap-2.5">
          <FlaskConical className="w-7 h-7 text-violet-600" />
          <span>Interactive Transformer Lab</span>
        </h1>
        <p className="text-sm text-slate-600">
          Inspect real embeddings, sinusoidal positional encodings, causal masks, multi-head
          self-attention, cross-attention, and step-by-step autoregressive generation.
        </p>
      </div>

      <div className="glass-panel rounded-2xl p-5 grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Romanized Input</label>
          <input
            type="text"
            maxLength={64}
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="w-full rounded-xl bg-white border border-slate-300 px-3 py-2 text-sm text-slate-900 font-mono"
          />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Target Language</label>
          <select
            value={targetLang}
            onChange={(e) => {
              const code = e.target.value;
              setTargetLang(code);
              const found = languages.find((l) => l.code === code);
              if (found) setText(found.sample_roman);
            }}
            className="w-full rounded-xl bg-white border border-slate-300 px-3 py-2 text-sm text-slate-900"
          >
            {operationalLangs.map((l) => (
              <option key={l.code} value={l.code}>
                {l.name} ({l.code})
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Decoding</label>
          <select
            value={decoding}
            onChange={(e) => setDecoding(e.target.value as DecodingMethod)}
            className="w-full rounded-xl bg-white border border-slate-300 px-3 py-2 text-sm text-slate-900"
          >
            <option value="greedy">Greedy Decoding</option>
            <option value="beam_search">Beam Search (width=4)</option>
          </select>
        </div>
        <button
          type="button"
          onClick={runInspection}
          disabled={loading || operationalLangs.length === 0}
          className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-blue-600 to-violet-600 hover:from-blue-500 hover:to-violet-500 text-white text-sm font-semibold disabled:opacity-50"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
          <span>Inspect Forward Pass</span>
        </button>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">
          {error}
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        {(
          [
            ["prediction", "Prediction Explorer"],
            ["encoder", "Encoder Explorer"],
            ["decoder", "Decoder Explorer"],
            ["attention", "Attention Explorer"],
            ["architecture", "Architecture Explorer"],
          ] as Array<[LabTab, string]>
        ).map(([tab, label]) => (
          <button
            key={tab}
            type="button"
            onClick={() => setActiveTab(tab)}
            className={`px-4 py-2 rounded-xl text-xs font-semibold border transition-colors ${
              activeTab === tab
                ? "bg-violet-50 border-violet-500 text-violet-700"
                : "bg-white border-slate-300 text-slate-600 hover:text-slate-900"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {activeTab === "architecture" && (
        <div className="glass-panel rounded-2xl p-6 space-y-5">
          <h3 className="font-display text-lg font-bold text-slate-900">
            Custom Encoder–Decoder Transformer Architecture
          </h3>
          <p className="text-sm text-slate-700">
            Scaled Dot-Product Attention:{" "}
            <code className="px-2 py-1 rounded bg-slate-100 text-blue-700 font-semibold">
              Attention(Q, K, V) = Softmax((Q K^T) / sqrt(d_k)) V
            </code>
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5 text-sm">
            <div className="rounded-xl bg-blue-50/60 border border-blue-200 p-5 space-y-2">
              <h4 className="font-display font-semibold text-blue-800">
                1. Transformer Encoder Stack
              </h4>
              <ul className="space-y-1.5 text-slate-700 list-disc list-inside text-xs leading-relaxed">
                <li>Input: <code>[&lt;lang:code&gt;, c_1, ..., c_m, &lt;eos&gt;]</code></li>
                <li>Token Embedding scaled by sqrt(d_model) + Sinusoidal Positional Encoding</li>
                <li>N Encoder Layers: Pre-LN Multi-Head Self-Attention (with source padding mask) + Residual + Pre-LN GELU Feed-Forward Network</li>
                <li>Output: Contextual memory tensor <code>H_enc</code> of shape <code>[B, S, d_model]</code></li>
              </ul>
            </div>
            <div className="rounded-xl bg-violet-50/60 border border-violet-200 p-5 space-y-2">
              <h4 className="font-display font-semibold text-violet-800">
                2. Transformer Decoder Stack
              </h4>
              <ul className="space-y-1.5 text-slate-700 list-disc list-inside text-xs leading-relaxed">
                <li>Starts autoregressively with target language token <code>[&lt;lang:code&gt;]</code></li>
                <li>Masked Multi-Head Self-Attention with lower-triangular causal mask</li>
                <li>Encoder–Decoder Cross-Attention: Query = Decoder states, Key/Value = <code>H_enc</code></li>
                <li>Position-wise FFN + Final LayerNorm + Linear projection to shared vocabulary</li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {!trace && activeTab !== "architecture" && (
        <div className="glass-panel rounded-2xl p-8 text-center text-sm text-slate-500">
          Click <strong>Inspect Forward Pass</strong> above to capture real embeddings, causal masks,
          autoregressive steps, and multi-head attention weights from the trained model.
        </div>
      )}

      {trace && activeTab === "prediction" && (
        <div className="space-y-5">
          <div className="glass-panel rounded-2xl p-6 flex flex-wrap items-center justify-between gap-4">
            <div>
              <p className="text-xs text-slate-500">
                Generated Native Output ({trace.target_language_name})
              </p>
              <p className="text-3xl font-bold text-slate-900 mt-1">{trace.output}</p>
            </div>
            <div className="text-xs text-slate-600 space-y-1 text-right">
              <p>
                Source Tokens:{" "}
                <code className="text-blue-700 bg-blue-50 px-1.5 py-0.5 rounded">
                  {trace.source_tokens.join(" ")}
                </code>
              </p>
              <p>
                Target Tokens:{" "}
                <code className="text-violet-700 bg-violet-50 px-1.5 py-0.5 rounded">
                  {trace.target_output_tokens.join(" ")}
                </code>
              </p>
              <p>Inspection Time: {trace.inference_time_ms} ms</p>
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-6 space-y-3">
            <h3 className="font-display font-semibold text-slate-900">
              Autoregressive Step-by-Step Character Probabilities
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {trace.step_trace.map((st) => (
                <div key={st.step} className="rounded-xl bg-slate-50 border border-slate-200 p-3 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-500 font-medium">Step {st.step}</span>
                    <span className="font-mono text-emerald-700 font-semibold">
                      {(st.probability * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="text-xl font-bold text-slate-900">{st.token}</p>
                  <div className="space-y-1 pt-1 border-t border-slate-200">
                    {st.top_candidates.slice(0, 3).map((c, idx) => (
                      <div key={idx} className="flex items-center justify-between text-[11px] text-slate-600">
                        <span className="font-mono text-slate-900">{c.token}</span>
                        <span>{(c.probability * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {trace.beam_candidates.length > 0 && (
            <div className="glass-panel rounded-2xl p-6 space-y-3">
              <h3 className="font-display font-semibold text-slate-900">Beam Search Candidates</h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {trace.beam_candidates.map((b) => (
                  <div key={b.rank} className="rounded-xl bg-slate-50 border border-slate-200 p-3 flex items-center justify-between">
                    <div>
                      <span className="text-xs text-slate-500">Rank #{b.rank}</span>
                      <p className="text-lg font-semibold text-slate-900">{b.text}</p>
                    </div>
                    <span className="text-xs font-mono text-blue-700 font-semibold">
                      score: {b.score}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {trace && (activeTab === "encoder" || activeTab === "decoder" || activeTab === "attention") && (
        <div className="space-y-5">
          <div className="glass-panel rounded-xl p-4 flex flex-wrap items-center gap-6 text-xs">
            <div className="flex items-center gap-2">
              <span className="text-slate-600 font-medium">Encoder Layer:</span>
              {Array.from({ length: trace.num_encoder_layers }, (_, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setEncLayer(idx)}
                  className={`px-2.5 py-1 rounded-lg font-mono font-semibold ${
                    encLayer === idx ? "bg-blue-600 text-white" : "bg-slate-100 text-slate-700"
                  }`}
                >
                  L{idx + 1}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2">
              <span className="text-slate-600 font-medium">Decoder Layer:</span>
              {Array.from({ length: trace.num_decoder_layers }, (_, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setDecLayer(idx)}
                  className={`px-2.5 py-1 rounded-lg font-mono font-semibold ${
                    decLayer === idx ? "bg-violet-600 text-white" : "bg-slate-100 text-slate-700"
                  }`}
                >
                  L{idx + 1}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2">
              <span className="text-slate-600 font-medium">Attention Head:</span>
              {Array.from({ length: trace.num_heads }, (_, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setHeadIdx(idx)}
                  className={`px-2.5 py-1 rounded-lg font-mono font-semibold ${
                    headIdx === idx ? "bg-emerald-600 text-white" : "bg-slate-100 text-slate-700"
                  }`}
                >
                  H{idx + 1}
                </button>
              ))}
            </div>
          </div>

          {activeTab === "encoder" && (
            <div className="space-y-5">
              <div className="glass-panel rounded-xl p-5 space-y-3">
                <h4 className="font-display font-semibold text-slate-900 text-sm">
                  Token Embedding & Encoder Output L2 Norms
                </h4>
                <div className="flex flex-wrap gap-2">
                  {trace.source_tokens.map((tok, i) => (
                    <div key={i} className="rounded-lg bg-slate-50 border border-slate-200 px-3 py-2 text-xs font-mono">
                      <p className="text-slate-900 font-bold">{tok}</p>
                      <p className="text-blue-700">emb: {trace.encoder_embedding_norms[i]}</p>
                      <p className="text-violet-700">enc: {trace.encoder_output_norms[i]}</p>
                    </div>
                  ))}
                </div>
              </div>

              <AttentionHeatmap
                title={`Encoder Self-Attention (Layer ${encLayer + 1}, Head ${headIdx + 1})`}
                subtitle="Contextualizes Romanized source tokens conditioned on target language token"
                matrix={trace.encoder_attentions[encLayer]?.[headIdx] || []}
                rowLabels={trace.source_tokens}
                colLabels={trace.source_tokens}
              />
            </div>
          )}

          {activeTab === "decoder" && (
            <div className="space-y-5">
              <AttentionHeatmap
                title={`Decoder Masked Self-Attention (Layer ${decLayer + 1}, Head ${headIdx + 1})`}
                subtitle="Lower-triangular causal attention over previously generated target characters"
                matrix={trace.decoder_self_attentions[decLayer]?.[headIdx] || []}
                rowLabels={trace.target_input_tokens}
                colLabels={trace.target_input_tokens}
              />
              <AttentionHeatmap
                title={`Encoder–Decoder Cross-Attention (Layer ${decLayer + 1}, Head ${headIdx + 1})`}
                subtitle="Query = Decoder representation, Key/Value = Encoder representation"
                matrix={trace.decoder_cross_attentions[decLayer]?.[headIdx] || []}
                rowLabels={trace.target_output_tokens}
                colLabels={trace.source_tokens}
              />
            </div>
          )}

          {activeTab === "attention" && (
            <div className="space-y-5">
              <AttentionHeatmap
                title={`Cross-Attention Alignment (Decoder L${decLayer + 1}, Head ${headIdx + 1})`}
                subtitle="Shows which Romanized source characters each predicted native character attends to"
                matrix={trace.decoder_cross_attentions[decLayer]?.[headIdx] || []}
                rowLabels={trace.target_output_tokens}
                colLabels={trace.source_tokens}
              />
              <AttentionHeatmap
                title={`Encoder Self-Attention (Encoder L${encLayer + 1}, Head ${headIdx + 1})`}
                matrix={trace.encoder_attentions[encLayer]?.[headIdx] || []}
                rowLabels={trace.source_tokens}
                colLabels={trace.source_tokens}
              />
            </div>
          )}
        </div>
      )}
    </motion.div>
  );
}
