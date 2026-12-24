import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Cpu, Layers, Sliders } from "lucide-react";
import { api } from "../services/api";
import type { ModelInfoResponse } from "../types/api";

export function ModelDashboardPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getModelInfo()
      .then(setInfo)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load model info"));
  }, []);

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">
        {error}
      </div>
    );
  }

  if (!info) {
    return <p className="text-sm text-slate-500">Loading model metadata...</p>;
  }

  const tCfg = info.transformer_config;
  const trCfg = info.training_config;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
            Model Architecture Dashboard
          </h1>
          <p className="text-sm text-slate-600">
            Live inspection of loaded PyTorch weights, architecture dimensions, and training configuration.
          </p>
        </div>
        <span
          className={`px-3 py-1 rounded-full text-xs font-semibold border ${
            info.model_status === "MODEL READY"
              ? "bg-emerald-50 text-emerald-700 border-emerald-200"
              : "bg-amber-50 text-amber-700 border-amber-200"
          }`}
        >
          {info.model_status}
        </span>
      </div>

      {info.missing_artifacts.length > 0 && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-amber-900 text-sm">
          Missing model artifacts: {info.missing_artifacts.join(", ")}
        </div>
      )}

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        {[
          ["Parameters", info.parameter_count ? info.parameter_count.toLocaleString() : "0"],
          ["Vocabulary Size", info.vocab_size ? info.vocab_size.toLocaleString() : "0"],
          ["Compute Device", info.device.toUpperCase()],
          ["Model Version", info.version || "Not exported"],
        ].map(([label, val]) => (
          <div key={label} className="glass-panel rounded-xl p-4">
            <p className="text-xs text-slate-500">{label}</p>
            <p className="font-display text-xl font-bold text-slate-900 mt-1">{val}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2 text-blue-600 font-semibold text-sm">
            <Layers className="w-4 h-4" />
            <span>Transformer Architecture ({info.architecture})</span>
          </div>
          <div className="grid grid-cols-2 gap-3 text-sm">
            {[
              ["Encoder Layers", tCfg.num_encoder_layers ?? "—"],
              ["Decoder Layers", tCfg.num_decoder_layers ?? "—"],
              ["Attention Heads", tCfg.num_heads ?? "—"],
              ["Embedding Dim (d_model)", tCfg.d_model ?? "—"],
              ["Feed-Forward Dim (d_ff)", tCfg.d_ff ?? "—"],
              ["Max Sequence Length", tCfg.max_seq_len ?? "—"],
              ["Dropout", tCfg.dropout ?? "—"],
              ["Shared Embeddings", String(tCfg.share_embeddings ?? "—")],
            ].map(([k, v]) => (
              <div key={String(k)} className="rounded-lg bg-slate-50 border border-slate-200 p-3">
                <p className="text-xs text-slate-500">{k}</p>
                <p className="font-mono font-semibold text-slate-900 mt-0.5">{String(v)}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2 text-violet-600 font-semibold text-sm">
            <Sliders className="w-4 h-4" />
            <span>Training Configuration</span>
          </div>
          <div className="grid grid-cols-2 gap-3 text-sm">
            {[
              ["Batch Size", trCfg.batch_size ?? "—"],
              ["Learning Rate", trCfg.learning_rate ?? "—"],
              ["Epochs Configured", trCfg.epochs ?? "—"],
              ["Gradient Clip", trCfg.grad_clip ?? "—"],
              ["Sampling Temperature", trCfg.temperature ?? "—"],
              ["Max Train / Lang", trCfg.max_train_per_lang ?? "—"],
              ["Mixed Precision (AMP)", String(trCfg.use_amp ?? "—")],
              ["Training Device", String(trCfg.device ?? "—")],
            ].map(([k, v]) => (
              <div key={String(k)} className="rounded-lg bg-slate-50 border border-slate-200 p-3">
                <p className="text-xs text-slate-500">{k}</p>
                <p className="font-mono font-semibold text-slate-900 mt-0.5">{String(v)}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="glass-panel rounded-2xl p-6 space-y-2">
        <div className="flex items-center gap-2 text-emerald-700 text-sm font-semibold">
          <Cpu className="w-4 h-4" />
          <span>Artifact Manifest Summary</span>
        </div>
        <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded-xl p-4 overflow-x-auto">
          {JSON.stringify(info.manifest, null, 2)}
        </pre>
      </div>
    </motion.div>
  );
}
