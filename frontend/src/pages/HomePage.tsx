import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import {
  ArrowRight,
  Cpu,
  Database,
  FlaskConical,
  Globe2,
  Layers,
  Sparkles,
} from "lucide-react";
import { api } from "../services/api";
import type { HealthResponse, LanguageEntry } from "../types/api";

interface HomePageProps {
  health: HealthResponse | null;
}

export function HomePage({ health }: HomePageProps) {
  const [languages, setLanguages] = useState<LanguageEntry[]>([]);

  useEffect(() => {
    api
      .getLanguages()
      .then((res) => setLanguages(res.languages))
      .catch(() => {});
  }, []);

  const operational = languages.filter((l) => l.operational);

  return (
    <div className="space-y-12">
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
        className="glass-panel rounded-2xl p-8 md:p-12 relative overflow-hidden"
      >
        <div className="max-w-3xl space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-50 border border-blue-200 text-blue-700 text-xs font-semibold">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Custom PyTorch Encoder–Decoder Transformer</span>
          </div>
          <h1 className="font-display text-3xl sm:text-5xl font-bold tracking-tight text-slate-900 leading-tight">
            Multilingual Indian Script{" "}
            <span className="gradient-text">Transliteration</span> Built From Scratch
          </h1>
          <p className="text-slate-600 text-base sm:text-lg leading-relaxed">
            TranslitAI converts Romanized text into native Indian scripts using one shared
            multilingual Encoder–Decoder Transformer trained locally on verified AI4Bharat
            Aksharantar datasets—featuring custom multi-head attention, causal decoding, beam
            search, and live attention inspection.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              to="/studio"
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-gradient-to-r from-blue-600 to-violet-600 hover:from-blue-500 hover:to-violet-500 text-white font-semibold text-sm shadow-md shadow-blue-600/20 transition-all"
            >
              <span>Try Transliteration</span>
              <ArrowRight className="w-4 h-4" />
            </Link>
            <Link
              to="/lab"
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-white hover:bg-slate-50 border border-slate-300 text-slate-800 font-semibold text-sm transition-colors"
            >
              <FlaskConical className="w-4 h-4 text-violet-600" />
              <span>Open Transformer Lab</span>
            </Link>
          </div>

          {health && health.model_status !== "MODEL READY" && (
            <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-amber-900 text-sm">
              <strong>Status: {health.model_status}</strong> — Missing artifacts:{" "}
              {health.missing_artifacts.join(", ") || "None"}
            </div>
          )}
        </div>
      </motion.section>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="glass-panel rounded-xl p-6 space-y-2.5">
          <Layers className="w-6 h-6 text-blue-600" />
          <h3 className="font-display font-semibold text-slate-900">
            Custom Encoder–Decoder
          </h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Built from scratch in PyTorch with sinusoidal positional encoding, scaled dot-product
            attention, masked decoder self-attention, and encoder–decoder cross-attention.
          </p>
        </div>
        <div className="glass-panel rounded-xl p-6 space-y-2.5">
          <Globe2 className="w-6 h-6 text-violet-600" />
          <h3 className="font-display font-semibold text-slate-900">
            Language-Conditioned Multilingual Model
          </h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            One shared Transformer conditions on target-language tokens (e.g.{" "}
            <code className="text-slate-900 bg-slate-100 px-1 rounded">&lt;lang:ta&gt;</code>,{" "}
            <code className="text-slate-900 bg-slate-100 px-1 rounded">&lt;lang:hi&gt;</code>) with
            temperature-balanced multilingual sampling.
          </p>
        </div>
        <div className="glass-panel rounded-xl p-6 space-y-2.5">
          <Database className="w-6 h-6 text-emerald-600" />
          <h3 className="font-display font-semibold text-slate-900">
            100% Genuine Inference & Metrics
          </h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Every prediction, CER metric, loss curve, and attention heatmap comes directly from
            locally trained weights and held-out test sets—no external APIs or lookup tables.
          </p>
        </div>
      </section>

      <section className="glass-panel rounded-2xl p-6 sm:p-8 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-xl font-bold text-slate-900">
              Supported Languages ({operational.length} Operational / {languages.length} Registered)
            </h2>
            <p className="text-sm text-slate-500">
              Discovered from AI4Bharat Aksharantar and verified locally.
            </p>
          </div>
          <Link
            to="/languages"
            className="text-sm text-blue-600 hover:text-blue-700 font-semibold inline-flex items-center gap-1"
          >
            <span>Explore all languages</span>
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
          {languages.slice(0, 12).map((lang) => (
            <div
              key={lang.code}
              className="rounded-xl bg-slate-50 border border-slate-200 p-3 space-y-1"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono font-semibold text-blue-600">{lang.code}</span>
                <span
                  className={`text-[10px] px-1.5 py-0.5 rounded-full font-medium ${
                    lang.operational
                      ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                      : "bg-slate-200 text-slate-600"
                  }`}
                >
                  {lang.operational ? "Ready" : lang.status}
                </span>
              </div>
              <p className="font-semibold text-sm text-slate-900 truncate">{lang.name}</p>
              <p className="text-sm text-violet-700 truncate">{lang.native_name}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="glass-panel rounded-2xl p-6 sm:p-8 grid grid-cols-1 md:grid-cols-2 gap-6 items-center">
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-blue-600 text-sm font-semibold">
            <Cpu className="w-4 h-4" />
            <span>How It Works</span>
          </div>
          <h2 className="font-display text-2xl font-bold text-slate-900">
            From Romanized Characters to Native Script
          </h2>
          <ol className="space-y-2 text-sm text-slate-600 list-decimal list-inside">
            <li>Romanized text is normalized (NFC + lowercase) and prefixed with a target language token.</li>
            <li>The Transformer Encoder computes contextual character representations via multi-head self-attention.</li>
            <li>The Transformer Decoder autoregressively predicts native Unicode characters using causal self-attention and cross-attention over the Encoder states.</li>
            <li>Greedy decoding or Beam Search produces the final native-script string.</li>
          </ol>
        </div>
        <div className="rounded-xl bg-slate-50 border border-slate-200 p-5 space-y-3">
          <h3 className="text-xs uppercase tracking-wider text-slate-500 font-semibold">
            Technology Stack
          </h3>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            {[
              ["Deep Learning", "PyTorch (Custom Transformer)"],
              ["Dataset", "AI4Bharat Aksharantar"],
              ["Backend", "FastAPI + Pydantic + Uvicorn"],
              ["Database", "SQLite + SQLAlchemy"],
              ["Frontend", "React + TypeScript + Vite"],
              ["Visuals", "Tailwind CSS + Recharts"],
            ].map(([k, v]) => (
              <div key={k} className="p-2.5 rounded-lg bg-white border border-slate-200">
                <p className="text-slate-500">{k}</p>
                <p className="text-slate-900 font-semibold mt-0.5">{v}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
