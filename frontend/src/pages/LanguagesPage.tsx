import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Search } from "lucide-react";
import { api } from "../services/api";
import type { LanguageEntry } from "../types/api";

export function LanguagesPage() {
  const [languages, setLanguages] = useState<LanguageEntry[]>([]);
  const [query, setQuery] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getLanguages()
      .then((res) => setLanguages(res.languages))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load languages"));
  }, []);

  const filtered = languages.filter((l) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      l.name.toLowerCase().includes(q) ||
      l.code.toLowerCase().includes(q) ||
      l.script.toLowerCase().includes(q)
    );
  });

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
            Language Explorer
          </h1>
          <p className="text-sm text-slate-600">
            Complete language registry with dataset availability, training status, and evaluation metrics.
          </p>
        </div>

        <div className="relative w-full sm:w-72">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by language, code, script..."
            className="w-full rounded-xl bg-white border border-slate-300 pl-9 pr-3 py-2 text-sm text-slate-900 placeholder-slate-400 focus:outline-none focus:border-blue-500"
          />
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {filtered.map((lang) => (
          <div
            key={lang.code}
            className="glass-panel rounded-xl p-5 space-y-3 flex flex-col justify-between"
          >
            <div className="space-y-2">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="font-display font-semibold text-lg text-slate-900">
                    {lang.name}{" "}
                    <span className="text-violet-700 text-base font-normal">
                      ({lang.native_name})
                    </span>
                  </h3>
                  <p className="text-xs text-slate-500">
                    ISO: <code className="text-blue-600 font-semibold">{lang.code}</code> • Script:{" "}
                    {lang.script} • Aksharantar: <code>{lang.aksharantar_key}</code>
                  </p>
                </div>
                <span
                  className={`text-[11px] px-2.5 py-0.5 rounded-full font-semibold shrink-0 ${
                    lang.operational
                      ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                      : lang.dataset_available
                      ? "bg-amber-50 text-amber-700 border border-amber-200"
                      : "bg-slate-100 text-slate-600"
                  }`}
                >
                  {lang.status}
                </span>
              </div>

              {lang.sample_output && (
                <div className="rounded-lg bg-slate-50 border border-slate-200 px-3 py-2 text-xs flex items-center justify-between">
                  <span className="font-mono text-slate-600">{lang.sample_roman}</span>
                  <span className="text-slate-400">→</span>
                  <span className="text-base text-slate-900 font-semibold">{lang.sample_output}</span>
                </div>
              )}
            </div>

            <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-200 text-xs">
              <div>
                <p className="text-slate-500">Train Pairs</p>
                <p className="text-slate-900 font-mono font-semibold">
                  {lang.processed_counts?.train?.toLocaleString() ?? "0"}
                </p>
              </div>
              <div>
                <p className="text-slate-500">CER</p>
                <p className="text-slate-900 font-mono font-semibold">
                  {lang.evaluation ? `${(lang.evaluation.cer * 100).toFixed(1)}%` : "—"}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Exact Match</p>
                <p className="text-slate-900 font-mono font-semibold">
                  {lang.evaluation
                    ? `${(lang.evaluation.exact_match_accuracy * 100).toFixed(1)}%`
                    : "—"}
                </p>
              </div>
            </div>
          </div>
        ))}
      </div>
    </motion.div>
  );
}
