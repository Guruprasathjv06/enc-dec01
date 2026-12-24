import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Check, Copy, Trash2 } from "lucide-react";
import { api } from "../services/api";
import type { HistoryItem } from "../types/api";

export function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  function loadHistory() {
    api
      .getHistory(100)
      .then(setItems)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load history"));
  }

  useEffect(() => {
    loadHistory();
  }, []);

  async function handleClear() {
    try {
      await api.clearHistory();
      setItems([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear history");
    }
  }

  function handleCopy(item: HistoryItem) {
    navigator.clipboard.writeText(item.output_text);
    setCopiedId(item.id);
    setTimeout(() => setCopiedId(null), 1500);
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
            Transliteration History
          </h1>
          <p className="text-sm text-slate-600">
            Persisted in local SQLite via SQLAlchemy.
          </p>
        </div>

        <button
          type="button"
          onClick={handleClear}
          disabled={items.length === 0}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-rose-50 hover:bg-rose-100 border border-rose-200 text-rose-700 text-xs font-semibold disabled:opacity-40"
        >
          <Trash2 className="w-4 h-4" />
          <span>Clear History</span>
        </button>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">
          {error}
        </div>
      )}

      {items.length === 0 ? (
        <div className="glass-panel rounded-2xl p-8 text-center text-sm text-slate-500">
          No transliterations recorded yet. Try the Studio to generate predictions.
        </div>
      ) : (
        <div className="glass-panel rounded-2xl overflow-hidden">
          <div className="divide-y divide-slate-200">
            {items.map((item) => (
              <div
                key={item.id}
                className="p-4 flex flex-wrap items-center justify-between gap-4 hover:bg-slate-50"
              >
                <div className="space-y-1">
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-sm text-blue-700 font-semibold">
                      {item.input_text}
                    </span>
                    <span className="text-slate-400">→</span>
                    <span className="text-xl font-semibold text-slate-900">{item.output_text}</span>
                  </div>
                  <p className="text-xs text-slate-500">
                    {item.target_language_name} ({item.target_language}) • {item.decoding} •{" "}
                    {item.inference_time_ms} ms • {new Date(item.created_at).toLocaleString()}
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => handleCopy(item)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white border border-slate-300 text-xs text-slate-700 hover:bg-slate-50"
                >
                  {copiedId === item.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                      <span className="text-emerald-700 font-medium">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </motion.div>
  );
}
