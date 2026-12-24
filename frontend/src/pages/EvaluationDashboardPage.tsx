import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../services/api";
import type { EvaluationResponse } from "../types/api";

export function EvaluationDashboardPage() {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getEvaluation()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load evaluation"));
  }, []);

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">
        {error}
      </div>
    );
  }

  if (!data) {
    return <p className="text-sm text-slate-500">Loading evaluation metrics...</p>;
  }

  if (!data.available || !data.evaluation) {
    return (
      <div className="glass-panel rounded-2xl p-8 text-center space-y-2">
        <h2 className="font-display text-xl font-bold text-slate-900">{data.model_status}</h2>
        <p className="text-sm text-slate-600">
          Train and export the multilingual model to view genuine loss curves and per-language metrics.
        </p>
      </div>
    );
  }

  const ev = data.evaluation;
  const perLangList = Object.values(ev.per_language).map((item) => ({
    ...item,
    cerPct: Number((item.cer * 100).toFixed(2)),
    exactPct: Number((item.exact_match_accuracy * 100).toFixed(2)),
  }));

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
          Evaluation Dashboard
        </h1>
        <p className="text-sm text-slate-600">
          Measured on held-out Aksharantar test splits ({ev.total_evaluated_samples.toLocaleString()}{" "}
          samples across {ev.languages_evaluated} languages).
        </p>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
        {[
          ["Validation Loss", ev.overall_validation_loss.toFixed(4)],
          ["Test Loss", ev.overall_test_loss.toFixed(4)],
          ["Overall CER", `${(ev.overall_cer * 100).toFixed(2)}%`],
          ["Exact-Match Acc", `${(ev.overall_exact_match_accuracy * 100).toFixed(2)}%`],
          ["Avg Latency", `${ev.overall_avg_inference_ms.toFixed(1)} ms`],
        ].map(([label, val]) => (
          <div key={label} className="glass-panel rounded-xl p-4">
            <p className="text-xs text-slate-500">{label}</p>
            <p className="font-display text-xl font-bold text-slate-900 mt-1">{val}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <h3 className="font-display font-semibold text-slate-900">
            Training & Validation Loss Curve
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.training_history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="epoch" stroke="#475569" fontSize={12} />
                <YAxis stroke="#475569" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#ffffff",
                    borderColor: "#cbd5e1",
                    color: "#0f172a",
                  }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="train_loss"
                  name="Train Loss"
                  stroke="#2563eb"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="val_loss"
                  name="Validation Loss"
                  stroke="#7c3aed"
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6 space-y-4">
          <h3 className="font-display font-semibold text-slate-900">
            Per-Language CER (%) & Exact-Match Accuracy (%)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perLangList}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="code" stroke="#475569" fontSize={11} />
                <YAxis stroke="#475569" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#ffffff",
                    borderColor: "#cbd5e1",
                    color: "#0f172a",
                  }}
                />
                <Legend />
                <Bar dataKey="cerPct" name="CER (%)" fill="#ec4899" radius={[4, 4, 0, 0]} />
                <Bar
                  dataKey="exactPct"
                  name="Exact Match (%)"
                  fill="#10b981"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="glass-panel rounded-2xl p-6 overflow-x-auto space-y-4">
        <h3 className="font-display font-semibold text-slate-900">
          Per-Language Held-Out Test Comparison
        </h3>
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500 text-xs uppercase">
              <th className="py-2.5 pr-4">Language</th>
              <th className="py-2.5 pr-4">Val Loss</th>
              <th className="py-2.5 pr-4">Test Loss</th>
              <th className="py-2.5 pr-4">CER</th>
              <th className="py-2.5 pr-4">Word / Exact Acc</th>
              <th className="py-2.5 pr-4">Latency</th>
              <th className="py-2.5">Sample Prediction</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200">
            {perLangList.map((row) => {
              const sample = row.sample_predictions[0];
              return (
                <tr key={row.code} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-4 font-medium text-slate-900">
                    {row.name} <span className="text-slate-500 font-mono">({row.code})</span>
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-700">
                    {row.validation_loss.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-700">
                    {row.test_loss.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-rose-600 font-medium">
                    {(row.cer * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-emerald-700 font-medium">
                    {(row.exact_match_accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-700">
                    {row.avg_inference_ms.toFixed(1)} ms
                  </td>
                  <td className="py-2.5 text-xs text-slate-700">
                    {sample ? (
                      <span>
                        <code className="text-blue-600">{sample.source}</code> →{" "}
                        <span className="text-slate-900 font-semibold">{sample.prediction}</span>{" "}
                        <span className="text-slate-500">(ref: {sample.reference})</span>
                      </span>
                    ) : (
                      "—"
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </motion.div>
  );
}
