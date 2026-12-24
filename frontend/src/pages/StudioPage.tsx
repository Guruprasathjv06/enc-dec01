import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Check, Clock, Copy, Eraser, Loader2, Sparkles } from "lucide-react";
import { api } from "../services/api";
import type { DecodingMethod, LanguageEntry, TransliterateResponse } from "../types/api";

export function StudioPage() {
  const [languages, setLanguages] = useState<LanguageEntry[]>([]);
  const [targetLang, setTargetLang] = useState("ta");
  const [inputText, setInputText] = useState("vanakkam");
  const [decoding, setDecoding] = useState<DecodingMethod>("beam_search");
  const [beamWidth, setBeamWidth] = useState(4);
  const [result, setResult] = useState<TransliterateResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    api
      .getLanguages()
      .then((res) => {
        setLanguages(res.languages);
        const firstOp = res.languages.find((l) => l.operational);
        if (firstOp) {
          setTargetLang((prev) =>
            res.languages.some((l) => l.code === prev && l.operational) ? prev : firstOp.code
          );
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load languages"));

    api
      .getSettings()
      .then((s) => {
        if (s.default_language) setTargetLang(s.default_language);
        if (s.default_decoding) setDecoding(s.default_decoding);
        if (s.default_beam_width) setBeamWidth(s.default_beam_width);
      })
      .catch(() => {});
  }, []);

  const selectedLangObj = languages.find((l) => l.code === targetLang);
  const operationalLangs = languages.filter((l) => l.operational);

  async function handleTransliterate() {
    const trimmed = inputText.trim();
    if (!trimmed) {
      setError("Please enter Romanized text to transliterate.");
      return;
    }
    if (trimmed.length > 64) {
      setError("Input text must be 64 characters or fewer.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.transliterate({
        text: trimmed,
        target_language: targetLang,
        decoding,
        beam_width: beamWidth,
        save_history: true,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Transliteration failed");
    } finally {
      setLoading(false);
    }
  }

  function handleCopy() {
    if (!result?.output) return;
    navigator.clipboard.writeText(result.output);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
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
            Transliteration Studio
          </h1>
          <p className="text-sm text-slate-600">
            Real-time Romanized-to-native-script inference via your locally trained Transformer.
          </p>
        </div>
        {selectedLangObj && (
          <button
            type="button"
            onClick={() => setInputText(selectedLangObj.sample_roman)}
            className="text-xs px-3 py-1.5 rounded-lg bg-blue-50 hover:bg-blue-100 text-blue-700 border border-blue-200 font-medium"
          >
            Sample ({selectedLangObj.name}): "{selectedLangObj.sample_roman}"
          </button>
        )}
      </div>

      <div className="glass-panel rounded-2xl p-6 space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1.5">
              Target Language ({operationalLangs.length} operational)
            </label>
            <select
              value={targetLang}
              onChange={(e) => {
                const next = e.target.value;
                setTargetLang(next);
                const found = languages.find((l) => l.code === next);
                if (found?.sample_roman) setInputText(found.sample_roman);
              }}
              className="w-full rounded-xl bg-white border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 focus:outline-none focus:border-blue-500"
            >
              {languages.map((lang) => (
                <option key={lang.code} value={lang.code} disabled={!lang.operational}>
                  {lang.name} ({lang.native_name}) [{lang.code}]
                  {!lang.operational ? ` — ${lang.status}` : ""}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1.5">
              Decoding Strategy
            </label>
            <div className="grid grid-cols-2 gap-2">
              {(["greedy", "beam_search"] as DecodingMethod[]).map((method) => (
                <button
                  key={method}
                  type="button"
                  onClick={() => setDecoding(method)}
                  className={`px-3 py-2.5 rounded-xl text-xs font-semibold border transition-colors ${
                    decoding === method
                      ? "bg-blue-50 border-blue-500 text-blue-700"
                      : "bg-white border-slate-300 text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {method === "greedy" ? "Greedy" : "Beam Search"}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1.5">
              Beam Width {decoding === "greedy" ? "(Inactive in Greedy)" : `(${beamWidth})`}
            </label>
            <input
              type="range"
              min={1}
              max={6}
              value={beamWidth}
              disabled={decoding === "greedy"}
              onChange={(e) => setBeamWidth(Number(e.target.value))}
              className="w-full accent-violet-600 mt-2 disabled:opacity-40"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-600">
                Romanized Input ({inputText.length}/64)
              </span>
              <button
                type="button"
                onClick={() => {
                  setInputText("");
                  setResult(null);
                  setError(null);
                }}
                className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-slate-900"
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>Clear</span>
              </button>
            </div>
            <textarea
              rows={4}
              maxLength={64}
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleTransliterate();
                }
              }}
              placeholder="Enter Romanized word or phrase (e.g., vanakkam, namaste, namaskaram)..."
              className="w-full rounded-xl bg-slate-50 border border-slate-300 p-4 text-base text-slate-900 placeholder-slate-400 focus:outline-none focus:border-blue-500 focus:bg-white resize-none font-mono"
            />
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-600">
                Native-Script Output ({selectedLangObj?.script || "Script"})
              </span>
              <button
                type="button"
                onClick={handleCopy}
                disabled={!result?.output}
                className="inline-flex items-center gap-1 text-xs text-slate-600 hover:text-slate-900 disabled:opacity-40"
              >
                {copied ? (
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
            <div className="h-[122px] rounded-xl bg-slate-50 border border-slate-300 p-4 flex items-center justify-between">
              {loading ? (
                <div className="flex items-center gap-2 text-blue-600 text-sm font-medium">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Running Encoder–Decoder inference...</span>
                </div>
              ) : result ? (
                <p className="text-2xl sm:text-3xl font-semibold text-slate-900 tracking-wide break-all">
                  {result.output}
                </p>
              ) : (
                <p className="text-sm text-slate-400">
                  Transliterated native-script output will appear here.
                </p>
              )}
            </div>
          </div>
        </div>

        {error && (
          <div className="p-3.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">
            {error}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-4 pt-1">
          <button
            type="button"
            disabled={loading || operationalLangs.length === 0}
            onClick={handleTransliterate}
            className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-gradient-to-r from-blue-600 to-violet-600 hover:from-blue-500 hover:to-violet-500 disabled:opacity-50 text-white font-semibold text-sm shadow-md shadow-blue-600/20"
          >
            {loading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Sparkles className="w-4 h-4" />
            )}
            <span>Transliterate</span>
          </button>

          {result && (
            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-500">
              <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                <Clock className="w-3.5 h-3.5" />
                {result.inference_time_ms} ms
              </span>
              <span>Decoding: {result.decoding}</span>
              <span>Model: v{result.model_version}</span>
            </div>
          )}
        </div>
      </div>
    </motion.div>
  );
}
