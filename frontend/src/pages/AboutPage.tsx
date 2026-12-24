import { motion } from "framer-motion";

export function AboutPage() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6 max-w-4xl"
    >
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
          About TranslitAI
        </h1>
        <p className="text-sm text-slate-600">
          Multilingual AI Transliteration Using Custom Encoder–Decoder Transformers
        </p>
      </div>

      <div className="glass-panel rounded-2xl p-6 space-y-4 text-sm text-slate-700 leading-relaxed">
        <h2 className="font-display text-lg font-semibold text-slate-900">Project Objective</h2>
        <p>
          TranslitAI is a full-stack NLP research and engineering platform that converts Romanized
          phonetic text into native Indian scripts without relying on external transliteration APIs
          or hardcoded lookup dictionaries. Every transliteration is generated autoregressively by
          a custom PyTorch Encoder–Decoder Transformer trained locally.
        </p>

        <h2 className="font-display text-lg font-semibold text-slate-900 pt-2">
          Technical Architecture
        </h2>
        <ul className="list-disc list-inside space-y-1.5">
          <li>
            <strong>Shared Character Vocabulary</strong>: Unicode NFC-normalized character tokens
            paired with special language conditioning tokens (e.g.{" "}
            <code className="bg-slate-100 px-1 rounded">&lt;lang:ta&gt;</code>).
          </li>
          <li>
            <strong>Custom Transformer Encoder</strong>: Scaled character embeddings, sinusoidal
            positional encodings, and multi-head self-attention layers with padding masks.
          </li>
          <li>
            <strong>Custom Transformer Decoder</strong>: Masked causal self-attention, encoder–decoder
            cross-attention, feed-forward networks, and greedy + beam search decoding.
          </li>
        </ul>

        <h2 className="font-display text-lg font-semibold text-slate-900 pt-2">
          Dataset & Training Methodology
        </h2>
        <p>
          Training data is acquired automatically from{" "}
          <a
            href="https://huggingface.co/datasets/ai4bharat/Aksharantar"
            target="_blank"
            rel="noreferrer"
            className="text-blue-600 hover:underline font-medium"
          >
            AI4Bharat Aksharantar
          </a>{" "}
          (CC license), deduplicated with strict train/validation/test separation, and balanced across
          languages using temperature-scaled sampling.
        </p>

        <h2 className="font-display text-lg font-semibold text-slate-900 pt-2">
          Hardware Scope & Limitations
        </h2>
        <p>
          When trained on a CPU-only machine without NVIDIA CUDA acceleration, per-language sample
          counts and epoch budgets are bounded to fit local RAM and time limits. Larger GPU training
          runs on the full 26M-pair corpus substantially improve exact-match accuracy on longer or
          less frequent words.
        </p>
      </div>
    </motion.div>
  );
}
