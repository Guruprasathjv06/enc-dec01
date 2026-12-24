import type { ReactNode } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  Activity,
  BookOpen,
  Cpu,
  FlaskConical,
  Globe2,
  History as HistoryIcon,
  Home,
  Languages,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import type { HealthResponse } from "../types/api";

interface MainLayoutProps {
  children: ReactNode;
  health: HealthResponse | null;
  healthError: string | null;
  onRefreshHealth: () => void;
}

const NAV_ITEMS = [
  { path: "/", label: "Home", icon: Home },
  { path: "/studio", label: "Studio", icon: Sparkles },
  { path: "/languages", label: "Languages", icon: Globe2 },
  { path: "/model", label: "Model Info", icon: Cpu },
  { path: "/evaluation", label: "Evaluation", icon: Activity },
  { path: "/lab", label: "Transformer Lab", icon: FlaskConical },
  { path: "/history", label: "History", icon: HistoryIcon },
  { path: "/about", label: "About", icon: BookOpen },
];

export function MainLayout({
  children,
  health,
  healthError,
  onRefreshHealth,
}: MainLayoutProps) {
  const { pathname } = useLocation();
  const isReady = health?.model_status === "MODEL READY";

  return (
    <div className="min-h-screen flex flex-col text-slate-900">
      <header className="sticky top-0 z-40 border-b border-slate-200/90 bg-white/85 backdrop-blur-xl">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <Link to="/" className="flex items-center gap-2.5 shrink-0">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-blue-600 to-violet-600 flex items-center justify-center shadow-md shadow-blue-600/20">
              <Languages className="w-5 h-5 text-white" />
            </div>
            <div>
              <span className="font-display font-bold text-lg tracking-tight text-slate-900">
                Translit<span className="gradient-text">AI</span>
              </span>
              <p className="text-[10px] text-slate-500 leading-none">
                Custom Encoder–Decoder Transformer
              </p>
            </div>
          </Link>

          <nav className="hidden lg:flex items-center gap-1">
            {NAV_ITEMS.map(({ path, label, icon: Icon }) => {
              const active = pathname === path;
              return (
                <Link
                  key={path}
                  to={path}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                    active
                      ? "bg-blue-50 text-blue-700 border border-blue-200"
                      : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            <div
              className={`flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold border ${
                healthError
                  ? "bg-rose-50 text-rose-700 border-rose-200"
                  : isReady
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                  : "bg-amber-50 text-amber-700 border-amber-200"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  healthError
                    ? "bg-rose-500"
                    : isReady
                    ? "bg-emerald-500 animate-pulse"
                    : "bg-amber-500"
                }`}
              />
              <span>
                {healthError
                  ? "BACKEND OFFLINE"
                  : health?.model_status || "CHECKING..."}
              </span>
            </div>
            <button
              type="button"
              onClick={onRefreshHealth}
              title="Refresh backend status"
              className="p-1.5 rounded-lg text-slate-500 hover:text-slate-900 hover:bg-slate-100 transition-colors"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="lg:hidden border-t border-slate-200 px-4 py-2 flex items-center gap-1.5 overflow-x-auto">
          {NAV_ITEMS.map(({ path, label, icon: Icon }) => {
            const active = pathname === path;
            return (
              <Link
                key={path}
                to={path}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium whitespace-nowrap ${
                  active
                    ? "bg-blue-50 text-blue-700 border border-blue-200"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </Link>
            );
          })}
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8">
        {children}
      </main>

      <footer className="border-t border-slate-200 bg-white/80 py-6">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-slate-500">
          <p>
            TranslitAI — Multilingual AI Transliteration Using Custom PyTorch Encoder–Decoder Transformers
          </p>
          <p>
            Trained locally on{" "}
            <a
              href="https://huggingface.co/datasets/ai4bharat/Aksharantar"
              target="_blank"
              rel="noreferrer"
              className="text-blue-600 hover:underline font-medium"
            >
              AI4Bharat Aksharantar
            </a>
          </p>
        </div>
      </footer>
    </div>
  );
}
