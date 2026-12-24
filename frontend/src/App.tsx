import { BrowserRouter, Route, Routes } from "react-router-dom";
import { useSystemHealth } from "./hooks/useSystemHealth";
import { MainLayout } from "./layouts/MainLayout";
import { AboutPage } from "./pages/AboutPage";
import { EvaluationDashboardPage } from "./pages/EvaluationDashboardPage";
import { HistoryPage } from "./pages/HistoryPage";
import { HomePage } from "./pages/HomePage";
import { LanguagesPage } from "./pages/LanguagesPage";
import { ModelDashboardPage } from "./pages/ModelDashboardPage";
import { StudioPage } from "./pages/StudioPage";
import { TransformerLabPage } from "./pages/TransformerLabPage";

export function App() {
  const { health, error, refresh } = useSystemHealth();

  return (
    <BrowserRouter>
      <MainLayout health={health} healthError={error} onRefreshHealth={refresh}>
        <Routes>
          <Route path="/" element={<HomePage health={health} />} />
          <Route path="/studio" element={<StudioPage />} />
          <Route path="/languages" element={<LanguagesPage />} />
          <Route path="/model" element={<ModelDashboardPage />} />
          <Route path="/evaluation" element={<EvaluationDashboardPage />} />
          <Route path="/lab" element={<TransformerLabPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/about" element={<AboutPage />} />
        </Routes>
      </MainLayout>
    </BrowserRouter>
  );
}

export default App;
