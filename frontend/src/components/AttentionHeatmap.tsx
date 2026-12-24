interface AttentionHeatmapProps {
  title: string;
  subtitle?: string;
  matrix: number[][];
  rowLabels: string[];
  colLabels: string[];
}

export function AttentionHeatmap({
  title,
  subtitle,
  matrix,
  rowLabels,
  colLabels,
}: AttentionHeatmapProps) {
  if (!matrix.length || !matrix[0]?.length) {
    return (
      <div className="glass-panel rounded-xl p-4 text-sm text-slate-500">
        No attention matrix available.
      </div>
    );
  }

  return (
    <div className="glass-panel rounded-xl p-4 space-y-3 overflow-x-auto">
      <div>
        <h4 className="font-display font-semibold text-sm text-slate-900">{title}</h4>
        {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
      </div>

      <div className="inline-block min-w-full">
        <table className="border-collapse text-xs font-mono">
          <thead>
            <tr>
              <th className="p-1.5 text-left text-slate-500">Q \ K</th>
              {colLabels.map((col, j) => (
                <th
                  key={`${col}-${j}`}
                  className="p-1.5 text-center text-slate-700 font-semibold min-w-[38px]"
                >
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={`row-${i}`}>
                <td className="p-1.5 pr-3 text-slate-800 font-semibold whitespace-nowrap">
                  {rowLabels[i] ?? `t${i}`}
                </td>
                {row.map((val, j) => {
                  const clamped = Math.max(0, Math.min(1, val));
                  const alpha = 0.06 + clamped * 0.88;
                  return (
                    <td
                      key={`cell-${i}-${j}`}
                      title={`Query "${rowLabels[i]}" -> Key "${colLabels[j]}": ${(clamped * 100).toFixed(1)}%`}
                      className="p-1.5 text-center border border-slate-200 rounded-sm transition-transform hover:scale-105"
                      style={{
                        backgroundColor: `rgba(109, 40, 217, ${alpha.toFixed(3)})`,
                        color: clamped > 0.45 ? "#ffffff" : "#1e293b",
                      }}
                    >
                      {clamped.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
