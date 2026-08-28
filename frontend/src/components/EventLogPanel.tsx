import React, { useState, useEffect } from 'react';
import { Terminal, Download, RefreshCw, Filter } from 'lucide-react';
import { EventLogEntry } from '../types';
import { api } from '../services/api';

export const EventLogPanel: React.FC = () => {
  const [logs, setLogs] = useState<EventLogEntry[]>([]);
  const [loading, setLoading] = useState<boolean>(false);

  const fetchLogs = async () => {
    setLoading(true);
    try {
      const data = await api.getLogs(50);
      setLogs(data);
    } catch (e) {
      console.error('Error fetching logs:', e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchLogs();
    const interval = setInterval(fetchLogs, 3000);
    return () => clearInterval(interval);
  }, []);

  const downloadJSONLogs = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(logs, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `astra_experiment_logs_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  return (
    <div className="flex flex-col bg-[#070c18] border border-cyan-950/80 rounded-lg p-4 font-mono">
      
      {/* Header */}
      <div className="flex items-center justify-between pb-3 mb-3 border-b border-slate-800">
        <div className="flex items-center space-x-2">
          <Terminal className="w-4 h-4 text-cyan-400" />
          <h2 className="text-xs font-bold tracking-wider text-slate-200 uppercase">SYSTEM EVENT LOG</h2>
        </div>

        <div className="flex items-center space-x-2">
          <button
            onClick={fetchLogs}
            className="p-1 rounded bg-slate-900 border border-slate-800 text-slate-400 hover:text-cyan-400"
            title="Refresh logs"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
          <button
            onClick={downloadJSONLogs}
            className="flex items-center space-x-1 text-[11px] text-cyan-400 bg-cyan-950 px-2 py-0.5 rounded border border-cyan-800 hover:bg-cyan-900"
          >
            <Download className="w-3.5 h-3.5" />
            <span>EXPORT JSON</span>
          </button>
        </div>
      </div>

      {/* Log Feed Table */}
      <div className="overflow-y-auto max-h-[160px] pr-1 space-y-1.5 scrollbar-thin scrollbar-thumb-slate-800">
        {logs.length === 0 ? (
          <div className="text-center text-xs text-slate-500 py-4">No events logged yet.</div>
        ) : (
          logs.slice().reverse().map((entry, idx) => {
            const isAlert = entry.status === 'OUT_OF_SEQUENCE' || entry.status === 'STEP_SKIPPED';
            const isSuccess = entry.status === 'CORRECT_ACTION' || entry.status === 'COMPLETED';

            return (
              <div
                key={idx}
                className={`p-2 rounded border text-[11px] flex items-center justify-between font-mono ${
                  isAlert
                    ? 'bg-rose-950/30 border-rose-800/60 text-rose-300'
                    : isSuccess
                    ? 'bg-emerald-950/30 border-emerald-800/60 text-emerald-300'
                    : 'bg-[#040812] border-slate-800 text-slate-300'
                }`}
              >
                <div className="flex items-center space-x-2 truncate">
                  <span className="text-slate-500 font-mono text-[10px]">
                    {entry.timestamp.substring(11, 19)}
                  </span>
                  <span className="font-bold">[{entry.step_name}]</span>
                  <span>act: <strong className="text-cyan-300">{entry.detected_activity}</strong></span>
                </div>

                <div className="flex items-center space-x-3">
                  <span className="text-[10px]">{(entry.confidence * 100).toFixed(0)}%</span>
                  <span className={`px-1.5 py-0.2 rounded text-[9px] font-bold ${
                    isAlert ? 'bg-rose-950 border border-rose-700 text-rose-300' : 'bg-slate-900 border border-slate-800 text-slate-300'
                  }`}>
                    {entry.status}
                  </span>
                </div>
              </div>
            );
          })
        )}
      </div>

    </div>
  );
};
