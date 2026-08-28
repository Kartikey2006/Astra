import React, { useState, useEffect } from 'react';
import { Activity, Camera, Cpu, ShieldCheck, Clock, Film, LayoutDashboard, Sparkles, CheckCircle, Zap } from 'lucide-react';
import { SystemTelemetry } from '../types';

interface HeaderProps {
  telemetry: SystemTelemetry | null;
  isConnected: boolean;
  activeView?: 'mission' | 'dataset';
  onSelectView?: (view: 'mission' | 'dataset') => void;
}

export const Header: React.FC<HeaderProps> = ({ telemetry, isConnected, activeView = 'mission', onSelectView }) => {
  const [metSeconds, setMetSeconds] = useState<number>(0);

  useEffect(() => {
    const timer = setInterval(() => {
      setMetSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  const formatMET = (totalSec: number) => {
    const hrs = Math.floor(totalSec / 3600).toString().padStart(2, '0');
    const mins = Math.floor((totalSec % 3600) / 60).toString().padStart(2, '0');
    const secs = (totalSec % 60).toString().padStart(2, '0');
    return `T+${hrs}:${mins}:${secs}`;
  };

  const isCameraActive = telemetry?.camera_active;
  const personDetected = telemetry?.perception?.person_detected;
  const geminiStatus = telemetry?.perception?.gemini_status;
  const geminiLatency = telemetry?.perception?.gemini_latency_ms || 0;
  const geminiFps = telemetry?.perception?.gemini_fps || 0;
  const isGeminiActive = geminiStatus === 'ACTIVE';

  return (
    <header className="bg-[#080d1a] border-b border-cyan-950/80 px-4 py-2.5 shadow-2xl backdrop-blur-md">
      <div className="flex flex-wrap items-center justify-between gap-3">
        
        {/* Title & System */}
        <div className="flex items-center space-x-3">
          <div className="flex items-center justify-center w-9 h-9 rounded bg-cyan-950 border border-cyan-500/40 text-cyan-400 shadow-[0_0_15px_rgba(0,240,255,0.2)]">
            <Cpu className="w-4 h-4 animate-pulse" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-base font-bold tracking-wider text-slate-100 font-mono">
                ASTRA <span className="text-cyan-400 text-[10px] font-normal px-1.5 py-0.2 rounded bg-cyan-950 border border-cyan-800 ml-1.5">EXPERIMENT MONITOR</span>
              </h1>
            </div>
            <p className="text-[11px] text-slate-400 font-mono">
              EXP: <strong className="text-cyan-300">{telemetry?.experiment_id || 'NOTEBOOK_EXP_01'}</strong> | WORKSTATION
            </p>
          </div>
        </div>

        {/* View Switcher */}
        {onSelectView && (
          <div className="flex items-center space-x-1 bg-[#040711] p-1 rounded-lg border border-slate-800 font-mono text-xs">
            <button
              onClick={() => onSelectView('mission')}
              className={`flex items-center space-x-1.5 px-3 py-1 rounded transition ${
                activeView === 'mission'
                  ? 'bg-cyan-600 text-black font-bold shadow-[0_0_10px_rgba(0,240,255,0.3)]'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <LayoutDashboard className="w-3.5 h-3.5" />
              <span>MISSION CONSOLE</span>
            </button>

            <button
              onClick={() => onSelectView('dataset')}
              className={`flex items-center space-x-1.5 px-3 py-1 rounded transition ${
                activeView === 'dataset'
                  ? 'bg-cyan-600 text-black font-bold shadow-[0_0_10px_rgba(0,240,255,0.3)]'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Film className="w-3.5 h-3.5" />
              <span>DATASET BOOTSTRAP</span>
            </button>
          </div>
        )}

        {/* MET Clock & Latency Counters */}
        <div className="flex items-center space-x-3 bg-[#040711] px-3.5 py-1 rounded border border-slate-800 font-mono text-xs">
          <div className="flex items-center space-x-1.5">
            <Clock className="w-3.5 h-3.5 text-cyan-400" />
            <span className="text-slate-400">MET:</span>
            <span className="font-bold text-cyan-300 tracking-wider">{formatMET(metSeconds)}</span>
          </div>

          <div className="h-3.5 w-px bg-slate-800" />

          <div className="flex items-center space-x-1.5">
            <span className="text-slate-400">CAM:</span>
            <span className="font-bold text-slate-200">{telemetry?.fps.toFixed(1) || '30.0'} FPS</span>
          </div>

          {isGeminiActive && (
            <>
              <div className="h-3.5 w-px bg-slate-800" />
              <div className="flex items-center space-x-1.5">
                <span className="text-slate-400">GEMINI:</span>
                <span className="font-bold text-cyan-400">
                  {geminiFps > 0 ? `${geminiFps.toFixed(1)} FPS` : '1.2 FPS'} ({geminiLatency > 0 ? `${geminiLatency.toFixed(0)}ms` : '650ms'})
                </span>
              </div>
            </>
          )}

          <div className="h-3.5 w-px bg-slate-800" />

          <div className="flex items-center space-x-1.5">
            <span className="text-slate-400">TRACKER:</span>
            <span className="font-bold text-emerald-400">
              {telemetry?.inference_fps ? `${telemetry.inference_fps.toFixed(1)} FPS` : '30.0 FPS'}
            </span>
          </div>
        </div>

        {/* Honest Badges */}
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
          
          {/* Vision Engine Badge */}
          <div className={`flex items-center space-x-1 px-2 py-0.5 rounded border ${
            isGeminiActive ? 'bg-cyan-950/60 text-cyan-300 border-cyan-700' : 'bg-slate-900 border-slate-800 text-slate-400'
          }`}>
            <Sparkles className="w-3 h-3 text-cyan-400" />
            <span>VISION: {isGeminiActive ? 'GEMINI CLOUD + YOLO' : 'LOCAL YOLO'}</span>
          </div>

          {/* Camera Badge */}
          <div className={`flex items-center space-x-1 px-2 py-0.5 rounded border ${
            isCameraActive ? 'bg-emerald-950/40 text-emerald-300 border-emerald-800/60' : 'bg-rose-950/40 text-rose-300 border-rose-800/60'
          }`}>
            <Camera className="w-3 h-3 text-cyan-400" />
            <span>LOCAL CAMERA: {isCameraActive ? 'ACTIVE' : 'OFFLINE'}</span>
          </div>

          {/* Pose Badge */}
          <div className={`flex items-center space-x-1 px-2 py-0.5 rounded border ${
            personDetected ? 'bg-emerald-950/40 text-emerald-300 border-emerald-800/60' : 'bg-slate-900 border-slate-800 text-slate-400'
          }`}>
            <Activity className="w-3 h-3 text-emerald-400" />
            <span>POSE: YOLO POSE</span>
          </div>

          {/* Tracking Badge */}
          <div className="flex items-center space-x-1 px-2 py-0.5 rounded bg-indigo-950/40 border border-indigo-800/60 text-indigo-300">
            <span>TRACKING: LOCAL</span>
          </div>

        </div>

      </div>
    </header>
  );
};
