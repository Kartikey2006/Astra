import React, { useState } from 'react';
import { Play, SkipForward, AlertTriangle, CheckCircle2, RotateCcw, Camera, ShieldCheck, Cloud, Sparkles } from 'lucide-react';
import { api } from '../services/api';
import { SequenceValidationState } from '../types';

interface DemoControlsProps {
  sequenceState?: SequenceValidationState;
  onRefreshState?: () => void;
}

export const DemoControls: React.FC<DemoControlsProps> = ({ sequenceState, onRefreshState }) => {
  const [loading, setLoading] = useState<string | null>(null);
  const [geminiResult, setGeminiResult] = useState<string | null>(null);
  const [captureStatus, setCaptureStatus] = useState<string | null>(null);

  const handleStart = async () => {
    setLoading('start');
    try {
      await api.startExperiment();
      if (onRefreshState) onRefreshState();
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(null);
    }
  };

  const handleSimulateCorrect = async () => {
    setLoading('correct');
    try {
      const expected = sequenceState?.expected_actions?.[0] || 'OPEN_NOTEBOOK';
      await api.triggerDemoOverride(expected, 0.95);
      if (onRefreshState) onRefreshState();
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(null);
    }
  };

  const handleSimulateViolation = async () => {
    setLoading('violation');
    try {
      // Simulate an out-of-order action like CLOSE_NOTEBOOK when step 1 or 2 is expected
      await api.triggerDemoOverride('CLOSE_NOTEBOOK', 0.92);
      if (onRefreshState) onRefreshState();
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(null);
    }
  };

  const handleSkipStep = async () => {
    setLoading('skip');
    try {
      await api.skipStep();
      if (onRefreshState) onRefreshState();
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(null);
    }
  };

  const handleRecover = async () => {
    setLoading('recover');
    try {
      await api.clearDemoOverride();
      if (onRefreshState) onRefreshState();
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(null);
    }
  };

  const handleReset = async () => {
    setLoading('reset');
    try {
      await api.clearDemoOverride();
      await api.resetExperiment();
      if (onRefreshState) onRefreshState();
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(null);
    }
  };

  const handleDatasetCapture = async () => {
    setLoading('capture');
    setCaptureStatus(null);
    try {
      const res = await api.captureDatasetSample();
      setCaptureStatus(`Saved ${res.image_filename} with ${res.objects_count} objects to data/bootstrap/`);
      setTimeout(() => setCaptureStatus(null), 4000);
    } catch (e: any) {
      setCaptureStatus(`Capture error: ${e.message}`);
      setTimeout(() => setCaptureStatus(null), 4000);
    } finally {
      setLoading(null);
    }
  };

  const handleGeminiVerify = async () => {
    setLoading('gemini');
    setGeminiResult(null);
    try {
      const res = await api.verifyWithGemini(sequenceState?.current_step_name);
      if (res.status === 'SUCCESS') {
        setGeminiResult(`Gemini: ${res.verified ? 'VERIFIED' : 'UNVERIFIED'} - ${res.explanation}`);
      } else if (res.status === 'UNCONFIGURED') {
        setGeminiResult('Gemini: Optional cloud verifier is OFF (GEMINI_API_KEY not configured).');
      } else {
        setGeminiResult(`Gemini: ${res.explanation}`);
      }
      setTimeout(() => setGeminiResult(null), 6000);
    } catch (e: any) {
      setGeminiResult(`Gemini error: ${e.message}`);
      setTimeout(() => setGeminiResult(null), 5000);
    } finally {
      setLoading(null);
    }
  };

  return (
    <div className="flex flex-col bg-[#070c18] border border-cyan-950/80 rounded-lg p-4 font-mono space-y-3">
      
      {/* Header */}
      <div className="flex items-center justify-between pb-2 border-b border-slate-800">
        <div className="flex items-center space-x-2">
          <ShieldCheck className="w-4 h-4 text-cyan-400" />
          <h2 className="text-xs font-bold tracking-wider text-slate-200 uppercase">OPERATIONS & DATASET CONTROLS</h2>
        </div>
        <span className="text-[10px] text-cyan-400 bg-cyan-950 px-2 py-0.5 rounded border border-cyan-800">
          NOTEBOOK EXPERIMENT PROTOCOL
        </span>
      </div>

      {/* Control Buttons Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-8 gap-2">
        
        {/* Start */}
        <button
          onClick={handleStart}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-cyan-600 hover:bg-cyan-500 text-black font-bold text-xs transition shadow-[0_0_10px_rgba(0,240,255,0.3)] disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5" />
          <span>START</span>
        </button>

        {/* Correct Action */}
        <button
          onClick={handleSimulateCorrect}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-emerald-950 border border-emerald-600 text-emerald-300 hover:bg-emerald-900 font-bold text-xs transition disabled:opacity-50"
        >
          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
          <span>ADVANCE STEP</span>
        </button>

        {/* Violation Test */}
        <button
          onClick={handleSimulateViolation}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-rose-950 border border-rose-600 text-rose-300 hover:bg-rose-900 font-bold text-xs transition disabled:opacity-50"
        >
          <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
          <span>VIOLATION</span>
        </button>

        {/* Skip Step */}
        <button
          onClick={handleSkipStep}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-amber-950 border border-amber-600 text-amber-300 hover:bg-amber-900 font-bold text-xs transition disabled:opacity-50"
        >
          <SkipForward className="w-3.5 h-3.5 text-amber-400" />
          <span>SKIP STEP</span>
        </button>

        {/* Recover */}
        <button
          onClick={handleRecover}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-indigo-950 border border-indigo-600 text-indigo-300 hover:bg-indigo-900 font-bold text-xs transition disabled:opacity-50"
        >
          <RotateCcw className="w-3.5 h-3.5 text-indigo-400" />
          <span>RECOVER</span>
        </button>

        {/* Reset */}
        <button
          onClick={handleReset}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-slate-900 border border-slate-700 text-slate-300 hover:bg-slate-800 font-bold text-xs transition disabled:opacity-50"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>RESET</span>
        </button>

        {/* Capture for Dataset */}
        <button
          onClick={handleDatasetCapture}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-teal-950 border border-teal-600 text-teal-300 hover:bg-teal-900 font-bold text-xs transition disabled:opacity-50"
          title="Save camera frame & detections to data/bootstrap/ for future model training"
        >
          <Camera className="w-3.5 h-3.5 text-teal-400" />
          <span>CAPTURE</span>
        </button>

        {/* Optional Gemini Verification */}
        <button
          onClick={handleGeminiVerify}
          disabled={loading !== null}
          className="flex items-center justify-center space-x-1.5 p-2 rounded bg-cyan-950 border border-cyan-500 text-cyan-300 hover:bg-cyan-900 font-bold text-xs transition disabled:opacity-50"
          title="Trigger secondary verification via Gemini cloud API"
        >
          <Cloud className="w-3.5 h-3.5 text-cyan-400" />
          <span>VERIFY CLOUD</span>
        </button>

      </div>

      {/* Notifications / Status Feedback */}
      {(captureStatus || geminiResult) && (
        <div className="text-xs p-2 rounded bg-slate-950 border border-slate-800 text-slate-300">
          {captureStatus && <p className="text-teal-400">{captureStatus}</p>}
          {geminiResult && <p className="text-cyan-300">{geminiResult}</p>}
        </div>
      )}

    </div>
  );
};
