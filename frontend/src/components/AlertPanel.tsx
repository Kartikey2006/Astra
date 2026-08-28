import React, { useEffect, useRef } from 'react';
import { AlertOctagon, CheckCircle, Volume2, ShieldAlert, RotateCcw } from 'lucide-react';
import { SequenceValidationState } from '../types';

interface AlertPanelProps {
  sequenceState?: SequenceValidationState;
  onRecover?: () => void;
}

export const AlertPanel: React.FC<AlertPanelProps> = ({ sequenceState, onRecover }) => {
  const isViolation = sequenceState?.alert_triggered;
  const lastAlertMsg = useRef<string>('');

  // Web Audio API Speech Synthesis Fallback for Browser Audio Output
  useEffect(() => {
    if (isViolation && sequenceState?.alert_message && sequenceState.alert_message !== lastAlertMsg.current) {
      lastAlertMsg.current = sequenceState.alert_message;
      if ('speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(sequenceState.alert_message);
        utterance.rate = 1.0;
        utterance.pitch = 1.0;
        window.speechSynthesis.speak(utterance);
      }
    }
  }, [isViolation, sequenceState?.alert_message]);

  const speakCurrentGuidance = () => {
    if (sequenceState?.guidance && 'speechSynthesis' in window) {
      const utterance = new SpeechSynthesisUtterance(sequenceState.guidance);
      window.speechSynthesis.speak(utterance);
    }
  };

  return (
    <div className={`flex flex-col border rounded-lg p-4 font-mono transition-all duration-300 ${
      isViolation
        ? 'bg-rose-950/40 border-rose-600/80 shadow-[0_0_20px_rgba(255,51,102,0.2)]'
        : 'bg-[#070c18] border-cyan-950/80'
    }`}>
      
      {/* Header */}
      <div className="flex items-center justify-between pb-3 mb-3 border-b border-slate-800">
        <div className="flex items-center space-x-2">
          {isViolation ? (
            <AlertOctagon className="w-4 h-4 text-rose-400 animate-pulse" />
          ) : (
            <ShieldAlert className="w-4 h-4 text-cyan-400" />
          )}
          <h2 className={`text-xs font-bold tracking-wider uppercase ${isViolation ? 'text-rose-300' : 'text-slate-200'}`}>
            {isViolation ? 'PROCEDURAL DEVIATION ALERT' : 'PROCEDURAL GUIDANCE'}
          </h2>
        </div>

        <button
          onClick={speakCurrentGuidance}
          className="flex items-center space-x-1 text-[11px] text-cyan-400 hover:text-cyan-300 bg-cyan-950 px-2 py-0.5 rounded border border-cyan-800 transition"
          title="Repeat Voice Alert"
        >
          <Volume2 className="w-3.5 h-3.5" />
          <span>TTS AUDIO</span>
        </button>
      </div>

      {/* Main Alert / Guidance Content */}
      <div className="space-y-3">
        {isViolation ? (
          <>
            <div className="p-3 bg-rose-950/60 border border-rose-700/60 rounded text-rose-200 text-xs leading-relaxed">
              <strong className="block text-rose-400 font-bold mb-1">VIOLATION DETECTED:</strong>
              {sequenceState?.alert_message}
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="p-2 bg-slate-900 border border-slate-800 rounded">
                <span className="text-[10px] text-slate-400 block">EXPECTED ACTION</span>
                <strong className="text-cyan-300">{sequenceState?.expected_actions?.join(', ')}</strong>
              </div>
              <div className="p-2 bg-slate-900 border border-slate-800 rounded">
                <span className="text-[10px] text-slate-400 block">DETECTED ACTION</span>
                <strong className="text-rose-400">{sequenceState?.detected_action}</strong>
              </div>
            </div>

            <div className="flex items-center justify-between pt-2">
              <span className="text-[11px] text-slate-300">{sequenceState?.guidance}</span>
              {onRecover && (
                <button
                  onClick={onRecover}
                  className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-amber-600 hover:bg-amber-500 text-black font-bold text-xs transition"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>RECOVER SEQUENCE</span>
                </button>
              )}
            </div>
          </>
        ) : (
          <div className="p-3 bg-[#040812] border border-slate-800 rounded text-xs text-slate-300 space-y-2">
            <div className="flex items-center space-x-2 text-emerald-400 font-bold">
              <CheckCircle className="w-4 h-4" />
              <span>PROCEDURAL STATE NOMINAL</span>
            </div>
            <p className="text-[11px] text-slate-400">{sequenceState?.guidance}</p>
          </div>
        )}
      </div>

    </div>
  );
};
