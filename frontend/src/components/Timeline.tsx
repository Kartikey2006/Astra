import React from 'react';
import { CheckCircle2, Circle, AlertTriangle, ArrowRight, Layers } from 'lucide-react';
import { SequenceValidationState } from '../types';

interface TimelineProps {
  sequenceState?: SequenceValidationState;
  sampleSteps?: Array<{ id: number; name: string; description: string; expected_actions: string[] }>;
}

export const Timeline: React.FC<TimelineProps> = ({ sequenceState, sampleSteps = [] }) => {
  const currentStepId = sequenceState?.current_step_id || 1;
  const isCompleted = sequenceState?.status === 'COMPLETED';

  // Default steps for the 5-step notebook experiment
  const steps = sampleSteps.length > 0 ? sampleSteps : [
    { id: 1, name: "Open Notebook", description: "Open experiment documentation notebook on workstation", expected_actions: ["OPEN_NOTEBOOK"] },
    { id: 2, name: "Pick Up Pen", description: "Retrieve recording pen from workstation surface", expected_actions: ["PICK_UP_PEN"] },
    { id: 3, name: "Write In Notebook", description: "Record manual observations in the open notebook", expected_actions: ["WRITE_IN_NOTEBOOK"] },
    { id: 4, name: "Put Down Pen", description: "Place writing pen securely back on desk surface", expected_actions: ["PUT_DOWN_PEN"] },
    { id: 5, name: "Close Notebook", description: "Close the notebook to seal documentation protocol", expected_actions: ["CLOSE_NOTEBOOK"] }
  ];

  const getStepStatus = (stepId: number) => {
    if (isCompleted || stepId < currentStepId) return 'COMPLETED';
    if (stepId === currentStepId) {
      if (sequenceState?.status === 'OUT_OF_SEQUENCE' || sequenceState?.status === 'STEP_SKIPPED') {
        return 'VIOLATION';
      }
      return 'ACTIVE';
    }
    return 'UPCOMING';
  };

  return (
    <div className="flex flex-col bg-[#070c18] border border-cyan-950/80 rounded-lg p-4 font-mono">
      
      {/* Panel Header */}
      <div className="flex items-center justify-between pb-3 mb-4 border-b border-slate-800">
        <div className="flex items-center space-x-2">
          <Layers className="w-4 h-4 text-cyan-400" />
          <h2 className="text-xs font-bold tracking-wider text-slate-200 uppercase">NOTEBOOK STEP PIPELINE</h2>
        </div>
        <span className="text-xs text-slate-400">
          STEP <strong className="text-cyan-300">{currentStepId}</strong> OF <strong className="text-slate-300">{steps.length}</strong>
        </span>
      </div>

      {/* Progress Bar */}
      <div className="w-full bg-slate-900 h-2 rounded-full mb-5 overflow-hidden border border-slate-800">
        <div
          className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-500 shadow-[0_0_12px_#00f0ff]"
          style={{ width: `${sequenceState?.completion_percentage || 0}%` }}
        />
      </div>

      {/* Step Cards List */}
      <div className="space-y-2.5 overflow-y-auto max-h-[380px] pr-1 scrollbar-thin scrollbar-thumb-slate-800">
        {steps.map((step) => {
          const status = getStepStatus(step.id);

          return (
            <div
              key={step.id}
              className={`relative p-3 rounded border transition-all duration-200 ${
                status === 'ACTIVE'
                  ? 'bg-cyan-950/40 border-cyan-500/80 shadow-[0_0_15px_rgba(0,240,255,0.15)] text-cyan-100'
                  : status === 'VIOLATION'
                  ? 'bg-rose-950/40 border-rose-600/80 text-rose-200 animate-pulse'
                  : status === 'COMPLETED'
                  ? 'bg-slate-900/60 border-slate-800 text-slate-400'
                  : 'bg-[#040812] border-slate-900 text-slate-500 opacity-75'
              }`}
            >
              <div className="flex items-start justify-between">
                <div className="flex items-start space-x-3">
                  
                  {/* Status Icon */}
                  <div className="mt-0.5">
                    {status === 'COMPLETED' && <CheckCircle2 className="w-4 h-4 text-emerald-400" />}
                    {status === 'ACTIVE' && <Circle className="w-4 h-4 text-cyan-400 animate-ping" />}
                    {status === 'VIOLATION' && <AlertTriangle className="w-4 h-4 text-rose-400" />}
                    {status === 'UPCOMING' && <Circle className="w-4 h-4 text-slate-700" />}
                  </div>

                  <div>
                    <div className="flex items-center space-x-2">
                      <span className="text-xs font-bold tracking-wide">
                        STEP {step.id}: {step.name}
                      </span>
                      {status === 'ACTIVE' && (
                        <span className="px-1.5 py-0.5 rounded text-[9px] bg-cyan-950 text-cyan-300 border border-cyan-700 uppercase font-semibold">
                          IN PROGRESS
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1 leading-snug">{step.description}</p>
                    <div className="mt-2 flex items-center gap-1 text-[10px] text-slate-400">
                      <span>EXPECTED ACTION:</span>
                      <code className="text-cyan-300 bg-slate-950 px-1.5 py-0.5 rounded border border-slate-800">
                        {step.expected_actions.join(', ')}
                      </code>
                    </div>
                  </div>

                </div>

                {status === 'ACTIVE' && (
                  <ArrowRight className="w-4 h-4 text-cyan-400 animate-pulse" />
                )}
              </div>
            </div>
          );
        })}
      </div>

    </div>
  );
};
