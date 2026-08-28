import React, { useState, useEffect } from 'react';
import { useWebSocket } from './hooks/useWebSocket';
import { Header } from './components/Header';
import { PayloadViewport } from './components/PayloadViewport';
import { Timeline } from './components/Timeline';
import { TelemetryPanel } from './components/TelemetryPanel';
import { AlertPanel } from './components/AlertPanel';
import { EventLogPanel } from './components/EventLogPanel';
import { DemoControls } from './components/DemoControls';
import { DatasetStudio } from './components/DatasetStudio';
import { api } from './services/api';

export function App() {
  const { telemetry, isConnected } = useWebSocket();
  const [sampleSteps, setSampleSteps] = useState<any[]>([]);
  const [activeView, setActiveView] = useState<'mission' | 'dataset'>('mission');

  useEffect(() => {
    // Load initial experiment details
    api.listExperiments().then((exps) => {
      if (exps && exps.length > 0) {
        api.loadExperiment(exps[0].filename).then((res) => {
          if (res?.experiment?.steps) {
            setSampleSteps(res.experiment.steps);
          }
        });
      }
    }).catch(console.error);
  }, []);

  const handleRecover = () => {
    api.clearDemoOverride();
  };

  return (
    <div className="min-h-screen bg-[#050911] text-slate-100 flex flex-col font-sans selection:bg-cyan-500 selection:text-black">
      
      {/* 1. Space Mission Header & Navigation */}
      <Header
        telemetry={telemetry}
        isConnected={isConnected}
        activeView={activeView}
        onSelectView={setActiveView}
      />

      {/* 2. Main Viewport Switcher */}
      {activeView === 'mission' ? (
        <>
          {/* Spacecraft Mission Control Console Grid */}
          <main className="flex-1 p-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
            
            {/* Left Column (Payload Video & Procedural Alert) - 7 cols */}
            <div className="lg:col-span-7 flex flex-col space-y-4">
              <PayloadViewport telemetry={telemetry} />
              <AlertPanel
                sequenceState={telemetry?.sequence_state}
                onRecover={handleRecover}
              />
            </div>

            {/* Right Column (Step Timeline, Telemetry & Logs) - 5 cols */}
            <div className="lg:col-span-5 flex flex-col space-y-4">
              <Timeline
                sequenceState={telemetry?.sequence_state}
                sampleSteps={sampleSteps}
              />
              <TelemetryPanel telemetry={telemetry} />
              <EventLogPanel />
            </div>

          </main>

          {/* 3. SIH Demo Simulation Bar */}
          <footer className="p-4 bg-[#040711] border-t border-cyan-950/80">
            <DemoControls sequenceState={telemetry?.sequence_state} />
          </footer>
        </>
      ) : (
        /* Dataset & Video Annotation Studio View */
        <main className="flex-1 p-4">
          <DatasetStudio />
        </main>
      )}

    </div>
  );
}

export default App;
