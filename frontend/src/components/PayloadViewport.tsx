import React, { useRef, useEffect, useState } from 'react';
import { Camera, Maximize2, ShieldCheck, AlertTriangle, Eye, VideoOff, CheckCircle2, Cloud, Zap, Sparkles } from 'lucide-react';
import { SystemTelemetry } from '../types';

interface PayloadViewportProps {
  telemetry: SystemTelemetry | null;
}

export const PayloadViewport: React.FC<PayloadViewportProps> = ({ telemetry }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [streamError, setStreamError] = useState<boolean>(false);

  useEffect(() => {
    if (telemetry?.camera_active) {
      setStreamError(false);
    }
  }, [telemetry?.camera_active]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;

    // Clear HUD canvas
    ctx.clearRect(0, 0, width, height);

    // 1. Boundary Framing Reticle
    ctx.strokeStyle = 'rgba(0, 240, 255, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(16, 16, width - 32, height - 32);

    const len = 14;
    const corners = [
      [16, 16], [width - 16, 16], [16, height - 16], [width - 16, height - 16]
    ];
    ctx.strokeStyle = '#00f0ff';
    corners.forEach(([cx, cy]) => {
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + (cx < width / 2 ? len : -len), cy);
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx, cy + (cy < height / 2 ? len : -len));
      ctx.stroke();
    });

    if (!telemetry) return;

    // 2. Draw Real Tracked Objects (Gemini Vision + YOLO Priority Detections)
    const objects = telemetry.perception?.objects || [];
    objects.forEach((obj) => {
      const [xmin_rel, ymin_rel, xmax_rel, ymax_rel] = obj.box;
      const x = xmin_rel * width;
      const y = ymin_rel * height;
      const w = (xmax_rel - xmin_rel) * width;
      const h = (ymax_rel - ymin_rel) * height;

      const isNotebook = obj.label.includes('NOTEBOOK') || obj.label.includes('BOOK');
      const isPen = obj.label.includes('PEN');
      const isPerson = obj.label === 'PERSON';
      const isGemini = obj.source === 'GEMINI';

      const strokeColor = isNotebook ? '#00f0ff' : isPen ? '#10b981' : isPerson ? '#a855f7' : '#f59e0b';
      
      // Bounding Box Rectangle
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.5;
      ctx.setLineDash(obj.is_stationary ? [] : [5, 3]);
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);

      // Label text
      const isLowConf = obj.confidence < 0.35;
      const trackIdText = obj.track_id ? ` ID:${obj.track_id}` : '';
      const confText = `${(obj.confidence * 100).toFixed(0)}%`;
      const sourceBadge = isGemini ? ' [GEMINI]' : '';
      const labelText = isLowConf
        ? `${obj.label} ? LOW CONF (${confText})`
        : `${obj.label}${trackIdText} ${confText}${sourceBadge}`;

      ctx.font = 'bold 12px "JetBrains Mono", monospace';
      const textWidth = ctx.measureText(labelText).width;

      // Label Pill Background
      ctx.fillStyle = 'rgba(4, 8, 20, 0.92)';
      ctx.fillRect(x, Math.max(0, y - 24), textWidth + 14, 22);
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, Math.max(0, y - 24), textWidth + 14, 22);

      // Label Text
      ctx.fillStyle = strokeColor;
      ctx.fillText(labelText, x + 6, Math.max(15, y - 8));

      // Centroid point
      const cx = x + w / 2;
      const cy = y + h / 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 3.5, 0, 2 * Math.PI);
      ctx.fillStyle = strokeColor;
      ctx.fill();

      // Velocity indicator
      if (obj.velocity && (Math.abs(obj.velocity[0]) > 0.02 || Math.abs(obj.velocity[1]) > 0.02)) {
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + obj.velocity[0] * width * 0.4, cy + obj.velocity[1] * height * 0.4);
        ctx.stroke();
      }
    });

    // 3. Draw YOLO Pose Keypoints & Skeleton
    const keypoints = telemetry.perception?.pose_keypoints || [];
    if (keypoints.length > 0) {
      const kpMap: Record<string, { x: number; y: number; vis: number }> = {};
      keypoints.forEach((kp) => {
        const kx = kp.x * width;
        const ky = kp.y * height;
        kpMap[kp.joint] = { x: kx, y: ky, vis: kp.visibility };

        ctx.beginPath();
        ctx.arc(kx, ky, 4, 0, 2 * Math.PI);
        ctx.fillStyle = '#ffb700';
        ctx.fill();
        ctx.strokeStyle = '#000000';
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      const skeletonPairs = [
        ['LEFT_SHOULDER', 'RIGHT_SHOULDER'],
        ['LEFT_SHOULDER', 'LEFT_ELBOW'],
        ['RIGHT_SHOULDER', 'RIGHT_ELBOW'],
        ['LEFT_ELBOW', 'LEFT_WRIST'],
        ['RIGHT_ELBOW', 'RIGHT_WRIST'],
      ];

      ctx.strokeStyle = 'rgba(255, 183, 0, 0.85)';
      ctx.lineWidth = 2;
      skeletonPairs.forEach(([j1, j2]) => {
        if (kpMap[j1] && kpMap[j2]) {
          ctx.beginPath();
          ctx.moveTo(kpMap[j1].x, kpMap[j1].y);
          ctx.lineTo(kpMap[j2].x, kpMap[j2].y);
          ctx.stroke();
        }
      });
    }

  }, [telemetry, streamError]);

  const seqState = telemetry?.sequence_state;
  const isViolation = seqState?.alert_triggered;
  const isCameraActive = telemetry?.camera_active && !streamError;
  const stageDesc = telemetry?.prediction?.interaction_stage || 'WAITING FOR INTERACTION';
  const stageMatches = telemetry?.prediction?.stage_matches || 0;
  const isConfirmed = seqState?.status === 'CORRECT_ACTION';
  const geminiStatus = telemetry?.perception?.gemini_status || 'UNCONFIGURED';
  const geminiLatency = telemetry?.perception?.gemini_latency_ms || 0;
  const geminiFps = telemetry?.perception?.gemini_fps || 0;

  return (
    <div className="relative flex flex-col bg-[#070c18] border border-cyan-950/80 rounded-lg overflow-hidden shadow-2xl">
      
      {/* Viewport Header */}
      <div className="flex items-center justify-between px-3 py-2 bg-[#040812] border-b border-slate-800 font-mono text-xs text-slate-300">
        <div className="flex items-center space-x-2">
          <Camera className="w-4 h-4 text-cyan-400" />
          <span className="font-bold tracking-wider text-slate-200">LIVE CAMERA 0 FEED</span>
          <span className={`px-2 py-0.5 rounded text-[10px] border ${
            isCameraActive
              ? 'bg-emerald-950/60 text-emerald-400 border-emerald-800'
              : 'bg-rose-950/60 text-rose-400 border-rose-800 animate-pulse'
          }`}>
            {isCameraActive ? `CAM 0 @ ${telemetry?.fps.toFixed(1) || '30.0'} FPS` : 'CAMERA 0 OFFLINE'}
          </span>
          {geminiStatus === 'ACTIVE' && (
            <span className="px-2 py-0.5 rounded text-[10px] bg-cyan-950/70 border border-cyan-700 text-cyan-300 flex items-center gap-1">
              <Sparkles className="w-3 h-3 text-cyan-400" />
              <span>GEMINI VISION: {geminiLatency > 0 ? `${geminiLatency.toFixed(0)} ms` : 'ACTIVE'}</span>
            </span>
          )}
        </div>
        <div className="flex items-center space-x-3 text-slate-400">
          <span className="text-[11px]">FOV: 120° REAL-TIME</span>
          <Maximize2 className="w-3.5 h-3.5 cursor-pointer hover:text-cyan-400" />
        </div>
      </div>

      {/* Main Viewport */}
      <div className="relative w-full aspect-video bg-black flex items-center justify-center overflow-hidden">
        
        {/* Live MJPEG Stream */}
        {isCameraActive ? (
          <img
            src="/api/camera/stream"
            alt="Live Camera 0 Feed"
            onError={() => setStreamError(true)}
            className="absolute inset-0 w-full h-full object-cover"
          />
        ) : (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#050811] text-slate-400 font-mono text-xs space-y-3 z-0">
            <VideoOff className="w-10 h-10 text-rose-500 animate-pulse" />
            <p className="text-sm font-bold text-rose-400">CAMERA 0 OFFLINE</p>
            <button
              onClick={() => { setStreamError(false); }}
              className="px-3 py-1 bg-slate-900 text-cyan-400 border border-slate-700 rounded text-[11px]"
            >
              RECONNECT FEED
            </button>
          </div>
        )}

        {/* Live HUD Canvas */}
        <canvas
          ref={canvasRef}
          width={800}
          height={450}
          className="absolute inset-0 w-full h-full object-contain pointer-events-none z-10"
        />

        {/* Real-time Objects HUD Top Left */}
        <div className="absolute top-3 left-3 font-mono text-xs bg-slate-950/90 backdrop-blur border border-cyan-900/60 p-2.5 rounded text-slate-300 space-y-1.5 z-20 shadow-lg min-w-[220px]">
          <div className="flex items-center justify-between text-cyan-400 font-bold border-b border-slate-800 pb-1">
            <div className="flex items-center space-x-1.5">
              <Eye className="w-3.5 h-3.5" />
              <span>DETECTED OBJECTS</span>
            </div>
            <span className="text-[9px] text-emerald-400">GEMINI + YOLO</span>
          </div>

          <div className="space-y-1 pt-0.5 max-h-28 overflow-y-auto">
            {telemetry?.perception?.objects.length === 0 ? (
              <p className="text-[11px] text-slate-500 italic">No objects in view</p>
            ) : (
              telemetry?.perception?.objects.map((obj) => (
                <div key={obj.track_id || obj.label} className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-200 font-semibold flex items-center gap-1">
                    <span>{obj.label}</span>
                    {obj.track_id && <span className="text-[9px] text-slate-400">ID:{obj.track_id}</span>}
                  </span>
                  <span className={obj.confidence >= 0.40 ? 'text-cyan-400 font-bold' : 'text-amber-400 font-bold'}>
                    {(obj.confidence * 100).toFixed(0)}%
                  </span>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Interaction Stage HUD Top Right */}
        <div className="absolute top-3 right-3 font-mono text-xs z-20 max-w-[320px]">
          <div className={`p-3 rounded border backdrop-blur-md shadow-lg space-y-2 ${
            isViolation
              ? 'bg-rose-950/90 border-rose-600 text-rose-200 animate-pulse'
              : 'bg-cyan-950/90 border-cyan-600 text-cyan-100'
          }`}>
            
            {/* Expected Action */}
            <div className="flex items-center justify-between border-b border-cyan-800/60 pb-1.5">
              <span className="text-[10px] text-slate-400 uppercase">EXPECTED ACTION:</span>
              <strong className="text-xs text-amber-300 font-bold tracking-wider">
                {seqState?.expected_actions?.[0] || 'OPEN_NOTEBOOK'}
              </strong>
            </div>

            {/* Granular Interaction Stage */}
            <div>
              <span className="text-[10px] text-slate-400 uppercase block mb-0.5">INTERACTION EVIDENCE:</span>
              <p className="text-xs font-bold text-cyan-300 leading-snug">
                {stageDesc}
              </p>
            </div>

            {/* Confirmation Meter */}
            <div className="flex items-center justify-between pt-1 border-t border-cyan-800/60 text-[11px]">
              <span className="text-slate-400">CONFIRMATION:</span>
              <div className="flex items-center space-x-1.5">
                <span className="font-bold text-cyan-300">{Math.min(4, stageMatches)}/4</span>
                <div className="flex space-x-1">
                  {[1, 2, 3, 4].map((i) => (
                    <div
                      key={i}
                      className={`w-2.5 h-2.5 rounded-full ${
                        stageMatches >= i
                          ? 'bg-cyan-400 shadow-[0_0_6px_#00f0ff]'
                          : 'bg-slate-800 border border-slate-700'
                      }`}
                    />
                  ))}
                </div>
              </div>
            </div>

          </div>
        </div>

        {/* Step Verification Banner Overlay Bottom */}
        <div className="absolute bottom-3 left-3 right-3 font-mono z-20">
          <div className="flex items-center justify-between px-3 py-2 bg-slate-950/95 border border-slate-800 rounded backdrop-blur text-xs">
            <div className="flex items-center space-x-2">
              <span className="text-slate-400">STEP {seqState?.current_step_id || 1}/{seqState?.total_steps || 5}:</span>
              <span className="font-bold text-slate-200">{seqState?.current_step_name || 'Open Notebook'}</span>
            </div>

            {isConfirmed ? (
              <div className="flex items-center space-x-1.5 text-emerald-400 font-bold">
                <CheckCircle2 className="w-4 h-4" />
                <span>✓ {seqState?.detected_action} CONFIRMED</span>
              </div>
            ) : (
              <div className="flex items-center space-x-1 text-slate-400">
                <span>NEXT:</span>
                <strong className="text-cyan-300">{seqState?.expected_actions?.[0]}</strong>
              </div>
            )}
          </div>
        </div>

      </div>
    </div>
  );
};
