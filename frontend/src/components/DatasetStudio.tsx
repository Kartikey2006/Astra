import React, { useState, useEffect, useRef } from 'react';
import { Film, Scissors, Play, Pause, Save, RefreshCw, Layers, Database, CheckCircle2, AlertTriangle, Download, Plus, Tag } from 'lucide-react';

interface ClipMetadata {
  clip_id: string;
  clip_filename: string;
  label: string;
  source_video: string;
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  fps: number;
  resolution: string;
  subject_id: string;
  session_id: string;
  created_at: string;
}

export const DatasetStudio: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  
  const [rawVideos, setRawVideos] = useState<any[]>([]);
  const [selectedVideo, setSelectedVideo] = useState<string>('');
  const [videoUrl, setVideoUrl] = useState<string>('');
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [duration, setDuration] = useState<number>(0);

  // Clipping Inputs
  const [startTime, setStartTime] = useState<number>(0);
  const [endTime, setEndTime] = useState<number>(5);
  const [selectedLabel, setSelectedLabel] = useState<string>('STERILIZE_SURFACE');
  const [customLabelInput, setCustomLabelInput] = useState<string>('');
  const [subjectId, setSubjectId] = useState<string>('Subject_01');
  const [sessionId, setSessionId] = useState<string>('Session_01');

  // Classes & Metadata State
  const [harClasses, setHarClasses] = useState<string[]>([]);
  const [objectClasses, setObjectClasses] = useState<string[]>([]);
  const [annotations, setAnnotations] = useState<ClipMetadata[]>([]);
  const [datasetStats, setDatasetStats] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

  // Split ratios
  const [trainRatio, setTrainRatio] = useState<number>(0.7);
  const [valRatio, setValRatio] = useState<number>(0.15);
  const [testRatio, setTestRatio] = useState<number>(0.15);

  const fetchClasses = async () => {
    try {
      const res = await fetch('/api/dataset/classes');
      const data = await res.json();
      setHarClasses(data.har_activity_classes || []);
      setObjectClasses(data.experiment_object_classes || []);
      if (data.har_activity_classes && data.har_activity_classes.length > 0) {
        setSelectedLabel(data.har_activity_classes[0]);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const fetchVideos = async () => {
    try {
      const res = await fetch('/api/dataset/videos');
      const data = await res.json();
      setRawVideos(data || []);
      if (data && data.length > 0) {
        setSelectedVideo(data[0].filename);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const fetchAnnotationsAndStats = async () => {
    try {
      const [annRes, statsRes] = await Promise.all([
        fetch('/api/dataset/annotations'),
        fetch('/api/dataset/stats')
      ]);
      const anns = await annRes.json();
      const stats = await statsRes.json();
      setAnnotations(anns || []);
      setDatasetStats(stats || null);
    } catch (e) {
      console.error(e);
    }
  };

  useEffect(() => {
    fetchClasses();
    fetchVideos();
    fetchAnnotationsAndStats();
  }, []);

  const handleTimeUpdate = () => {
    if (videoRef.current) {
      setCurrentTime(videoRef.current.currentTime);
    }
  };

  const handleLoadedMetadata = () => {
    if (videoRef.current) {
      setDuration(videoRef.current.duration);
    }
  };

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (isPlaying) {
      videoRef.current.pause();
      setIsPlaying(false);
    } else {
      videoRef.current.play();
      setIsPlaying(true);
    }
  };

  const setStartToCurrent = () => {
    if (videoRef.current) {
      const t = Math.round(videoRef.current.currentTime * 10) / 10;
      setStartTime(t);
      if (endTime <= t) setEndTime(Math.min(duration || 10, t + 4));
    }
  };

  const setEndToCurrent = () => {
    if (videoRef.current) {
      const t = Math.round(videoRef.current.currentTime * 10) / 10;
      setEndTime(t);
    }
  };

  const previewClip = () => {
    if (videoRef.current) {
      videoRef.current.currentTime = startTime;
      videoRef.current.play();
      setIsPlaying(true);

      const checkEnd = setInterval(() => {
        if (videoRef.current && videoRef.current.currentTime >= endTime) {
          videoRef.current.pause();
          setIsPlaying(false);
          clearInterval(checkEnd);
        }
      }, 50);
    }
  };

  const handleAddCustomClass = async () => {
    if (!customLabelInput.trim()) return;
    const formatted = customLabelInput.trim().toUpperCase().replace(/\s+/g, '_');
    const updated = [...harClasses, formatted];
    try {
      await fetch('/api/dataset/classes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ har_activity_classes: updated })
      });
      setHarClasses(updated);
      setSelectedLabel(formatted);
      setCustomLabelInput('');
      setStatusMsg({ type: 'success', text: `Added custom activity class: ${formatted}` });
    } catch (e) {
      setStatusMsg({ type: 'error', text: 'Failed to add class.' });
    }
  };

  const handleSaveClip = async () => {
    if (!selectedVideo) {
      setStatusMsg({ type: 'error', text: 'Please select a source video file.' });
      return;
    }
    if (endTime <= startTime) {
      setStatusMsg({ type: 'error', text: 'End time must be greater than start time.' });
      return;
    }

    setLoading(true);
    setStatusMsg(null);
    try {
      const res = await fetch('/api/dataset/clip', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_video: selectedVideo,
          start_seconds: startTime,
          end_seconds: endTime,
          label: selectedLabel,
          subject_id: subjectId,
          session_id: sessionId
        })
      });
      const data = await res.json();
      if (res.ok) {
        setStatusMsg({ type: 'success', text: `Clip saved successfully: ${data.clip.clip_filename} (${data.clip.duration_seconds}s)` });
        fetchAnnotationsAndStats();
      } else {
        setStatusMsg({ type: 'error', text: data.detail || 'Error saving clip.' });
      }
    } catch (e: any) {
      setStatusMsg({ type: 'error', text: e.message || 'Error communicating with server.' });
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateSplits = async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/dataset/split', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          train_ratio: trainRatio,
          val_ratio: valRatio,
          test_ratio: testRatio
        })
      });
      const data = await res.json();
      if (res.ok) {
        setStatusMsg({ type: 'success', text: `Splits generated! Train: ${data.train_clips}, Val: ${data.val_clips}, Test: ${data.test_clips}` });
        fetchAnnotationsAndStats();
      } else {
        setStatusMsg({ type: 'error', text: data.detail || 'Error splitting dataset.' });
      }
    } catch (e: any) {
      setStatusMsg({ type: 'error', text: e.message });
    } finally {
      setLoading(false);
    }
  };

  const exportMetadataJSON = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(annotations, null, 2));
    const a = document.createElement('a');
    a.href = dataStr;
    a.download = `astra_har_metadata_${Date.now()}.json`;
    a.click();
  };

  return (
    <div className="flex flex-col space-y-6 font-mono text-slate-200">
      
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between p-4 bg-[#080d1a] border border-cyan-950/80 rounded-lg shadow-xl">
        <div className="flex items-center space-x-3">
          <div className="p-2.5 rounded bg-cyan-950 border border-cyan-700 text-cyan-400">
            <Film className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-bold tracking-wider text-slate-100 uppercase">ASTRA DATASET & VIDEO ANNOTATION STUDIO</h2>
            <p className="text-xs text-slate-400">Extract action clips, manage classes, and generate session-isolated dataset splits for HAR & YOLO</p>
          </div>
        </div>

        <div className="flex items-center space-x-2">
          <button
            onClick={exportMetadataJSON}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-slate-900 border border-slate-700 hover:border-cyan-600 text-xs text-cyan-300 transition"
          >
            <Download className="w-3.5 h-3.5" />
            <span>EXPORT METADATA JSON</span>
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className={`p-3 rounded border text-xs flex items-center space-x-2 ${
          statusMsg.type === 'success' ? 'bg-emerald-950/60 border-emerald-700 text-emerald-300' : 'bg-rose-950/60 border-rose-700 text-rose-300'
        }`}>
          {statusMsg.type === 'success' ? <CheckCircle2 className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
          <span>{statusMsg.text}</span>
        </div>
      )}

      {/* Main Studio Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* Left Column: Video Player & Timestamp Scrubbing (7 cols) */}
        <div className="lg:col-span-7 flex flex-col space-y-4 bg-[#070c18] border border-cyan-950/80 rounded-lg p-4">
          
          <div className="flex items-center justify-between pb-3 border-b border-slate-800 text-xs">
            <div className="flex items-center space-x-2 text-cyan-400 font-bold">
              <Scissors className="w-4 h-4" />
              <span>SOURCE VIDEO & TEMPORAL CLIPPER</span>
            </div>
            
            {/* Video File Selector */}
            <div className="flex items-center space-x-2">
              <span className="text-slate-400 text-[11px]">SOURCE:</span>
              <select
                value={selectedVideo}
                onChange={(e) => {
                  setSelectedVideo(e.target.value);
                  setVideoUrl(`/data/raw/${e.target.value}`);
                }}
                className="bg-slate-900 border border-slate-700 text-slate-200 text-xs rounded px-2 py-1 focus:border-cyan-500 focus:outline-none"
              >
                {rawVideos.length === 0 ? (
                  <option value="">No raw videos in data/raw/</option>
                ) : (
                  rawVideos.map((v) => (
                    <option key={v.filename} value={v.filename}>{v.filename} ({v.duration_seconds}s)</option>
                  ))
                )}
              </select>
            </div>
          </div>

          {/* HTML5 Video Player Viewport */}
          <div className="relative w-full aspect-video bg-black rounded border border-slate-800 flex items-center justify-center overflow-hidden">
            {selectedVideo ? (
              <video
                ref={videoRef}
                src={videoUrl || `/data/raw/${selectedVideo}`}
                onTimeUpdate={handleTimeUpdate}
                onLoadedMetadata={handleLoadedMetadata}
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-slate-500 text-xs text-center p-6 space-y-2">
                <Film className="w-8 h-8 mx-auto text-slate-600 mb-2" />
                <p>No continuous experiment video selected.</p>
                <p className="text-[10px] text-slate-600">Place continuous .mp4 recordings in <code>ASTRA/data/raw/</code></p>
              </div>
            )}
          </div>

          {/* Player Transport Controls */}
          <div className="space-y-2 pt-2">
            <div className="flex items-center justify-between text-xs text-slate-400 font-mono">
              <span>POSITION: <strong className="text-cyan-300">{currentTime.toFixed(1)}s</strong> / {duration.toFixed(1)}s</span>
              <span>CLIP RANGE: <strong className="text-emerald-400">{startTime.toFixed(1)}s</strong> → <strong className="text-emerald-400">{endTime.toFixed(1)}s</strong> ({Math.max(0, endTime - startTime).toFixed(1)}s)</span>
            </div>

            {/* Timeline Range Bar */}
            <div className="relative w-full bg-slate-900 h-3 rounded border border-slate-800 cursor-pointer">
              {/* Total Duration Track */}
              <div
                className="absolute top-0 bottom-0 bg-cyan-950/60 rounded"
                style={{
                  left: `${(startTime / (duration || 1)) * 100}%`,
                  width: `${((endTime - startTime) / (duration || 1)) * 100}%`
                }}
              />
              {/* Playhead */}
              <div
                className="absolute top-0 bottom-0 w-1 bg-cyan-400 shadow-[0_0_8px_#00f0ff]"
                style={{ left: `${(currentTime / (duration || 1)) * 100}%` }}
              />
            </div>

            {/* Transport Action Buttons */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
              <div className="flex items-center space-x-2">
                <button
                  onClick={togglePlay}
                  className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-cyan-950 border border-cyan-700 text-cyan-300 hover:bg-cyan-900 text-xs font-bold transition"
                >
                  {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  <span>{isPlaying ? 'PAUSE' : 'PLAY'}</span>
                </button>

                <button
                  onClick={previewClip}
                  className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-indigo-950 border border-indigo-700 text-indigo-300 hover:bg-indigo-900 text-xs font-bold transition"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>PREVIEW CLIP</span>
                </button>
              </div>

              <div className="flex items-center space-x-2">
                <button
                  onClick={setStartToCurrent}
                  className="px-2.5 py-1.5 rounded bg-slate-900 border border-emerald-700 text-emerald-300 hover:bg-emerald-950 text-xs font-bold transition"
                >
                  [ SET START ({currentTime.toFixed(1)}s)
                </button>
                <button
                  onClick={setEndToCurrent}
                  className="px-2.5 py-1.5 rounded bg-slate-900 border border-emerald-700 text-emerald-300 hover:bg-emerald-950 text-xs font-bold transition"
                >
                  SET END ({currentTime.toFixed(1)}s) ]
                </button>
              </div>
            </div>
          </div>

          {/* Form Parameters for Clip Extraction */}
          <div className="p-3 bg-[#040812] border border-slate-800 rounded-lg space-y-3 pt-3">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <div>
                <label className="block text-slate-400 text-[11px] mb-1">ACTIVITY CLASS (HAR):</label>
                <select
                  value={selectedLabel}
                  onChange={(e) => setSelectedLabel(e.target.value)}
                  className="w-full bg-slate-900 border border-slate-700 text-cyan-300 rounded px-2 py-1.5 text-xs focus:outline-none focus:border-cyan-500"
                >
                  {harClasses.map((cls) => (
                    <option key={cls} value={cls}>{cls}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-slate-400 text-[11px] mb-1">SUBJECT ID:</label>
                <input
                  type="text"
                  value={subjectId}
                  onChange={(e) => setSubjectId(e.target.value)}
                  className="w-full bg-slate-900 border border-slate-700 text-slate-200 rounded px-2 py-1.5 text-xs focus:outline-none focus:border-cyan-500"
                />
              </div>

              <div>
                <label className="block text-slate-400 text-[11px] mb-1">SESSION / RECORDING ID:</label>
                <input
                  type="text"
                  value={sessionId}
                  onChange={(e) => setSessionId(e.target.value)}
                  className="w-full bg-slate-900 border border-slate-700 text-slate-200 rounded px-2 py-1.5 text-xs focus:outline-none focus:border-cyan-500"
                />
              </div>
            </div>

            {/* Custom Class Add Input */}
            <div className="flex items-center space-x-2 pt-1">
              <input
                type="text"
                placeholder="Add custom activity label (e.g. PIPETTE_LIQUID)..."
                value={customLabelInput}
                onChange={(e) => setCustomLabelInput(e.target.value)}
                className="flex-1 bg-slate-900 border border-slate-800 text-xs px-2.5 py-1.5 rounded focus:border-cyan-500 focus:outline-none"
              />
              <button
                onClick={handleAddCustomClass}
                className="flex items-center space-x-1 px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 transition"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>ADD CLASS</span>
              </button>
            </div>

            {/* Save Clip Button */}
            <button
              onClick={handleSaveClip}
              disabled={loading}
              className="w-full flex items-center justify-center space-x-2 py-2.5 rounded bg-cyan-500 hover:bg-cyan-400 text-black font-bold text-xs transition shadow-[0_0_15px_rgba(0,240,255,0.3)] disabled:opacity-50"
            >
              <Save className="w-4 h-4" />
              <span>SAVE CLIP & GENERATE METADATA</span>
            </button>
          </div>

        </div>

        {/* Right Column: Dataset Health, Class Distribution & Splits (5 cols) */}
        <div className="lg:col-span-5 flex flex-col space-y-4">
          
          {/* Dataset Quality & Distribution Panel */}
          <div className="bg-[#070c18] border border-cyan-950/80 rounded-lg p-4 font-mono space-y-3">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <div className="flex items-center space-x-2 text-cyan-400 font-bold text-xs">
                <Database className="w-4 h-4" />
                <span>DATASET QUALITY & METRICS</span>
              </div>
              <button onClick={fetchAnnotationsAndStats} className="text-slate-400 hover:text-cyan-400">
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="p-2.5 bg-[#040812] border border-slate-800 rounded">
                <span className="text-[10px] text-slate-400 block">TOTAL EXTRACTED CLIPS</span>
                <strong className="text-cyan-300 text-base">{datasetStats?.har_dataset?.total_clips || 0}</strong>
              </div>
              <div className="p-2.5 bg-[#040812] border border-slate-800 rounded">
                <span className="text-[10px] text-slate-400 block">CORRUPTED CLIPS</span>
                <strong className={datasetStats?.har_dataset?.corrupted_clips_count > 0 ? 'text-rose-400 text-base' : 'text-emerald-400 text-base'}>
                  {datasetStats?.har_dataset?.corrupted_clips_count || 0}
                </strong>
              </div>
            </div>

            <div className="p-2.5 bg-[#040812] border border-slate-800 rounded text-xs space-y-1">
              <span className="text-[10px] text-slate-400 block uppercase">CLIP DURATION METRICS</span>
              <div className="flex justify-between text-slate-300">
                <span>MIN: <strong>{datasetStats?.har_dataset?.duration_stats?.min_sec || 0}s</strong></span>
                <span>MEAN: <strong>{datasetStats?.har_dataset?.duration_stats?.mean_sec || 0}s</strong></span>
                <span>MAX: <strong>{datasetStats?.har_dataset?.duration_stats?.max_sec || 0}s</strong></span>
              </div>
            </div>

            {/* Class Distribution Bar Chart */}
            <div className="space-y-1.5 pt-1">
              <span className="text-[10px] text-slate-400 block uppercase">CLASS DISTRIBUTION</span>
              <div className="max-h-36 overflow-y-auto space-y-1 pr-1 scrollbar-thin scrollbar-thumb-slate-800">
                {Object.entries(datasetStats?.har_dataset?.class_distribution || {}).map(([cls, count]: [string, any]) => (
                  <div key={cls} className="text-[11px] flex items-center justify-between">
                    <span className="truncate w-36 text-slate-300">{cls}</span>
                    <div className="flex items-center space-x-2">
                      <div className="w-20 bg-slate-900 h-1.5 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-cyan-400"
                          style={{ width: `${Math.min(100, (count / (datasetStats?.har_dataset?.total_clips || 1)) * 100)}%` }}
                        />
                      </div>
                      <span className="text-cyan-300 font-bold w-4 text-right">{count}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Session-Isolated Split Tool */}
            <div className="p-3 bg-[#040812] border border-cyan-900/60 rounded-lg space-y-2 pt-2">
              <div className="flex items-center space-x-1.5 text-xs text-cyan-400 font-bold">
                <Layers className="w-3.5 h-3.5" />
                <span>SESSION-ISOLATED SPLIT GENERATOR</span>
              </div>
              <p className="text-[10px] text-slate-400">Splits clips by recording/session ID to prevent data leakage between train/val/test.</p>
              
              <div className="grid grid-cols-3 gap-2 text-xs">
                <div>
                  <span className="text-[10px] text-slate-400">TRAIN: {Math.round(trainRatio * 100)}%</span>
                  <input
                    type="number"
                    step="0.05"
                    value={trainRatio}
                    onChange={(e) => setTrainRatio(parseFloat(e.target.value))}
                    className="w-full bg-slate-900 border border-slate-700 text-xs px-2 py-1 rounded text-cyan-300"
                  />
                </div>
                <div>
                  <span className="text-[10px] text-slate-400">VAL: {Math.round(valRatio * 100)}%</span>
                  <input
                    type="number"
                    step="0.05"
                    value={valRatio}
                    onChange={(e) => setValRatio(parseFloat(e.target.value))}
                    className="w-full bg-slate-900 border border-slate-700 text-xs px-2 py-1 rounded text-cyan-300"
                  />
                </div>
                <div>
                  <span className="text-[10px] text-slate-400">TEST: {Math.round(testRatio * 100)}%</span>
                  <input
                    type="number"
                    step="0.05"
                    value={testRatio}
                    onChange={(e) => setTestRatio(parseFloat(e.target.value))}
                    className="w-full bg-slate-900 border border-slate-700 text-xs px-2 py-1 rounded text-cyan-300"
                  />
                </div>
              </div>

              <button
                onClick={handleGenerateSplits}
                disabled={loading}
                className="w-full py-2 rounded bg-indigo-600 hover:bg-indigo-500 text-white font-bold text-xs transition disabled:opacity-50"
              >
                GENERATE TRAIN / VAL / TEST SPLITS
              </button>
            </div>

          </div>

        </div>

      </div>

      {/* Extracted Clips Metadata Table */}
      <div className="bg-[#070c18] border border-cyan-950/80 rounded-lg p-4 font-mono space-y-3">
        <div className="flex items-center justify-between pb-2 border-b border-slate-800">
          <div className="flex items-center space-x-2 text-cyan-400 font-bold text-xs">
            <Tag className="w-4 h-4" />
            <span>EXTRACTED CLIPS METADATA REGISTRY ({annotations.length} ENTRIES)</span>
          </div>
        </div>

        <div className="overflow-x-auto max-h-56 overflow-y-auto scrollbar-thin scrollbar-thumb-slate-800">
          {annotations.length === 0 ? (
            <div className="text-center py-6 text-xs text-slate-500">
              No clips extracted yet. Select a raw video above to begin annotating clips.
            </div>
          ) : (
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 text-[11px]">
                  <th className="py-2 px-3">Clip Filename</th>
                  <th className="py-2 px-3">Label</th>
                  <th className="py-2 px-3">Duration</th>
                  <th className="py-2 px-3">Source Video</th>
                  <th className="py-2 px-3">Session</th>
                  <th className="py-2 px-3">Created At</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-900">
                {annotations.slice().reverse().map((ann) => (
                  <tr key={ann.clip_id} className="hover:bg-slate-900/40">
                    <td className="py-2 px-3 font-bold text-cyan-300">{ann.clip_filename}</td>
                    <td className="py-2 px-3">
                      <span className="px-1.5 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-800 text-[10px]">
                        {ann.label}
                      </span>
                    </td>
                    <td className="py-2 px-3 text-slate-300">{ann.duration_seconds}s</td>
                    <td className="py-2 px-3 text-slate-400">{ann.source_video}</td>
                    <td className="py-2 px-3 text-indigo-300">{ann.session_id}</td>
                    <td className="py-2 px-3 text-slate-500 text-[10px]">{ann.created_at?.substring(0, 19)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

    </div>
  );
};
