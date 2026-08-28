import { EventLogEntry, SequenceValidationState, Experiment, DatasetCaptureResponse, GeminiVerificationResponse } from '../types';

const API_BASE = '/api';

export const api = {
  async getHealth() {
    const res = await fetch(`${API_BASE}/health`);
    return res.json();
  },

  async listExperiments(): Promise<any[]> {
    const res = await fetch(`${API_BASE}/experiments/list`);
    return res.json();
  },

  async loadExperiment(filename: string) {
    const res = await fetch(`${API_BASE}/experiments/load/${filename}`, { method: 'POST' });
    return res.json();
  },

  async startExperiment() {
    const res = await fetch(`${API_BASE}/experiments/start`, { method: 'POST' });
    return res.json();
  },

  async resetExperiment() {
    const res = await fetch(`${API_BASE}/experiments/reset`, { method: 'POST' });
    return res.json();
  },

  async skipStep() {
    const res = await fetch(`${API_BASE}/experiments/skip-step`, { method: 'POST' });
    return res.json();
  },

  async getExperimentState(): Promise<SequenceValidationState> {
    const res = await fetch(`${API_BASE}/experiments/state`);
    return res.json();
  },

  async getLogs(limit: number = 50): Promise<EventLogEntry[]> {
    const res = await fetch(`${API_BASE}/logs?limit=${limit}`);
    return res.json();
  },

  async setCameraSource(source: string) {
    const res = await fetch(`${API_BASE}/camera/source`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source }),
    });
    return res.json();
  },

  async triggerDemoOverride(action: string, confidence: number = 0.95) {
    const res = await fetch(`${API_BASE}/demo/override?action=${encodeURIComponent(action)}&confidence=${confidence}`, {
      method: 'POST',
    });
    return res.json();
  },

  async clearDemoOverride() {
    const res = await fetch(`${API_BASE}/demo/clear-override`, { method: 'POST' });
    return res.json();
  },

  async captureDatasetSample(): Promise<DatasetCaptureResponse> {
    const res = await fetch(`${API_BASE}/dataset/capture`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Capture failed' }));
      throw new Error(err.detail || 'Capture failed');
    }
    return res.json();
  },

  async verifyWithGemini(stepName?: string): Promise<GeminiVerificationResponse> {
    const res = await fetch(`${API_BASE}/verification/gemini`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ step_name: stepName }),
    });
    return res.json();
  },
};
