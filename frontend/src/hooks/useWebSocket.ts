import { useEffect, useState, useRef } from 'react';
import { SystemTelemetry } from '../types';

export function useWebSocket(url: string = 'ws://127.0.0.1:8000/ws/telemetry') {
  const [telemetry, setTelemetry] = useState<SystemTelemetry | null>(null);
  const [isConnected, setIsConnected] = useState<boolean>(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    function connect() {
      // Determine WebSocket URI dynamically if relative
      const wsUrl = url.startsWith('ws')
        ? url
        : `ws://${window.location.host}${url}`;

      const socket = new WebSocket(wsUrl);
      wsRef.current = socket;

      socket.onopen = () => {
        setIsConnected(true);
        console.log('[WebSocket] Telemetry stream connected.');
      };

      socket.onmessage = (event) => {
        try {
          const data: SystemTelemetry = JSON.parse(event.data);
          setTelemetry(data);
        } catch (e) {
          console.error('[WebSocket] Telemetry parse error:', e);
        }
      };

      socket.onclose = () => {
        setIsConnected(false);
        console.log('[WebSocket] Telemetry stream closed. Reconnecting in 2s...');
        reconnectTimeoutRef.current = setTimeout(connect, 2000);
      };

      socket.onerror = (err) => {
        console.error('[WebSocket] Error:', err);
        socket.close();
      };
    }

    connect();

    return () => {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [url]);

  return { telemetry, isConnected };
}
