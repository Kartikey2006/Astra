import asyncio
import json
import time
from typing import List
from fastapi import WebSocket, WebSocketDisconnect
from app.schemas.schemas import SystemTelemetrySchema

class ConnectionManager:
    """
    WebSocket Telemetry Connection Manager.
    Manages active client sockets and broadcasts real-time experiment telemetry.
    """

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WebSocket] Client connected. Total active connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            print(f"[WebSocket] Client disconnected. Active connections remaining: {len(self.active_connections)}")

    async def broadcast(self, telemetry_data: SystemTelemetrySchema):
        """Broadcasts telemetry payload to all active clients."""
        if not self.active_connections:
            return

        payload = telemetry_data.model_dump_json()
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(payload)
            except Exception as e:
                disconnected.append(connection)

        for conn in disconnected:
            self.disconnect(conn)

ws_manager = ConnectionManager()
