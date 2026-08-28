import os
import json
import csv
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
from app.core.config import settings
from app.storage.database import SessionLocal, DBEventLog
from app.schemas.schemas import EventLogEntrySchema

class StructuredLogger:
    """
    De-duplicated Structured Event Logger.
    Logs events to memory, SQLite database, JSON, and CSV.
    Guarantees that identical telemetry cycles are not logged repeatedly:
    an entry is written ONLY when the confirmed action changes, the FSM state changes,
    or a new procedural alert is triggered.
    """
    def __init__(self, log_dir: str = settings.LOG_DIR):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.memory_logs: List[EventLogEntrySchema] = []
        self._last_event_signature: Optional[Tuple[str, int, str, str, str, bool]] = None

    def log_event_deduplicated(
        self,
        experiment_id: str,
        step_id: int,
        step_name: str,
        expected_actions: List[str],
        detected_activity: str,
        confidence: float,
        status: str,
        alert: Optional[str] = None
    ) -> Optional[EventLogEntrySchema]:
        """
        Logs an event only if it represents a new state transition, action change, or alert.
        """
        signature = (
            experiment_id,
            step_id,
            status,
            detected_activity,
            alert or "",
            bool(alert)
        )

        if signature == self._last_event_signature:
            # Duplicate cycle - ignore
            return None

        self._last_event_signature = signature
        return self.log_event(
            experiment_id=experiment_id,
            step_id=step_id,
            step_name=step_name,
            expected_actions=expected_actions,
            detected_activity=detected_activity,
            confidence=confidence,
            status=status,
            alert=alert
        )

    def log_event(
        self,
        experiment_id: str,
        step_id: int,
        step_name: str,
        expected_actions: List[str],
        detected_activity: str,
        confidence: float,
        status: str,
        alert: Optional[str] = None
    ) -> EventLogEntrySchema:
        """Writes a confirmed log entry to memory, SQLite, JSON, and CSV."""
        timestamp = datetime.now(timezone.utc).isoformat()
        
        entry = EventLogEntrySchema(
            timestamp=timestamp,
            experiment_id=experiment_id,
            step_id=step_id,
            step_name=step_name,
            expected_actions=expected_actions,
            detected_activity=detected_activity,
            confidence=round(confidence, 4),
            status=status,
            alert=alert if alert else None
        )

        self.memory_logs.append(entry)

        # 1. Write to SQLite Database
        db = SessionLocal()
        try:
            db_log = DBEventLog(
                timestamp=datetime.now(timezone.utc),
                experiment_id=experiment_id,
                step_id=step_id,
                step_name=step_name,
                expected_actions=",".join(expected_actions),
                detected_activity=detected_activity,
                confidence=confidence,
                status=status,
                alert=alert
            )
            db.add(db_log)
            db.commit()
        except Exception as e:
            print(f"[StructuredLogger] Database write error: {e}")
            db.rollback()
        finally:
            db.close()

        # 2. Append to Local File Logs (JSON)
        json_filepath = os.path.join(self.log_dir, f"{experiment_id}_events.json")
        try:
            with open(json_filepath, "a") as f:
                dump_data = entry.model_dump() if hasattr(entry, "model_dump") else entry.dict()
                f.write(json.dumps(dump_data) + "\n")
        except Exception as e:
            print(f"[StructuredLogger] JSON write error: {e}")

        # 3. Append to CSV Log
        csv_filepath = os.path.join(self.log_dir, f"{experiment_id}_events.csv")
        file_exists = os.path.exists(csv_filepath)
        try:
            with open(csv_filepath, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "ExperimentID", "StepID", "StepName", "ExpectedActions", "DetectedActivity", "Confidence", "Status", "Alert"])
                writer.writerow([
                    timestamp,
                    experiment_id,
                    step_id,
                    step_name,
                    "|".join(expected_actions),
                    detected_activity,
                    confidence,
                    status,
                    alert or ""
                ])
        except Exception as e:
            print(f"[StructuredLogger] CSV write error: {e}")

        return entry

    def get_recent_logs(self, limit: int = 50) -> List[EventLogEntrySchema]:
        """Returns in-memory recent logs."""
        return self.memory_logs[-limit:]

    def clear(self):
        self.memory_logs.clear()
        self._last_event_signature = None

logger = StructuredLogger()
