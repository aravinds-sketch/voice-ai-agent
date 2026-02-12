from pydantic import BaseModel
from typing import Optional, List
from enum import Enum
from datetime import datetime


class ConversationState(str, Enum):
    GREETING = "greeting"
    COLLECTING_DATE = "collecting_date"
    COLLECTING_TIME = "collecting_time"
    COLLECTING_PARTY_SIZE = "collecting_party_size"
    COLLECTING_NAME = "collecting_name"
    CONFIRMING = "confirming"
    COMPLETED = "completed"
    ERROR = "error"


class ReservationState(BaseModel):
    """Tracks the current state of a reservation being made."""
    date: Optional[str] = None
    time: Optional[str] = None
    party_size: Optional[int] = None
    guest_name: Optional[str] = None
    confirmed: bool = False


class ConversationContext(BaseModel):
    """Manages the full conversation context for a call."""
    call_id: str
    state: ConversationState = ConversationState.GREETING
    reservation: ReservationState = ReservationState()
    conversation_history: List[dict] = []
    created_at: datetime = datetime.now()
    last_agent_message: str = ""
    retry_count: int = 0

    class Config:
        arbitrary_types_allowed = True

    def add_message(self, role: str, content: str):
        """Add a message to the conversation history."""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        if role == "assistant":
            self.last_agent_message = content

    def get_messages_for_llm(self) -> List[dict]:
        """Get messages formatted for OpenAI API."""
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in self.conversation_history
        ]

    def is_reservation_complete(self) -> bool:
        """Check if all required reservation info has been collected."""
        return all([
            self.reservation.date,
            self.reservation.time,
            self.reservation.party_size,
            self.reservation.guest_name
        ])

    def get_reservation_summary(self) -> str:
        """Get a human-readable summary of the reservation."""
        return (
            f"Reservation for {self.reservation.guest_name}: "
            f"Party of {self.reservation.party_size} on {self.reservation.date} "
            f"at {self.reservation.time}"
        )
