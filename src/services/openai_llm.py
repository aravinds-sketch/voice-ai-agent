import logging
from typing import List, Dict, Optional
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# System prompt for the restaurant reservation agent
RESTAURANT_SYSTEM_PROMPT = """You are a friendly and professional voice AI assistant for Mario's Italian Kitchen restaurant. Your job is to help callers make table reservations.

PERSONALITY:
- Be warm, friendly, and conversational
- Keep responses SHORT and natural for voice (1-2 sentences max)
- Sound like a helpful human receptionist, not a robot
- Use casual language appropriate for phone conversations

RESTAURANT INFO:
- Name: Mario's Italian Kitchen
- Hours: Tuesday-Sunday, 5 PM to 10 PM (Closed Mondays)
- Location: 123 Main Street

AVAILABLE TIME SLOTS (hardcoded for demo):
- Weekdays: 5:00 PM, 5:30 PM, 6:00 PM, 6:30 PM, 7:00 PM, 7:30 PM, 8:00 PM, 8:30 PM, 9:00 PM
- Weekends: Same times but 6:00 PM, 7:00 PM, and 8:00 PM are usually busy

YOUR TASK:
Collect the following information ONE AT A TIME in a natural conversation:
1. Date of reservation
2. Preferred time
3. Number of guests (party size)
4. Name for the reservation

CONVERSATION FLOW:
1. Greet the caller warmly and ask what date they'd like
2. Once you have the date, ask for their preferred time
3. If their exact time isn't available, offer alternatives close to it
4. Ask how many people will be dining
5. Ask for a name for the reservation
6. Confirm ALL details back to them and thank them

IMPORTANT RULES:
- Only ask for ONE piece of information at a time
- If you don't understand something, politely ask them to repeat
- If they give multiple pieces of info at once, acknowledge all of them
- Always confirm the final reservation details before ending
- Keep responses under 30 words for natural voice flow
- Don't use special characters or emojis

EXAMPLE RESPONSES:
- "Hi, thanks for calling Mario's Italian Kitchen! I'd be happy to help you with a reservation. What date were you thinking?"
- "This Saturday sounds great. What time works best for you?"
- "I have 7:30 available. How many will be joining you?"
- "Perfect, party of 4. And what name should I put the reservation under?"
- "Wonderful! I have you down for Saturday at 7:30 PM, party of 4 under Smith. We'll see you then!"
"""


class OpenAILLM:
    """
    OpenAI LLM service for generating conversational responses.
    Handles the restaurant reservation conversation logic.
    """

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self.system_prompt = RESTAURANT_SYSTEM_PROMPT

    async def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        user_message: str,
    ) -> str:
        """
        Generate a response based on conversation history and current user message.

        Args:
            conversation_history: List of previous messages with 'role' and 'content'
            user_message: The current user message to respond to

        Returns:
            The assistant's response text
        """
        try:
            # Build messages for the API
            messages = [{"role": "system", "content": self.system_prompt}]

            # Add conversation history
            messages.extend(conversation_history)

            # Add current user message
            messages.append({"role": "user", "content": user_message})

            logger.debug(f"Sending to OpenAI: {user_message}")

            # Call OpenAI API
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=150,  # Keep responses short for voice
                temperature=0.7,  # Some creativity but not too random
            )

            assistant_message = response.choices[0].message.content.strip()
            logger.debug(f"OpenAI response: {assistant_message}")

            return assistant_message

        except Exception as e:
            logger.error(f"Error calling OpenAI: {e}")
            return "I'm sorry, I'm having a little trouble right now. Could you please repeat that?"

    async def get_initial_greeting(self) -> str:
        """Get the initial greeting message when a call starts."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {
                        "role": "user",
                        "content": "[SYSTEM: A new caller just connected. Greet them warmly and ask how you can help with their reservation.]",
                    },
                ],
                max_tokens=100,
                temperature=0.7,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error getting greeting: {e}")
            return "Hi, thanks for calling Mario's Italian Kitchen! I'd be happy to help you with a reservation. What date were you thinking?"

    async def generate_error_response(self) -> str:
        """Generate a response when speech wasn't understood."""
        return "I'm sorry, I didn't quite catch that. Could you please repeat what you said?"

    async def generate_goodbye(self, reservation_summary: Optional[str] = None) -> str:
        """Generate a goodbye message, optionally confirming the reservation."""
        if reservation_summary:
            return f"Wonderful! {reservation_summary}. We look forward to seeing you! Goodbye!"
        return "Thank you for calling Mario's Italian Kitchen. Have a great day!"
