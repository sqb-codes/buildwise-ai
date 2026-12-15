"""
Maintain conversation history during AI session

1. Store user messages
2. Store assistant responses
3. Send the complete conversation history to Claude
4. Clear conversation history when requested
"""

class ConversationManager:

    def __init__(self, claude_client):
        self.claude = claude_client
        self.messages = []

    def send_message(
            self,
            user_message,
            system_prompt
    ):
        response = self.claude.generate_response(user_message, 
                                            system_prompt,
                                            self.messages)

        self.messages.append({
            "role": "user",
            "content": user_message
        })

        self.messages.append({
            "role": "assistant",
            "content": response
        })

        return response

    def clear_history(self):
        self.messages.clear()

    def get_message_count(self):
        return len(self.messages)