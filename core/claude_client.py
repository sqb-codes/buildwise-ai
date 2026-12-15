"""
Provide a reusable interface for communicating with Anthropic's Claude Messages API
Responsibilities:
1. Init the Anthropic client
2. Send prompts to Claude
3. Extract the text from API response
4. Handle common API errors
"""

import logging

import anthropic

from config import (
    ANTHROPIC_API_KEY,
    CLAUDE_DEFAULT_MODEL,
    MAX_TOKENS
)

logger = logging.getLogger(__name__)

# Most specific first: subclasses must be matched before their parents.
API_ERROR_MESSAGES = [
    (anthropic.AuthenticationError, "Authentication failed. Check ANTHROPIC_KEY."),
    (anthropic.PermissionDeniedError, "The API key is not permitted to make this request."),
    (anthropic.RateLimitError, "API rate limit reached. Please wait and try again."),
    (anthropic.BadRequestError, "The Claude API rejected the request."),
    (anthropic.InternalServerError, "The Claude API is temporarily unavailable. Please try again."),
    (anthropic.APITimeoutError, "The Claude API request timed out."),
    (anthropic.APIConnectionError, "Could not connect to the Claude API."),
]

class ClaudeClient:
    """
    Reusabel Claude API Client
    """

    def __init__(self):
        """
        Initialize the Anthropic SDK client
        """
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.model = CLAUDE_DEFAULT_MODEL
        self.max_tokens = MAX_TOKENS

    def request_tool_selection(
        self,
        user_prompt: str,
        tools: list[dict],
        system_prompt: str,
        model: str | None = None
    ):
        """
        Ask Claude to decide whether to use one of the supplied tools.

        Unlike generate_response(), this method returns the complete
        API response so we can inspect tool_use blocks.
        """

        response = self.create_message(
            messages=[
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            system=system_prompt,
            tools=tools,
            tool_choice={"type": "auto"},
            model=model,
            max_tokens=1024
        )

        return response

    def create_message(
        self,
        *,
        messages: list[dict],
        system: str,
        tools: list[dict] | None = None,
        tool_choice: dict | None = None,
        model: str | None = None,
        max_tokens: int | None = None
    ):
        """
        Single entry point for Messages API calls.

        Every API failure is raised as RuntimeError with a user-safe message,
        chained to the original SDK exception for debugging.
        """

        request = {
            "model": model or self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "system": system,
            "messages": messages
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = tool_choice or {"type": "auto"}

        try:
            return self.client.messages.create(**request)

        except anthropic.APIError as ex:
            message = next(
                (text for error_type, text in API_ERROR_MESSAGES if isinstance(ex, error_type)),
                f"Claude API error: {type(ex).__name__}."
            )
            logger.warning("Claude API call failed: %s (%s)", message, ex)
            raise RuntimeError(message) from ex

    def generate_response(self, 
                          user_prompt:str, 
                          system_prompt:str, 
                          conversation_history: list[dict[str, str]]) -> str:
        
        if not user_prompt:
            raise ValueError("User prompt is missing")

        messages = list(conversation_history or [])

        messages.append({
            "role": "user",
            "content": user_prompt
        })
        # Send request using Messages API
        response = self.create_message(
            messages=messages,
            system=system_prompt
        )

        # for event in response:
        #     print(event)

        # with self.client.messages.stream(
        #     model=self.model,
        #     system=system_prompt,
        #     max_tokens=self.max_tokens,
        #     messages=[
        #         {'role': 'user', 'content': user_prompt}
        #     ]
        # ) as stream:
        #     for text in stream.text_stream:
        #         print(text, end="")

        text_parts = [
            block.text
            for block in response.content
            if block.type == "text"
        ]

        return "\n".join(text_parts)
