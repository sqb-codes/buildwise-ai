"""
BuildWise AI - Delegation Tool Definitions

The supervisor sees only these tools. Each one hands a self-contained task to
one specialist agent; core/supervisor.py maps each name to its handler.
"""

MAX_DELEGATION_TASK_LENGTH = 1000


def _delegation_tool(name: str, description: str) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "maxLength": MAX_DELEGATION_TASK_LENGTH,
                    "description": (
                        "A self-contained task for the specialist. Name every "
                        "equipment tag, TQ ID or topic it needs; the specialist "
                        "does not see the conversation."
                    )
                }
            },
            "required": ["task"]
        }
    }


DELEGATION_TOOLS = [
    _delegation_tool(
        "ask_equipment_specialist",
        "Ask the Equipment Specialist about equipment tags such as P-204 or "
        "ST-033: ratings, materials, document status and related records. "
        "Returns a validated report of cited facts, missing information and "
        "discrepancies."
    ),
    _delegation_tool(
        "ask_tq_specialist",
        "Ask the Technical Query Specialist about technical queries such as "
        "TQ-0001: subject, status and the meaning of the status code. "
        "Returns a validated report of cited facts, missing information and "
        "discrepancies."
    ),
    _delegation_tool(
        "ask_document_specialist",
        "Ask the Engineering Document Specialist to search project documents "
        "such as specifications, schedules and inspection reports for "
        "requirements and statements. Returns a validated report of cited "
        "facts, missing information and discrepancies."
    ),
]

# Delegation tool name to the AgentSpec name in core.specialists.
DELEGATION_SPECIALISTS = {
    "ask_equipment_specialist": "equipment_specialist",
    "ask_tq_specialist": "technical_query_specialist",
    "ask_document_specialist": "document_specialist",
}
