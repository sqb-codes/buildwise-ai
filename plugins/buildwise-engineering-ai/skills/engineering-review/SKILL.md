plugins/buildwise-engineering/skills/engineering-review/SKILL.md
---
description: Reviews engineering application code for maintainability, correctness, reliability and security. Use when reviewing code changes or assessing implementation quality.
---

# BuildWise Engineering Review

Perform a structured engineering code review.

## Review dimensions

1. Correctness and business logic.
2. Code organization and maintainability.
3. Error handling and reliability.
4. Input validation.
5. Security vulnerabilities.
6. Performance concerns.
7. Test coverage.

## Review rules

- Inspect the relevant implementation before making conclusions.
- Prioritize findings by severity.
- Explain the affected file and relevant code location.
- Provide a concrete remediation recommendation.
- Distinguish confirmed vulnerabilities from potential risks.
- Do not modify files during a review.
- Do not claim a test passed unless it was actually executed.

## Output format

### Executive Summary

### Critical Findings

### High Priority Findings

### Medium Priority Findings

### Low Priority Findings

### Recommended Actions

If no issues are identified, state that clearly.