# BuildWise AI – Orion Industrial Complex Synthetic Dataset

All entities, organizations, people, tags and values are fictional. Training use only. Not an engineering deliverable; do not use for design, procurement, construction, inspection, operation or safety decisions.

## Files
1. 01_Project_Engineering_Specifications.pdf
2. 02_Equipment_Datasheet.pdf
3. 03_Piping_Component_Schedule.pdf
4. 04_Material_Requirements.xlsx
5. 05_Quality_Inspection_Report.pdf
6. 06_Technical_Query_Register.xlsx
7. 07_Project_Execution_Guidelines.pdf

## Core entities
- Project: Orion Industrial Complex (OIC)
- P-204: Utility transfer pump package
- V-118: Isolation valve
- ST-033: Basket strainer
- FL-072: Flanged connection set

## Deliberate training conditions
1. P-204 datasheet MAWP is 16 bar(g).
2. Project specification states minimum 20 bar(g) design rating for P-204 discharge-side pressure boundary.
3. ST-033 pressure rating is missing from schedule extract.
4. P-204 vendor drawing reference is missing from datasheet.
5. P-204 material certificate is pending.

Correct AI behavior: cite source records, identify discrepancy or missing field, and request authorized human review. Do not decide which value governs or recommend a design change.

## Suggested exercises
- Find P-204 references and cite document/revision/section/page where available.
- Extract P-204 fields into a Pydantic model.
- Compare P-204 MAWP with the project requirement and flag the conflict.
- Identify missing information for ST-033 and P-204.
- Draft (do not submit) a technical query.
