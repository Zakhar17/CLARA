| Parameter | Value |
| --- | --- |
| Inspection model | gpt-5.2 |
| Inspection reasoning effort | low |
| Reporting model | gpt-5.2 |
| Reporting reasoning effort | medium |
| Temperature | 1 |
| Maximum crop/tool calls | 10 per image pair |
| Tool calling | Sequential tool calls |
| Crop tool | Relative crop coordinates in [0,100], integer zoom factor, optional rotation in {-90, 90, 180} |
| Final output | Strict `Building2BuildingAnnotations` Pydantic schema |
| Retry policy | One retry for model calls |
| Execution limit | Graph recursion limit 50 |
