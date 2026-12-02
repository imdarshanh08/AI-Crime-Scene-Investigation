"""PROTECT command centre views: the four areas of `ui/pages/protect_workspace.py`.

- `monitor`: camera wall, important alerts, recent passes, RECORDED replay and the LIVE add-camera flow.
- `configure`: cameras, detection rules, restricted zones, monitoring schedules, camera groups, alert preferences.
- `alerts`: alert review and response (acknowledge, escalate, notes, import to a case, history).
- `intelligence`: Visual, Audio and Network & Graph, limited to what the current mode supports.

Shared helpers live in `common`. Nothing here sends a notification outside the app (C2).
"""
