# Work-area drawing: Undo / Clear manual verification

Model logic is unit-tested (`WorkAreaDraftLifecycleTest`). Google Maps overlay removal is **not** testable in JVM tests; run this on a device (Satellite and Standard).

Semantics: Undo reverts the last drawing operation (one freehand stroke or one tap). Clear discards the unconfirmed draft only; if no draft exists and a confirmed area exists, Clear asks "Delete saved work area?" before removing it from the map and storage.

1. Select Area, draw polygon A (include a tap-only vertex and a drag). Area text matches A.
2. Undo repeatedly: each press removes the last stroke visibly; at <3 points the area shows 0; Undo greys out at 0 vertices.
3. Clear: no yellow line/polygon/start dot remains; summary shows 0 pts; Drawing stays ON.
4. Draw polygon B far away. Only B visible; area is B's.
5. Confirm B. Toggle Standard/Satellite, switch to Local Grid and back, restart the app: only B appears.
6. With B confirmed: Select Area, draw a partial polygon C, press Clear: B remains (green) and is still in `work_area.json`.
7. Press Clear again with no draft: confirm dialog; "Keep" leaves B, "Delete" removes it and the file.
8. Also check: Clear right after the first tap; Clear after a complete unconfirmed polygon; Clear after several draw/undo cycles; map camera, robot marker, and STOP are unaffected.

Record device, date, map type and pass/fail for each step.
