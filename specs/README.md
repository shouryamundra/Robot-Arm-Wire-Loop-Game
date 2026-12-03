# Object specs
Donut (and optionally rod) dimensions in METRES. `outer_d`, `inner_d`, `thickness` are the donut; `rod_d` is the rod diameter or `null` (then it is measured from the depth data);
`hsv` is only used by the colour locator. Use with `squiggle run REC APPROACH --spec specs/tape_roll.json`.
`tape_roll.json` = the lab stand-in (inner diameter is an ASSUMPTION, measure it). `rule_donut.json` = the ARC rule torus (OD 100 / ID 50 / 25).
